"""Double-anchor draft conditioned on the frozen native MTP prediction of T1."""

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

from deepspec.modeling.dflash2.modeling import Qwen3DFlash2Model
from deepspec.modeling.dflash2.loss import token_ce, total_variation
from deepspec.modeling.dspark.common import create_dspark_attention_mask, create_position_ids, sample_anchor_positions
from deepspec.modeling.mtp.qwen3.modeling import NativeTextRotaryEmbedding
from deepspec.utils.metrics import add_metric

from .config import resolve_layout


class DraftRotaryEmbedding(Qwen3RotaryEmbedding):
    def forward(self, x, positions):
        # FSDP and Module.to can round non-persistent RoPE frequencies in place.
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq, _ = self.compute_default_rope_parameters(self.config, x.device)
        # HF uses the first argument only to select the output dtype and device.
        return super().forward(x.new_empty((), dtype=torch.float32), positions)


class PredictorRotaryEmbedding(NativeTextRotaryEmbedding):
    def forward(self, x, positions):
        return super().forward(x.new_empty((), dtype=torch.float32), positions)


class MTPPrefixConditioner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.activation = {"none": nn.Identity, "silu": nn.SiLU}[config.mtp_prefix_activation]()
        self.down = nn.Linear(config.hidden_size, config.mtp_prefix_rank, bias=False)
        self.up = nn.Linear(config.mtp_prefix_rank, config.hidden_size, bias=False)

    def forward(self, hidden):
        x = hidden.detach().float()
        x = x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return self.up(self.activation(self.down(x.to(hidden.dtype))))


class QwenDMTPResidualModel(Qwen3DFlash2Model):
    first_prediction_slot = 2

    @staticmethod
    def anchor_candidate_mask(*, seq_len, loss_mask):
        # A and T1 condition the suffix. T2 is its first trainable label.
        if seq_len < 3:
            return loss_mask[:, :0].bool()
        return (loss_mask[:, :seq_len] > 0.5).unfold(1, 3, 1).all(dim=-1)

    def __init__(self, config):
        config.layout = resolve_layout(config)
        super().__init__(config)
        self.first_prediction_slot = 1 if config.layout == "hidden" else 2
        if config.context_window is not None:
            self.rotary_emb = DraftRotaryEmbedding(config)
            for layer in self.layers:
                layer.self_attn.use_fp32_rotary = True
        config.mtp_prefix_activation = getattr(config, "mtp_prefix_activation", "none")
        if config.layout == "hidden":
            self.mtp_prefix_conditioner = None
            self.prev_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.emb_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.prev_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        else:
            self.mtp_prefix_conditioner = MTPPrefixConditioner(config)
            self.prev_norm = None
            self.emb_norm = None
            self.prev_proj = None
        self.slot_input_norm = (
            Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if getattr(config, "slot_input_norm", False) else nn.Identity()
        )
        self.post_init()
        if self.mtp_prefix_conditioner is not None:
            nn.init.zeros_(self.mtp_prefix_conditioner.up.weight)
        if getattr(config, "slot_input_norm", False):
            nn.init.constant_(self.slot_input_norm.weight, 0.002)
        if getattr(config, "sandwich_norm", False):
            # Initial post-norm gains from the PanGu DMTP7 SFT recipe.
            for layer in self.layers:
                nn.init.constant_(layer.attention_output_norm.weight, 0.04364)
                nn.init.constant_(layer.mlp_output_norm.weight, 0.03086)

    def apply_resume_config(self, requested):
        if resolve_layout(self.config) != resolve_layout(requested):
            raise ValueError("DMTP checkpoint differs in layout")
        for key in ("known_prefix_tokens", "mtp_prefix_rank", "mtp_prefix_activation", "context_window", "head_dim",
                    "num_attention_heads", "num_key_value_heads", "intermediate_size", "rope_parameters"):
            if getattr(self.config, key) != getattr(requested, key):
                raise ValueError(f"DMTP checkpoint differs in {key}")
        for key in ("sandwich_norm", "slot_input_norm", "shared_context_kv"):
            if getattr(self.config, key, False) != getattr(requested, key, False):
                raise ValueError(f"DMTP checkpoint differs in {key}")
        super().apply_resume_config(requested)

    def _slot_inputs(self, input_ids, anchors, keep, mtp_hidden, prev_projected=None):
        rows = torch.arange(input_ids.size(0), device=input_ids.device)[:, None]
        next_pos = (anchors + 1).clamp_max(input_ids.size(1) - 1)
        a_ids = input_ids[rows, anchors].masked_fill(~keep, self.mask_token_id)
        t1_ids = input_ids[rows, next_pos].masked_fill(~keep, self.mask_token_id)
        masks = self.embed_tokens.weight[self.mask_token_id].expand(*anchors.shape, self.block_size - 2, -1)
        if self.config.layout == "hidden":
            if prev_projected is None:
                raise ValueError("DMTP hidden layout requires projected predecessor hidden states")
            pair_hidden = torch.stack((prev_projected, mtp_hidden.detach()), dim=-2)
            pair_emb = self.embed_tokens(torch.stack((a_ids, t1_ids), dim=-1))
            fused = self.prev_proj(torch.cat((self.prev_norm(pair_hidden), self.emb_norm(pair_emb)), dim=-1))
            slots = torch.cat((fused, masks), dim=-2).flatten(1, 2)
            return self.slot_input_norm(slots)
        a = self.embed_tokens(a_ids)
        t1 = self.embed_tokens(t1_ids) + self.mtp_prefix_conditioner(mtp_hidden)
        slots = torch.cat((a.unsqueeze(-2), t1.unsqueeze(-2), masks), dim=-2).flatten(1, 2)
        return self.slot_input_norm(slots)

    @torch.no_grad()
    def _record_native_step(self, hidden, teacher, labels, keep):
        ce = tv = hidden.new_zeros((), dtype=torch.float32)
        if hidden.is_cuda and hidden.dtype in (torch.bfloat16, torch.float16):
            from deepspec.modeling.mtp.fused_loss import paired_token_losses

            hidden = hidden.flatten(0, 1)
            teacher = teacher.flatten(0, 1)
            labels = labels.flatten()
            valid = keep.flatten()
            # The tiled loss keeps two low-precision projections, without full
            # FP32 probability tensors. Batch more rows per vocabulary GEMM.
            rows_per_chunk = min(256, 4 * self.config.loss_chunk_anchors)
            for start in range(0, labels.numel(), rows_per_chunk):
                span = slice(start, start + rows_per_chunk)
                pair = torch.cat((hidden[span], teacher[span]))
                ce_rows, tv_rows = paired_token_losses(self.compute_logits(pair), labels[span])
                ce = ce + (ce_rows * valid[span]).sum()
                tv = tv + (tv_rows * valid[span]).sum()
        else:
            for start in range(0, labels.size(1), self.config.loss_chunk_anchors):
                span = slice(start, start + self.config.loss_chunk_anchors)
                logits = self.compute_logits(hidden[:, span])
                reference = self.compute_logits(teacher[:, span])
                ce = ce + (token_ce(logits, labels[:, span]) * keep[:, span]).sum()
                tv = tv + (total_variation(logits, reference) * keep[:, span]).sum()
        count = keep.sum()
        add_metric("ce@1", ce, den=count)
        add_metric("tv_loss@0", tv, den=count)
        add_metric("accept_rate@0", count - tv, den=count)

    def forward(self, input_ids, target_hidden_states, loss_mask, target_last_hidden_states,
                mtp_hidden_states):
        batch, length = input_ids.shape
        pos = torch.arange(length, device=input_ids.device)
        sampler_mask = loss_mask * (pos > 0)
        anchors, keep = sample_anchor_positions(
            seq_len=length, loss_mask=sampler_mask, num_anchors=self.num_anchors,
            device=input_ids.device, padding_multiple=self.anchor_padding_multiple,
            candidate_mask_fn=self.anchor_candidate_mask,
        )
        rows = torch.arange(batch, device=input_ids.device)[:, None]
        hidden = mtp_hidden_states[rows, anchors]
        t1_pos = (anchors + 1).clamp_max(length - 1)
        self._record_native_step(hidden, target_last_hidden_states[rows, anchors],
                                 input_ids[rows, t1_pos], keep)
        window_mode = "query" if self.config.layer_types[0] == "sliding_attention" else "anchor"
        mask = create_dspark_attention_mask(
            anchor_positions=anchors, block_keep_mask=keep, seq_len=length,
            block_size=self.block_size, context_window=self.config.context_window,
            window_mode=window_mode, device=input_ids.device,
        )
        position_ids = torch.cat((pos.expand(batch, -1), create_position_ids(anchors, self.block_size)), 1)
        if self.config.layout == "hidden":
            projected = self.fc(target_hidden_states)
            predecessor = (anchors - 1).clamp_min(0)
            output = self._run_layers(
                position_ids=position_ids,
                attention_mask=mask,
                noise_embedding=self._slot_inputs(
                    input_ids, anchors, keep, hidden, prev_projected=projected[rows, predecessor],
                ),
                target_hidden_states=self.hidden_norm(projected),
            )
        else:
            output = self._forward_backbone(
                position_ids=position_ids,
                attention_mask=mask,
                noise_embedding=self._slot_inputs(input_ids, anchors, keep, hidden),
                target_hidden_states=target_hidden_states,
            )
        return self._supervise_blocks(input_ids, loss_mask, target_last_hidden_states,
                                      output, t1_pos, keep, sampler_mask=sampler_mask)
