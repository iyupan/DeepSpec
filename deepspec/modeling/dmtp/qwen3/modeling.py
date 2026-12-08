"""DMTP7 blocks on the Qwen DSpark attention backend."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from deepspec.modeling.dflash2.selector import CandidateSelector, Qwen3SelectorModel
from deepspec.modeling.dspark.common import (
    create_dspark_attention_mask, create_position_ids, sample_anchor_positions,
)
from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkDecoderLayer

from .config import resolve_layout


class SlotConv(nn.Module):
    """Two causal filters per branch, with channel kernels and group-shared deltas."""

    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.width = config.block_size
        self.taps = config.conv_kernel_size
        self.group_size = config.conv_group_size
        if min(self.width, self.taps, self.group_size) < 1 or hidden % self.group_size:
            raise ValueError("Invalid slot convolution dimensions")
        self.groups = hidden // self.group_size
        kernel = torch.zeros(2, self.taps, hidden)
        kernel[:, 0] = 1
        self.base_kernel = nn.Parameter(kernel)
        self.delta_weight = nn.Parameter(torch.zeros(2 * self.taps * self.groups, hidden))

    def _filter(self, states, delta, side):
        blocks = states.reshape(states.size(0), -1, self.width, self.groups, self.group_size)
        kernel = self.base_kernel[side].reshape(self.taps, self.groups, self.group_size)
        out = blocks * (kernel[0] + delta[:, :, :, 0, :, None])
        for tap in range(1, min(self.taps, self.width)):
            contribution = blocks[:, :, :-tap] * (kernel[tap] + delta[:, :, tap:, tap, :, None])
            out = out + F.pad(contribution, (0, 0, 0, 0, tap, 0))
        return out.reshape_as(states)

    def prepare(self, states):
        delta = F.linear(states, self.delta_weight).reshape(
            states.size(0), -1, self.width, 2, self.taps, self.groups
        )
        return self._filter(states, delta[:, :, :, 0], 0), delta[:, :, :, 1]

    def finish(self, states, delta):
        return self._filter(states, delta, 1)


class QwenDMTP7Layer(Qwen3DSparkDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.attention_conv = SlotConv(config)
        self.mlp_conv = SlotConv(config)
        if getattr(config, "sandwich_norm", False):
            self.attention_output_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.mlp_output_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.attention_output_norm = nn.Identity()
            self.mlp_output_norm = nn.Identity()

    def forward(self, hidden_states, target_hidden_states, past_key_value=None, **kwargs):
        prepared, coeff = self.attention_conv.prepare(self.input_layernorm(hidden_states))
        attended, _ = self.self_attn(
            hidden_states=prepared, target_hidden_states=target_hidden_states,
            past_key_values=past_key_value, **kwargs,
        )
        attended = self.attention_conv.finish(attended, coeff)
        hidden_states = hidden_states + self.attention_output_norm(attended)
        prepared, coeff = self.mlp_conv.prepare(self.post_attention_layernorm(hidden_states))
        update = self.mlp_conv.finish(self.mlp(prepared), coeff)
        return hidden_states + self.mlp_output_norm(update)


class Qwen3DMTP7Model(Qwen3SelectorModel):
    decoder_layer_cls = QwenDMTP7Layer
    _no_split_modules = ["QwenDMTP7Layer"]

    def __init__(self, config):
        config.layout = resolve_layout(config)
        super().__init__(config)
        hidden = config.hidden_size
        self.selector = CandidateSelector(config) if getattr(config, "use_selector", False) else None
        self.loss_chunk_anchors = getattr(config, "loss_chunk_anchors", 8)
        if self.loss_chunk_anchors < 1:
            raise ValueError("loss_chunk_anchors must be positive")
        self.prev_norm = Qwen3RMSNorm(hidden, eps=config.rms_norm_eps)
        self.emb_norm = Qwen3RMSNorm(hidden, eps=config.rms_norm_eps)
        self.prev_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.slot_input_norm = (
            Qwen3RMSNorm(hidden, eps=config.rms_norm_eps)
            if getattr(config, "slot_input_norm", False) else nn.Identity()
        )
        self.post_init()
        if getattr(config, "slot_input_norm", False):
            nn.init.constant_(self.slot_input_norm.weight, 0.002)
        if getattr(config, "sandwich_norm", False):
            # Initial post-norm gains from the PanGu DMTP7 SFT recipe.
            for layer in self.layers:
                nn.init.constant_(layer.attention_output_norm.weight, 0.04364)
                nn.init.constant_(layer.mlp_output_norm.weight, 0.03086)
        if self.markov_head is not None:
            nn.init.zeros_(self.markov_head.markov_w2.weight)

    def _fuse_projected(self, projected, successor_ids):
        teacher = self.prev_norm(projected)
        anchor = self.emb_norm(self.embed_tokens(successor_ids))
        return self.prev_proj(torch.cat((teacher, anchor), dim=-1))

    def _context_and_first(self, target_hidden, successor_ids, first_index):
        projected = self.fc(target_hidden)
        if self.config.layout == "hidden":
            first = self._fuse_projected(projected[first_index], successor_ids[first_index])
            return self.hidden_norm(projected), first
        fused = self._fuse_projected(projected, successor_ids)
        return self.hidden_norm(fused), fused[first_index]

    def _slot_inputs(self, first):
        mask = self.embed_tokens.weight[self.mask_token_id].expand(
            *first.shape[:-1], self.block_size - 1, first.size(-1)
        )
        slots = torch.cat((first.unsqueeze(-2), mask), dim=-2).flatten(1, 2)
        return self.slot_input_norm(slots)

    def forward(self, input_ids, target_hidden_states, loss_mask, target_last_hidden_states):
        # Anchor zero lacks a predecessor. Exclude it from both sampling and metrics.
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        return super().forward(input_ids, target_hidden_states, loss_mask * (positions > 0),
                               target_last_hidden_states)

    def _training_blocks(self, input_ids, target_hidden_states, loss_mask):
        batch, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device)
        anchors, keep = sample_anchor_positions(
            seq_len=length, loss_mask=loss_mask,
            num_anchors=self.num_anchors, device=input_ids.device,
        )
        # Sampling puts all valid anchors first. Drop buckets containing only padding
        # before attention, slot convolutions and the vocabulary projections.
        if not torch.compiler.is_compiling() and anchors.size(1) > 64:
            valid = max(1, int(keep.sum(dim=1).max().item()))
            bucket_end = ((valid + 63) // 64) * 64
            anchors = anchors[:, :bucket_end]
            keep = keep[:, :bucket_end]
        # The last context row has no successor and is invisible to every query.
        successor_ids = torch.cat((input_ids[:, 1:], input_ids[:, -1:]), dim=1)
        rows = torch.arange(batch, device=input_ids.device)[:, None]
        predecessor = (anchors - 1).clamp_min(0)
        context, first = self._context_and_first(target_hidden_states, successor_ids, (rows, predecessor))
        # Keep the original anchors for labels. Only the context boundary and slot RoPE move.
        slot_starts = predecessor if self.config.layout == "predecessor" else anchors
        position_ids = torch.cat((
            positions.expand(batch, -1), create_position_ids(slot_starts, self.block_size)
        ), dim=1)
        mask = create_dspark_attention_mask(
            anchor_positions=slot_starts, block_keep_mask=keep, seq_len=length,
            block_size=self.block_size, device=input_ids.device,
        )
        output = self._run_layers(
            noise_embedding=self._slot_inputs(first), target_hidden_states=context,
            position_ids=position_ids, attention_mask=mask,
        )
        return output, anchors, keep

    def forward_draft_block(self, output_ids, position_ids, start, target_hidden_states, cache):
        """Commit real context through start-1, discard the seven speculative slot K/Vs."""
        cached = cache.get_seq_length()
        successor_ids = output_ids[:, cached + 1:start + 1]
        if successor_ids.size(1) != target_hidden_states.size(1) or not successor_ids.size(1):
            raise ValueError("Each new teacher row must have one committed successor")
        context, first = self._context_and_first(target_hidden_states, successor_ids, (slice(None), slice(-1, None)))
        block_positions = position_ids[:, cached:start + self.block_size]
        attention_mask = None
        if self.config.layout == "predecessor":
            # Keep the last real K/V for the next round, but hide it during this proposal.
            # Slot 0 reuses that row at its original position with the draft projections.
            block_positions = torch.cat((position_ids[:, cached:start],
                                         position_ids[:, start - 1:start - 1 + self.block_size]), dim=1)
            attention_mask = context.new_zeros(1, 1, 1, start + self.block_size)
            attention_mask[..., start - 1] = -torch.inf
        output = self._run_layers(
            target_hidden_states=context,
            noise_embedding=self._slot_inputs(first),
            position_ids=block_positions,
            attention_mask=attention_mask, past_key_values=cache, use_cache=True, is_causal=False,
        )
        cache.crop(start)
        return output

    def apply_resume_config(self, requested):
        if resolve_layout(requested) != self.config.layout:
            raise ValueError(f"Checkpoint uses DMTP7 layout {self.config.layout!r}. Use a new EXP_NAME to switch layouts.")
        if getattr(requested, "use_selector", False) != (self.selector is not None):
            raise ValueError("DMTP7 use_selector differs from the checkpoint. Use a new EXP_NAME to switch heads.")
        if self.selector is not None:
            super().apply_resume_config(requested)
            self.loss_chunk_anchors = requested.loss_chunk_anchors
        # A runtime memory/speed choice. Older checkpoints lack this field.
        self.config.cache_vocab_loss = getattr(requested, "cache_vocab_loss", False)

    def _align_target_hidden(self, target_last_hidden_states, target_pred_indices):
        if (getattr(self.config, "cache_vocab_loss", False)
                and (self.selector is None or self.config.draft_tv_weight > 0)
                and target_last_hidden_states.is_cuda
                and target_last_hidden_states.dtype in (torch.bfloat16, torch.float16)
                and 0 < target_pred_indices.numel() <= 4096
                and not torch.compiler.is_compiling()):
            from deepspec.modeling.mtp.fused_loss import BlockTeacherProjection

            return BlockTeacherProjection(self.lm_head, target_last_hidden_states, target_pred_indices)
        return super()._align_target_hidden(target_last_hidden_states, target_pred_indices)

    def _chunk_loss_sums(self, hidden, teacher, previous, labels, mask, teacher_rows=None):
        # Project all slot rows together so a frozen head uses one GEMM per chunk.
        logits = self.compute_logits(hidden.flatten(0, -2)).unflatten(0, labels.shape)
        if self.markov_head is not None:
            logits = self.markov_head.apply_block_logits(logits, token_ids=previous, hidden_states=hidden)
        if teacher_rows is None:
            logits = logits.float()
            with torch.no_grad():
                teacher_probs = (
                    self.compute_logits(teacher.flatten(0, -2)).float().softmax(-1).unflatten(0, labels.shape)
                )
            ce = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), reduction="none").view_as(mask)
            tv = (logits.softmax(-1) - teacher_probs).abs().sum(-1) * 0.5
        else:
            ce, tv = teacher.token_losses(logits, teacher_rows, labels)
        confidence = self.predict_confidence_step(hidden, previous)
        bce = torch.zeros_like(tv) if confidence is None else F.binary_cross_entropy_with_logits(
            confidence, (1 - tv.detach()).clamp(0, 1), reduction="none",
        )
        return torch.stack([(value * mask).sum((0, 1)) for value in (ce, tv, bce)])

    # PyTorch 2.9 Dynamo cannot lift Markov embedding weights into this nested
    # checkpoint after the metrics graph break. The attention backbone stays compiled.
    @torch.compiler.disable
    def _project_blocks(self, output_hidden_4d, aligned_target_hidden, prev_token_ids,
                        target_ids, eval_mask, block_keep_mask):
        if self.selector is not None:
            return super()._project_blocks(output_hidden_4d, aligned_target_hidden, prev_token_ids,
                                           target_ids, eval_mask, block_keep_mask)
        cached = not torch.is_tensor(aligned_target_hidden)
        sums = 0
        for start in range(0, eval_mask.size(1), self.loss_chunk_anchors):
            span = slice(start, start + self.loss_chunk_anchors)
            hidden = output_hidden_4d[:, span]
            ids = prev_token_ids[:, span], target_ids[:, span], eval_mask[:, span]
            if cached:
                chunk = self._chunk_loss_sums(hidden, aligned_target_hidden, *ids,
                                              teacher_rows=aligned_target_hidden.rows[:, span])
            else:
                chunk = checkpoint(self._chunk_loss_sums, hidden, aligned_target_hidden[:, span],
                                   *ids, use_reentrant=False)
            sums = sums + chunk
        return sums, eval_mask.sum((0, 1)).float()
