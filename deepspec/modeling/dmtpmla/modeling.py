"""DMTP with PanGu-style kv_cat sharing and a fixed prefix window per anchor."""

from copy import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from deepspec.modeling.dmtp.qwen3.modeling import QwenDMTP7Layer
from deepspec.modeling.dmtp_residual.modeling import DraftRotaryEmbedding
from deepspec.modeling.dmtpswa.modeling import QwenDMTPSWAModel
from deepspec.modeling.dspark.qwen3.modeling import DraftAttention, apply_rotary_pos_emb

from .config import MLA_FIELDS
from .fast_ops import (
    fused_prep_qkv,
    fused_residual_rms_norm,
    fused_rms_norm,
    fused_rotate_context_pe,
    fused_slot_conv_2tap,
    fused_swiglu,
    run_flex_attention_with_sink,
)


def _use_cuda_fast_path(hidden_states, config, attention_mask, past_key_values=None) -> bool:
    return (
        hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and config._attn_implementation == "flex_attention"
        and isinstance(attention_mask, BlockMask)
        and past_key_values is None
        and not torch.compiler.is_compiling()
    )


class KVCompression(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rank = config.kv_lora_rank
        self.down = nn.Linear(config.hidden_size, self.rank + config.qk_rope_head_dim, bias=False)
        self.norm = Qwen3RMSNorm(self.rank, eps=config.rms_norm_eps)

    def forward(self, hidden):
        packed = self.down(hidden)
        latent_raw = packed[..., :self.rank]
        if hidden.is_cuda and hidden.dtype in (torch.bfloat16, torch.float16) and not torch.compiler.is_compiling():
            latent = fused_rms_norm(latent_raw, self.norm.weight, self.norm.variance_epsilon)
        else:
            latent = self.norm(latent_raw)
        return latent, packed[..., self.rank:]


class DMTPMLAAttention(DraftAttention):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.num_attention_heads = heads = config.num_attention_heads
        self.num_key_value_groups = 1  # FlexAttention receives expanded per-head K/V.
        self.scaling = config.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.sliding_window = config.context_window
        self.attention_sink_bias = nn.Parameter(torch.zeros(heads))
        self.q_down = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = Qwen3RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_up = nn.Linear(config.q_lora_rank, heads * config.head_dim, bias=False)
        self.slot_kv = KVCompression(config)
        self.kv_up = nn.Linear(config.kv_lora_rank, heads * (config.qk_nope_head_dim + config.v_head_dim),
                               bias=False)
        self.o_proj = nn.Linear(heads * config.v_head_dim, config.hidden_size, bias=False)

    def forward(self, hidden_states, target_hidden_states, position_embeddings, attention_mask,
                past_key_values=None, pre_rotated_context=False, **kwargs):
        if past_key_values is not None:
            raise ValueError("DMTPMLA training expects a full context without a KV cache")
        cfg = self.config
        heads = self.num_attention_heads
        if pre_rotated_context and _use_cuda_fast_path(hidden_states, cfg, attention_mask, past_key_values):
            ctx_latent, ctx_pe_rot = target_hidden_states
            cos_q, sin_q = position_embeddings
            q_raw = self.q_up(fused_rms_norm(self.q_down(hidden_states), self.q_norm.weight, self.q_norm.variance_epsilon))
            slot_latent, slot_pe = self.slot_kv(hidden_states)
            kv_raw = self.kv_up(torch.cat((ctx_latent, slot_latent), dim=1))
            q, k, v = fused_prep_qkv(
                q_raw, kv_raw, ctx_pe_rot, slot_pe, cos_q, sin_q,
                heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim,
            )
            attended = run_flex_attention_with_sink(
                q, k, v, attention_mask, scale=self.scaling, sink_bias=self.attention_sink_bias,
            )
            return self.o_proj(attended), None

        q = self.q_up(self.q_norm(self.q_down(hidden_states))).unflatten(-1, (heads, cfg.head_dim))
        q_nope, q_pe = q.transpose(1, 2).split((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), -1)
        ctx_latent, ctx_pe = target_hidden_states
        slot_latent, slot_pe = self.slot_kv(hidden_states)
        latent = torch.cat((ctx_latent, slot_latent), dim=1)
        k_pe = torch.cat((ctx_pe, slot_pe), dim=1).unsqueeze(1)
        q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, *position_embeddings)

        # Expand before attention for FlexAttention training. This is equivalent to
        # absorbing K-up into Q and applying V-up after the weighted latent sum.
        kv = self.kv_up(latent).unflatten(-1, (heads, -1)).transpose(1, 2)
        k_nope, v = kv.split((cfg.qk_nope_head_dim, cfg.v_head_dim), -1)
        q = torch.cat((q_nope, q_pe.to(q.dtype)), dim=-1)
        k = torch.cat((k_nope, k_pe.to(kv.dtype).expand(-1, heads, -1, -1)), dim=-1)
        output, weights = self._attend(q, k, v.contiguous(), attention_mask, **kwargs)
        return self.o_proj(output.flatten(2)), weights


def _fast_slot_conv_prepare(conv, states):
    if conv.taps != 2 or conv.width < 2:
        return conv.prepare(states)
    bsz, q_len = states.shape[:2]
    nb = q_len // conv.width
    delta = F.linear(states, conv.delta_weight).view(bsz, nb, conv.width, 2, conv.taps, conv.groups)
    k0 = conv.base_kernel[0].view(conv.taps, conv.groups, conv.group_size)
    prepared = fused_slot_conv_2tap(
        states.view(bsz, nb, conv.width, conv.groups, conv.group_size),
        k0[0], k0[1], delta[:, :, :, 0, 0], delta[:, :, :, 0, 1],
    ).view(bsz, q_len, -1)
    return prepared, delta[:, :, :, 1]


def _fast_slot_conv_finish(conv, states, coeff):
    if conv.taps != 2 or conv.width < 2:
        return conv.finish(states, coeff)
    bsz, q_len = states.shape[:2]
    nb = q_len // conv.width
    k1 = conv.base_kernel[1].view(conv.taps, conv.groups, conv.group_size)
    return fused_slot_conv_2tap(
        states.view(bsz, nb, conv.width, conv.groups, conv.group_size),
        k1[0], k1[1], coeff[:, :, :, 0], coeff[:, :, :, 1],
    ).view(bsz, q_len, -1)


class QwenDMTPMLALayer(QwenDMTP7Layer):
    attention_cls = DMTPMLAAttention

    def forward(self, hidden_states, target_hidden_states, past_key_value=None,
                pre_rotated_context=False, **kwargs):
        attention_mask = kwargs.get("attention_mask")
        if (
            pre_rotated_context
            and _use_cuda_fast_path(hidden_states, self.self_attn.config, attention_mask, past_key_value)
            and isinstance(self.attention_output_norm, Qwen3RMSNorm)
            and isinstance(self.mlp_output_norm, Qwen3RMSNorm)
        ):
            eps = self.input_layernorm.variance_epsilon
            normed = fused_rms_norm(hidden_states, self.input_layernorm.weight, eps)
            prepared, coeff = _fast_slot_conv_prepare(self.attention_conv, normed)
            attended, _ = self.self_attn(
                hidden_states=prepared,
                target_hidden_states=target_hidden_states,
                past_key_values=past_key_value,
                pre_rotated_context=True,
                **kwargs,
            )
            attended = _fast_slot_conv_finish(self.attention_conv, attended, coeff)
            hidden_states = fused_residual_rms_norm(
                hidden_states, attended, self.attention_output_norm.weight, self.attention_output_norm.variance_epsilon,
            )

            normed2 = fused_rms_norm(
                hidden_states, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon,
            )
            prepared2, coeff2 = _fast_slot_conv_prepare(self.mlp_conv, normed2)
            mlp_out = self.mlp.down_proj(fused_swiglu(self.mlp.gate_proj(prepared2), self.mlp.up_proj(prepared2)))
            update = _fast_slot_conv_finish(self.mlp_conv, mlp_out, coeff2)
            return fused_residual_rms_norm(
                hidden_states, update, self.mlp_output_norm.weight, self.mlp_output_norm.variance_epsilon,
            )
        return super().forward(
            hidden_states=hidden_states,
            target_hidden_states=target_hidden_states,
            past_key_value=past_key_value,
            **kwargs,
        )


class QwenDMTPMLAModel(QwenDMTPSWAModel):
    decoder_layer_cls = QwenDMTPMLALayer
    _no_split_modules = ["QwenDMTPMLALayer"]
    # PanGu's inclusive context row t corresponds to anchor - 1 here.
    window_mode = "anchor"

    def __init__(self, config):
        super().__init__(config)
        rope_config = copy(config)
        rope_config.head_dim = config.qk_rope_head_dim
        self.rotary_emb = DraftRotaryEmbedding(rope_config)
        self.context_kv = KVCompression(config)
        self.post_init()

    def _run_layers(self, *, position_ids, attention_mask=None, noise_embedding=None,
                    target_hidden_states=None, past_key_values=None, use_cache=False, **kwargs):
        ctx_latent, ctx_pe = self.context_kv(target_hidden_states)
        if _use_cuda_fast_path(noise_embedding, self.config, attention_mask, past_key_values) and not use_cache:
            cos, sin = self.rotary_emb(noise_embedding, position_ids)
            ctx_len = ctx_latent.size(1)
            q_len = noise_embedding.size(1)
            ctx_pe_rot = fused_rotate_context_pe(
                ctx_pe, cos[:, :ctx_len].unsqueeze(1), sin[:, :ctx_len].unsqueeze(1), ctx_latent.dtype,
            )
            q_pos = (cos[:, -q_len:].unsqueeze(1), sin[:, -q_len:].unsqueeze(1))
            hidden_states = noise_embedding
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states=hidden_states,
                    target_hidden_states=(ctx_latent, ctx_pe_rot),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    use_cache=False,
                    position_embeddings=q_pos,
                    pre_rotated_context=True,
                    **kwargs,
                )
            return fused_rms_norm(hidden_states, self.norm.weight, self.norm.variance_epsilon)
        return super()._run_layers(
            position_ids=position_ids,
            attention_mask=attention_mask,
            noise_embedding=noise_embedding,
            target_hidden_states=(ctx_latent, ctx_pe),
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )

    def apply_resume_config(self, requested):
        for name in MLA_FIELDS:
            if getattr(self.config, name) != getattr(requested, name):
                raise ValueError(f"DMTPMLA checkpoint differs in {name}")
        super().apply_resume_config(requested)
