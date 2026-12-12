"""Compiled CUDA BF16/FP16 fast-path helpers for DMTPMLA training."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import AuxRequest, flex_attention
from transformers.models.qwen3.modeling_qwen3 import rotate_half


def _rms_norm_impl(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    return weight * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


@torch.compile(dynamic=True)
def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _rms_norm_impl(x, weight, eps)


@torch.compile(dynamic=True)
def fused_residual_rms_norm(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return residual + _rms_norm_impl(x, weight, eps)


@torch.compile(dynamic=True)
def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


@torch.compile(dynamic=True)
def fused_rotate_context_pe(
    ctx_pe: torch.Tensor, cos_c: torch.Tensor, sin_c: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    cp = ctx_pe.unsqueeze(1)
    return ((cp * cos_c) + (rotate_half(cp) * sin_c)).to(out_dtype)


@torch.compile(dynamic=True)
def fused_prep_qkv(
    q_raw: torch.Tensor,
    kv_raw: torch.Tensor,
    ctx_pe_rot: torch.Tensor,
    slot_pe: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    heads: int,
    qk_nope: int,
    qk_rope: int,
    v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = q_raw.unflatten(-1, (heads, qk_nope + qk_rope)).transpose(1, 2)
    q_nope, q_pe = q.split((qk_nope, qk_rope), -1)
    q_pe = ((q_pe * cos_q) + (rotate_half(q_pe) * sin_q)).to(q.dtype)
    q_out = torch.cat((q_nope, q_pe), dim=-1)

    sp = slot_pe.unsqueeze(1)
    sp = ((sp * cos_q) + (rotate_half(sp) * sin_q)).to(kv_raw.dtype)
    k_pe = torch.cat((ctx_pe_rot, sp), dim=-2).expand(-1, heads, -1, -1)

    kv = kv_raw.unflatten(-1, (heads, qk_nope + v_dim)).transpose(1, 2)
    k_nope, v = kv.split((qk_nope, v_dim), -1)
    k_out = torch.cat((k_nope, k_pe), dim=-1)
    # Contiguous V avoids dynamic-stride slowdowns in Triton FlexAttention.
    return q_out, k_out, v.contiguous()


@torch.compile(dynamic=True)
def fused_sink_renorm(
    attn_out: torch.Tensor, lse: torch.Tensor, sink_bias: torch.Tensor
) -> torch.Tensor:
    # exp(lse) / (exp(lse) + exp(sink)) == sigmoid(lse - sink)
    scale = torch.sigmoid(lse - sink_bias.float().view(1, -1, 1)).unsqueeze(-1)
    return (attn_out * scale).to(attn_out.dtype).transpose(1, 2).flatten(2)


@torch.compile(dynamic=True)
def fused_slot_conv_2tap(
    blocks: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
    d0: torch.Tensor,
    d1: torch.Tensor,
) -> torch.Tensor:
    out0 = blocks * (k0 + d0.unsqueeze(-1))
    prev = torch.roll(blocks, shifts=1, dims=2)
    mask = (torch.arange(blocks.size(2), device=blocks.device) > 0).view(1, 1, -1, 1, 1)
    return out0 + torch.where(mask, prev * (k1 + d1.unsqueeze(-1)), 0)


@lru_cache(maxsize=2)
def _compiled_flex_attention(autotune: bool):
    if autotune:
        return torch.compile(flex_attention, dynamic=True, mode="max-autotune-no-cudagraphs")
    return torch.compile(flex_attention, dynamic=True)


def run_flex_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask,
    *,
    scale: float,
    sink_bias: torch.Tensor,
) -> torch.Tensor:
    # Autotune selects GPU-optimal forward/backward tile & warp configs for real head counts.
    autotune = q.size(1) >= 8
    attn_fn = _compiled_flex_attention(autotune)
    attn_out, aux = attn_fn(
        q,
        k,
        v,
        block_mask=attention_mask,
        enable_gqa=False,
        scale=scale,
        return_aux=AuxRequest(lse=True),
    )
    return fused_sink_renorm(attn_out, aux.lse, sink_bias)
