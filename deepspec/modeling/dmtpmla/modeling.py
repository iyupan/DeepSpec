"""DMTP with PanGu-style kv_cat sharing and a fixed prefix window per anchor."""

from copy import copy

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from deepspec.modeling.dmtp.qwen3.modeling import QwenDMTP7Layer
from deepspec.modeling.dmtp_residual.modeling import DraftRotaryEmbedding
from deepspec.modeling.dmtpswa.modeling import QwenDMTPSWAModel
from deepspec.modeling.dspark.qwen3.modeling import DraftAttention, apply_rotary_pos_emb

from .config import MLA_FIELDS


class KVCompression(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rank = config.kv_lora_rank
        self.down = nn.Linear(config.hidden_size, self.rank + config.qk_rope_head_dim, bias=False)
        self.norm = Qwen3RMSNorm(self.rank, eps=config.rms_norm_eps)

    def forward(self, hidden):
        packed = self.down(hidden)
        return self.norm(packed[..., :self.rank]), packed[..., self.rank:]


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
                past_key_values=None, **kwargs):
        if past_key_values is not None:
            raise ValueError("DMTPMLA training expects a full context without a KV cache")
        cfg = self.config
        heads = self.num_attention_heads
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
        output, weights = self._attend(q, k, v, attention_mask, **kwargs)
        return self.o_proj(output.flatten(2)), weights


class QwenDMTPMLALayer(QwenDMTP7Layer):
    attention_cls = DMTPMLAAttention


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

    def _run_layers(self, *, target_hidden_states, **kwargs):
        shared = self.context_kv(target_hidden_states)
        return super()._run_layers(target_hidden_states=shared, **kwargs)

    def apply_resume_config(self, requested):
        for name in MLA_FIELDS:
            if getattr(self.config, name) != getattr(requested, name):
                raise ValueError(f"DMTPMLA checkpoint differs in {name}")
        super().apply_resume_config(requested)
