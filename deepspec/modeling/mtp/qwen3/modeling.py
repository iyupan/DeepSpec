import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import initialization as init
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP, Qwen3PreTrainedModel, Qwen3RMSNorm, Qwen3RotaryEmbedding,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding

from deepspec.modeling.mtp.loss import project_step
from .attention import MTPAttention, NativeMTPAttention, causal_prefix_mask
from .config import MTP7Config


class NativeTextRotaryEmbedding(Qwen3_5TextRotaryEmbedding):
    def forward(self, x, position_ids):
        # The training dtype cast (including FSDP's buffer cast) can round the
        # frequencies before positions are multiplied into them. Restore the
        # original FP32 frequencies from the native config before use.
        if self.inv_freq.dtype != torch.float32:
            fresh = Qwen3_5TextRotaryEmbedding(self.config, device=x.device)
            self.inv_freq = fresh.inv_freq
            self.original_inv_freq = fresh.original_inv_freq
            self.max_seq_len_cached = self.original_max_seq_len
        return super().forward(x, position_ids)


class Qwen3MTP7Model(Qwen3PreTrainedModel):
    config_class = MTP7Config
    # Only the teacher's post-final-norm hidden is consumed.
    target_layer_ids = None

    def __init__(self, config, *, include_vocab_tables=True):
        super().__init__(config)
        width = config.hidden_size
        if include_vocab_tables:
            self.embed_tokens = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
            self.lm_head = nn.Linear(width, config.vocab_size, bias=False)
        else:
            # The frozen capture path binds the teacher embedding and returns hidden rows.
            self.embed_tokens = nn.Identity()
            self.lm_head = nn.Identity()
        self.native_qwen_mtp = getattr(config, "native_qwen_mtp", False)
        norm = Qwen3_5RMSNorm if self.native_qwen_mtp else Qwen3RMSNorm
        attention = NativeMTPAttention if self.native_qwen_mtp else MTPAttention
        rotary = NativeTextRotaryEmbedding if self.native_qwen_mtp else Qwen3RotaryEmbedding
        self.prev_norm = norm(width, eps=config.rms_norm_eps)
        self.emb_norm = norm(width, eps=config.rms_norm_eps)
        self.prev_proj = nn.Linear(2 * width, width, bias=False)
        self.input_norm = norm(width, eps=config.rms_norm_eps)
        self.attention = attention(config, layer_idx=0)
        self.mlp_norm = norm(width, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)
        self.output_norm = norm(width, eps=config.rms_norm_eps)
        self.rotary_emb = rotary(config)
        self.post_init()
        self.set_embedding_head_trainable(False)

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3_5RMSNorm):
            # Native Qwen norms apply (1 + weight).
            init.zeros_(module.weight)

    @torch.no_grad()
    def initialize_embeddings_and_head(self, *, embed_tokens, lm_head, freeze=True):
        self.embed_tokens.weight.copy_(embed_tokens.weight)
        self.lm_head.weight.copy_(lm_head.weight)
        self.set_embedding_head_trainable(not freeze)

    def set_embedding_head_trainable(self, trainable):
        self.embed_tokens.requires_grad_(trainable)
        self.lm_head.requires_grad_(trainable)

    def draft_step(self, previous, tokens, positions, history, mask):
        embedding = self.emb_norm(self.embed_tokens(tokens))
        previous = self.prev_norm(previous)
        inputs = (embedding, previous) if self.native_qwen_mtp else (previous, embedding)
        fused = self.prev_proj(torch.cat(inputs, dim=-1))
        rotary = self.rotary_emb(fused, positions)
        update, source = self.attention(self.input_norm(fused), rotary, history, mask)
        hidden = fused + update
        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return self.output_norm(hidden), source

    def forward(self, input_ids, target_last_hidden_states, loss_mask, attention_mask, cache_vocab_loss=False):
        # The collators put one document in each row and pad on the right.
        steps = self.config.num_mtp_steps
        length = max(1, input_ids.size(1) - 2)
        ids = F.pad(input_ids, (0, steps + 1))
        valid_tokens = F.pad(attention_mask.bool() & loss_mask.bool(), (0, steps + 1))
        teacher = target_last_hidden_states.detach()
        previous = teacher[:, :length]
        mask = causal_prefix_mask(length, ids.device)
        positions = torch.arange(length, device=ids.device)[None, :]
        valid = valid_tokens[:, 1:1 + length]
        sums, counts = [], []
        # Keep at most 4K vocabulary rows per step for backward. Longer
        # sequences use the existing chunked, checkpointed loss.
        cached_teacher = None
        if (cache_vocab_loss and teacher.is_cuda
                and not self.lm_head.weight.requires_grad
                and teacher.dtype in (torch.bfloat16, torch.float16)
                and input_ids.numel() <= 4096):
            from deepspec.modeling.mtp.fused_loss import CachedTeacherProjection
            cached_teacher = CachedTeacherProjection(
                self.lm_head, teacher, valid & valid_tokens[:, 2:2 + length],
            )
        history = ()
        for step in range(1, steps + 1):
            # The token stream leads the RoPE (previous-hidden) stream by one.
            tokens = ids[:, step:step + length]
            previous, source = checkpoint(
                self.draft_step, previous, tokens, positions + step - 1, history, mask,
                use_reentrant=False,
            )
            history = (*history, source)
            valid = valid & valid_tokens[:, step + 1:step + 1 + length]
            labels = ids[:, step + 1:step + 1 + length]
            if cached_teacher is None:
                step_sums = project_step(
                    self.lm_head, previous, teacher[:, step:step + length], labels, valid,
                    self.config.loss_chunk_tokens,
                )
            else:
                step_sums = cached_teacher.project_step(self.lm_head, previous, labels, valid, step)
            sums.append(step_sums)
            counts.append(valid.sum(dtype=torch.float32))
        return torch.stack(sums, dim=1), torch.stack(counts)
