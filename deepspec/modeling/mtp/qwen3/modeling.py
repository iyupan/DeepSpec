import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP, Qwen3PreTrainedModel, Qwen3RMSNorm, Qwen3RotaryEmbedding,
)

from deepspec.modeling.mtp.loss import project_step
from .attention import MTPAttention, causal_prefix_mask


class Qwen3MTP7Model(Qwen3PreTrainedModel):
    # Only the teacher's post-final-norm hidden is consumed.
    target_layer_ids = None

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
        self.lm_head = nn.Linear(width, config.vocab_size, bias=False)
        self.prev_norm = Qwen3RMSNorm(width, eps=config.rms_norm_eps)
        self.emb_norm = Qwen3RMSNorm(width, eps=config.rms_norm_eps)
        self.prev_proj = nn.Linear(2 * width, width, bias=False)
        self.input_norm = Qwen3RMSNorm(width, eps=config.rms_norm_eps)
        self.attention = MTPAttention(config, layer_idx=0)
        self.mlp_norm = Qwen3RMSNorm(width, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)
        self.output_norm = Qwen3RMSNorm(width, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.post_init()
        self.set_embedding_head_trainable(False)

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
        fused = self.prev_proj(torch.cat((self.prev_norm(previous), embedding), dim=-1))
        rotary = self.rotary_emb(fused, positions)
        update, source = self.attention(self.input_norm(fused), rotary, history, mask)
        hidden = fused + update
        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return self.output_norm(hidden), source

    def forward(self, input_ids, target_last_hidden_states, loss_mask, attention_mask):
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
            sums.append(project_step(
                self.lm_head, previous, teacher[:, step:step + length], labels, valid,
                self.config.loss_chunk_tokens,
            ))
            counts.append(valid.sum(dtype=torch.float32))
        return torch.stack(sums, dim=1), torch.stack(counts)
