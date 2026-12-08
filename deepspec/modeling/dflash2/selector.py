import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel
from deepspec.utils.sampling import sample_tokens
from .config import LOSS_WEIGHTS
from .loss import chunk_loss


class CandidateSelector(nn.Module):
    """Rescore draft candidates using the slot hidden state and its predecessor token."""

    def __init__(self, config):
        super().__init__()
        self.predecessor = nn.Embedding(config.vocab_size, config.selector_rank)
        self.successor = nn.Embedding(config.vocab_size, config.selector_rank)
        self.projection = nn.Linear(
            config.hidden_size, config.selector_rank, bias=False
        )

    def forward(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        previous: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        context = self.projection(hidden) * self.predecessor(previous)
        transition = (context.unsqueeze(-2) * self.successor(candidates)).sum(-1)
        return logits.gather(-1, candidates) + transition


class Qwen3SelectorModel(Qwen3DSparkModel):
    """Shared candidate loss and sequential proposal sampling for Qwen drafts."""

    def apply_resume_config(self, requested):
        for name in (
            "target_layer_ids",
            "block_size",
            "mask_token_id",
            "num_hidden_layers",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
        ):
            if getattr(self.config, name) != getattr(requested, name):
                raise ValueError(f"{type(self).__name__}: {name} differs from the checkpoint")
        for name in (
            *LOSS_WEIGHTS,
            "selector_top_k",
            "selector_miss_policy",
            "position_weighting",
            "dpace_alpha",
            "loss_decay_gamma",
            "num_anchors",
            "loss_chunk_anchors",
        ):
            setattr(self.config, name, getattr(requested, name))
        self.num_anchors = requested.num_anchors

    @torch.compiler.disable
    def _project_blocks(
        self,
        output_hidden_4d,
        aligned_target_hidden,
        prev_token_ids,
        target_ids,
        eval_mask,
        block_keep_mask,
    ):
        if aligned_target_hidden is None and (
            self.config.draft_tv_weight or self.config.selector_tv_weight
        ):
            raise ValueError(
                "Teacher final hidden states are required for DFlash2 TV supervision"
            )
        chunk_size = self.config.loss_chunk_anchors
        cached_teacher = aligned_target_hidden is not None and not torch.is_tensor(aligned_target_hidden)
        terms = output_hidden_4d.new_zeros(4, dtype=torch.float32)
        stats = output_hidden_4d.new_zeros(4, dtype=torch.float32)
        slot_stats = stats.new_zeros((3, target_ids.size(-1)))
        for start in range(0, target_ids.size(1), chunk_size):
            span = slice(start, start + chunk_size)
            hidden = output_hidden_4d[:, span]
            inputs = (prev_token_ids[:, span], target_ids[:, span], eval_mask[:, span])
            if cached_teacher:
                local_terms, local_stats, local_slots = chunk_loss(
                    self, hidden, aligned_target_hidden, *inputs,
                    teacher_rows=aligned_target_hidden.rows[:, span],
                )
            else:
                teacher = None if aligned_target_hidden is None else aligned_target_hidden[:, span]
                local_terms, local_stats, local_slots = checkpoint(
                    chunk_loss, self, hidden, teacher, *inputs, use_reentrant=False,
                )
            terms = terms + local_terms
            stats = stats + local_stats
            slot_stats = slot_stats + local_slots
        return terms, stats, slot_stats

    def sample_draft_token_step(
        self, base_logits, *, prev_token_ids, temperature=0.0, hidden_states=None
    ):
        if self.selector is None:
            return super().sample_draft_token_step(
                base_logits, prev_token_ids=prev_token_ids, temperature=temperature, hidden_states=hidden_states
            )
        candidate_ids = base_logits.topk(self.config.selector_top_k, dim=-1).indices
        candidate_logits = self.selector(
            base_logits,
            hidden_states,
            prev_token_ids,
            candidate_ids,
        ).float()
        # The verifier needs the exact proposal distribution, including zero mass outside K.
        proposal_logits = candidate_logits.new_full(base_logits.shape, -torch.inf)
        proposal_logits.scatter_(-1, candidate_ids, candidate_logits)
        sampled = sample_tokens(proposal_logits.unsqueeze(1), temperature).squeeze(1)
        return sampled, proposal_logits

    def sample_draft_tokens(
        self, base_logits, *, first_prev_token_ids, temperature=0.0, hidden_states=None
    ):
        if self.selector is None:
            return super().sample_draft_tokens(
                base_logits, first_prev_token_ids=first_prev_token_ids,
                temperature=temperature, hidden_states=hidden_states,
            )
        if base_logits.size(1) == 0:
            return first_prev_token_ids.unsqueeze(1)[:, :0], base_logits

        previous = first_prev_token_ids
        sampled_tokens = []
        proposal_logits = []
        for slot in range(base_logits.size(1)):
            previous, scores = self.sample_draft_token_step(
                base_logits[:, slot],
                prev_token_ids=previous,
                temperature=temperature,
                hidden_states=hidden_states[:, slot],
            )
            sampled_tokens.append(previous)
            proposal_logits.append(scores)
        return torch.stack(sampled_tokens, dim=1), torch.stack(proposal_logits, dim=1)
