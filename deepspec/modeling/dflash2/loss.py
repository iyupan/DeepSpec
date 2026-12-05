import torch
import torch.distributed as dist
import torch.nn.functional as F

from deepspec.utils.metrics import add_metric
from .config import LOSS_WEIGHTS


@torch.no_grad()
def position_weights(ce, valid, config):
    if config.position_weighting == "fixed_exp":
        slots = torch.arange(ce.size(-1), device=ce.device, dtype=torch.float32)
        return valid * torch.exp(-slots / config.loss_decay_gamma)
    confidence = torch.exp(-ce.float())
    smoothed = config.dpace_alpha + (1 - config.dpace_alpha) * confidence
    prefix = torch.cumprod(torch.where(valid, smoothed, 1.0), dim=-1) * valid
    return prefix.flip([-1]).cumsum(-1).flip([-1]) * valid


def token_ce(logits, labels):
    loss = F.cross_entropy(
        logits.float().flatten(0, -2),
        labels.flatten(),
        reduction="none",
    )
    return loss.reshape_as(labels)


def total_variation(logits, target_logits):
    draft_probs = logits.float().softmax(dim=-1)
    target_probs = target_logits.float().softmax(dim=-1)
    return 0.5 * (draft_probs - target_probs).abs().sum(dim=-1)


def training_candidates(ids, labels, policy):
    hit = ids.eq(labels.unsqueeze(-1)).any(-1)
    if policy == "replace":
        last = torch.where(hit, ids[..., -1], labels)
        ids = torch.cat((ids[..., :-1], last.unsqueeze(-1)), dim=-1)
    indices = ids.eq(labels.unsqueeze(-1)).long().argmax(-1)
    return ids, indices, hit


def chunk_loss(model, hidden, teacher, previous, labels, valid):
    config = model.config
    draft_logits = model.compute_logits(hidden)
    draft_ce = token_ce(draft_logits, labels)
    weights = position_weights(draft_ce, valid, config)

    topk_ids = draft_logits.detach().topk(config.selector_top_k, dim=-1).indices
    candidate_ids, label_indices, topk_hit = training_candidates(
        topk_ids,
        labels,
        config.selector_miss_policy,
    )
    selector_weights = weights
    if config.selector_miss_policy == "strict":
        selector_weights = weights * topk_hit
    selector_logits = model.selector(draft_logits, hidden, previous, candidate_ids)
    selector_ce = token_ce(selector_logits, label_indices)

    draft_tv = selector_tv = draft_logits.new_zeros((), dtype=torch.float32)
    candidate_mass = torch.zeros_like(draft_tv)
    if config.draft_tv_weight or config.selector_tv_weight:
        with torch.no_grad():
            target_logits = model.compute_logits(teacher).float()
            # Coverage always describes the original inference candidates.
            topk_logsum = target_logits.gather(-1, topk_ids).logsumexp(-1)
            log_mass = topk_logsum - target_logits.logsumexp(-1)
            candidate_mass = (log_mass.exp() * valid).sum()
        if config.draft_tv_weight:
            draft_tv = (total_variation(draft_logits, target_logits) * weights).sum()
        if config.selector_tv_weight:
            candidate_targets = target_logits.gather(-1, candidate_ids)
            candidate_tv = total_variation(selector_logits, candidate_targets)
            selector_tv = (candidate_tv * selector_weights).sum()

    # Keep the loss terms in the same order as LOSS_WEIGHTS.
    terms = torch.stack(
        (
            (draft_ce * weights).sum(),
            draft_tv,
            (selector_ce * selector_weights).sum(),
            selector_tv,
        )
    )
    stats = torch.stack(
        (
            weights.sum(),
            (topk_hit & valid).sum(),
            valid.sum(),
            candidate_mass,
        )
    )
    return terms, stats


def compute_loss(outputs, config):
    terms, stats = outputs
    local_weight, topk_hits, valid_count, candidate_mass = stats.unbind()
    global_weight = local_weight.detach().clone()
    world_size = 1
    if dist.is_initialized():
        world_size = dist.get_world_size()
        dist.all_reduce(global_weight)
    factors = terms.new_tensor([getattr(config, key) for key in LOSS_WEIGHTS])
    numerator = (factors * terms).sum()
    for key, term in zip(LOSS_WEIGHTS, terms):
        add_metric(key.removesuffix("_weight"), term, den=local_weight)
    add_metric("topk_recall", topk_hits, den=valid_count)
    if config.draft_tv_weight or config.selector_tv_weight:
        add_metric("topk_teacher_mass", candidate_mass, den=valid_count)
    denominator = torch.where(global_weight > 0, global_weight, 1.0)
    loss = numerator * world_size / denominator
    add_metric("loss", loss.detach(), reduction="mean")
    return loss
