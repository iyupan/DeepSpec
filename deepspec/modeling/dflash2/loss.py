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


def chunk_loss(model, hidden, teacher, previous, labels, valid, *, teacher_rows=None):
    config = model.config
    # With a frozen head, linear on [batch, anchors, slots, hidden] can
    # dispatch one small GEMM per anchor. Project all slot rows together.
    draft_logits = model.compute_logits(hidden.flatten(0, -2)).unflatten(0, labels.shape)
    if teacher_rows is not None:
        draft_ce, token_tv = teacher.token_losses(draft_logits, teacher_rows, labels)
    else:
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
            if teacher_rows is None:
                target_logits = model.compute_logits(teacher.flatten(0, -2)).unflatten(0, labels.shape).float()
                teacher_logsum = target_logits.logsumexp(-1)
                topk_logits = target_logits.gather(-1, topk_ids)
            else:
                topk_logits = teacher.candidate_logits(teacher_rows, topk_ids)
                teacher_logsum = teacher.logsum[teacher_rows]
            # Coverage always describes the original inference candidates.
            topk_logsum = topk_logits.logsumexp(-1)
            log_mass = topk_logsum - teacher_logsum
            candidate_mass = (log_mass.exp() * valid).sum()
        if config.draft_tv_weight:
            if teacher_rows is None:
                token_tv = total_variation(draft_logits, target_logits)
            draft_tv = (token_tv * weights).sum()
        if config.selector_tv_weight:
            if teacher_rows is None:
                candidate_targets = target_logits.gather(-1, candidate_ids)
            else:
                candidate_targets = teacher.candidate_logits(teacher_rows, candidate_ids)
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
    with torch.no_grad():
        counts = valid.sum(dim=(0, 1), dtype=torch.float32)
        ce_sums = (draft_ce * valid).sum(dim=(0, 1))
        tv_sums = (token_tv * valid).sum(dim=(0, 1)) if config.draft_tv_weight else torch.zeros_like(counts)
        slot_stats = torch.stack((counts, ce_sums, tv_sums))
    return terms, stats, slot_stats


def compute_loss(outputs, config):
    terms, stats, slot_stats = outputs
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
    # Shared draft metrics index CE by prediction step and TV/acceptance from zero.
    for slot, (count, ce, tv) in enumerate(slot_stats.T, start=getattr(config, "known_prefix_tokens", 1) - 1):
        add_metric(f"ce@{slot + 1}", ce, den=count)
        if config.draft_tv_weight:
            add_metric(f"tv_loss@{slot}", tv, den=count)
            add_metric(f"accept_rate@{slot}", count - tv, den=count)
    add_metric("topk_recall", topk_hits, den=valid_count)
    if config.draft_tv_weight or config.selector_tv_weight:
        add_metric("topk_teacher_mass", candidate_mass, den=valid_count)
    denominator = torch.where(global_weight > 0, global_weight, 1.0)
    loss = numerator * world_size / denominator
    add_metric("loss", loss.detach(), reduction="mean")
    return loss
