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
    return F.cross_entropy(logits.float().flatten(0, -2), labels.flatten(),
                           reduction="none").reshape_as(labels)


def total_variation(logits, target_logits):
    return 0.5 * (logits.float().softmax(-1) - target_logits.float().softmax(-1)).abs().sum(-1)


def training_candidates(ids, labels, policy):
    hit = ids.eq(labels.unsqueeze(-1)).any(-1)
    if policy == "replace":
        last = torch.where(hit, ids[..., -1], labels)
        ids = torch.cat((ids[..., :-1], last.unsqueeze(-1)), dim=-1)
    indices = ids.eq(labels.unsqueeze(-1)).long().argmax(-1)
    return ids, indices, hit


def chunk_loss(model, hidden, teacher, previous, labels, valid):
    cfg = model.config
    logits = model.compute_logits(hidden)
    ce = token_ce(logits, labels)
    weights = position_weights(ce, valid, cfg)
    original = logits.detach().topk(cfg.selector_top_k, dim=-1).indices
    candidates, indices, hit = training_candidates(original, labels, cfg.selector_miss_policy)
    selector_weights = weights * hit if cfg.selector_miss_policy == "strict" else weights
    scores = model.selector(logits, hidden, previous, candidates)
    selector_ce = token_ce(scores, indices)
    draft_tv = selector_tv = logits.new_zeros((), dtype=torch.float32)
    candidate_mass = torch.zeros_like(draft_tv)
    if cfg.draft_tv_weight or cfg.selector_tv_weight:
        with torch.no_grad():
            target = model.compute_logits(teacher).float()
            # Coverage always describes the original inference candidates.
            log_mass = target.gather(-1, original).logsumexp(-1) - target.logsumexp(-1)
            candidate_mass = (log_mass.exp() * valid).sum()
        if cfg.draft_tv_weight:
            draft_tv = (total_variation(logits, target) * weights).sum()
        if cfg.selector_tv_weight:
            selector_tv = (total_variation(scores, target.gather(-1, candidates)) * selector_weights).sum()
    terms = torch.stack(((ce * weights).sum(), draft_tv,
                         (selector_ce * selector_weights).sum(), selector_tv))
    stats = torch.stack((weights.sum(), (hit & valid).sum(), valid.sum(), candidate_mass))
    return terms, stats


def compute_loss(outputs, config):
    terms, stats = outputs
    weight, hits, valid, mass = stats.unbind()
    denominator = weight.detach().clone()
    world = 1
    if dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(denominator)
    factors = terms.new_tensor([getattr(config, key) for key in LOSS_WEIGHTS])
    numerator = (factors * terms).sum()
    for key, term in zip(LOSS_WEIGHTS, terms):
        add_metric(key.removesuffix("_weight"), term, den=weight)
    add_metric("topk_recall", hits, den=valid)
    if config.draft_tv_weight or config.selector_tv_weight:
        add_metric("topk_teacher_mass", mass, den=valid)
    loss = numerator * world / torch.where(denominator > 0, denominator, 1.0)
    add_metric("loss", loss.detach(), reduction="mean")
    return loss
