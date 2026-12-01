import torch
import torch.distributed as dist

from deepspec.utils.metrics import add_metric


def compute_dmtp7_loss(outputs, ce_weights, tv_weights, confidence_weight):
    sums, local_counts = outputs
    counts = local_counts.clone()
    world = 1
    if dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(counts)
    ce = counts.new_tensor(ce_weights)
    tv = counts.new_tensor(tv_weights)
    weights = torch.stack((ce, tv, confidence_weight * ce / ce.sum()))
    terms = (sums * weights / counts.clamp_min(1)).sum(-1) * world
    for slot, (count, distance) in enumerate(zip(local_counts, sums[1].detach())):
        add_metric(f"ce@{slot + 1}", sums[0, slot].detach(), den=count)
        add_metric(f"tv_loss@{slot}", distance, den=count)
        add_metric(f"accept_rate@{slot}", count - distance, den=count, tag="train")
    for name, term in zip(("ce_loss_weighted", "tv_loss_weighted", "confidence_loss_weighted"), terms):
        add_metric(name, term.detach(), reduction="mean", tag="train")
    loss = terms.sum()
    add_metric("loss", loss.detach(), reduction="mean", tag="train")
    return loss
