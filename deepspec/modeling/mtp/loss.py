import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from deepspec.utils.metrics import add_metric


def _chunk_sums(head, draft_hidden, teacher_hidden, labels):
    logits = head(draft_hidden).float()
    with torch.no_grad():
        teacher = head(teacher_hidden).float()
        teacher_top1 = teacher.argmax(dim=-1)
        teacher_prob = teacher.softmax(dim=-1)
    ce = F.cross_entropy(logits, labels, reduction="sum")
    tv = (logits.softmax(dim=-1) - teacher_prob).abs().sum() * 0.5
    matches = (logits.detach().argmax(dim=-1) == teacher_top1).sum()
    return torch.stack((ce, tv, matches))


def project_step(head, draft_hidden, teacher_hidden, labels, valid, chunk_size):
    rows, positions = valid.nonzero(as_tuple=True)
    # Keep an all-masked microbatch differentiable, including on a single DP rank.
    sums = draft_hidden[:, :0].sum(dtype=torch.float32).expand(3)
    if not rows.numel():
        return sums
    # Gather once. Indexing the full hidden tensor inside the loop would
    # scatter into a full sequence-sized gradient once per vocabulary chunk.
    chunks = [
        tensor[rows, positions].split(chunk_size)
        for tensor in (draft_hidden, teacher_hidden, labels)
    ]
    for draft_chunk, teacher_chunk, label_chunk in zip(*chunks):
        sums = sums + checkpoint(
            _chunk_sums, head, draft_chunk, teacher_chunk, label_chunk, use_reentrant=False,
        )
    return sums


def compute_mtp7_loss(outputs, ce_weights, tv_weights):
    sums, local_counts = outputs
    counts = local_counts.clone()
    world = 1
    if dist.is_initialized():
        dist.all_reduce(counts)
        world = dist.get_world_size()
    weights = sums.new_tensor([ce_weights, tv_weights])
    loss = (sums[:2] * weights / counts.clamp_min(1)).sum() * world
    for slot, count in enumerate(local_counts):
        # Shared draft tags use zero-based slots. Keep the original one-based
        # MTP tags so existing runs can be resumed on the same curves.
        step = slot + 1
        distance = sums[1, slot].detach()
        add_metric(f"tv_loss@{slot}", distance, den=count)
        add_metric(f"accept_rate@{slot}", count - distance, den=count)
        for name, values in zip(("ce", "tv", "teacher_top1"), sums):
            add_metric(f"{name}@{step}", values[slot], den=count)
        add_metric(f"valid_tokens@{step}", count, reduction="dp_sum")
    add_metric("loss", loss, reduction="mean")
    return loss
