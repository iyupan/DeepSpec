"""Tiled vocabulary losses for MTP7 and DFlash2 with a frozen LM head."""

import torch
import triton
import triton.language as tl


_TILE = 1024


@triton.jit
def _tile_stats(x, maxima, sums, indices, vocab: tl.constexpr, tiles: tl.constexpr,
                block: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * block + tl.arange(0, block)
    values = tl.load(x + row.to(tl.int64) * vocab + col, col < vocab, -float("inf")).to(tl.float32)
    maximum = tl.max(values, 0)
    offset = row * tiles + tile
    tl.store(maxima + offset, maximum)
    tl.store(sums + offset, tl.sum(tl.exp(values - maximum), 0))
    tl.store(indices + offset, tl.min(tl.where(values == maximum, col, vocab), 0))


@triton.jit
def _row_stats(maxima, sums, indices, maximum, denominator, top1,
               tiles: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, block)
    offset = row * tiles + tile
    m = tl.load(maxima + offset, tile < tiles, -float("inf"))
    z = tl.load(sums + offset, tile < tiles, 0.)
    idx = tl.load(indices + offset, tile < tiles, 2147483647)
    row_max = tl.max(m, 0)
    tl.store(maximum + row, row_max)
    tl.store(denominator + row, tl.sum(z * tl.exp(m - row_max), 0))
    tl.store(top1 + row, tl.min(tl.where(m == row_max, idx, 2147483647), 0))


def _stats(logits):
    rows, vocab = logits.shape
    tiles = triton.cdiv(vocab, _TILE)
    maxima = logits.new_empty((rows, tiles), dtype=torch.float32)
    sums = torch.empty_like(maxima)
    indices = torch.empty_like(maxima, dtype=torch.int32)
    maximum = maxima.new_empty(rows)
    denominator = torch.empty_like(maximum)
    top1 = indices.new_empty(rows)
    _tile_stats[(rows, tiles)](logits, maxima, sums, indices, vocab, tiles, _TILE)
    _row_stats[(rows,)](maxima, sums, indices, maximum, denominator, top1, tiles,
                        triton.next_power_of_2(tiles))
    return maximum, denominator, top1


@triton.jit
def _tv_kernel(draft, teacher, teacher_rows, draft_max, draft_z, teacher_max, teacher_z,
               distances, signed_mass, row_mass, labels, upstream, gradient,
               vocab: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr, backward: tl.constexpr,
               per_token: tl.constexpr = False):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * block + tl.arange(0, block)
    teacher_row = tl.load(teacher_rows + row)
    offset = row.to(tl.int64) * vocab + col
    x = tl.load(draft + offset, col < vocab, -float("inf")).to(tl.float32)
    y = tl.load(teacher + teacher_row * vocab + col, col < vocab, -float("inf")).to(tl.float32)
    p = tl.exp(x - tl.load(draft_max + row)) / tl.load(draft_z + row)
    q = tl.exp(y - tl.load(teacher_max + teacher_row)) / tl.load(teacher_z + teacher_row)
    diff = p - q
    sign = tl.where(diff > 0., 1., tl.where(diff < 0., -1., 0.))
    if backward:
        label = tl.load(labels + row)
        if per_token:
            ce_weight = tl.load(upstream + row)
            tv_weight = tl.load(upstream + tl.num_programs(0) + row)
        else:
            ce_weight = tl.load(upstream)
            tv_weight = tl.load(upstream + 1)
        ce_grad = (p - (col == label).to(tl.float32)) * ce_weight
        # Softmax Jacobian times sign(p - q), the subgradient of L1.
        tv_grad = 0.5 * tv_weight * p * (sign - tl.load(row_mass + row))
        tl.store(gradient + offset, ce_grad + tv_grad, col < vocab)
    else:
        tl.store(distances + row * tiles + tile, tl.sum(tl.abs(diff), 0))
        tl.store(signed_mass + row * tiles + tile, tl.sum(sign * p, 0))


class _VocabularyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, draft, teacher, teacher_rows, labels, teacher_max, teacher_z, teacher_top1):
        rows, vocab = draft.shape
        tiles = triton.cdiv(vocab, _TILE)
        maximum, denominator, top1 = _stats(draft)
        distances = draft.new_empty((rows, tiles), dtype=torch.float32)
        signed_mass = torch.empty_like(distances)
        # Round each probability before subtraction. FMA contraction here can
        # produce a spurious nonzero sign even for identical distributions.
        _tv_kernel[(rows, tiles)](
            draft, teacher, teacher_rows, maximum, denominator, teacher_max, teacher_z,
            distances, signed_mass, None, None, None, None, vocab, tiles, _TILE, False,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(draft, teacher, teacher_rows, maximum, denominator,
                              teacher_max, teacher_z, signed_mass.sum(1), labels)
        selected = draft.gather(1, labels[:, None]).squeeze(1).float()
        ce = maximum - selected + denominator.log()
        ctx.per_token = teacher_top1 is None
        if ctx.per_token:
            return torch.stack((ce, distances.sum(dim=1) * 0.5))
        matches = (top1 == teacher_top1[teacher_rows]).sum()
        return torch.stack((ce.sum(), distances.sum() * 0.5, matches))

    @staticmethod
    def backward(ctx, upstream):
        (draft, teacher, teacher_rows, maximum, denominator,
         teacher_max, teacher_z, mass, labels) = ctx.saved_tensors
        rows, vocab = draft.shape
        tiles = triton.cdiv(vocab, _TILE)
        gradient = torch.empty_like(draft)
        _tv_kernel[(rows, tiles)](
            draft, teacher, teacher_rows, maximum, denominator, teacher_max, teacher_z,
            None, None, mass, labels, upstream.contiguous(), gradient, vocab, tiles, _TILE, True,
            per_token=ctx.per_token,
            enable_fp_fusion=False,
        )
        return gradient, None, None, None, None, None, None


@torch.no_grad()
def paired_token_losses(logits, labels):
    """CE and TV for matching draft/teacher rows packed into one projection."""
    draft, teacher = logits.chunk(2, dim=0)
    maximum, denominator, _ = _stats(teacher)
    rows = torch.arange(labels.numel(), device=labels.device)
    return _VocabularyLoss.apply(draft, teacher, rows, labels.contiguous(), maximum, denominator, None)


class BlockTeacherProjection:
    """Share a teacher vocabulary row across all anchor slots referring to its position."""

    @torch.no_grad()
    def __init__(self, head, teacher, positions):
        batch, length, hidden = teacher.shape
        offsets = torch.arange(batch, device=teacher.device) * length
        source, self.rows = torch.unique(positions + offsets[:, None, None], return_inverse=True)
        self.logits = head(teacher.reshape(-1, hidden)[source]).contiguous()
        self.maximum, self.denominator, _ = _stats(self.logits)
        self.logsum = self.maximum + self.denominator.log()

    def token_losses(self, draft, rows, labels):
        ce, tv = _VocabularyLoss.apply(
            draft.reshape(-1, draft.size(-1)).contiguous(), self.logits,
            rows.reshape(-1).contiguous(), labels.reshape(-1).contiguous(),
            self.maximum, self.denominator, None,
        )
        return ce.view_as(labels), tv.view_as(labels)

    def candidate_logits(self, rows, candidate_ids):
        return self.logits[rows.unsqueeze(-1), candidate_ids].float()


class CachedTeacherProjection:
    """Step h at t uses the same teacher distribution as step 1 at t+h-1."""

    @torch.no_grad()
    def __init__(self, head, teacher, first_valid):
        rows, positions = first_valid.nonzero(as_tuple=True)
        self.index = torch.empty_like(first_valid, dtype=torch.long)
        self.index[rows, positions] = torch.arange(rows.numel(), device=teacher.device)
        if rows.numel():
            self.logits = head(teacher[rows, positions + 1]).contiguous()
            self.stats = _stats(self.logits)

    def project_step(self, head, draft, labels, valid, step):
        rows, positions = valid.nonzero(as_tuple=True)
        if not rows.numel():
            return draft[:, :0].sum(dtype=torch.float32).expand(3)
        logits = head(draft[rows, positions]).contiguous()
        teacher_rows = self.index[rows, positions + step - 1]
        return _VocabularyLoss.apply(logits, self.logits, teacher_rows,
                                     labels[rows, positions], *self.stats)
