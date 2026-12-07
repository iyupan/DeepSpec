import torch
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, apply_rotary_pos_emb

from deepspec.modeling.eagle3.common import compile_friendly_flex_attention


def causal_prefix_mask(length, device):
    # Each conversation occupies its own right-padded row. For valid queries,
    # all earlier keys are real tokens. Build block indices without an S x S mask.
    block_size = 128
    num_blocks = (length + block_size - 1) // block_size
    blocks = torch.arange(num_blocks, device=device, dtype=torch.int32)
    columns = blocks.expand(1, 1, num_blocks, num_blocks).contiguous()
    diagonal = blocks.view(1, 1, -1, 1).expand_as(columns).contiguous()
    counts = blocks.view(1, 1, -1)
    return BlockMask.from_kv_blocks(
        torch.ones_like(counts), diagonal, counts, columns, BLOCK_SIZE=block_size,
        mask_mod=lambda b, h, q, k: q >= k, seq_lengths=(length, length),
    )


def _merge_diagonals(query, prefix, prefix_lse, diagonals):
    batch, heads, length, dim = query.shape
    kv_heads = diagonals[0][0].size(1)
    grouped_shape = (batch, kv_heads, heads // kv_heads, length)
    q = query.reshape(*grouped_shape, dim).float()
    # LSE carries gradients: it supplies the exact softmax mass of the prefix.
    scores = [prefix_lse.reshape(grouped_shape)]
    for key, _ in diagonals:
        dot = torch.einsum("bkgtd,bktd->bkgt", q, key.float())
        scores.append(dot * dim ** -0.5)
    weights = torch.stack(scores, dim=-1).softmax(dim=-1)
    output = prefix.reshape_as(q) * weights[..., 0, None]
    for index, (_, value) in enumerate(diagonals, start=1):
        output = output + value.unsqueeze(2) * weights[..., index, None]
    return output.reshape_as(query).to(query.dtype)


def attend_to_sources(query, sources, mask):
    """One softmax over the causal first stream and one key per later stream/row."""
    key, value = sources[0]
    attend = compile_friendly_flex_attention if query.is_cuda else flex_attention
    prefix, aux = attend(query, key, value, block_mask=mask, enable_gqa=True,
                         return_aux=AuxRequest(lse=True))
    if len(sources) == 1:
        return prefix

    # Row-local work can be chunked after full prefix attention, bounding FP32
    # merge temporaries without introducing an attention or document boundary.
    outputs = []
    for start in range(0, query.size(2), 2048):
        rows = slice(start, start + 2048)
        diagonals = [(k[:, :, rows], v[:, :, rows]) for k, v in sources[1:]]
        outputs.append(_merge_diagonals(query[:, :, rows], prefix[:, :, rows],
                                        aux.lse[:, :, rows], diagonals))
    return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]


def _attend_step(module, hidden, rotary, history, mask, query, gate=None):
    shape = (*hidden.shape[:2], -1, module.head_dim)
    query = module.q_norm(query.reshape(shape)).transpose(1, 2)
    key = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
    value = module.v_proj(hidden).view(shape).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *rotary)
    if getattr(module, "use_fp32_rotary", False):
        query, key = query.to(value.dtype), key.to(value.dtype)
    source = (key.contiguous(), value.contiguous())
    output = attend_to_sources(query, (*history, source), mask)
    output = output.transpose(1, 2).reshape(*hidden.shape[:2], -1)
    if gate is not None:
        output = output * gate.reshape_as(output).sigmoid()
    return module.o_proj(output), source


class NativeMTPAttention(Qwen3_5Attention):
    def forward(self, hidden, rotary, history, mask):
        # Each head stores its own query followed by its gate in the checkpoint.
        packed = self.q_proj(hidden).view(*hidden.shape[:2], -1, 2 * self.head_dim)
        query, gate = packed.chunk(2, dim=-1)
        return _attend_step(self, hidden, rotary, history, mask, query, gate)


class MTPAttention(Qwen3Attention):
    def forward(self, hidden, rotary, history, mask):
        return _attend_step(self, hidden, rotary, history, mask, self.q_proj(hidden))
