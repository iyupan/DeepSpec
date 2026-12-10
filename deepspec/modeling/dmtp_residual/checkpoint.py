"""Bidirectional name mapping for the public DFlash2 and SGLang draft weights."""

import torch
from safetensors import safe_open
from transformers.utils import SAFE_WEIGHTS_NAME, cached_file

SHARED = {"lm_head.weight", "embed_tokens.weight"}
SELECTOR = {
    "selector.predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector.successor.weight": "candidate_selector.successor_codebook",
    "selector.projection.weight": "candidate_selector.hidden_projection.weight",
}


def runtime_name(name):
    if name.endswith("_conv.delta_weight"):
        return name.removesuffix("delta_weight") + "kernel_projection.weight"
    return SELECTOR.get(name, name)


@torch.no_grad()
def load_dflash2_weights(model, source):
    params = {runtime_name(name): param for name, param in model.named_parameters()
              if name not in SHARED
              and not name.startswith(("mtp_prefix_conditioner.", "slot_input_norm."))
              and not name.endswith((".attention_output_norm.weight", ".mlp_output_norm.weight"))}
    with safe_open(cached_file(source, SAFE_WEIGHTS_NAME), framework="pt") as weights:
        keys = set(weights.keys())
        if keys != params.keys():
            raise ValueError(f"DFlash2 keys differ: missing={params.keys()-keys}, extra={keys-params.keys()}")
        for name, param in params.items():
            tensor = weights.get_tensor(name)
            if tensor.shape != param.shape:
                raise ValueError(f"{name} has shape {tensor.shape}, expected {param.shape}")
            param.copy_(tensor)
