"""Initialize the shared seven-step decoder from Qwen's native safetensors."""

import json
from collections import defaultdict

import torch
from safetensors import safe_open
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, cached_file


@torch.no_grad()
def load_native_mtp(model, target_path):
    modules = {
        "mtp.fc": model.prev_proj,
        "mtp.pre_fc_norm_embedding": model.emb_norm,
        "mtp.pre_fc_norm_hidden": model.prev_norm,
        "mtp.layers.0.input_layernorm": model.input_norm,
        "mtp.layers.0.self_attn": model.attention,
        "mtp.layers.0.post_attention_layernorm": model.mlp_norm,
        "mtp.layers.0.mlp": model.mlp,
        "mtp.norm": model.output_norm,
    }
    params = {f"{prefix}.{name}": param for prefix, module in modules.items()
              for name, param in module.named_parameters()}
    index = cached_file(target_path, SAFE_WEIGHTS_INDEX_NAME, _raise_exceptions_for_missing_entries=False)
    if index is None:
        path = cached_file(target_path, SAFE_WEIGHTS_NAME)
        with safe_open(path, framework="pt") as weights:
            files = {name: path for name in weights.keys() if name.startswith("mtp.")}
    else:
        with open(index, encoding="utf-8") as f:
            files = {name: shard for name, shard in json.load(f)["weight_map"].items()
                     if name.startswith("mtp.")}
    missing = params.keys() - files.keys()
    unexpected = files.keys() - params.keys()
    if missing or unexpected:
        raise ValueError(f"Native MTP tensor mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    by_file = defaultdict(list)
    for name, shard in files.items():
        by_file[shard].append(name)
    for shard, names in by_file.items():
        path = cached_file(target_path, shard) if index is not None else shard
        with safe_open(path, framework="pt") as weights:
            for name in names:
                tensor = weights.get_tensor(name)
                if tensor.shape != params[name].shape:
                    raise ValueError(f"{name}: expected {params[name].shape}, found {tensor.shape}")
                params[name].copy_(tensor)
