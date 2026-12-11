"""Export a completed DeepSpec DMTP checkpoint for the SGLang MTP-first scheduler."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3Config

from .checkpoint import SHARED, runtime_name
from .modeling import QwenDMTPResidualModel


def runtime_config(config):
    fields = ("model_type", "vocab_size", "hidden_size", "intermediate_size", "head_dim",
              "num_attention_heads", "num_key_value_heads", "num_hidden_layers", "num_target_layers",
              "hidden_act", "max_position_embeddings", "rms_norm_eps", "rope_parameters",
              "tie_word_embeddings", "pad_token_id", "eos_token_id", "bos_token_id",
              "attention_bias", "attention_dropout", "initializer_range", "block_size")
    output = {key: getattr(config, key) for key in fields}
    window = config.context_window
    layers = config.num_hidden_layers
    dc = {key: getattr(config, key) for key in ("target_layer_ids", "mask_token_id", "block_size",
          "conv_group_size", "conv_kernel_size", "selector_top_k", "selector_rank", "mtp_prefix_rank")}
    dc.update(
        mtp_t1_residual_type="low_rank_linear", mtp_prefix_activation="none",
        mtp_prefix=True, mtp_t1_residual=True, mtp_hidden_only=True, mtp_drop_anchor=False,
        mtp_t1_fusion=False, known_prefix_tokens=2, mtp_t1_input_slot=1,
        mtp_hidden_index_relative_to_T1=-2, input_layout=["A", "T1"] + ["MASK"] * 6,
        target_context_end_offset=0, context_kv_boundary="strictly_before_anchor",
        block_attention="bidirectional", swa_window_size=window, draft_layer_context_windows=[window] * layers,
        inference_requires_t1_residual_adapter=True, mtp_prefix_injection="add_to_t1_input_embedding",
        mtp_proposal_token_count=1, dflash_proposal_token_count=6, target_kv_layer_ids=[],
        legacy_double_mlp_norm=False, mtp_prefix_eps=config.rms_norm_eps,
        conv_base_kernel_identity_folded=True,
    )
    output.update(
        architectures=["DFlash2T1LowRankResidualDraftModel"], dflash_config=dc, is_causal=False,
        rope_theta=config.rope_parameters["rope_theta"], partial_rotary_factor=1.0,
        use_sliding_window=True, sliding_window=window, layer_types=["sliding_attention"] * layers,
        max_window_layers=layers, dtype=str(config.dtype).removeprefix("torch."),
    )
    return output


def export_checkpoint(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    config = Qwen3Config.from_pretrained(source)
    if config.architectures != ["QwenDMTPResidualModel"] or config.known_prefix_tokens != 2:
        raise ValueError("Expected a DeepSpec MTP-first DMTP checkpoint")
    if getattr(config, "layout", "original") != "original":
        raise ValueError("The SGLang DMTP 27B runtime only supports the original layout")
    if config.context_window is None:
        raise ValueError("The SGLang DMTP 27B adapter requires the IncoAI attention geometry "
                         "and 2048-token window. This full-prefix DeepSpec checkpoint is incompatible.")
    if getattr(config, "mtp_prefix_activation", "none") != "none":
        raise ValueError("The IncoAI 27B runtime requires a linear T1 residual")
    if getattr(config, "sandwich_norm", False):
        raise ValueError("The SGLang DMTP 27B runtime does not support sandwich_norm")
    if getattr(config, "slot_input_norm", False):
        raise ValueError("The SGLang DMTP 27B runtime does not support slot_input_norm")
    if getattr(config, "shared_context_kv", False):
        raise ValueError("The SGLang DMTP 27B runtime does not support shared_context_kv")
    with torch.device("meta"):
        model = QwenDMTPResidualModel(config)
    expected = {name: param.shape for name, param in model.named_parameters() if name not in SHARED}
    index = source / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging, ExitStack() as handles:
        output = Path(staging) / "draft"
        output.mkdir()
        state = {}
        for shard in shards:
            weights = handles.enter_context(safe_open(source / shard, framework="pt"))
            for name in weights.keys():
                if name in SHARED:
                    continue
                tensor = weights.get_tensor(name)
                if name not in expected or tuple(tensor.shape) != expected.pop(name):
                    raise ValueError(f"Unexpected, duplicate or incorrectly shaped weight {name}")
                state[runtime_name(name)] = tensor
        if expected:
            raise ValueError(f"Missing draft weights: {sorted(expected)}")
        save_file(state, output / "model.safetensors", metadata={"format": "pt"})
        (output / "config.json").write_text(json.dumps(runtime_config(config), indent=2) + "\n")
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)
