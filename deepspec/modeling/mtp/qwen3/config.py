import math
from copy import deepcopy

from transformers import Qwen3Config, Qwen3_5TextConfig

from deepspec.modeling.qwen3_config import full_attention_draft_config


class MTP7Config(Qwen3Config):
    # Native MTP checkpoints carry Qwen's text MRoPE layout as well as its base.
    ignore_keys_at_rope_validation = Qwen3_5TextConfig.ignore_keys_at_rope_validation


def build_decoder_config(target_config):
    config = full_attention_draft_config(target_config, 1)
    text = target_config.get_text_config()
    if text.model_type == "qwen3_5_text" and getattr(text, "mtp_num_hidden_layers", 0):
        if text.mtp_num_hidden_layers != 1 or getattr(text, "mtp_use_dedicated_embeddings", False):
            raise ValueError("MTP7 requires one native MTP layer with shared token embeddings")
        if not getattr(text, "attn_output_gate", True):
            raise ValueError("Expected a gated Qwen3.5-family native MTP layer")
        fields = config.to_dict()
        fields["rope_parameters"] = deepcopy(text.rope_parameters)
        config = MTP7Config.from_dict(fields)
        config.native_qwen_mtp = True
    return config


def build_draft_config(target_config, model_args):
    config = build_decoder_config(target_config)
    config.architectures = ["Qwen3MTP7Model"]
    config.num_mtp_steps = 7
    config.loss_chunk_tokens = int(model_args.loss_chunk_tokens)
    if config.loss_chunk_tokens < 1:
        raise ValueError("loss_chunk_tokens must be positive")
    for name in ("ce_weights", "tv_weights"):
        weights = tuple(model_args[name])
        if len(weights) != config.num_mtp_steps or not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError(f"{name} requires seven finite, nonnegative weights")
        setattr(config, name, list(weights))
    return config
