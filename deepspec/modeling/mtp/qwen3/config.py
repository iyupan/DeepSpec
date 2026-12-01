import math

from deepspec.modeling.qwen3_config import full_attention_draft_config


def build_draft_config(target_config, model_args):
    config = full_attention_draft_config(target_config, 1)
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
