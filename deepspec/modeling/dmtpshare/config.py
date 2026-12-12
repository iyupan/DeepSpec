from transformers import Qwen3Config

from deepspec.modeling.dflash2.config import build_draft_config as build_dflash2_config


def build_draft_config(target_config, model_args, *, resume_dir=None):
    config = build_dflash2_config(target_config, model_args)
    context_window = model_args.get("context_window")
    if type(context_window) is not int or context_window < config.block_size:
        raise ValueError(
            f"DMTPShare requires an integer model.context_window >= block_size ({config.block_size}), "
            f"got {context_window!r}"
        )
    config.architectures = ["QwenDMTPShareModel"]
    config.known_prefix_tokens = 2
    config.layout = "hidden"
    config.slot_input_norm = True
    config.sandwich_norm = True
    config.shared_context_kv = True
    config.add_swa_attention_sink_bias = True
    config.context_window = context_window
    config.is_causal = False
    config.use_sliding_window = True
    config.sliding_window = context_window
    config.layer_types = ["sliding_attention"] * config.num_hidden_layers
    config.max_window_layers = config.num_hidden_layers
    if len(set(config.layer_types)) != 1:
        raise ValueError("DMTPShare shared_context_kv requires uniform layer_types across all draft layers")
    if config.layout not in ("original", "hidden"):
        raise ValueError("DMTPShare shared_context_kv requires a context-disjoint layout")

    saved = Qwen3Config.from_pretrained(resume_dir) if resume_dir else None
    if saved is not None:
        if saved.architectures != config.architectures:
            raise ValueError("This checkpoint was created by a different draft architecture")
        for key in (
            "layout",
            "context_window",
            "sliding_window",
            "slot_input_norm",
            "sandwich_norm",
            "shared_context_kv",
            "add_swa_attention_sink_bias",
            "num_hidden_layers",
        ):
            if getattr(saved, key, None) != getattr(config, key):
                raise ValueError(
                    f"DMTPShare {key} differs from the checkpoint. "
                    "Use a new EXP_NAME for this architecture or restore the checkpoint's setting."
                )
    return config
