from transformers import Qwen3Config

from deepspec.modeling.dflash2.config import build_draft_config as build_dflash2_config

VALID_CONTEXT_SOURCES = ("mtp_hidden", "mtp_fused")


def resolve_context_source(value):
    if value not in VALID_CONTEXT_SOURCES:
        raise ValueError(
            f"DMTPContext model.context_source must be one of {VALID_CONTEXT_SOURCES}, got {value!r}"
        )
    return value


def build_draft_config(target_config, model_args, *, resume_dir=None):
    # DFlash2 validates target_layer_ids; DMTPContext consumes native MTP states
    # instead of intermediate target layers, with a single-width H -> H adapter fc.
    adapter_args = model_args.copy()
    adapter_args["target_layer_ids"] = [0]
    config = build_dflash2_config(target_config, adapter_args)
    context_source = resolve_context_source(model_args.get("context_source", "mtp_hidden"))
    context_window = model_args.get("context_window")
    if type(context_window) is not int or context_window < config.block_size:
        raise ValueError(
            f"DMTPContext requires an integer model.context_window >= block_size ({config.block_size}), "
            f"got {context_window!r}"
        )
    config.architectures = ["QwenDMTPContextModel"]
    config.context_source = context_source
    config.target_layer_ids = []
    config.known_prefix_tokens = 2
    config.layout = "hidden"
    config.slot_input_norm = True
    config.sandwich_norm = True
    config.add_swa_attention_sink_bias = True
    config.context_window = context_window
    config.is_causal = False
    config.use_sliding_window = True
    config.sliding_window = context_window
    config.layer_types = ["sliding_attention"] * config.num_hidden_layers
    config.max_window_layers = config.num_hidden_layers

    saved = Qwen3Config.from_pretrained(resume_dir) if resume_dir else None
    if saved is not None:
        if saved.architectures != config.architectures:
            raise ValueError("This checkpoint was created by a different draft architecture")
        for key in (
            "context_source",
            "block_size",
            "layout",
            "context_window",
            "sliding_window",
            "slot_input_norm",
            "sandwich_norm",
            "add_swa_attention_sink_bias",
            "num_hidden_layers",
        ):
            if getattr(saved, key, None) != getattr(config, key):
                raise ValueError(
                    f"DMTPContext {key} differs from the checkpoint. "
                    "Use a new EXP_NAME for this architecture or restore the checkpoint's setting."
                )
    return config
