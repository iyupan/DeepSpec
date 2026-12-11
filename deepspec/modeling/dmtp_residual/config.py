from transformers import Qwen3Config

from deepspec.modeling.dflash2.config import build_draft_config as build_dflash2_config


def resolve_layout(config):
    layout = getattr(config, "layout", "original")
    if layout not in ("original", "hidden"):
        raise ValueError(f"Invalid DMTP layout {layout!r}. Expected original or hidden.")
    return layout


def build_draft_config(target_config, model_args, *, resume_dir=None):
    config = build_dflash2_config(target_config, model_args)
    context_window = model_args.get("context_window", None)
    if context_window is not None and (type(context_window) is not int or context_window < 1):
        raise ValueError("model.context_window must be a positive integer or null")
    config.context_window = context_window
    config.known_prefix_tokens = 2
    config.mtp_prefix_rank = 256
    config.architectures = ["QwenDMTPResidualModel"]
    config.layout = model_args.get("layout", "original")
    resolve_layout(config)
    for name in ("sandwich_norm", "slot_input_norm", "shared_context_kv"):
        enabled = model_args.get(name, False)
        if not isinstance(enabled, (bool, int)) or enabled not in (0, 1):
            raise ValueError(f"model.{name} must be true, false, 1 or 0")
        setattr(config, name, bool(enabled))
    saved = Qwen3Config.from_pretrained(resume_dir) if resume_dir else None
    if saved is not None and saved.architectures != config.architectures:
        raise ValueError("This checkpoint was created by a different draft architecture")
    if saved is not None and resolve_layout(saved) != config.layout:
        raise ValueError("DMTP layout differs from the checkpoint. "
                         "Use a new EXP_NAME for this architecture or restore the checkpoint's setting.")
    for name in ("sandwich_norm", "slot_input_norm", "shared_context_kv"):
        if saved is not None and bool(getattr(saved, name, False)) != getattr(config, name):
            raise ValueError(f"DMTP {name} differs from the checkpoint. "
                             "Use a new EXP_NAME for this architecture or restore the checkpoint's setting.")
    warm_start = model_args.get("draft_init_path")
    if warm_start and config.layout != "original":
        raise ValueError("DMTP hidden layout does not support warm-starting from an 8-slot DFlash2 checkpoint")
    if warm_start and config.shared_context_kv:
        raise ValueError("DMTP shared_context_kv does not support warm-starting from a DFlash2 checkpoint")
    if warm_start and config.context_window not in (None, 2048):
        raise ValueError("The IncoAI warm-start recipe requires context_window=2048")
    if saved is not None:
        saved_window = getattr(saved, "context_window", None)
        if warm_start and saved_window is None:
            raise ValueError("Checkpoint and recipe use different DMTP draft architectures. "
                             "Select the matching recipe or use a new EXP_NAME.")
        if not warm_start and saved_window != config.context_window:
            raise ValueError("Checkpoint and recipe use different DMTP draft architectures "
                             "(context_window differs). Select the matching recipe or use a new EXP_NAME.")
    # Checkpoints predating this field used two linear projections.
    if saved is not None:
        config.mtp_prefix_activation = getattr(saved, "mtp_prefix_activation", "none")
    else:
        config.mtp_prefix_activation = "none" if warm_start else "silu"
    if not warm_start:
        if config.context_window is not None:
            if config.context_window < config.block_size:
                raise ValueError(
                    f"model.context_window ({config.context_window}) must be at least block_size ({config.block_size})"
                )
            # Match vLLM / IncoAI DFlash2 sliding-window attention metadata.
            config.is_causal = False
            config.use_sliding_window = True
            config.sliding_window = config.context_window
            config.layer_types = ["sliding_attention"] * config.num_hidden_layers
            config.max_window_layers = config.num_hidden_layers
        return config

    # Native Qwen uses a different head dimension and KV geometry. The published
    # DFlash2 is the source of truth for the suffix attention, RoPE and MLP.
    base = saved or Qwen3Config.from_pretrained(warm_start)
    source_fields = vars(base) if resume_dir else base.dflash_config
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "num_target_layers"):
        if getattr(base, key) != getattr(config, key):
            raise ValueError(f"The target and draft recipe disagree with the DFlash2 {key}")
    for key in ("target_layer_ids", "block_size", "mask_token_id", "selector_rank",
                "conv_group_size", "conv_kernel_size"):
        if source_fields[key] != getattr(config, key):
            raise ValueError(f"DFlash2 {key} disagrees with training config")
    for key in ("num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
                "rope_parameters", "rms_norm_eps", "hidden_act", "max_position_embeddings",
                "pad_token_id", "bos_token_id", "eos_token_id"):
        setattr(config, key, getattr(base, key))
    config.context_window = base.context_window if resume_dir else base.sliding_window
    if (config.num_hidden_layers != 5 or config.context_window != 2048
            or (not resume_dir and base.layer_types != ["sliding_attention"] * 5)):
        raise ValueError("Expected a five-layer, 2048-token anchor-window draft")
    # Masking is anchor-relative and is applied by the explicit FlexAttention mask.
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    return config
