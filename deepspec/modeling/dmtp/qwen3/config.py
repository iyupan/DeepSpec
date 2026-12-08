from deepspec.modeling.dflash2.config import configure_selector
from deepspec.modeling.dspark.qwen3.config import build_draft_config as build_dspark_config


def resolve_layout(config):
    # Older debug checkpoints stored just a boolean for the shifted layout.
    default = "predecessor" if getattr(config, "predecessor_slots", False) else "original"
    layout = getattr(config, "layout", default)
    if layout not in ("original", "predecessor", "hidden"):
        raise ValueError(f"Invalid DMTP7 layout {layout!r}. Expected original, predecessor or hidden.")
    return layout


def build_draft_config(target_config, model_args):
    config = build_dspark_config(target_config, model_args)
    config.architectures = ["Qwen3DMTP7Model"]
    config.loss_chunk_anchors = model_args.get("loss_chunk_anchors", 8)
    config.cache_vocab_loss = model_args.get("cache_vocab_loss", False)
    config.conv_kernel_size = model_args.conv_kernel_size
    config.conv_group_size = model_args.conv_group_size
    config.layout = model_args.get("layout", "original")
    resolve_layout(config)
    for name in ("sandwich_norm", "slot_input_norm", "use_selector"):
        enabled = model_args.get(name, False)
        if not isinstance(enabled, (bool, int)) or enabled not in (0, 1):
            raise ValueError(f"model.{name} must be true, false, 1 or 0")
        setattr(config, name, bool(enabled))
    if config.use_selector:
        config.markov_rank = 0
        config.enable_confidence_head = False
        config.confidence_head_with_markov = False
        configure_selector(config, model_args)
        return config
    if any(len(weights) != config.block_size for weights in (model_args.ce_weights, model_args.tv_weights)):
        raise ValueError("DMTP7 needs one CE and TV weight per slot")
    if sum(model_args.ce_weights) <= 0 or min(*model_args.ce_weights, *model_args.tv_weights) < 0:
        raise ValueError("Slot weights must be nonnegative with a positive total CE weight")
    return config
