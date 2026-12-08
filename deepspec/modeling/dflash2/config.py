import math

from deepspec.modeling.dspark.qwen3.config import (
    build_draft_config as build_qwen_config,
)


LOSS_WEIGHTS = (
    "draft_ce_weight",
    "draft_tv_weight",
    "selector_ce_weight",
    "selector_tv_weight",
)


def build_draft_config(target_config, model_args):
    config = build_qwen_config(target_config, model_args)
    config.architectures = ["Qwen3DFlash2Model"]
    config.conv_kernel_size = model_args.conv_kernel_size
    config.conv_group_size = model_args.conv_group_size
    config.loss_chunk_anchors = model_args.loss_chunk_anchors
    if config.markov_rank or config.enable_confidence_head:
        raise ValueError(
            "DFlash2 uses a candidate selector in place of the DSpark heads"
        )
    if config.block_size < 2 or not 1 <= config.conv_kernel_size <= config.block_size:
        raise ValueError(
            "Expected at least one prediction slot and a kernel that fits the block"
        )
    configure_selector(config, model_args)
    return config


def configure_selector(config, model_args):
    for name in (
        *LOSS_WEIGHTS,
        "position_weighting",
        "dpace_alpha",
        "loss_decay_gamma",
        "selector_miss_policy",
        "selector_rank",
    ):
        setattr(config, name, model_args[name])
    # HF reserves top_k for generation sampling; the selector width is architectural.
    config.selector_top_k = model_args.top_k
    if type(config.selector_top_k) is not int or not 1 <= config.selector_top_k <= config.vocab_size:
        raise ValueError("selector_top_k must be between 1 and vocab_size")
    for name in ("selector_rank", "loss_chunk_anchors", "num_anchors"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be positive")
    if config.selector_miss_policy not in ("strict", "replace"):
        raise ValueError("selector_miss_policy must be strict or replace")
    if config.position_weighting not in ("fixed_exp", "dpace"):
        raise ValueError("position_weighting must be fixed_exp or dpace")
    if not 0 <= config.dpace_alpha <= 1:
        raise ValueError("dpace_alpha must be between 0 and 1")
    if not math.isfinite(config.loss_decay_gamma) or config.loss_decay_gamma <= 0:
        raise ValueError("loss_decay_gamma must be finite and positive")
    weights = [getattr(config, name) for name in LOSS_WEIGHTS]
    if not all(math.isfinite(value) and value >= 0 for value in weights) or not any(
        weights
    ):
        raise ValueError(
            "Loss weights must be finite, nonnegative and at least one positive"
        )
