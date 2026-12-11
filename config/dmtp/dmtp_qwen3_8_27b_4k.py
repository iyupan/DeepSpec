"""Qwen3.8-27B native MTP at T1 and a DFlash2 suffix at T2 through T7."""

import os

from deepspec.trainer.dmtp_residual_trainer import QwenDMTPResidualTrainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, PERFECTBLEND_4K_TRAIN_JSONL, QWEN_3_8_27B


project_name = "deepspec"
exp_name = "dmtp_deepspec_silu_qwen3_8_27b_online_4k"
seed = 42

model = dict(
    target_model_name_or_path=QWEN_3_8_27B,
    target_layer_ids=[5, 19, 33, 47, 61],
    num_draft_layers=5,
    block_size=8,
    mask_token_id=248063,
    num_anchors=512,
    loss_chunk_anchors=64,
    conv_kernel_size=2,
    conv_group_size=16,
    context_window=None,
    shared_context_kv=False,
    layout="original",
    sandwich_norm=False,
    slot_input_norm=False,
    markov_rank=0,
    confidence_head_alpha=0.0,
    selector_rank=256,
    top_k=16,
    selector_miss_policy="replace",
    position_weighting="fixed_exp",
    dpace_alpha=0.5,
    loss_decay_gamma=4.0,
    draft_ce_weight=0.1,
    draft_tv_weight=1.8,  # 1.8 * TV equals DSpark's 0.9 * L1.
    selector_ce_weight=1.0,
    selector_tv_weight=0.0,
)

train = dict(
    trainer_cls=QwenDMTPResidualTrainer,
    lr=6.0e-4,
    warmup_ratio=0.04,
    weight_decay=0.0,
    precision="bf16",
    local_batch_size=1,
    global_batch_size=512,
    num_train_epochs=10,
    max_train_steps=None,
    max_grad_norm=1.0,
    sharding_strategy="no_shard",
    torch_compile=False,
)

logging = dict(
    logging_steps=10,
    checkpointing_steps=3000,
)

data = dict(
    train_data_path=PERFECTBLEND_4K_TRAIN_JSONL,
    min_loss_tokens=14,
    target_cache_path=None,
    chat_template="qwen",
    max_length=4096,
    num_workers=4,
)


def finalize_cfg(cfg, default_exp_name=exp_name):
    logging_cfg = dict(cfg["logging"])
    project = str(cfg["project_name"])
    experiment = str(cfg["exp_name"])
    layout = cfg["model"].get("layout", "original")
    if layout == "hidden" and cfg["model"].get("block_size") == 8:
        cfg["model"]["block_size"] = 7
    if experiment == default_exp_name:
        if cfg["model"].get("sandwich_norm", False):
            experiment += "_sandwich"
        if cfg["model"].get("slot_input_norm", False):
            experiment += "_slot_input_norm"
        if layout != "original":
            experiment += f"_{layout}"
        context_window = cfg["model"].get("context_window")
        if context_window is not None:
            experiment += f"_swa{context_window}"
        if cfg["model"].get("shared_context_kv", False):
            experiment += "_shared_kv"
        cfg["exp_name"] = experiment
    logging_cfg["checkpoint_dir"] = os.path.join(BASE_CKPT_DIR, project, experiment)
    logging_cfg["tensorboard_dir"] = os.path.join(BASE_TB_DIR, project, experiment)
    cfg["logging"] = logging_cfg
    return cfg
