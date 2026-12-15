"""Qwen3.8-27B DMTPContext: 6-slot MTP-first draft using native MTP hidden states as SWA context."""

import os

from deepspec.trainer.dmtpcontext_trainer import QwenDMTPContextTrainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, PERFECTBLEND_4K_TRAIN_JSONL, QWEN_3_8_27B


project_name = "deepspec"
exp_name = "dmtpcontext_qwen3_8_27b_online_4k"
seed = 42

model = dict(
    target_model_name_or_path=QWEN_3_8_27B,
    num_draft_layers=5,
    block_size=6,
    context_source="mtp_hidden",
    context_window=2048,
    mask_token_id=248063,
    num_anchors=512,
    loss_chunk_anchors=64,
    conv_kernel_size=2,
    conv_group_size=16,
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
    trainer_cls=QwenDMTPContextTrainer,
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
    context_source = cfg["model"].get("context_source", "mtp_hidden")
    window = cfg["model"].get("context_window")
    if experiment == default_exp_name:
        if context_source != "mtp_hidden":
            experiment += f"_{context_source}"
        if window != 2048:
            experiment += f"_swa{window}"
        cfg["exp_name"] = experiment
    logging_cfg["checkpoint_dir"] = os.path.join(BASE_CKPT_DIR, project, experiment)
    logging_cfg["tensorboard_dir"] = os.path.join(BASE_TB_DIR, project, experiment)
    cfg["logging"] = logging_cfg
    return cfg
