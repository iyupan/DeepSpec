"""Online DMTP7 on complete 4K conversations with the Qwen3.8-27B target."""

import os

from deepspec.trainer.dmtp7_trainer import Qwen3DMTP7Trainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, PERFECTBLEND_4K_TRAIN_JSONL, QWEN_3_8_27B


project_name = "deepspec"
exp_name = "dmtp7_qwen3_8_27b_online_4k_a512"
seed = 42

model = dict(
    target_model_name_or_path=QWEN_3_8_27B,
    block_size=7,
    num_draft_layers=5,
    target_layer_ids=[1, 16, 31, 46, 61],
    mask_token_id=248063,  # <|fim_pad|>
    num_anchors=512,
    loss_chunk_anchors=64,
    cache_vocab_loss=True,
    conv_kernel_size=3,
    conv_group_size=64,
    sandwich_norm=False,
    slot_input_norm=False,
    use_selector=False,
    layout="original",
    selector_rank=256,
    top_k=16,
    selector_miss_policy="replace",
    position_weighting="fixed_exp",
    loss_decay_gamma=4.0,
    dpace_alpha=0.5,
    draft_ce_weight=0.1,
    draft_tv_weight=1.8,
    selector_ce_weight=1.0,
    selector_tv_weight=0.0,
    markov_rank=256,
    markov_head_type="vanilla",
    confidence_head_alpha=1.0,
    confidence_head_with_markov=True,
    ce_weights=[0.02677, 0.02085, 0.01624, 0.01265, 0.00985, 0.00767, 0.00597],
    tv_weights=[0.4819, 0.3753, 0.2923, 0.2276, 0.1773, 0.1381, 0.1075],
)

train = dict(
    trainer_cls=Qwen3DMTP7Trainer,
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
    fsdp_ignore_frozen_vocab=True,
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
    project_name = str(cfg["project_name"])
    exp_name = str(cfg["exp_name"])
    if exp_name == default_exp_name:
        if cfg["model"].get("sandwich_norm", False):
            exp_name += "_sandwich"
        if cfg["model"].get("slot_input_norm", False):
            exp_name += "_slot_input_norm"
        if cfg["model"].get("use_selector", False):
            exp_name += "_selector"
        layout = cfg["model"].get("layout", "original")
        if layout != "original":
            exp_name += f"_{layout}"
        cfg["exp_name"] = exp_name
    logging_cfg["checkpoint_dir"] = os.path.join(
        BASE_CKPT_DIR,
        project_name,
        exp_name,
    )
    logging_cfg["tensorboard_dir"] = os.path.join(
        BASE_TB_DIR,
        project_name,
        exp_name,
    )
    cfg["logging"] = logging_cfg
    return cfg
