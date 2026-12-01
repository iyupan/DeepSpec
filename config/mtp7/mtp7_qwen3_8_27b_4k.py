"""Online MTP7 training on complete 4K conversations."""

import os

from deepspec.trainer.mtp7_trainer import Qwen3MTP7Trainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, PERFECTBLEND_4K_TRAIN_JSONL, QWEN_3_8_27B


project_name = "deepspec"
exp_name = "mtp7_qwen3_8_27b_native_online_4k"
seed = 42

model = dict(
    target_model_name_or_path=QWEN_3_8_27B,
    loss_chunk_tokens=128,
    cache_vocab_loss=True,
    ce_weights=[0.022, 0.019, 0.017, 0.014, 0.012, 0.011, 0.009],
    tv_weights=[0.190, 0.165, 0.143, 0.124, 0.107, 0.093, 0.081],
)

train = dict(
    trainer_cls=Qwen3MTP7Trainer,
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


def finalize_cfg(cfg):
    logging_cfg = dict(cfg["logging"])
    project_name = str(cfg["project_name"])
    exp_name = str(cfg["exp_name"])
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
