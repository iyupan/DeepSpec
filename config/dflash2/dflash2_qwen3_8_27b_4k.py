"""DFlash2 online training on Qwen3.8-27B, with seven predictions per anchor."""

from config.dspark.dspark_qwen3_8_27b_4k import data, finalize_cfg, logging, project_name, seed
from config.dspark.dspark_qwen3_8_27b_4k import train as _dspark_train
from deepspec.trainer.dflash2_trainer import Qwen3DFlash2Trainer
from deepspec.utils.constant import QWEN_3_8_27B

exp_name = "dflash2_qwen3_8_27b_online_4k"
model = dict(
    target_model_name_or_path=QWEN_3_8_27B,
    target_layer_ids=[1, 16, 31, 46, 61],
    num_draft_layers=5,
    block_size=8,
    mask_token_id=248063,
    num_anchors=128,
    loss_chunk_anchors=8,
    conv_kernel_size=2,
    conv_group_size=16,
    markov_rank=0,
    confidence_head_alpha=0.0,
    selector_rank=256,
    top_k=16,
    selector_miss_policy="replace",
    position_weighting="dpace",
    dpace_alpha=0.5,
    loss_decay_gamma=4.0,
    draft_ce_weight=1.0,
    draft_tv_weight=1.0,
    selector_ce_weight=1.0,
    selector_tv_weight=0.0,
)
train = dict(_dspark_train, trainer_cls=Qwen3DFlash2Trainer, torch_compile=False)
del _dspark_train
