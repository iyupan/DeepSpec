"""Online Qwen3.8-27B DMTP7 training with sampled anchors and full attention."""

import config.dspark.dspark_qwen3_8_27b as recipe
from deepspec.trainer.dmtp7_trainer import Qwen3DMTP7Trainer

project_name = recipe.project_name
exp_name = "dmtp7_qwen3_8_27b_online_a128"
seed = recipe.seed
model = dict(
    target_model_name_or_path=recipe.model["target_model_name_or_path"],
    block_size=7, num_draft_layers=5, target_layer_ids=[1, 16, 31, 46, 61],
    mask_token_id=248063, num_anchors=128,
    conv_kernel_size=3, conv_group_size=64,
    markov_rank=256, markov_head_type="vanilla",
    confidence_head_alpha=1.0, confidence_head_with_markov=True,
    ce_weights=[0.02677, 0.02085, 0.01624, 0.01265, 0.00985, 0.00767, 0.00597],
    tv_weights=[0.4819, 0.3753, 0.2923, 0.2276, 0.1773, 0.1381, 0.1075],
)
train = dict(recipe.train, trainer_cls=Qwen3DMTP7Trainer)
logging = dict(recipe.logging)
data = dict(recipe.data)
finalize_cfg = recipe.finalize_cfg
