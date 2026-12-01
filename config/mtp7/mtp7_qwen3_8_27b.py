"""Online Qwen3.8-27B training with one shared, seven-step MTP decoder."""

import config.dspark.dspark_qwen3_8_27b as recipe
from deepspec.trainer.mtp7_trainer import Qwen3MTP7Trainer

project_name = recipe.project_name
exp_name = "mtp7_qwen3_8_27b_native_online"
seed = recipe.seed
model = dict(
    target_model_name_or_path=recipe.model["target_model_name_or_path"],
    loss_chunk_tokens=128,
    ce_weights=[0.022, 0.019, 0.017, 0.014, 0.012, 0.011, 0.009],
    tv_weights=[0.190, 0.165, 0.143, 0.124, 0.107, 0.093, 0.081],
)
train = dict(recipe.train, trainer_cls=Qwen3MTP7Trainer, torch_compile=False)
logging = dict(recipe.logging)
data = dict(recipe.data)
finalize_cfg = recipe.finalize_cfg
