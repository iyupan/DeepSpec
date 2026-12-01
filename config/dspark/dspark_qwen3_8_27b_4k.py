"""Train Qwen3.8-27B online on 4K conversations with the Qwen3-14B DSpark recipe."""

import config.dspark.dspark_qwen3_14b as recipe
import config.dspark.dspark_qwen3_8_27b as target

project_name = recipe.project_name
exp_name = "dspark_block7_qwen3_8_27b_online_4k_a512"
seed = recipe.seed
model = dict(
    recipe.model,
    target_model_name_or_path=target.model["target_model_name_or_path"],
    target_layer_ids=target.model["target_layer_ids"],
    mask_token_id=target.model["mask_token_id"],
)
train = dict(recipe.train)
logging = dict(recipe.logging)
data = dict(
    recipe.data,
    train_data_path="processed_data/4k/train.jsonl",
    min_loss_tokens=target.data["min_loss_tokens"],
)
finalize_cfg = target.finalize_cfg
