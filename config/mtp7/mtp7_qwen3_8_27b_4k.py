"""Online MTP7 training on complete 4K conversations."""

import config.mtp7.mtp7_qwen3_8_27b as mtp
import config.dspark.dspark_qwen3_8_27b_4k as recipe_4k

project_name = mtp.project_name
exp_name = "mtp7_qwen3_8_27b_online_4k"
seed = mtp.seed
model = dict(mtp.model)
train = dict(mtp.train)
logging = dict(mtp.logging)
data = dict(recipe_4k.data)
finalize_cfg = mtp.finalize_cfg
