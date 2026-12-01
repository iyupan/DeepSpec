"""Online DMTP7 on complete 4K conversations with the Qwen3.8-27B target."""

import config.dmtp7.dmtp7_qwen3_8_27b as dmtp
import config.dspark.dspark_qwen3_8_27b_4k as recipe_4k

project_name = dmtp.project_name
exp_name = "dmtp7_qwen3_8_27b_online_4k_a512"
seed = dmtp.seed
model = dict(dmtp.model, num_anchors=recipe_4k.model["num_anchors"], loss_chunk_anchors=64)
# Full-model dynamic compilation stalls before the first update on the tested 4K setup.
train = dict(dmtp.train, torch_compile=False)
logging = dict(dmtp.logging)
data = dict(recipe_4k.data)
finalize_cfg = dmtp.finalize_cfg
