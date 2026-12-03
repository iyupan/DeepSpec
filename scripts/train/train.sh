#!/usr/bin/env bash

# Local launch mirrors the repo's node launcher, not standard
# torchrun semantics. train.py spawns one worker per visible GPU by itself.
# init_dist defaults to single-node local run when MASTER_ADDR/MASTER_PORT and
# RANK/WORLD_SIZE are unset. Total GPU workers come from CUDA_VISIBLE_DEVICES.

# Available public configs:
## dflash
#   config/dflash/dflash_gemma4_12b.py
#   config/dflash/dflash_qwen3_4b.py
#   config/dflash/dflash_qwen3_8b.py
#   config/dflash/dflash_qwen3_14b.py
## dspark
#   config/dspark/dspark_gemma4_12b.py
#   config/dspark/dspark_qwen3_4b.py
#   config/dspark/dspark_qwen3_8b.py
#   config/dspark/dspark_qwen3_14b.py
#   config/dspark/dspark_qwen3_8_27b.py
#   config/dspark/dspark_qwen3_8_27b_4k.py
## dmtp7
#   config/dmtp7/dmtp7_qwen3_8_27b.py
#   config/dmtp7/dmtp7_qwen3_8_27b_4k.py
## eagle3
#   config/eagle3/eagle3_gemma4_12b.py
#   config/eagle3/eagle3_qwen3_4b.py
#   config/eagle3/eagle3_qwen3_8b.py
#   config/eagle3/eagle3_qwen3_14b.py

input_opts=()
if [[ -n "${DMTP_SANDWICH_NORM:-}" ]]; then
    input_opts+=(--opts "model.sandwich_norm=$DMTP_SANDWICH_NORM")
fi
if [[ -n "${DMTP_SLOT_INPUT_NORM:-}" ]]; then
    input_opts+=(--opts "model.slot_input_norm=$DMTP_SLOT_INPUT_NORM")
fi
if [[ -n "${target_cache_dir:-}" ]]; then
    input_opts+=(--opts "data.target_cache_path=${target_cache_dir}")
fi

# --opts overrides any config field by dotted key path: --opts "<key.path>=<value>".
# Values are parsed as Python scalars (int/float/bool/str). Repeat the flag to set
# multiple fields, e.g.:
#   --opts "data.target_cache_path=${target_cache_dir}" \
#   --opts "train.lr=3e-4" \
#   --opts "train.local_batch_size=2"
#
# local_batch_size is the per-GPU micro-batch size. Raise it to better utilize GPUs
# with more memory (e.g. 4 or 8 on 80GB cards), or keep it at 1 if you hit OOM.
# Override it without editing the config via:
#   --opts "train.local_batch_size=4"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7} python train.py \
    --config "${config_path:-config/dspark/dspark_qwen3_4b.py}" \
    "${input_opts[@]}" "$@"
