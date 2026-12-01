#!/usr/bin/env bash
# Keep the original Qwen3.8-27B 4K cluster defaults for existing jobs.
set -euo pipefail

export config_path="${config_path:-config/dspark/dspark_qwen3_8_27b_4k.py}"
exec "$(dirname -- "${BASH_SOURCE[0]}")/launch_parallel.sh" \
    --opts "model.target_model_name_or_path=/extra_panyu/hf/model/Qwen/Qwen3.8-27B" \
    --opts "project_name=/extra_panyu/exp/DeepSpec" \
    "$@"
