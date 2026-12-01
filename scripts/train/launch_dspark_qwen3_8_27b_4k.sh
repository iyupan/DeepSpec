#!/usr/bin/env bash
# Run once per node. For multiple nodes set HOST_NUM, NODE_RANK and MASTER_ADDR.
# HOST_GPU_NUM defaults to 8; an existing CUDA_VISIBLE_DEVICES takes precedence.
# Additional --opts arguments are forwarded to train.py.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

# DeepSpec spawns one worker per visible GPU and reads node-level rank variables.
export WORLD_SIZE="${HOST_NUM:-${WORLD_SIZE:-1}}"
node_rank="${NODE_RANK:-${RANK:-}}"
if ! [[ "$WORLD_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "HOST_NUM/WORLD_SIZE must be a positive node count." >&2
    exit 2
fi
if (( WORLD_SIZE > 1 )); then
    : "${node_rank:?Set NODE_RANK (or RANK) on each node}"
    : "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
fi
export RANK="${node_rank:-0}"
if ! [[ "$RANK" =~ ^(0|[1-9][0-9]*)$ ]] || (( RANK >= WORLD_SIZE )); then
    echo "Node rank must be between 0 and $((WORLD_SIZE - 1))." >&2
    exit 2
fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-6000}"

if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then
    gpus="${HOST_GPU_NUM:-8}"
    if ! [[ "$gpus" =~ ^[1-9][0-9]*$ ]]; then
        echo "HOST_GPU_NUM must be a positive GPU count." >&2
        exit 2
    fi
    CUDA_VISIBLE_DEVICES="$(seq -s, 0 "$((gpus - 1))")"
fi
export CUDA_VISIBLE_DEVICES
: "${CUDA_VISIBLE_DEVICES:?This training job needs at least one visible GPU}"

exec .venv/bin/python train.py \
    --config "${config_path:-config/dspark/dspark_qwen3_8_27b_4k.py}" \
    --opts "model.target_model_name_or_path=/extra_panyu/hf/model/Qwen/Qwen3.8-27B" \
    --opts "project_name=/extra_panyu/exp/DeepSpec" \
    "$@"
