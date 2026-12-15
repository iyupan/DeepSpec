#!/usr/bin/env bash
# Run once per node. For multiple nodes set HOST_NUM, NODE_RANK and MASTER_ADDR.
# HOST_GPU_NUM defaults to 8; an existing CUDA_VISIBLE_DEVICES takes precedence.
# Select a recipe with --config, CONFIG_PATH or config_path.
# DEEPSPEC_OPT__MODEL__NUM_ANCHORS=128 is equivalent to --opts model.num_anchors=128.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

recipe_path=${CONFIG_PATH:-${config_path:-}}
if [[ -n "$recipe_path" ]]; then
    set -- --config "$recipe_path" "$@"
elif (( $# == 0 )); then
    echo "Set CONFIG_PATH or pass --config PATH [--opts KEY=VALUE ...]" >&2
    exit 2
fi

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

# train.py parses --opts values as YAML. Quote string overrides so paths and
# experiment names (including numeric names) are passed literally.
env_opts=()
add_string_opt() {
    local key=$1 value=$2
    if [[ -n "$value" ]]; then
        value=${value//\'/\'\'}
        env_opts+=(--opts "$key='$value'")
    fi
}
add_string_opt model.target_model_name_or_path "${MODEL_PATH:-}"
add_string_opt project_name "${OUTPUT_DIR:-}"
add_string_opt exp_name "${EXP_NAME:-}"
if [[ -n "${DMTP_SANDWICH_NORM:-}" ]]; then
    env_opts+=(--opts "model.sandwich_norm=$DMTP_SANDWICH_NORM")
fi
if [[ -n "${DMTP_SLOT_INPUT_NORM:-}" ]]; then
    env_opts+=(--opts "model.slot_input_norm=$DMTP_SLOT_INPUT_NORM")
fi
if [[ -n "${LR:-}" ]]; then
    env_opts+=(--opts "train.lr=$LR")
fi
if [[ -n "${SAVE_STEPS:-}" ]]; then
    env_opts+=(--opts "logging.checkpointing_steps=$SAVE_STEPS")
fi
if [[ -n "${MAX_TRAIN_STEPS:-}" ]]; then
    env_opts+=(--opts "train.max_train_steps=$MAX_TRAIN_STEPS")
fi

# Forward each value as one argv entry. train.py owns YAML parsing and key validation.
for env_key in "${!DEEPSPEC_OPT__@}"; do
    key=${env_key#DEEPSPEC_OPT__}
    key=${key,,}
    env_opts+=(--opts "${key//__/.}=${!env_key}")
done

# Accept literal --opts arguments (one per line), including case-sensitive keys.
while IFS= read -r opt; do
    if [[ -n "$opt" ]]; then
        env_opts+=(--opts "$opt")
    fi
done <<< "${TRAIN_OPTS:-}"

# Optional fast kernels for Qwen3.5/3.8 GatedDeltaNet (flash-linear-attention + causal-conv1d).
# Set ENABLE_FLA_OPS=1 to install into a node-local directory (never mutating shared .venv)
# and prepend it to PYTHONPATH. Optional FLA_WHEEL_DIR installs offline from prebuilt wheels.
if [[ "${ENABLE_FLA_OPS:-0}" =~ ^(1|true|TRUE|yes|YES)$ ]]; then
    fla_site="${FLA_SITE_DIR:-/tmp/deepspec_fla_site}"
    export PYTHONPATH="${fla_site}${PYTHONPATH:+:$PYTHONPATH}"
    if ! .venv/bin/python -c "import fla, causal_conv1d" >/dev/null 2>&1; then
        echo "[launch_parallel] Installing flash-linear-attention + causal-conv1d into ${fla_site}..." >&2
        mkdir -p "${fla_site}"
        if [[ -z "${CUDA_HOME:-}" ]]; then
            for candidate in /usr/local/cuda-12.8 /usr/local/cuda; do
                if [[ -x "${candidate}/bin/nvcc" ]]; then
                    export CUDA_HOME="${candidate}"
                    export PATH="${candidate}/bin:${PATH}"
                    break
                fi
            done
        fi
        export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9;9.0}"
        export MAX_JOBS="${MAX_JOBS:-32}"
        uv_bin="$(command -v uv || true)"
        if [[ -z "${uv_bin}" && -x "${HOME:-/root}/.local/bin/uv" ]]; then
            uv_bin="${HOME:-/root}/.local/bin/uv"
        fi
        if [[ -n "${uv_bin}" ]]; then
            if [[ -n "${FLA_WHEEL_DIR:-}" && -d "${FLA_WHEEL_DIR}" ]]; then
                "${uv_bin}" pip install --python .venv/bin/python --target "${fla_site}" \
                    --no-index --find-links "${FLA_WHEEL_DIR}" --no-deps \
                    einops ninja fla-core flash-linear-attention causal-conv1d >&2
            else
                "${uv_bin}" pip install --python .venv/bin/python --target "${fla_site}" \
                    --no-deps einops ninja fla-core flash-linear-attention >&2
                PATH="${fla_site}/bin:${PATH}" \
                    "${uv_bin}" pip install --python .venv/bin/python --target "${fla_site}" \
                    --no-build-isolation --no-deps causal-conv1d >&2
            fi
        else
            if [[ -n "${FLA_WHEEL_DIR:-}" && -d "${FLA_WHEEL_DIR}" ]]; then
                .venv/bin/python -m pip install --target "${fla_site}" \
                    --no-index --find-links "${FLA_WHEEL_DIR}" --no-deps \
                    einops ninja fla-core flash-linear-attention causal-conv1d >&2
            else
                .venv/bin/python -m pip install --target "${fla_site}" \
                    --no-deps einops ninja fla-core flash-linear-attention >&2
                PATH="${fla_site}/bin:${PATH}" \
                    .venv/bin/python -m pip install --target "${fla_site}" \
                    --no-build-isolation --no-deps causal-conv1d >&2
            fi
        fi
    fi
fi

# Explicit command-line overrides take precedence over the job environment.
exec .venv/bin/python train.py "${env_opts[@]}" "$@"
