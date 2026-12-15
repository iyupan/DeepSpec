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
        mkdir -p "${fla_site}"
        uv_bin="$(command -v uv || true)"
        if [[ -z "${uv_bin}" && -x "${HOME:-/root}/.local/bin/uv" ]]; then
            uv_bin="${HOME:-/root}/.local/bin/uv"
        fi
        fla_pip_install() {
            if [[ -n "${uv_bin}" ]]; then
                UV_LINK_MODE=copy "${uv_bin}" pip install --python .venv/bin/python --target "${fla_site}" "$@" >&2
            else
                .venv/bin/python -m pip install --target "${fla_site}" "$@" >&2
            fi
        }
        if ! .venv/bin/python -c "import fla" >/dev/null 2>&1; then
            echo "[launch_parallel] Installing flash-linear-attention into ${fla_site}..." >&2
            if [[ -n "${FLA_WHEEL_DIR:-}" && -d "${FLA_WHEEL_DIR}" ]]; then
                fla_pip_install --no-index --find-links "${FLA_WHEEL_DIR}" --no-deps \
                    einops fla-core flash-linear-attention
            else
                fla_pip_install --no-deps einops fla-core flash-linear-attention
            fi
        fi
        if ! .venv/bin/python -c "import causal_conv1d" >/dev/null 2>&1; then
            echo "[launch_parallel] Installing causal-conv1d into ${fla_site}..." >&2
            if [[ -n "${FLA_WHEEL_DIR:-}" && -d "${FLA_WHEEL_DIR}" ]]; then
                fla_pip_install --no-index --find-links "${FLA_WHEEL_DIR}" --no-deps causal-conv1d || \
                    echo "[launch_parallel] WARNING: causal-conv1d offline install failed; continuing with fla-only fast path." >&2
            else
                causal_conv1d_ver="${CAUSAL_CONV1D_VERSION:-1.7.0}"
                wheel_url="${CAUSAL_CONV1D_WHEEL_URL:-}"
                if [[ -z "${wheel_url}" ]]; then
                    wheel_url="$(CAUSAL_CONV1D_VERSION="${causal_conv1d_ver}" .venv/bin/python -c '
import os, sys, torch
if torch.version.cuda:
    ver = os.environ["CAUSAL_CONV1D_VERSION"]
    cu = "cu" + torch.version.cuda.split(".")[0]
    tv = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    print(f"https://github.com/Dao-AILab/causal-conv1d/releases/download/v{ver}/causal_conv1d-{ver}%2B{cu}torch{tv}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl")
' 2>/dev/null || true)"
                fi
                if [[ -n "${wheel_url}" ]] && fla_pip_install --no-deps "${wheel_url}"; then
                    :
                else
                    echo "[launch_parallel] Prebuilt causal-conv1d wheel unavailable; attempting source build..." >&2
                    (
                        unset NVIDIA_PYTORCH_VERSION
                        torch_cuda="$(.venv/bin/python -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)"
                        if [[ -n "${torch_cuda}" && -x "/usr/local/cuda-${torch_cuda}/bin/nvcc" ]]; then
                            export CUDA_HOME="/usr/local/cuda-${torch_cuda}"
                            export PATH="${CUDA_HOME}/bin:${PATH}"
                        elif [[ -z "${CUDA_HOME:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
                            export CUDA_HOME="/usr/local/cuda"
                            export PATH="${CUDA_HOME}/bin:${PATH}"
                        fi
                        export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9;9.0}"
                        export MAX_JOBS="${MAX_JOBS:-32}"
                        fla_pip_install --no-deps ninja
                        PATH="${fla_site}/bin:${PATH}" \
                            fla_pip_install --no-build-isolation --no-deps "causal-conv1d==${causal_conv1d_ver}"
                    ) || echo "[launch_parallel] WARNING: causal-conv1d install failed; continuing with fla-only fast path." >&2
                fi
            fi
        fi
    fi
fi

# Explicit command-line overrides take precedence over the job environment.
exec .venv/bin/python train.py "${env_opts[@]}" "$@"
