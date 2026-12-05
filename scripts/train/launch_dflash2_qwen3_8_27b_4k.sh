#!/usr/bin/env bash
set -euo pipefail
export CONFIG_PATH="${CONFIG_PATH:-${config_path:-config/dflash2/dflash2_qwen3_8_27b_4k.py}}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch_parallel.sh" "$@"
