#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TERNARY_MODE="${TERNARY_MODE:-qlora}"
export LR="${LR:-2.0e-4}"
export BATCH_SIZE="${BATCH_SIZE:-128}"
export ACCUM_ITER="${ACCUM_ITER:-16}"
export LORA_RANK="${LORA_RANK:-1}"
exec "${SCRIPT_DIR}/run_experiment.sh" "$@"
