#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TERNARY_MODE="${TERNARY_MODE:-full_finetune}"
export LR="${LR:-3.0e-4}"
export BATCH_SIZE="${BATCH_SIZE:-512}"
export ACCUM_ITER="${ACCUM_ITER:-4}"
exec "${SCRIPT_DIR}/run_experiment.sh" "$@"
