#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TERNARY_MODE="${TERNARY_MODE:-ternary_adapter}"
export LR="${LR:-1.5e-3}"
export BATCH_SIZE="${BATCH_SIZE:-128}"
export ACCUM_ITER="${ACCUM_ITER:-16}"
exec "${SCRIPT_DIR}/run_experiment.sh" "$@"
