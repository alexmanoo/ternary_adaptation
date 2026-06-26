#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_FILE="${SBATCH_FILE:-${SCRIPT_DIR}/job.sbatch}"

submit_grid() {
  local strategy="$1"
  shift
  for lr in "$@"; do
    echo "Submitting: STRATEGY=${strategy} LR=${lr}"
    jobid="$(sbatch --export=ALL,STRATEGY="${strategy}",LR="${lr}" "${SBATCH_FILE}" | awk '{print $4}')"
    echo "Submitted: jobid=${jobid} STRATEGY=${strategy} LR=${lr}"
  done
}

submit_grid full_finetune 3.0e-4 5.0e-4 1.0e-4
submit_grid ternary_adapter 1.0e-3 1.5e-3 2.0e-3
submit_grid qlora 2.0e-4 5.0e-4 1.0e-3
