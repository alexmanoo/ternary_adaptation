#!/bin/bash
set -euo pipefail

echo "------ Start run_accelerate.sh"

# Run this script from anywhere inside the repository; it resolves paths relative to itself.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

FAST_HADAMARD_PATH="${FAST_HADAMARD_PATH:-}"
if [[ -n "${FAST_HADAMARD_PATH}" ]]; then
    export PYTHONPATH="${FAST_HADAMARD_PATH}:${PYTHONPATH}"
fi

export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-DETAIL}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

task_name="${1:-train}"
n_gpus="${2:-1}"
config_file_path="${3:-${REPO_ROOT}/configs/training/config_sq_alpaca_qlora_1b.yml}"
accelerate_config_path="${4:-NONE}"

echo "Starting task ${task_name} using config: ${config_file_path}"

nproc_per_node="${n_gpus}"
if [[ "${nproc_per_node}" == "1" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
elif [[ "${nproc_per_node}" == "2" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
    export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PXB}"
else
    echo "Unsupported n_gpus value: ${nproc_per_node}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
if [[ "${accelerate_config_path}" == "NONE" ]]; then
    python3 -m ternary_adapters.scripts.main --config "${config_file_path}"
else
    accelerate launch --config_file "${accelerate_config_path}" -m ternary_adapters.scripts.main --config "${config_file_path}"
fi

echo "------ Done run_accelerate.sh"
