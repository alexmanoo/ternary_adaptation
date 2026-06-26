#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TERNARY_VIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TERNARY_VIT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

DATA_PATH="${DATA_PATH:-${1:-}}"
CKPT="${CKPT:-${2:-}}"
if [[ -z "${DATA_PATH}" || -z "${CKPT}" ]]; then
  echo "Usage: DATA_PATH=/path/to/imagenet100 CKPT=/path/to/full_checkpoint.pt $0" >&2
  echo "       or: $0 /path/to/imagenet100 /path/to/full_checkpoint.pt" >&2
  exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-${TERNARY_VIT_DIR}/output_local/qlora_merged_requant}"
LORA_RANK="${LORA_RANK:-1}"

cd "${REPO_ROOT}"
python -m ternary_vit.merge_qlora_requant_and_eval   --data_path "${DATA_PATH}"   --ckpt "${CKPT}"   --output_dir "${OUTPUT_DIR}"   --lora_rank "${LORA_RANK}"
