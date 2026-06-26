#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TERNARY_VIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TERNARY_VIT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

TERNARY_MODE="${TERNARY_MODE:-${1:-ternary_adapter}}"  # full_finetune|ternary_adapter|qlora
DATA_PATH="${DATA_PATH:-${2:-}}"
if [[ -z "${DATA_PATH}" ]]; then
  echo "DATA_PATH must point to ImageNet-100 root containing train/ and val/." >&2
  exit 1
fi

LR="${LR:-1.5e-3}"
BATCH_SIZE="${BATCH_SIZE:-128}"
ACCUM_ITER="${ACCUM_ITER:-16}"
EPOCHS="${EPOCHS:-50}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-10}"
LAYER_DECAY="${LAYER_DECAY:-1.0}"
MIN_LR="${MIN_LR:-1e-6}"
LORA_RANK="${LORA_RANK:-1}"
VISION_DTYPE="${VISION_DTYPE:-float32}"
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_PROJECT="${WANDB_PROJECT:-ternary_vit}"
RUN_NAME="${RUN_NAME:-${TERNARY_MODE}_lr${LR}}"
OUTPUT_DIR="${OUTPUT_DIR:-${TERNARY_VIT_DIR}/output_local/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}}"

wandb_args=()
if [[ "${WANDB_MODE}" != "disabled" ]]; then
  wandb_args=(--wandb --wandb_project "${WANDB_PROJECT}" --wandb_mode "${WANDB_MODE}" --wandb_run_name "${RUN_NAME}")
fi

cd "${REPO_ROOT}"
python -m ternary_vit.main_finetune_imagenet100   --data_path "${DATA_PATH}"   --output_dir "${OUTPUT_DIR}"   --log_dir "${LOG_DIR}"   "${wandb_args[@]}"   --epochs "${EPOCHS}"   --warmup_epochs "${WARMUP_EPOCHS}"   --batch_size "${BATCH_SIZE}"   --accum_iter "${ACCUM_ITER}"   --layer_decay "${LAYER_DECAY}"   --lr "${LR}"   --min_lr "${MIN_LR}"   --ternary_mode "${TERNARY_MODE}"   --lora_rank "${LORA_RANK}"   --vision_dtype "${VISION_DTYPE}"
