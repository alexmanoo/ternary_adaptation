#!/bin/sh

#SBATCH --partition=<PARTITION>
#SBATCH --qos=<QOS>
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --mail-type=BEGIN,END
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --output=slurm_logs/slurm-%n-%j.out
#SBATCH --error=slurm_logs/slurm-%n-%j.err

set -eu

/usr/bin/scontrol show job -d "$SLURM_JOB_ID"

module load cuda/12.4 cudnn/12-8.9.1.23

/usr/bin/nvidia-smi

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
TERNARY_VIT_DIR="${REPO_ROOT}/ternary_vit"
DATA_PATH="${DATA_PATH:-}"
DATA_TAR="${DATA_TAR:-}"
TMP_BASE="${SLURM_TMPDIR:-/tmp}"
TMP_DIR="${TMP_BASE}/ternary_vit/${SLURM_JOB_ID:-manual}"

if [ -z "${DATA_PATH}" ]; then
  if [ -z "${DATA_TAR}" ]; then
    echo "Set DATA_PATH to an extracted ImageNet-100 root or DATA_TAR to an imagenet100.tar archive." >&2
    exit 1
  fi
  mkdir -p "${TMP_DIR}"
  rsync -a --info=progress2 "${DATA_TAR}" "${TMP_DIR}/imagenet100.tar"
  tar -xf "${TMP_DIR}/imagenet100.tar" -C "${TMP_DIR}/"
  DATA_PATH="${TMP_DIR}/imagenet100"
fi

STRATEGY="${STRATEGY:?must set STRATEGY (full_finetune|ternary_adapter|qlora)}"
LR="${LR:?must set LR (e.g. 3.0e-4)}"
DATETIME=$(date +%Y%m%d_%H%M%S)
RUN_NAME="${RUN_NAME:-${STRATEGY}_lr${LR}_${DATETIME}}"
OUTPUT_DIR="${OUTPUT_DIR:-${TERNARY_VIT_DIR}/output_local/${RUN_NAME}}"

srun env \
  DATA_PATH="${DATA_PATH}" \
  TERNARY_MODE="${STRATEGY}" \
  LR="${LR}" \
  RUN_NAME="${RUN_NAME}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  WANDB_MODE="${WANDB_MODE:-offline}" \
  "${TERNARY_VIT_DIR}/scripts/run_experiment.sh"
