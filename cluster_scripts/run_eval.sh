#!/bin/bash
set -euo pipefail

echo "------ Start run_eval.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

FAST_HADAMARD_PATH="${FAST_HADAMARD_PATH:-}"
if [[ -n "${FAST_HADAMARD_PATH}" ]]; then
    export PYTHONPATH="${FAST_HADAMARD_PATH}:${PYTHONPATH}"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

task_name="${1:-eval}"
n_gpus="${2:-1}"
config_file_path="${3:-${REPO_ROOT}/configs/eval/config_eval.yml}"

echo "Starting eval task ${task_name} using config: ${config_file_path}"

mapfile -t cfg_values < <(python3 - "${config_file_path}" <<'PYCODE'
import sys, yaml
path = sys.argv[1]
with open(path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
for key in ("base_model_path", "wandb_run_name", "lm_eval_batch_size", "lm_eval_num_fewshot", "eval_tasks"):
    if key not in cfg or cfg[key] in (None, ""):
        raise KeyError(f"Missing or empty '{key}' in {path}")
checkpoint_dir = cfg.get("checkpoint_dir") or ""
for value in (
    cfg["base_model_path"],
    checkpoint_dir,
    cfg["wandb_run_name"],
    cfg["lm_eval_batch_size"],
    cfg["lm_eval_num_fewshot"],
    ",".join(cfg["eval_tasks"]),
):
    print(value)
PYCODE
)

if [[ "${#cfg_values[@]}" -ne 6 ]]; then
    echo "Expected 6 values from ${config_file_path}, got ${#cfg_values[@]}" >&2
    exit 1
fi

base_model_path="${cfg_values[0]}"
checkpoint_dir="${cfg_values[1]}"
wandb_run_name="${cfg_values[2]}"
lm_eval_batch_size="${cfg_values[3]}"
lm_eval_num_fewshot="${cfg_values[4]}"
lm_eval_tasks="${cfg_values[5]}"

echo "→ base_model_path:      ${base_model_path}"
echo "→ checkpoint_dir:       ${checkpoint_dir}"
echo "→ wandb_run_name:       ${wandb_run_name}"
echo "→ lm_eval_batch_size:   ${lm_eval_batch_size}"
echo "→ lm_eval_num_fewshot:  ${lm_eval_num_fewshot}"
echo "→ lm_eval_tasks:        ${lm_eval_tasks}"
echo ""

cd "${REPO_ROOT}"
python3 -m ternary_adapters.scripts.ppl_eval \
    --model_path "${base_model_path}" \
    --checkpoint_dir "${checkpoint_dir}" \
    --wandb_run_name "${wandb_run_name}" \
    --lm_eval_batch_size "${lm_eval_batch_size}" \
    --lm_eval_num_fewshot "${lm_eval_num_fewshot}" \
    --lm_eval_tasks "${lm_eval_tasks}"

echo "------ Done run_eval.sh"
