#!/bin/sh

#SBATCH --partition=<PARTITION>
#SBATCH --qos=<QOS>
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --mail-type=BEGIN,END
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --output=slurm_logs/slurm-%n-%j.out
#SBATCH --error=slurm_logs/slurm-%n-%j.err

/usr/bin/scontrol show job -d "$SLURM_JOB_ID"

module load cuda/12.4 cudnn/12-8.9.1.23

/usr/bin/nvidia-smi

task_name="llama32-1b"
n_gpus=1
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
SCRIPTS_PATH="${REPO_ROOT}/cluster_scripts"
CONFIG_PATH="${REPO_ROOT}/configs"

accelerate_config_path="NONE"
config_file_path="${CONFIG_PATH}/training/config_sq_alpaca_qlora_1b.yml"

srun bash "${SCRIPTS_PATH}/run_accelerate.sh" "${task_name}" "${n_gpus}" "${config_file_path}" "${accelerate_config_path}"
