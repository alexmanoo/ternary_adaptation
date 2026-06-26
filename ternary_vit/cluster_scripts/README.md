# `ternary_vit/cluster_scripts`

SLURM launch templates for ViT experiments.

- `job.sbatch`: generic single-experiment template. Set `STRATEGY`, `LR`, and either `DATA_PATH` or `DATA_TAR`.
- `submit_sweep.sh`: submits a small learning-rate sweep for full fine-tuning, ternary adaptation, and QLoRA.

Before use, replace site-specific placeholders in `job.sbatch`:

- `<PARTITION>`
- `<QOS>`
- `<GPU_TYPE>`
- CUDA/cuDNN module commands

Example:

```bash
REPO_ROOT=/path/to/ternary_adaptation DATA_PATH=/path/to/imagenet100 STRATEGY=ternary_adapter LR=1.5e-3 sbatch ternary_vit/cluster_scripts/job.sbatch
```
