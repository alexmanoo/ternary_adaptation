# `cluster_scripts`

Portable launcher and SLURM templates for language-model experiments.

These scripts are examples, not cluster-ready defaults. Replace placeholder SLURM values and set paths for your environment before submitting jobs.

## Files

- `run_accelerate.sh`: local or multi-GPU training wrapper for `ternary_adapters.scripts.main`.
- `run_eval.sh`: YAML-driven evaluation wrapper for `ternary_adapters.scripts.ppl_eval`.
- `accelerate_config.yaml`: example Accelerate multi-GPU config.
- `job.sbatch`: generic SLURM template with placeholders.

## Examples

Single-process training:

```bash
bash cluster_scripts/run_accelerate.sh train 1 configs/training/config_sq_llama1b.yml NONE
```

Accelerate training:

```bash
bash cluster_scripts/run_accelerate.sh train 2 \
  configs/training/config_sq_llama3b.yml \
  cluster_scripts/accelerate_config.yaml
```

Evaluation:

```bash
bash cluster_scripts/run_eval.sh eval 1 configs/eval/config_eval.yml
```

## Required Customization

- Replace `<PARTITION>`, `<QOS>`, and `<GPU_TYPE>` in `job.sbatch`.
- Set `FAST_HADAMARD_PATH` if `fast_hadamard_transform` is available from a local checkout rather than the active Python environment.
- Confirm W&B behavior before running on a cluster.
