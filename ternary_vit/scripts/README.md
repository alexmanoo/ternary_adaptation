# `ternary_vit/scripts`

Portable launchers for the ViT/ImageNet-100 experiments.

## Launchers

- `run_experiment.sh`: generic launcher. Configure with env vars such as `TERNARY_MODE`, `DATA_PATH`, `LR`, `BATCH_SIZE`, `ACCUM_ITER`, and `WANDB_MODE`.
- `run_ta.sh`: ternary-adapter preset wrapper.
- `run_qlora.sh`: QLoRA preset wrapper.
- `run_fullft.sh`: full-finetuning preset wrapper.
- `run_qlora_requant.sh`: fold QLoRA into the base weights, requantize, and evaluate. Requires `DATA_PATH` and `CKPT`.

## Examples

```bash
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_ta.sh
DATA_PATH=/path/to/imagenet100 TERNARY_MODE=qlora LR=2e-4 ./ternary_vit/scripts/run_experiment.sh
DATA_PATH=/path/to/imagenet100 CKPT=/path/to/full_checkpoint.pt ./ternary_vit/scripts/run_qlora_requant.sh
```

These scripts resolve `PYTHONPATH` relative to the repository root.
