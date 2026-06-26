# `ternary_vit`

Vision experiments for **Low-Rank Ternary Adaptation for Fine-Tuning Transformers** on TernaryCLIP ViT-B/16.

Here we implement our paper's ImageNet-100 experiments for a ternary ViT-B/16 encoder from TernaryCLIP. The package is self-contained with respect to the rest of the repository: its Python modules import only `ternary_vit` internals plus external ML libraries, and it does not depend on `ternary_adapters` or `spinquant`.

## Layout

- `main_finetune_imagenet100.py`: main ImageNet-100 training entrypoint.
- `merge_qlora_requant_and_eval.py`: fold QLoRA into base weights, requantize to ternary weights, and evaluate.
- `ternary_layers.py`: ternary adapter and QLoRA layer implementations.
- `ternary_ops.py`: ternarization and STE helpers.
- `hf_loader.py`, `modeling.py`, `train_utils.py`, `lr_decay.py`, `randaug_uniform.py`: model loading, training, scheduling, and augmentation utilities.
- `scripts/`: portable local launchers and mode wrappers.
- `cluster_scripts/`: SLURM launch templates.
- `environment.yml`: ViT-specific Conda environment.

## Paper Experiment Modes

The main entrypoint is `main_finetune_imagenet100.py`:

```bash
python -m ternary_vit.main_finetune_imagenet100   --data_path /path/to/imagenet100   --output_dir ./output_local/example   --log_dir ./output_local/example   --ternary_mode ternary_adapter
```

Supported `--ternary_mode` values correspond to the ViT baselines in our paper:

- `full_finetune`: full ternary fine-tuning baseline using STE updates to the ternary base weights.
- `ternary_adapter`: low-rank ternary adaptation with a Kronecker multiplicative update, producing a directly merged 1.58-bit model.
- `qlora`: QLoRA-style additive low-rank baseline with 16-bit adapters on top of the ternary backbone.

After a QLoRA run, `merge_qlora_requant_and_eval.py` implements our paper's QLoRA requantization baseline by folding the additive adapter into the base weights, requantizing the result to ternary weights, and evaluating the single merged model. In our paper, this requantized QLoRA model reaches 78.9 Top-1 on ImageNet-100, while our native ternary adapter reaches 83.0 Top-1 as a merged 1.58-bit ViT.

## Dataset Layout

Point `--data_path` or `DATA_PATH` at an ImageNet-100 directory with this layout:

```text
imagenet100/
  train/
    class_a/xxx.jpg
    class_b/yyy.jpg
  val/
    class_a/zzz.jpg
    class_b/www.jpg
```

ImageNet-100 source is `https://www.kaggle.com/datasets/ambityga/imagenet100`.

## Hugging Face Access

The TernaryCLIP checkpoint is gated. Authenticate before running:

```bash
huggingface-cli login
```

## Script Launchers

Set `DATA_PATH` and use the wrappers under `scripts/`:

```bash
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_ta.sh
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_qlora.sh
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_fullft.sh
```

The generic launcher is `scripts/run_experiment.sh`:

```bash
DATA_PATH=/path/to/imagenet100 TERNARY_MODE=ternary_adapter LR=1.5e-3 ./ternary_vit/scripts/run_experiment.sh
```

## QLoRA Merge And Requantization

After a QLoRA run, fold LoRA into the base weights, requantize to ternary weights, and evaluate:

```bash
DATA_PATH=/path/to/imagenet100 CKPT=/path/to/full_checkpoint.pt ./ternary_vit/scripts/run_qlora_requant.sh
```

The underlying entrypoint is `merge_qlora_requant_and_eval.py`; `--ckpt` is required.

## Cluster Templates

`cluster_scripts/job.sbatch` and `cluster_scripts/submit_sweep.sh` are SLURM launch templates. Set `REPO_ROOT`, `DATA_PATH` or `DATA_TAR`, and cluster-specific placeholders before submitting.

## Environment

A ViT-specific environment is provided:

```bash
conda env create -f ternary_vit/environment.yml
conda activate ternaryclip-vit
```

W&B logging is optional. The portable launchers default to disabled logging unless you set `WANDB_MODE`.

