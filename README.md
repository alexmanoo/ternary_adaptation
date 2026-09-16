# Low-Rank Ternary Adaptation for Fine-Tuning Transformers

We provide our code for **Low-Rank Ternary Adaptation for Fine-Tuning Transformers** by Alexandru-Dragos Manolache, Yunqiang Li, and Jan van Gemert.

Our paper studies parameter-efficient fine-tuning for transformers whose weights are restricted to the ternary domain `{-1, 0, +1}`. Standard LoRA-style additive adapters are breaking in this setting: after merging, the adapted weights leave the ternary domain unless the model is dequantized and then requantized, which can erase much of the benefit of 1.58-bit weights.

Our method implements a low-rank ternary adapter through a **multiplicative ternary update**. For each ternary base weight matrix `W_tern`, the adapter learns two small ternary Kronecker factors `A` and `B` and merges them by element-wise multiplication:

```text
W_merged = W_tern ⊙ (A ⊗ B)
```

`A` and `B` are optimized through real-valued proxies, ternarized in the forward pass, and trained with a straight-through estimator. Each entry of `A ⊗ B` performs one of three discrete operations on the base weight: keep it, zero it, or flip its sign. The merged model remains strictly ternary, needs no dequantization or post-hoc requantization, and discards the adapter parameters after merge for zero inference-time adapter overhead.

A structural limitation follows from the multiplicative form: base weights that are already zero cannot be reactivated, because `0` multiplied by any ternary adapter value remains `0`. The Kronecker structure is also most natural for layer shapes with useful integer factorizations.

## Repository Layout

- `ternary_adapters/`: language-model training and evaluation code for ternary adaptation, QLoRA baselines, Falcon-E, and BitNet.
- `ternary_vit/`: vision experiments for TernaryCLIP ViT-B/16 on ImageNet-100, including full fine-tuning, ternary adaptation, QLoRA, and QLoRA merge/requantization.
- `spinquant/`: bundled SpinQuant components used for LLaMA rotation, post-training quantization, and requantization paths.
- `configs/`: YAML configs for language-model training and evaluation.
- `cluster_scripts/`: portable launcher and SLURM templates for language experiments.
- `environment.yml`: main Conda environment for the language experiments.

## Experiments

Our code covers the language and vision tracks we report in our paper.

Ternarized LLaMA-3.2 1B/3B experiments start from SpinQuant PTQ backbones, fine-tune on Alpaca, and evaluate with zero-shot lm-evaluation-harness tasks plus WikiText-2 perplexity. Use `configs/training/config_sq_llama1b.yml` and `configs/training/config_sq_llama3b.yml` for ternary adaptation, and `configs/training/config_sq_alpaca_qlora_1b.yml` or `configs/training/config_sq_alpaca_qlora_3b.yml` for the QLoRA-style merge/requantization baselines.

Pre-trained ternary LLM experiments fine-tune Falcon-E 1B/3B and BitNet b1.58 2B4T on GSM8K. In our paper, we report exact-match accuracy with model-specific few-shot settings: 5-shot for Falcon-E and 4-shot for BitNet. Use `configs/training/config_falcon_e_1b_gsm8k.yml`, `configs/training/config_falcon_e_3b_gsm8k.yml`, and `configs/training/config_bitnet.yml`.

The vision track fine-tunes a TernaryCLIP ViT-B/16 encoder on ImageNet-100. The `ternary_vit/` entrypoints cover full ternary fine-tuning, ternary adaptation, QLoRA with 16-bit adapters, and QLoRA merge followed by ternary requantization.

### Results


| Track                                | Baseline                 | Our merged ternary adapter | Improvement       |
| ------------------------------------ | ------------------------ | -------------------------- | ----------------- |
| LLaMA-3.2-3B, average accuracy       | 31.9, ternary SpinQuant  | 38.3                       | +6.4 points       |
| LLaMA-3.2-3B, WikiText-2 PPL         | 45.6, ternary SpinQuant  | 22.3                       | -23.3 PPL         |
| Ternary ViT-B/16, ImageNet-100 Top-1 | 78.9, requantized QLoRA  | 83.0                       | +4.1 points       |
| Pre-trained ternary LLMs, GSM8K EM   | frozen ternary baselines | adapter-tuned models       | ~ +1 to +3 points |


## Running Language Experiments

Training is driven by YAML configs under `configs/training/`.

```bash
python -m ternary_adapters.scripts.main \
  --config configs/training/config_sq_llama1b.yml
```

Useful configs:

- `config_sq_llama1b.yml`: LLaMA-3.2-1B, Alpaca, ternary adaptation.
- `config_sq_llama3b.yml`: LLaMA-3.2-3B, Alpaca, ternary adaptation.
- `config_sq_alpaca_qlora_1b.yml`: LLaMA-3.2-1B, Alpaca, QLoRA-style baseline with merge/requantization.
- `config_sq_alpaca_qlora_3b.yml`: LLaMA-3.2-3B, Alpaca, QLoRA-style baseline with merge/requantization.
- `config_falcon_e_1b_gsm8k.yml`: Falcon-E-1B-Instruct, GSM8K, ternary adaptation.
- `config_falcon_e_3b_gsm8k.yml`: Falcon-E-3B-Instruct, GSM8K, ternary adaptation.
- `config_bitnet.yml`: BitNet b1.58 2B4T, GSM8K.

BitNet has a separate entrypoint:

```bash
python -m ternary_adapters.scripts.main_bitnet \
  --config configs/training/config_bitnet.yml
```

Evaluation uses `ppl_eval.py` directly or the YAML-driven wrapper:

```bash
python -m ternary_adapters.scripts.ppl_eval \
  --model_path meta-llama/Llama-3.2-1B \
  --checkpoint_dir /path/to/checkpoint \
  --eval_tasks gsm8k

bash cluster_scripts/run_eval.sh eval 1 configs/eval/config_eval.yml
```

## Running Vision Experiments

The ViT experiments live in `ternary_vit/` and use the gated Hugging Face model `zhangsq-nju/TernaryCLIP_ViT-B-16`. Authenticate with Hugging Face before running.

```bash
huggingface-cli login
```

Run a ternary-adapter ViT experiment on ImageNet-100:

```bash
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_ta.sh
```

Other wrappers:

```bash
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_fullft.sh
DATA_PATH=/path/to/imagenet100 ./ternary_vit/scripts/run_qlora.sh
DATA_PATH=/path/to/imagenet100 CKPT=/path/to/full_checkpoint.pt ./ternary_vit/scripts/run_qlora_requant.sh
```

The generic ViT launcher is `ternary_vit/scripts/run_experiment.sh`; set `TERNARY_MODE` to `full_finetune`, `ternary_adapter`, or `qlora`.

## Installation

Create the main environment:

```bash
conda env create -f environment.yml
conda activate tn
```

SpinQuant paths require `fast_hadamard_transform` to be importable. Install it separately unless you vendor it into this repository:

```bash
git clone https://github.com/Dao-AILab/fast-hadamard-transform.git
cd fast-hadamard-transform
pip install .
```

The ViT experiments have their own environment file:

```bash
conda env create -f ternary_vit/environment.yml
conda activate ternaryclip-vit
```

## Data and Model Access

- LLaMA-3.2 models may require accepting the Meta LLaMA license on Hugging Face.
- SpinQuant-enabled LLaMA configs require local `R.bin` and `qmodel.pth` artifacts obtained from ternary quantization using SpinQuant.
- `zhangsq-nju/TernaryCLIP_ViT-B-16` is locked and requires Hugging Face authentication.
- ImageNet-100 should be arranged as `train/` and `val/` folders under one root directory.
- GSM8K, Alpaca, WikiText, and other language datasets are loaded through the Hugging Face `datasets` ecosystem where supported by the scripts.

## Logging

Many language configs use `report_to: "wandb"`. ViT launchers default to `WANDB_MODE=disabled`, and cluster templates default to offline mode. Set W&B variables explicitly if you want online logging.

## Cluster Scripts

`cluster_scripts/` and `ternary_vit/cluster_scripts/` are templates. They contain placeholders such as `<PARTITION>`, `<QOS>`, and `<GPU_TYPE>`. Set `REPO_ROOT`, `DATA_PATH`, `DATA_TAR`, and cluster-specific options before submitting jobs.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{manolache2026low,
  title={Low-Rank Ternary Adaptation for Fine-Tuning Transformers},
  author={Manolache, Alexandru-Dragos and Li, Yunqiang and van Gemert, Jan},
  journal={arXiv preprint arXiv:2608.24469},
  year={2026}
}
```
