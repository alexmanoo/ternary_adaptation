# `ternary_adapters`

Language-model code for **Low-Rank Ternary Adaptation for Fine-Tuning Transformers**.

Here we keep our training, model, quantization, dataset, and evaluation code for the language experiments in our paper. It supports ternarized LLaMA-3.2 1B/3B PTQ backbones, Falcon-E, and BitNet b1.58 2B4T.

## Main Entry Points

- `scripts/main.py`: primary training entrypoint for LLaMA and Falcon-style configs.
- `scripts/main_bitnet.py`: BitNet-specific training entrypoint.
- `scripts/ppl_eval.py`: perplexity and lm-evaluation-harness based evaluation.
- `scripts/calib.py` and `scripts/calib_layerwise.py`: adapter calibration helpers.

Run LLaMA/Falcon training with:

```bash
python -m ternary_adapters.scripts.main \
  --config configs/training/config_sq_llama1b.yml
```

Run BitNet training with:

```bash
python -m ternary_adapters.scripts.main_bitnet \
  --config configs/training/config_bitnet.yml
```

## Experiment Tracks

### Ternarized LLaMA-3.2 PTQ Backbones

Our LLaMA-3.2 1B/3B experiments use SpinQuant ternary PTQ backbones, fine-tune the ternary multiplicative adapters on Alpaca, and evaluate with zero-shot lm-evaluation-harness tasks plus WikiText-2 perplexity.

Relevant configs:

- `configs/training/config_sq_llama1b.yml`: LLaMA-3.2-1B, Alpaca, ternary adaptation.
- `configs/training/config_sq_llama3b.yml`: LLaMA-3.2-3B, Alpaca, ternary adaptation.

SpinQuant-enabled configs require local rotation and quantized-model artifacts such as `R.bin` and `qmodel.pth`; see `../configs/README.md`.

### QLoRA Requantization Baselines

Our QLoRA-style baselines train additive low-rank adapters and then merge and requantize the resulting weights back to 1.58-bit ternary weights. This path tests the dequantize-merge-requantize alternative that we compare against our native ternary merge.

Relevant configs:

- `configs/training/config_sq_alpaca_qlora_1b.yml`: LLaMA-3.2-1B, Alpaca, QLoRA-style baseline.
- `configs/training/config_sq_alpaca_qlora_3b.yml`: LLaMA-3.2-3B, Alpaca, QLoRA-style baseline.

### Pre-Trained Ternary LLMs

Our Falcon-E and BitNet experiments fine-tune pre-trained ternary backbones on GSM8K and report exact-match accuracy. In our paper, we use model-specific few-shot settings: 5-shot for Falcon-E and 4-shot for BitNet.

Relevant configs:

- `configs/training/config_falcon_e_1b_gsm8k.yml`: Falcon-E-1B-Instruct, GSM8K, ternary adaptation.
- `configs/training/config_falcon_e_3b_gsm8k.yml`: Falcon-E-3B-Instruct, GSM8K, ternary adaptation.
- `configs/training/config_bitnet.yml`: BitNet b1.58 2B4T, GSM8K.

## Package Structure

- `models/llama32/`: LLaMA-3.2 and Falcon-style wrappers, ternary linear layers, LoRA support, and SpinQuant-compatible loading.
- `models/llama32/BitLinear.py`: LLaMA/Falcon ternary adapter layers implementing Kronecker multiplicative updates.
- `models/bitnet/`: BitNet b1.58 wrappers and ternary adapter layers.
- `models/bitnet/BitLinearPackedAdapters.py`: BitNet packed ternary adapter layers.
- `dataset.py`: SFT dataset handling for Alpaca, GSM8K, and related language tasks.
- `train.py`: Hugging Face Trainer setup and logging hooks.
- `quantization.py`: ternarization and quantization/dequantization helpers.
- `utils.py`: model registry and small runtime utilities.

## Adapter Implementation Notes

The language adapters learn two small Kronecker factors whose ternarized product multiplicatively adapts the frozen ternary base weights. During training, real-valued proxy factors are optimized with STE-style ternarization in the forward pass.

We use balanced or normalized adapter initialization with sign compensation. This keeps the initial effective adapted weight equal to the base ternary weight before fine-tuning, instead of perturbing the model at step zero.

