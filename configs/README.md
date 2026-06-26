# `configs`

YAML configs for language-model training and evaluation. These files are runnable templates for our code. Some placeholders and settings might need to be adjusted for exact reproduction of our reported numbers.

## Training Configs

Located in `configs/training/`:

- `config_sq_llama1b.yml`: LLaMA-3.2-1B, Alpaca, ternary adaptation on a SpinQuant ternary PTQ backbone.
- `config_sq_llama3b.yml`: LLaMA-3.2-3B, Alpaca, ternary adaptation on a SpinQuant ternary PTQ backbone.
- `config_sq_alpaca_qlora_1b.yml`: LLaMA-3.2-1B, Alpaca, QLoRA-style additive baseline with merge and SpinQuant requantization enabled.
- `config_sq_alpaca_qlora_3b.yml`: LLaMA-3.2-3B, Alpaca, QLoRA-style additive baseline with merge and SpinQuant requantization enabled.
- `config_falcon_e_1b_gsm8k.yml`: Falcon-E-1B-Instruct, GSM8K, ternary adaptation.
- `config_falcon_e_3b_gsm8k.yml`: Falcon-E-3B-Instruct, GSM8K, ternary adaptation.
- `config_bitnet.yml`: BitNet b1.58 2B4T, GSM8K.

Run a config with:

```bash
python -m ternary_adapters.scripts.main --config configs/training/config_sq_llama1b.yml
```

For BitNet:

```bash
python -m ternary_adapters.scripts.main_bitnet --config configs/training/config_bitnet.yml
```

## Evaluation Configs

Located in `configs/eval/`:

- `config_eval.yml`: YAML-driven wrapper config for `ternary_adapters.scripts.ppl_eval`.

```bash
bash cluster_scripts/run_eval.sh eval 1 configs/eval/config_eval.yml
```

## Paper Protocol Notes

Our paper reports PTQ LLaMA benchmark results with `lm_eval_num_fewshot: 0` on the zero-shot task suite, plus WikiText-2 perplexity. The LLaMA training configs already follow this zero-shot setting.

In our paper, GSM8K uses model-specific few-shot settings: Falcon-E is reported with 5-shot evaluation and BitNet b1.58 2B4T with 4-shot evaluation. Some configs are general templates; for example, `configs/eval/config_eval.yml`  has an 8-shot GSM8K eval setting.

The Falcon-E training configs use the Hugging Face IDs `tiiuae/Falcon-E-1B-Instruct` and `tiiuae/Falcon-E-3B-Instruct`. If you use `configs/eval/config_eval.yml`, replace its `base_model_path` with the exact model family and checkpoint you intend to evaluate.

QLoRA baseline configs are additive-adapter runs. They become comparable to our paper's merged 1.58-bit setting only when `merge_before_eval` and `requantize_with_spinquant` are enabled and the required SpinQuant artifacts are available.

