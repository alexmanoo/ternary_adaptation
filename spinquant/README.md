# `spinquant`

Bundled SpinQuant components used by the language-model experiments, adapted from the [SpinQuant repository](https://github.com/facebookresearch/SpinQuant).

We include the SpinQuant Python code needed by the LLaMA rotation, PTQ, and requantization paths required by our repository.

## How It Is Used Here

- `spinquant.eval_utils`: LLaMA modeling, rotation, and GPTQ/PTQ evaluation utilities.
- `spinquant.utils`: quantization wrappers, data/eval helpers, Hadamard utilities, and model transforms.
- `spinquant.train_utils`: training utilities needed by rotation optimization and requantization flows.
- `ptq_eval.py`, `ptq.py`, `ptq_gptq.py`, and `optimize_rotation.py`: standalone SpinQuant entrypoints retained for reproducibility.

The language training code imports this package directly, for example from `ternary_adapters.scripts.main` and `ternary_adapters.scripts.ppl_eval`.

## Extra Dependency

SpinQuant expects `fast_hadamard_transform` to be importable. Install it separately:

```bash
git clone https://github.com/Dao-AILab/fast-hadamard-transform.git
cd fast-hadamard-transform
pip install .
```

## Attribution

This code is adapted from SpinQuant: "SpinQuant: LLM Quantization with Learned Rotations".

```bibtex
@misc{liu2025spinquantllmquantizationlearned,
      title={SpinQuant: LLM quantization with learned rotations}, 
      author={Zechun Liu and Changsheng Zhao and Igor Fedorov and Bilge Soran and Dhruv Choudhary and Raghuraman Krishnamoorthi and Vikas Chandra and Yuandong Tian and Tijmen Blankevoort},
      year={2025},
      eprint={2405.16406},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2405.16406}, 
}
```

