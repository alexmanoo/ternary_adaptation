"""
Uniform-magnitude RandAugment compatible with timm 0.3.2.

This mirrors timm's `rand_augment_transform` op set, but samples the magnitude
per-op from U(0, M) instead of using a fixed magnitude or a Gaussian magnitude
noise (`mstd`).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class RandAugUniformConfig:
    magnitude: float = 10.0
    num_layers: int = 2
    weight_idx: Optional[int] = None
    increasing: bool = False


class RandAugmentUniformMagnitude:
    def __init__(self, ops, num_layers: int = 2, choice_weights=None, magnitude: float = 10.0):
        self.ops = ops
        self.num_layers = int(num_layers)
        self.choice_weights = choice_weights
        self.magnitude = float(magnitude)

    def __call__(self, img):
        # Match expected RandAugment intent:
        # - uniform sampling: choose without replacement when possible
        # - weighted sampling: choose with replacement (weights are best-defined that way)
        replace = (self.choice_weights is not None) or (self.num_layers > len(self.ops))
        ops = np.random.choice(self.ops, self.num_layers, replace=replace, p=self.choice_weights)
        for op in ops:
            # Sample magnitude uniformly in [0, M]
            op.magnitude = random.random() * self.magnitude
            img = op(img)
        return img


def parse_randu_config(config_str: str) -> RandAugUniformConfig:
    """
    Parse a timm-like RandAugment config string but with prefix `randu`.

    Supported sections:
    - m: magnitude (e.g. m9)
    - n: num layers (e.g. n2)
    - w: weight index (e.g. w0)
    - inc: use increasing-severity ops (e.g. inc1)
    """

    cfg = RandAugUniformConfig()
    config = config_str.split("-")
    assert config[0] == "randu", f"Expected config starting with 'randu', got {config_str!r}"
    for c in config[1:]:
        cs = re.split(r"(\d.*)", c)
        if len(cs) < 2:
            continue
        key, val = cs[:2]
        if key == "m":
            cfg.magnitude = float(int(val))
        elif key == "n":
            cfg.num_layers = int(val)
        elif key == "w":
            cfg.weight_idx = int(val)
        elif key == "inc":
            cfg.increasing = bool(int(val))
        else:
            raise ValueError(f"Unknown randu config section {c!r} in {config_str!r}")
    return cfg


def rand_augment_uniform_transform(config_str: str, hparams: Optional[Dict[str, Any]] = None):
    """
    Create a uniform-magnitude RandAugment transform using timm's ops.

    Requires timm to be installed at runtime.
    """

    hparams = dict(hparams or {})
    # Ensure timm's AugmentOp doesn't apply Gaussian mstd.
    hparams.pop("magnitude_std", None)

    try:
        from timm.data import auto_augment as aa  # type: ignore
    except Exception as e:
        raise RuntimeError("timm is required to use randu-* RandAugment.") from e

    cfg = parse_randu_config(config_str)
    transforms = aa._RAND_INCREASING_TRANSFORMS if cfg.increasing else aa._RAND_TRANSFORMS
    ops = aa.rand_augment_ops(magnitude=cfg.magnitude, hparams=hparams, transforms=transforms)
    # Be extra safe: ensure Gaussian magnitude noise is disabled even if timm defaulted it elsewhere.
    for op in ops:
        if hasattr(op, "magnitude_std"):
            op.magnitude_std = 0.0
    choice_weights = None if cfg.weight_idx is None else aa._select_rand_weights(cfg.weight_idx, transforms=transforms)
    return RandAugmentUniformMagnitude(ops, num_layers=cfg.num_layers, choice_weights=choice_weights, magnitude=cfg.magnitude)

