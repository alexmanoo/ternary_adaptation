"""
TernaryCLIP ViT-B/16 image-encoder fine-tuning utilities.

This module focuses on loading the HuggingFace model
`zhangsq-nju/TernaryCLIP_ViT-B-16` and fine-tuning the *vision* tower only.
"""

from .hf_loader import load_ternaryclip_vit_b16_image_encoder
from .modeling import TernaryCLIPImageClassifier

__all__ = [
    "load_ternaryclip_vit_b16_image_encoder",
    "TernaryCLIPImageClassifier",
]

