#!/usr/bin/env python3
"""
Load a QLoRA-finetuned checkpoint, fold LoRA into base weights, requantize to
ternary with abs-mean scaling, then evaluate on ImageNet-100 val split.

Intended usage (example):
  python -m ternary_vit.merge_qlora_requant_and_eval \\
    --data_path /path/to/imagenet100 \\
    --ckpt ./output_local/qlora_test/full_checkpoint.pt \\
    --output_dir ./output_local/qlora_test_merged \\
    --lora_rank 1
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torchvision import datasets, transforms
import PIL

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from ternary_vit.hf_loader import load_ternaryclip_vit_b16_image_encoder
from ternary_vit.modeling import TernaryCLIPImageClassifier
from ternary_vit.ternary_layers import TernaryLoRALinear, replace_linear_modules_
from ternary_vit.ternary_ops import ternarize_absmean
from ternary_vit.train_utils import evaluate, load_checkpoint_if_present


CLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)


def build_transform(*, args) -> transforms.Compose:
    if args.normalize == "clip":
        mean, std = CLIP_DEFAULT_MEAN, CLIP_DEFAULT_STD
    elif args.normalize == "imagenet":
        mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    else:
        raise ValueError(f"Unknown normalize={args.normalize!r}")

    crop_pct = 224 / 256 if args.input_size <= 224 else 1.0
    size = int(args.input_size / crop_pct)
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=PIL.Image.BICUBIC),
            transforms.CenterCrop(args.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_val_dataset(*, args):
    transform = build_transform(args=args)
    root = os.path.join(args.data_path, "val")
    return datasets.ImageFolder(root, transform=transform)


@torch.no_grad()
def fold_lora_and_requantize_absmean_(model: torch.nn.Module) -> Dict[str, float]:
    """
    In-place:
      - W_eff = W_base + (B @ A) for each TernaryLoRALinear
      - ternarize W_eff using abs-mean scaling
      - store back as (base_ternary, base_scale) decomposition
      - zero LoRA B (and optionally A) so forward becomes pure base

    Returns summary stats for logging.
    """
    n_layers = 0
    sum_absmean_before = 0.0
    sum_absmean_after = 0.0
    sum_nz_frac = 0.0

    for m in model.modules():
        if not isinstance(m, TernaryLoRALinear):
            continue

        n_layers += 1
        # Compute in float32 to avoid rounding when base buffers are fp16/bf16.
        w_base_f32 = (m.base_ternary.detach().float() * m.base_scale.detach().float())
        delta_f32 = (m.lora_B.detach().float() @ m.lora_A.detach().float())
        w_eff = (w_base_f32 + delta_f32).to(dtype=torch.float32)

        # Target abs-mean scaling (same definition as `ternarize_absmean`).
        # Note: `ternarize_absmean` would return q*target_scale, whose abs-mean is
        # target_scale * mean(abs(q)). To keep *abs-mean* equal to the target,
        # we compensate for sparsity by dividing by mean(abs(q)).
        _w_q_naive, stats = ternarize_absmean(w_eff)
        target_scale = stats.scale.to(dtype=torch.float32)
        q = torch.clamp(torch.round(w_eff / target_scale), -1.0, 1.0)
        q_absmean = q.abs().mean()
        x = target_scale / torch.clamp(q_absmean, min=1e-6)
        absmean_before = float((target_scale - w_eff.new_tensor(1e-6)).item())
        nz_frac = float((q != 0).float().mean().item())

        # Cast back to module dtype/device.
        q = q.to(device=m.base_ternary.device, dtype=m.base_ternary.dtype)
        x = x.to(device=m.base_scale.device, dtype=m.base_scale.dtype)

        m.base_ternary.copy_(q)
        m.base_scale.copy_(x)

        # Ensure LoRA update is zeroed going forward.
        m.lora_B.zero_()

        absmean_after = float((m.base_ternary * m.base_scale).float().abs().mean().item())

        sum_absmean_before += absmean_before
        sum_absmean_after += absmean_after
        sum_nz_frac += nz_frac

    if n_layers == 0:
        raise RuntimeError("No TernaryLoRALinear modules found to fold. Did you load the model in qlora mode?")

    return {
        "n_layers": float(n_layers),
        "avg_absmean_before": sum_absmean_before / n_layers,
        "avg_absmean_after": sum_absmean_after / n_layers,
        "avg_nz_frac": sum_nz_frac / n_layers,
    }


def _save_merged_artifacts(*, output_dir: str, model: TernaryCLIPImageClassifier, args) -> Tuple[Path, Path]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    encoder_state = {k: v.detach().cpu() for k, v in model.vision_model.state_dict().items()}
    head_state = {k: v.detach().cpu() for k, v in model.head.state_dict().items()}

    enc_path = outdir / "encoder_only_merged_ternary.pt"
    full_path = outdir / "full_checkpoint_merged_ternary.pt"

    torch.save(encoder_state, enc_path)
    torch.save(
        {
            "merged_from": str(args.ckpt),
            "model_id": args.model_id,
            "vision_dtype": args.vision_dtype,
            "use_projection": bool(args.use_projection),
            "encoder": encoder_state,
            "head": head_state,
            "args": vars(args),
        },
        full_path,
    )
    return enc_path, full_path


def get_args_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Fold QLoRA + requantize + evaluate", add_help=True)

    # Dataset / eval
    p.add_argument("--data_path", required=True, type=str, help="ImageNet-100 root (contains train/val).")
    p.add_argument("--batch_size", default=256, type=int)
    p.add_argument("--num_workers", default=8, type=int)
    p.add_argument("--pin_mem", action="store_true", default=True)
    p.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    p.add_argument("--device", default="cuda", type=str)

    # Model / HF
    p.add_argument("--model_id", default="zhangsq-nju/TernaryCLIP_ViT-B-16", type=str)
    p.add_argument("--hf_cache_dir", default=None, type=str)
    p.add_argument("--hf_token", default=None, type=str)
    p.add_argument("--vision_dtype", default="float32", type=str, help="float32|float16|bfloat16")
    p.add_argument("--use_projection", action="store_true", help="Use CLIP visual_projection before head.")
    p.add_argument("--head_dropout", default=0.0, type=float)

    # Ternary/LoRA specifics
    p.add_argument("--lora_rank", default=1, type=int)
    p.add_argument("--input_size", default=224, type=int)
    p.add_argument("--normalize", default="clip", choices=["clip", "imagenet"])

    # I/O
    p.add_argument("--ckpt", required=True, type=str)
    p.add_argument("--output_dir", default="", type=str, help="If set, save merged weights here.")

    return p


def main() -> None:
    args = get_args_parser().parse_args()

    device = torch.device(args.device)

    # Deterministic-ish setup (eval only).
    np.random.seed(0)
    torch.manual_seed(0)

    dataset_val = build_val_dataset(args=args)
    persistent_workers = bool(args.num_workers and int(args.num_workers) > 0)
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=torch.utils.data.SequentialSampler(dataset_val),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_mem),
        drop_last=False,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if persistent_workers else None,
    )

    bundle = load_ternaryclip_vit_b16_image_encoder(
        args.model_id,
        cache_dir=args.hf_cache_dir,
        dtype=args.vision_dtype,
        device=None,
        hf_token=args.hf_token,
        load_projection=bool(args.use_projection),
        verify_ternary=False,
    )
    replace_linear_modules_(
        bundle.vision_model,
        make_replacement=lambda lin: TernaryLoRALinear.from_linear(lin, rank=int(args.lora_rank)),
    )

    model = TernaryCLIPImageClassifier(
        bundle,
        num_classes=len(dataset_val.classes),
        use_projection=bool(args.use_projection),
        dropout=float(args.head_dropout),
    )
    model.to(device)

    # Load saved QLoRA weights (encoder + head) using existing loader logic.
    args.resume = str(args.ckpt)
    args.eval = True
    load_checkpoint_if_present(args, model_without_ddp=model)

    # Evaluate before merge/quantization.
    pre_stats = evaluate(data_loader_val, model, device)
    print(f"Pre-merge accuracy on {len(dataset_val)} images: acc1={pre_stats['acc1']:.3f} acc5={pre_stats['acc5']:.3f} loss={pre_stats['loss']:.6f}")

    # Fold LoRA into base and requantize.
    stats = fold_lora_and_requantize_absmean_(model)
    print(f"Fold+requant stats: {stats}")

    # Optionally save merged artifacts.
    if args.output_dir:
        enc_path, full_path = _save_merged_artifacts(output_dir=args.output_dir, model=model, args=args)
        print(f"Saved merged encoder: {enc_path}")
        print(f"Saved merged full checkpoint: {full_path}")

    # Evaluate after merge/quantization.
    post_stats = evaluate(data_loader_val, model, device)
    print(f"Post-merge accuracy on {len(dataset_val)} images: acc1={post_stats['acc1']:.3f} acc5={post_stats['acc5']:.3f} loss={post_stats['loss']:.6f}")


if __name__ == "__main__":
    main()

