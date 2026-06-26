#!/usr/bin/env python3

"""
Fine-tune TernaryCLIP ViT-B/16 image encoder on ImageNet-100.

Self-contained training script (no MAE dependency) designed for modern
PyTorch + torchvision + transformers/safetensors.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter

import timm

from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

from ternary_vit.hf_loader import load_ternaryclip_vit_b16_image_encoder  # noqa: E402
from ternary_vit.lr_decay import param_groups_lrd_clip_vision  # noqa: E402
from ternary_vit.modeling import TernaryCLIPImageClassifier  # noqa: E402
from ternary_vit.randaug_uniform import rand_augment_uniform_transform  # noqa: E402
from ternary_vit.ternary_layers import (  # noqa: E402
    TernaryKronAdapterLinear,
    TernaryLinearSTE,
    TernaryLoRALinear,
    assert_only_qlora_trainable,
    assert_only_ternary_adapter_trainable,
    freeze_for_ternary_adapter,
    freeze_for_qlora,
    replace_linear_modules_,
)
from ternary_vit.train_utils import (  # noqa: E402
    AmpScaler,
    evaluate,
    get_rank,
    get_world_size,
    init_distributed_mode,
    is_main_process,
    load_checkpoint_if_present,
    save_checkpoint,
    train_one_epoch,
)

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD  # noqa: E402
from timm.data import create_transform  # noqa: E402
from timm.data.transforms import RandomResizedCropAndInterpolation, str_to_pil_interp
from timm.data.random_erasing import RandomErasing  # noqa: E402
from torchvision import datasets, transforms  # noqa: E402
import PIL  # noqa: E402



CLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)


def build_dataset(is_train: bool, args):
    transform = build_transform(is_train=is_train, args=args)
    root = os.path.join(args.data_path, "train" if is_train else "val")
    dataset = datasets.ImageFolder(root, transform=transform)
    return dataset


def build_transform(is_train: bool, args):
    if args.normalize == "clip":
        mean, std = CLIP_DEFAULT_MEAN, CLIP_DEFAULT_STD
    elif args.normalize == "imagenet":
        mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    else:
        raise ValueError(f"Unknown normalize={args.normalize!r}")

    if is_train:
        # timm 0.3.2 supports string-based auto_augment. We add a compatible
        # uniform-magnitude RandAug variant via `randu-*`.
        if isinstance(args.aa, str) and args.aa.startswith("randu"):
            img_size = args.input_size
            aa_params = dict(
                translate_const=int(img_size * 0.45),
                img_mean=tuple([min(255, round(255 * x)) for x in mean]),
                interpolation=str_to_pil_interp("bicubic"),
            )
            primary_tfl = [
                RandomResizedCropAndInterpolation(
                    img_size,
                    scale=(0.08, 1.0),
                    ratio=(3.0 / 4.0, 4.0 / 3.0),
                    interpolation="bicubic",
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
            secondary_tfl = [rand_augment_uniform_transform(args.aa, aa_params)]
            final_tfl = [
                transforms.ToTensor(),
                transforms.Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
            ]
            if args.reprob and args.reprob > 0:
                try:
                    eraser = RandomErasing(
                        args.reprob,
                        mode=args.remode,
                        max_count=args.recount,
                        num_splits=0,
                        device="cpu",
                    )
                except TypeError:
                    eraser = RandomErasing(
                        args.reprob,
                        mode=args.remode,
                        max_count=args.recount,
                        num_splits=0,
                    )
                final_tfl.append(eraser)
            return transforms.Compose(primary_tfl + secondary_tfl + final_tfl)

        return create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation="bicubic",
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )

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


def _describe_dataset(ds, split_name: str, subset_json: str = "") -> str:
    if isinstance(ds, Subset):
        base = ds.dataset
        root = getattr(base, "root", None)
        n_base = len(base)
        return (
            f"{split_name} dataset: Subset({type(base).__name__}) "
            f"root={root!r} classes={len(getattr(base, 'classes', []))} "
            f"subset_size={len(ds)}/{n_base} subset_json={subset_json!r}"
        )
    root = getattr(ds, "root", None)
    return (
        f"{split_name} dataset: {type(ds).__name__} root={root!r} "
        f"classes={len(getattr(ds, 'classes', []))} size={len(ds)}"
    )


def get_args_parser():
    parser = argparse.ArgumentParser(
        "TernaryCLIP ViT-B/16 fine-tuning on ImageNet-100", add_help=False
    )

    # Training params
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--accum_iter", default=1, type=int)

    # Model / HF params
    parser.add_argument(
        "--model_id",
        default="zhangsq-nju/TernaryCLIP_ViT-B-16",
        type=str,
        help="HuggingFace model id for TernaryCLIP.",
    )
    parser.add_argument("--hf_cache_dir", default=None, type=str)
    parser.add_argument(
        "--hf_token",
        default=None,
        type=str,
        help="HF token for gated repos (alternatively set HF_TOKEN env var).",
    )
    parser.add_argument(
        "--vision_dtype",
        default="float32",
        type=str,
        help="Backbone dtype when loading weights: float32|float16|bfloat16.",
    )
    parser.add_argument(
        "--use_projection",
        action="store_true",
        help="Use CLIP visual_projection before classification head (requires loading full CLIPModel).",
    )
    parser.add_argument("--head_dropout", default=0.0, type=float)

    # Ternary training modes
    parser.add_argument(
        "--ternary_mode",
        default="full_finetune",
        choices=["full_finetune", "ternary_adapter", "qlora"],
        help="Training mode: full_finetune trains shadow FP weights with ternary-forward STE; "
        "ternary_adapter freezes base ternary weights and trains a ternary Kronecker multiplicative adapter (A,B); "
        "qlora freezes base ternary weights and trains additive LoRA (A,B).",
    )
    parser.add_argument(
        "--lora_rank",
        default=1,
        type=int,
        help="LoRA rank for --ternary_mode qlora (default: 1).",
    )
    parser.add_argument(
        "--verify_ternary",
        action="store_true",
        default=False,
        help="Verify at load-time that HF vision weights are ternary-like (disabled by default).",
    )

    # Input / augmentation
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument(
        "--normalize",
        default="clip",
        choices=["clip", "imagenet"],
        help="Normalization stats to use. CLIP is recommended for CLIP backbones.",
    )
    parser.add_argument("--drop_path", type=float, default=0.0)  # kept for CLI compatibility

    # Optimizer / schedule
    parser.add_argument("--clip_grad", type=float, default=3.0)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--blr", type=float, default=1e-3)
    parser.add_argument("--layer_decay", type=float, default=0.7)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--warmup_epochs", type=int, default=10)

    # Augmentation knobs (same names as MAE script)
    parser.add_argument("--color_jitter", type=float, default=None)
    # timm-style strings; we also support `randu-*` (uniform magnitude U(0, M)).
    parser.add_argument("--aa", type=str, default="randu-m9-n2-inc1")
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--reprob", type=float, default=0.3)
    parser.add_argument("--remode", type=str, default="pixel")
    parser.add_argument("--recount", type=int, default=1)
    parser.add_argument("--resplit", action="store_true", default=False)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--cutmix", type=float, default=0.0)
    parser.add_argument("--cutmix_minmax", type=float, nargs="+", default=None)
    parser.add_argument("--mixup_prob", type=float, default=1.0)
    parser.add_argument("--mixup_switch_prob", type=float, default=0.5)
    parser.add_argument("--mixup_mode", type=str, default="batch")

    # Dataset
    parser.add_argument("--data_path", default="", type=str, help="ImageNet-100 root (contains train/val).")
    parser.add_argument("--subset_json", default="", type=str)
    parser.add_argument("--nb_classes", default=100, type=int)

    # I/O
    parser.add_argument("--output_dir", default="./output_dir", type=str)
    parser.add_argument("--log_dir", default="./output_dir", type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--dist_eval", action="store_true", default=False)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--pin_mem", action="store_true", default=True)
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")

    # Weights & Biases logging
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=False,
        help="Enable Weights & Biases logging (rank 0 only).",
    )
    parser.add_argument(
        "--wandb_project",
        default="ternary_vit",
        type=str,
        help="W&B project name when --wandb is enabled.",
    )
    parser.add_argument(
        "--wandb_run_name",
        default="",
        type=str,
        help="Optional W&B run name. If empty, a default name is generated.",
    )
    parser.add_argument(
        "--wandb_mode",
        default="online",
        choices=["online", "offline", "disabled"],
        help="W&B mode. Use 'offline' on clusters without internet; 'disabled' turns W&B off.",
    )

    # Distributed
    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://", type=str)

    return parser


def main(args):
    init_distributed_mode(args)

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))
    print(f"timm={timm.__version__}")
    if args.use_projection:
        print("WARNING: --use_projection uses CLIP visual_projection (not pure ViT features).")

    if args.device.startswith("cuda"):
        device = torch.device(f"cuda:{getattr(args, 'gpu', 0)}" if args.distributed else "cuda")
    else:
        device = torch.device(args.device)

    seed = args.seed + get_rank()
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    dataset_train = build_dataset(is_train=True, args=args)
    dataset_val = build_dataset(is_train=False, args=args)

    if args.subset_json:
        with open(args.subset_json, "r", encoding="utf-8") as f:
            subset_payload = json.load(f)
        subset_indices = subset_payload["indices"]
        if "split" in subset_payload:
            assert subset_payload["split"] == "train", f"Expected split=train in {args.subset_json}"
        if "classes" in subset_payload:
            assert list(subset_payload["classes"]) == list(dataset_train.classes), (
                "Subset JSON classes do not match dataset classes. "
                "Make sure you generated indices against the same ImageFolder root."
            )
        dataset_train = Subset(dataset_train, subset_indices)

    # Validate that train/val class ordering matches (ImageFolder sorts folder names).
    base_train = dataset_train.dataset if isinstance(dataset_train, Subset) else dataset_train
    base_val = dataset_val.dataset if isinstance(dataset_val, Subset) else dataset_val
    if hasattr(base_train, "classes") and hasattr(base_val, "classes"):
        if list(base_train.classes) != list(base_val.classes):
            raise ValueError("Train/val classes differ. Check folder names / structure.")

    print(_describe_dataset(dataset_train, "train", subset_json=args.subset_json))
    print(_describe_dataset(dataset_val, "val"))

    # Sanity check class count
    n_classes = len(getattr(getattr(dataset_train, "dataset", dataset_train), "classes", []))
    if n_classes and args.nb_classes != n_classes:
        raise ValueError(f"--nb_classes={args.nb_classes} but dataset has {n_classes} classes.")

    num_tasks = get_world_size()
    global_rank = get_rank()

    if args.distributed:
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if args.dist_eval and args.distributed:
        if len(dataset_val) % num_tasks != 0:
            print(
                "Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. "
                "This will slightly alter validation results as extra duplicate entries are added."
            )
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False
        )
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
        persistent_workers=True,
        prefetch_factor=4,
    )

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0.0 or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob,
            mode=args.mixup_mode,
            label_smoothing=args.smoothing,
            num_classes=args.nb_classes,
        )

    bundle = load_ternaryclip_vit_b16_image_encoder(
        args.model_id,
        cache_dir=args.hf_cache_dir,
        dtype=args.vision_dtype,
        device=None,  # move after wrapping
        hf_token=args.hf_token,
        load_projection=bool(args.use_projection),
        verify_ternary=bool(args.verify_ternary),
    )

    # Replace vision-tower Linear layers according to ternary mode.
    if args.ternary_mode == "full_finetune":
        n_replaced = replace_linear_modules_(
            bundle.vision_model, make_replacement=TernaryLinearSTE.from_linear
        )
    elif args.ternary_mode == "ternary_adapter":
        n_replaced = replace_linear_modules_(
            bundle.vision_model, make_replacement=TernaryKronAdapterLinear.from_linear
        )
    elif args.ternary_mode == "qlora":
        n_replaced = replace_linear_modules_(
            bundle.vision_model,
            make_replacement=lambda lin: TernaryLoRALinear.from_linear(lin, rank=int(args.lora_rank)),
        )
    else:
        raise ValueError(f"Unknown --ternary_mode={args.ternary_mode!r}")
    print(f"Ternary mode: {args.ternary_mode} (replaced {n_replaced} Linear modules in vision tower)")

    model = TernaryCLIPImageClassifier(
        bundle,
        num_classes=args.nb_classes,
        use_projection=bool(args.use_projection),
        dropout=float(args.head_dropout),
    )
    model.to(device)

    # In adapter mode, freeze everything except adapters (+ head).
    if args.ternary_mode == "ternary_adapter":
        freeze_for_ternary_adapter(model)
        assert_only_ternary_adapter_trainable(model)
    elif args.ternary_mode == "qlora":
        freeze_for_qlora(model)
        assert_only_qlora_trainable(model)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model = %s" % str(model_without_ddp))
    print("number of params (M): %.2f" % (n_parameters / 1.0e6))

    eff_batch_size = args.batch_size * args.accum_iter * get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256
    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # AdamW + layer-wise LR decay
    param_groups = param_groups_lrd_clip_vision(
        model_without_ddp, weight_decay=args.weight_decay, layer_decay=args.layer_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    amp = AmpScaler.create()

    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.0:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    print("criterion = %s" % str(criterion))

    load_checkpoint_if_present(args, model_without_ddp=model_without_ddp, optimizer=optimizer, amp=amp)

    if args.eval:
        test_stats = evaluate(data_loader_val, model, device)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        return

    wandb_run = None
    if bool(getattr(args, "wandb", False)) and args.wandb_mode != "disabled" and is_main_process():
        try:
            import wandb  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "W&B logging was enabled with --wandb but wandb could not be imported. "
                "Install it (e.g. `pip install wandb`) or disable logging by removing --wandb "
                "or setting --wandb_mode disabled."
            ) from e

        if args.wandb_run_name:
            run_name = str(args.wandb_run_name)
        else:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{args.ternary_mode}_lr{args.lr:g}_seed{args.seed}_{ts}"

        # Config is the full CLI (post-derived lr/start_epoch from resume, etc.).
        wandb_run = wandb.init(
            project=str(args.wandb_project),
            name=run_name,
            config=vars(args),
            mode=str(args.wandb_mode),
        )

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0

    mid_epoch = args.start_epoch + max(0, (args.epochs - args.start_epoch) // 2)

    try:
        for epoch in range(args.start_epoch, args.epochs):
            if hasattr(data_loader_train.sampler, "set_epoch"):
                data_loader_train.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(
                model,
                criterion,
                data_loader_train,
                optimizer,
                device,
                epoch,
                amp,
                max_norm=args.clip_grad,
                mixup_fn=mixup_fn,
                log_writer=log_writer,
                wandb_run=wandb_run,
                args=args,
            )

            test_stats = evaluate(data_loader_val, model, device)
            print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
            improved = bool(test_stats["acc1"] > max_accuracy)
            max_accuracy = max(max_accuracy, test_stats["acc1"])
            print(f"Max accuracy: {max_accuracy:.2f}%")

            if log_writer is not None:
                log_writer.add_scalar("perf/test_acc1", test_stats["acc1"], epoch)
                log_writer.add_scalar("perf/test_acc5", test_stats["acc5"], epoch)
                log_writer.add_scalar("perf/test_loss", test_stats["loss"], epoch)

            if wandb_run is not None:
                # Keep step monotonic with train_one_epoch's epoch_1000x scale.
                wandb_step = int((epoch + 1) * 1000)
                wandb_run.log(
                    {
                        "val/acc1": float(test_stats["acc1"]),
                        "val/acc5": float(test_stats["acc5"]),
                        "val/loss": float(test_stats["loss"]),
                        "val/max_acc1": float(max_accuracy),
                        "epoch": int(epoch),
                    },
                    step=wandb_step,
                )

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"test_{k}": v for k, v in test_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }

            should_save = improved or (epoch == mid_epoch) or (epoch == args.epochs - 1)
            if args.output_dir and should_save:
                reason = "improved" if improved else ("mid" if epoch == mid_epoch else "final")
                print(f"Saving checkpoint (reason={reason}) at epoch={epoch}")
                save_checkpoint(
                    args.output_dir,
                    epoch=epoch,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    amp=amp,
                    args=args,
                )

            if args.output_dir and is_main_process():
                if log_writer is not None:
                    log_writer.flush()
                outdir = Path(args.output_dir)
                outdir.mkdir(parents=True, exist_ok=True)

                if should_save:
                    # Save encoder-only (vision tower) for reuse.
                    vision_state = {
                        k: v.detach().cpu() for k, v in model_without_ddp.vision_model.state_dict().items()
                    }
                    torch.save(vision_state, outdir / "encoder_only.pt")

                    # Save a single-file "reproducible" checkpoint with metadata.
                    base_train = dataset_train.dataset if isinstance(dataset_train, Subset) else dataset_train
                    class_to_idx = getattr(base_train, "class_to_idx", None)
                    classes = getattr(base_train, "classes", None)

                    head_state = {k: v.detach().cpu() for k, v in model_without_ddp.head.state_dict().items()}

                    full = {
                        "epoch": epoch,
                        "model_id": args.model_id,
                        "vision_dtype": args.vision_dtype,
                        "use_projection": bool(args.use_projection),
                        "encoder": vision_state,
                        "head": head_state,
                        "args": vars(args),
                        "classes": classes,
                        "class_to_idx": class_to_idx,
                        "optimizer": optimizer.state_dict(),
                        "rng": {
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            "numpy": np.random.get_state(),
                        },
                    }
                    torch.save(full, outdir / "full_checkpoint.pt")

                with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")
    finally:
        if wandb_run is not None:
            try:
                wandb_run.finish()
            except Exception:
                pass

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Training time {}".format(total_time_str))


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)

