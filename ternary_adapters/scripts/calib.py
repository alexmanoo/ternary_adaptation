import os
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import default_data_collator, get_linear_schedule_with_warmup

from spinquant.utils.data_utils import CustomJsonDataset
import datasets

from ternary_adapters.models.llama32.BitLinear import BitLinearFalcon, BitLinearSQ
from ternary_adapters.quantization import ternarize, ternarize_qdq


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _collect_ab_params(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    trainable: List[torch.nn.Parameter] = []
    # Freeze everything first, then enable only A and B on BitLinearSQ
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, BitLinearSQ):
            module.A.requires_grad = True
            module.B.requires_grad = True
            trainable.append(module.A)
            trainable.append(module.B)
        elif hasattr(module, "module") and isinstance(module.module, BitLinearSQ):
            inner = module.module
            inner.A.requires_grad = True
            inner.B.requires_grad = True
            trainable.append(inner.A)
            trainable.append(inner.B)
    return trainable


@torch.no_grad()
def _count_adapters_ternary(model: torch.nn.Module) -> Dict[str, int]:
    counts = {
        "A_neg": 0,
        "A_zero": 0,
        "A_pos": 0,
        "A_total": 0,
        "B_neg": 0,
        "B_zero": 0,
        "B_pos": 0,
        "B_total": 0,
    }

    for module in model.modules():
        target = None
        if isinstance(module, BitLinearSQ):
            target = module
        elif hasattr(module, "module") and isinstance(module.module, BitLinearSQ):
            target = module.module
        if target is None:
            continue

        A_tern, _ = ternarize(target.A, mode=target.ternary_mode, groupsize=target.ternary_groupsize)
        B_tern, _ = ternarize(target.B, mode=target.ternary_mode, groupsize=target.ternary_groupsize)

        counts["A_neg"] += (A_tern == -1).sum().item()
        counts["A_zero"] += (A_tern == 0).sum().item()
        counts["A_pos"] += (A_tern == 1).sum().item()
        counts["A_total"] += A_tern.numel()

        counts["B_neg"] += (B_tern == -1).sum().item()
        counts["B_zero"] += (B_tern == 0).sum().item()
        counts["B_pos"] += (B_tern == 1).sum().item()
        counts["B_total"] += B_tern.numel()

    return counts


def _build_wikitext2_dataset(tokenizer, block_size: int) -> CustomJsonDataset:
    calibration_datasets = datasets.load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1"
    )
    train_data = CustomJsonDataset(
        calibration_datasets["train"], tokenizer, block_size=block_size
    )
    return train_data


@torch.no_grad()
def _maybe_set_eval_flags(model: torch.nn.Module) -> None:
    # Disable cache for training/calibration
    if hasattr(model, "config"):
        try:
            model.config.use_cache = False
        except Exception:
            pass


@torch.no_grad()
def _gather_adapters_flat(model: torch.nn.Module):
    a_list = []
    b_list = []
    for module in model.modules():
        target = None
        if isinstance(module, BitLinearSQ) or isinstance(module, BitLinearFalcon):
            target = module
        elif hasattr(module, "module") and isinstance(module.module, BitLinearSQ):
            target = module.module
        if target is None:
            continue
        a_list.append(target.A.detach().float().view(-1).cpu())
        b_list.append(target.B.detach().float().view(-1).cpu())
    if len(a_list) == 0:
        return None, None
    return torch.cat(a_list, dim=0), torch.cat(b_list, dim=0)


def _summary_stats(vec: torch.Tensor):
    if vec is None or vec.numel() == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        vec.mean().item(),
        vec.std(unbiased=False).item(),
        vec.min().item(),
        vec.max().item(),
    )


def calibrate_adapters(model, tokenizer, config: Dict) -> None:
    """
    Calibrate (finetune) the A and B adapter matrices of BitLinearSQ layers
    on a small WikiText-2 sample, mirroring the dataset preparation from
    spinquant/optimize_rotation.py.

    The function updates the model in-place and optionally saves the adapters.
    """
    device = _get_device()
    model.to(device)
    model.train()
    _maybe_set_eval_flags(model)

    # Hyperparameters (with sensible defaults)
    lr = float(config.get("calibration_lr", 0.1))
    steps = int(config.get("calibration_steps", 100))
    batch_size = int(config.get("calibration_batch_size", 1))
    grad_accum = int(config.get("calibration_gradient_accumulation", 1))
    weight_decay = float(config.get("calibration_weight_decay", 0.0))
    max_len_from_tok = getattr(tokenizer, "model_max_length", 2048)
    block_size = int(min(int(config.get("calibration_block_size", max_len_from_tok)), 2048))
    use_bf16 = bool(config.get("calibration_bf16", True)) and torch.cuda.is_available()
    save_adapters = bool(config.get("calibration_save_adapters", True))
    calibration_output_dir = config.get("calibration_output_dir", None)
    if calibration_output_dir is None and save_adapters:
        model_path = config.get("model_path", ".")
        run_name = config.get("run_name", "run")
        calibration_output_dir = os.path.join(model_path, run_name, "calib")
    center_w = float(config.get("calibration_center_weight", 0.0))
    ternary_mean_w = float(config.get("calibration_ternary_mean_weight", 0.0))
    center_w_start = float(config.get("calibration_center_weight_start", 0.0))
    tmean_w_start = float(config.get("calibration_ternary_mean_weight_start", 0.0))
    reg_decay_ratio = float(config.get("calibration_reg_decay_ratio", 0.30))
    l2_init_w = float(config.get("calibration_l2_to_init_weight", 0.0))
    clamp_val = float(config.get("calibration_clamp", 0.0))
    betas = config.get("calibration_betas", None)
    if isinstance(betas, list) and len(betas) == 2:
        adamw_kwargs = dict(betas=(float(betas[0]), float(betas[1])))
    else:
        adamw_kwargs = {}
    tune_beta = bool(config.get("calibration_tune_beta", True))
    beta_lr = float(config.get("calibration_beta_lr", lr))
    beta_weight_decay = float(config.get("calibration_beta_weight_decay", 0.0))

    # Dataset and loader (matching SpinQuant sampling/grouping)
    train_dataset = _build_wikitext2_dataset(tokenizer, block_size)
    data_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,  # deterministic chunks; grouping already done
        num_workers=int(config.get("calibration_num_workers", 2)),
        collate_fn=default_data_collator,
        pin_memory=True,
    )

    # Collect parameters and set optimizer
    ab_params = _collect_ab_params(model)
    if len(ab_params) == 0:
        print("No BitLinearSQ adapters found to calibrate. Skipping calibration.")
        return
    init_snapshots = []
    for mod in model.modules():
        tgt = None
        if isinstance(mod, BitLinearSQ):
            tgt = mod
        elif hasattr(mod, "module") and isinstance(mod.module, BitLinearSQ):
            tgt = mod.module
        if tgt is None:
            continue
        init_snapshots.append((tgt, tgt.A.detach().clone(), tgt.B.detach().clone()))

    # Optionally make beta trainable: convert buffer -> Parameter (float32 for stability)
    beta_params = []
    if tune_beta:
        for mod in model.modules():
            tgt = None
            if isinstance(mod, BitLinearSQ):
                tgt = mod
            elif hasattr(mod, "module") and isinstance(mod.module, BitLinearSQ):
                tgt = mod.module
            if tgt is None:
                continue
            # Replace buffer with Parameter only if not already a Parameter
            if not isinstance(getattr(tgt, "beta", None), torch.nn.Parameter):
                beta_data = tgt.beta.detach().to(dtype=torch.float32)
                setattr(tgt, "beta", torch.nn.Parameter(beta_data, requires_grad=True))
            else:
                tgt.beta.requires_grad = True
            beta_params.append(tgt.beta)

    # Report ternary counts BEFORE calibration and capture FP stats
    before = _count_adapters_ternary(model)
    A_before, B_before = _gather_adapters_flat(model)
    a_mean_b, a_std_b, a_min_b, a_max_b = _summary_stats(A_before)
    b_mean_b, b_std_b, b_min_b, b_max_b = _summary_stats(B_before)
    print(
        f"[Calibration] BEFORE — A: -1={before['A_neg']}, 0={before['A_zero']}, 1={before['A_pos']} (total={before['A_total']}); "
        f"B: -1={before['B_neg']}, 0={before['B_zero']}, 1={before['B_pos']} (total={before['B_total']})"
    )
    print(
        f"[Calibration] BEFORE — A fp: mean={a_mean_b:.5f}, std={a_std_b:.5f}, min={a_min_b:.5f}, max={a_max_b:.5f}; "
        f"B fp: mean={b_mean_b:.5f}, std={b_std_b:.5f}, min={b_min_b:.5f}, max={b_max_b:.5f}"
    )

    param_groups = [
        {"params": ab_params, "lr": lr, "weight_decay": weight_decay},
    ]
    if tune_beta and len(beta_params) > 0:
        param_groups.append({"params": beta_params, "lr": beta_lr, "weight_decay": beta_weight_decay})
    optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)

    # Scheduler: linear with optional warmup (default enabled)
    scheduler_type = str(config.get("calibration_scheduler", "linear")).lower()
    warmup_steps = int(config.get("calibration_warmup_steps", 0))
    warmup_ratio = config.get("calibration_warmup_ratio", None)
    if warmup_ratio is not None:
        try:
            warmup_steps = int(float(warmup_ratio) * steps)
        except Exception:
            pass
    warmup_steps = max(0, min(warmup_steps, steps))

    scheduler = None
    if scheduler_type == "linear":
        scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=steps,
        )

    autocast_dtype = torch.bfloat16 if use_bf16 else None

    # Ensure calibration metrics keep their own step axis in the same run
    try:
        import wandb
        if wandb.run is not None:
            wandb.define_metric("calibration/step")
            wandb.define_metric("calibration/*", step_metric="calibration/step")
    except Exception:
        pass

    global_updates = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0

    # Single pass over the loader until we hit the requested number of update steps
    while global_updates < steps:
        for batch in data_loader:
            if global_updates >= steps:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            if autocast_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    outputs = model(input_ids=input_ids, labels=labels)
                    loss = outputs.loss / grad_accum
            else:
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss / grad_accum

            if center_w_start > 0.0 or tmean_w_start > 0.0 or (l2_init_w > 0.0):
                # progress in [0,1]
                progress = global_updates / max(1, steps)
                # linear decay to 0 by reg_decay_ratio
                decay = max(0.0, 1.0 - progress / max(1e-8, reg_decay_ratio))
                center_w = center_w_start * decay
                tmean_w = tmean_w_start * decay

                reg_center = 0.0
                reg_tmean = 0.0
                reg_l2init = 0.0

                for (tgt, A0, B0) in init_snapshots:
                    if center_w > 0.0:
                        reg_center = reg_center + tgt.A.mean().pow(2) + tgt.B.mean().pow(2)
                    if tmean_w > 0.0:
                        A_q = tgt.A + (ternarize_qdq(tgt.A, mode=tgt.ternary_mode, groupsize=tgt.ternary_groupsize) - tgt.A).detach()
                        B_q = tgt.B + (ternarize_qdq(tgt.B, mode=tgt.ternary_mode, groupsize=tgt.ternary_groupsize) - tgt.B).detach()
                        reg_tmean = reg_tmean + A_q.mean().pow(2) + B_q.mean().pow(2)
                    if l2_init_w > 0.0:
                        reg_l2init = reg_l2init + (tgt.A - A0).pow(2).mean() + (tgt.B - B0).pow(2).mean()

                loss = loss + center_w * reg_center + tmean_w * reg_tmean + l2_init_w * reg_l2init       

            loss.backward()
            running_loss += loss.item()
            accum_counter += 1

            if accum_counter >= grad_accum:
                torch.nn.utils.clip_grad_norm_(ab_params, float(config.get("calibration_max_grad_norm", 1.0)))
                optimizer.step()
                if clamp_val > 0.0:
                    with torch.no_grad():
                        for (tgt, _, _) in init_snapshots:
                            tgt.A.clamp_(-clamp_val, clamp_val)
                            tgt.B.clamp_(-clamp_val, clamp_val)
                # Keep beta positive to avoid sign inversions
                if tune_beta and len(beta_params) > 0:
                    with torch.no_grad():
                        for mod in model.modules():
                            tgt = None
                            if isinstance(mod, BitLinearSQ):
                                tgt = mod
                            elif hasattr(mod, "module") and isinstance(mod.module, BitLinearSQ):
                                tgt = mod.module
                            if tgt is None:
                                continue
                            if isinstance(getattr(tgt, "beta", None), torch.nn.Parameter):
                                tgt.beta.clamp_(min=1e-6)

                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_updates += 1
                accum_counter = 0

                mean_loss = running_loss
                print(f"[Calibration] Step {global_updates}/{steps} - loss: {mean_loss:.4f}")
                try:
                    import wandb
                    if wandb.run is not None:
                        current_lr = optimizer.param_groups[0]["lr"]
                        wandb.log({
                            "calibration/loss": mean_loss,
                            "calibration/step": global_updates,
                            "calibration/learning_rate": current_lr,
                            "calibration/warmup_steps": warmup_steps,
                        })
                except Exception:
                    pass
                running_loss = 0.0

                # Calculate the adapter stats every 20 steps
                if global_updates % 20 == 0:
                    after = _count_adapters_ternary(model)
                    A_after, B_after = _gather_adapters_flat(model)
                    a_mean_a, a_std_a, a_min_a, a_max_a = _summary_stats(A_after)
                    b_mean_a, b_std_a, b_min_a, b_max_a = _summary_stats(B_after)
                    print(f"[Calibration] Step {global_updates}/{steps} - A: -1={after['A_neg']}, 0={after['A_zero']}, 1={after['A_pos']} (total={after['A_total']}); "
                          f"B: -1={after['B_neg']}, 0={after['B_zero']}, 1={after['B_pos']} (total={after['B_total']})"
                          f"A fp: mean={a_mean_a:.5f}, std={a_std_a:.5f}, min={a_min_a:.5f}, max={a_max_a:.5f}; "
                          f"B fp: mean={b_mean_a:.5f}, std={b_std_a:.5f}, min={b_min_a:.5f}, max={b_max_a:.5f}")

    # Optionally save adapters for reproducibility/resume
    if save_adapters and hasattr(model, "_save_adapters"):
        os.makedirs(calibration_output_dir, exist_ok=True)
        model._save_adapters(calibration_output_dir)
        print(f"Saved calibrated adapters to: {os.path.join(calibration_output_dir, 'adapters.pt')}")

    # Report ternary counts AFTER calibration and FP stats
    after = _count_adapters_ternary(model)
    A_after, B_after = _gather_adapters_flat(model)
    a_mean_a, a_std_a, a_min_a, a_max_a = _summary_stats(A_after)
    b_mean_a, b_std_a, b_min_a, b_max_a = _summary_stats(B_after)
    print(
        f"[Calibration] AFTER  — A: -1={after['A_neg']}, 0={after['A_zero']}, 1={after['A_pos']} (total={after['A_total']}); "
        f"B: -1={after['B_neg']}, 0={after['B_zero']}, 1={after['B_pos']} (total={after['B_total']})"
    )
    print(
        f"[Calibration] AFTER  — A fp: mean={a_mean_a:.5f}, std={a_std_a:.5f}, min={a_min_a:.5f}, max={a_max_a:.5f}; "
        f"B fp: mean={b_mean_a:.5f}, std={b_std_a:.5f}, min={b_min_a:.5f}, max={b_max_a:.5f}"
    )

    # Get the beta and put it back in the module as a buffer, requires_grad False
    if tune_beta:
        with torch.no_grad():
            for mod in model.modules():
                tgt = None
                if isinstance(mod, BitLinearSQ):
                    tgt = mod
                elif hasattr(mod, "module") and isinstance(mod.module, BitLinearSQ):
                    tgt = mod.module
                if tgt is None:
                    continue
                if isinstance(getattr(tgt, "beta", None), torch.nn.Parameter):
                    beta_tensor = tgt.beta.detach().clone().to(torch.bfloat16)
                    delattr(tgt, 'beta')
                    tgt.register_buffer('beta', beta_tensor)
    
    torch.cuda.empty_cache()
    model.eval()


