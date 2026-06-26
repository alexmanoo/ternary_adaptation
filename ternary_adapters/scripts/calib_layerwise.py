import os
import math
from typing import Dict, List, Tuple, Optional, Any, DefaultDict
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import default_data_collator

import datasets

from ternary_adapters.models.llama32.BitLinear import BitLinearSQ, unpack_ternary_weights
from ternary_adapters.quantization import ternarize, ternarize_qdq
from spinquant.utils.data_utils import CustomJsonDataset


# =========================
# Utilities
# =========================

def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _maybe_set_eval_flags(model: nn.Module) -> None:
    if hasattr(model, "config"):
        try:
            model.config.use_cache = False
        except Exception:
            pass


def _build_wikitext2_dataset(tokenizer, block_size: int) -> CustomJsonDataset:
    calib_ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_data = CustomJsonDataset(calib_ds["train"], tokenizer, block_size=block_size)
    return train_data


@torch.no_grad()
def _count_adapters_ternary(model: nn.Module) -> Dict[str, int]:
    counts = {
        "A_neg": 0, "A_zero": 0, "A_pos": 0, "A_total": 0,
        "B_neg": 0, "B_zero": 0, "B_pos": 0, "B_total": 0,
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
        counts["A_pos"]  += (A_tern == 1).sum().item()
        counts["A_total"] += A_tern.numel()

        counts["B_neg"] += (B_tern == -1).sum().item()
        counts["B_zero"] += (B_tern == 0).sum().item()
        counts["B_pos"]  += (B_tern == 1).sum().item()
        counts["B_total"] += B_tern.numel()
    return counts


@torch.no_grad()
def _gather_adapters_flat(model: nn.Module) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    a_list, b_list = [], []
    for module in model.modules():
        target = None
        if isinstance(module, BitLinearSQ):
            target = module
        elif hasattr(module, "module") and isinstance(module.module, BitLinearSQ):
            target = module.module
        if target is None:
            continue
        a_list.append(target.A.detach().float().contiguous().view(-1).cpu())
        b_list.append(target.B.detach().float().contiguous().view(-1).cpu())
    if not a_list:
        return None, None
    return torch.cat(a_list, dim=0), torch.cat(b_list, dim=0)


def _summary_stats(vec: Optional[torch.Tensor]) -> Tuple[float, float, float, float]:
    if vec is None or vec.numel() == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (vec.mean().item(),
            vec.std(unbiased=False).item(),
            vec.min().item(),
            vec.max().item())


# =========================
# Activation collection
# =========================

class _InputCollector:
    """
    Collects a capped number of 2D input rows (N, in_features) per BitLinearSQ.
    Works via forward_pre_hooks that see the layer inputs.
    """
    def __init__(self, per_layer_cap: int = 8192, dtype: torch.dtype = torch.float32, device: torch.device = torch.device("cuda")):
        self.per_layer_cap = per_layer_cap
        self.dtype = dtype
        self.device = device
        self.storage: DefaultDict[int, List[torch.Tensor]] = defaultdict(list)
        self.counts: DefaultDict[int, int] = defaultdict(int)
        self.handles: List[Any] = []
        self.layers: List[BitLinearSQ] = []

    def _hook(self, module: BitLinearSQ, inputs):
        if not inputs:
            return
        x = inputs[0]
        # Expect (..., in_features). Flatten to 2D [N, in_features]
        x2d = x.detach()
        if x2d.dim() > 2:
            x2d = x2d.view(-1, x2d.size(-1))
        elif x2d.dim() == 1:
            x2d = x2d.unsqueeze(0)
        # Cap per layer
        mid = id(module)
        remaining = self.per_layer_cap - self.counts[mid]
        if remaining <= 0:
            return
        take = min(remaining, x2d.size(0))
        if take <= 0:
            return
        self.storage[mid].append(x2d[:take].to(self.device, dtype=self.dtype).contiguous())
        self.counts[mid] += take

    def attach(self, model: nn.Module):
        self.layers = []
        for m in model.modules():
            if isinstance(m, BitLinearSQ):
                self.layers.append(m)
                h = m.register_forward_pre_hook(self._hook)  # type: ignore
                self.handles.append(h)

    def detach(self):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []

    def get_per_layer_inputs(self) -> Dict[int, torch.Tensor]:
        out: Dict[int, torch.Tensor] = {}
        for m in self.layers:
            mid = id(m)
            if self.storage[mid]:
                out[mid] = torch.cat(self.storage[mid], dim=0)
        return out


@torch.no_grad()
def _collect_layer_inputs(model: nn.Module,
                          dataloader: DataLoader,
                          per_layer_cap: int,
                          device: torch.device,
                          dtype: torch.dtype):
    collector = _InputCollector(per_layer_cap=per_layer_cap, dtype=dtype, device=device)
    collector.attach(model)
    model.eval()
    _maybe_set_eval_flags(model)

    for batch in dataloader:
        # Only need a forward pass to trigger hooks; no labels required.
        input_ids = batch["input_ids"].to(device)
        try:
            _ = model(input_ids=input_ids)
        except TypeError:
            # Fallback: some models expect attention_mask
            attention_mask = (input_ids != getattr(model, "pad_token_id", 0)).to(device)
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        # Early exit
        done = True
        for m in collector.layers:
            if collector.counts[id(m)] < per_layer_cap:
                done = False
                break
        if done:
            break

    collector.detach()
    return collector.get_per_layer_inputs(), collector.layers


# =========================
# Per-layer calibration
# =========================

def _build_wq_beta(layer: BitLinearSQ, compute_dtype: torch.dtype) -> torch.Tensor:
    """
    Unpacks ternary weights and multiplies by per-channel beta.
    Returns weight matrix of shape [out_features, in_features] in compute_dtype.
    """
    Wq = unpack_ternary_weights(layer.packed_weight, dtype=compute_dtype)
    if layer.ternary_mode == "per_channel":
        beta_expanded = layer.beta.to(compute_dtype).reshape(-1, 1)
    else:
        raise ValueError(f"Unsupported ternary mode for calibration reference: {layer.ternary_mode}")
    return Wq * beta_expanded


def _build_target_weight(layer: BitLinearSQ,
                         compute_dtype: torch.dtype,
                         prefer_fp: bool = True) -> torch.Tensor:
    """
    Returns the desired target weight matrix for reconstruction:
      - If prefer_fp and the layer exposes `fp_weight_ref`, use it (cast to compute_dtype)
      - Otherwise, fall back to unpacked ternary weight times beta (Wq * beta)
    Shape: [out_features, in_features]
    """
    if prefer_fp and hasattr(layer, "fp_weight_ref") and isinstance(getattr(layer, "fp_weight_ref"), torch.Tensor):
        return layer.fp_weight_ref.to(dtype=compute_dtype)
    return _build_wq_beta(layer, compute_dtype=compute_dtype)


def _compute_scales_for_boundary(x: torch.Tensor,
                                 mode: str,
                                 groupsize: int) -> torch.Tensor:
    """
    Compute scales used by ternarize_qdq for the given tensor `x` and mode.
    Matches the mean-abs based scaling used in ternarize_qdq so that boundaries
    at ±0.5 (in scaled domain) correspond to transitions between {-1,0,1}.
    Returns a broadcastable scale tensor with the same shape as `x`.
    """
    eps = 1e-5
    if mode == "per_tensor":
        scale = (1.0 / x.abs().mean().clamp(min=eps)).detach()
        return torch.full_like(x, fill_value=scale)
    elif mode == "per_channel":
        # Per first dimension (rows)
        x_flat = x.flatten(1)
        scales = (1.0 / x_flat.abs().mean(dim=1, keepdim=True).clamp(min=eps)).detach()  # [rows, 1]
        shape = [x.shape[0]] + [1] * (x.dim() - 1)
        scales = scales.reshape(shape)
        return scales.expand_as(x)
    elif mode == "per_group":
        if groupsize <= 0:
            raise ValueError("groupsize must be positive for per_group quantization")
        if x.shape[-1] % groupsize != 0:
            raise ValueError(f"Input dimension {x.shape[-1]} must be divisible by groupsize {groupsize}")
        original_shape = x.shape
        xg = x.reshape(x.shape[0], x.shape[1] // groupsize, groupsize)
        scales = (1.0 / xg.abs().mean(dim=2, keepdim=True).clamp(min=eps)).detach()  # [rows, num_groups, 1]
        scales = scales.repeat(1, 1, groupsize).reshape(original_shape)
        return scales
    else:
        raise ValueError(f"Invalid mode: {mode}")


def _boundary_attraction_penalty(A: torch.Tensor,
                                 B: torch.Tensor,
                                 mode: str,
                                 groupsize: int,
                                 reduction: str = "mean") -> torch.Tensor:
    """
    Encourage values to lie near quantization decision boundaries ±0.5 in the scaled domain
    used by ternarize_qdq. This increases the likelihood that small gradient updates can
    flip between adjacent quantized values {-1,0,1}.

    penalty(x) = min(|s*x - 0.5|, |s*x + 0.5|)^2 averaged over elements
    where s is the scale used in ternarize_qdq for `x`.
    """
    def per_tensor_pen(x: torch.Tensor) -> torch.Tensor:
        s = _compute_scales_for_boundary(x, mode=mode, groupsize=groupsize)
        x_scaled = s * x
        d1 = (x_scaled - 0.5).abs()
        d2 = (x_scaled + 0.5).abs()
        d = -(torch.log(torch.exp(-10.0 * d1) + torch.exp(-10.0 * d2) + 1e-12)) / 10.0
        # d = torch.minimum(d1, d2)
        p = (d-0.1).pow(2)

        return p

    pA = per_tensor_pen(A)
    pB = per_tensor_pen(B)
    if reduction == "mean":
        return (pA.mean() + pB.mean())
    elif reduction == "sum":
        return (pA.sum() + pB.sum())
    else:
        # no reduction
        return pA + pB


def _stats_penalties(A_q: torch.Tensor,
                     B_q: torch.Tensor,
                     mean_w: float,
                     var_w: float,
                     groupsize: int = -1) -> torch.Tensor:
    """
    Encourages use of {-1,0,1} by pushing mean toward 0 and variance toward 2/3.
    We compute statistics on quantized views (A_q, B_q).
    If groupsize > 0, compute per-group stats and average them.
    """
    target_var = 2.0 / 3.0  # variance of discrete uniform over {-1,0,1}

    def compute_stats_pen(Tq: torch.Tensor) -> torch.Tensor:
        if groupsize is None or groupsize <= 0:
            m = Tq.float().mean()
            v = Tq.float().pow(2).mean() - m * m
            return mean_w * (m * m) + var_w * ((v - target_var) ** 2)
        # group along the last dim
        d0, d1 = Tq.size(0), Tq.size(1)
        gs = min(groupsize, d1)
        pad = (gs - (d1 % gs)) % gs
        if pad:
            Tq_pad = nn.functional.pad(Tq.float(), (0, pad), mode="constant", value=0.0)
        else:
            Tq_pad = Tq.float()
        Tq_g = Tq_pad.view(d0, -1, gs)  # [*, num_groups, gs]
        m = Tq_g.mean(dim=-1)  # [*, num_groups]
        v = Tq_g.pow(2).mean(dim=-1) - m.pow(2)
        return mean_w * (m.pow(2).mean()) + var_w * ((v - target_var).pow(2).mean())

    return compute_stats_pen(A_q) + compute_stats_pen(B_q)


def _layer_calibration_step(layer: BitLinearSQ,
                            X: torch.Tensor,
                            Wq_beta: torch.Tensor,
                            W_target: torch.Tensor,
                            opt: torch.optim.Optimizer,
                            cfg: Dict[str, Any]) -> float:
    """
    Single optimization step on one layer using a random minibatch of X.
    """
    device = X.device
    compute_dtype = X.dtype

    bs = int(cfg.get("calibration_layer_batch", 512))
    clamp_val = float(cfg.get("calibration_clamp", 2.0))
    mean_w = float(cfg.get("calibration_mean_weight", 0.0))
    var_w = float(cfg.get("calibration_var_weight", 0.0))
    l2_init_w = float(cfg.get("calibration_l2_to_init_weight", 0.0))
    boundary_w = float(cfg.get("calibration_boundary_weight", 0.0))
    groupsize = int(getattr(layer, "ternary_groupsize", -1))

    # Cache init snapshots for l2_init if provided in cfg
    snap = cfg.get("_init_snapshots", None)
    A0 = B0 = None
    if snap is not None and id(layer) in snap:
        A0, B0 = snap[id(layer)]

    # minibatch
    if X.size(0) <= bs:
        Xb = X
    else:
        idx = torch.randint(0, X.size(0), (bs,), device=device)
        Xb = X.index_select(0, idx)

    # Forward (layer-local reconstruction)
    A_q = layer.A + (ternarize_qdq(layer.A, mode=layer.ternary_mode, groupsize=groupsize).detach() - layer.A.detach())
    B_q = layer.B + (ternarize_qdq(layer.B, mode=layer.ternary_mode, groupsize=groupsize).detach() - layer.B.detach())
    AB = torch.kron(A_q.to(compute_dtype), B_q.to(compute_dtype))  # [out, in] scaling mask

    # Effective weight and outputs
    Weff = (AB * Wq_beta).to(compute_dtype)  # [out, in]
    Y = Xb @ Weff.t()

    # Reference: preferred target (e.g., FP weight if available). Treat as constant per step.
    Y_ref = Xb @ W_target.detach().to(dtype=compute_dtype).t()

    # Losses
    rec = nn.functional.mse_loss(Y, Y_ref)

    stats_pen = _stats_penalties(A_q, B_q, mean_w=mean_w, var_w=var_w, groupsize=groupsize)

    # Encourage adapter values near quantization decision boundaries in scaled domain
    boundary_pen = torch.tensor(0.0, device=device)
    if boundary_w > 0.0:
        boundary_pen = _boundary_attraction_penalty(layer.A, layer.B,
                                                    mode=layer.ternary_mode,
                                                    groupsize=groupsize,
                                                    reduction="mean") * boundary_w

    l2_pen = torch.tensor(0.0, device=device)
    if l2_init_w > 0.0 and A0 is not None and B0 is not None:
        l2_pen = ((layer.A - A0).pow(2).mean() + (layer.B - B0).pow(2).mean()) * l2_init_w

    # loss = rec + stats_pen + l2_pen + boundary_pen
    loss = rec + stats_pen

    # Backward & update
    opt.zero_grad(set_to_none=True)
    loss.backward()

    # Optional gradient clip just on adapters
    max_gn = float(cfg.get("calibration_max_grad_norm", 1.0))
    if max_gn > 0.0:
        try:
            torch.nn.utils.clip_grad_norm_([layer.A, layer.B], max_gn)
        except Exception:
            pass

    opt.step()

    # Clamp adapters (keeps float domain in a sane range before STE thresholding)
    if clamp_val > 0.0:
        with torch.no_grad():
            layer.A.clamp_(-clamp_val, clamp_val)
            layer.B.clamp_(-clamp_val, clamp_val)

    # Keep beta positive if trainable
    if isinstance(getattr(layer, "beta", None), torch.nn.Parameter):
        with torch.no_grad():
            layer.beta.clamp_(min=1e-6)

    return float(loss.detach().item())


def _mk_layer_optimizer(layer: BitLinearSQ, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    lr = float(cfg.get("calibration_lr", 1e-2))
    wd = float(cfg.get("calibration_weight_decay", 0.0))
    betas = cfg.get("calibration_betas", [0.9, 0.99])
    tune_beta = bool(cfg.get("calibration_tune_beta", True))
    beta_lr = float(cfg.get("calibration_beta_lr", lr * 0.05))
    beta_wd = float(cfg.get("calibration_beta_weight_decay", 0.0))

    params = [{"params": [layer.A, layer.B], "lr": lr, "weight_decay": wd}]
    if tune_beta and isinstance(getattr(layer, "beta", None), torch.nn.Parameter):
        params.append({"params": [layer.beta], "lr": beta_lr, "weight_decay": beta_wd})

    return torch.optim.AdamW(params, betas=(float(betas[0]), float(betas[1])))


def _maybe_make_beta_trainable(layer: BitLinearSQ, tune_beta: bool):
    """
    Convert beta buffer to Parameter (float32) if we want to tune it slightly.
    """
    if not tune_beta:
        return
    if isinstance(getattr(layer, "beta", None), torch.nn.Parameter):
        layer.beta.requires_grad = True
        return
    with torch.no_grad():
        beta_param = torch.nn.Parameter(layer.beta.detach().to(dtype=torch.float32), requires_grad=True)
    # Replace buffer with parameter
    delattr(layer, "beta")
    setattr(layer, "beta", beta_param)


def _maybe_rebuffer_beta(layer: BitLinearSQ):
    """
    After calibration, if beta is a Parameter, put it back as a bfloat16 buffer.
    """
    if isinstance(getattr(layer, "beta", None), torch.nn.Parameter):
        with torch.no_grad():
            beta_tensor = layer.beta.detach().clone().to(torch.bfloat16)
        delattr(layer, "beta")
        layer.register_buffer("beta", beta_tensor)


# =========================
# Public API
# =========================

def calibrate_adapters(model: nn.Module, tokenizer, config: Dict[str, Any]) -> None:
    """
    Layerwise reconstruction calibration for BitLinearSQ adapters (A,B).

    Steps:
      1) Build a small calibration dataloader (WikiText-2).
      2) Collect per-layer inputs X with hooks (capped per layer).
      3) For each BitLinearSQ layer independently:
            - Form reference Y_ref = X @ (unpacked_ternary * beta)^T
            - Optimize A,B (and optional beta) to minimize MSE(Y, Y_ref)
              with mean/variance penalties on the quantized adapters.
    """
    device = _get_device()
    model.to(device)
    _maybe_set_eval_flags(model)

    # ---- Hyperparameters (with default fallbacks) ----
    # data
    max_len_from_tok = getattr(tokenizer, "model_max_length", 2048)
    block_size = int(min(int(config.get("calibration_block_size", max_len_from_tok)), 2048))
    batch_size = int(config.get("calibration_batch_size", 2))
    num_workers = int(config.get("calibration_num_workers", 2))
    per_layer_cap = int(config.get("calibration_nsamples_per_layer", 8192))

    # optimization schedule per layer
    layer_steps = int(config.get("calibration_layer_steps", 400))
    layer_batch = int(config.get("calibration_layer_batch", 512))
    config["calibration_layer_batch"] = layer_batch  # ensure availability

    # adapter regularizers
    config.setdefault("calibration_mean_weight", float(config.get("calibration_center_weight", 0.0)))
    config.setdefault("calibration_var_weight", float(config.get("calibration_ternary_mean_weight", 0.0)))
    # keep existing knobs if user passed old names:
    # - calibration_center_weight      -> mean penalty on A_q, B_q
    # - calibration_ternary_mean_weight-> variance penalty targetting 2/3

    # misc knobs
    use_bf16 = bool(config.get("calibration_bf16", True)) and torch.cuda.is_available()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # optional beta tuning
    tune_beta = bool(config.get("calibration_tune_beta", True))

    # new knobs: prefer FP target and boundary attraction
    prefer_fp_target = bool(config.get("calibration_prefer_fp_target", True))
    boundary_w = float(config.get("calibration_boundary_weight", 0.0))

    # learning-rate schedule for calibration
    lr_schedule = str(config.get("calibration_lr_schedule", "none")).lower()
    lr_start = float(config.get("calibration_lr", 1e-2))
    lr_end = float(config.get("calibration_lr_end", 0.0))

    # paths
    save_adapters = bool(config.get("calibration_save_adapters", True))
    calibration_output_dir = config.get("calibration_output_dir", None)
    if calibration_output_dir is None and save_adapters:
        model_path = config.get("model_path", ".")
        run_name = config.get("run_name", "run")
        calibration_output_dir = os.path.join(model_path, run_name, "calib")

    # ---- Dataset / DataLoader for activation collection ----
    train_dataset = _build_wikitext2_dataset(tokenizer, block_size)
    data_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=default_data_collator,
        pin_memory=True,
    )

    # Ensure calibration metrics keep their own step axis in the same run
    try:
        import wandb
        if wandb.run is not None:
            wandb.define_metric("calibration/step")
            wandb.define_metric("calibration/*", step_metric="calibration/step")
    except Exception:
        pass

    # ---- Activation collection ----
    print(f"[Calibration] Collecting up to {per_layer_cap} inputs per BitLinearSQ layer...")
    with torch.no_grad():
        X_per_layer, ordered_layers = _collect_layer_inputs(
            model=model,
            dataloader=data_loader,
            per_layer_cap=per_layer_cap,
            device=device,
            dtype=compute_dtype if compute_dtype != torch.bfloat16 else torch.float32,  # store in fp32 for stability
        )

    print(f"[Calibration] prefer_fp_target={prefer_fp_target}, boundary_weight={boundary_w}")

    # ---- Print BEFORE stats ----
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

    # ---- Prepare init snapshots for l2_init penalty ----
    init_snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for layer in ordered_layers:
        if id(layer) in X_per_layer:
            init_snapshots[id(layer)] = (layer.A.detach().clone(), layer.B.detach().clone())
    config["_init_snapshots"] = init_snapshots

    # ---- Quantization error (BEFORE) ----
    # We measure two statistics per layer using collected X:
    #   1) Weight-level MSE: MSE(Weff, W_target), where Weff = kron(qdq(A),qdq(B)) * (Wq * beta)
    #   2) Output-level MSE: MSE(X @ Weff^T, X @ W_target^T)
    # Aggregated over layers by simple mean.
    w_errs_before: List[float] = []
    y_errs_before: List[float] = []
    with torch.no_grad():
        for layer in ordered_layers:
            mid = id(layer)
            if mid not in X_per_layer:
                continue
            # Build targets and effective weights in fp32 for stability
            W_target_b = _build_target_weight(layer, compute_dtype=torch.float32,
                                              prefer_fp=bool(config.get("calibration_prefer_fp_target", True))).to(device)
            Wq_beta_b = _build_wq_beta(layer, compute_dtype=torch.float32).to(device)
            A_qb = ternarize_qdq(layer.A, mode=layer.ternary_mode, groupsize=getattr(layer, "ternary_groupsize", -1)).to(torch.float32)
            B_qb = ternarize_qdq(layer.B, mode=layer.ternary_mode, groupsize=getattr(layer, "ternary_groupsize", -1)).to(torch.float32)
            AB_b = torch.kron(A_qb, B_qb)
            Weff_b = AB_b * Wq_beta_b
            w_errs_before.append(float(nn.functional.mse_loss(Weff_b, W_target_b).item()))

            Xb_full = X_per_layer[mid].to(device=device, dtype=torch.float32)
            Y_eff_b = Xb_full @ Weff_b.t()
            Y_ref_b = Xb_full @ W_target_b.t()
            y_errs_before.append(float(nn.functional.mse_loss(Y_eff_b, Y_ref_b).item()))

    # ---- Per-layer calibration ----
    model.eval()  # we optimize layers locally; no whole-model training mode is needed

    # Optionally convert beta buffers to Parameters for tuning
    for layer in ordered_layers:
        _maybe_make_beta_trainable(layer, tune_beta=tune_beta)

    total_layers = sum(1 for l in ordered_layers if id(l) in X_per_layer)
    done_layers = 0
    global_step = 0

    for layer in ordered_layers:
        mid = id(layer)
        if mid not in X_per_layer:
            continue

        X = X_per_layer[mid].to(device=device, dtype=torch.float32)  # use fp32 for compute stability
        if X.numel() == 0:
            continue

        # Build Wq*beta fallback and preferred FP target (both in compute dtype of X)
        Wq_beta = _build_wq_beta(layer, compute_dtype=X.dtype)
        W_target = _build_target_weight(layer, compute_dtype=X.dtype,
                                        prefer_fp=bool(config.get("calibration_prefer_fp_target", True)))

        # Make optimizer for this layer
        opt = _mk_layer_optimizer(layer, config)
        # Cache base learning rates to preserve relative scaling between groups
        base_lrs = [pg.get("lr", lr_start) for pg in opt.param_groups]

        # Local loop
        running = 0.0
        for step in range(1, layer_steps + 1):
            # Apply per-step LR schedule (linear) if enabled
            if lr_schedule == "linear":
                if layer_steps > 1:
                    t = (step - 1) / (layer_steps - 1)
                else:
                    t = 1.0
                lr_now = lr_start + (lr_end - lr_start) * t
                if lr_start > 0:
                    factor = lr_now / lr_start
                    for gi, pg in enumerate(opt.param_groups):
                        pg["lr"] = base_lrs[gi] * factor
                else:
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now

            loss_val = _layer_calibration_step(layer, X, Wq_beta, W_target, opt, config)
            running += loss_val

            # Log per-step calibration metrics
            try:
                import wandb
                if wandb.run is not None:
                    current_lr = opt.param_groups[0]["lr"]
                    wandb.log({
                        "calibration/loss": float(loss_val),
                        "calibration/step": int(global_step),
                        "calibration/learning_rate": float(current_lr),
                    })
            except Exception:
                pass
            global_step += 1

            if step % 20 == 0 or step == 1:
                avg = running / (50.0 if step != 1 else 1.0)
                running = 0.0
                print(f"[Calibration][Layer {done_layers+1}/{total_layers}] step {step}/{layer_steps} - loss: {avg:.6f}")

        done_layers += 1

        # Free per-layer X early to save memory
        del X

    # Re-buffer beta back to bfloat16 buffers if we made them trainable
    for layer in ordered_layers:
        _maybe_rebuffer_beta(layer)

    # ---- Save calibrated adapters, if supported ----
    if save_adapters and hasattr(model, "_save_adapters"):
        os.makedirs(calibration_output_dir, exist_ok=True)
        model._save_adapters(calibration_output_dir)
        print(f"[Calibration] Saved calibrated adapters to: {os.path.join(calibration_output_dir, 'adapters.pt')}")

    # ---- Print AFTER stats ----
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

    # ---- Quantization error (AFTER) ----
    w_errs_after: List[float] = []
    y_errs_after: List[float] = []
    with torch.no_grad():
        for layer in ordered_layers:
            mid = id(layer)
            if mid not in X_per_layer:
                continue
            W_target_a = _build_target_weight(layer, compute_dtype=torch.float32,
                                              prefer_fp=bool(config.get("calibration_prefer_fp_target", True))).to(device)
            Wq_beta_a = _build_wq_beta(layer, compute_dtype=torch.float32).to(device)
            A_qa = ternarize_qdq(layer.A, mode=layer.ternary_mode, groupsize=getattr(layer, "ternary_groupsize", -1)).to(torch.float32)
            B_qa = ternarize_qdq(layer.B, mode=layer.ternary_mode, groupsize=getattr(layer, "ternary_groupsize", -1)).to(torch.float32)
            AB_a = torch.kron(A_qa, B_qa)
            Weff_a = AB_a * Wq_beta_a
            w_errs_after.append(float(nn.functional.mse_loss(Weff_a, W_target_a).item()))

            Xa_full = X_per_layer[mid].to(device=device, dtype=torch.float32)
            Y_eff_a = Xa_full @ Weff_a.t()
            Y_ref_a = Xa_full @ W_target_a.t()
            y_errs_after.append(float(nn.functional.mse_loss(Y_eff_a, Y_ref_a).item()))

    def _summarize(reduce: List[float]) -> float:
        return float(sum(reduce) / max(1, len(reduce)))

    w_before = _summarize(w_errs_before)
    y_before = _summarize(y_errs_before)
    w_after = _summarize(w_errs_after)
    y_after = _summarize(y_errs_after)
    w_red = (w_before - w_after) / w_before * 100.0 if w_before > 0 else 0.0
    y_red = (y_before - y_after) / y_before * 100.0 if y_before > 0 else 0.0

    print(f"[Calibration][Error] Weight MSE: before={w_before:.6e}, after={w_after:.6e}, reduction={w_red:.2f}%")
    print(f"[Calibration][Error] Output MSE: before={y_before:.6e}, after={y_after:.6e}, reduction={y_red:.2f}%")

    # Cleanup
    torch.cuda.empty_cache()
    model.eval()
