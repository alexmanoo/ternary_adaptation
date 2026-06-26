from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass(frozen=True)
class TernaryCLIPVisionBundle:
    """
    A minimal container for the TernaryCLIP vision tower (and optional projection).
    """

    vision_model: torch.nn.Module
    hidden_size: int
    visual_projection: Optional[torch.nn.Module] = None
    projection_dim: Optional[int] = None


def _get_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    if explicit_token:
        return explicit_token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def _parse_dtype(dtype: str) -> torch.dtype:
    d = dtype.strip().lower()
    if d in {"fp32", "float32", "f32"}:
        return torch.float32
    if d in {"fp16", "float16", "f16"}:
        return torch.float16
    if d in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype {dtype!r}. Use one of: float32, float16, bfloat16.")


@torch.no_grad()
def verify_ternary_weights(
    module: torch.nn.Module,
    *,
    rel_err_tol: float = 1e-3,
    min_ok_fraction: float = 0.90,
    max_tensors: int = 64,
    eps: float = 1e-6,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Heuristic check that a module's weight tensors are already ternary-scaled.

    We assume each matrix is (approximately) in {-x, 0, x} for some scalar x.
    We extract:
      x = max(abs(W))
      q = roundclip(W / (x + eps)) in {-1,0,1}
      W_hat = q * x
    and check reconstruction error.

    Returns summary stats and raises ValueError if too few tensors are \"ok\".
    """

    # Local import to avoid adding hard deps / cycles.
    from .ternary_ops import decompose_scaled_ternary

    checked = 0
    ok = 0
    rel_errs = []

    for name, p in module.named_parameters():
        if checked >= int(max_tensors):
            break
        if p.ndim < 2:
            continue
        if "weight" not in name:
            continue

        w = p.detach()
        # Ensure float math for stable comparisons.
        w32 = w.float()
        q, x = decompose_scaled_ternary(w32, eps=float(eps))
        w_hat = q * x
        denom = w32.abs().mean().clamp_min(float(eps))
        rel_err = (w32.sub(w_hat).abs().mean() / denom).item()

        rel_errs.append(rel_err)
        checked += 1

        if rel_err <= float(rel_err_tol):
            ok += 1

        if verbose and checked <= 5:
            # Print a few examples to help diagnose scale / dtype issues.
            uniq_q = torch.unique(q).cpu().tolist()
            print(
                f"[ternary-check] {name}: rel_err={rel_err:.3e} x={float(x.item()):.3e} unique_q={uniq_q}"
            )

    if checked == 0:
        raise ValueError("No 2D+ weight tensors found to verify ternary-ness.")

    ok_fraction = ok / checked
    rel_err_mean = float(sum(rel_errs) / len(rel_errs))
    rel_err_max = float(max(rel_errs))

    if verbose:
        print(
            f"[ternary-check] checked={checked} ok={ok} ok_fraction={ok_fraction:.3f} "
            f"rel_err_mean={rel_err_mean:.3e} rel_err_max={rel_err_max:.3e} "
            f"tol={rel_err_tol:g} min_ok_fraction={min_ok_fraction:g}"
        )

    if ok_fraction < float(min_ok_fraction):
        raise ValueError(
            "Loaded weights do not appear ternary-scaled ({-x,0,x}). "
            f"ok_fraction={ok_fraction:.3f} < min_ok_fraction={min_ok_fraction:g} "
            f"(tol={rel_err_tol:g})."
        )

    return {
        "checked": float(checked),
        "ok": float(ok),
        "ok_fraction": float(ok_fraction),
        "rel_err_mean": float(rel_err_mean),
        "rel_err_max": float(rel_err_max),
    }


def load_ternaryclip_vit_b16_image_encoder(
    model_id: str = "zhangsq-nju/TernaryCLIP_ViT-B-16",
    *,
    cache_dir: Optional[str] = None,
    dtype: str = "float32",
    device: Optional[str] = None,
    hf_token: Optional[str] = None,
    load_projection: bool = False,
    verify_ternary: bool = False,
    verify_ternary_tol: float = 1e-3,
    verify_ternary_min_ok_fraction: float = 0.90,
    verify_ternary_max_tensors: int = 64,
) -> TernaryCLIPVisionBundle:
    """
    Load the TernaryCLIP model from HuggingFace and keep only the image encoder.

    Notes:
    - The HF repo is gated; you likely need to authenticate. Provide `hf_token`, or
      set env var `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN`, or login via `huggingface-cli`.
    - By default this loads ONLY `CLIPVisionModel` (vision tower). If you set
      `load_projection=True`, it loads the full `CLIPModel` to also return
      `visual_projection`.
    """

    torch_dtype = _parse_dtype(dtype)
    token = _get_hf_token(hf_token)

    try:
        from transformers import CLIPModel, CLIPVisionModel  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Missing dependency: `transformers`. Install with: pip install transformers"
        ) from e

    if load_projection:
        # Need CLIPModel for `visual_projection`.
        try:
            clip = CLIPModel.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                token=token,
            )
        except TypeError:
            # Backwards-compat with older transformers/hub APIs.
            clip = CLIPModel.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_auth_token=token,
            )
        vision = clip.vision_model
        visual_projection = clip.visual_projection
        hidden_size = int(clip.config.vision_config.hidden_size)
        projection_dim = int(getattr(clip.config, "projection_dim", 0) or 0) or None
    else:
        try:
            vision = CLIPVisionModel.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=False,
                token=token,
            )
        except TypeError:
            vision = CLIPVisionModel.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_auth_token=token,
            )
        visual_projection = None
        hidden_size = int(vision.config.hidden_size)
        projection_dim = None

    if device is not None:
        vision = vision.to(device)
        if visual_projection is not None:
            visual_projection = visual_projection.to(device)

    if verify_ternary:
        verify_ternary_weights(
            vision,
            rel_err_tol=float(verify_ternary_tol),
            min_ok_fraction=float(verify_ternary_min_ok_fraction),
            max_tensors=int(verify_ternary_max_tensors),
            verbose=True,
        )

    return TernaryCLIPVisionBundle(
        vision_model=vision,
        hidden_size=hidden_size,
        visual_projection=visual_projection,
        projection_dim=projection_dim,
    )

