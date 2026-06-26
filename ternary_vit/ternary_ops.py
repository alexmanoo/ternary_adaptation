from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass(frozen=True)
class TernaryStats:
    scale: torch.Tensor


def _absmean_scale(w: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    # Per-tensor abs-mean scale (scalar).
    # Keep as tensor on same device/dtype for fused arithmetic.
    scale = w.detach().abs().mean()
    return scale + w.new_tensor(float(eps))


def ternarize_absmean(w: torch.Tensor, *, eps: float = 1e-6) -> Tuple[torch.Tensor, TernaryStats]:
    """
    Ternarize with abs-mean scaling (no STE):
      scale = mean(abs(W))
      q = clamp(round(W/(scale+eps)), -1, 1)
      W_tern = q * scale
    """
    scale = _absmean_scale(w, eps=eps)
    q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return q * scale, TernaryStats(scale=scale)


class _RoundClipSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):  # type: ignore[override]
        return torch.clamp(torch.round(x), -1.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        # Pure STE: identity backward.
        return grad_output


def roundclip_ste(x: torch.Tensor) -> torch.Tensor:
    """
    round + clip to [-1, 1] with STE (identity backward).
    """
    return _RoundClipSTE.apply(x)


def ternary_decompose_absmean_ste(w: torch.Tensor, *, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return (q, scale) where:
      scale = mean(abs(W)) (detached) + eps
      q = roundclip(W/scale) with STE

    Note: q is in {-1,0,1} (float tensor), scale is a scalar tensor.
    """
    scale = _absmean_scale(w, eps=eps)
    q = roundclip_ste(w / scale)
    return q, scale


@torch.no_grad()
def decompose_scaled_ternary(w: torch.Tensor, *, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decompose an *already ternary-scaled* tensor W whose values are in {-x, 0, x}.

    Returns (q, x) where:
      x = max(abs(W)) + eps
      q = roundclip(W/x) in {-1,0,1}
    """
    x = w.detach().abs().max()
    x = x + w.new_tensor(float(eps))
    q = torch.clamp(torch.round(w / x), -1.0, 1.0)
    return q, x


class _TernaryAbsMeanSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[override]
        # Forward is ternary with abs-mean scale.
        scale = _absmean_scale(w, eps=float(eps))
        q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
        # Save nothing: pure STE (identity backward).
        return q * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        # Straight-through estimator: treat ternarization as identity in backward.
        return grad_output, None


def ternarize_absmean_ste(w: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """
    Same as `ternarize_absmean`, but with STE in backward (identity).
    """
    return _TernaryAbsMeanSTE.apply(w, float(eps))

