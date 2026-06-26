import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ternary_adapters.models.llama32.BitLinear import pack_ternary_weights, unpack_ternary_weights


class SpinQuantLoRALinear(nn.Module):
    """
    SpinQuant-aware LoRA Linear (QLoRA-style additive adapters).

    Intended usage: replace the inner `nn.Linear` under SpinQuant's `ActQuantWrapper`
    while preserving the wrapper (activation quantization etc.).

    Base weight is represented by SpinQuant buffers:
    - `int_weight`: integer/ternary weight tensor (e.g. int8 with values in {-1,0,1})
    - `scale`: dequant scale (per-channel or broadcastable)

    Forward computes:
      y = x @ dequant(int_weight, scale)^T + ( (x @ A^T) @ B^T ) * (alpha / r)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        int_weight: torch.Tensor,
        scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        r: int = 64,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        if int_weight is None or scale is None:
            raise ValueError("SpinQuantLoRALinear requires `int_weight` and `scale`.")

        if int_weight.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"Expected int_weight shape {(self.out_features, self.in_features)}, got {tuple(int_weight.shape)}"
            )

        # Validate ternary values on original dtype to avoid round issues.
        unique_vals = torch.unique(int_weight)
        if not all(v.item() in (-1, 0, 1) for v in unique_vals):
            raise ValueError(f"int_weight contains non-ternary values: {unique_vals}")

        # Convert scale to per-channel vector (SpinQuant commonly uses [out,in] with constant rows or [out,1]).
        beta = scale
        if beta.dim() == 2:
            if beta.shape[0] == self.out_features and beta.shape[1] == self.in_features:
                beta = beta[:, 0]
            elif beta.shape[0] == self.out_features and beta.shape[1] == 1:
                beta = beta.squeeze(1)
            else:
                raise ValueError(f"Unexpected scale shape {tuple(beta.shape)} for per-channel beta")
        elif beta.dim() == 1:
            if beta.numel() != self.out_features:
                raise ValueError(f"Unexpected scale length {beta.numel()} for out_features={self.out_features}")
        else:
            raise ValueError(f"Unexpected scale dim {beta.dim()}")

        # Store base weights efficiently: packed ternary + per-channel beta.
        with torch.no_grad():
            packed = pack_ternary_weights(int_weight)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("beta", beta.to(torch.float32))

        # Bias: keep as a buffer (base weights are frozen anyway).
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

        self.r = int(r)
        if self.r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {self.r}.")

        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.r
        self.lora_dropout = float(lora_dropout)
        self.dropout = nn.Dropout(p=self.lora_dropout) if self.lora_dropout > 0 else nn.Identity()

        # Parameter dtype/device defaults to base dtype/device if available.
        if dtype is None:
            # Prefer scale dtype when float-like, otherwise fallback to fp32.
            dtype = beta.dtype if beta.is_floating_point() else torch.float32
        if device is None:
            device = self.packed_weight.device

        # LoRA parameters.
        # A: [r, in_features], B: [out_features, r]
        self.A = nn.Parameter(torch.empty(self.r, self.in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.r, device=device, dtype=dtype))

        # Standard LoRA init: A ~ Kaiming, B = 0 => initial delta is 0.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        # Ensure only A/B are trainable.
        self.A.requires_grad_(True)
        self.B.requires_grad_(True)

    def _dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        wq = unpack_ternary_weights(self.packed_weight, dtype=dtype)[: self.out_features]
        beta_expanded = self.beta.to(dtype).reshape(-1, 1)
        return wq * beta_expanded

    def get_base_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return self._dequantize_weight(dtype=dtype)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # Keep compatibility with ActQuantWrapper calling signature by accepting extra args.
        x_dtype = x.dtype

        # Base output (dequantize on the fly).
        w = self._dequantize_weight(dtype=x_dtype)
        y = F.linear(x, w, self.bias)

        # LoRA delta.
        x_d = self.dropout(x)
        # z = F.linear(x_d, self.A.to(dtype=x_dtype))  # (..., r)
        # y_lora = F.linear(z, self.B.to(dtype=x_dtype)) * self.scaling
        deltaW = (self.B.to(dtype=x_dtype) @ self.A.to(dtype=x_dtype)) * self.scaling
        y_lora = F.linear(x_d, deltaW)
        return y + y_lora

