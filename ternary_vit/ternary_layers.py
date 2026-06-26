from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ternary_ops import decompose_scaled_ternary, ternary_decompose_absmean_ste


def closest_factors(x: int) -> Tuple[int, int]:
    """
    Finds a pair of factors (a, b) of x such that:
      - a * b == x
      - |a - b| is minimized
    """
    if x <= 0:
        raise ValueError(f"x must be > 0, got {x}")
    a = int(math.sqrt(x))
    while a > 0:
        if x % a == 0:
            return a, x // a
        a -= 1
    return 1, x


def factor_matrix_dimension(m: int, n: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    For a matrix W of dimension [m, n], finds factors such that:
        m = p * r
        n = q * s
    where (p, r) and (q, s) are as balanced as possible.
    Returns: ((p, q), (r, s)) so kron(A[p,q], B[r,s]) has shape (m, n).
    """
    p, r = closest_factors(m)
    q, s = closest_factors(n)
    return (p, q), (r, s)


def _init_balanced_pm1_(t: torch.Tensor) -> torch.Tensor:
    """
    In-place init with (approximately) equal number of +1 and -1 entries.
    """
    flat = t.view(-1)
    n = flat.numel()
    n_pos = n // 2
    flat.fill_(-1.0)
    flat[:n_pos].fill_(1.0)
    perm = torch.randperm(n, device=flat.device)
    flat.copy_(flat[perm])
    return t


@dataclass(frozen=True)
class KronDims:
    p: int
    q: int
    r: int
    s: int

    @property
    def out_features(self) -> int:
        return self.p * self.r

    @property
    def in_features(self) -> int:
        return self.q * self.s


class TernaryLinearSTE(nn.Module):
    """
    Full-finetune path:
      - keep shadow FP weights trainable
      - forward always uses ternary(weight_fp) with abs-mean scaling
      - backward uses STE
    """

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight_fp = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "TernaryLinearSTE":
        mod = cls(linear.in_features, linear.out_features, bias=(linear.bias is not None))
        mod.to(device=linear.weight.device, dtype=linear.weight.dtype)
        with torch.no_grad():
            mod.weight_fp.copy_(linear.weight)
            if mod.bias is not None and linear.bias is not None:
                mod.bias.copy_(linear.bias)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_ternary, w_scale = ternary_decompose_absmean_ste(self.weight_fp)
        w = w_ternary * w_scale
        return F.linear(x, w, self.bias)


class TernaryKronAdapterLinear(nn.Module):
    """
    Ternary adapter path:
      - base weights are frozen (stored as shadow FP but initialized to ternary)
      - introduce ternary multiplicative Kronecker adapter:
          W_eff = kron(A_tern, B_tern) ⊙ W_base_tern
        where A_tern and B_tern are trained with STE over shadow FP params.

    Initialization follows plan: initialize A_fp/B_fp with balanced +/-1 and
    compensate base weights by pre-multiplying W_base_tern with kron(signA, signB)
    so the initial effective weight matches the original ternary base.
    """

    def __init__(
        self,
        dims: KronDims,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.dims = dims

        self.bias = nn.Parameter(torch.empty(dims.out_features)) if bias else None
        if self.bias is not None:
            self.bias.requires_grad_(False)

        # Shadow FP adapter params.
        self.A_fp = nn.Parameter(torch.empty((dims.p, dims.q)))
        self.B_fp = nn.Parameter(torch.empty((dims.r, dims.s)))

        # Store only decomposition of the frozen base (q in {-1,0,1}, scale=x).
        # This avoids keeping an extra full-precision base-weight tensor around.
        self.register_buffer("base_ternary", torch.empty((dims.out_features, dims.in_features)))
        self.register_buffer("base_scale", torch.empty(()))

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "TernaryKronAdapterLinear":
        (p, q), (r, s) = factor_matrix_dimension(int(linear.out_features), int(linear.in_features))
        dims = KronDims(p=p, q=q, r=r, s=s)
        mod = cls(dims, bias=(linear.bias is not None))
        mod.to(device=linear.weight.device, dtype=linear.weight.dtype)

        with torch.no_grad():
            # Initialize adapter signs (balanced +/-1).
            _init_balanced_pm1_(mod.A_fp)
            _init_balanced_pm1_(mod.B_fp)

            # Base weight: assume HF weights are already in {-x, 0, x}.
            # Extract (q, x) and reconstruct; this preserves the original scale x.
            w0_q, w0_x = decompose_scaled_ternary(linear.weight.float())
            w0_tern = w0_q * w0_x

            # Compensation: W_base := S ⊙ W_tern where S = kron(sign(A), sign(B)).
            # With initial A/B in +/-1 and absmean scale=1, the initial adapter is S,
            # and the effective weight becomes S ⊙ (S ⊙ W_tern) == W_tern.
            A_sign = mod.A_fp.sign().clamp(-1.0, 1.0)
            B_sign = mod.B_fp.sign().clamp(-1.0, 1.0)
            S = torch.kron(A_sign, B_sign)
            w0_comp = (S * w0_tern).to(dtype=linear.weight.dtype)

            if mod.bias is not None and linear.bias is not None:
                mod.bias.copy_(linear.bias.to(dtype=mod.bias.dtype))

            # Cache (q, x) for the frozen base weight to avoid recomputing.
            base_q, base_x = decompose_scaled_ternary(w0_comp.float())
            mod.base_ternary.copy_(base_q.to(dtype=mod.base_ternary.dtype))
            mod.base_scale.copy_(base_x.to(dtype=mod.base_scale.dtype))

        # Freeze bias, train only adapters.
        if mod.bias is not None:
            mod.bias.requires_grad_(False)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base is frozen (already {-x,0,x}): use cached decomposition.
        w_base = self.base_ternary * self.base_scale

        A_ternary, A_scale = ternary_decompose_absmean_ste(self.A_fp)
        B_ternary, B_scale = ternary_decompose_absmean_ste(self.B_fp)
        A = A_ternary * A_scale
        B = B_ternary * B_scale

        # Plan-specified: compute adapter with torch.kron, then apply Hadamard product.
        # adapter = torch.kron(A, B)
        # w_eff = adapter * w_base
        p, q = A.shape
        r, s = B.shape
        W = w_base.view(p, r, q, s)
        w_eff = (W * A[:, None, :, None] * B[None, :, None, :]).view(p * r, q * s)
        return F.linear(x, w_eff, self.bias)


class TernaryLoRALinear(nn.Module):
    """
    QLoRA-style path (for this repo's ternary backbone):
      - base weights are frozen and stored as scaled ternary decomposition
      - additive low-rank update in forward pass:
          y = x @ W_base^T + (x @ A^T) @ B^T
        where only LoRA A/B are trained.

    Notes (per requirements):
      - default rank = 1 (configured at replacement time)
      - no dropout, no layernorm in this module
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        if self.rank <= 0:
            raise ValueError(f"rank must be >= 1, got {rank}")

        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        if self.bias is not None:
            self.bias.requires_grad_(False)

        # Trainable LoRA params (A: [r, in], B: [out, r]).
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features)))
        self.lora_B = nn.Parameter(torch.empty((self.out_features, self.rank)))

        # Frozen base stored as scaled ternary decomposition.
        self.register_buffer("base_ternary", torch.empty((self.out_features, self.in_features)))
        self.register_buffer("base_scale", torch.empty(()))

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, rank: int = 1) -> "TernaryLoRALinear":
        mod = cls(linear.in_features, linear.out_features, rank=int(rank), bias=(linear.bias is not None))
        # Match base dtype/device so F.linear doesn't hit dtype/device mismatch.
        mod.to(device=linear.weight.device, dtype=linear.weight.dtype)

        with torch.no_grad():
            if mod.bias is not None and linear.bias is not None:
                mod.bias.copy_(linear.bias.to(dtype=mod.bias.dtype))

            # Base weight: assume HF weights are already in {-x, 0, x}.
            base_q, base_x = decompose_scaled_ternary(linear.weight.float())
            mod.base_ternary.copy_(base_q.to(dtype=mod.base_ternary.dtype))
            mod.base_scale.copy_(base_x.to(dtype=mod.base_scale.dtype))

            # Initialize A with Kaiming uniform; keep B=0 so initial delta is exactly 0.
            nn.init.kaiming_uniform_(mod.lora_A, a=math.sqrt(5))
            mod.lora_B.zero_()

        # Bias stays frozen; LoRA trainability is controlled by freeze helper.
        if mod.bias is not None:
            mod.bias.requires_grad_(False)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_base = self.base_ternary * self.base_scale
        y = F.linear(x, w_base, self.bias)
        # Additive LoRA update (no dropout).
        h = F.linear(x, self.lora_A, None)  # [..., rank]
        y = y + F.linear(h, self.lora_B, None)
        return y


def replace_linear_modules_(
    root: nn.Module,
    *,
    make_replacement: Callable[[nn.Linear], nn.Module],
) -> int:
    """
    In-place replace all nn.Linear modules under `root` (recursively).
    Returns the number of modules replaced.
    """
    count = 0
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, make_replacement(child))
            count += 1
        else:
            count += replace_linear_modules_(child, make_replacement=make_replacement)
    return count


def freeze_for_ternary_adapter(model: torch.nn.Module) -> None:
    """
    Adapter fine-tuning helper:
      - freeze everything
      - unfreeze classifier head
      - unfreeze ternary adapter proxies (A_fp/B_fp)
    """
    # Freeze everything.
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze classifier head.
    head = getattr(model, "head", None)
    if head is not None:
        for p in head.parameters():
            p.requires_grad = True

    # Unfreeze adapter proxies.
    for m in model.modules():
        if isinstance(m, TernaryKronAdapterLinear):
            m.A_fp.requires_grad = True
            m.B_fp.requires_grad = True


def assert_only_ternary_adapter_trainable(model: torch.nn.Module) -> None:
    """
    Fail-fast check for adapter fine-tuning:
    ensure the only trainable params are:
      - classifier head params (model.head.*), if present
      - adapter proxies (.A_fp / .B_fp) inside TernaryKronAdapterLinear modules
    """
    allowed = set()

    # Head params.
    head = getattr(model, "head", None)
    if head is not None:
        for n, _p in head.named_parameters():
            allowed.add(f"head.{n}")

    # Adapter proxies.
    for module_name, m in model.named_modules():
        if isinstance(m, TernaryKronAdapterLinear):
            allowed.add(f"{module_name}.A_fp")
            allowed.add(f"{module_name}.B_fp")

    unexpected = [name for name, p in model.named_parameters() if p.requires_grad and name not in allowed]
    if unexpected:
        preview = ", ".join(unexpected[:20])
        raise ValueError(
            "Adapter mode expects only head + adapter proxies to be trainable, but found "
            f"{len(unexpected)} unexpected trainable params: {preview}"
        )


def freeze_for_qlora(model: torch.nn.Module) -> None:
    """
    QLoRA fine-tuning helper:
      - freeze everything
      - unfreeze classifier head
      - unfreeze LoRA params (lora_A/lora_B) inside TernaryLoRALinear modules
    """
    # Freeze everything.
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze classifier head.
    head = getattr(model, "head", None)
    if head is not None:
        for p in head.parameters():
            p.requires_grad = True

    # Unfreeze LoRA params.
    for m in model.modules():
        if isinstance(m, TernaryLoRALinear):
            m.lora_A.requires_grad = True
            m.lora_B.requires_grad = True


def assert_only_qlora_trainable(model: torch.nn.Module) -> None:
    """
    Fail-fast check for QLoRA fine-tuning:
    ensure the only trainable params are:
      - classifier head params (model.head.*), if present
      - LoRA params (.lora_A / .lora_B) inside TernaryLoRALinear modules
    """
    allowed = set()

    # Head params.
    head = getattr(model, "head", None)
    if head is not None:
        for n, _p in head.named_parameters():
            allowed.add(f"head.{n}")

    # LoRA params.
    for module_name, m in model.named_modules():
        if isinstance(m, TernaryLoRALinear):
            allowed.add(f"{module_name}.lora_A")
            allowed.add(f"{module_name}.lora_B")

    unexpected = [name for name, p in model.named_parameters() if p.requires_grad and name not in allowed]
    if unexpected:
        preview = ", ".join(unexpected[:20])
        raise ValueError(
            "QLoRA mode expects only head + LoRA params to be trainable, but found "
            f"{len(unexpected)} unexpected trainable params: {preview}"
        )

