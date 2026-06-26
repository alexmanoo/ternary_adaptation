import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import normal_

from ternary_adapters.quantization import ternarize_qdq, ternarize
from ternary_adapters.utils import factor_matrix_dimension
from ternary_adapters.models.llama32.BitLinear import activation_quant_qdq, unpack_ternary_weights, pack_ternary_weights


class BitLinearPackedAdapters(nn.Linear):
    """
    BitNet adapter layer for HF packed 1.58-bit weights.

    - Expects packed ternary weights stored in 2 bits per value (uint8), shape [ceil(M/4), N]
    - Expects per-channel beta of shape [M]
    - Trains only low-rank adapters A, B such that effective weight ~ (A⊗B) ⊙ W_quant / beta
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        unpacked_weight: torch.Tensor,
        beta: torch.Tensor,
        optimized_adapters_init: bool = False,
        normalized_adapters_init: bool = False,
        balanced_adapters_init: bool = False,
        optimization_steps: int = 100,
        optimization_lr: float = 0.01,
        layer_name: str = "bitlinear_packed_adapters",
        ternary_mode: str = "per_channel",
        ternary_groupsize: int = -1,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)

        self.optimized_adapters_init = optimized_adapters_init
        self.normalized_adapters_init = normalized_adapters_init
        self.balanced_adapters_init = balanced_adapters_init
        self.optimization_steps = optimization_steps
        self.optimization_lr = optimization_lr
        self.ternary_mode = ternary_mode
        self.ternary_groupsize = ternary_groupsize

        # Remove dense parameter
        self.register_parameter("weight", None)

        # Store unpacked weight
        self.register_buffer("unpacked_weight", unpacked_weight)

        # if beta.dim() == 0 or (beta.dim() == 1 and beta.numel() == 1):
        #     beta = beta.reshape(1).expand(out_features)
        # if beta.dim() == 2:
        #     if beta.shape[0] == out_features and beta.shape[1] == 1:
        #         beta = beta.squeeze(1)
        #     else:
        #         raise ValueError(f"Unexpected beta shape {beta.shape}; expected [M] or [M,1]")
        # if beta.dim() != 1 or beta.numel() != out_features:
        #     raise ValueError(f"beta must be 1D of length {out_features}")
            
        self.register_buffer("beta", beta.to(torch.bfloat16))

        self.layer_name = layer_name

        # Init adapters
        self._init_adapters()

        # Train only A and B
        self.A.requires_grad = True
        self.B.requires_grad = True
        self.beta.requires_grad = False

    def _init_adapters(self) -> None:
        (p, q), (r, s) = factor_matrix_dimension(self.out_features, self.in_features)
        target_dtype = torch.float32
        compute_dtype = torch.float32
        device = torch.device("cuda")

        if self.normalized_adapters_init:
            print(f"  Initializing A and B adapters with normalized values for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")
            def sample_signed_uniform(shape, low=0.6, high=1.4, device=None, dtype=torch.float32):
                mags = torch.empty(shape, device=device, dtype=dtype).uniform_(low, high)
                signs = (torch.randint(0, 2, shape, device=device, dtype=dtype) * 2) - 1
                return mags * signs

            a = sample_signed_uniform((p, q), device=device, dtype=target_dtype)
            b = sample_signed_uniform((r, s), device=device, dtype=target_dtype)

            def normalize_to_mean1(x):
                return x / (x.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8))

            a = normalize_to_mean1(a)
            b = normalize_to_mean1(b)

            self.A = nn.Parameter(a, requires_grad=True)
            self.B = nn.Parameter(b, requires_grad=True)

            # _, a_beta = ternarize(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
            # _, b_beta = ternarize(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize)

            # self.register_buffer("fixed_a_beta", a_beta.detach().clone())
            # self.register_buffer("fixed_b_beta", b_beta.detach().clone())

            with torch.no_grad():
                work = self.unpacked_weight.to(device=device, dtype=compute_dtype).contiguous()
                w4 = work.view(p, r, q, s)
                A4 = self.A.data.sign().to(compute_dtype).view(p, 1, q, 1)
                B4 = self.B.data.sign().to(compute_dtype).view(1, r, 1, s)
                w4.mul_(A4)
                w4.mul_(B4)
                corrected_w = w4.view(self.out_features, self.in_features).to(self.unpacked_weight.dtype)
                self.register_buffer("unpacked_weight", corrected_w)
        elif self.balanced_adapters_init:
            print(f"  Initializing A and B adapters with balanced ±1 signs for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")

            # Build balanced ±1 matrices for A and B
            def balanced_pm_one(shape, device, dtype):
                numel = shape[0] * shape[1]
                half = numel // 2
                # If odd, one extra +1 is used (closest possible balance)
                num_pos = numel - half
                num_neg = half
                data = torch.empty(numel, device=device, dtype=dtype)
                data[:num_neg] = -1.0
                data[num_neg:] = 1.0
                perm = torch.randperm(numel, device=device)
                data = data[perm]
                return data.view(*shape)

            a_bal = balanced_pm_one((p, q), device, target_dtype)
            b_bal = balanced_pm_one((r, s), device, target_dtype)

            self.A = nn.Parameter(a_bal, requires_grad=True)
            self.B = nn.Parameter(b_bal, requires_grad=True)

            # Adjust ternary weights so that initial effective weights are preserved
            # Effective: W_eff = (A⊗B) ⊙ W_t ⊙ beta; preserve W_t at init -> modify W_t := (A⊗B) ⊙ W_t
            with torch.no_grad():
                # Efficient sign compensation without materializing full Kronecker
                work = self.unpacked_weight.to(device=device, dtype=compute_dtype).contiguous()
                w4 = work.view(p, r, q, s)
                A4 = self.A.data.sign().to(compute_dtype).view(p, 1, q, 1)
                B4 = self.B.data.sign().to(compute_dtype).view(1, r, 1, s)
                w4.mul_(A4)
                w4.mul_(B4)
                corrected_w = w4.view(self.out_features, self.in_features).to(self.unpacked_weight.dtype)
                
                # Check that corrected_w is ternary
                is_int_like = (corrected_w == corrected_w.round())
                in_range    = corrected_w.abs() <= 1
                assert (is_int_like & in_range).all().item(), "corrected_w not in {-1,0,1}"
                
                self.register_buffer("unpacked_weight", corrected_w)
        else:
            print(f"  Initializing A and B adapters with ones for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")

            a_ones = torch.ones(p, q, dtype=target_dtype)
            b_ones = torch.ones(r, s, dtype=target_dtype)
            self.A = nn.Parameter(a_ones, requires_grad=True)
            self.B = nn.Parameter(b_ones, requires_grad=True)

        # Final ternary counts
        with torch.no_grad():
            A_tern, _ = ternarize(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
            B_tern, _ = ternarize(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
            a_neg = (A_tern == -1).sum().item()
            a_zero = (A_tern == 0).sum().item()
            a_pos = (A_tern == 1).sum().item()
            b_neg = (B_tern == -1).sum().item()
            b_zero = (B_tern == 0).sum().item()
            b_pos = (B_tern == 1).sum().item()
            print(f"    A_tern final counts: -1={a_neg}, 0={a_zero}, 1={a_pos} (total={A_tern.numel()})")
            print(f"    B_tern final counts: -1={b_neg}, 0={b_zero}, 1={b_pos} (total={B_tern.numel()})")

        # Finally pack the possibly-adjusted weights and drop the unpacked buffer
        with torch.no_grad():
            packed = pack_ternary_weights(self.unpacked_weight.to(torch.float32))
            self.register_buffer("packed_weight", packed)
            delattr(self, "unpacked_weight")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # compute_dtype = torch.float32
        compute_dtype = input.dtype

        A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.A).detach()
        B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.B).detach()
        AB = torch.kron(
            A_qdq.to(compute_dtype), 
            B_qdq.to(compute_dtype)
        )

        # Unpack and dequantize
        w_quant = unpack_ternary_weights(self.packed_weight, dtype=compute_dtype)
        # beta_expanded = self.beta.to(compute_dtype).reshape(-1, 1)  # per-channel

        # x_qdq = activation_quant_qdq(input, num_bits=8).to(compute_dtype)
        x_qdq = input + (activation_quant_qdq(input, num_bits=8) - input).detach()


        out = nn.functional.linear(x_qdq, AB * (w_quant * self.beta))
        return out.to(input.dtype)


