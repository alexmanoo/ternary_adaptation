# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# This code is based on QuaRot(https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

import math

import torch
import transformers

from train_utils.quant_linear import QuantizeLinear
from utils import hadamard_utils
from utils.utils import HadamardTransform

VALUES_PER_ITEM = 4  # 2-bit ternary packing: 4 values / uint8


def pack_ternary_weights(quantized_weights: torch.Tensor) -> torch.Tensor:
    """
    Pack ternary weights {-1,0,1} along dim0 using 2 bits/value into uint8.

    If input is [M, N], output is [ceil(M/4), N]. Each byte stores 4 values.
    """
    original_shape = quantized_weights.shape
    row_dim = (original_shape[0] + VALUES_PER_ITEM - 1) // VALUES_PER_ITEM

    if len(original_shape) == 1:
        packed_shape = (row_dim,)
    else:
        packed_shape = (row_dim, *original_shape[1:])

    # Map {-1,0,1} -> {0,1,2}
    unpacked = (quantized_weights + 1).to(torch.uint8)
    packed = torch.zeros(packed_shape, device=quantized_weights.device, dtype=torch.uint8)

    it = min(VALUES_PER_ITEM, (original_shape[0] // row_dim) + 1)
    for i in range(it):
        start = i * row_dim
        end = min(start + row_dim, original_shape[0])
        packed[: (end - start)] |= (unpacked[start:end] << (2 * i))
    return packed


@torch.compile
def unpack_ternary_weights(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Unpack uint8-packed 2-bit ternary weights back to {-1,0,1} along dim0.
    Returns shape [M, ...] where M = packed.shape[0] * 4.
    """
    packed_shape = packed.shape
    original_row_dim = packed_shape[0] * VALUES_PER_ITEM
    if len(packed_shape) == 1:
        unpacked_shape = (original_row_dim,)
    else:
        unpacked_shape = (original_row_dim, *packed_shape[1:])

    unpacked = torch.zeros(unpacked_shape, device=packed.device, dtype=torch.uint8)
    for i in range(VALUES_PER_ITEM):
        start = i * packed_shape[0]
        end = start + packed_shape[0]
        mask = (3 << (2 * i))
        unpacked[start:end] = (packed & mask) >> (2 * i)
    return unpacked.to(dtype) - 1


def get_minq_maxq(bits, sym):
    if sym:
        maxq = torch.tensor(2 ** (bits - 1) - 1)
        minq = -maxq - 1
    else:
        maxq = torch.tensor(2**bits - 1)
        minq = 0

    return minq, maxq


def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))


def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


class STEQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, maxq):
        scale = scale.to(x.device)
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return scale * q

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator: just pass the gradient through
        return grad_output, None, None


class AsymSTEQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, zero, maxq):
        scale = scale.to(x.device)
        zero = zero.to(x.device)
        q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
        return scale * (q - zero)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


class ActQuantizer(torch.nn.Module):
    """
    A class for quantizing the activations. We only support (both sym. and asym.) per-token quantization
    for the activations.
    """

    def __init__(self) -> None:
        super(ActQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(1))
        self.register_buffer("zero", torch.zeros(1))
        self.bits = 16

    def free(self) -> None:
        self.zero = None
        self.scale = None

    def forward(self, x):
        x_dtype = x.dtype
        if self.bits == 16:
            return x
        elif self.sym:
            return STEQuantize.apply(x, self.scale, self.maxq).to(x_dtype)
        return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq).to(x_dtype)

    # Different from `forward`, this method returns quantized integers, scales (and zeros if asymmetric).
    def quantize(self, x):
        if self.sym:
            return sym_quant(x, self.scale, self.maxq)
        else:
            return asym_quant(x, self.scale, self.zero, self.maxq)

    def configure(
        self, bits: int, groupsize: int = -1, sym: bool = False, clip_ratio: float = 1.0
    ) -> None:
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.clip_ratio = clip_ratio
        assert (
            self.clip_ratio <= 1 and self.clip_ratio > 0
        ), "Clip ratio should be in (0, 1]"

    def find_params_per_token_groupwise(self, x) -> None:
        init_shape = x.shape
        reshaped_x = x.reshape(
            -1, x.shape[-2], x.shape[-1] // self.groupsize, self.groupsize
        )

        xmax = torch.amax(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        xmin = torch.amin(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = xmax / self.maxq
            self.scale[tmp] = 1
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        self.scale = self.scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)

    def find_params(self, x) -> None:
        if self.bits == 16:
            return

        dev = x.device
        self.maxq = self.maxq.to(dev)

        init_shape = x.shape

        if self.groupsize > 0:
            # group-wise per-token quantization
            self.find_params_per_token_groupwise(x)
            # utils.cleanup_memory(verbos=False)
            return

        reshaped_x = x.reshape((-1, x.shape[-1]))

        tmp = torch.zeros(reshaped_x.shape[0], device=dev)
        xmin = torch.minimum(reshaped_x.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(reshaped_x.max(1)[0], tmp) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = (xmax / self.maxq).unsqueeze(1).repeat(1, reshaped_x.shape[-1])
            self.scale[tmp] = 1
            self.scale = self.scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

            self.scale = (
                self.scale.unsqueeze(1)
                .repeat(1, reshaped_x.shape[-1])
                .reshape(init_shape)
            )
            self.zero = (
                self.zero.unsqueeze(1)
                .repeat(1, reshaped_x.shape[-1])
                .reshape(init_shape)
            )


class ActQuantWrapper(torch.nn.Module):
    """
    This class is a wrapper for the activation quantization.
    We extract the FP features in the forward pass and quantize the rest using
    the self.quantizer object.
    If a rotation Q is provided, the weight matrix will be rotated,
    a pre-forward hook will be registered to rotate the activation before quantization.
    """

    def __init__(self, module: torch.nn.Linear) -> None:
        super(ActQuantWrapper, self).__init__()
        # assert isinstance(module, torch.nn.Linear)
        self.module = module
        self.weight = module.weight
        self.bias = module.bias
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()
        self.register_buffer("had_K", torch.tensor(0))
        self._buffers["had_K"] = None
        self.K = 1
        self.online_full_had = False
        self.online_partial_had = False
        self.had_dim = 0
        self.fp32_had = False

    def extra_repr(self) -> str:
        str_ = f"Input Quantizer Bits: {self.quantizer.bits}"
        if self.quantizer.bits < 16:
            str_ += (
                f" (Asymmetric Per-Token)"
                if not self.quantizer.sym
                else f" (Symmetric Per-Token)"
            )

        str_ += f"\nOutput Quantizer Bits: {self.out_quantizer.bits}"
        if self.out_quantizer.bits < 16:
            str_ += (
                f" (Asymmetric Per-Token)"
                if not self.out_quantizer.sym
                else f" (Symmetric Per-Token)"
            )

        return str_

    def forward(self, x, R1=None, R2=None, transpose=False):
        x_dtype = x.dtype

        # Rotate, if needed
        if self.online_full_had:
            if self.fp32_had:  # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(
                    x_dtype
                )
            else:  # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)

        elif self.online_partial_had:
            # todo: implement this in QAttention to avoid reshaping!

            if self.fp32_had:
                x = x.float()

            init_shape = x.shape
            if self.K == 1:
                x = (
                    HadamardTransform.apply(
                        x.reshape(
                            -1, init_shape[-1] // self.had_dim, self.had_dim
                        ).transpose(1, 2)
                    )
                    / math.sqrt(init_shape[-1] // self.had_dim)
                ).transpose(1, 2)
            else:
                x = (
                    self.had_K.to(x.dtype)
                    @ x.reshape(-1, init_shape[-1] // self.had_dim, self.had_dim)
                ) / math.sqrt(init_shape[-1] // self.had_dim)

            if self.fp32_had:
                x = x.to(x_dtype)
            x = x.reshape(init_shape)

        if self.quantizer.bits < 16:  # Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()
        
        # Check if we have integer weights and scales available for quantized forward pass
        # if hasattr(self.module, 'int_weight') and hasattr(self.module, 'scale'):
        #     # Use integer weights and scales for dequantization on-the-fly
        #     weight = self._dequantize_weight()
            
        #     # Apply rotations to the dequantized weight if needed
        #     if R1 is not None:
        #         weight = self._apply_rotations(weight, R1, R2, transpose, x_dtype)
            
        #     # Perform linear operation with dequantized weight
        #     x = torch.nn.functional.linear(x, weight, self.module.bias).to(x_dtype)
        # else:
        if R1 is not None:
            x = self.module(x, R1, R2, transpose).to(x_dtype)
        else:
            x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16:  # Quantize the output, if needed
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x
    
    def _dequantize_weight(self):
        """Dequantize integer weights using scales."""
        int_weight = self.module.int_weight
        scale = self.module.scale
        
        # Handle different scaling patterns
        if scale.shape == int_weight.shape:
            # Element-wise scaling
            weight = int_weight * scale
        elif len(scale.shape) == 1 and scale.shape[0] == int_weight.shape[0]:
            # Per-channel scaling (scale per output channel)
            weight = int_weight * scale.unsqueeze(1)
        elif len(scale.shape) == 2 and scale.shape[0] == int_weight.shape[0] and scale.shape[1] == 1:
            # Per-channel scaling with shape [out_channels, 1]
            weight = int_weight * scale
        else:
            # Try broadcasting
            weight = int_weight * scale
            
        return weight
    
    def _apply_rotations(self, weight, R1, R2, transpose, x_dtype):
        """Apply rotation matrices to the weight."""
        if R1 is not None:
            dtype = weight.dtype
            if not transpose:
                weight = (weight.to(torch.float64) @ R1.to(torch.float64)).to(dtype)
            else:
                weight = (R1.T.to(torch.float64) @ weight.to(torch.float64)).to(dtype)
            
            if R2 is not None:
                # Each head dim = 128 for Llama model
                had_dim = R2.shape[0]
                dtype = weight.dtype
                if transpose:
                    W_ = weight
                    init_shape = W_.shape
                    temp = W_.reshape(-1, init_shape[-1] // had_dim, had_dim)
                    temp = temp.to(torch.float64) @ R2.to(torch.float64)
                    weight = temp.reshape(init_shape)
                else:
                    W_ = weight.t()
                    transposed_shape = W_.shape
                    temp = W_.reshape(-1, transposed_shape[-1] // had_dim, had_dim)
                    temp = temp.to(torch.float64) @ R2.to(torch.float64)
                    weight = temp.reshape(transposed_shape).t()
            weight = weight.to(x_dtype)
        
        return weight


class WeightQuantizer(torch.nn.Module):
    """From GPTQ Repo"""

    def __init__(self, shape: int = 1) -> None:
        super(WeightQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits,
        perchannel: bool = False,
        sym: bool = True,
        mse: bool = False,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = 0.8,
        weight_groupsize: int = -1,
    ) -> None:
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.weight_groupsize = weight_groupsize
        if sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def find_params_weight_groupwise(self, x) -> None:
        init_shape = x.shape
        x = x.reshape(
            x.shape[-2], x.shape[-1] // self.weight_groupsize, self.weight_groupsize
        )

        xmax = torch.amax(x, dim=-1, keepdim=True)
        xmin = torch.amin(x, dim=-1, keepdim=True)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        self.scale = self.scale.repeat(1, 1, self.weight_groupsize)
        self.zero = self.zero.repeat(1, 1, self.weight_groupsize)

        if self.mse:
            best = torch.full(
                [x.shape[0], x.shape[1]], float("inf"), device=x.device
            ).type_as(x)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    scale1 = scale1.repeat(1, 1, self.weight_groupsize)
                    zero1 = zero1.repeat(1, 1, self.weight_groupsize)
                    q = sym_quant_dequant(x, scale1, self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    scale1 = scale1.repeat(1, 1, self.weight_groupsize)
                    zero1 = zero1.repeat(1, 1, self.weight_groupsize)
                    q = asym_quant_dequant(x, scale1, zero1, self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, -1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]

        self.scale = self.scale.reshape(init_shape)
        self.zero = self.zero.reshape(init_shape)

    def find_params(self, x) -> None:
        if self.bits == 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape

        if self.weight_groupsize > 0:
            # group-wise per-token quantization
            self.find_params_weight_groupwise(x)
            # utils.cleanup_memory(verbos=False)
            return
        elif self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        if self.mse:
            best = torch.full([x.shape[0]], float("inf"), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(
                        x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq
                    )

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
        if not self.perchannel:
            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        return

    # TODO: This should be better refactored into `forward`, which applies quantize and dequantize. A new method `quantize` should be added (if needed) to return the quantized integers and scales, like in ActQuantizer.
    def quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                return STEQuantize.apply(x, self.scale, self.maxq).to(x_dtype)
            return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq).to(
                x_dtype
            )
        return x

    # Return int value and scale in addtional to fake quantized weight
    def fake_quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            scale = self.scale.to(x.device)
            q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
            return (scale * q).to(x_dtype), q, scale
        else:
            return None, None, None

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)


class TernaryWeightQuantizer(torch.nn.Module):
    """
    Ternary weight quantizer that supports per-tensor, per-channel, and per-group quantization
    Final weight values are -1, 0, 1
    """

    def __init__(self) -> None:
        super(TernaryWeightQuantizer, self).__init__()
        self.bits = 2  # Ternary quantization
        self.register_buffer("scale", torch.zeros(1))
        self.register_buffer("zero", torch.zeros(1))

    def configure(
        self,
        bits: int = 2,
        perchannel: bool = False,
        weight_groupsize: int = -1,
        mse: bool = False,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = 0.8,
    ) -> None:
        self.bits = bits
        self.perchannel = perchannel
        self.weight_groupsize = weight_groupsize
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink

    def find_params_weight_groupwise(self, x) -> None:
        """Group-wise ternary quantization parameter computation"""
        init_shape = x.shape
        x = x.reshape(
            x.shape[-2], x.shape[-1] // self.weight_groupsize, self.weight_groupsize
        )

        # Compute scale as 1 / abs().mean() per group
        abs_mean = x.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        self.scale = 1.0 / abs_mean

        # Repeat scale to match original tensor shape
        self.scale = self.scale.repeat(1, 1, self.weight_groupsize).contiguous()
        self.scale = self.scale.reshape(init_shape)

    def _apply_mse_clipping_perchannel(self, x, x_flat, shape):
        """Apply MSE-based weight clipping for per-channel ternary quantization"""
        dev = x.device
        C = x_flat.shape[0]
        
        # Symmetric bound per channel (mean absolute value)
        # b = x_flat.abs().mean(dim=1)  # [C]
        b = x_flat.abs().max(dim=1)[0]  # [C]
        
        # Initialize best error tracking
        best_err = torch.full([C], float("inf"), device=dev)
        best_scale = b.clone()
        
        # Grid search for optimal scale (include p=1.0 case)
        M = int(self.maxshrink * self.grid)
        for i in range(M + 1):
            p = 1.0 - i / self.grid
            alpha = (p * b).clamp(min=1e-8)  # [C]
            
            # Quantize: q_int = round(x/alpha) clamped to [-1,1]
            alpha_exp = alpha.unsqueeze(1)  # [C,1]
            q_int = torch.clamp((x_flat / alpha_exp).round(), -1, 1)
            q = q_int * alpha_exp  # [C,N]
            
            # Compute quantization error
            err = torch.sum((q - x_flat).abs().pow(self.norm), dim=1)  # [C]
            
            # Update best parameters
            # tmp = err < best
            # if torch.any(tmp):
            #     # print(f"Found better scale: {scale_clipped[tmp]}")
            #     # print(f"Error: {err[tmp]}")
            #     # print(f"p: {p}")
            #     best[tmp] = err[tmp]
            #     self.scale[tmp] = scale_clipped[tmp]
            
            mask = err < best_err
            best_err[mask] = err[mask]
            best_scale[mask] = alpha[mask]
        
        # Store the best scales
        # Convert to 1/scale format to match the rest of the quantizer
        self.scale.data = 1.0 / best_scale.clamp(min=1e-8)

    def find_params(self, x) -> None:
        """
        Compute per-channel scale by minimizing MSE between x and its ternary quantization.
        """
        if self.bits == 16:
            return
        dev = x.device
        shape = x.shape

        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)
        
        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)
        
        xmax = torch.maximum(torch.abs(xmin), xmax)
        tmp = xmin < 0
        if torch.any(tmp):
            xmin[tmp] = -xmax[tmp]

        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1

        self.scale = xmax
        self.zero = xmin

        if self.mse:
            best = torch.full([x.shape[0]], float("inf"), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                scale1 = xmax1
                zero1 = xmin1

                q = (x > scale1.unsqueeze(1) / 2).float() * scale1.unsqueeze(1) + (x < zero1.unsqueeze(1) / 2).float() * zero1.unsqueeze(1)
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best

                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    # print(f"Found better scale: {scale1[tmp]}")
                    # print(f"Error: {err[tmp]}")
                    # print(f"p: {p}")
                    # print("-" * 20)
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]

                torch.cuda.empty_cache()
        
        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        
    def quantize(self, x):
        """
        Apply ternary quantization using learned scales.
        """
        q = TernarySTEQuantize.apply(x, self.scale, self.zero)
        return q

    def fake_quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            scale = self.scale.to(x.device)
            zero = self.zero.to(x.device)
            
            # Reshape for broadcasting
            shape = [-1] + [1] * (x.dim() - 1)
            s = scale.view(shape)
            z = zero.view(shape)

            t_s = (scale / 2).view(shape)
            t_z = (zero / 2).view(shape)
            
            # Create ternary quantized values (same logic as TernarySTEQuantize)
            pos = (x > t_s).float()
            neg = (x < t_z).float()
            q_fake = pos * s + neg * z
            
            # Create integer quantized values (-1, 0, 1)
            q_int = pos * 1.0 + neg * (-1.0)  # 0 where neither pos nor neg
            
            return q_fake.to(x_dtype), q_int, scale
        else:
            return None, None, None

    def enabled(self):
        return True

    def ready(self):
        return torch.all(self.scale != 0)


class TernarySTEQuantize(torch.autograd.Function):
    """Straight-through estimator for ternary quantization"""
    
    @staticmethod
    def forward(ctx, x, scale, zero):
        scale = scale.to(x.device)
        zero = zero.to(x.device)
        
        # Reshape for broadcasting
        shape = [-1] + [1] * (x.dim() - 1)
        s = scale.view(shape)
        z = zero.view(shape)

        t_s = (scale / 2).view(shape)
        t_z = (zero / 2).view(shape)

        total_elements = x.numel()
        max_elements_per_chunk = 67108864
        
        if total_elements > max_elements_per_chunk:
            print("Using chunking for ternary quantization")
            outputs = []
            chunk_sz = max(1, max_elements_per_chunk // x.shape[0])
            for i in range(0, x.shape[0], chunk_sz):
                xc = x[i:i + chunk_sz]
                pos = (xc > t_s).float()
                neg = (xc < t_z).float()
                q_chunk = pos * s + neg * z
                outputs.append(q_chunk)
                del pos, neg
                torch.cuda.empty_cache()
            q = torch.cat(outputs, dim=0)
            del outputs
        else:
            pos = (x > t_s).float()
            neg = (x < t_z).float()
            q = pos * s + neg * z

        return q

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


def add_actquant(
    module: ActQuantWrapper,
    name: str = "",
    layers=[
        torch.nn.Linear,
        QuantizeLinear,
        ActQuantWrapper,
        transformers.models.falcon.modeling_falcon.FalconLinear,
    ],
) -> None:
    if isinstance(module, ActQuantWrapper):
        return
    for attr in dir(module):
        tmp = getattr(module, attr)
        if type(tmp) in layers:
            setattr(module, attr, ActQuantWrapper(tmp))
        if type(tmp) is torch.nn.Sequential:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.Sequential(*replaced))
        if type(tmp) is torch.nn.ModuleList:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.ModuleList(replaced))
    for name1, child in module.named_children():
        add_actquant(child, name + "." + name1 if name != "" else name1, layers)


def find_qlayers(
    module,
    layers=[torch.nn.Linear, ActQuantWrapper, QuantizeLinear],
    name: str = "",
):
    # fix for llama embedding layer
    if type(module) in [torch.nn.Embedding] and type(module) in layers:
        return {"embed_tokens": module}
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(
            find_qlayers(
                child, layers=layers, name=name + "." + name1 if name != "" else name1
            )
        )
    return res


def enable_quantized_forward_pass(model):
    """
    Enable quantized forward pass for all linear layers in the model that have 
    int_weight and scale buffers. This modifies the forward method of linear layers
    to use integer weights and scales instead of fake quantized weights.
    """
    
    @torch.no_grad()
    def assert_ternary_int_weights(model, *, sample_k: int = 4096):
        """
        One-time validation: ensure all quantized Linear `int_weight` buffers are ternary {-1,0,1}.

        We sample up to `sample_k` elements per layer for speed; set `sample_k <= 0`
        to check all elements (can be expensive).
        """
        bad = []
        for name, module in model.named_modules():
            if not (isinstance(module, torch.nn.Linear) and hasattr(module, "int_weight")):
                continue

            iw = module.int_weight
            flat = iw.reshape(-1)
            if flat.numel() == 0:
                continue

            if sample_k and sample_k > 0 and flat.numel() > sample_k:
                idx = torch.randint(0, flat.numel(), (sample_k,), device=flat.device)
                vals = flat[idx]
            else:
                vals = flat

            ok = ((vals == -1) | (vals == 0) | (vals == 1)).all().item()
            if not ok:
                # Collect a small set of observed values to help debugging.
                try:
                    uniq = torch.unique(vals).detach().cpu().tolist()
                except Exception:
                    uniq = ["<failed to compute unique>"]
                bad.append((name, uniq[:32], str(iw.dtype), tuple(iw.shape)))

        if bad:
            preview = "\n".join(
                [f"- {n}: dtype={dt}, shape={shp}, sample_unique={u}" for (n, u, dt, shp) in bad[:10]]
            )
            raise RuntimeError(
                "Non-ternary `int_weight` detected in quantized Linear layers.\n"
                "Expected values in {-1,0,1}. Examples:\n"
                f"{preview}\n"
                f"(total offending layers: {len(bad)})"
            )

    def quantized_linear_forward(self, input):
        """Modified forward method for nn.Linear that uses int_weight and scale if available."""
        if hasattr(self, 'int_weight') and hasattr(self, 'scale'):
            # Dequantize weights using int_weight and scale
            weight = dequantize_weights(self.int_weight, self.scale)
            # Ensure dtype/device match the activation tensor.
            weight = weight.to(device=input.device, dtype=input.dtype)
            bias = self.bias
            if bias is not None:
                bias = bias.to(device=input.device, dtype=input.dtype)
            return torch.nn.functional.linear(input, weight, bias)

        # Fallback to original forward pass if buffers are missing (shouldn't happen
        # for patched modules, but keeps behavior safe).
        return torch.nn.functional.linear(input, self.weight, self.bias)
    
    assert_ternary_int_weights(model, sample_k=0)

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and hasattr(module, 'int_weight') and hasattr(module, 'scale'):
            # Replace the forward method
            module.forward = quantized_linear_forward.__get__(module, torch.nn.Linear)
            print(f"Enabled quantized forward for {name}")


def enable_packed_ternary_forward_pass(
    model,
    *,
    beta_dtype: torch.dtype = torch.bfloat16,
    drop_dense_weight: bool = True,
    delete_int_weight_scale: bool = True,
    verbose: bool = True,
):
    """
    Reduce VRAM footprint of ternary-quantized SpinQuant models by:
    - compressing `scale` to per-channel vector (beta)
    - packing ternary `int_weight` to 2-bit `packed_weight`
    - optionally dropping the dense `weight` parameter (and wrapper pointers)
    - patching Linear.forward to unpack+scale on the fly

    Intended for evaluation/inference (saves memory; increases compute).
    """

    def _compact_scale(scale: torch.Tensor, *, out_features: int, in_features: int) -> torch.Tensor:
        # Common GPTQ storage: [out,in] with constant rows; also accept [out,1] or [out]
        if scale.dim() == 2:
            if scale.shape[0] == out_features and scale.shape[1] == in_features:
                return scale[:, 0]
            if scale.shape[0] == out_features and scale.shape[1] == 1:
                return scale.squeeze(1)
            # Fall back: try first column if it matches out_features
            if scale.shape[0] == out_features:
                return scale[:, 0]
        if scale.dim() == 1 and scale.numel() == out_features:
            return scale
        raise ValueError(f"Unexpected scale shape {tuple(scale.shape)} for Linear[{out_features},{in_features}]")

    def _remove_buffer(module, name: str):
        if hasattr(module, "_buffers") and name in module._buffers:
            module._buffers.pop(name, None)
        if hasattr(module, name):
            try:
                delattr(module, name)
            except Exception:
                pass

    def packed_ternary_linear_forward(self, input, *args, **kwargs):
        # Unpack to activation dtype, slice to exact out_features, and apply per-channel beta.
        wq = unpack_ternary_weights(self.packed_weight, dtype=input.dtype)[: self.out_features]
        beta = self.beta.to(device=input.device, dtype=input.dtype).reshape(-1, 1)
        w = wq * beta
        bias = self.bias
        if bias is not None:
            bias = bias.to(device=input.device, dtype=input.dtype)
        return torch.nn.functional.linear(input, w, bias)

    converted = 0
    skipped = 0

    for name, module in model.named_modules():
        if not (isinstance(module, torch.nn.Linear) and hasattr(module, "int_weight") and hasattr(module, "scale")):
            continue

        try:
            iw = module.int_weight
            sc = module.scale

            # Validate ternary values (cheap check on a sample if huge).
            flat = iw.reshape(-1)
            if flat.numel() > 0:
                sample = flat
                if flat.numel() > 4096:
                    idx = torch.randint(0, flat.numel(), (4096,), device=flat.device)
                    sample = flat[idx]
                if not (((sample == -1) | (sample == 0) | (sample == 1)).all().item()):
                    raise ValueError("int_weight is not ternary {-1,0,1}")

            beta = _compact_scale(sc, out_features=module.out_features, in_features=module.in_features)

            # Pack int weights
            iw_i8 = iw.to(torch.int8)
            packed = pack_ternary_weights(iw_i8)

            module.register_buffer("packed_weight", packed)
            module.register_buffer("beta", beta.to(dtype=beta_dtype))

            if delete_int_weight_scale:
                _remove_buffer(module, "int_weight")
                _remove_buffer(module, "scale")

            # Patch forward
            module.forward = packed_ternary_linear_forward.__get__(module, torch.nn.Linear)

            # Drop dense weight parameter (and free wrapper pointers later)
            if drop_dense_weight:
                if hasattr(module, "_parameters") and "weight" in module._parameters:
                    module.register_parameter("weight", None)
                # Bias is typically None for LLaMA; keep it if present.

            converted += 1
            if verbose:
                print(f"Enabled packed ternary forward for {name}")
        except Exception as e:
            skipped += 1
            if verbose:
                print(f"Skipping {name} (packed ternary enable failed): {e}")

    # Important: ActQuantWrapper keeps strong refs to the original Linear weight/bias.
    # If we dropped Linear.weight, clear wrapper pointers so the old Parameter storage can be freed.
    if drop_dense_weight:
        for name, module in model.named_modules():
            if isinstance(module, ActQuantWrapper):
                inner = getattr(module, "module", None)
                if isinstance(inner, torch.nn.Linear) and hasattr(inner, "packed_weight"):
                    module.weight = None
                    module.bias = inner.bias

    if verbose:
        print(f"Packed ternary forward enabled for {converted} linears; skipped {skipped}.")


def dequantize_weights(int_weight, scale):
    """
    Dequantize integer weights using scales.
    
    Args:
        int_weight: Integer weights tensor
        scale: Scale tensor for dequantization
        
    Returns:
        Dequantized weight tensor
    """

    # Handle different scaling patterns
    if scale.shape == int_weight.shape:
        # Element-wise scaling
        weight = int_weight * scale
    elif len(scale.shape) == 1 and scale.shape[0] == int_weight.shape[0]:
        # Per-channel scaling (scale per output channel)
        weight = int_weight * scale.unsqueeze(1)
    elif len(scale.shape) == 2 and scale.shape[0] == int_weight.shape[0] and scale.shape[1] == 1:
        # Per-channel scaling with shape [out_channels, 1]
        weight = int_weight * scale
    else:
        # Try broadcasting
        weight = int_weight * scale
        
    return weight


def disable_quantized_forward_pass(model):
    """
    Disable quantized forward pass and restore original forward methods.
    """
    def original_linear_forward(self, input):
        """Restore original nn.Linear forward method."""
        return torch.nn.functional.linear(input, self.weight, self.bias)
    
    # Restore original forward for all linear layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = original_linear_forward.__get__(module, torch.nn.Linear)


def verify_quantized_weights(model, verbose=True):
    """
    Verify that quantized weights can be reconstructed correctly from int_weight and scale.
    
    Args:
        model: The quantized model
        verbose: Whether to print detailed information
        
    Returns:
        Dictionary with verification results
    """
    results = {}
    
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, ActQuantWrapper)) and hasattr(module, 'int_weight') and hasattr(module, 'scale'):
            # Get the reference module for comparison
            ref_module = module.module if isinstance(module, ActQuantWrapper) else module
            
            # Reconstruct weight from int_weight and scale
            reconstructed_weight = dequantize_weights(module.int_weight, module.scale)
            
            # Compare with stored fake quantized weight
            original_weight = ref_module.weight.data
            
            # Calculate reconstruction error
            diff = torch.abs(original_weight - reconstructed_weight)
            max_error = diff.max().item()
            mean_error = diff.mean().item()
            
            results[name] = {
                'max_error': max_error,
                'mean_error': mean_error,
                'perfect_reconstruction': max_error < 1e-6
            }
            
            if verbose:
                status = "✓ Perfect" if max_error < 1e-6 else "⚠ Error" if max_error > 1e-3 else "✓ Good"
                print(f"{name}: {status} (max_err: {max_error:.8f}, mean_err: {mean_error:.8f})")
    
    return results
