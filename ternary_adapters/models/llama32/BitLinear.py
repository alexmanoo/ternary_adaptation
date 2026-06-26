from ternary_adapters.utils import factor_matrix_dimension
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...quantization import ternarize, ternarize_qdq, expand_beta_for_computation
import math
from torch.nn.init import normal_
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import wandb

# Number of 2-bit values packed per uint8 item
VALUES_PER_ITEM = 4

def pack_ternary_weights(quantized_weights: torch.Tensor) -> torch.Tensor:
    """
    Packs a tensor of ternary weights (-1, 0, 1) along dim 0 using 2 bits per value
    into a uint8 tensor. Each uint8 stores 4 values.

    Shape convention matches HF BitLinear: if input is [M, N], output is [ceil(M/4), N].
    """
    original_shape = quantized_weights.shape

    # Row dimension after packing
    row_dim = (original_shape[0] + VALUES_PER_ITEM - 1) // VALUES_PER_ITEM

    if len(original_shape) == 1:
        packed_tensor_shape = (row_dim,)
    else:
        packed_tensor_shape = (row_dim, *original_shape[1:])

    # Map {-1,0,1} -> {0,1,2} for packing
    unpacked = (quantized_weights + 1).to(torch.uint8)
    packed = torch.zeros(packed_tensor_shape, device=quantized_weights.device, dtype=torch.uint8)

    # Number of iters to cover first dimension
    it = min(VALUES_PER_ITEM, (original_shape[0] // row_dim) + 1)
    for i in range(it):
        start = i * row_dim
        end = min(start + row_dim, original_shape[0])
        # if end > start:
        packed[: (end - start)] |= (unpacked[start:end] << (2 * i))
    return packed

@torch.compile
def unpack_ternary_weights(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Unpack uint8-packed 2-bit ternary weights back to [-1, 0, 1] along dim 0.
    Returns a tensor of shape [M, ...] where M = packed.shape[0] * 4.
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

def activation_quant_qdq(x, num_bits=None):
    if num_bits is None:
        return x

    Qn = -2 ** (num_bits - 1)
    Qp = 2 ** (num_bits - 1) - 1
    s = Qp / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    result = (x * s).round().clamp(Qn, Qp) / s
    return result

def activation_quant(x, num_bits=None):
    if num_bits is None:
        return x, 1.0

    Qn = -2 ** (num_bits - 1)
    Qp = 2 ** (num_bits - 1) - 1
    s = Qp / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    result = (x * s).round().clamp(Qn, Qp)
    return result.to(torch.int8), s

class BitLinear(nn.Linear):
    def __init__(self,
            *kargs,
            weight_bits=1,
            input_bits=None,
            qdq=False,
            ternary_mode="per_channel",
            ternary_groupsize=-1,
            **kwargs
        ):
        super(BitLinear, self).__init__(*kargs, **kwargs)
        """
        RMSNorm is placed outside BitLinear
        """
        self.weight_bits = weight_bits
        self.input_bits = input_bits
        self.qdq = qdq
        self.ternary_mode = ternary_mode
        self.ternary_groupsize = ternary_groupsize

    def forward(self, input):
        if self.qdq:
            result = self.forward_qdq(input)
        else:
            result = self.forward_no_qdq(input)
        return result

    def forward_qdq(self, input):
        w_quant = ternarize_qdq(self.weight, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
        
        quant_input = input + (activation_quant_qdq(input, self.input_bits) - input).detach()
        quant_weight = self.weight + (w_quant - self.weight).detach()

        out = nn.functional.linear(quant_input, quant_weight)

        return out
    
    def forward_no_qdq(self, input):
        # Here, w_quant is ternary -1, 0, 1
        w_quant, beta = ternarize(self.weight, mode=self.ternary_mode, groupsize=self.ternary_groupsize)

        # Input is quantized to input_bits bits, then dequantized
        quant_input, scale_input = activation_quant(input, self.input_bits)

        # Apply beta scaling to weights before linear operation
        if self.ternary_mode == "per_tensor":
            w_scaled = w_quant / beta
        elif self.ternary_mode == "per_channel":
            # Beta is 1D [out_channels], reshape for broadcasting with weights
            beta_expanded = beta.reshape(-1, 1)
            w_scaled = w_quant / beta_expanded
        elif self.ternary_mode == "per_group":
            # Expand beta to match weight shape
            weight_shape = self.weight.shape
            beta_expanded = expand_beta_for_computation(beta, weight_shape, self.ternary_mode, self.ternary_groupsize)
            w_scaled = w_quant / beta_expanded

        out = nn.functional.linear(quant_input, w_scaled)
        out = out / scale_input

        return out
    

class BitLinearSimple(BitLinear):
    """
    Custom layer for fine-tuning BitNet using PEFT.
    
    The forward pass computes:
    
        output = F.linear(input, (A ⊗ B) ⊙ W)
        
    where W is a frozen ternary weight (of shape [m, n]),
    A and B are full-precision parameters (of shape [p, q] and [r, s] respectively),
    ⊗ denotes the Kronecker product and ⊙ is elementwise multiplication.
    p, q, r, s are the dimensions of A and B, such that p * r = m and q * s = n.
    
    """
    def __init__(self, 
                 *args, 
                 old_weight=None,
                 A=None,
                 B=None,
                 gradual_quant=False,
                 use_rmsnorm=False,
                 w_quant_init=None,
                 scale_init=None,
                 optimized_adapters_init=False,
                 optimization_steps=100,
                 optimization_lr=0.01,
                 layer_name="bitlinearsimple",
                 ternary_mode="per_tensor",
                 ternary_groupsize=-1,
                 spinquant_int_weight=None,
                 spinquant_scale=None,
                 **kwargs):
        """
        Args:
            old_weight: Original pre-trained weight matrix (optional if using SpinQuant weights)
            A: Pre-initialized A adapter matrix (optional)
            B: Pre-initialized B adapter matrix (optional)
            gradual_quant: Whether to use gradual quantization
            use_rmsnorm: Whether to use RMSNorm
            w_quant_init: Pre-initialized quantized weights (optional)
            scale_init: Pre-initialized scale factor (optional)
            optimized_adapters_init: Whether to optimize adapter initialization to minimize quantization error
            optimization_steps: Number of steps to optimize A, B, and beta during initialization
            optimization_lr: Learning rate for initialization optimization
            layer_name: Name of the layer for logging purposes
            ternary_mode: Quantization mode for both weights and adapters ("per_tensor", "per_channel", "per_group")
            ternary_groupsize: Group size for quantization (applies to both weights and adapters)
            spinquant_int_weight: Pre-quantized integer weights from SpinQuant (optional)
            spinquant_scale: Scale factors from SpinQuant (optional)
        """
        super(BitLinearSimple, self).__init__(*args, ternary_mode=ternary_mode, 
                                            ternary_groupsize=ternary_groupsize, **kwargs)
        
        # Save optimization parameters
        self.optimized_adapters_init = optimized_adapters_init
        self.optimization_steps = optimization_steps
        self.optimization_lr = optimization_lr
        self.layer_name = layer_name

        # Handle different initialization modes
        if spinquant_int_weight is not None and spinquant_scale is not None:
            # Initialize from SpinQuant weights
            assert spinquant_int_weight.shape[1] == self.in_features, f"Expected {self.in_features}, got {spinquant_int_weight.shape[1]}"
            assert spinquant_int_weight.shape[0] == self.out_features, f"Expected {self.out_features}, got {spinquant_int_weight.shape[0]}"
            
            # Initialize quantized weights from SpinQuant
            self._init_quantized_weight_from_spinquant(spinquant_int_weight, spinquant_scale)
            
            # Initialize fresh adapters (no optimization since we want fresh A, B)
            self._init_adapters(A, B, old_weight=None)
            
        elif old_weight is not None:
            # Traditional initialization from full-precision weights
            assert old_weight.shape[1] == self.in_features, f"Expected {self.in_features}, got {old_weight.shape[1]}"
            assert old_weight.shape[0] == self.out_features, f"Expected {self.out_features}, got {old_weight.shape[0]}"
            
            # Initialize quantized weights first
            self._init_quantized_weight(old_weight, w_quant_init, scale_init)
            
            # Initialize adapters (with or without optimization)
            self._init_adapters(A, B, old_weight)
        else:
            raise ValueError("Either old_weight or (spinquant_int_weight, spinquant_scale) must be provided")

        # Delete the old weight
        self.register_parameter("weight", None)

        # Train only A and B
        self.A.requires_grad = True
        self.B.requires_grad = True

        self.gradual_quant = gradual_quant
        if self.gradual_quant:
            self.register_buffer("lambda_quant", torch.tensor(0.0))
        self.use_rmsnorm = use_rmsnorm
        if self.use_rmsnorm:
            self.rms_norm = LlamaRMSNorm(self.in_features, eps=1e-6)
            self.rms_norm.weight.requires_grad_(False)

    def forward(self, input):
        if self.use_rmsnorm:
            input = self.rms_norm(input)

        if self.gradual_quant:
            A_qdq = self.A + self.lambda_quant * (ternarize_qdq(self.A, mode=self.ternary_mode, 
                                                                groupsize=self.ternary_groupsize) - self.A).detach()
            B_qdq = self.B + self.lambda_quant * (ternarize_qdq(self.B, mode=self.ternary_mode, 
                                                                groupsize=self.ternary_groupsize) - self.B).detach()
        else:
            A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, 
                                           groupsize=self.ternary_groupsize) - self.A).detach()
            B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, 
                                           groupsize=self.ternary_groupsize) - self.B).detach()

        if self.input_bits is not None:
            quant_input, scale_input = activation_quant(input, self.input_bits)
            input = quant_input

        device = self.w_quant.device
        AB = torch.kron(A_qdq, B_qdq).to(device)
        AB_w = AB * self.w_quant
        
        # Apply beta scaling to weights before linear operation
        if self.ternary_mode == "per_tensor":
            AB_w_scaled = AB_w / self.beta
        elif self.ternary_mode == "per_channel":
            # Beta is 1D [out_channels], reshape for broadcasting with weights
            beta_expanded = self.beta.reshape(-1, 1)
            AB_w_scaled = AB_w / beta_expanded
        elif self.ternary_mode == "per_group":
            # Expand beta to match weight shape
            weight_shape = AB_w.shape
            beta_expanded = expand_beta_for_computation(self.beta, weight_shape, self.ternary_mode, self.ternary_groupsize)
            AB_w_scaled = AB_w / beta_expanded

        out = nn.functional.linear(input, AB_w_scaled)

        if self.input_bits is not None:
            out = out / scale_input

        return out
    
    def _init_adapters(self, A, B, old_weight):
        (p, q), (r, s) = factor_matrix_dimension(self.out_features, self.in_features)
        
        # Determine target dtype - should be bfloat16 for consistency with model
        target_dtype = torch.bfloat16
        
        # Initialize A and B if they are not already initialized
        if A is not None and B is not None:
            assert A.shape == (p, q), f"Expected A of shape {(p, q)}, got {A.shape}"
            assert B.shape == (r, s), f"Expected B of shape {(r, s)}, got {B.shape}"
            
            # Ensure dtype consistency when using pre-initialized adapters
            self.A = nn.Parameter(A.to(dtype=target_dtype))
            self.B = nn.Parameter(B.to(dtype=target_dtype))
            print(f"  Using pre-initialized adapters (A: {self.A.dtype}, B: {self.B.dtype})")
            return

        if self.optimized_adapters_init and old_weight is not None:
            # Only run optimization if we have old_weight to optimize against
            std_a, std_b = 0.025, 0.025
            
            print(f"  Initializing A and B with std=({std_a}, {std_b}) for mode {self.ternary_mode} with dtype {target_dtype}")
            
            # Initialize with explicit bfloat16 dtype
            a_normal = normal_(torch.empty(p, q, dtype=target_dtype), mean=0, std=std_a)
            b_normal = normal_(torch.empty(r, s, dtype=target_dtype), mean=0, std=std_b)
            
            self.A = nn.Parameter(a_normal)
            self.B = nn.Parameter(b_normal)
            
            # Convert beta from buffer to parameter for optimization
            if self.ternary_mode == "per_tensor":
                beta_value = self.beta.item()
                delattr(self, 'beta')  # Remove buffer
                # Initialize beta with bfloat16 dtype
                self.beta = nn.Parameter(torch.tensor([beta_value], dtype=target_dtype))  # Add as parameter
            else:
                # For per-channel and per-group, beta is multi-dimensional
                beta_value = self.beta.clone().to(dtype=target_dtype)
                delattr(self, 'beta')  # Remove buffer
                self.beta = nn.Parameter(beta_value)  # Add as parameter
            
            # Optimize A, B, and beta to minimize quantization error
            self._optimize_adapters(old_weight, self.optimization_steps)
            
            # After optimization, freeze beta as a buffer again with consistent dtype
            beta_value = self.beta.data.clone()
            delattr(self, 'beta')  # Remove parameter
            self.register_buffer('beta', beta_value)  # Add as buffer (preserves dtype)
        else:
            print(f"  Initializing A and B adapters as matrices of 1's for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")
            # Initialize with explicit bfloat16 dtype
            a_normal = torch.ones(p, q, dtype=target_dtype)
            b_normal = torch.ones(r, s, dtype=target_dtype)

            self.A = nn.Parameter(a_normal)
            self.B = nn.Parameter(b_normal)

    def _optimize_adapters(self, old_weight, steps):
        """
        Optimize A, B, and beta matrices to minimize quantization error between
        old_weight and (A⊗B)⊙W_quant / beta.
        
        Args:
            old_weight: The original full-precision weight matrix
            steps: Number of optimization steps
        """
        print(f"Optimizing adapter initialization (A, B, and beta) for {steps} steps with learning rate {self.optimization_lr}...")
        
        # Initialize wandb logging if available
        use_wandb = wandb.run is not None
        if use_wandb:
            print(f"  Logging optimization progress to wandb for layer: {self.layer_name}")
        
        # Create temporary optimizer for A, B, and beta
        optimizer = torch.optim.Adam([self.A, self.B, self.beta], lr=self.optimization_lr)
        
        # Target weights are the original weights
        target = old_weight.detach()
        
        # Initial loss calculation
        with torch.no_grad():
            A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, 
                                           groupsize=self.ternary_groupsize) - self.A).detach()
            B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, 
                                           groupsize=self.ternary_groupsize) - self.B).detach()
            AB = torch.kron(A_qdq, B_qdq)
            
            if self.ternary_mode == "per_tensor":
                initial_approx = (AB * self.w_quant) / self.beta
            elif self.ternary_mode == "per_channel":
                beta_expanded = self.beta.reshape(-1, 1)
                initial_approx = (AB * self.w_quant) / beta_expanded
            elif self.ternary_mode == "per_group":
                weight_shape = (AB * self.w_quant).shape
                beta_expanded = expand_beta_for_computation(self.beta, weight_shape, self.ternary_mode, self.ternary_groupsize)
                initial_approx = (AB * self.w_quant) / beta_expanded
                
            initial_loss = F.mse_loss(initial_approx, target).item()
            print(f"  Initial loss: {initial_loss:.6f}")
        
        # Log initial state
        if use_wandb:
            wandb.log({
                f"optimization/{self.layer_name}/initial_loss": initial_loss,
                f"optimization/{self.layer_name}/initial_beta_mean": self.beta.mean().item() if self.beta.numel() > 1 else self.beta.item(),
                f"optimization/{self.layer_name}/learning_rate": self.optimization_lr,
                f"optimization/{self.layer_name}/total_steps": steps,
                # f"optimization/{self.layer_name}/ternary_mode": self.ternary_mode,
            })
        
        # Optimization loop
        best_loss = float('inf')
        best_A = self.A.data.clone()
        best_B = self.B.data.clone()
        best_beta = self.beta.data.clone()
        
        for step in range(steps):
            # Zero gradients
            optimizer.zero_grad()
            
            # Compute current approximation
            A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, 
                                           groupsize=self.ternary_groupsize) - self.A).detach()
            B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, 
                                           groupsize=self.ternary_groupsize) - self.B).detach()
            AB = torch.kron(A_qdq, B_qdq)
            
            if self.ternary_mode == "per_tensor":
                approx = (AB * self.w_quant) / self.beta
            elif self.ternary_mode == "per_channel":
                beta_expanded = self.beta.reshape(-1, 1)
                approx = (AB * self.w_quant) / beta_expanded
            elif self.ternary_mode == "per_group":
                weight_shape = (AB * self.w_quant).shape
                beta_expanded = expand_beta_for_computation(self.beta, weight_shape, self.ternary_mode, self.ternary_groupsize)
                approx = (AB * self.w_quant) / beta_expanded
            
            # Compute loss: MSE between approximation and target
            loss = F.mse_loss(approx, target)
            current_loss = loss.item()
            current_beta_mean = self.beta.mean().item() if self.beta.numel() > 1 else self.beta.item()
            
            # Track best result
            if current_loss < best_loss:
                best_loss = current_loss
                best_A = self.A.data.clone()
                best_B = self.B.data.clone()
                best_beta = self.beta.data.clone()
            
            # Log to wandb
            if use_wandb:
                wandb.log({
                    f"optimization/{self.layer_name}/loss": current_loss,
                    f"optimization/{self.layer_name}/beta_mean": current_beta_mean,
                    f"optimization/{self.layer_name}/best_loss": best_loss,
                })
            
            # Print progress occasionally
            if (step + 1) % 20 == 0 or step == 0:
                print(f"  Step {step+1}/{steps}, Loss: {current_loss:.6f}, Beta mean: {current_beta_mean:.6f}, Best: {best_loss:.6f}")
            
            # Backward and optimize
            loss.backward()
            
            # Make sure beta stays positive
            with torch.no_grad():
                self.beta.data.clamp_(min=1e-5)
                
            optimizer.step()
        
        # Use the best found parameters
        self.A.data = best_A
        self.B.data = best_B
        self.beta.data = best_beta
        
        # Final error report
        with torch.no_grad():
            A_qdq = ternarize_qdq(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
            B_qdq = ternarize_qdq(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
            AB = torch.kron(A_qdq, B_qdq)
            
            if self.ternary_mode == "per_tensor":
                approx = (AB * self.w_quant) / self.beta
            elif self.ternary_mode == "per_channel":
                beta_expanded = self.beta.reshape(-1, 1)
                approx = (AB * self.w_quant) / beta_expanded
            elif self.ternary_mode == "per_group":
                weight_shape = (AB * self.w_quant).shape
                beta_expanded = expand_beta_for_computation(self.beta, weight_shape, self.ternary_mode, self.ternary_groupsize)
                approx = (AB * self.w_quant) / beta_expanded
                
            final_loss = F.mse_loss(approx, target).item()
        
        # Log final results
        if use_wandb:
            improvement_ratio = (initial_loss - final_loss) / initial_loss if initial_loss > 0 else 0
            wandb.log({
                f"optimization/{self.layer_name}/final_loss": final_loss,
                f"optimization/{self.layer_name}/final_beta_mean": self.beta.mean().item() if self.beta.numel() > 1 else self.beta.item(),
                f"optimization/{self.layer_name}/improvement_ratio": improvement_ratio,
            })
        
        print(f"Adapter optimization complete. Final MSE: {final_loss:.6f}, Optimized Beta mean: {self.beta.mean().item() if self.beta.numel() > 1 else self.beta.item():.6f}")
        if use_wandb:
            print(f"  Improvement: {improvement_ratio*100:.2f}% reduction in MSE loss")

    def _init_quantized_weight(self, old_weight, w_quant_init, scale_init):
        if w_quant_init is None and scale_init is None:
            w_quant_init, scale_init = ternarize(old_weight, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
        self.register_buffer("w_quant", w_quant_init)
        self.register_buffer("beta", scale_init)
    
    def _init_quantized_weight_from_spinquant(self, int_weight, scale):
        """
        Initialize quantized weights from SpinQuant's int_weight and scale buffers.
        
        Args:
            int_weight: Integer weights from SpinQuant (should be ternary values, typically float32)
            scale: Scale factors from SpinQuant (typically float32)
        """
        # Determine target dtype for model consistency
        target_dtype = torch.bfloat16
        
        print(f"SpinQuant buffers loaded with dtypes: int_weight={int_weight.dtype}, scale={scale.dtype}")
        
        # Convert to target dtype for model consistency (SpinQuant saves as float32)
        int_weight_converted = int_weight.to(dtype=target_dtype)
        scale_converted = scale.to(dtype=target_dtype)
        
        print(f"Converting SpinQuant buffers to {target_dtype} for model consistency")
        
        # Validate that weights are ternary (-1, 0, 1) - check on original tensor to avoid float precision issues
        unique_values = torch.unique(int_weight)
        expected_ternary = torch.tensor([-1, 0, 1], device=int_weight.device, dtype=int_weight.dtype)
        
        # Check if all unique values are in the ternary set
        is_ternary = all(val in expected_ternary for val in unique_values)
        if not is_ternary:
            print(f"Warning: int_weight contains non-ternary values: {unique_values}")
            print("Expected ternary values: {-1, 0, 1}")
            raise ValueError("SpinQuant weights are not ternary as expected!")
        else:
            print(f"✓ Validated ternary weights with values: {unique_values}")
        
        # Handle SpinQuant scale format
        if self.ternary_mode == "per_channel":
            expected_scale_shape = (self.out_features,)
            if scale_converted.shape != expected_scale_shape:
                print(f"Warning: Scale shape {scale_converted.shape} doesn't match expected per-channel shape {expected_scale_shape}")
                if len(scale_converted.shape) == 2:
                    # SpinQuant stores scales as [out_channels, in_channels] where each row has the same value
                    # Extract the first column (or any column since they're all the same)
                    if scale_converted.shape[0] == self.out_features:
                        scale_converted = scale_converted[:, 0]  # Take first column
                        print(f"Extracted per-channel scales from 2D matrix: {scale_converted.shape}")
                    elif scale_converted.shape[1] == 1:
                        # Convert [out_channels, 1] to [out_channels]
                        scale_converted = scale_converted.squeeze(1)
                        print(f"Reshaped scale from 2D to 1D: {scale_converted.shape}")
                    else:
                        raise ValueError(f"Cannot convert scale shape {scale_converted.shape} to per-channel format for {self.out_features} output channels")
        
        print(f"Initializing BitLinearSimple with SpinQuant weights:")
        print(f"  int_weight shape: {int_weight_converted.shape}, dtype: {int_weight_converted.dtype}")
        print(f"  scale shape: {scale_converted.shape}, dtype: {scale_converted.dtype}")
        print(f"  ternary_mode: {self.ternary_mode}")
        
        beta_inverted = 1.0 / scale_converted.clamp(min=1e-8)  # Clamp to avoid division by zero
        print(f"  Inverted SpinQuant scales to beta format (original scale mean: {scale_converted.mean().item():.6f}, beta mean: {beta_inverted.mean().item():.6f})")
        
        # Register the quantized weights and inverted scale as buffers with consistent dtype
        self.register_buffer("w_quant", int_weight_converted)
        self.register_buffer("beta", beta_inverted)


class BitLinearSQ(BitLinear):
    def __init__(self, 
                 *args, 
                 old_weight=None,
                 A=None,
                 B=None,
                 optimized_adapters_init=False,
                 balanced_adapters_init=False,
                 normalized_adapters_init=False,
                 optimization_steps=100,
                 optimization_lr=0.01,
                 layer_name="bitlinearsq",
                 ternary_mode="per_channel",
                 ternary_groupsize=-1,
                 spinquant_int_weight=None,
                 spinquant_scale=None,
                 bit_inference=False,
                 **kwargs):
        super(BitLinearSQ, self).__init__(*args, ternary_mode=ternary_mode, 
                                          ternary_groupsize=ternary_groupsize, **kwargs)

        self.ternary_mode = ternary_mode
        self.ternary_groupsize = ternary_groupsize
        self.bit_inference = bit_inference
        self.optimized_adapters_init = optimized_adapters_init
        self.balanced_adapters_init = balanced_adapters_init
        self.normalized_adapters_init = normalized_adapters_init
        self.optimization_steps = optimization_steps
        self.optimization_lr = optimization_lr

        # Remove dense weight parameter to save storage
        self.register_parameter("weight", None)

        # Validate and pack SpinQuant ternary weights (-1, 0, 1)
        if spinquant_int_weight is None or spinquant_scale is None:
            raise ValueError("BitLinearSQ requires spinquant_int_weight and spinquant_scale")
        assert spinquant_int_weight.shape[0] == self.out_features, \
            f"Expected out_features={self.out_features}, got {spinquant_int_weight.shape[0]}"
        assert spinquant_int_weight.shape[1] == self.in_features, \
            f"Expected in_features={self.in_features}, got {spinquant_int_weight.shape[1]}"

        # Validate ternary values on original dtype to avoid round issues
        unique_vals = torch.unique(spinquant_int_weight)
        if not all(v.item() in (-1, 0, 1) for v in unique_vals):
            raise ValueError(f"spinquant_int_weight contains non-ternary values: {unique_vals}")

        # Delay packing: store unpacked ternary weights; we'll pack after adapter init
        self.register_buffer("unpacked_weight", spinquant_int_weight.to(torch.float32))

        # Convert scale to per-channel vector and bfloat16
        beta = spinquant_scale
        if beta.dim() == 2:
            # Expect either [out_features, in_features] with constant rows, or [out_features, 1]
            if beta.shape[0] == self.out_features and beta.shape[1] == self.in_features:
                beta = beta[:, 0]
            elif beta.shape[0] == self.out_features and beta.shape[1] == 1:
                beta = beta.squeeze(1)
            else:
                raise ValueError(f"Unexpected spinquant_scale shape {beta.shape} for per-channel beta")
        elif beta.dim() == 1:
            pass
        else:
            raise ValueError(f"Unexpected spinquant_scale dim {beta.dim()}")

        # Store beta as bfloat16 buffer
        # self.register_buffer("beta", beta.to(torch.bfloat16))
        self.register_buffer("beta", beta.to(torch.float32))

        # Store W_fp for calibration
        # if old_weight is not None:
            # self.register_buffer("fp_weight_ref", old_weight.detach().to(dtype=torch.float32))

        self._init_adapters(optimized_adapters_init, old_weight)

        # Train only A and B
        self.A.requires_grad = True
        self.B.requires_grad = True
        self.beta.requires_grad = False


    def forward(self, input):
        compute_dtype = input.dtype

        A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, 
                                        groupsize=self.ternary_groupsize) - self.A).detach()
        B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, 
                                        groupsize=self.ternary_groupsize) - self.B).detach()

        # AB = torch.kron(
        #     (self.fixed_a_beta.to(compute_dtype).reshape(-1, 1) * A_qdq.to(compute_dtype)), 
        #     (self.fixed_b_beta.to(compute_dtype).reshape(-1, 1) * B_qdq.to(compute_dtype))
        # )

        AB = torch.kron(
            A_qdq.to(compute_dtype), 
            B_qdq.to(compute_dtype)
        )

        w_quant = unpack_ternary_weights(self.packed_weight, dtype=compute_dtype)

        # if self.ternary_mode == "per_channel":
        # Sq weights are always per-channel
        beta_expanded = self.beta.to(compute_dtype).reshape(-1, 1)
        # else:
            # raise ValueError(f"Unsupported ternary mode: {self.ternary_mode}")

        out = nn.functional.linear(input, AB * (w_quant * beta_expanded))
        return out
    

    def _init_adapters(self, optimized_adapters_init=False, old_weight=None):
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
            print(f"  Initializing A and B adapters as matrices of 1's for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")
            a_ones = torch.ones(p, q, dtype=target_dtype, device=device)
            b_ones = torch.ones(r, s, dtype=target_dtype, device=device)

            self.A = nn.Parameter(a_ones, requires_grad=True)
            self.B = nn.Parameter(b_ones, requires_grad=True)

            # print(f"  Initializing A and B adapters as matrices of normal distribution with mean 0 and std 1 for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")
            # a_normal = normal_(torch.empty(p, q, dtype=target_dtype, device=device), mean=0.001, std=0.25)
            # b_normal = normal_(torch.empty(r, s, dtype=target_dtype, device=device), mean=0.001, std=0.25)
            # self.A = nn.Parameter(a_normal, requires_grad=True)
            # self.B = nn.Parameter(b_normal, requires_grad=True)
        
        
        # Optimization: minimize || W_fp - qdq(A)⊗qdq(B) ⊙ (w_t * beta) ||
        if optimized_adapters_init and old_weight is not None:
            print(f"  Optimizing adapters to minimize quantization error for {self.optimization_steps} steps (lr={self.optimization_lr})...")

            # Init A and B with normal distribution (FP32)
            # a_normal = normal_(torch.empty(p, q, dtype=target_dtype, device=device), mean=0, std=0.02)
            # b_normal = normal_(torch.empty(r, s, dtype=target_dtype, device=device), mean=0, std=0.02)
            # self.A = nn.Parameter(a_normal, requires_grad=True)
            # self.B = nn.Parameter(b_normal, requires_grad=True)

            # Report initial ternary counts for A and B (before optimization)
            with torch.no_grad():
                A_tern, _ = ternarize(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
                B_tern, _ = ternarize(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize)
                a_neg = (A_tern == -1).sum().item()
                a_zero = (A_tern == 0).sum().item()
                a_pos = (A_tern == 1).sum().item()
                b_neg = (B_tern == -1).sum().item()
                b_zero = (B_tern == 0).sum().item()
                b_pos = (B_tern == 1).sum().item()
                print(f"    A_tern init counts: -1={a_neg}, 0={a_zero}, 1={a_pos} (total={A_tern.numel()})")
                print(f"    B_tern init counts: -1={b_neg}, 0={b_zero}, 1={b_pos} (total={B_tern.numel()})")

            # Unpack ternary weights and prepare target
            unpacked_weights = self.unpacked_weight.to(device)
            with torch.no_grad():
                target = old_weight.to(device=device, dtype=compute_dtype)

            # Enable beta optimization during adapter init
            self.beta.requires_grad = True
            optimizer = torch.optim.Adam([self.A, self.B, self.beta], lr=self.optimization_lr)

            # Compute initial loss
            with torch.no_grad():
                A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.A).detach()
                B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.B).detach()
                AB = torch.kron(
                    A_qdq.to(compute_dtype), B_qdq.to(compute_dtype)
                )
                if self.ternary_mode == "per_channel":
                    beta_expanded = self.beta.to(device=device, dtype=compute_dtype).reshape(-1, 1)
                else:
                    raise ValueError(f"Unsupported ternary mode: {self.ternary_mode}")
                approx = AB * unpacked_weights * beta_expanded
                initial_loss = F.mse_loss(approx, target).item()
                print(f"    Initial loss: {initial_loss:.6f}")

            best_loss = float('inf')
            best_A = self.A.data.clone()
            best_B = self.B.data.clone()
            best_beta = self.beta.data.clone()

            for step in range(self.optimization_steps):
                optimizer.zero_grad()

                A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.A).detach()
                B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.B).detach()
                AB = torch.kron(
                    A_qdq.to(compute_dtype), B_qdq.to(compute_dtype)
                )
                beta_expanded = self.beta.to(device=device, dtype=compute_dtype).reshape(-1, 1)
                approx = AB * unpacked_weights * beta_expanded
                loss = F.mse_loss(approx, target)
                current_loss = loss.item()

                if current_loss < best_loss:
                    best_loss = current_loss
                    best_A = self.A.data.clone()
                    best_B = self.B.data.clone()
                    best_beta = self.beta.data.clone()

                if (step + 1) % 20 == 0 or step == 0:
                    print(f"    Step {step+1}/{self.optimization_steps}, loss: {current_loss:.6f}, best: {best_loss:.6f}, avg. beta: {self.beta.mean().item():.6f}")

                loss.backward()
                optimizer.step()

            # Restore best found parameters
            self.A.data = best_A
            self.B.data = best_B
            self.beta.data = best_beta
            self.beta.requires_grad = False
            print(f"  Adapter optimization complete. Final loss: {best_loss:.6f}")
            print(f"  Reduction in loss: {(initial_loss - best_loss) / initial_loss * 100:.2f}%")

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

class BitLinearMerged(nn.Linear):
    def __init__(self,
            *kargs,
            weight_bits=1,
            input_bits=None,
            old_weight=None,
            beta=None,
            use_rmsnorm=False,
            ternary_mode="per_tensor",
            ternary_groupsize=-1,
            **kwargs
        ):
        super(BitLinearMerged, self).__init__(*kargs, **kwargs)
        self.register_buffer("w_quant", old_weight)
        self.register_buffer("beta", beta)
        self.ternary_mode = ternary_mode
        self.ternary_groupsize = ternary_groupsize

        self.register_parameter("weight", None)

        self.use_rmsnorm = use_rmsnorm
        if self.use_rmsnorm:
            self.rms_norm = LlamaRMSNorm(self.in_features, eps=1e-6)
            self.rms_norm.weight.requires_grad_(False)


    def forward(self, input):
        if self.use_rmsnorm:
            input = self.rms_norm(input)

        # Compute in the lowest safe precision (match input dtype)
        compute_dtype = input.dtype

        # Cast buffers for compute
        wq = self.w_quant.to(compute_dtype)

        # Apply beta scaling to weights before linear operation
        if self.ternary_mode == "per_tensor":
            w_scaled = wq / self.beta
        elif self.ternary_mode == "per_channel":
            # Beta is 1D [out_channels], reshape for broadcasting with weights
            beta_expanded = self.beta.reshape(-1, 1)
            w_scaled = wq / beta_expanded
        elif self.ternary_mode == "per_group":
            # Expand beta to match weight shape
            weight_shape = wq.shape
            beta_expanded = expand_beta_for_computation(self.beta, weight_shape, self.ternary_mode, self.ternary_groupsize)
            w_scaled = wq / beta_expanded

        out = nn.functional.linear(input, w_scaled)

        return out


class BitLinearFalcon(BitLinear):
    def __init__(
        self,
        *args,
        A=None,
        B=None,
        balanced_adapters_init=False,
        normalized_adapters_init=False,
        layer_name="bitlinearfalcon",
        ternary_mode="per_channel",
        ternary_groupsize=-1,
        packed_weight_init=None,
        scale_init=None,
        **kwargs,
    ):
        super(BitLinearFalcon, self).__init__(*args, ternary_mode=ternary_mode, ternary_groupsize=ternary_groupsize, **kwargs)

        self.layer_name = layer_name

        # Validate and store scale (beta) as bfloat16
        if scale_init is None:
            raise ValueError("BitLinearFalcon requires scale_init (bfloat scale)")
        self.register_buffer("beta", scale_init.to(torch.bfloat16))

        # Initialize unpacked ternary weights
        if packed_weight_init is not None:
            self.register_buffer("unpacked_weight", unpack_ternary_weights(packed_weight_init, dtype=torch.float32))
        else:
            raise ValueError("BitLinearFalcon requires packed_weight_init")

        # Initialize adapters (ones or balanced)
        self._init_adapters(A=A, B=B, balanced=balanced_adapters_init, normalized=normalized_adapters_init)

        # Pack weights for storage and drop unpacked buffer
        with torch.no_grad():
            packed = pack_ternary_weights(self.unpacked_weight.to(torch.float32))
            self.register_buffer("packed_weight", packed)
            delattr(self, "unpacked_weight")

        # Remove dense weight and make only adapters trainable
        self.register_parameter("weight", None)
        self.A.requires_grad = True
        self.B.requires_grad = True

    def forward(self, input):
        compute_dtype = input.dtype

        # Quantize adapters with straight-through ternary proxy
        A_qdq = self.A + (ternarize_qdq(self.A, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.A).detach()
        B_qdq = self.B + (ternarize_qdq(self.B, mode=self.ternary_mode, groupsize=self.ternary_groupsize) - self.B).detach()

        AB = torch.kron(A_qdq.to(compute_dtype), B_qdq.to(compute_dtype))

        # Unpack ternary weights for compute
        w_quant = unpack_ternary_weights(self.packed_weight, dtype=compute_dtype)
        out = nn.functional.linear(input, AB * (w_quant / self.beta))
        return out

    def _init_adapters(self, A, B, balanced=False, normalized=False):
        (p, q), (r, s) = factor_matrix_dimension(self.out_features, self.in_features)

        target_dtype = torch.float32
        compute_dtype = torch.float32
        device = "cuda"

        if A is not None and B is not None:
            assert A.shape == (p, q) and B.shape == (r, s), f"Invalid adapter shapes: A{A.shape}, B{B.shape}, expected {(p, q)} and {(r, s)}"
            self.A = nn.Parameter(A.to(device=device, dtype=target_dtype))
            self.B = nn.Parameter(B.to(device=device, dtype=target_dtype))
            return

        if normalized:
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

        elif balanced:
            print(f"  Initializing A and B adapters with balanced ±1 signs for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")

            def balanced_pm_one(shape, device, dtype):
                numel = shape[0] * shape[1]
                half = numel // 2
                num_pos = numel - half
                num_neg = half
                data = torch.empty(numel, device=device, dtype=dtype)
                data[:num_neg] = -1.0
                data[num_neg:] = 1.0
                perm = torch.randperm(numel, device=device)
                data = data[perm]
                return data.view(*shape)

            a_bal = balanced_pm_one((p, q), device, compute_dtype)
            b_bal = balanced_pm_one((r, s), device, compute_dtype)

            self.A = nn.Parameter(a_bal.to(dtype=target_dtype))
            self.B = nn.Parameter(b_bal.to(dtype=target_dtype))

            # Adjust stored ternary weights so initial effective weights are preserved
            with torch.no_grad():
                work = self.unpacked_weight.to(device=device, dtype=compute_dtype).contiguous()
                w4 = work.view(p, r, q, s)
                A4 = self.A.data.sign().to(compute_dtype).view(p, 1, q, 1)
                B4 = self.B.data.sign().to(compute_dtype).view(1, r, 1, s)
                w4.mul_(A4)
                w4.mul_(B4)
                corrected_w = w4.view(self.out_features, self.in_features).to(self.unpacked_weight.dtype)
                self.register_buffer("unpacked_weight", corrected_w)
        else:
            print(f"  Initializing A and B adapters as matrices of 1's for shape ({p}, {q}) and ({r}, {s}) with dtype {target_dtype}")
            a_ones = torch.ones(p, q, dtype=target_dtype, device=device)
            b_ones = torch.ones(r, s, dtype=target_dtype, device=device)
            self.A = nn.Parameter(a_ones)
            self.B = nn.Parameter(b_ones)
        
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
