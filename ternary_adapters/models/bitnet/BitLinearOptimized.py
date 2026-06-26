from ternary_adapters.utils import factor_matrix_dimension
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...quantization import ternarize, ternarize_qdq
import math
from .causal_lm import BitLinear
from torch.nn.init import normal_

class BitLinearOptimized(BitLinear):
    """
    Custom linear layer for fine-tuning BitNet using PEFT with optimized initialization.
    
    The forward pass computes:
    
        output = F.linear(input, (A ⊗ B) ⊙ W / β, bias)
        
    where W is a frozen ternary weight (of shape [m, n]),
    A and B are full-precision parameters (of shape [p, q] and [r, s] respectively),
    β is an optimized scaling factor,
    ⊗ denotes the Kronecker product and ⊙ is elementwise multiplication.
    p, q, r, s are the dimensions of A and B, such that p * r = m and q * s = n.
    
    This optimized version initializes A, B, and β to minimize the quantization error
    between the original pre-trained weights and the ternary adapter representation.
    
    Mathematical Formulation:
    ------------------------
    The optimization problem solved during initialization can be expressed as:
    
    min_(A,B,β) || W_orig - (Q(A) ⊗ Q(B) ⊙ W_tern)/β ||²_F
    
    where:
    - W_orig ∈ ℝ^(m×n) is the original pre-trained weight matrix
    - W_tern ∈ {-1,0,1}^(m×n) is the ternarized weight matrix
    - Q(·) is the ternarization function that maps real values to {-1,0,1}
    - A ∈ ℝ^(p×q) and B ∈ ℝ^(r×s) are adapter matrices with p·r=m and q·s=n
    - β ∈ ℝ⁺ is a positive scalar scaling factor
    - ||·||²_F denotes the squared Frobenius norm (i.e., MSE loss)
    
    During optimization, we use Adam to find the optimal A, B, and β, keeping
    A and B as full-precision parameters to allow gradient flow through the
    ternarization function using the straight-through estimator technique.
    """
    def __init__(self, 
                 *args, 
                 old_weight,
                 optimization_steps=100,
                 optimization_lr=0.01,
                 **kwargs):
        """
        Args:
            old_weight: Original pre-trained weight matrix
            optimization_steps: Number of steps to optimize A and B during initialization
            optimization_lr: Learning rate for initialization optimization
            *args, **kwargs: Arguments to pass to BitLinear constructor
        """
        super(BitLinearOptimized, self).__init__(*args, **kwargs)
        
        assert old_weight.shape[1] == self.in_features
        assert old_weight.shape[0] == self.out_features

        # Save optimization parameters
        self.optimization_steps = optimization_steps
        self.optimization_lr = optimization_lr

        # Initialize the ternary weights (without fixed beta)
        self._init_quantized_weight(old_weight)
        
        # Initialize A and B and optimize A, B, and beta to minimize quantization error
        self._init_adapters(old_weight)

        # Delete the old weight
        self.register_parameter("weight", None)

        # Train only A and B
        self.A.requires_grad = True
        self.B.requires_grad = True

    def forward(self, input):
        # Ternarize adapters on-the-fly during forward pass
        A_qdq = ternarize_qdq(self.A)
        B_qdq = ternarize_qdq(self.B)

        # Compute Kronecker product of ternarized adapters
        device = self.w_quant.device
        AB = torch.kron(A_qdq, B_qdq).to(device)
        
        # Element-wise multiply with quantized weights and scale
        AB_w = AB * self.w_quant
        AB_w = AB_w / self.beta
        
        # Linear transformation
        out = nn.functional.linear(input, AB_w)

        # Add bias if present
        if not self.bias is None:
            out += self.bias.view(1, -1).expand_as(out)

        return out
    
    def _init_adapters(self, old_weight):
        """Initialize adapter matrices A and B"""
        # Factor matrix dimensions to determine optimal sizes for A and B
        (p, q), (r, s) = factor_matrix_dimension(self.in_features, self.out_features)

        # Initialize with small normal distribution
        a_normal = normal_(torch.empty(p, q), mean=0, std=0.02)
        b_normal = normal_(torch.empty(r, s), mean=0, std=0.02)
        
        # Register as parameters
        self.A = nn.Parameter(a_normal)
        self.B = nn.Parameter(b_normal)
        
        # Also make beta optimizable
        if not hasattr(self, 'beta') or self.beta is None:
            # Initial beta estimate from ternarization
            initial_beta = 1.0 / old_weight.abs().mean().clamp(min=1e-5)
            self.beta = nn.Parameter(torch.tensor([initial_beta]))
        else:
            # If beta is already a buffer, convert to parameter
            beta_value = self.beta.item()
            delattr(self, 'beta')  # Remove buffer
            self.beta = nn.Parameter(torch.tensor([beta_value]))  # Add as parameter
        
        # Optimize A, B, and beta to minimize quantization error
        self._optimize_adapters(old_weight, self.optimization_steps)
        
        # After optimization, freeze beta as a buffer
        beta_value = self.beta.item()
        delattr(self, 'beta')  # Remove parameter
        self.register_buffer('beta', torch.tensor([beta_value]))  # Add as buffer

    def _init_quantized_weight(self, old_weight):
        """Initialize quantized weight (ternary values only, no fixed beta)"""
        # Just get the ternary weights without the beta scaling
        # We'll optimize beta separately
        w_quant = (old_weight * (1.0 / old_weight.abs().mean().clamp(min=1e-5))).round().clamp(-1, 1)
        
        # Register as non-trainable buffer
        self.register_buffer("w_quant", w_quant)
    
    def _optimize_adapters(self, old_weight, steps):
        """
        Optimize A, B, and beta matrices to minimize quantization error between
        old_weight and (A⊗B)⊙W_quant / beta.
        
        Args:
            old_weight: The original full-precision weight matrix
            steps: Number of optimization steps
        """
        print(f"Optimizing adapter initialization (A, B, and beta) for {steps} steps...")
        
        # Create temporary optimizer for A, B, and beta
        optimizer = torch.optim.Adam([self.A, self.B, self.beta], lr=self.optimization_lr)
        
        # Target weights are the original weights
        target = old_weight.detach()
        
        # Optimization loop
        best_loss = float('inf')
        best_A = self.A.data.clone()
        best_B = self.B.data.clone()
        best_beta = self.beta.data.clone()
        
        for step in range(steps):
            # Zero gradients
            optimizer.zero_grad()
            
            # Compute current approximation
            A_qdq = ternarize_qdq(self.A)
            B_qdq = ternarize_qdq(self.B)
            AB = torch.kron(A_qdq, B_qdq)
            approx = (AB * self.w_quant) / self.beta
            
            # Compute loss: MSE between approximation and target
            loss = F.mse_loss(approx, target)
            
            # Track best result
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_A = self.A.data.clone()
                best_B = self.B.data.clone()
                best_beta = self.beta.data.clone()
            
            # Print progress occasionally
            if (step + 1) % 20 == 0 or step == 0:
                print(f"  Step {step+1}/{steps}, Loss: {loss.item():.6f}, Beta: {self.beta.item():.6f}")
            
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
            A_qdq = ternarize_qdq(self.A)
            B_qdq = ternarize_qdq(self.B)
            AB = torch.kron(A_qdq, B_qdq)
            approx = (AB * self.w_quant) / self.beta
            final_loss = F.mse_loss(approx, target).item()
            
        print(f"Adapter optimization complete. Final MSE: {final_loss:.6f}, Optimized Beta: {self.beta.item():.6f}") 