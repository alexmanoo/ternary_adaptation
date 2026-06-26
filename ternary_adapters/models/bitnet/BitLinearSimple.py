from ternary_adapters.utils import factor_matrix_dimension
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...quantization import ternarize, ternarize_qdq
import math
from .causal_lm import BitLinear
from torch.nn.init import normal_

class BitLinearSimple(BitLinear):
    """
    Custom linear layer for fine-tuning BitNet using PEFT.
    
    The forward pass computes:
    
        output = F.linear(input, (A ⊗ B) ⊙ W, bias)
        
    where W is a frozen ternary weight (of shape [m, n]),
    A and B are full-precision parameters (of shape [p, q] and [r, s] respectively),
    ⊗ denotes the Kronecker product and ⊙ is elementwise multiplication.
    p, q, r, s are the dimensions of A and B, such that p * r = m and q * s = n.
    
    Note: d must be a perfect square.
    """
    def __init__(self, 
                 *args, 
                 old_weight,
                 **kwargs):
        """
        Args:
            d (int): The dimension of the weight (assumes square, d x d). Must be a perfect square.
            bias (bool): If True, add a bias term.
        """
        super(BitLinearSimple, self).__init__(*args, **kwargs)
        
        assert old_weight.shape[1] == self.in_features
        assert old_weight.shape[0] == self.out_features

        self._init_adapters()
        self._init_quantized_weight(old_weight)

        # Delete the old weight
        self.register_parameter("weight", None)

        # Train only A and B
        self.A.requires_grad = True
        self.B.requires_grad = True

    
    def forward(self, input):
        A_qdq = ternarize_qdq(self.A)
        B_qdq = ternarize_qdq(self.B)

        device = self.w_quant.device
        AB = torch.kron(A_qdq, B_qdq).to(device)
        AB_w = AB * self.w_quant
        AB_w = AB_w / self.beta
        out = nn.functional.linear(input, AB_w)

        if not self.bias is None:
            out += self.bias.view(1, -1).expand_as(out)

        return out
    
    def _init_adapters(self):
        (p, q), (r, s) = factor_matrix_dimension(self.in_features, self.out_features)

        a_normal = normal_(torch.empty(p, q), mean=0, std=1)
        b_normal = normal_(torch.empty(r, s), mean=0, std=1)

        self.A = nn.Parameter(a_normal)
        self.B = nn.Parameter(b_normal)


    def _init_quantized_weight(self, old_weight):
        w_quant, beta = ternarize(old_weight)
        self.register_buffer("w_quant", w_quant)
        self.register_buffer("beta", beta)

    
    
