from torch import nn

def orig_weight_quant(weight):
    scale =  1 / weight.abs().mean().clamp(min=1e-5)
    result = (weight * scale).round().clamp(-1, 1) / scale
    return result

def weight_quant(weight):
    beta =  1 / weight.abs().mean().clamp(min=1e-5)
    result = (weight * beta).round().clamp(-1, 1)
    return result, beta

def activation_quant(x, num_bits=8):
    Qn = -2 ** (num_bits - 1)
    Qp = 2 ** (num_bits - 1) - 1
    s = Qp / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    result = (x * s).round().clamp(Qn, Qp) / s
    return result

class BitLinear(nn.Linear):
    def __init__(self,
            *kargs,
            weight_bits=1,
            input_bits=8,
            **kwargs
        ):
        super(BitLinear, self).__init__(*kargs, **kwargs)
        """
        RMSNorm is placed outside BitLinear
        """
        self.weight_bits = weight_bits
        self.input_bits = input_bits

    def forward(self, input):
        # result = self.forward_qdq(input)
        result = self.forward_no_qdq(input)

        return result

    def forward_qdq(self, input):
        w_quant = orig_weight_quant(self.weight)
        # w_quant, beta = weight_quant(self.weight)
        
        quant_input = input + (activation_quant(input, self.input_bits) - input).detach()
        quant_weight = self.weight + (w_quant - self.weight).detach()

        out = nn.functional.linear(quant_input, quant_weight)
        # out = nn.functional.linear(quant_input, quant_weight) / beta
        if not self.bias is None:
            out += self.bias.view(1, -1).expand_as(out)

        return out
    
    def forward_no_qdq(self, input):
        # Here, w_quant is ternary -1, 0, 1
        w_quant, beta = weight_quant(self.weight)

        # Input is quantized to 8 bits, then dequantized
        quant_input = activation_quant(input, self.input_bits)

        out = nn.functional.linear(quant_input, w_quant)
        out = out / beta

        if not self.bias is None:
            out += self.bias.view(1, -1).expand_as(out)

        return out