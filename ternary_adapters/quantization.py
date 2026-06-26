import torch

def ternarize_qdq(weight, mode="per_tensor", groupsize=-1):
    """
    Ternary quantization with quantize-dequantize (QDQ) for different granularities.
    
    Args:
        weight: Weight tensor to quantize
        mode: Quantization granularity - "per_tensor", "per_channel", or "per_group"
        groupsize: Group size for per_group quantization
    
    Returns:
        Quantized and dequantized weight tensor
    """
    if mode == "per_tensor":
        scale = 1 / weight.abs().mean().clamp(min=1e-5)
        result = (weight * scale).round().clamp(-1, 1) / scale
    elif mode == "per_channel":
        # Per-channel: one scale per output channel (first dimension)
        weight_flat = weight.flatten(1)  # [out_channels, in_features]
        scales = 1 / weight_flat.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
        # Reshape scales to broadcast correctly
        scale_shape = [weight.shape[0]] + [1] * (len(weight.shape) - 1)
        scales = scales.reshape(scale_shape)
        result = (weight * scales).round().clamp(-1, 1) / scales
    elif mode == "per_group":
        # Per-group: one scale per group
        if groupsize <= 0:
            raise ValueError("groupsize must be positive for per_group quantization")
        if weight.shape[-1] % groupsize != 0:
            raise ValueError(f"Input dimension {weight.shape[-1]} must be divisible by groupsize {groupsize}")
        
        # Reshape to [out_channels, in_features // groupsize, groupsize]
        original_shape = weight.shape
        weight_grouped = weight.reshape(weight.shape[0], weight.shape[1] // groupsize, groupsize)
        
        # Compute scale per group
        scales = 1 / weight_grouped.abs().mean(dim=2, keepdim=True).clamp(min=1e-5)
        
        # Apply quantization per group
        weight_quantized = (weight_grouped * scales).round().clamp(-1, 1) / scales
        
        # Reshape back to original shape
        result = weight_quantized.reshape(original_shape)
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'per_tensor', 'per_channel', or 'per_group'")
    
    return result

def ternarize(weight, mode="per_tensor", groupsize=-1):
    """
    Ternary quantization with separate quantization and scaling for different granularities.
    
    Args:
        weight: Weight tensor to quantize
        mode: Quantization granularity - "per_tensor", "per_channel", or "per_group"
        groupsize: Group size for per_group quantization
    
    Returns:
        tuple: (quantized_weight, beta_scale)
        - quantized_weight: Ternary values {-1, 0, 1}
        - beta_scale: Scaling factor(s) with appropriate shape
    """
    if mode == "per_tensor":
        beta = 1 / weight.abs().mean().clamp(min=1e-5)
        result = (weight * beta).round().clamp(-1, 1)
        return result, beta
    
    elif mode == "per_channel":
        # Per-channel: one scale per output channel (first dimension)
        weight_flat = weight.flatten(1)  # [out_channels, in_features]
        beta = 1 / weight_flat.abs().mean(dim=1).clamp(min=1e-5)  # [out_channels]
        
        # Reshape beta to broadcast correctly [out_channels, 1, ...]
        beta_shape = [weight.shape[0]] + [1] * (len(weight.shape) - 1)
        beta_broadcast = beta.reshape(beta_shape)
        
        result = (weight * beta_broadcast).round().clamp(-1, 1)
        return result, beta  # Return 1D beta for storage efficiency
    
    elif mode == "per_group":
        # Per-group: one scale per group
        if groupsize <= 0:
            raise ValueError("groupsize must be positive for per_group quantization")
        if weight.shape[-1] % groupsize != 0:
            raise ValueError(f"Input dimension {weight.shape[-1]} must be divisible by groupsize {groupsize}")
        
        # Reshape to [out_channels, in_features // groupsize, groupsize]
        original_shape = weight.shape
        weight_grouped = weight.reshape(weight.shape[0], weight.shape[1] // groupsize, groupsize)
        
        # Compute scale per group: [out_channels, num_groups]
        beta = 1 / weight_grouped.abs().mean(dim=2).clamp(min=1e-5)
        
        # Expand beta for broadcasting: [out_channels, num_groups, 1]
        beta_broadcast = beta.unsqueeze(2)
        
        # Apply quantization per group
        weight_quantized = (weight_grouped * beta_broadcast).round().clamp(-1, 1)
        
        # Reshape back to original shape
        result = weight_quantized.reshape(original_shape)
        return result, beta  # Return 2D beta [out_channels, num_groups]
    
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'per_tensor', 'per_channel', or 'per_group'")

def expand_beta_for_computation(beta, weight_shape, mode, groupsize=-1):
    """
    Expand beta to the correct shape for computation based on quantization mode.
    
    Args:
        beta: Beta scaling factor(s)
        weight_shape: Shape of the weight tensor
        mode: Quantization mode
        groupsize: Group size for per_group quantization
    
    Returns:
        Beta expanded to broadcast with weight tensor
    """
    if mode == "per_tensor":
        return beta.expand_as(torch.zeros(weight_shape)).contiguous()
    
    elif mode == "per_channel":
        # Beta is 1D [out_channels], expand to [out_channels, 1, ...]
        beta_shape = [weight_shape[0]] + [1] * (len(weight_shape) - 1)
        return beta.reshape(beta_shape).expand(weight_shape).contiguous()
    
    elif mode == "per_group":
        # Beta is 2D [out_channels, num_groups], expand to weight shape
        if groupsize <= 0:
            raise ValueError("groupsize must be positive for per_group quantization")
        if weight_shape[1] % groupsize != 0:
            raise ValueError(f"Weight dimension {weight_shape[1]} must be divisible by groupsize {groupsize}")
        
        # Calculate num_groups from the actual beta shape, not from weight_shape
        # This ensures consistency with how beta was originally computed
        expected_num_groups = weight_shape[1] // groupsize
        actual_num_groups = beta.shape[1]
        
        if expected_num_groups != actual_num_groups:
            raise ValueError(f"Beta num_groups mismatch: expected {expected_num_groups}, got {actual_num_groups}")
        
        # Reshape to [out_channels, num_groups, 1]
        beta_expanded = beta.reshape(weight_shape[0], actual_num_groups, 1)
        # Repeat along group dimension: [out_channels, num_groups, groupsize]
        beta_expanded = beta_expanded.repeat(1, 1, groupsize).contiguous()
        # Reshape to original weight shape
        return beta_expanded.reshape(weight_shape)
    
    else:
        raise ValueError(f"Invalid mode: {mode}")

# Legacy functions for backward compatibility
def ternarize_qdq_legacy(weight):
    """Legacy per-tensor ternary quantization with QDQ"""
    return ternarize_qdq(weight, mode="per_tensor")

def ternarize_legacy(weight):
    """Legacy per-tensor ternary quantization"""
    return ternarize(weight, mode="per_tensor")