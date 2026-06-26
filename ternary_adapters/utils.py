import math
import random
import numpy as np
import torch
from ternary_adapters.quantization import ternarize, ternarize_qdq, expand_beta_for_computation

# Set `model_path` to a local checkpoint directory in custom configs if needed.
models = {
    "bitnet_b1_58-large": {
        "model_name": "1bitLLM/bitnet_b1_58-large",
        "model_path": "1bitLLM/bitnet_b1_58-large",
    },
    "llama32_1b": {
        "model_name": "meta-llama/Llama-3.2-1B",
        "model_path": "meta-llama/Llama-3.2-1B"
    },
    "llama32_1b_instruct": {
        "model_name": "meta-llama/Llama-3.2-1B-Instruct",
        "model_path": "meta-llama/Llama-3.2-1B-Instruct"
    },
    "llama32_1b_instruct_base": {
        "model_name": "meta-llama/Llama-3.2-1B-Instruct",
        "model_path": "meta-llama/Llama-3.2-1B-Instruct"
    }
}

def get_model_info(model_name):
    assert model_name in models, f"Model {model_name} not found in the registry."
    # Return name and path
    name = models[model_name]["model_name"]
    path = models[model_name]["model_path"]
    return name, path

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def closest_factors(x):
    """
    Finds a pair of factors (a, b) of x such that:
      - a * b == x
      - |a - b| is minimized
    """
    a = int(math.sqrt(x))
    while a > 0:
        if x % a == 0:
            return a, x // a
        a -= 1
    return 1, x  # Fallback (should not happen for x > 0)

def factor_matrix_dimension(m, n):
    """
    For a matrix W of dimension [m, n],
    finds factors such that:
        m = p * r
        n = q * s
    where (p, r) and (q, s) are as balanced as possible.
    """

    # # Llama-3 8B budget-matched overrides for BitLinearSQ
    # hardcoded = {
    #     (14336, 4096): ((224, 64), (64, 64)),  # gate_proj / up_proj
    #     (4096, 14336): ((64, 224), (64, 64)),  # down_proj
    #     (1024, 4096): ((16, 64), (64, 64)),    # k_proj / v_proj
    #     (4096, 1024): ((64, 16), (64, 64)),    # optional reverse case
    # }
    # if (m, n) in hardcoded:
    #     return hardcoded[(m, n)]

    p, r = closest_factors(m)
    q, s = closest_factors(n)
    return (p, q), (r, s)

def merge_adapters_weight(A, B, w_quant, w_beta):
    with torch.no_grad():
        # No qdq
        A_q, A_beta = ternarize(A)
        B_q, B_beta = ternarize(B)
        device = w_quant.device
        AB = torch.kron(A_q, B_q).to(device)
        merged = (AB * w_quant) / (w_beta * A_beta * B_beta) 

        # qdq
        # A_qdq = ternarize_qdq(A)
        # B_qdq = ternarize_qdq(B)
        # device = w_quant.device
        # AB = torch.kron(A_qdq, B_qdq).to(device)
        # merged = AB * w_quant / w_beta
        
        return merged
    
def merge_adapters_simple(A, B, w_quant, w_beta, 
                         ternary_mode="per_tensor", ternary_groupsize=-1):
    """
    Merge adapters with specified ternary quantization mode.
    
    Args:
        A, B: Adapter matrices
        w_quant: Quantized weight matrix
        w_beta: Beta scaling factor(s) for weights
        ternary_mode: Quantization mode for both adapters and weights ("per_tensor", "per_channel", "per_group")
        ternary_groupsize: Group size for quantization (applies to both adapters and weights)
    """
    with torch.no_grad():
        # Quantize adapters with the same mode as weights
        A_q, beta_A = ternarize(A, mode=ternary_mode, groupsize=ternary_groupsize)
        B_q, beta_B = ternarize(B, mode=ternary_mode, groupsize=ternary_groupsize)
        
        device = w_quant.device
        AB = torch.kron(A_q, B_q).to(device)
        merged_w = AB * w_quant
        
        # Compute merged beta - this is much simpler now that all modes are the same
        if ternary_mode == "per_tensor":
            # All betas are scalars, simple multiplication
            merged_beta = beta_A * beta_B * w_beta
            
        elif ternary_mode == "per_channel":
            # All betas are per-channel
            # For Kronecker product, we need to handle the expansion carefully
            A_shape = A.shape  # [p, q]
            B_shape = B.shape  # [r, s]
            
            # Beta_A affects output channels, beta_B affects input channels
            # For the Kronecker product kron(A, B), the beta structure is:
            # - Each row of A is repeated B_shape[0] times
            # - Each column of A is repeated B_shape[1] times
            beta_A_kron = beta_A.repeat_interleave(B_shape[0]).to(device)  # [p*r]
            beta_B_kron = beta_B.repeat(A_shape[0]).to(device)  # [p*r] (repeated for each A row)
            
            # Combine adapter betas and weight beta
            merged_beta = beta_A_kron * beta_B_kron * w_beta.to(device)
            
        elif ternary_mode == "per_group":
            # All betas are per-group
            A_shape = A.shape  # [p, q]
            B_shape = B.shape  # [r, s]
            
            # Expand betas to match their respective matrix shapes
            beta_A_full = expand_beta_for_computation(beta_A, A_shape, ternary_mode, ternary_groupsize)  # [p, q]
            beta_B_full = expand_beta_for_computation(beta_B, B_shape, ternary_mode, ternary_groupsize)  # [r, s]
            
            # Compute Kronecker product of expanded betas
            beta_AB_kron = torch.kron(beta_A_full, beta_B_full).to(device)  # [p*r, q*s]
            
            # Expand weight beta to match merged weight shape
            weight_shape = merged_w.shape
            w_beta_expanded = expand_beta_for_computation(
                w_beta.to(device), weight_shape, ternary_mode, ternary_groupsize
            )
            
            # Combine all betas
            merged_beta_full = beta_AB_kron * w_beta_expanded
            
            # Compress back to per-group format (same as weight beta format)
            # Average over groups to get the effective beta per group
            num_groups = weight_shape[1] // ternary_groupsize
            merged_beta_reshaped = merged_beta_full.reshape(weight_shape[0], num_groups, ternary_groupsize)
            merged_beta = merged_beta_reshaped.mean(dim=2)  # [out_channels, num_groups]
            
        else:
            raise ValueError(f"Invalid ternary_mode: {ternary_mode}")
            
        return merged_w, merged_beta

def get_beta_shape_info(beta, mode):
    """
    Get information about beta tensor shape and mode.
    
    Args:
        beta: Beta scaling factor tensor
        mode: Quantization mode
        
    Returns:
        Dict with shape information
    """
    if mode == "per_tensor":
        return {"mode": mode, "shape": "scalar", "size": 1}
    elif mode == "per_channel":
        return {"mode": mode, "shape": "1D", "size": beta.numel()}
    elif mode == "per_group":
        return {"mode": mode, "shape": "2D", "size": beta.numel()}
    else:
        return {"mode": "unknown", "shape": "unknown", "size": beta.numel()}

def validate_beta_compatibility(w_beta, weight_shape, mode, groupsize=-1):
    """
    Validate that beta tensor has the correct shape for the given mode.
    
    Args:
        w_beta: Beta scaling factor tensor
        weight_shape: Expected weight tensor shape
        mode: Quantization mode
        groupsize: Group size for per_group mode
        
    Returns:
        bool: True if compatible
    """
    if mode == "per_tensor":
        return w_beta.numel() == 1
    elif mode == "per_channel":
        return w_beta.numel() == weight_shape[0]
    elif mode == "per_group":
        expected_groups = weight_shape[1] // groupsize if groupsize > 0 else 1
        expected_shape = (weight_shape[0], expected_groups)
        return w_beta.shape == expected_shape
    else:
        return False

def check_consistency_params(model1, model2):
    # Check if the two models are consistent
    model1.to("cuda")
    model2.to("cuda")
    for name, param1 in model1.model.named_parameters():
        param2 = dict(model2.model.named_parameters())[name]
        print(f"Checking parameter: {name}")
        if not torch.allclose(param1, param2):
            print(f"Parameters {name} are not consistent!")
            return False
    print("All parameters are consistent!")
    return True

def check_consistency_prompt(model1, model2):
    test_prompts = [
        "What is the capital of Romania?",
        "Who is the president of the United States?",
        "Solve 2+2."
    ]
    for prompt in test_prompts:
        output1 = model1._predict([prompt])
        output2 = model2._predict([prompt])
        print(f"Checking prompt: {prompt}")
        print("Output from initial model:")
        print(output1)
        print("Output from loaded model:")
        print(output2)
        if output1.strip() == output2.strip():
            print("-> Consistency confirmed: Outputs match.\n")
        else:
            print("-> Inconsistency detected: Outputs do not match.\n")

def models_state_dict_equal(model1, model2):
    state_dict1 = model1.state_dict()
    state_dict2 = model2.state_dict()

    for key in state_dict1:
        # Make sure both models have the same keys.
        if key not in state_dict2:
            return False
        # Compare corresponding tensors.
        if not torch.allclose(state_dict1[key], state_dict2[key], atol=0, rtol=0):
            return False
    return True

def inference_test(model, tokenizer):
    prompts = [
        "What was the capital of France in the 1900s?"
        # "What is the capital of France?"
        # "Who is the president of the United States?",
        # "Solve 2+2."
    ]
    response = predict(model, tokenizer, prompts)
    print(f"----------- Prompt: -----------\n{prompts[0]}")
    print("----------- Final output: -----------")
    print(response)

def inference_test_instruct(model, tokenizer):
    instruction = "Give three tips for staying healthy."
    prompt = (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n" + instruction + "\n\n"
        "### Response:\n"
    )
    response = predict(model, tokenizer, [prompt])
    print(f"----------- Prompt instruct: -----------\n{prompt}")
    print("----------- Final output instruct: -----------")
    print(response)

def compare_adapters(file1, file2):
    adapter1 = torch.load(file1, map_location="cpu")
    adapter2 = torch.load(file2, map_location="cpu")

    all_keys = set(adapter1.keys()).union(set(adapter2.keys()))
    different = False
    print_once = True
    for key in all_keys:
        if print_once:
            # Print the values of the keys in both adapters
            print(f"Key: {key}")
            print("Adapter1 value:", adapter1[key])
            print("Adapter2 value:", adapter2[key])


        if key not in adapter1:
            print(f"Key {key} is missing in adapter1.")
            different = True
        elif key not in adapter2:
            print(f"Key {key} is missing in adapter2.")
            different = True
        else:
            if not torch.allclose(adapter1[key], adapter2[key]):
                print(f"Key {key} has different values in the two adapters.")
                different = True
    
    return different

def predict(model, tokenizer, prompts=[]):
    model.eval()
    inputs = tokenizer(prompts, return_tensors="pt", 
                            # padding=True, 
                            # padding_side="left",
                            # truncation=True
                            ).to(model.device)
    outputs = model.generate(
        **inputs,
        # pad_token_id=tokenizer.pad_token_id,
        # max_new_tokens=250,
        generation_config=model.generation_config,
    )
    answer = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]
    return answer

VALUES_PER_ITEM = 4
def unpack_weights(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Unpacks a tensor of quantized weights that were stored in a packed format using 2 bits per value.

    Parameters:
    -----------
    packed : torch.Tensor
        A tensor containing packed weights where each element represents 4 quantized values (using 2 bits per value).
    dtype : torch.dtype
        The dtype of the returned Tensor
    Returns:
    --------
    torch.Tensor
        A tensor of unpacked weights, where each value is converted from its packed 2-bit representation.

    Example:
    --------
    packed = torch.tensor([[0b10100001, 0b00011000],
                           [0b10010000, 0b00001010]], dtype=torch.uint8)

    # Unpack the values
    unpacked = unpack_weights(packed)

    # Resulting unpacked tensor
    print(unpacked)
    # Output: tensor([[ 0, -1],
                      [-1,  1],
                      [-1,  1],
                      [-1,  1],
                      [ 1,  0],
                      [ 0, -1],
                      [ 1, -1],
                      [ 1, -1]])

    Explanation of the example:
    ---------------------------
    Let's take the first value for example 0b10100001, we we will only focus on the first column,
    because every element is unpacked across the first dimension
    - First 2 bits: `01` → 0 at [0][0]
    - Second 2 bits: `00` → -1 at [0][2]
    - Third 2 bits: `10` → 1 at [0][4]
    - Fourth 2 bits: `10` → 1 at [0][6]
    the second value of the same row (0b10010000) will give the values for [0][1], [0][3], [0][5], [0][7]

    We subtract 1 because during the packing process, it's easier to work with values like 0, 1, and 2. To make this possible,
    we add 1 to the original ternary weights (which are typically -1, 0, and 1) when packing them. When unpacking, we reverse
    this by subtracting 1 to restore the original ternary values.
    """
    packed_shape = packed.shape

    if len(packed_shape) == 1:
        original_row_dim = packed_shape[0] * VALUES_PER_ITEM
        unpacked_shape = (original_row_dim,)
    else:
        original_row_dim = packed_shape[0] * VALUES_PER_ITEM
        unpacked_shape = (original_row_dim, *packed_shape[1:])

    unpacked = torch.zeros(unpacked_shape, device=packed.device, dtype=torch.uint8)

    for i in range(VALUES_PER_ITEM):
        start = i * packed_shape[0]
        end = start + packed_shape[0]
        mask = 3 << (2 * i)
        unpacked[start:end] = (packed & mask) >> (2 * i)

    return unpacked.to(dtype) - 1

def get_model_dtype():
    """
    Get the standard dtype for the model based on availability and best practices.
    For Llama models, use bfloat16 on CUDA for memory efficiency and precision.
    """
    if torch.cuda.is_available():
        return torch.bfloat16
    else:
        return torch.float32

def ensure_dtype_consistency(tensor, target_dtype=None):
    """
    Ensure tensor has the correct dtype for model consistency.
    
    Args:
        tensor: Input tensor
        target_dtype: Target dtype (if None, uses get_model_dtype())
    
    Returns:
        Tensor converted to the appropriate dtype
    """
    if target_dtype is None:
        target_dtype = get_model_dtype()
    
    if tensor.dtype != target_dtype:
        return tensor.to(dtype=target_dtype)
    return tensor

def print_dtype_info(model, stage_name="Model"):
    """
    Print detailed dtype information for debugging.
    
    Args:
        model: The model to analyze
        stage_name: Stage name for logging context
    """
    print(f"\n🔍 DTYPE ANALYSIS - {stage_name}")
    print("="*50)
    
    # Check sample model parameters
    param_count = 0
    dtype_counts = {}
    
    for name, param in model.named_parameters():
        param_count += 1
        dtype = str(param.dtype)
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        
        # Print first few parameters
        if param_count <= 5:
            print(f"  {name}: {param.dtype}, shape={param.shape}, requires_grad={param.requires_grad}")
    
    print(f"\n📊 Parameter dtype summary ({param_count} total parameters):")
    for dtype, count in dtype_counts.items():
        percentage = (count / param_count) * 100
        print(f"  {dtype}: {count} parameters ({percentage:.1f}%)")
    
    # Check sample model buffers
    buffer_count = 0
    buffer_dtype_counts = {}
    
    for name, buffer in model.named_buffers():
        buffer_count += 1
        dtype = str(buffer.dtype)
        buffer_dtype_counts[dtype] = buffer_dtype_counts.get(dtype, 0) + 1
        
        # Print first few buffers
        if buffer_count <= 5:
            print(f"  {name}: {buffer.dtype}, shape={buffer.shape}")
    
    if buffer_count > 0:
        print(f"\n📊 Buffer dtype summary ({buffer_count} total buffers):")
        for dtype, count in buffer_dtype_counts.items():
            percentage = (count / buffer_count) * 100
            print(f"  {dtype}: {count} buffers ({percentage:.1f}%)")
    
    print("="*50)

if __name__ == "__main__":
    # --------- Example factorization ---------
    for (m, n) in [(2048, 2048), (2048, 512), (2048, 8192), (8192, 2048)]:
        A_dim, B_dim = factor_matrix_dimension(m, n)
        print(f"\nW of dimension [{m}, {n}]:")
        print("A dimensions:", A_dim, "  B dimensions:", B_dim)
