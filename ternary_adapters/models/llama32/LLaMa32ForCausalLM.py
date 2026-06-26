import os
import torch
import torch.nn as nn
from ternary_adapters.utils import merge_adapters_weight, merge_adapters_simple, unpack_weights
from transformers import LlamaForCausalLM
from ternary_adapters.models.llama32.config import LLaMa32Config
from ternary_adapters.models.llama32.BitLinear import BitLinearSimple, BitLinear, BitLinearMerged, BitLinearSQ, BitLinearFalcon
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import types
from ternary_adapters.quantization import ternarize
from transformers.integrations.bitnet import BitLinear as HFBitLinear
from spinquant.eval_utils.modeling_llama import LlamaForCausalLM as LlamaForCausalLM_SpinQuant
from transformers.generation.utils import GenerationMixin
from ternary_adapters.models.llama32.lora import SpinQuantLoRALinear

class LLaMa32FeaturesMixin:
    def save_pretrained(self, save_directory, save_adapters_only=True, **kwargs):
        """
        Save the model and adapters.
        """
        self.config.adapters_path = os.path.join(save_directory, "adapters.pt")
        self.config.save_pretrained(save_directory)
        self._save_adapters(save_directory)
        if not save_adapters_only:
            super().save_pretrained(save_directory, **kwargs)

    def merge_lora_to_fp16(self, *, dtype: torch.dtype = torch.bfloat16):
        """
        Merge QLoRA-style LoRA adapters into full-precision weights while
        PRESERVING SpinQuant `ActQuantWrapper` modules.

        This is intended for post-finetune evaluation on a SpinQuant-rotated model,
        where wrappers may apply online Hadamard transforms (e.g. for `down_proj`).

        Concretely, for each ActQuantWrapper:
        - Replace `wrapper.module` with a merged `nn.Linear` (same shape)
        - Keep the wrapper (and its flags like `online_full_had`, `had_K`, etc.) intact
        """
        try:
            from spinquant.utils.quant_utils import ActQuantWrapper as SQActQuantWrapper
        except Exception as e:
            raise RuntimeError(f"Failed to import SpinQuant ActQuantWrapper: {e}")

        def dequantize(int_weight: torch.Tensor, scale: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
            sc = scale
            if sc.dim() == 2 and sc.shape[1] == 1:
                sc = sc[:, 0]
            iw = int_weight.to(target_dtype)
            sc = sc.to(target_dtype)
            if sc.shape == iw.shape:
                return iw * sc
            if sc.dim() == 1 and sc.numel() == iw.shape[0]:
                return iw * sc.unsqueeze(1)
            if sc.dim() == 2 and sc.shape[0] == iw.shape[0] and sc.shape[1] == 1:
                return iw * sc
            return iw * sc

        merged_count = 0
        replaced_inner_count = 0

        def replace_wrappers(parent: nn.Module, prefix: str = ""):
            nonlocal merged_count, replaced_inner_count
            for name, child in list(parent.named_children()):
                full_name = prefix + ('.' if prefix else '') + name

                if isinstance(child, SQActQuantWrapper):
                    inner = child.module

                    # Determine base weights (prefer int_weight/scale when present).
                    if isinstance(inner, SpinQuantLoRALinear):
                        # Use the same reconstruction path as forward (auto-detects scale vs inverse).
                        w_base = inner.get_base_weight(dtype=dtype)
                        delta = (inner.B @ inner.A) * float(inner.scaling)
                        w = (w_base + delta.to(dtype)).to(dtype)
                        b = inner.bias
                        merged_count += 1
                    elif isinstance(inner, nn.Linear) and hasattr(inner, "int_weight") and hasattr(inner, "scale"):
                        w = dequantize(inner.int_weight, inner.scale, dtype).to(dtype)
                        b = inner.bias
                        merged_count += 1
                    elif isinstance(inner, nn.Linear):
                        w = inner.weight.detach().to(dtype)
                        b = inner.bias
                    else:
                        # Unknown inner module type; keep as-is.
                        print(f"Warning: {full_name} ActQuantWrapper inner type {type(inner)} not handled; leaving wrapper.")
                        continue

                    new_linear = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
                    new_linear = new_linear.to(device=w.device, dtype=dtype)
                    with torch.no_grad():
                        new_linear.weight.copy_(w)
                        if b is not None:
                            new_linear.bias.copy_(b.detach().to(device=w.device, dtype=dtype))

                    # Preserve wrapper: only swap its inner module.
                    child.module = new_linear
                    # Keep wrapper's convenience pointers in sync (even if forward doesn't use them directly)
                    child.weight = new_linear.weight
                    child.bias = new_linear.bias
                    replaced_inner_count += 1
                else:
                    replace_wrappers(child, full_name)

        print("Merging LoRA into full-precision weights (preserving ActQuantWrapper modules)...")
        replace_wrappers(self)
        print(f"Merged/dequantized weights for {merged_count} wrapped linears; replaced inner modules for {replaced_inner_count} ActQuantWrappers.")

    # NOT USED. OLD. DEPRECATED.
    def merge(self):
        """
        Merge the adapters into the model.
        """
        print("Merging adapters into the model...")
        def merge_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if isinstance(child, BitLinearSimple):
                    merged_weight, merged_beta = merge_adapters_simple(
                        child.A, child.B, child.w_quant, child.beta,
                        ternary_mode=child.ternary_mode,
                        ternary_groupsize=child.ternary_groupsize
                    )
                    merged_weight = merged_weight.to(torch.int8)
                    
                    new_layer = BitLinearMerged(
                        child.in_features,
                        child.out_features,
                        bias=False,
                        old_weight=merged_weight,
                        beta=merged_beta,
                    )
                    new_layer.to(self.device)
                    setattr(module, name, new_layer)
                    # print(f"Merged {full_name} into BitLinearMerged.")
                    # if not self._check_fwd_equality(child, new_layer):
                        # print(f"Warning: Forward pass of {full_name} is not equal after merging.")
                else:
                    merge_module(child, full_name)
        merge_module(self.model)
        print("Adapters merged into the model.")
        self.clean_cache()
    
    def _check_fwd_equality(self, layer1, layer2):
        """
        Check if the forward pass of two layers is equal.
        """
        x = torch.randn(1, layer1.in_features).to(self.device)
        y1 = layer1(x)
        y2 = layer2(x)
        if not torch.allclose(y1, y2):
            # Print the difference
            diff = torch.abs(y1 - y2)
            print(f"Difference: {diff}")
            print(f"Max difference: {diff.max()}")
            print(f"Mean difference: {diff.mean()}")
            return False
        return True

    def _convert_to_peft(self):
        print("Converting model for PEFT...")
        print(f"Model before conversion: {self}")
        total_params = self._get_num_parameters()
        print(f"Total parameters at load time: {total_params}")
        
        self._set_all_gradients(requires_grad=False)
        self._replace_with_custom_layer(
            old_layer_class=torch.nn.Linear,
            new_layer_class=BitLinearSimple,
            target_modules=self.config.target_modules,
            skip_modules=self.config.skip_modules
        )

        print(f"Model after conversion: {self}")
        self._print_parameters_stats()
        self._verify_trainable_params()

    def _replace_with_custom_layer(self, old_layer_class, new_layer_class, target_modules, skip_modules):
        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in skip_modules:
                    print(f"Skipping {full_name}...")
                    continue
                if name in target_modules or target_modules == ["all"]:
                    # print(f"Attempting to replace {full_name}")
                    if isinstance(child, old_layer_class) and getattr(self.config, 'is_falcon', False) == False:
                        # print(f"Replacing {full_name} with {new_layer_class.__name__}")
                        new_layer_instance = new_layer_class(
                            child.in_features,
                            child.out_features,
                            bias=False,
                            old_weight=child.weight,
                            gradual_quant=self.config.gradual_quant,
                            use_rmsnorm=self.config.use_rmsnorm,
                            optimized_adapters_init=self.config.optimized_adapters_init,
                            optimization_steps=self.config.optimization_steps,
                            optimization_lr=self.config.optimization_lr,
                            layer_name=full_name,
                            ternary_mode=getattr(self.config, 'ternary_mode', 'per_tensor'),
                            ternary_groupsize=getattr(self.config, 'ternary_groupsize', -1),
                        )
                        setattr(module, name, new_layer_instance)
                        # print(f"Replaced {full_name} with {new_layer_class.__name__}")
                    elif isinstance(child, HFBitLinear) and getattr(self.config, 'is_falcon', False) == True:
                        # print(f"Replacing {full_name} with {BitLinearFalcon.__name__}")
                        new_layer_instance = BitLinearFalcon(
                            child.in_features,
                            child.out_features,
                            bias=False,
                            packed_weight_init=child.weight,
                            scale_init=child.weight_scale,
                            balanced_adapters_init=getattr(self.config, 'balanced_adapters_init', False),
                            normalized_adapters_init=getattr(self.config, 'normalized_adapters_init', False),
                            layer_name=full_name,
                            ternary_mode=getattr(self.config, 'ternary_mode', 'per_channel'),
                            ternary_groupsize=getattr(self.config, 'ternary_groupsize', -1),
                        )
                        setattr(module, name, new_layer_instance)
                        # print(f"Replaced {full_name} with {BitLinearFalcon.__name__}")
                    else:
                        replace_module(child, full_name)
                else:
                    replace_module(child, full_name)
        replace_module(self.model)

    def _replace_for_eval(self, adapters_path, naive_ternary=False):
        """
        Replace all the Linear layers except lm_head with BitLinearMerged layers for evaluation.
        """
        if adapters_path and not naive_ternary:
            print(f"Loading adapters from {adapters_path}...")
            adapters_state = torch.load(adapters_path, map_location=self.device)

        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in self.config.skip_modules:
                    print(f"Skipping {full_name}...")
                    continue
                if isinstance(child, nn.Linear):
                    child.weight.requires_grad_(False)
                    
                    # Get ternary quantization parameters from config
                    ternary_mode = getattr(self.config, 'ternary_mode', 'per_tensor')
                    ternary_groupsize = getattr(self.config, 'ternary_groupsize', -1)
                    
                    w_quant, beta = ternarize(child.weight, mode=ternary_mode, groupsize=ternary_groupsize)
                    
                    if not adapters_path and naive_ternary:
                        new_layer = BitLinearMerged(
                            child.in_features,
                            child.out_features,
                            bias=False,
                            old_weight=w_quant,
                            beta=beta,
                            use_rmsnorm=self.config.use_rmsnorm,
                            ternary_mode=ternary_mode,
                            ternary_groupsize=ternary_groupsize,
                        )
                    else:
                        # Use the saved optimized beta if available, otherwise use the default beta
                        adapter_beta = adapters_state.get(full_name + ".beta", beta)
                        merged_weight, merged_beta = merge_adapters_simple(
                            adapters_state[full_name + ".A"],
                            adapters_state[full_name + ".B"],
                            w_quant,
                            adapter_beta,
                            ternary_mode=ternary_mode,
                            ternary_groupsize=ternary_groupsize
                        )
                        new_layer = BitLinearMerged(
                            child.in_features,
                            child.out_features,
                            bias=False,
                            old_weight=merged_weight,
                            beta=merged_beta,
                            use_rmsnorm=self.config.use_rmsnorm,
                            ternary_mode=ternary_mode,
                            ternary_groupsize=ternary_groupsize,
                        )
                    new_layer.to(self.device)
                    setattr(module, name, new_layer)
                    # print(f"Replaced {full_name} with {new_layer.__name__}")
                else:
                    replace_module(child, full_name)
        replace_module(self)
        self.clean_cache()

    def _replace_spinquant_for_eval(self, adapters_path, naive_ternary=False):
        """
        Replace SpinQuant ActQuantWrapper layers with BitLinearMerged layers for evaluation.
        This handles the case where we have SpinQuant quantized weights and want to merge adapters.
        """

        # self._ensure_spinquant_buffers_loaded()

        if adapters_path and not naive_ternary:
            print(f"Loading adapters from {adapters_path}...")
            adapters_state = torch.load(adapters_path, map_location=self.device)

        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in self.config.skip_modules:
                    print(f"Skipping {full_name}...")
                    continue
                
                # Check if this is an ActQuantWrapper (SpinQuant wrapper)
                if hasattr(child, 'module') and isinstance(child.module, nn.Linear):
                    linear_module = child.module
                    
                    if hasattr(linear_module, 'int_weight') and hasattr(linear_module, 'scale'):
                        print(f"Converting SpinQuant ActQuantWrapper inner module {full_name}.module for evaluation...")
                        
                        # Extract SpinQuant weights and scales
                        int_weight = linear_module.int_weight  # Should be ternary (-1, 0, 1)
                        scale = linear_module.scale  # Per-channel scales
                        
                        # Handle 2D scale matrices (extract first column since all values in each row are identical)
                        if scale.dim() == 2:
                            scale = scale[:, 0]  # Take first column
                        
                        # Get ternary quantization parameters from config
                        ternary_mode = getattr(self.config, 'ternary_mode', 'per_channel')
                        ternary_groupsize = getattr(self.config, 'ternary_groupsize', -1)
                        
                        if not adapters_path and naive_ternary:
                            # Just use SpinQuant weights directly
                            # Convert SpinQuant scale to beta = 1/scale and cast for memory efficiency
                            beta_from_scale = (1.0 / scale.clamp(min=1e-8)).to(torch.bfloat16)
                            int_weight_compact = int_weight.to(torch.int8)
                            new_inner_layer = BitLinearMerged(
                                linear_module.in_features,
                                linear_module.out_features,
                                bias=False,
                                old_weight=int_weight_compact,
                                beta=beta_from_scale,
                                use_rmsnorm=self.config.use_rmsnorm,
                                ternary_mode=ternary_mode,
                                ternary_groupsize=ternary_groupsize,
                            )
                        else:
                            # Merge with adapters
                            # Note: saved adapter names don't have ".module" suffix
                            full_name_no_module = full_name.replace(".module", "")
                            adapter_A = adapters_state[full_name_no_module + ".A"]  # Shape: [rank, in_features]
                            adapter_B = adapters_state[full_name_no_module + ".B"]  # Shape: [out_features, rank]
                            
                            # Use SpinQuant integer weights and convert scale -> beta for proper dequantization
                            weight_beta = (1.0 / scale.clamp(min=1e-8))
                            
                            # Merge adapters using consistent ternary math (quantize A, B; combine betas)
                            merged_weight, merged_beta = merge_adapters_simple(
                                adapter_A,
                                adapter_B,
                                int_weight,
                                weight_beta,
                                ternary_mode=ternary_mode,
                                ternary_groupsize=ternary_groupsize,
                            )
                            
                            new_inner_layer = BitLinearMerged(
                                linear_module.in_features,
                                linear_module.out_features,
                                bias=False,
                                old_weight=merged_weight.to(torch.int8),
                                beta=merged_beta.to(torch.bfloat16),
                                use_rmsnorm=self.config.use_rmsnorm,
                                ternary_mode=ternary_mode,
                                ternary_groupsize=ternary_groupsize,
                            )
                        
                        new_inner_layer.to(self.device)
                        child.module = new_inner_layer
                        child.weight = None
                        child.bias = None
                        
                        print(f"Replaced {full_name}.module with BitLinearMerged (preserved ActQuantWrapper)")
                    else:
                        print(f"Warning: {full_name}.module is a Linear layer but doesn't have SpinQuant buffers (int_weight, scale)")
                        replace_module(child, full_name)
                else:
                    replace_module(child, full_name)
        
        replace_module(self)
        self.clean_cache()
    
    def _replace_spinquant_with_bitlinear_sq(self, target_modules, skip_modules):
        """
        Replace SpinQuant linear layers with BitLinearSQ layers.
        """
        
        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in skip_modules:
                    print(f"Skipping {full_name}...")
                    continue
                if name in target_modules or target_modules == ["all"]:
                    if hasattr(child, 'module') and isinstance(child.module, nn.Linear):
                        print(f"Converting SpinQuant ActQuantWrapper inner module {full_name}.module to BitLinearSQ...")
                        linear_module = child.module
                        layer_int_weight = linear_module.int_weight if hasattr(linear_module, 'int_weight') else None
                        layer_scale = linear_module.scale if hasattr(linear_module, 'scale') else None
                        bit_inference = True if hasattr(linear_module, 'int_weight') and hasattr(linear_module, 'scale') else False
                        old_weight = self._base_linear_weights.get(full_name, None)
                        new_inner_layer = BitLinearSQ(
                            linear_module.in_features,
                            linear_module.out_features,
                            bias=False,
                            old_weight=old_weight,
                            spinquant_int_weight=layer_int_weight,
                            spinquant_scale=layer_scale,
                            bit_inference=False,
                            optimized_adapters_init=self.config.optimized_adapters_init,
                            normalized_adapters_init=self.config.normalized_adapters_init,
                            optimization_steps=self.config.optimization_steps,
                            optimization_lr=self.config.optimization_lr,
                            balanced_adapters_init=self.config.balanced_adapters_init,
                        )
                        # new_inner_layer.weight.data = linear_module.weight.data.clone().to(dtype=torch.float32)
                        child.module = new_inner_layer
                        child.weight = None
                        child.bias = None
                        print(f"Replaced {full_name}.module with BitLinearSQ (preserved ActQuantWrapper)")
                    else:
                        replace_module(child, full_name)
                else:
                    replace_module(child, full_name)
        replace_module(self.model)

    def _replace_spinquant_with_lora(self, target_modules, skip_modules):
        """
        Replace SpinQuant ActQuantWrapper inner `nn.Linear` modules with LoRA-augmented modules
        (QLoRA-style additive A/B adapters), preserving the outer ActQuantWrapper during training.
        """

        lora_r = int(getattr(self.config, "lora_r", 1))
        lora_alpha = float(getattr(self.config, "lora_alpha", 1))
        lora_dropout = float(getattr(self.config, "lora_dropout", 0))

        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in skip_modules:
                    print(f"Skipping {full_name}...")
                    continue

                if name in target_modules or target_modules == ["all"]:
                    # SpinQuant wraps Linear layers in ActQuantWrapper; the inner linear is `child.module`.
                    if hasattr(child, "module") and isinstance(child.module, nn.Linear):
                        linear_module = child.module

                        if not (hasattr(linear_module, "int_weight") and hasattr(linear_module, "scale")):
                            print(
                                f"Warning: {full_name}.module is Linear but missing SpinQuant buffers "
                                f"(int_weight/scale). Skipping LoRA injection for this layer."
                            )
                            replace_module(child, full_name)
                            continue

                        print(f"Converting SpinQuant ActQuantWrapper inner module {full_name}.module to SpinQuantLoRALinear...")
                        # dtype = getattr(linear_module.weight, "dtype", torch.bfloat16)
                        dtype = torch.float32

                        new_inner_layer = SpinQuantLoRALinear(
                            linear_module.in_features,
                            linear_module.out_features,
                            int_weight=linear_module.int_weight,
                            scale=linear_module.scale,
                            bias=linear_module.bias,
                            r=lora_r,
                            lora_alpha=lora_alpha,
                            lora_dropout=lora_dropout,
                            dtype=dtype,
                            device=linear_module.int_weight.device,
                        )

                        child.module = new_inner_layer
                        # Avoid holding stale references on the wrapper
                        child.weight = None
                        child.bias = None
                        print(f"Replaced {full_name}.module with SpinQuantLoRALinear (preserved ActQuantWrapper)")
                    else:
                        replace_module(child, full_name)
                else:
                    replace_module(child, full_name)

        replace_module(self.model)
    
    def _load_adapters(self, path):
        """
        Load the adapter parameters (A, B, and beta) from a file into all BitLinearSimple layers.
        This now handles both standalone BitLinearSimple layers and those inside ActQuantWrapper.
        """
        adapters_state = torch.load(path, map_location=self.device)

        def load_adapters(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                
                # Check if this is a standalone BitLinearSimple layer
                if isinstance(child, BitLinearSimple):
                    # Determine target dtype - use the existing A parameter's dtype as reference
                    target_dtype = child.A.dtype
                    
                    # Load adapters with proper dtype conversion
                    child.A.data.copy_(adapters_state[full_name + ".A"].to(child.A.device, dtype=target_dtype))
                    child.B.data.copy_(adapters_state[full_name + ".B"].to(child.B.device, dtype=target_dtype))
                    
                    # Load beta parameter if it exists in the saved state (for backward compatibility)
                    if full_name + ".beta" in adapters_state:
                        # Beta should maintain its original dtype (usually bfloat16 for model consistency)
                        beta_dtype = child.beta.dtype
                        child.beta.data.copy_(adapters_state[full_name + ".beta"].to(child.beta.device, dtype=beta_dtype))
                    
                    print(f"Loaded adapter parameters for {full_name} (A: {target_dtype}, B: {target_dtype}, beta: {child.beta.dtype})")

                # Standalone SpinQuantLoRALinear (rare)
                elif isinstance(child, SpinQuantLoRALinear):
                    target_dtype = child.A.dtype
                    child.A.data.copy_(adapters_state[full_name + ".A"].to(child.A.device, dtype=target_dtype))
                    child.B.data.copy_(adapters_state[full_name + ".B"].to(child.B.device, dtype=target_dtype))
                    print(f"Loaded LoRA adapter parameters for {full_name} (A: {target_dtype}, B: {target_dtype})")
                
                # Check if this is an ActQuantWrapper with BitLinearSimple inside
                elif hasattr(child, 'module') and isinstance(child.module, BitLinearSimple):
                    inner_module = child.module
                    # For ActQuantWrapper, the saved adapter name doesn't include .module
                    adapter_name = full_name.replace(".module", "")
                    
                    # Determine target dtype - use the existing A parameter's dtype as reference
                    target_dtype = inner_module.A.dtype
                    
                    # Load adapters with proper dtype conversion
                    inner_module.A.data.copy_(adapters_state[adapter_name + ".A"].to(inner_module.A.device, dtype=target_dtype))
                    inner_module.B.data.copy_(adapters_state[adapter_name + ".B"].to(inner_module.B.device, dtype=target_dtype))
                    
                    # Load beta parameter if it exists in the saved state (for backward compatibility)
                    if adapter_name + ".beta" in adapters_state:
                        # Beta should maintain its original dtype (usually bfloat16 for model consistency)
                        beta_dtype = inner_module.beta.dtype
                        inner_module.beta.data.copy_(adapters_state[adapter_name + ".beta"].to(inner_module.beta.device, dtype=beta_dtype))
                    
                    print(f"Loaded adapter parameters for {adapter_name} inside ActQuantWrapper (A: {target_dtype}, B: {target_dtype}, beta: {inner_module.beta.dtype})")

                # Check if this is an ActQuantWrapper with SpinQuantLoRALinear inside
                elif hasattr(child, "module") and isinstance(child.module, SpinQuantLoRALinear):
                    inner_module = child.module
                    adapter_name = full_name.replace(".module", "")

                    target_dtype = inner_module.A.dtype
                    inner_module.A.data.copy_(adapters_state[adapter_name + ".A"].to(inner_module.A.device, dtype=target_dtype))
                    inner_module.B.data.copy_(adapters_state[adapter_name + ".B"].to(inner_module.B.device, dtype=target_dtype))
                    print(f"Loaded LoRA adapter parameters for {adapter_name} inside ActQuantWrapper (A: {target_dtype}, B: {target_dtype})")
                
                else:
                    load_adapters(child, full_name)

        load_adapters(self)
        print(f"Loaded adapter parameters from {path}.")

    def _save_adapters(self, path):
        """
        Save the adapter parameters (A, B, and beta) of all BitLinearSimple layers to a file.
        This now handles both standalone BitLinearSimple layers and those inside ActQuantWrapper.
        """
        if not os.path.exists(path):
            os.makedirs(path)

        adapter_state = {}

        def extract_adapters(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                
                # Check if this is a standalone BitLinearSimple layer
                if isinstance(child, BitLinearSimple):
                    adapter_state[full_name + ".A"] = child.A.detach().cpu()
                    adapter_state[full_name + ".B"] = child.B.detach().cpu()
                    adapter_state[full_name + ".beta"] = child.beta.detach().cpu()
                    print(f"Saved adapter parameters for {full_name}.A, B, and beta")

                # Standalone SpinQuantLoRALinear (rare, but supported)
                elif isinstance(child, SpinQuantLoRALinear):
                    adapter_state[full_name + ".A"] = child.A.detach().cpu()
                    adapter_state[full_name + ".B"] = child.B.detach().cpu()
                    print(f"Saved LoRA adapter parameters for {full_name}.A and B")
                
                # Check if this is an ActQuantWrapper with BitLinearSimple inside
                elif hasattr(child, 'module') and (isinstance(child.module, BitLinearSimple) or isinstance(child.module, BitLinearSQ)):
                    inner_module = child.module
                    # For ActQuantWrapper, save adapter name without .module suffix for consistency
                    adapter_name = full_name.replace(".module", "")
                    
                    adapter_state[adapter_name + ".A"] = inner_module.A.detach().cpu()
                    adapter_state[adapter_name + ".B"] = inner_module.B.detach().cpu()
                    adapter_state[adapter_name + ".beta"] = inner_module.beta.detach().cpu()
                    print(f"Saved adapter parameters for {adapter_name}.A, B, and beta (from ActQuantWrapper)")

                # Check if this is an ActQuantWrapper with SpinQuantLoRALinear inside
                elif hasattr(child, "module") and isinstance(child.module, SpinQuantLoRALinear):
                    inner_module = child.module
                    adapter_name = full_name.replace(".module", "")
                    adapter_state[adapter_name + ".A"] = inner_module.A.detach().cpu()
                    adapter_state[adapter_name + ".B"] = inner_module.B.detach().cpu()
                    print(f"Saved LoRA adapter parameters for {adapter_name}.A and B (from ActQuantWrapper)")
                
                else:
                    extract_adapters(child, full_name)

        extract_adapters(self)
        path = os.path.join(path, "adapters.pt")
        torch.save(adapter_state, path)
        print(f"Saved adapter parameters to {path}.")
        return adapter_state

    def _set_all_gradients(self, requires_grad):
        n = 0
        for param in self.parameters():
            n += 1
            param.requires_grad = requires_grad

        print(f"Set {n} parameters to requires_grad={requires_grad}")

    def _get_num_parameters(self, only_trainable=False):
        # self.print_trainable_parameters()
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.model.parameters())
        
    def _print_parameters_stats(self):
        total_params = self._get_num_parameters()
        trainable_params = self._get_num_parameters(only_trainable=True)
        percent_trainable = trainable_params / total_params * 100

        print(f"Total parameters after replacing layers: {total_params}")
        print(f"Trainable parameters after replacing layers: {trainable_params}")
        print(f"Percent trainable parameters: {percent_trainable}%")

    def _verify_trainable_params(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                assert name.endswith(".A") or name.endswith(".B"), f"Trainable parameter {name} does not end with .A or .B"

    def _initialize_weights(self, module):
        # Prevent re-initialization of BitLinearSimple weights if they are already custom initialized.
        if isinstance(module, BitLinearSimple) or isinstance(module, BitLinearSQ) or isinstance(module, BitLinearMerged):
            return 
        super()._initialize_weights(module)

    def _cleanup_fp_buffers(self):
        """
        Cleanup the fp_weight_ref buffers of all BitLinearSQ layers.
        """
        cleaned_count = 0
        for name, module in self.named_modules():
            if hasattr(module, 'module') and isinstance(module.module, BitLinearSQ):
                if hasattr(module.module, 'fp_weight_ref'):
                    delattr(module.module, 'fp_weight_ref')
                    cleaned_count += 1
        print(f"Cleaned {cleaned_count} fp_weight_ref buffers.")

    def clean_cache(self):
        """
        Clean the cache of the model.
        """
        torch.cuda.empty_cache()
        print("Cleaned CUDA cache.")
    
    def _convert_spinquant_to_peft(self):
        """
        Convert SpinQuant model layers to BitLinearSimple for PEFT training.
        This method assumes the model has been loaded with SpinQuant weights that have
        int_weight and scale buffers.
        """
        print("Converting SpinQuant model for PEFT training...")
        print(f"Model before conversion: {self}")
        total_params = self._get_num_parameters()
        print(f"Total parameters at load time: {total_params}")
        
        self._set_all_gradients(requires_grad=False)
        self._replace_spinquant_with_bitlinear_sq(
            target_modules=self.config.target_modules,
            skip_modules=self.config.skip_modules
        )

        print(f"Model after conversion: {self}")
        self._print_parameters_stats()
        self._verify_trainable_params()

    def _convert_spinquant_to_lora(self):
        """
        Convert a SpinQuant-loaded model to QLoRA-style LoRA training by injecting additive
        LoRA A/B adapters into SpinQuant's ActQuantWrapper inner linear modules.
        """
        print("Converting SpinQuant model for LoRA (QLoRA-style) training...")
        print(f"Model before conversion: {self}")
        total_params = self._get_num_parameters()
        print(f"Total parameters at load time: {total_params}")

        self._set_all_gradients(requires_grad=False)
        self._replace_spinquant_with_lora(
            target_modules=self.config.target_modules,
            skip_modules=self.config.skip_modules,
        )

        print(f"Model after conversion: {self}")
        self._print_parameters_stats()
        self._verify_trainable_params()
    
    def _ensure_spinquant_buffers_loaded(self, save_dict=None):
        """
        Ensure that SpinQuant buffers are properly loaded onto the model.
        If not found on modules, reload them from the qmodel file.
        """
        # Check if any ActQuantWrapper layer already has buffers
        has_buffers = False
        sample_layer = None
        for name, module in self.named_modules():
            if hasattr(module, 'module') and isinstance(module.module, nn.Linear):
                if hasattr(module.module, 'int_weight') and hasattr(module.module, 'scale'):
                    has_buffers = True
                    break
                else:
                    sample_layer = (name, module)
                    break
        
        if has_buffers:
            print("✅ SpinQuant buffers already loaded on modules")
            return
        
        print("⚠️ SpinQuant buffers not found on modules, manually loading from qmodel...")
        
        # Load the qmodel state dict again and manually assign buffers
        qmodel_path = getattr(self.config, 'spinquant_qmodel_path', None)
        if not qmodel_path or not os.path.exists(qmodel_path):
            print(f"❌ Cannot reload buffers: qmodel path not available or doesn't exist")
            return
        
        try:
            if save_dict is None:
                save_dict = torch.load(qmodel_path, map_location=self.device)
            state_dict = save_dict["model"]
            
            # Find int_weight and scale keys
            int_weight_keys = [k for k in state_dict.keys() if 'int_weight' in k]
            scale_keys = [k for k in state_dict.keys() if 'scale' in k and 'int_weight' not in k and 'quantizer' not in k]
            
            print(f"Found {len(int_weight_keys)} int_weight keys in qmodel")
            
            # Manually assign buffers to modules
            assigned_count = 0
            for name, module in self.named_modules():
                if hasattr(module, 'module') and isinstance(module.module, nn.Linear):
                    # Construct expected state dict keys
                    int_weight_key = f"{name}.module.int_weight"
                    scale_key = f"{name}.module.scale"
                    
                    if int_weight_key in state_dict and scale_key in state_dict:
                        module.module.register_buffer("int_weight", state_dict[int_weight_key])
                        module.module.register_buffer("scale", state_dict[scale_key])
                        assigned_count += 1
            
            print(f"✅ Manually assigned buffers to {assigned_count} modules")
            
        except Exception as e:
            print(f"❌ Error manually loading buffers: {e}")
            import traceback
            traceback.print_exc()

    def _post_load_processing(self):
        """Common processing steps after model weights are loaded."""

        # For evaluation
        if hasattr(self.config, 'adapters_merged') and self.config.adapters_merged:
            print(f"Model config indicates adapters are merged. Replacing layers for evaluation.")
            adapters_to_load_path = getattr(self.config, 'adapters_path', None)
            is_naive = not adapters_to_load_path and getattr(self.config, 'naive_ternary', False)
            
            # Check if this is SpinQuant evaluation
            if hasattr(self.config, 'is_spinquant') and self.config.is_spinquant:
                print("Using SpinQuant-specific evaluation replacement...")
                if adapters_to_load_path:
                    print(f"Merging SpinQuant weights with adapters from: {adapters_to_load_path}")
                    self._replace_spinquant_for_eval(adapters_to_load_path, naive_ternary=False)
                elif is_naive:
                    print("Applying naive ternary evaluation for SpinQuant.")
                    self._replace_spinquant_for_eval(None, naive_ternary=True)
                else:
                    print("SpinQuant evaluation mode but no adapters_path and not naive_ternary. Check config.")
            else:
                # Regular evaluation
                if adapters_to_load_path:
                     print(f"Merging with adapters from: {adapters_to_load_path}")
                     self._replace_for_eval(adapters_to_load_path, naive_ternary=False)
                elif is_naive:
                    print("Applying naive ternary evaluation.")
                    self._replace_for_eval(None, naive_ternary=True)
                else:
                    print("adapters_merged is True, but no adapters_path and not naive_ternary. Check config.")

        # For training
        elif hasattr(self.config, 'convert_to_peft') and self.config.convert_to_peft:
            # Check if this is SpinQuant training or regular training
            if hasattr(self.config, 'is_spinquant') and self.config.is_spinquant:
                adapter_type = getattr(self.config, "adapter_type", "ternary")
                if adapter_type == "lora":
                    print("Converting SpinQuant model layers for LoRA (QLoRA-style) training...")
                    self._convert_spinquant_to_lora()
                else:
                    print("Converting SpinQuant model layers to BitLinearSimple for PEFT training...")
                    self._convert_spinquant_to_peft()
            else:
                # Regular PEFT training
                self._convert_to_peft()
                if hasattr(self.config, 'adapters_path') and self.config.adapters_path:
                    self._load_adapters(self.config.adapters_path)


class LLaMa32ForCausalLM(LLaMa32FeaturesMixin, LlamaForCausalLM, GenerationMixin):
    config_class = LLaMa32Config

    def __init__(self, config: LLaMa32Config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)

    @classmethod
    def from_pretrained(cls, 
                        pretrained_model_name_or_path,
                        config=None, 
                        *args, **kwargs):
        
        if config is None:
            loaded_config = LLaMa32Config.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
            print(f"Warning: LLaMaSQForCausalLM.from_pretrained called, but config is None. Using default LLaMa32Config.")
        elif isinstance(config, LLaMa32Config):
            loaded_config = config
            print(f"Using provided LLaMa32Config instance.")
        elif isinstance(config, str):
            loaded_config = LLaMa32Config.from_pretrained(config, *args, **kwargs)
            print(f"Using provided LLaMa32Config instance from path: {config}")
        else:
            raise ValueError(f"Invalid config type: {type(config)}")


        print(f"LLaMa32ForCausalLM: Effective LLaMa32Config before base model loading: {loaded_config.to_dict()}")

        # Use super(cls_itself, cls).from_pretrained for correct MRO and `cls` instantiation
        model_instance = super(LLaMa32ForCausalLM, cls).from_pretrained(
            pretrained_model_name_or_path, *args, config=loaded_config, **kwargs
        )
        
        # After loading, the model_instance.config might have been updated by the base LlamaForCausalLM.
        # We need to ensure it's our LLaMa32Config, or update it.
        if not isinstance(model_instance.config, LLaMa32Config):
            print("Warning: model_instance.config is not LLaMa32Config after super().from_pretrained. Re-assigning/updating.")
            # This can happen if base from_pretrained reinitializes config from its own class.
            # We merge the loaded_config (which is LLaMa32Config) into the model's config.
            # Or, if model_instance.config is just a base LlamaConfig, we can create a new LLaMa32Config from it.
            final_config_dict = model_instance.config.to_dict()
            # Overlay our original loaded_config's LLaMa32-specific fields
            for key, value in loaded_config.to_dict().items():
                if key not in final_config_dict or final_config_dict[key] != value:
                    final_config_dict[key] = value
            model_instance.config = LLaMa32Config.from_dict(final_config_dict)


        print(f"LLaMa32ForCausalLM: Model config after base loading: {model_instance.config.to_dict()}")
        print(model_instance) # Can be very verbose

        model_instance._post_load_processing()
        
        return model_instance


class LLaMaSQForCausalLM(LLaMa32FeaturesMixin, LlamaForCausalLM_SpinQuant, GenerationMixin):
    config_class = LLaMa32Config

    def __init__(self, config: LLaMa32Config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)

    def _load_spinquant(self):
        """
        Rotate the model and load the spinquant R1, R2 weights.
        """
        from spinquant.eval_utils import rotation_utils
        from spinquant.utils import fuse_norm_utils, quant_utils, hadamard_utils, utils

        print("Rotating the model (LLaMaSQForCausalLM._load_spinquant)")
        
        # Ensure necessary config fields are present
        if not hasattr(self.config, 'spinquant_rotation_path') or not self.config.spinquant_rotation_path:
            raise ValueError("spinquant_rotation_path not set in config. This is not allowed.")
        
        # args for spinquant
        args_sq = types.SimpleNamespace(
            rotate_mode=getattr(self.config, 'spinquant_rotate_mode', "hadamard"),
            optimized_rotation_path=getattr(self.config, 'spinquant_rotation_path', None),
            fp32_had=False 
        )

        fuse_norm_utils.fuse_layer_norms(self)
        rotation_utils.rotate_model(self, args_sq) # Pass self (the model)
        utils.cleanup_memory(verbos=True)
        
        quant_utils.add_actquant(self)
        qlayers = quant_utils.find_qlayers(self)
        for name in qlayers:
            if "down_proj" in name: # Check if intermediate_size is available
                intermediate_size = getattr(self.config, 'intermediate_size', None)
                if intermediate_size is None:
                    print(f"Warning: intermediate_size not in config. Cannot get hadK for {name}")
                    continue
                had_K, K = hadamard_utils.get_hadK(intermediate_size)
                qlayers[name].online_full_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].fp32_had = args_sq.fp32_had
        
        if not hasattr(self.config, 'spinquant_qmodel_path') or not self.config.spinquant_qmodel_path:
            raise ValueError("spinquant_qmodel_path not set in config. This is not allowed.")
        
        qmodel_path = getattr(self.config, 'spinquant_qmodel_path', None)
        if qmodel_path and os.path.exists(qmodel_path):
            print(f"Loading spinquant quantized model from: {qmodel_path}")
            save_dict = torch.load(qmodel_path, map_location=self.device)
            
            self.load_state_dict(save_dict["model"], strict=False)
            self._ensure_spinquant_buffers_loaded(save_dict)
            print("Loaded spinquant model state dict.")
        elif qmodel_path:
            raise ValueError(f"spinquant_qmodel_path '{qmodel_path}' not found.")
        else:
            raise ValueError("spinquant_qmodel_path not set in config. This is not allowed.")
        
        print("Model after _load_spinquant internal processing (LLaMaSQForCausalLM)")
        print(self)


    @classmethod
    def from_pretrained(cls, 
                        pretrained_model_name_or_path,
                        config=None,
                        *args, **kwargs):

        if config is None:
            loaded_config = LLaMa32Config.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
            print(f"Warning: LLaMaSQForCausalLM.from_pretrained called, but config is None. Using default LLaMa32Config.")
        elif isinstance(config, LLaMa32Config):
            loaded_config = config
            print(f"Using provided LLaMa32Config instance.")
        elif isinstance(config, str):
            loaded_config = LLaMa32Config.from_pretrained(config, *args, **kwargs)
            print(f"Using provided LLaMa32Config instance from path: {config}")
        else:
            raise ValueError(f"Invalid config type: {type(config)}")
        
        print(f"LLaMaSQForCausalLM: Effective LLaMa32Config before base model loading: {loaded_config.to_dict()}")

        # Ensure is_spinquant is True for this class path, or warn
        if not loaded_config.is_spinquant:
            raise ValueError("is_spinquant is False in config. This is not allowed.")

        process_word_embeddings = False
        if loaded_config.tie_word_embeddings:
            loaded_config.tie_word_embeddings = False
            process_word_embeddings = True

        # For SpinQuant, load from the base model directory.
        base_model_path = pretrained_model_name_or_path
        model_instance = super(LLaMaSQForCausalLM, cls).from_pretrained(
            base_model_path, *args, config=loaded_config, **kwargs
        )

        if process_word_embeddings:
            if base_model_path in {"meta-llama/Llama-3.2-3B", "Meta-Llama-3.2-3B"}:
                # Ensure dtype compatibility when cloning embeddings into lm_head
                with torch.no_grad():
                    src_weight = model_instance.model.embed_tokens.weight.detach()
                    dst_param = model_instance.lm_head.weight
                    if src_weight.dtype != dst_param.dtype:
                        src_weight = src_weight.to(dst_param.dtype)
                    dst_param.copy_(src_weight)
            else:
                model_instance.lm_head.weight.data = model_instance.model.embed_tokens.weight.data.clone()

        if not isinstance(model_instance.config, LLaMa32Config):
            print("Warning: model_instance.config is not LLaMa32Config after super().from_pretrained in LLaMaSQ. Re-assigning/updating.")
            final_config_dict = model_instance.config.to_dict()
            for key, value in loaded_config.to_dict().items():
                if key not in final_config_dict or final_config_dict[key] != value:
                    final_config_dict[key] = value
            model_instance.config = LLaMa32Config.from_dict(final_config_dict)


        print(f"LLaMaSQForCausalLM: Model config after base loading: {model_instance.config.to_dict()}")
        
        # Capture base model FP linear weights before SpinQuant rotation/wrapping
        try:
            base_linear_weights = {}
            def collect_linear_weights(module, prefix=""):
                for name, child in module.named_children():
                    full_name = prefix + ('.' if prefix else '') + name
                    if isinstance(child, nn.Linear):
                        base_linear_weights[full_name] = child.weight.detach().clone().cpu()
                    else:
                        collect_linear_weights(child, full_name)
            collect_linear_weights(model_instance.model)
            model_instance._base_linear_weights = base_linear_weights
            print(f"Captured {len(base_linear_weights)} base linear weights before SpinQuant.")
        except Exception as e:
            print(f"Warning: Failed to capture base linear weights: {e}")

        # Call specific spinquant loading logic
        model_instance._load_spinquant()
        print("LLaMaSQForCausalLM: Model after _load_spinquant call:")
        print(model_instance) # Can be very verbose

        # Common post-processing
        model_instance._post_load_processing()

        # Remove the base linear weights to save memory
        del model_instance._base_linear_weights
        
        return model_instance