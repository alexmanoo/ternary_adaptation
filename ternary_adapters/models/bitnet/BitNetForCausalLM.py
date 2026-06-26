import os
import torch
import torch.nn as nn

from transformers import BitNetForCausalLM as HFBitNetForCausalLM

from ternary_adapters.models.bitnet.BitLinearPackedAdapters import BitLinearPackedAdapters
from ternary_adapters.models.bitnet.config import BitNetAdaptersConfig
from ternary_adapters.models.llama32.BitLinear import pack_ternary_weights


class BitNetFeaturesMixin:
    def save_pretrained(self, save_directory, save_adapters_only=True, **kwargs):
        self.config.adapters_path = os.path.join(save_directory, "adapters.pt")
        self.config.save_pretrained(save_directory)
        self._save_adapters(save_directory)
        if not save_adapters_only:
            super().save_pretrained(save_directory, **kwargs)

    def _save_adapters(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        adapter_state = {}

        def extract_adapters(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if isinstance(child, BitLinearPackedAdapters):
                    adapter_state[full_name + ".A"] = child.A.detach().cpu()
                    adapter_state[full_name + ".B"] = child.B.detach().cpu()
                    adapter_state[full_name + ".beta"] = child.beta.detach().cpu()
                else:
                    extract_adapters(child, full_name)

        extract_adapters(self)
        path = os.path.join(path, "adapters.pt")
        torch.save(adapter_state, path)
        return adapter_state

    def _load_adapters(self, path):
        adapters_state = torch.load(path, map_location=self.device)

        def load_adapters(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if isinstance(child, BitLinearPackedAdapters):
                    # keep dtype consistent
                    target_dtype = child.A.dtype
                    child.A.data.copy_(adapters_state[full_name + ".A"].to(child.A.device, dtype=target_dtype))
                    child.B.data.copy_(adapters_state[full_name + ".B"].to(child.B.device, dtype=target_dtype))
                    if full_name + ".beta" in adapters_state:
                        beta_dtype = child.beta.dtype
                        child.beta.data.copy_(adapters_state[full_name + ".beta"].to(child.beta.device, dtype=beta_dtype))
                else:
                    load_adapters(child, full_name)

        load_adapters(self)

    def _set_all_gradients(self, requires_grad: bool):
        for p in self.parameters():
            p.requires_grad = requires_grad

    def _convert_to_peft(self):
        # freeze all params and replace HF BitLinear with adapter layer
        self._set_all_gradients(False)

        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in getattr(self.config, 'skip_modules', []):
                    continue
                if name in getattr(self.config, 'target_modules', ["all"]) or getattr(self.config, 'target_modules', ["all"]) == ["all"]:
                    # Easy check for AutoBitLinear
                    def is_hf_autobitlinear(m):
                        name = m.__class__.__name__
                        return (
                            name in {"AutoBitLinear", "BitLinear"}
                            and hasattr(m, "weight_scale")
                            and isinstance(getattr(m, "weight", None), torch.Tensor)
                        )

                    if is_hf_autobitlinear(child):
                        # HF stores packed ternary in child.weight (uint8) and scaling in child.weight_scale
                        beta = child.weight_scale

                        new_layer = BitLinearPackedAdapters(
                            child.in_features,
                            child.out_features,
                            bias=False,
                            unpacked_weight=child.weight,
                            beta=beta,
                            layer_name=full_name,
                            optimized_adapters_init=self.config.optimized_adapters_init,
                            normalized_adapters_init=self.config.normalized_adapters_init,
                            balanced_adapters_init=self.config.balanced_adapters_init,
                            optimization_steps=self.config.optimization_steps,
                            optimization_lr=self.config.optimization_lr,
                            ternary_mode=self.config.ternary_mode,
                            ternary_groupsize=self.config.ternary_groupsize,
                        )
                        new_layer.to(self.device)
                        setattr(module, name, new_layer)
                        # print(f"Replaced {full_name} with BitLinearPackedAdapters")
                    else:
                        replace_module(child, full_name)
                else:
                    replace_module(child, full_name)

        replace_module(self)

    def _post_load_processing(self):
        if getattr(self.config, 'adapters_merged', False):
            # For evaluation path we can keep HF BitLinear unchanged or implement a merge later if needed
            pass
        elif getattr(self.config, 'convert_to_peft', True):
            self._convert_to_peft()
            if getattr(self.config, 'adapters_path', None):
                self._load_adapters(self.config.adapters_path)


class BitNetForCausalLM(BitNetFeaturesMixin, HFBitNetForCausalLM):
    config_class = BitNetAdaptersConfig

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, config=None, *args, **kwargs):
        if config is None:
            loaded_config = BitNetAdaptersConfig.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        elif isinstance(config, BitNetAdaptersConfig):
            loaded_config = config
        elif isinstance(config, str):
            loaded_config = BitNetAdaptersConfig.from_pretrained(config, *args, **kwargs)
        else:
            raise ValueError(f"Invalid config type: {type(config)}")

        model_instance = super(BitNetForCausalLM, cls).from_pretrained(
            pretrained_model_name_or_path, *args, config=loaded_config, **kwargs
        )
        
        if not isinstance(model_instance.config, BitNetAdaptersConfig):
            print("Warning: model_instance.config is not BitNetAdaptersConfig after super().from_pretrained. Re-assigning/updating.")
            final_config_dict = model_instance.config.to_dict()
            for k, v in loaded_config.to_dict().items():
                if k not in final_config_dict or final_config_dict[k] != v:
                    final_config_dict[k] = v
            model_instance.config = BitNetAdaptersConfig.from_dict(final_config_dict)

        print(f"BitNetForCausalLM: Model config after base loading: {model_instance.config.to_dict()}")
        print(model_instance)

        # Convert to adapters if requested
        model_instance._post_load_processing()

        print("BitNetForCausalLM: Model after _post_load_processing:")
        print(model_instance)

        return model_instance


