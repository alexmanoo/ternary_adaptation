from ternary_adapters.models.model import Model
from transformers import LlamaTokenizer, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
import torch
from .BitLinear import BitLinearSimple, BitLinear
import os
from ...utils import merge_adapters_weight, merge_adapters_simple
from transformers.models.llama.modeling_llama import LlamaRMSNorm
import types

class LLaMa32(Model):
    def __init__(self, model_name, model_path, 
                 convert_to_peft=True, 
                 adapters_path=None,
                 target_modules=["all"],
                 skip_modules=[],
                 device="cuda"
                 ):
        self.model_name = model_name
        self.model_path = model_path
        self.convert_to_peft = convert_to_peft
        self.adapters_path = adapters_path
        self.target_modules = target_modules
        self.skip_modules = skip_modules
        self.device = device
        super().__init__()

    def _build(self):
        print(f"Loading model {self.model_name}..., on device {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, trust_remote_code=True).to(self.device)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"Loaded model {self.model_name}.")
        print(f"Model config: {self.model.config}")

        total_params = self._get_num_parameters()
        print(f"Total parameters at load time: {total_params}")

        if self.convert_to_peft:
            self._convert_to_peft()
            if self.adapters_path:
                self._load_adapters(self.adapters_path)

    def _predict(self, prompts):
        self.model.eval()
        inputs = self.tokenizer(prompts, return_tensors="pt", 
                                padding=True, 
                                padding_side="left",
                                truncation=True).to(self.device)
        # Print the prompt and the tokenized input
        print(f"Prompt: {prompts}")
        print(f"Tokenized input: {inputs}")

        print(f"Tokenizer pad token id during _predict: {self.tokenizer.pad_token_id}")
        print(f"Tokenizer pad token during _predict: {self.tokenizer.pad_token}")
        outputs = self.model.generate(
            **inputs,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=250,
            generation_config=self.model.generation_config,
        )
        decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
        answer = decoded_outputs[0]

        # self.model.train()
        return answer

    def _replace_with_custom_layer(self, old_layer, new_layer, target_modules, skip_modules):
        def replace_module(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if name in skip_modules:
                    print(f"Skipping {full_name}...")
                    continue
                if name in target_modules or target_modules == ["all"]:
                    if isinstance(child, old_layer):
                        new_layer_instance = new_layer(
                            child.in_features,
                            child.out_features,
                            bias=False,
                            old_weight=child.weight
                        )
                        setattr(module, name, new_layer_instance)
                        # print(f"Replaced {full_name} with {new_layer.__name__}")
                    else:
                        replace_module(child, full_name)
                else:
                    replace_module(child, full_name)
        replace_module(self.model)

    def _convert_to_peft(self):
        print("Converting model for PEFT...")
        print(f"Model before conversion: {self.model}")
        print("Current pad token:", self.tokenizer.pad_token)
        
        self._set_all_gradients(requires_grad=False)
        self._replace_with_custom_layer(
            old_layer=torch.nn.Linear,
            new_layer=BitLinearSimple,
            target_modules=self.target_modules,
            skip_modules=self.skip_modules,
        )
        print(f"Model after conversion: {self.model}")
        self._print_parameters_stats()
        self._verify_trainable_params()

    def _inject_rmsnorm(self):
        eps = self.config.rms_norm_eps
        for layer in self.model.layers:
            orig_mlp = layer.mlp

            # create the new RMSNorm
            rms = LlamaRMSNorm(orig_mlp.intermediate_size, eps=eps)
            

            # stash the old forward
            old_forward = orig_mlp.forward

            # monkey‐patch the module:
            orig_mlp.ffn_layernorm = rms

            def new_forward(self, x):
                # exactly BitNet’s pattern:
                x = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
                x = self.ffn_layernorm(x)
                x = self.down_proj(x)
                return x

            # bind it
            orig_mlp.forward = types.MethodType(new_forward, orig_mlp)
            # print(f"Replaced {orig_mlp.__class__.__name__} with {rms.__class__.__name__} in {layer.__class__.__name__}")

        # you can now print/verify that every MLP has an ffn_layernorm
        print("→ Injected RMSNorm into all MLPs.")

    def save_adapters(self, path):
        """
        Save the adapter parameters (A and B) of all BitLinearSimple layers to a file.
        """
        if not os.path.exists(path):
            os.makedirs(path)

        adapter_state = {}

        def extract_adapters(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if isinstance(child, BitLinearSimple):
                    adapter_state[full_name + ".A"] = child.A.detach().cpu()
                    adapter_state[full_name + ".B"] = child.B.detach().cpu()
                    # print(f"Saved adapter parameters for {full_name}.A and B")
                else:
                    extract_adapters(child, full_name)

        extract_adapters(self.model)
        path = os.path.join(path, "adapters.pt")
        torch.save(adapter_state, path)
        print(f"Saved adapter parameters to {path}.")
        return adapter_state

    def _load_adapters(self, path):
        """
        Load the adapter parameters (A and B) from a file into all BitLinearSimple layers.
        """
        adapter_state = torch.load(path, map_location=self.device)

        def load_adapters(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if isinstance(child, BitLinearSimple):
                    child.A.data.copy_(adapter_state[full_name + ".A"].to(child.A.device))
                    child.B.data.copy_(adapter_state[full_name + ".B"].to(child.B.device))
                    # print(f"Loaded adapter parameters for {full_name}.A and B")
                else:
                    load_adapters(child, full_name)

        load_adapters(self.model)
        print(f"Loaded adapter parameters from {path}.")

    
    def merge(self):
        # use merge_adapters_weight for each BitLinearSimple layer and replace it with a BitLinear one
        def merge_layer(module, prefix=""):
            for name, child in module.named_children():
                full_name = prefix + ('.' if prefix else '') + name
                if isinstance(child, BitLinearSimple):
                    merged_weight = merge_adapters_weight(child.A, child.B, child.w_quant, child.beta)
                    # merged_weight, merged_beta = merge_adapters_simple(child.A, child.B, child.w_quant, child.beta)
                    # Replace with a new BitLinear layer
                    new_layer = BitLinear(
                        child.in_features,
                        child.out_features,
                        bias=False,
                    )
                    new_layer.weight.data.copy_(merged_weight)
                    # new_layer.beta = merged_beta
                    setattr(module, name, new_layer)
                    # print(f"Merged {full_name} into BitLinear layer.")
                else:
                    merge_layer(child, full_name)
        merge_layer(self.model)
        # self.clean_cache()
        self.to(self.device)
        print("Merged adapters into the model.")

    def to(self, device):
        self.model.to(device)
        print(f"Moved model to {device}.")

    def clean_cache(self):
        """
        Clean the cache of the model.
        """
        torch.cuda.empty_cache()
        print("Cleaned CUDA cache.")