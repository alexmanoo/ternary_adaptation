# Inspired from https://github.com/Oxen-AI/BitNet-1.58-Instruct

from ternary_adapters.models.model import Model
from transformers import LlamaTokenizer
from .causal_lm import BitnetForCausalLM, BitLinear
from transformers import TextStreamer
from .stopping_criteria import StoppingTokenCriteria
from .BitLinearSimple import BitLinearSimple
from .tokenization_bitnet import BitnetTokenizer

class BitNet(Model):
    def __init__(self, model_name, model_path):
        self.model_name = model_name
        self.model_path = model_path
        super().__init__()

    def _build(self):
        print(f"Loading model {self.model_name}...")
        self.tokenizer = LlamaTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        # self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=self.model_path+"/tokenizer.json")
        # self.tokenizer = BitnetTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = BitnetForCausalLM.from_pretrained(self.model_path, trust_remote_code=True).to("cuda")
        print(f"Loaded model {self.model_name}.")
        print("Model config:")
        print(self.model.config)

        total_params = self._get_num_parameters()
        print(f"Total parameters at load time: {total_params}")

        self._set_all_gradients(requires_grad=False)        
        self._replace_with_custom_layer(
            old_layer=BitLinear, 
            new_layer=BitLinearSimple,
            target_modules=["q_proj", "v_proj"]
        )

        self._print_parameters_stats()
        self._verify_trainable_params()


    def _predict(self, prompts):
        inputs = self.tokenizer(prompts, return_tensors="pt").to("cuda")
        
        streamer = TextStreamer(self.tokenizer)
        stopping_criteria = StoppingTokenCriteria(stop_token="</s>", tokenizer=self.tokenizer)

        # Remove token_type_ids from inputs
        inputs.pop("token_type_ids", None)

        outputs = self.model.generate(
            **inputs, 
            streamer=streamer,
            max_new_tokens=50,
            stopping_criteria=stopping_criteria
        )
        
        decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        answer = decoded_outputs[0][:-1]
        return answer
    
    def _replace_with_custom_layer(self, old_layer, new_layer, target_modules):
        def replace_module(module):
            for name, child in module.named_children():
                if name in target_modules:
                    if isinstance(child, old_layer):
                        new_layer_instance = new_layer(
                            child.in_features,
                            child.out_features,
                            bias=child.bias,
                            weight_bits=child.weight_bits,
                            input_bits=child.input_bits,
                            old_weight=child.weight
                        )
                        setattr(module, name, new_layer_instance)
                else:
                    replace_module(child)
        replace_module(self.model)
