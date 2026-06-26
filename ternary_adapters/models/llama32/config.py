from transformers import LlamaConfig

class LLaMa32Config(LlamaConfig):
    def __init__(self, 
                 convert_to_peft=True,
                 adapter_type="ternary",
                 target_modules=["all"], 
                 skip_modules=["lm_head"],
                 adapters_path=None,
                 adapters_merged=False,
                 gradual_quant=False,
                 use_rmsnorm=False,
                 is_spinquant=False,
                 spinquant_rotation_path=None,
                 spinquant_qmodel_path=None,
                 optimized_adapters_init=False,
                 optimization_steps=100,
                 optimization_lr=0.01,
                 ternary_mode="per_tensor",
                 ternary_groupsize=-1,
                 # LoRA / QLoRA-style hyperparams
                 lora_r=1,
                 lora_alpha=1,
                 lora_dropout=0.0,
                 # Post-train pipeline
                 merge_before_eval=False,
                 requantize_with_spinquant=False,
                 **kwargs):
        super().__init__(**kwargs)
        self.convert_to_peft = convert_to_peft
        self.adapter_type = adapter_type
        self.target_modules = target_modules
        self.skip_modules = skip_modules
        self.adapters_path = adapters_path
        self.adapters_merged = adapters_merged
        self.gradual_quant = gradual_quant
        self.use_rmsnorm = use_rmsnorm
        self.is_spinquant = is_spinquant
        self.spinquant_rotation_path = spinquant_rotation_path
        self.spinquant_qmodel_path = spinquant_qmodel_path
        self.optimized_adapters_init = optimized_adapters_init
        self.optimization_steps = optimization_steps
        self.optimization_lr = optimization_lr
        self.ternary_mode = ternary_mode
        self.ternary_groupsize = ternary_groupsize
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.merge_before_eval = merge_before_eval
        self.requantize_with_spinquant = requantize_with_spinquant
        
