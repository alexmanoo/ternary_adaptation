from transformers import BitNetConfig as HFBitNetConfig


class BitNetAdaptersConfig(HFBitNetConfig):
    def __init__(self,
                 convert_to_peft=True,
                 target_modules=["all"],
                 skip_modules=["lm_head"],
                 adapters_path=None,
                 adapters_merged=False,
                 optimized_adapters_init=False,
                 balanced_adapters_init=False,
                 normalized_adapters_init=False,
                 gradual_quant=False,
                 optimization_steps=100,
                 optimization_lr=0.01,
                 ternary_mode="per_channel",
                 ternary_groupsize=-1,
                 **kwargs):
        super().__init__(**kwargs)
        self.convert_to_peft = convert_to_peft
        self.target_modules = target_modules
        self.skip_modules = skip_modules
        self.adapters_path = adapters_path
        self.adapters_merged = adapters_merged
        self.optimized_adapters_init = optimized_adapters_init
        self.balanced_adapters_init = balanced_adapters_init
        self.normalized_adapters_init = normalized_adapters_init
        self.optimization_steps = optimization_steps
        self.optimization_lr = optimization_lr
        self.gradual_quant = gradual_quant
        self.ternary_mode = ternary_mode
        self.ternary_groupsize = ternary_groupsize
        


