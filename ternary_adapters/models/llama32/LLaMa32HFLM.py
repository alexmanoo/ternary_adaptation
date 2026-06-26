from lm_eval.models.huggingface import HFLM
from lm_eval.api.registry import register_model
from transformers import LlamaTokenizer
from ternary_adapters.models.llama32 import LLaMa32ForCausalLM, LLaMa32Config, LLaMaSQForCausalLM
from ternary_adapters.utils import get_model_info
import os
from transformers import AutoTokenizer
import logging
import torch

eval_logger = logging.getLogger(__name__)

@register_model("llama32", "LLaMa32")
class LLaMa32HFLM(HFLM):
    AUTO_MODEL_CLASS = LLaMa32ForCausalLM

    def _get_config(self,
                    pretrained: str,
                    revision: str = "main",
                    trust_remote_code: bool = False,
                    gguf_file: str = None):
        self._config = LLaMa32Config.from_json_file(os.path.join(pretrained, "config.json"))
        self._config.adapters_merged = True
        # self._config.torch_dtype             = "bfloat16"
        self._config.use_cache               = False
        self._config.max_position_embeddings = 8192
        # self._config.rope_scaling            = {
        #     "rope_type":           "llama3",
        #     "factor":              16.0,
        #     "high_freq_factor":    2.0,
        #     "low_freq_factor":     1.0,
        #     "original_max_position_embeddings": 8192,
        # }

        return self._config
    
    def _create_model(
        self,
        pretrained: str,
        revision: str = "main",
        dtype="auto",
        trust_remote_code=False,
        parallelize=False,
        gpus=None,
        max_memory_per_gpu=None,
        max_cpu_memory=None,
        offload_folder="./offload",
        peft=None,
        delta=None,
        autogptq=False,
        gptqmodel=False,
        gguf_file=None,
        quantization_config=None,
        **kwargs,
    ):
        torch.cuda.empty_cache()
        print("→ LLaMa32HFLM: device_map: ", kwargs.get("device_map", None))        

        # Merge accelerate args
        model_kwargs = kwargs.copy()
        model_kwargs.update(
            self._get_accelerate_args(
                parallelize=parallelize,
                device_map=kwargs.get("device_map", None),
                max_memory_per_gpu=max_memory_per_gpu,
                max_cpu_memory=max_cpu_memory,
                offload_folder=offload_folder,
                gpus=gpus,
            )
        )

        # Log that the config
        eval_logger.info(f"Model config: {self._config}")

        # if the pretrained string contains "Meta-Llama-3.2-1B-Instruct"
        if "Meta-Llama-3.2-1B-Instruct" in pretrained:
            eval_logger.info("Loading Meta-Llama-3.2-1B-Instruct model")
            pretrained = "meta-llama/Llama-3.2-1B-Instruct"
        elif "Meta-Llama-3.2-1B/" in pretrained:
            eval_logger.info("Loading Meta-Llama-3.2-1B model")
            pretrained = "meta-llama/Llama-3.2-1B"
        elif "Falcon" in pretrained:
            eval_logger.info("Loading Falcon model")
            pretrained = "tiiuae/Falcon-E-1B-Instruct"


        model_class = LLaMaSQForCausalLM if self._config.is_spinquant else LLaMa32ForCausalLM
        # Instantiate the model with custom config
        self._model = model_class.from_pretrained(
            pretrained_model_name_or_path=pretrained,
            config=self._config,
            **model_kwargs,
        )

        # eval_logger.info(f"Model config after load: {self._model.config}")
        # eval_logger.info(f"Model after load: {self._model}")

        return self._model


    def _model_call(self, inps, attn_mask=None, labels=None):
        """
        Bypass base-class assertions by directly invoking the model.
        """
        with torch.no_grad():
            if attn_mask is not None or labels is not None:
                # print("→ LLaMa32HFLM: _model_call -> attn_mask or labels")
                return self._model(
                    input_ids=inps,
                    attention_mask=attn_mask,
                    labels=labels,
                ).logits
            else:
                # print("→ LLaMa32HFLM: _model_call -> else")
                # return self._model(
                #     input_ids=inps,
                #     attention_mask=attn_mask,
                # ).logits
                # torch.cuda.empty_cache()
                return self.model(inps).logits