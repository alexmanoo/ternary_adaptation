from typing import Optional, Union
from lm_eval.models.huggingface import HFLM
from lm_eval.api.registry import register_model
from transformers import LlamaTokenizer
from ternary_adapters.models.llama32 import LLaMa32ForCausalLM, LLaMa32Config
from ternary_adapters.utils import get_model_info
import os
from transformers import AutoTokenizer
import logging
import torch
from transformers import LlamaConfig
from spinquant.eval_utils.modeling_llama import LlamaForCausalLM as LlamaForCausalLM_SpinQuant
from spinquant.eval_utils.main import ptq_model
from argparse import Namespace
from transformers import LlamaTokenizerFast

eval_logger = logging.getLogger(__name__)

@register_model("llama_spinquant", "SpinQuantHFLM")
class SpinQuantHFLM(HFLM):
    AUTO_MODEL_CLASS = LlamaForCausalLM_SpinQuant

    def _get_config(self,
                    pretrained: str,
                    revision: str = "main",
                    trust_remote_code: bool = False,
                    gguf_file: str = None):
        # self._config = LLaMa32Config.from_json_file(os.path.join(pretrained, "config.json"))
        # self._config.adapters_merged = True
        # # self._config.torch_dtype             = "bfloat16"
        # self._config.use_cache               = False
        # self._config.max_position_embeddings = 8192
        # # self._config.rope_scaling            = {
        # #     "rope_type":           "llama3",
        # #     "factor":              16.0,
        # #     "high_freq_factor":    2.0,
        # #     "low_freq_factor":     1.0,
        # #     "original_max_position_embeddings": 8192,
        # }

        pretrained = pretrained
        self._config = LlamaConfig.from_pretrained(pretrained)
        self._config.torch_dtype = torch.bfloat16
        self._config.use_cache = False
        # Llama v3.2 specific: Spinquant is not compatiable with tie_word_embeddings, clone lm_head from embed_tokens
        self.process_word_embeddings = False
        if self._config.tie_word_embeddings:
            self._config.tie_word_embeddings = False
            self.process_word_embeddings = True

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
        print("→ SpinQuantHFLM: device_map: ", kwargs.get("device_map", None))        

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

        # # if the pretrained string contains "Meta-Llama-3.2-1B-Instruct"
        # if "Meta-Llama-3.2-1B-Instruct" in pretrained:
        #     eval_logger.info("Loading Meta-Llama-3.2-1B-Instruct model")
        #     pretrained = "meta-llama/Llama-3.2-1B-Instruct"
        # elif "Meta-Llama-3.2-1B/" in pretrained:
        #     eval_logger.info("Loading Meta-Llama-3.2-1B model")
        #     pretrained = "meta-llama/Llama-3.2-1B"
        # elif "Falcon" in pretrained:
        #     eval_logger.info("Loading Falcon model")
        #     pretrained = "tiiuae/Falcon-E-1B-Instruct"

        pretrained_arg = pretrained
        pretrained = pretrained

        self._model = LlamaForCausalLM_SpinQuant.from_pretrained(
            pretrained_model_name_or_path=pretrained,
            config=self._config,
            torch_dtype=torch.bfloat16,
            # **model_kwargs,
        )

        if self.process_word_embeddings:
            self._model.lm_head.weight.data = self._model.model.embed_tokens.weight.data.clone()
        self._model.cuda()

        # ptq_args = Namespace(seed=42, rotate=True, rotate_mode='hadamard', rotation_seed=42, fp32_had=False, a_bits=16, a_groupsize=-1, a_asym=False, a_clip_ratio=1.0, w_bits=2, w_groupsize=32, w_asym=False, is_ternary=True, w_rtn=False, w_clip=True, nsamples=128, percdamp=0.01, act_order=False, int8_down_proj=False, v_bits=16, v_groupsize=-1, v_asym=False, v_clip_ratio=1.0, k_bits=16, k_groupsize=-1, k_asym=False, k_pre_rope=False, k_clip_ratio=1.0, load_qmodel_path=None, save_qmodel_path=None, export_to_et=False, capture_layer_io=False, layer_idx=10, optimized_rotation_path=None, bsz=4)
        ptq_args = Namespace(seed=42, rotate=True, rotate_mode='hadamard', rotation_seed=42, fp32_had=False, a_bits=8, a_groupsize=-1, a_asym=False, a_clip_ratio=1.0, w_bits=4, w_groupsize=-1, w_asym=False, is_ternary=False, w_rtn=False, w_clip=False, nsamples=800, percdamp=0.01, act_order=False, int8_down_proj=False, v_bits=16, v_groupsize=-1, v_asym=False, v_clip_ratio=1.0, k_bits=16, k_groupsize=-1, k_asym=False, k_pre_rope=False, k_clip_ratio=1.0, load_qmodel_path=None, save_qmodel_path=None, export_to_et=False, capture_layer_io=False, layer_idx=10, optimized_rotation_path=None, bsz=4)

        ptq_args.optimized_rotation_path = os.path.join(pretrained_arg, "R.bin")
        ptq_args.load_qmodel_path = os.path.join(pretrained_arg, "qmodel.pth")
        ptq_args.save_qmodel_path = None

        self._model = ptq_model(ptq_args, self._model)
        self._model.seqlen = 2048

        eval_logger.info(f"Model config after load: {self._model.config}")
        eval_logger.info(f"Model after load: {self._model}")

        return self._model

    def _create_tokenizer(
        self,
        pretrained: str,
        tokenizer,
        revision: Optional[str] = "main",
        trust_remote_code: Optional[bool] = False,
        use_fast_tokenizer: Optional[bool] = True,
        gguf_file: Optional[str] = None,
        add_bos_token: Optional[bool] = False,
    ) -> None:
        pretrained = pretrained
        self.tokenizer = LlamaTokenizerFast.from_pretrained(
            pretrained_model_name_or_path=pretrained,
            # cache_dir=training_args.cache_dir,
            model_max_length=2048,
            padding_side="right",
            use_fast=True,
            add_eos_token=False,
            add_bos_token=False,
            # token=model_args.access_token,
        )
        return None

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