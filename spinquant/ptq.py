# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import datetime
from logging import Logger

import torch
import torch.distributed as dist
from transformers import LlamaTokenizerFast
import transformers
import wandb
from eval_utils.main import ptq_model
from eval_utils.modeling_llama import LlamaForCausalLM
from utils import data_utils, eval_utils, utils
from utils.process_args import process_args_ptq
from utils.quant_utils import enable_quantized_forward_pass, verify_quantized_weights

log: Logger = utils.get_logger("spinquant")


def train() -> None:
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=8))
    model_args, training_args, ptq_args = process_args_ptq()
    local_rank = utils.get_local_rank()

    log.info("the rank is {}".format(local_rank))
    torch.distributed.barrier()

    config = transformers.AutoConfig.from_pretrained(
        model_args.input_model, token=model_args.access_token
    )
    # Llama v3.2 specific: Spinquant is not compatiable with tie_word_embeddings, clone lm_head from embed_tokens
    process_word_embeddings = False
    if config.tie_word_embeddings:
        config.tie_word_embeddings = False
        process_word_embeddings = True
    dtype = torch.bfloat16 if training_args.bf16 else torch.float16
    model = LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        config=config,
        torch_dtype=dtype,
        token=model_args.access_token,
    )
    if process_word_embeddings:
        model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()
    model.cuda()

    model = ptq_model(ptq_args, model, model_args)
    model.seqlen = training_args.model_max_length
    
    # if local_rank == 0:
    #     log.info("Verifying quantized weight reconstruction...")
    #     verify_results = verify_quantized_weights(model, verbose=True)
        
    #     # Count layers with perfect reconstruction
    #     perfect_count = sum(1 for result in verify_results.values() if result['perfect_reconstruction'])
    #     total_count = len(verify_results)
    #     log.info(f"Weight reconstruction: {perfect_count}/{total_count} layers have perfect reconstruction")
        
    #     log.info("Enabling quantized forward pass using integer weights and scales...")
    #     enable_quantized_forward_pass(model)
    #     log.info("Quantized forward pass enabled - model will now use int_weight/scale for inference")
    
    if local_rank == 0:
        log.info("Model PTQ completed {}".format(model))
        log.info("Start to load tokenizer...")
    tokenizer = LlamaTokenizerFast.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
        token=model_args.access_token,
    )
    log.info("Complete tokenizer loading...")
    model.config.use_cache = False

    testloader = data_utils.get_wikitext2(
        seed=ptq_args.seed,
        seqlen=2048,
        tokenizer=tokenizer,
        eval_mode=True,
    )

    dataset_ppl = eval_utils.evaluator(model, testloader, utils.DEV, ptq_args)
    log.info("wiki2 ppl is: {}".format(dataset_ppl))
    
    # Log to wandb if enabled
    if local_rank == 0 and hasattr(ptq_args, 'wandb_project') and ptq_args.wandb_project:
        try:
            # Initialize wandb for PTQ evaluation
            wandb.init(
                project=ptq_args.wandb_project,
                name=ptq_args.wandb_run_name if hasattr(ptq_args, 'wandb_run_name') else None,
                config={
                    'w_bits': ptq_args.w_bits,
                    'a_bits': ptq_args.a_bits,
                    'k_bits': ptq_args.k_bits,
                    'v_bits': ptq_args.v_bits,
                    'w_groupsize': ptq_args.w_groupsize,
                    'w_clip': ptq_args.w_clip,
                    'w_ternary': getattr(ptq_args, 'w_ternary', False),
                    'w_ternary_mode': getattr(ptq_args, 'w_ternary_mode', None),
                    'w_ternary_groupsize': getattr(ptq_args, 'w_ternary_groupsize', None),
                    'nsamples': ptq_args.nsamples,
                    'model_path': model_args.input_model,
                    'rotate': ptq_args.rotate,
                }
            )
            
            # Log the perplexity
            wandb.log({
                'wikitext/token_perplexity': dataset_ppl,
            })
            
            # Finish the wandb run
            wandb.finish()
            log.info("Logged perplexity to wandb: {}".format(dataset_ppl))
            
        except Exception as e:
            log.warning("Failed to log to wandb: {}".format(str(e)))
    
    dist.barrier()


if __name__ == "__main__":
    train()
