# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import os
from logging import Logger

import torch
import torch.distributed as dist
from transformers import LlamaTokenizerFast
import transformers
import wandb
try:
    from accelerate import dispatch_model
    from accelerate.utils import infer_auto_device_map
    _ACCEL_AVAILABLE = True
except Exception:
    _ACCEL_AVAILABLE = False
from eval_utils.main import ptq_model
from eval_utils.modeling_llama import LlamaForCausalLM
from utils import data_utils, eval_utils, utils
from utils.process_args import process_args_ptq
from utils.quant_utils import enable_quantized_forward_pass, verify_quantized_weights

log: Logger = utils.get_logger("spinquant")


def train() -> None:
    # Set CUDA device by LOCAL_RANK before initializing process group (helps NCCL pick the right device)
    local_rank_env = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(local_rank_env)
        except Exception:
            pass

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=8))
    model_args, training_args, ptq_args = process_args_ptq()
    local_rank = utils.get_local_rank()

    log.info("the rank is {}".format(local_rank))
    try:
        torch.distributed.barrier(device_ids=[local_rank_env])
    except TypeError:
        torch.distributed.barrier()

    log.info(f"rank {local_rank}: Starting to load model config")

    config = transformers.AutoConfig.from_pretrained(
        model_args.input_model, token=model_args.access_token
    )
    # Llama v3.2 specific: Spinquant is not compatiable with tie_word_embeddings, clone lm_head from embed_tokens
    process_word_embeddings = False
    if config.tie_word_embeddings:
        config.tie_word_embeddings = False
        process_word_embeddings = True
    dtype = torch.bfloat16 if training_args.bf16 else torch.float16
    config.max_position_embeddings = training_args.model_max_length
    config.attn_implementation = "flash_attention_2"
    log.info(f"rank {local_rank}: Loading model weights")
    model = LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        config=config,
        torch_dtype=dtype,
        token=model_args.access_token,
        # low_cpu_mem_usage=True,
    )
    log.info(f"rank {local_rank}: Model weights loaded")
    if process_word_embeddings:
        # model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()
        # Ensure dtype compatibility when cloning embeddings into lm_head
        with torch.no_grad():
            src_weight = model.model.embed_tokens.weight.detach()
            dst_param = model.lm_head.weight
            if src_weight.dtype != dst_param.dtype:
                src_weight = src_weight.to(dst_param.dtype)
            dst_param.copy_(src_weight)
    model.cuda()
    log.info(f"rank {local_rank}: Model moved to CUDA")

    model = ptq_model(ptq_args, model, model_args)
    model.seqlen = training_args.model_max_length    

    # Sync after PTQ
    if dist.is_initialized():
        try:
            dist.barrier(device_ids=[local_rank_env])
        except TypeError:
            dist.barrier()

    # Prepare tokenizer and optional PPL evaluation on rank 0 only
    tokenizer = None
    dataset_ppl = None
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
    run_id = None
    if local_rank == 0 and hasattr(ptq_args, 'wandb_project') and ptq_args.wandb_project:
        try:
            # Initialize wandb for PTQ evaluation
            wandb.init(
                project=ptq_args.wandb_project,
                name=(ptq_args.wandb_run_name) if hasattr(ptq_args, 'wandb_run_name') else None,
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
             
            run_id = wandb.run.id

            # Finish the wandb run
            # wandb.finish()
            log.info("Logged perplexity to wandb: {}".format(dataset_ppl))
            
        except Exception as e:
            log.warning("Failed to log to wandb: {}".format(str(e)))

    # Free non-zero ranks' GPU memory before lm-eval so rank 0 can shard across both GPUs
    if dist.is_initialized() and local_rank != 0:
        try:
            log.info(f"rank {local_rank}: PTQ done; moving model to CPU and exiting before lm-eval")
            model.to("cpu")
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        return

    # LM EVAL (rank 0 only)
    if local_rank == 0:
        from lm_eval.models.huggingface import HFLM
        from lm_eval.__main__ import cli_evaluate, setup_parser

        # Use both GPUs via Accelerate device map dispatch to avoid OOM
        if _ACCEL_AVAILABLE and torch.cuda.device_count() >= 2:
            try:
                log.info("rank 0: Preparing device_map for model-parallel evaluation across GPUs")
                # Move to CPU first to free GPU memory before dispatching
                model.to("cpu")
                torch.cuda.empty_cache()
                # Reserve ~2GiB headroom on each GPU
                max_memory = {}
                for i in range(2):
                    total_gb = int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3))
                    max_memory[i] = f"{max(1, total_gb - 2)}GiB"
                device_map = infer_auto_device_map(
                    model,
                    no_split_module_classes=["LlamaDecoderLayer"],
                    max_memory=max_memory,
                )
                model = dispatch_model(model, device_map=device_map)
                log.info("rank 0: Model dispatched across GPUs with device_map")
            except Exception as e:
                log.warning(f"rank 0: Accelerate dispatch failed ({e}); falling back to single GPU")
                model.to("cuda:0")
        else:
            torch.cuda.empty_cache()
            model.to("cuda:0")

        ### HOTFIX: for weird attention_mask error
        # 1) Ensure a pad token
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        # 2) Resize embeddings if tokenizer has more tokens than the model
        v_tok = len(tokenizer)
        v_model = model.get_input_embeddings().weight.size(0)
        if v_tok != v_model:
            model.resize_token_embeddings(v_tok)

            # If you disabled tie_word_embeddings and cloned lm_head earlier, keep lm_head in sync
            if process_word_embeddings:
                with torch.no_grad():
                    src_weight = model.get_input_embeddings().weight.detach()
                    dst_param = model.lm_head.weight
                    if src_weight.dtype != dst_param.dtype:
                        src_weight = src_weight.to(dst_param.dtype)
                    dst_param.copy_(src_weight)


        batch_size = "16"
        device = "cuda:0"
        hf_model = HFLM(
            pretrained=model, 
            tokenizer=tokenizer, 
            batch_size=batch_size, 
            device=device,
        )
        
        parser = setup_parser()
        lm_eval_args = parser.parse_args([])
        lm_eval_args.model = hf_model
        # lm_eval_args.tasks = "wikitext,mmlu,commonsense_qa,piqa,boolq,openbookqa,arc_easy,arc_challenge,hellaswag,winogrande"
        lm_eval_args.tasks = "gsm8k"
        lm_eval_args.device = "cuda"  # sharded model
        lm_eval_args.wandb_args = f"project={ptq_args.wandb_project},name={ptq_args.wandb_run_name},id={run_id},resume=True"
        lm_eval_args.num_fewshot = 4
        lm_eval_args.apply_chat_template = True
        lm_eval_args.fewshot_as_multiturn = True
        lm_eval_args.system_instruction = "You are a helpful assistant."

        cli_evaluate(lm_eval_args)

    try:
        dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    train()
