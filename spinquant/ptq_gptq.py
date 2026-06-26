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
from eval_utils.gptq_utils import gptq_fwrd, rtn_fwrd
from eval_utils.modeling_llama import LlamaForCausalLM
from utils import data_utils, eval_utils, utils, quant_utils
from utils.process_args import process_args_ptq
try:
    from accelerate import dispatch_model
    from accelerate.utils import infer_auto_device_map
    _ACCEL_AVAILABLE = True
except Exception:
    _ACCEL_AVAILABLE = False

log: Logger = utils.get_logger("spinquant")


def ptq_model_no_rotation(args, model, model_args=None):
    """
    Apply Post-Training Quantization (PTQ) without any rotation matrices.
    This is a simplified version that skips all rotation-related preprocessing.
    """
    transformers.set_seed(args.seed)
    model.eval()
    
    # Add activation quantization wrapper (required by the rest of the code)
    quant_utils.add_actquant(model)
    
    # Distributed: split calibration samples across ranks to reduce per-GPU memory
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = utils.get_global_rank()
    local_nsamples = args.nsamples
    if world_size > 1:
        base = args.nsamples // world_size
        extra = args.nsamples % world_size
        local_nsamples = base + (1 if rank < extra else 0)
    
    if args.w_bits < 16:
        print("Quantizing the model with GPTQ (no rotation)", end="  ", flush=True)
        save_dict = {}
        
        if args.load_qmodel_path:  # Load Quantized Model
            print("Load quantized model from ", args.load_qmodel_path)
            save_dict = torch.load(args.load_qmodel_path)
            model.load_state_dict(save_dict["model"])
            
        elif not args.w_rtn:  # GPTQ Weight Quantization
            trainloader = data_utils.get_wikitext2(
                nsamples=local_nsamples,
                seed=args.seed,
                model=model_args.input_model,
                seqlen=2048,
                eval_mode=False,
            )
            if args.export_to_et:
                # quantize lm_head and embedding with 8bit per-channel quantization with rtn for executorch
                quantizers = rtn_fwrd(
                    model,
                    "cuda",
                    args,
                    custom_layers=[model.model.embed_tokens, model.lm_head],
                )
            # quantize other layers with gptq (override args.nsamples locally)
            _orig_nsamples = args.nsamples
            args.nsamples = local_nsamples
            quantizers = gptq_fwrd(model, trainloader, "cuda", args)
            args.nsamples = _orig_nsamples
            save_dict["w_quantizers"] = quantizers
        else:  # RTN Weight Quantization
            print("Using RTN quantization", end="  ", flush=True)
            quantizers = rtn_fwrd(model, "cuda", args)
            save_dict["w_quantizers"] = quantizers
            
        if args.save_qmodel_path and (not dist.is_initialized() or utils.get_global_rank() == 0):
            save_dict["model"] = model.state_dict()
            torch.save(save_dict, args.save_qmodel_path)
    
    # Add Input/Activation Quantization
    if args.a_bits < 16 or args.v_bits < 16:
        qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
        down_proj_groupsize = -1
        if args.a_groupsize > 0:
            down_proj_groupsize = utils.llama_down_proj_groupsize(
                model, args.a_groupsize
            )

        for name in qlayers:
            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize
            layer_a_sym = not (args.a_asym)
            layer_a_clip = args.a_clip_ratio

            num_heads = model.config.num_attention_heads
            model_dim = model.config.hidden_size
            head_dim = model_dim // num_heads

            if "v_proj" in name and args.v_bits < 16:  # Set the v_proj precision
                v_groupsize = head_dim
                qlayers[name].out_quantizer.configure(
                    bits=args.v_bits,
                    groupsize=v_groupsize,
                    sym=not (args.v_asym),
                    clip_ratio=args.v_clip_ratio,
                )

            if "o_proj" in name:
                layer_groupsize = head_dim

            if "lm_head" in name:  # Skip lm_head quantization
                layer_input_bits = 16

            if "down_proj" in name:  # Set the down_proj precision
                if args.int8_down_proj:
                    layer_input_bits = 8
                layer_groupsize = down_proj_groupsize

            qlayers[name].quantizer.configure(
                bits=layer_input_bits,
                groupsize=layer_groupsize,
                sym=layer_a_sym,
                clip_ratio=layer_a_clip,
            )

    # Note: K-cache quantization with rotation is skipped in this version
    # as it requires rotation matrices. Standard K-cache quantization without
    # rotation can be added here if needed.
    
    return model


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
    log.info(f"rank {local_rank}: Config loaded")
    # Llama v3.2 specific: Handle tie_word_embeddings
    process_word_embeddings = False
    if config.tie_word_embeddings:
        config.tie_word_embeddings = False
        process_word_embeddings = True
    
    dtype = torch.bfloat16 if training_args.bf16 else torch.float16
    log.info(f"rank {local_rank}: Loading model weights")
    model = LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        config=config,
        torch_dtype=dtype,
        token=model_args.access_token,
        low_cpu_mem_usage=True,
    )
    log.info(f"rank {local_rank}: Model weights loaded")
    if process_word_embeddings:
        model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()
    model.cuda()
    log.info(f"rank {local_rank}: Model moved to CUDA")

    # Apply PTQ without rotation matrices
    model = ptq_model_no_rotation(ptq_args, model, model_args)
    model.seqlen = training_args.model_max_length
    if dist.is_initialized():
        try:
            dist.barrier(device_ids=[local_rank_env])
        except TypeError:
            dist.barrier()
    
    if local_rank == 0:
        log.info("Model PTQ completed (no rotation) {}".format(model))
        log.info("Start to load tokenizer...")
    tokenizer = None
    if local_rank == 0:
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

    # Rank 0 evaluation only
    if local_rank == 0:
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
                    'rotate': False,  # Always False for this version
                }
            )
            
            # Log the perplexity
            wandb.log({
                'wikitext/token_perplexity': dataset_ppl,
            })
             
            run_id = wandb.run.id
            log.info("Logged perplexity to wandb: {}".format(dataset_ppl))
            
        except Exception as e:
            log.warning("Failed to log to wandb: {}".format(str(e)))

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
                # Reserve 2GiB headroom on each GPU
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
            model.to("cuda:0")

        hf_model = HFLM(pretrained=model, tokenizer=tokenizer)
        
        parser = setup_parser()
        lm_eval_args = parser.parse_args([])
        lm_eval_args.model = hf_model
        lm_eval_args.tasks = "wikitext,mmlu,commonsense_qa,piqa,boolq,openbookqa,arc_easy,arc_challenge,hellaswag,winogrande"
        lm_eval_args.device = "cuda"
        lm_eval_args.num_fewshot = 0
        lm_eval_args.wandb_args = f"project={ptq_args.wandb_project},name={ptq_args.wandb_run_name},id={run_id},resume=True"

        cli_evaluate(lm_eval_args)

    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:
            pass


if __name__ == "__main__":
    train() 