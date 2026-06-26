import argparse
import os
import torch
from argparse import Namespace
from transformers import AutoTokenizer
import subprocess
import sys
import wandb
from spinquant.utils import data_utils, eval_utils, utils, eval_utils_bitnet
from ternary_adapters.models.llama32 import LLaMa32Config, LLaMaSQForCausalLM, LLaMa32ForCausalLM
from accelerate.utils import get_balanced_memory, infer_auto_device_map
from accelerate import dispatch_model
from ternary_adapters.models.bitnet import BitNetAdaptersConfig, BitNetForCausalLM

log = utils.get_logger("ppl_eval")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default="meta-llama/Llama-3.2-3B",
        help="Path or Hugging Face ID for the model directory containing config.json and model files"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="",
        help="Path to saved training output (contains adapters.pt and config.json). If provided, its config is used."
    )
    parser.add_argument(
        "--model_max_length", 
        type=int,
        default=2048,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--seqlen",
        type=int, 
        default=2048,
        help="Sequence length for evaluation"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--bsz",
        type=int,
        default=4,
        help="Batch size for evaluation"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Model dtype"
    )
    parser.add_argument(
        "--eval_ppl_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only evaluate perplexity"
    )
    parser.add_argument(
        "--lm_eval_tasks",
        type=str,
        default="wikitext,mmlu,commonsense_qa,piqa,boolq,openbookqa,arc_easy,arc_challenge,hellaswag,winogrande",
        help="Comma-separated list of lm_eval tasks"
    )
    parser.add_argument(
        "--lm_eval_batch_size",
        type=str,
        default="1",
        help="lm-eval batch size (string, e.g. '1' or 'auto')"
    )
    parser.add_argument(
        "--lm_eval_num_fewshot",
        type=int,
        default=0,
        help="lm-eval number of fewshot examples"
    )
    parser.add_argument(
        "--access_token",
        type=str,
        default=None,
        help="HuggingFace access token if needed"
    )
    # wandb arguments
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="ternary_adapters_evals",
        help="Wandb project name for logging"
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        # default="llama3.2-3B-W1.58-sq-ternary_adapters",
        # default="llama3.2-1B-W1.58-sq-ternary_adapters",
        default="bitnet_b1.58_2B4T_adapters_adaptersinit1_lr1.5e-3_a8",
        help="Wandb run name"
    )
    parser.add_argument(
        "--lm_eval_use_model_parallel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use multi-GPU (model parallel) for lm-eval harness if >=2 GPUs"
    )
    parser.add_argument(
        "--merge_adapters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge adapters into ternary/int weights for memory-reduced evaluation"
    )
    parser.add_argument(
        "--naive_ternary",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ignore adapters and apply naive ternary eval replacement"
    )
    return parser.parse_args(argv)


def load_model_and_tokenizer(args):
    """Load the SpinQuant model using custom LLaMa32 classes."""
    
    log.info(f"Loading Llama model. Base path: {args.model_path}")
    if args.checkpoint_dir:
        log.info(f"Using checkpoint_dir: {args.checkpoint_dir}")
    
    # Load config
    if args.checkpoint_dir and os.path.exists(os.path.join(args.checkpoint_dir, "config.json")):
        config_path = os.path.join(args.checkpoint_dir, "config.json")
    else:
        config_path = os.path.join(args.model_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    config = LLaMa32Config.from_json_file(config_path)
    
    # Set evaluation-specific config options
    # config.adapters_merged = bool(getattr(args, "merge_adapters", True))
    config.use_cache = False
    config.max_position_embeddings = args.model_max_length
    config.attn_implementation = "flash_attention_2"

    # Adapter / ternary controls
    # if getattr(args, "naive_ternary", False):
    #     setattr(config, "naive_ternary", True)
    #     config.adapters_path = None
    #     log.info("Configured for naive ternary evaluation (no adapters).")
    # elif args.checkpoint_dir:
    #     # Ensure adapters_path points to the checkpoint adapters
    #     adapters_pt = os.path.join(args.checkpoint_dir, "adapters.pt")
    #     if not os.path.exists(adapters_pt):
    #         log.warning(f"adapters.pt not found in checkpoint_dir: {adapters_pt}. Proceeding without explicit adapters.")
    #     config.adapters_path = adapters_pt if os.path.exists(adapters_pt) else getattr(config, 'adapters_path', None)
    
    # # Avoid unintended PEFT conversion during eval
    # if hasattr(config, "convert_to_peft"):
    #     config.convert_to_peft = False
    
    log.info(f"Model config loaded. is_spinquant: {getattr(config, 'is_spinquant', False)}, is_falcon: {getattr(config, 'is_falcon', False)}")

    
    # Choose the appropriate model class
    MODEL_CLASS = LLaMaSQForCausalLM if getattr(config, 'is_spinquant', False) else LLaMa32ForCausalLM
    log.info(f"Using model class: {MODEL_CLASS.__name__}")
    
    # Load model
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(args.dtype, torch.bfloat16)
    model = MODEL_CLASS.from_pretrained(
        pretrained_model_name_or_path=args.model_path,
        config=config,
        torch_dtype=torch_dtype,
        token=args.access_token,
        # low_cpu_mem_usage=True,
    )
    
    model.cuda()
    model.seqlen = args.seqlen
    model.config.use_cache = False
    try:
        if hasattr(model, "model") and hasattr(model.model, "config"):
            model.model.config.use_cache = False
    except Exception:
        pass
    
    log.info("Model loaded successfully")
    log.info(f"Model device: {next(model.parameters()).device}")
    
    # Load tokenizer
    log.info("Loading tokenizer...")
    tokenizer_source = args.checkpoint_dir if (args.checkpoint_dir and os.path.exists(args.checkpoint_dir)) else args.model_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
        token=args.access_token,
    )
    
    # Add pad token if it doesn't exist
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    log.info("Tokenizer loaded successfully")
    
    # Clear cache
    torch.cuda.empty_cache()

    return model, tokenizer

def load_model_and_tokenizer_bitnet(args):
    log.info(f"Loading BitNet model. Base path: {args.model_path}")
    if args.checkpoint_dir:
        log.info(f"Using checkpoint_dir: {args.checkpoint_dir}")
    
    config = BitNetAdaptersConfig.from_json_file(os.path.join(args.checkpoint_dir, "config.json"))
    # config.adapters_merged = bool(getattr(args, "merge_adapters", True))
    config.use_cache = False
    config.max_position_embeddings = args.model_max_length
    config.attn_implementation = "flash_attention_2"

    model = BitNetForCausalLM.from_pretrained(args.model_path, config=config)
    model.cuda()
    model.seqlen = args.seqlen
    model.config.use_cache = False
    log.info("Model loaded successfully")
    log.info(f"Model device: {next(model.parameters()).device}")
    
    log.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, 
        trust_remote_code=True, 
        model_max_length=args.model_max_length, 
        padding_side="right", 
        use_fast=True, 
        add_eos_token=False, 
        add_bos_token=False,
        token=args.access_token,
    )
    tokenizer.pad_token = tokenizer.eos_token
    log.info("Tokenizer loaded successfully")

    log.info("Clearing cache...")
    torch.cuda.empty_cache()

    return model, tokenizer


def evaluate_ppl(model, tokenizer, args):
    """Evaluate perplexity on WikiText2."""
    
    log.info("Loading WikiText2 test data...")
    testloader = data_utils.get_wikitext2(
        seed=args.seed,
        seqlen=args.seqlen,
        tokenizer=tokenizer,
        eval_mode=True,
    )
    log.info("Test data loaded successfully")
    
    eval_args = Namespace(
        seed=args.seed,
        bsz=args.bsz,
        capture_layer_io=False,
        layer_idx=10,
    )
    
    log.info("Starting PPL evaluation on WikiText2...")

    if model is not None and isinstance(model, BitNetForCausalLM):
        # print(f"Using BitNet model for evaluation")
        evaluator = eval_utils_bitnet.evaluator
    elif getattr(model.config, 'is_falcon', False) == True:
        # print(f"Using Falcon model for evaluation")
        evaluator = eval_utils_bitnet.evaluator
    else:
        # print(f"Using SpinQuant model for evaluation")
        evaluator = eval_utils.evaluator
    
    dataset_ppl = evaluator(model, testloader, "cuda", eval_args)
    
    log.info("=" * 60)
    log.info(f"WikiText2 Perplexity: {dataset_ppl}")
    log.info("=" * 60)
    
    return dataset_ppl


def log_to_wandb(args, dataset_ppl):
    
    # Log to wandb if enabled
    if hasattr(args, 'wandb_project') and args.wandb_project:
        try:
            wandb.finish()
            # Initialize wandb for PTQ evaluation
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name if hasattr(args, 'wandb_run_name') else None,
                config={
                    'model_path': args.model_path,
                    'seqlen': args.seqlen,
                    'bsz': args.bsz,
                    'seed': args.seed,
                    'lm_eval_tasks': args.lm_eval_tasks,
                },
                id=wandb.util.generate_id()
            )
            
            # Log the perplexity
            wandb.log({
                'wikitext/token_perplexity': dataset_ppl,
            })
             
            run_id = wandb.run.id

            # Finish the wandb run
            # wandb.finish()
            log.info("Logged perplexity to wandb: {}".format(dataset_ppl))
            
            return run_id
            
        except Exception as e:
            log.warning("Failed to log to wandb: {}".format(str(e)))
            return None
    
    return None


def evaluate_lm_eval_hflm(model, tokenizer, args, run_id=None):
    """Evaluate using lm_eval harness with HFLM wrapper - exact logic from ptq_eval.py"""
    
    log.info("Starting lm_eval evaluation with HFLM wrapper...")
    
    # LM EVAL
    from lm_eval.models.huggingface import HFLM
    from lm_eval.__main__ import cli_evaluate, setup_parser

    # Proactively free cache between PPL and lm-eval stages
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    # Optionally dispatch model across multiple GPUs just for lm_eval stage
    if getattr(args, "lm_eval_use_model_parallel", True) and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        try:
            log.info(f"Dispatching model across {torch.cuda.device_count()} GPUs for lm_eval (CPU offload first)...")
            # Move to CPU first to reduce peak memory before dispatch
            try:
                model.to("cpu")
                torch.cuda.empty_cache()
            except Exception:
                pass

            # Reserve ~2GiB headroom on each GPU
            max_memory = {}
            for i in range(torch.cuda.device_count()):
                total_gb = int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3))
                max_memory[i] = f"{max(1, total_gb - 2)}GiB"

            # Prevent splitting decoder blocks
            no_split = ["LlamaDecoderLayer"]
            device_map = infer_auto_device_map(
                model,
                no_split_module_classes=no_split,
                max_memory=max_memory,
            )
            dispatch_model(model, device_map=device_map)
            log.info(f"Model dispatched with device_map: {device_map}")
        except Exception as e:
            log.warning(f"Falling back to single-GPU lm_eval due to dispatch error: {e}")
            # Ensure at least on cuda:0
            model.to("cuda:0")
    else:
        # Single GPU path
        model.to("cuda:0")

    model.config.use_cache = True
    try:
        if hasattr(model, "model") and hasattr(model.model, "config"):
            model.model.config.use_cache = True
    except Exception:
        pass

    torch.cuda.empty_cache()

    if model is not None and isinstance(model, BitNetForCausalLM):
        batch_size = "80"
    elif getattr(model.config, 'is_falcon', False) == True:
        batch_size = "80"
    else:
        if args.lm_eval_num_fewshot > 0:
            # For gsm8k
            batch_size = "32"
        else:
            # For other tasks
            batch_size = "1"
    device = "cuda:0"
    hf_model = HFLM(
        pretrained=model, 
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
        )
    

    parser = setup_parser()
    # lm_eval_args = parse_eval_args(parser)
    lm_eval_args = parser.parse_args([])
    lm_eval_args.model = hf_model
    lm_eval_args.batch_size = batch_size
    lm_eval_args.device = device

    # Don't set here, set per model type
    # lm_eval_args.tasks = "gsm8k" #args.lm_eval_tasks
    # lm_eval_args.num_fewshot = args.lm_eval_num_fewshot
    # lm_eval_args.seed = [42,42,42,42]
    # lm_eval_args.apply_chat_template = True
    # lm_eval_args.fewshot_as_multiturn = True
    # lm_eval_args.system_instruction = "You are a helpful assistant."
    
    # Set BitNet-specific lm_eval arguments
    if model is not None and isinstance(model, BitNetForCausalLM):
        print(f"Setting BitNet-specific lm_eval arguments")
        set_bitnet_lm_eval_args(lm_eval_args, args)
    elif getattr(model.config, 'is_falcon', False) == True:
        print(f"Setting Falcon-specific lm_eval arguments")
        set_falcon_lm_eval_args(lm_eval_args, args)
    else:
        # SpinQuant model
        print(f"Setting SpinQuant-specific lm_eval arguments")
        set_spinquant_lm_eval_args(lm_eval_args, args)

    print(f"lm_eval_args: {lm_eval_args}", f"batch_size: {batch_size}", f"device: {device}")

    if run_id and args.wandb_project and args.wandb_run_name:
        lm_eval_args.wandb_args = f"project={args.wandb_project},name={args.wandb_run_name},id={run_id},resume=True"

    try:
        cli_evaluate(lm_eval_args)
        log.info("lm_eval completed successfully")
        return True
    except Exception as e:
        log.error(f"lm_eval failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def set_bitnet_lm_eval_args(lm_eval_args, args):
    lm_eval_args.tasks = "gsm8k"
    lm_eval_args.num_fewshot = args.lm_eval_num_fewshot
    lm_eval_args.apply_chat_template = True
    lm_eval_args.fewshot_as_multiturn = True
    lm_eval_args.system_instruction = "You are a helpful assistant."
    # lm_eval_args.gen_kwargs = "temperature=0,top_p=1,max_new_tokens=512"
    # lm_eval_args.system_instruction = "Solve step by step. Then, on a new line, output only the final answer in the exact format: #### <number>."
    # lm_eval_args.limit = 164

def set_falcon_lm_eval_args(lm_eval_args, args):
    lm_eval_args.tasks = "gsm8k"
    lm_eval_args.num_fewshot = args.lm_eval_num_fewshot
    lm_eval_args.apply_chat_template = True
    lm_eval_args.fewshot_as_multiturn = True
    lm_eval_args.system_instruction = "You are a helpful assistant."

def set_spinquant_lm_eval_args(lm_eval_args, args):
    lm_eval_args.tasks = args.lm_eval_tasks
    lm_eval_args.num_fewshot = 0

def main(model=None, tokenizer=None, wandb_run_name=None, lm_eval_num_fewshot=None):
    # If called programmatically from training, avoid parsing external argv
    if model is not None and tokenizer is not None:
        args = parse_args([])
    else:
        args = parse_args()

    if wandb_run_name:
        args.wandb_run_name = wandb_run_name

    if lm_eval_num_fewshot:
        args.lm_eval_num_fewshot = lm_eval_num_fewshot

    print(f"args: {args}")
    
    log.info(f"Model path: {args.model_path}")
    log.info(f"Evaluation settings: seqlen={args.seqlen}, bsz={args.bsz}, seed={args.seed}")
    
    # Load model and tokenizer if not provided (when script is called from the terminal)
    if model is None or tokenizer is None:
        if "Llama" in args.model_path:
            model, tokenizer = load_model_and_tokenizer(args)
            log.info("Starting SpinQuant model evaluation...")
        elif "bitnet" in args.model_path:
            model, tokenizer = load_model_and_tokenizer_bitnet(args)
            log.info("Starting BitNet model evaluation...")
        else:
            raise ValueError(f"Model path {args.model_path} not supported")
    # elif model is not None and isinstance(model, BitNetForCausalLM):
    #     print("Setting lm_eval tasks to gsm8k, for BitNet models")
    #     args.lm_eval_tasks = "gsm8k"
    model.eval()

    if model is not None and isinstance(model, BitNetForCausalLM):
        print(f"Using BitNet model for evaluation")
    elif getattr(model.config, 'is_falcon', False) == True:
        print(f"Using Falcon model for evaluation")
    else:
        print(f"Using SpinQuant model for evaluation")
    
    # Evaluate perplexity
    ppl_result = evaluate_ppl(model, tokenizer, args)
    
    # Log to wandb (using exact logic from ptq_eval.py)
    run_id = log_to_wandb(args, ppl_result)
    
    # Evaluate with lm_eval using HFLM wrapper (unless disabled)
    lm_eval_success = False
    if not args.eval_ppl_only:
        lm_eval_success = evaluate_lm_eval_hflm(model, tokenizer, args, run_id)
    
    # Print final results
    print("\n" + "=" * 80)
    print("FINAL EVALUATION RESULTS")
    print("=" * 80)
    print(f"Model: {args.model_path}")
    print(f"WikiText2 PPL: {ppl_result}")
    
    if not args.eval_ppl_only:
        if lm_eval_success:
            print(f"lm_eval tasks: {args.lm_eval_tasks}")
            print("lm_eval completed successfully - results logged to wandb if enabled")
        else:
            print("lm_eval evaluation failed")
    
    if args.wandb_project:
        print(f"Results logged to wandb project: {args.wandb_project}")
        if args.wandb_run_name:
            print(f"Run name: {args.wandb_run_name}")
    
    print("=" * 80)

    wandb.finish()


if __name__ == "__main__":
    main()