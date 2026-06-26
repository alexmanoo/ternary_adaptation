# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import torch
from transformers import LlamaTokenizerFast
import transformers
from eval_utils.modeling_llama import LlamaForCausalLM
from utils import data_utils, eval_utils, utils

log = utils.get_logger("eval_base_ppl")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate base model PPL on WikiText")
    parser.add_argument(
        "--model_path",
        type=str,
        default="meta-llama/Llama-3.2-3B",
        help="Path or Hugging Face ID for the base model"
    )
    parser.add_argument(
        "--model_max_length",
        type=int,
        default=2048,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed"
    )
    parser.add_argument(
        "--seqlen",
        type=int,
        default=2048,  
        help="Sequence length for evaluation"
    )
    parser.add_argument(
        "--access_token",
        type=str,
        default=None,
        help="HuggingFace access token if needed"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    log.info(f"Loading model from: {args.model_path}")
    
    # Load model configuration
    config = transformers.AutoConfig.from_pretrained(
        args.model_path, token=args.access_token
    )
    
    # Load model with bfloat16 precision
    dtype = torch.bfloat16
    model = LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model_path,
        config=config,
        torch_dtype=dtype,
        token=args.access_token,
    )
    
    model.cuda()
    model.seqlen = args.model_max_length
    model.config.use_cache = False
    
    log.info("Model loaded successfully")
    log.info(f"Model: {model}")
    
    # Load tokenizer
    log.info("Loading tokenizer...")
    tokenizer = LlamaTokenizerFast.from_pretrained(
        pretrained_model_name_or_path=args.model_path,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
        token=args.access_token,
    )
    log.info("Tokenizer loaded successfully")
    
    # Load WikiText2 test data
    log.info("Loading WikiText2 test data...")
    testloader = data_utils.get_wikitext2(
        seed=args.seed,
        seqlen=args.seqlen,
        tokenizer=tokenizer,
        eval_mode=True,
    )
    log.info("Test data loaded successfully")

    eval_args = argparse.Namespace(
        seed=args.seed,
        bsz=4,
        capture_layer_io=False,
        layer_idx=10,
    )
    
    # Evaluate perplexity
    log.info("Starting PPL evaluation on WikiText2...")
    dataset_ppl = eval_utils.evaluator(model, testloader, utils.DEV, eval_args)
    
    log.info("=" * 60)
    log.info(f"WikiText2 Perplexity: {dataset_ppl}")
    log.info("=" * 60)
    
    print(f"\nFinal Result:")
    print(f"Model: {args.model_path}")
    print(f"WikiText2 PPL: {dataset_ppl}")


if __name__ == "__main__":
    main() 