from ternary_adapters.models.bitnet.BitNetForCausalLM import BitNetForCausalLM
from ternary_adapters.dataset import SFTDataModule
from ternary_adapters.models.bitnet.config import BitNetAdaptersConfig
from ternary_adapters.train import ModelTrainer
from ternary_adapters.utils import set_seed, inference_test, inference_test_instruct
import torch
import os
import argparse
import yaml
from transformers import AutoTokenizer
import wandb
from ternary_adapters.scripts.calib import _summary_stats
from ternary_adapters.quantization import ternarize
from ternary_adapters.models.bitnet.BitLinearPackedAdapters import BitLinearPackedAdapters


def is_main_process():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass
    try:
        return int(os.environ.get("RANK", "0")) == 0
    except Exception:
        return True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to the configuration YAML file")
    args = parser.parse_args()
    return args


def load_config(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

@torch.no_grad()
def _gather_adapters_flat(model: torch.nn.Module):
    a_list = []
    b_list = []
    for module in model.modules():
        target = None
        if isinstance(module, BitLinearPackedAdapters):
            target = module
        elif hasattr(module, "module") and isinstance(module.module, BitLinearPackedAdapters):
            target = module.module
        if target is None:
            continue
        a_list.append(target.A.detach().float().view(-1).cpu())
        b_list.append(target.B.detach().float().view(-1).cpu())
    if len(a_list) == 0:
        return None, None
    return torch.cat(a_list, dim=0), torch.cat(b_list, dim=0)

@torch.no_grad()
def _count_adapters_ternary(model: torch.nn.Module):
    counts = {
        "A_neg": 0,
        "A_zero": 0,
        "A_pos": 0,
        "A_total": 0,
        "B_neg": 0,
        "B_zero": 0,
        "B_pos": 0,
        "B_total": 0,
    }

    found = False
    for module in model.modules():
        target = None
        if isinstance(module, BitLinearPackedAdapters):
            target = module
        elif hasattr(module, "module") and isinstance(module.module, BitLinearPackedAdapters):
            target = module.module
        if target is None:
            continue
        found = True
        A_tern, _ = ternarize(target.A, mode=target.ternary_mode, groupsize=target.ternary_groupsize)
        B_tern, _ = ternarize(target.B, mode=target.ternary_mode, groupsize=target.ternary_groupsize)

        counts["A_neg"] += (A_tern == -1).sum().item()
        counts["A_zero"] += (A_tern == 0).sum().item()
        counts["A_pos"] += (A_tern == 1).sum().item()
        counts["A_total"] += A_tern.numel()

        counts["B_neg"] += (B_tern == -1).sum().item()
        counts["B_zero"] += (B_tern == 0).sum().item()
        counts["B_pos"] += (B_tern == 1).sum().item()
        counts["B_total"] += B_tern.numel()

    return found, counts


def get_model_tokenizer():
    bitnet_config = BitNetAdaptersConfig.from_pretrained(model_path)
    bitnet_config.optimized_adapters_init = optimized_adapters_init
    bitnet_config.balanced_adapters_init = balanced_adapters_init
    bitnet_config.normalized_adapters_init = normalized_adapters_init
    bitnet_config.optimization_steps = optimization_steps
    bitnet_config.optimization_lr = optimization_lr
    bitnet_config.ternary_mode = ternary_mode
    bitnet_config.ternary_groupsize = ternary_groupsize

    bitnet_config.attn_implementation = "flash_attention_2"
    # bitnet_config.max_position_embeddings = 2048
    
    model = BitNetForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_path,
        config=bitnet_config,
        # torch_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        model_max_length=2048,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
    )
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def train(output_dir, exp_name, trainer_config):
    trainer = ModelTrainer.init_from_config(output_dir=output_dir, config=trainer_config)
    model, tokenizer = get_model_tokenizer()

    dataset_name = trainer_config.get("dataset_name", "alpaca")
    max_seq_len = trainer_config.get("max_seq_length", 2048)

    data_module_train = SFTDataModule(tokenizer, split="train", max_seq_len=max_seq_len, dataset_name=dataset_name)
    data_module_val = SFTDataModule(tokenizer, split="validation", max_seq_len=max_seq_len, dataset_name=dataset_name)

    trainer.train(model, tokenizer, data_module_train, data_module_val, train_with_resume)

    model = getattr(trainer, "model", model)
    model = getattr(model, "module", model)

    # Print adapter ternary statistics AFTER finetuning
    found, counts = _count_adapters_ternary(model)
    if found:
        print(
            f"[After Finetune] A: -1={counts['A_neg']}, 0={counts['A_zero']}, 1={counts['A_pos']} (total={counts['A_total']}); "
            f"B: -1={counts['B_neg']}, 0={counts['B_zero']}, 1={counts['B_pos']} (total={counts['B_total']})"
        )
        A_vec, B_vec = _gather_adapters_flat(model)
        if A_vec is not None and B_vec is not None:
            a_mean, a_std, a_min, a_max = _summary_stats(A_vec)
            b_mean, b_std, b_min, b_max = _summary_stats(B_vec)
            print(
                f"[After Finetune] A fp: mean={a_mean:.5f}, std={a_std:.5f}, min={a_min:.5f}, max={a_max:.5f}; "
                f"B fp: mean={b_mean:.5f}, std={b_std:.5f}, min={b_min:.5f}, max={b_max:.5f}"
            )

    # if is_main_process():
    #     print("TEST BEFORE EVAL")
    #     inference_test_instruct(model, tokenizer)
    #     inference_test(model, tokenizer)

    if is_main_process():
        print("EVALUATING")
        torch.cuda.empty_cache()
        model.eval()
        model.seqlen = 2048
        model.config.use_cache = False
        from ternary_adapters.scripts.ppl_eval import main as main_ppl_eval
        main_ppl_eval(model, tokenizer, wandb_run_name=run_name, lm_eval_num_fewshot=lm_eval_num_fewshot)

    del model
    del tokenizer


def init_wandb():
    if not is_main_process():
        return
    os.environ["WANDB_PROJECT"] = wandb_project
    os.environ["WANDB_LOG_MODEL"] = "false"
    wandb.init(project=wandb_project, name=run_name)


if __name__ == '__main__':
    set_seed(42)
    args = parse_args()
    trainer_config = load_config(args.config)

    run_name = trainer_config.get("run_name", None)
    wandb_project = trainer_config.get("wandb_project", None)
    train_with_resume = trainer_config.get("train_with_resume", False)
    optimized_adapters_init = trainer_config.get("optimized_adapters_init", False)
    optimization_steps = trainer_config.get("optimization_steps", 100)
    optimization_lr = trainer_config.get("optimization_lr", 0.01)
    balanced_adapters_init = trainer_config.get("balanced_adapters_init", False)
    normalized_adapters_init = trainer_config.get("normalized_adapters_init", False)
    ternary_mode = trainer_config.get("ternary_mode", "per_channel")
    ternary_groupsize = trainer_config.get("ternary_groupsize", -1)
    lm_eval_num_fewshot = trainer_config.get("lm_eval_num_fewshot", None)
    # model registry entries may be a local path or HF id; we pass it directly
    model_path = trainer_config.get("model_path", None)
    if model_path is None:
        raise ValueError("model_path must be specified in the config for BitNet training")

    init_wandb()

    print("STARTING BITNET TRAINING")
    output_dir = os.path.join(model_path, run_name)
    train(output_dir, run_name, trainer_config)


