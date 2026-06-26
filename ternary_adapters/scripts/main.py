from ternary_adapters.models.bitnet import BitNet
from ternary_adapters.models.llama32 import LLaMa32, LLaMa32ForCausalLM, LLaMa32Config, LLaMaSQForCausalLM
from ternary_adapters.dataset import SFTDataModule
from ternary_adapters.train import ModelTrainer
from ternary_adapters.utils import get_model_info, set_seed, inference_test, inference_test_instruct
import torch
import os
import argparse
import yaml
from transformers import AutoTokenizer
from ternary_adapters.scripts.calib import calibrate_adapters, _gather_adapters_flat, _summary_stats
from ternary_adapters.scripts.calib_layerwise import calibrate_adapters as calibrate_adapters_layerwise
import wandb
from ternary_adapters.quantization import ternarize
from ternary_adapters.models.llama32.BitLinear import BitLinearFalcon, BitLinearSQ
import subprocess
import sys
from pathlib import Path


def _run_cmd(cmd, cwd=None, env=None):
    print(f"Running command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _format_bytes(n: int) -> str:
    n = int(n)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    f = float(n)
    for u in units:
        if f < 1024.0 or u == units[-1]:
            if u == "B":
                return f"{int(f)} {u}"
            return f"{f:.2f} {u}"
        f /= 1024.0
    return f"{f:.2f} TiB"


def print_model_memory_footprint(model: torch.nn.Module, *, tag: str = "startup") -> None:
    """
    Print an approximate memory footprint from model tensors plus CUDA runtime stats.

    Notes:
    - Parameter/buffer sizes are computed from tensor numel*dtype_size and reflect the
      *model state* memory (not activations/optimizer states).
    - CUDA allocated/reserved reflects the current process state on the active device.
    """
    try:
        model = getattr(model, "module", model)
    except Exception:
        pass

    param_bytes = 0
    trainable_param_bytes = 0
    param_count = 0
    trainable_param_count = 0
    for p in model.parameters(recurse=True):
        if p is None:
            continue
        nbytes = p.numel() * p.element_size()
        param_bytes += nbytes
        param_count += p.numel()
        if p.requires_grad:
            trainable_param_bytes += nbytes
            trainable_param_count += p.numel()

    buffer_bytes = 0
    buffer_count = 0
    for b in model.buffers(recurse=True):
        if b is None:
            continue
        buffer_bytes += b.numel() * b.element_size()
        buffer_count += b.numel()

    device_str = "cpu"
    try:
        device_str = str(next(model.parameters()).device)
    except StopIteration:
        try:
            device_str = str(next(model.buffers()).device)
        except StopIteration:
            device_str = "cpu"

    print(
        f"[Model memory:{tag}] device={device_str} | "
        f"params={param_count:,} ({_format_bytes(param_bytes)}), "
        f"trainable={trainable_param_count:,} ({_format_bytes(trainable_param_bytes)}), "
        f"buffers={buffer_count:,} ({_format_bytes(buffer_bytes)})"
    )

    if torch.cuda.is_available():
        try:
            dev = torch.cuda.current_device()
            allocated = torch.cuda.memory_allocated(dev)
            reserved = torch.cuda.memory_reserved(dev)
            max_alloc = torch.cuda.max_memory_allocated(dev)
            max_res = torch.cuda.max_memory_reserved(dev)
            free, total = torch.cuda.mem_get_info(dev)
            print(
                f"[CUDA memory:{tag}] dev={dev} | "
                f"allocated={_format_bytes(allocated)}, reserved={_format_bytes(reserved)}, "
                f"max_alloc={_format_bytes(max_alloc)}, max_reserved={_format_bytes(max_res)} | "
                f"free={_format_bytes(free)} / total={_format_bytes(total)}"
            )
        except Exception as e:
            print(f"[CUDA memory:{tag}] unavailable ({e})")


def _spinquant_quantize_rotated_model_to_ternary(
    *,
    model,
    output_dir: str,
    exp_name: str,
    model_max_length: int = 2048,
    seed: int = 42,
    nsamples: int = 800,
    w_bits: int = 2,
    w_groupsize: int = -1,
    w_clip: bool = True,
    w_asym: bool = False,
    # Ternary controls
    w_ternary: bool = True,
    w_ternary_mode: str = "per_channel",
    w_ternary_groupsize: int = -1,
):
    """
    Quantize an already-ROTATED SpinQuant model back to ternary weights (PTQ only).

    Assumptions:
    - `model` is already rotated (you loaded SpinQuant rotation previously).
    - `model` still has ActQuantWrapper modules and any required online Hadamard flags set.
      (This is why we preserve ActQuantWrapper when merging LoRA.)

    This does NOT run rotation optimization again. It only runs the PTQ step.
    """
    from types import SimpleNamespace
    from spinquant.eval_utils.main import ptq_model

    out_root = Path(output_dir) / "spinquant_requant" / exp_name
    out_root.mkdir(parents=True, exist_ok=True)
    save_qmodel_path = str(out_root / "qmodel.pth")

    # Build minimal args namespace expected by ptq_model.
    # Critical: rotate=False (model is already rotated).
    ptq_args = SimpleNamespace(
        seed=int(seed),
        rotate=False,
        fp32_had=False,
        # Weight quant
        w_bits=int(w_bits),
        w_groupsize=int(w_groupsize),
        w_asym=bool(w_asym),
        w_rtn=False,  # GPTQ path by default
        w_clip=bool(w_clip),
        nsamples=int(nsamples),
        percdamp=0.01,
        act_order=False,  # avoid act_order buffer permutation issues
        # Ternary weights
        w_ternary=bool(w_ternary),
        w_ternary_mode=str(w_ternary_mode),
        w_ternary_groupsize=int(w_ternary_groupsize),
        # Activation / cache quant left at defaults (no-op)
        a_bits=16,
        a_groupsize=-1,
        a_asym=False,
        a_clip_ratio=1.0,
        k_bits=16,
        k_groupsize=-1,
        k_asym=False,
        k_pre_rope=False,
        k_clip_ratio=1.0,
        v_bits=16,
        v_groupsize=-1,
        v_asym=False,
        v_clip_ratio=1.0,
        int8_down_proj=False,
        export_to_et=False,
        # Save/load
        load_qmodel_path=None,
        save_qmodel_path=save_qmodel_path,
        # misc
        wandb_project=None,
        wandb_run_name=None,
    )

    # ptq_model optionally needs model_args.input_model for wikitext calibration.
    # We pass a minimal model_args pointing to whatever directory we're training from.
    model_args = SimpleNamespace(
        input_model=getattr(model.config, "_name_or_path", "") or "",
    )

    # Ensure max length
    try:
        model.config.max_position_embeddings = int(model_max_length)
    except Exception:
        pass

    model.eval()
    ptq_model(ptq_args, model, model_args=model_args)
    from spinquant.utils.quant_utils import enable_packed_ternary_forward_pass
    enable_packed_ternary_forward_pass(
        model,
        beta_dtype=torch.bfloat16,
        drop_dense_weight=True,
        delete_int_weight_scale=True,
        verbose=True,
    )

    return str(out_root)


def _spinquant_requantize_merged_fp16(
    *,
    merged_model_dir: str,
    output_dir: str,
    exp_name: str,
    model_max_length: int = 2048,
    seed: int = 42,
    rotation_seed: int = 42,
    nsamples: int = 800,
    max_steps: int = 100,
    learning_rate: float = 1.5,
    per_device_train_batch_size: int = 1,
    per_device_eval_batch_size: int = 4,
    logging_steps: int = 1,
    w_bits: int = 2,
    a_bits: int = 16,
    k_bits: int = 16,
    v_bits: int = 16,
    w_groupsize: int = -1,
    w_clip: bool = True,
    w_clip_ptq: bool = True,
    w_asym: bool = False,
    act_order: bool = True,
    # Ternary weights
    w_ternary: bool = True,
    w_ternary_mode: str = "per_channel",
    w_ternary_groupsize: int = -1,
):
    """
    Optional post-merge stage:
    1) Run SpinQuant rotation optimization on merged fp16 checkpoint.
    2) Run SpinQuant PTQ (ternary) using the optimized rotation.

    Outputs:
    - {output_dir}/spinquant_requant/{exp_name}/R.bin
    - {output_dir}/spinquant_requant/{exp_name}/qmodel.pth
    """
    try:
        import spinquant as _sq
        sq_repo_root = Path(_sq.__file__).resolve().parents[1]
    except Exception as e:
        raise RuntimeError(f"SpinQuant is not importable in this environment: {e}")

    out_root = Path(output_dir) / "spinquant_requant" / exp_name
    out_root.mkdir(parents=True, exist_ok=True)
    output_rotation_path = str(out_root)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(sq_repo_root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    common_ptq_args = [
        "--seed", str(seed),
        "--rotation_seed", str(rotation_seed),
        "--nsamples", str(nsamples),
        "--input_model", str(merged_model_dir),
        "--model_max_length", str(model_max_length),
        "--fp16", "False",
        "--bf16", "True",
        "--save_safetensors", "False",
        "--w_bits", str(w_bits),
        "--a_bits", str(a_bits),
        "--k_bits", str(k_bits),
        "--v_bits", str(v_bits),
        "--w_groupsize", str(w_groupsize),
        "--rotate",
    ]
    if w_asym:
        common_ptq_args.append("--w_asym")
    if w_clip:
        common_ptq_args.append("--w_clip")
    if w_ternary:
        common_ptq_args += [
            "--w_ternary",
            "--w_ternary_mode",
            str(w_ternary_mode),
            "--w_ternary_groupsize",
            str(w_ternary_groupsize),
        ]

    # SpinQuant reference workflow (ternary) uses torchrun on scripts:
    # - optimize_rotation.py
    # - ptq_eval.py
    # (see spinquant/scripts_unified/run_experiment.sh). We mirror that here.
    optimize_rotation_py = sq_repo_root / "spinquant" / "optimize_rotation.py"
    ptq_eval_py = sq_repo_root / "spinquant" / "ptq_eval.py"

    # 1) Rotation optimization
    rot_args = [
        "--output_rotation_path", output_rotation_path,
        "--output_dir", output_rotation_path,
        "--logging_dir", output_rotation_path,
        "--log_on_each_node", "False",
        "--per_device_train_batch_size", str(per_device_train_batch_size),
        "--logging_steps", str(logging_steps),
        "--learning_rate", str(learning_rate),
        "--weight_decay", "0.0",
        "--lr_scheduler_type", "linear",
        "--gradient_checkpointing", "True",
        "--max_steps", str(max_steps),
        "--run_name", str(exp_name),
        "--report_to", "wandb",
    ]
    _run_cmd(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1", str(optimize_rotation_py), *common_ptq_args, *rot_args],
        cwd=str(sq_repo_root),
        env=env,
    )

    # 2) PTQ evaluation + save qmodel
    ptq_args = [
        "--do_train", "False",
        "--do_eval", "True",
        "--per_device_eval_batch_size", str(per_device_eval_batch_size),
        "--optimized_rotation_path", str(Path(output_rotation_path) / "R.bin"),
        "--save_qmodel_path", str(Path(output_rotation_path) / "qmodel.pth"),
        "--wandb_project", "ternary_adapters_evals",
        "--wandb_run_name", str(exp_name),
    ]
    if act_order:
        ptq_args.append("--act_order")
    if w_clip_ptq and "--w_clip" not in common_ptq_args:
        ptq_args.append("--w_clip")

    _run_cmd(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1", str(ptq_eval_py), *common_ptq_args, *ptq_args],
        cwd=str(sq_repo_root),
        env=env,
    )

    return output_rotation_path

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
        if isinstance(module, BitLinearSQ) or isinstance(module, BitLinearFalcon):
            target = module
        elif hasattr(module, "module") and isinstance(module.module, BitLinearSQ):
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

    # llama_config = LLaMa32Config.from_json_file(os.path.join(model_path, "config_original.json"))
    llama_config = LLaMa32Config.from_json_file(os.path.join(model_path, "config.json"))
    llama_config.target_modules = target_modules
    llama_config.skip_modules = skip_modules
    llama_config.adapters_path = os.path.join(resume_from_checkpoint, "adapters.pt") if resume_from_checkpoint else None
    llama_config.adapters_merged = False
    llama_config.gradual_quant = gradual_quant
    llama_config.use_rmsnorm = use_rmsnorm
    llama_config.use_cache = False
    llama_config.is_spinquant = is_spinquant
    llama_config.spinquant_rotation_path = spinquant_rotation_path
    llama_config.spinquant_qmodel_path = spinquant_qmodel_path
    llama_config.optimized_adapters_init = optimized_adapters_init
    llama_config.balanced_adapters_init = balanced_adapters_init
    llama_config.normalized_adapters_init = normalized_adapters_init
    llama_config.optimization_steps = optimization_steps
    llama_config.optimization_lr = optimization_lr
    llama_config.ternary_mode = ternary_mode
    llama_config.ternary_groupsize = ternary_groupsize
    llama_config.is_falcon = is_falcon
    llama_config.adapter_type = adapter_type
    llama_config.lora_r = lora_r
    llama_config.lora_alpha = lora_alpha
    llama_config.lora_dropout = lora_dropout
    llama_config.merge_before_eval = merge_before_eval
    llama_config.requantize_with_spinquant = requantize_with_spinquant

    llama_config.attn_implementation = "flash_attention_2"
    # llama_config.max_position_embeddings = 2048

    model = MODEL_CLASS.from_pretrained(
        pretrained_model_name_or_path=model_path,
        config=llama_config,
        torch_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        model_max_length=llama_config.max_position_embeddings,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
    )
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer
    

def train(output_dir, exp_name, trainer_config):
    # --- TRAINING INIT ---    
    trainer = ModelTrainer.init_from_config(output_dir=output_dir, config=trainer_config)

    model, tokenizer = get_model_tokenizer()

    # --- CALIBRATION ---
    if trainer_config.get("calibrate", False):
        if is_main_process():
            print("CALIBRATION: Starting adapter calibration on WikiText-2...")
        # calibrate_adapters(model, tokenizer, trainer_config)
        calibrate_adapters_layerwise(model, tokenizer, trainer_config)
        if is_main_process():
            print("CALIBRATION: Completed.")

    if is_main_process():
        print_model_memory_footprint(model, tag="pre-train")

    dataset_name = trainer_config.get("dataset_name", "alpaca")
    max_seq_len = trainer_config.get("max_seq_length", 2048)
    
    data_module_train = SFTDataModule(tokenizer, split="train", max_seq_len=max_seq_len, dataset_name=dataset_name)
    data_module_val = SFTDataModule(tokenizer, split="validation", max_seq_len=max_seq_len, dataset_name=dataset_name)

    model._verify_trainable_params()
    model._cleanup_fp_buffers()
    trainer.train(model, tokenizer, data_module_train, data_module_val, train_with_resume)

    # Use the potentially wrapped model from trainer; unwrap if DDP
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
    #     print("TEST BEFORE MERGE")
    #     inference_test_instruct(model, tokenizer)
    #     inference_test(model, tokenizer)
    

    # --- EVALUATE ---
    if is_main_process():
        from ternary_adapters.scripts.ppl_eval import main as main_ppl_eval

        merged_dir = None
        adapter_type_cfg = getattr(model.config, "adapter_type", "ternary")
        merge_before_eval_cfg = getattr(model.config, "merge_before_eval", False)
        requantize_cfg = getattr(model.config, "requantize_with_spinquant", False)

        do_merge_fp16 = (adapter_type_cfg == "lora") and (merge_before_eval_cfg or requantize_cfg)

        # Merge LoRA into fp16 (and save merged model) before evaluation when requested/needed.
        if do_merge_fp16:
            print("MERGING LoRA into bf16 weights before evaluation...")
            model.merge_lora_to_fp16(dtype=torch.bfloat16)
            merged_dir = os.path.join(output_dir, "merged_fp16")
            os.makedirs(merged_dir, exist_ok=True)
            # Option B: do NOT save full model weights here.
            # Keeping ActQuantWrapper means wrapper.weight and wrapper.module.weight may share storage,
            # which breaks safe serialization. For our pipeline we only need adapters + config.
            model.save_pretrained(merged_dir, save_adapters_only=True)
            tokenizer.save_pretrained(merged_dir)
            print(f"Saved merged adapters/config to {merged_dir} (no full weights)")

            print("EVALUATING (BF16 MERGED)")
            wandb_name = run_name + "_bf16_merged"
        else:
            print("EVALUATING")
            wandb_name = run_name

        torch.cuda.empty_cache()
        model.eval()
        model.seqlen = 2048
        model.config.use_cache = False
        main_ppl_eval(model, tokenizer, wandb_run_name=wandb_name, lm_eval_num_fewshot=lm_eval_num_fewshot)

        # Optional: after evaluating merged model, quantize back to ternary in the
        # already-rotated SpinQuant space (PTQ only; no rotation optimization).
        if (adapter_type_cfg == "lora") and requantize_cfg:
            if merged_dir is None:
                raise RuntimeError("Internal error: requantize_with_spinquant requires merged_dir but it is None.")

            print("RE-QUANTIZING merged model with SpinQuant (PTQ only; model already rotated)...")
            sq_out_dir = _spinquant_quantize_rotated_model_to_ternary(
                model=model,
                output_dir=output_dir,
                exp_name=run_name + "_bf16_merged_requant_ternary",
                model_max_length=int(getattr(model.config, "max_position_embeddings", 2048)),
                seed=int(trainer_config.get("seed", 42)),
                nsamples=int(trainer_config.get("spinquant_nsamples", 800)),
                w_bits=int(trainer_config.get("spinquant_w_bits", 2)),
                w_groupsize=int(trainer_config.get("spinquant_w_groupsize", -1)),
                w_clip=bool(trainer_config.get("spinquant_w_clip", True)),
                w_asym=bool(trainer_config.get("spinquant_w_asym", False)),
                w_ternary=True,
                w_ternary_mode=str(trainer_config.get("ternary_mode", "per_channel")),
                w_ternary_groupsize=int(trainer_config.get("ternary_groupsize", -1)),
            )

            # Evaluate the quantized (ternary SpinQuant) model using the same harness,
            # in-place (avoid re-loading & re-rotating).
            torch.cuda.empty_cache()
            model.eval()
            model.seqlen = 2048
            model.config.use_cache = False
            main_ppl_eval(model, tokenizer, wandb_run_name=run_name + "_bf16_merged_requant_ternary", lm_eval_num_fewshot=lm_eval_num_fewshot)

    # --- CLEANUP ---
    del model
    del tokenizer

def validate_checkpoint():
    if resume_from_checkpoint is not None:
        if not os.path.exists(resume_from_checkpoint):
            raise ValueError(f"Checkpoint {resume_from_checkpoint} does not exist.")
        if not os.path.isdir(resume_from_checkpoint):
            raise ValueError(f"Checkpoint {resume_from_checkpoint} is not a directory.")
        if not os.path.exists(os.path.join(resume_from_checkpoint, "adapters.pt")):
            raise ValueError(f"Checkpoint {resume_from_checkpoint} does not contain adapters.pt.")
        if not os.path.exists(os.path.join(resume_from_checkpoint, "config.json")):
            raise ValueError(f"Checkpoint {resume_from_checkpoint} does not contain config.json.")
        if not os.path.exists(os.path.join(resume_from_checkpoint, "model.safetensors")):
            raise ValueError(f"Checkpoint {resume_from_checkpoint} does not contain model.safetensors.")
        print(f"Resuming from checkpoint: {resume_from_checkpoint}")
    else:
        print("No checkpoint to resume from.")

def init_wandb():
    if not is_main_process():
        return
    os.environ["WANDB_PROJECT"]=wandb_project
    os.environ["WANDB_LOG_MODEL"]="false"
    # Ensure calibration and training share the same run
    run_id = os.environ.get("WANDB_RUN_ID", "")
    if not run_id:
        try:
            run_id = wandb.util.generate_id()
        except Exception:
            run_id = ""
    if run_id:
        os.environ["WANDB_RUN_ID"] = run_id
        os.environ["WANDB_RESUME"] = "allow"
        wandb.init(project=wandb_project, name=run_name, id=run_id, resume="allow")
    else:
        wandb.init(project=wandb_project, name=run_name)

    wandb.config.update(trainer_config, allow_val_change=True)
    wandb.config.update({"config_path": os.path.abspath(args.config)}, allow_val_change=True)
    wandb.save(os.path.abspath(args.config))

if __name__ == '__main__':
    args = parse_args()
    trainer_config = load_config(args.config)
    set_seed(int(trainer_config.get("seed", 42)))

    # --- EXPERIMENT args ---
    run_name = trainer_config.get("run_name", None)
    wandb_project = trainer_config.get("wandb_project", None)
    target_modules = trainer_config["target_modules"]
    skip_modules = trainer_config["skip_modules"]
    resume_from_checkpoint = trainer_config.get("resume_from_checkpoint", None)
    train_with_resume = trainer_config.get("train_with_resume", False)
    gradual_quant = trainer_config.get("gradual_quant", False)
    use_rmsnorm = trainer_config.get("use_rmsnorm", False)
    is_spinquant = trainer_config.get("is_spinquant", False)
    spinquant_rotation_path = trainer_config.get("spinquant_rotation_path", None)
    spinquant_qmodel_path = trainer_config.get("spinquant_qmodel_path", None)
    optimized_adapters_init = trainer_config.get("optimized_adapters_init", False)
    balanced_adapters_init = trainer_config.get("balanced_adapters_init", False)
    normalized_adapters_init = trainer_config.get("normalized_adapters_init", False)
    optimization_steps = trainer_config.get("optimization_steps", 100)
    optimization_lr = trainer_config.get("optimization_lr", 0.01)
    ternary_mode = trainer_config.get("ternary_mode", "per_tensor")
    ternary_groupsize = trainer_config.get("ternary_groupsize", -1)
    lm_eval_num_fewshot = trainer_config.get("lm_eval_num_fewshot", None)
    is_falcon = trainer_config.get("is_falcon", False)
    adapter_type = trainer_config.get("adapter_type", "ternary")
    lora_r = trainer_config.get("lora_r", 1)
    lora_alpha = trainer_config.get("lora_alpha", 1)
    lora_dropout = trainer_config.get("lora_dropout", 0.0)
    merge_before_eval = trainer_config.get("merge_before_eval", False)
    requantize_with_spinquant = trainer_config.get("requantize_with_spinquant", False)

    MODEL_CLASS = LLaMaSQForCausalLM if is_spinquant else LLaMa32ForCausalLM
    # validate_checkpoint()
    init_wandb()


    # --- MODEL INIT ---
    model_name = trainer_config.get("model_name", None)
    model_path = trainer_config.get("model_path", None)

    # --- MODEL ORIGINAL ---
    # llama_config = LLaMa32Config.from_json_file(os.path.join(model_path, "config_original.json"))
    # llama_config.convert_to_peft = False
    # llama_config.target_modules = []
    # llama_config.skip_modules = []

    # model = LLaMa32ForCausalLM.from_pretrained(
    #     pretrained_model_name_or_path=model_path,
    #     config=llama_config
    # ).to("cuda")

    # tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # tokenizer.pad_token = tokenizer.eos_token
    # print("TEST ORIGINAL")
    # inference_test_instruct(model, tokenizer)
    # inference_test(model, tokenizer)
    # del model
    # del tokenizer

    # # --- MODEL CONVERTED ---
    # llama_config = LLaMa32Config.from_json_file(os.path.join(model_path, "config_original.json"))
    # llama_config.target_modules = target_modules
    # llama_config.skip_modules = skip_modules

    # model = LLaMa32ForCausalLM.from_pretrained(
    #     pretrained_model_name_or_path=model_path,
    #     config=llama_config
    # ).to("cuda")

    # tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # tokenizer.pad_token = tokenizer.eos_token
    # print("TEST CONVERTED")
    # inference_test_instruct(model, tokenizer)
    # inference_test(model, tokenizer)
    # del model
    # del tokenizer

    # --- TRAINING ---
    print("STARTING TRAINING")
    output_dir = os.path.join(model_path, run_name)
    train(output_dir, run_name, trainer_config)

    # --- LOAD TRAINED MODEL ---
    # torch.cuda.empty_cache()

    # model = MODEL_CLASS.from_pretrained(
    #     pretrained_model_name_or_path=model_path,
    #     config=output_dir
    # ).to("cuda")
    
    # tokenizer = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=True)
    # tokenizer.pad_token = tokenizer.eos_token
    # print("TEST LOAD")
    # inference_test_instruct(model, tokenizer)
    # inference_test(model, tokenizer)
    
    # print("TEST LOAD MERGED")
    # model.merge()
    # inference_test_instruct(model)
    # inference_test(model)