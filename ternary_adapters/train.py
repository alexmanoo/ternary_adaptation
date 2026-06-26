import torch
from trl import SFTTrainer, SFTConfig
import os
import time
import wandb
from ternary_adapters.utils import set_seed
from transformers import TrainerCallback, TrainerState, TrainerControl
from ternary_adapters.models.llama32.BitLinear import BitLinearSimple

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

class ModelTrainer:
    def __init__(self, 
                 output_dir, 
                 run_name, 
                 per_device_train_batch_size=1,
                 learning_rate=2e-4, 
                 gradient_accumulation_steps=4,
                 warmup_steps=0,
                 warmup_ratio=0.03,
                 max_steps=-1,
                 logging_steps=1,
                 num_train_epochs=1,
                 lr_scheduler_type="linear",
                 weight_decay=0,
                 eval_strategy="steps",
                 eval_steps=None,
                 eval_on_start=True,
                 per_device_eval_batch_size=8,
                 eval_accumulation_steps=4,
                 save_strategy="epoch",
                 save_steps=1000,
                 save_total_limit=1,
                 report_to="wandb",
                 max_seq_length=2048,
                 seed=42,
                 wandb_project="ternary_adapters",
                 bf16=False,
                 resume_from_checkpoint=None
                 ):
        self.output_dir = output_dir
        self.run_name = run_name
        self.per_device_train_batch_size = per_device_train_batch_size
        self.learning_rate = learning_rate
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_steps = warmup_steps
        self.warmup_ratio = warmup_ratio
        self.max_steps = max_steps
        self.logging_steps = logging_steps
        self.num_train_epochs = num_train_epochs
        self.lr_scheduler_type = lr_scheduler_type
        self.weight_decay = weight_decay
        self.eval_strategy = eval_strategy
        self.eval_steps = eval_steps
        self.eval_on_start = eval_on_start
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.eval_accumulation_steps = eval_accumulation_steps
        self.save_strategy = save_strategy
        self.save_steps = save_steps
        self.save_total_limit = save_total_limit
        self.report_to = report_to
        self.max_seq_length = max_seq_length
        self.seed = seed
        self.wandb_project = wandb_project
        self.bf16 = bf16
        self.resume_from_checkpoint = resume_from_checkpoint
        self.set_wandb_vars()

        self.training_args = SFTConfig(
            output_dir=self.output_dir,
            per_device_train_batch_size=self.per_device_train_batch_size,
            learning_rate=self.learning_rate,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            warmup_steps=self.warmup_steps,
            warmup_ratio=self.warmup_ratio,
            max_steps=self.max_steps,
            logging_steps=self.logging_steps,
            num_train_epochs=self.num_train_epochs,
            lr_scheduler_type=self.lr_scheduler_type,
            weight_decay=self.weight_decay,
            eval_strategy=self.eval_strategy,
            eval_steps=self.eval_steps,
            eval_on_start=self.eval_on_start,
            per_device_eval_batch_size=self.per_device_eval_batch_size,
            eval_accumulation_steps=self.eval_accumulation_steps,
            save_strategy=self.save_strategy,
            save_steps=self.save_steps,
            save_total_limit=self.save_total_limit,
            report_to=self.report_to,
            run_name=self.run_name,
            max_length=self.max_seq_length,
            seed=self.seed,
            data_seed=self.seed,
            resume_from_checkpoint=self.resume_from_checkpoint,
            remove_unused_columns=False,
            bf16=self.bf16,
            fp16=False,
            gradient_checkpointing=True,
            dataloader_pin_memory=False,
        )


    def train(self, model, tokenizer, data_module_train, data_module_val, train_with_resume):
        dataset_train = data_module_train.dataset.dataset
        data_collator_train = data_module_train.data_collator

        dataset_val = data_module_val.dataset.dataset
        # data_collator_val = data_module_val.data_collator

        callbacks = [self.StabilityStatsCallback(logging_steps=self.logging_steps)]
        if model.config.gradual_quant:
            callbacks.append(self.GradualQuantCallback())
        print("→ GRADUAL QUANTIZATION:", model.config.gradual_quant)

        # if there is a is_quantized and it is true, set it to false
        if getattr(model, "is_quantized", False):
            model.is_quantized = False
            print("→ IS_QUANTIZED:", model.is_quantized)

        # Keep python/numpy/torch RNG in sync with training_args.seed
        set_seed(int(self.seed))
        model.train()

        # Ensure gradient checkpointing works with frozen base params by enabling
        # grads on input embeddings and disabling cache when requested.
        if getattr(self.training_args, "gradient_checkpointing", False):
            # Some custom model classes may not implement these helpers; guard calls.
            try:
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable()
            except Exception as e:
                print(f"Warning: gradient_checkpointing_enable failed: {e}")
            try:
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            except Exception as e:
                print(f"Warning: enable_input_require_grads failed: {e}")
            # Make sure cache is off for checkpointing stability
            try:
                if hasattr(model, "config"):
                    model.config.use_cache = False
                if hasattr(model, "model") and hasattr(model.model, "config"):
                    model.model.config.use_cache = False
            except Exception as e:
                print(f"Warning: disabling use_cache failed: {e}")

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset_train,
            eval_dataset=dataset_val,
            processing_class=tokenizer,
            args=self.training_args,
            data_collator=data_collator_train,
            callbacks=callbacks,
        )

        print("→ WORLD_SIZE:", os.environ.get("WORLD_SIZE"))
        print("→ RANK      :", os.environ.get("RANK"))
        print("→ LOCAL_RANK:", os.environ.get("LOCAL_RANK"))

        if train_with_resume:
            trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
        else:
            trainer.train()
        if is_main_process():
            trainer.model.save_pretrained(self.output_dir)
            trainer.processing_class.save_pretrained(self.output_dir)
            print(f"Model and tokenizer saved to {self.output_dir}")


    def set_wandb_vars(self):
        os.environ["WANDB_PROJECT"]=self.wandb_project
        os.environ["WANDB_LOG_MODEL"]="false"

    @classmethod
    def init_from_config(cls, output_dir, config):
        return cls(
            output_dir=output_dir,
            run_name=config["run_name"],
            per_device_train_batch_size=config["per_device_train_batch_size"],
            learning_rate=config["learning_rate"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            warmup_steps=config["warmup_steps"],
            warmup_ratio=config["warmup_ratio"],
            max_steps=config["max_steps"],
            logging_steps=config["logging_steps"],
            num_train_epochs=config["num_train_epochs"],
            lr_scheduler_type=config["lr_scheduler_type"],
            weight_decay=config["weight_decay"],
            eval_strategy=config["eval_strategy"],
            eval_steps=config["eval_steps"],
            eval_on_start=config["eval_on_start"],
            per_device_eval_batch_size=config["per_device_eval_batch_size"],
            eval_accumulation_steps=config["eval_accumulation_steps"],
            save_strategy=config["save_strategy"],
            save_steps=config["save_steps"],
            save_total_limit=config["save_total_limit"],
            report_to=config["report_to"],
            max_seq_length=config["max_seq_length"],
            seed=config["seed"],
            wandb_project=config["wandb_project"],
            bf16=config["bf16"],
            resume_from_checkpoint=config["resume_from_checkpoint"]
        )
    

    class GradualQuantCallback(TrainerCallback):
        def on_step_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
            total_steps = state.max_steps
            step = state.global_step

            lambda_quant = min(2 * step / total_steps, 1.0)

            # grab the model from kwargs (HF passes it here)
            model = kwargs.get("model", None)
            if model is None:
                print("Model not found in kwargs.")
                return

            # update every BitLinearSimple.quant_lambda buffer
            for module in model.modules():
                if isinstance(module, BitLinearSimple):
                    module.lambda_quant.fill_(lambda_quant)

    class StabilityStatsCallback(TrainerCallback):
        def __init__(self, logging_steps=1):
            self.logging_steps = max(1, int(logging_steps))
            self._epoch_start_time = None

        def _should_log(self):
            return is_main_process() and wandb.run is not None

        def _grad_variance(self, model):
            total_numel = 0
            grad_sum = 0.0
            grad_sq_sum = 0.0

            for p in model.parameters():
                if p.grad is None or not p.requires_grad:
                    continue
                grad = p.grad.detach().float()
                total_numel += grad.numel()
                grad_sum += grad.sum().item()
                grad_sq_sum += (grad * grad).sum().item()

            if total_numel == 0:
                return None

            mean = grad_sum / total_numel
            return (grad_sq_sum / total_numel) - (mean * mean)

        def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
            if not self._should_log():
                return
            wandb.define_metric("stability_stats/global_step")
            wandb.define_metric("stability_stats/epoch")
            wandb.define_metric("stability_stats/*", step_metric="stability_stats/global_step")

        def on_epoch_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
            self._epoch_start_time = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        def on_pre_optimizer_step(self, args, state: TrainerState, control: TrainerControl, model=None, **kwargs):
            if not self._should_log() or model is None:
                return
            if state.global_step % self.logging_steps != 0:
                return

            grad_var = self._grad_variance(model)
            if grad_var is None:
                return

            wandb.log(
                {
                    "stability_stats/global_step": state.global_step,
                    "stability_stats/epoch": float(state.epoch or 0.0),
                    "stability_stats/gradient_variance": grad_var,
                }
            )

        def on_epoch_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
            if not self._should_log():
                return

            payload = {
                "stability_stats/global_step": state.global_step,
                "stability_stats/epoch": float(state.epoch or 0.0),
            }

            if self._epoch_start_time is not None:
                payload["stability_stats/epoch_time_s"] = time.perf_counter() - self._epoch_start_time

            if torch.cuda.is_available():
                payload["stability_stats/peak_vram_gb"] = torch.cuda.max_memory_allocated() / (1024 ** 3)

            wandb.log(payload)