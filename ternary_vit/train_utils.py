from __future__ import annotations

import builtins
import datetime
import math
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def setup_for_distributed(is_master: bool) -> None:
    """
    Disable printing when not in master process.
    """

    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        force = force or (get_world_size() > 8)
        if is_master or force:
            now = datetime.datetime.now().time()
            builtin_print(f"[{now}] ", end="")
            builtin_print(*args, **kwargs)

    builtins.print = print


def init_distributed_mode(args) -> None:
    """
    Minimal torchrun-compatible distributed init.

    Expects env vars from `torchrun`:
    - RANK, WORLD_SIZE, LOCAL_RANK
    """

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ.get("LOCAL_RANK", "0"))
        args.distributed = True
    else:
        print("Not using distributed mode")
        args.rank = 0
        args.world_size = 1
        args.gpu = 0
        args.distributed = False
        setup_for_distributed(is_master=True)
        return

    torch.cuda.set_device(args.gpu)
    backend = "nccl"
    print(f"| distributed init (rank {args.rank}): {args.dist_url}, gpu {args.gpu}", flush=True)
    dist.init_process_group(backend=backend, init_method=args.dist_url, world_size=args.world_size, rank=args.rank)
    dist.barrier()
    setup_for_distributed(args.rank == 0)


def all_reduce_mean(x: float) -> float:
    ws = get_world_size()
    if ws <= 1:
        return float(x)
    t = torch.tensor(float(x), device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(t)
    t /= ws
    return float(t.item())


class SmoothedValue:
    def __init__(self, window_size: int = 20, fmt: Optional[str] = None) -> None:
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt or "{median:.4f} ({global_avg:.4f})"

    def update(self, value: float, n: int = 1) -> None:
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self) -> None:
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device="cuda")
        dist.barrier()
        dist.all_reduce(t)
        cnt, tot = t.tolist()
        self.count = int(cnt)
        self.total = float(tot)

    @property
    def median(self) -> float:
        d = torch.tensor(list(self.deque))
        return float(d.median().item()) if len(self.deque) else 0.0

    @property
    def avg(self) -> float:
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return float(d.mean().item()) if len(self.deque) else 0.0

    @property
    def global_avg(self) -> float:
        return self.total / max(1, self.count)

    @property
    def value(self) -> float:
        """Most recent value (0.0 if empty)."""
        return float(self.deque[-1]) if len(self.deque) else 0.0

    def __str__(self) -> str:
        # Keep compatibility with MAE/timm-style format strings which often use `{value}`.
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            value=self.value,
        )


class MetricLogger:
    def __init__(self, delimiter: str = "  ") -> None:
        self.meters: Dict[str, SmoothedValue] = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            self.meters[k].update(float(v))

    def add_meter(self, name: str, meter: SmoothedValue) -> None:
        self.meters[name] = meter

    def synchronize_between_processes(self) -> None:
        for m in self.meters.values():
            m.synchronize_between_processes()

    def __str__(self) -> str:
        return self.delimiter.join([f"{name}: {meter}" for name, meter in self.meters.items()])

    def log_every(self, iterable: Iterable, print_freq: int, header: str = ""):
        i = 0
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt="{avg:.4f}")
        data_time = SmoothedValue(fmt="{avg:.4f}")
        space_fmt = ":" + str(len(str(len(iterable)))) + "d"
        log_msg = self.delimiter.join(
            [
                header,
                "[{0" + space_fmt + "}/{1}]",
                "eta: {eta}",
                "{meters}",
                "time: {time}",
                "data: {data}",
                "max mem: {memory:.0f}",
            ]
        )
        MB = 1024.0 * 1024.0

        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                memory = torch.cuda.max_memory_allocated() / MB if torch.cuda.is_available() else 0
                print(
                    log_msg.format(
                        i,
                        len(iterable),
                        eta=eta_string,
                        meters=str(self),
                        time=str(iter_time),
                        data=str(data_time),
                        memory=memory,
                    )
                )
            i += 1
            end = time.time()

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"{header} Total time: {total_time_str} ({total_time / max(1, len(iterable)):.4f} s / it)")


def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch: float, args) -> float:
    """
    Half-cycle cosine LR schedule with linear warmup.
    `epoch` is fractional: epoch_idx + iter/iters_per_epoch.
    """

    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / max(1e-8, args.warmup_epochs)
    else:
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs))
        )

    for pg in optimizer.param_groups:
        scale = pg.get("lr_scale", 1.0)
        pg["lr"] = lr * scale
    return float(lr)


@dataclass
class AmpScaler:
    scaler: torch.cuda.amp.GradScaler

    @classmethod
    def create(cls) -> "AmpScaler":
        # GradScaler is a CUDA feature; when CUDA is unavailable, keep it disabled.
        return cls(torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available()))

    def state_dict(self) -> Dict[str, Any]:
        return self.scaler.state_dict()

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.scaler.load_state_dict(state)


def _get_grad_norm(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return torch.tensor(0.0)
    norm_type = float(norm_type)
    device = params[0].grad.device
    if norm_type == math.inf:
        total_norm = max(p.grad.detach().abs().max().to(device) for p in params)
    else:
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in params]),
            norm_type,
        )
    return total_norm


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    amp: AmpScaler,
    max_norm: Optional[float] = None,
    mixup_fn=None,
    log_writer=None,
    wandb_run=None,
    args=None,
) -> Dict[str, float]:
    model.train(True)
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"
    print_freq = 20

    accum_iter = int(getattr(args, "accum_iter", 1) or 1)
    optimizer.zero_grad(set_to_none=True)

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if data_iter_step % accum_iter == 0:
            adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(samples)
            loss = criterion(outputs, targets)

        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise RuntimeError(f"Loss is {loss_value}, stopping training.")

        loss = loss / accum_iter
        amp.scaler.scale(loss).backward()

        if (data_iter_step + 1) % accum_iter == 0:
            if max_norm is not None:
                amp.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            amp.scaler.step(optimizer)
            amp.scaler.update()
            optimizer.zero_grad(set_to_none=True)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=max(pg["lr"] for pg in optimizer.param_groups))

        loss_value_reduce = all_reduce_mean(loss_value)
        if (data_iter_step + 1) % accum_iter == 0 and is_main_process():
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            lr_value = float(max(pg["lr"] for pg in optimizer.param_groups))
            if log_writer is not None:
                log_writer.add_scalar("loss", loss_value_reduce, epoch_1000x)
                log_writer.add_scalar("lr", lr_value, epoch_1000x)
            if wandb_run is not None:
                wandb_run.log(
                    {"train/loss": float(loss_value_reduce), "train/lr": lr_value, "epoch": int(epoch)},
                    step=epoch_1000x,
                )

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: m.global_avg for k, m in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader: Iterable, model: torch.nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    metric_logger = MetricLogger(delimiter="  ")
    header = "Test:"
    criterion = torch.nn.CrossEntropyLoss()

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            output = model(images)
            loss = criterion(output, target)

        # top1/top5
        max_k = min(5, output.shape[-1])
        _, pred = output.topk(max_k, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        acc1 = correct[:1].reshape(-1).float().sum(0) * (100.0 / images.size(0))
        acc5 = correct[:max_k].reshape(-1).float().sum(0) * (100.0 / images.size(0))

        batch_size = images.size(0)
        metric_logger.meters["loss"].update(float(loss.item()), n=batch_size)
        metric_logger.meters["acc1"].update(float(acc1.item()), n=batch_size)
        metric_logger.meters["acc5"].update(float(acc5.item()), n=batch_size)

    metric_logger.synchronize_between_processes()
    return {k: m.global_avg for k, m in metric_logger.meters.items()}


def save_checkpoint(
    output_dir: str,
    *,
    epoch: int,
    model_without_ddp: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    amp: AmpScaler,
    args,
) -> Path:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"checkpoint-{epoch}.pth"
    payload = {
        "model": model_without_ddp.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "scaler": amp.state_dict(),
        "args": vars(args),
    }
    if is_main_process():
        torch.save(payload, path)
    return path


def load_checkpoint_if_present(
    args,
    *,
    model_without_ddp: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    amp: Optional[AmpScaler] = None,
) -> None:
    if not getattr(args, "resume", ""):
        return

    ckpt = torch.load(args.resume, map_location="cpu")

    # Our `checkpoint-*.pth` format
    if isinstance(ckpt, dict) and "model" in ckpt:
        model_without_ddp.load_state_dict(ckpt["model"])
        print(f"Resume checkpoint {args.resume}")
        if optimizer is not None and "optimizer" in ckpt and not getattr(args, "eval", False):
            optimizer.load_state_dict(ckpt["optimizer"])
            args.start_epoch = int(ckpt.get("epoch", -1)) + 1
            if amp is not None and "scaler" in ckpt:
                amp.load_state_dict(ckpt["scaler"])
            print("With optimizer & scaler state.")
        return

    # Our `full_checkpoint.pt` format (encoder/head)
    if isinstance(ckpt, dict) and "encoder" in ckpt and "head" in ckpt:
        missing = []
        vision = getattr(model_without_ddp, "vision_model", None)
        if vision is None:
            raise ValueError("Model has no `vision_model` to load encoder into.")
        vision.load_state_dict(ckpt["encoder"])
        head = getattr(model_without_ddp, "head", None)
        if head is not None:
            head.load_state_dict(ckpt["head"])
        else:
            missing.append("head")
        print(f"Loaded encoder/head from {args.resume}. Missing: {missing}")
        return

    raise ValueError(f"Unrecognized checkpoint format at {args.resume}")

