"""Hardware detection and parallel execution for student training.

single  one process: one GPU, the CPU, or layers spread over the GPUs
ddp     one full model copy per GPU; gradients summed once per update
fsdp    model split across GPUs; for full fine-tuning that does not fit one GPU

ddp sums gradients itself instead of using DistributedDataParallel, because
the chunked LoRA loss calls the backbone directly and bypasses its hooks.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

STRATEGIES = ("auto", "single", "ddp", "fsdp")

# Rank 0 can spend minutes merging and saving the final model while the other
# ranks wait. If one rank dies inside a collective (e.g. an fsdp all-gather),
# the others abort after this long instead of waiting forever.
_COLLECTIVE_TIMEOUT = timedelta(minutes=30)

# Share of GPU memory the estimate may claim; the rest covers the CUDA
# context, allocator fragmentation and activations the estimate leaves out.
_GPU_MEMORY_BUDGET = 0.8

# Peak bytes per logit value in the full fine-tuning loss backward: the float32
# log-softmax, its gradient and the input gradient (measured, bf16 and fp32).
_LOSS_BYTES_PER_LOGIT = 12

_GIB = 1024**3


def available_cpu_cores() -> int:
    """Return the CPU cores this process may use, honouring container limits.

    ``os.cpu_count()`` reports the host's cores; a container limited to fewer
    would oversubscribe its CPU quota if every core got a thread.
    """
    limits: list[int] = []
    try:
        limits.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        limits.append(os.cpu_count() or 1)

    quota_files = (
        (Path("/sys/fs/cgroup/cpu.max"), None),
        (
            Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
            Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        ),
    )
    for quota_path, period_path in quota_files:
        try:
            if period_path is None:
                quota, period = quota_path.read_text().split()[:2]
            else:
                quota = quota_path.read_text().strip()
                period = period_path.read_text().strip()
        except (OSError, ValueError):
            continue
        if quota not in ("max", "-1") and int(period) > 0:
            limits.append(max(1, math.floor(int(quota) / int(period))))
        break

    return max(1, min(limits))


def validate_strategy(value: object) -> str:
    if value not in STRATEGIES:
        raise ValueError(f"parallel must be one of {', '.join(STRATEGIES)}")
    return str(value)


def launched_by_torchrun() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def processes_to_launch(requested: str) -> int:
    """Return how many training processes to start, or 1 to train in-process."""
    if requested == "single" or not torch.cuda.is_available():
        return 1
    gpus = torch.cuda.device_count()
    if gpus < 2:
        if requested in ("ddp", "fsdp"):
            print(f"  parallel={requested} needs at least two GPUs; training on one")
        return 1
    return int(gpus)


def set_memory_allocator_defaults(environment: dict[str, str] | None = None) -> None:
    """Prefer expandable CUDA segments, which reduce fragmentation OOMs.

    The allocator reads this setting at its first CUDA allocation, so it must
    be set before any tensor reaches a GPU. A user setting always wins.
    """
    target = os.environ if environment is None else environment
    if "PYTORCH_CUDA_ALLOC_CONF" not in target and "PYTORCH_ALLOC_CONF" not in target:
        target["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def launch(nproc: int, arguments: list[str]) -> None:
    """Run ``python -m parser.student.train`` once per GPU through torchrun."""
    environment = dict(os.environ)
    set_memory_allocator_defaults(environment)
    environment.setdefault(
        "OMP_NUM_THREADS", str(max(1, available_cpu_cores() // nproc))
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={nproc}",
        "-m",
        "parser.student.train",
        *arguments,
    ]
    print(f"  Launching {nproc} training processes, one per GPU", flush=True)
    completed = subprocess.run(command, env=environment, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Distributed student training failed (exit {completed.returncode}); "
            "see the error above. If a training checkpoint was saved, rerunning "
            "the same command resumes from it"
        )


@dataclass(frozen=True)
class ParallelContext:
    """Where this process trains and how it relates to the other processes."""

    world_size: int
    rank: int
    local_rank: int
    device: torch.device

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def initialize() -> ParallelContext:
    """Join the process group started by torchrun, or describe a lone process."""
    set_memory_allocator_defaults()
    cores = available_cpu_cores()

    if not launched_by_torchrun():
        torch.set_num_threads(cores)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return ParallelContext(world_size=1, rank=0, local_rank=0, device=device)

    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(max(1, cores // world_size))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            timeout=_COLLECTIVE_TIMEOUT,
            **({"device_id": device} if backend == "nccl" else {}),
        )
    return ParallelContext(world_size, rank, local_rank, device)


def shutdown(context: ParallelContext) -> None:
    if context.distributed and dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------
# Strategy selection
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class FullFinetuneEstimate:
    replica_gib: float
    sharded_gib: float
    gpu_gib: float

    def replica_fits(self) -> bool:
        return self.replica_gib <= self.gpu_gib * _GPU_MEMORY_BUDGET

    def sharded_fits(self) -> bool:
        return self.sharded_gib <= self.gpu_gib * _GPU_MEMORY_BUDGET


def estimate_full_finetune(
    base_model: str,
    *,
    bytes_per_value: int,
    sequence_length: int,
    batch_size: int,
    world_size: int,
    gpu_memory_bytes: int,
) -> FullFinetuneEstimate:
    """Estimate per-GPU memory for full fine-tuning without loading weights.

    Weights, gradients and the two AdamW moments share the model dtype
    (4 values per parameter); fsdp divides them by the number of GPUs. The
    loss over the vocabulary logits of one micro-batch is not sharded and
    dominates for long documents and large vocabularies. Checkpointed
    activations are covered by the budget margin.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(base_model)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(config)
    parameters = sum(parameter.numel() for parameter in skeleton.parameters())
    vocabulary = skeleton.get_output_embeddings().weight.shape[0]
    del skeleton

    training_state = parameters * bytes_per_value * 4
    logits = batch_size * sequence_length * vocabulary * _LOSS_BYTES_PER_LOGIT
    return FullFinetuneEstimate(
        replica_gib=(training_state + logits) / _GIB,
        sharded_gib=(training_state / world_size + logits) / _GIB,
        gpu_gib=gpu_memory_bytes / _GIB,
    )


def choose_strategy(
    requested: str,
    *,
    method: str,
    context: ParallelContext,
    estimate: FullFinetuneEstimate | None,
) -> str:
    """Resolve ``auto`` and reject combinations the training loop cannot run."""
    if not context.distributed:
        return "single"
    if method == "lora":
        if requested == "fsdp":
            raise ValueError(
                "parallel=fsdp is for full fine-tuning. LoRA trains a few "
                "million parameters, which every GPU holds in full, so it uses "
                "ddp; its chunked loss also needs the unsharded vocabulary head"
            )
        return "ddp"
    if requested in ("ddp", "fsdp"):
        return requested
    if estimate is None:
        return "ddp"  # CPU processes: no GPU memory to fit
    return "ddp" if estimate.replica_fits() else "fsdp"


# ---------------------------------------------------------------------
# Collectives
# ---------------------------------------------------------------------


def all_ranks_succeeded(context: ParallelContext, succeeded: bool) -> bool:
    """Return False on every rank if any rank failed, so all stop together."""
    if not context.distributed:
        return succeeded
    flag = torch.tensor([1 if succeeded else 0], device=context.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def main_rank_decides(context: ParallelContext, decision: bool) -> bool:
    """Use rank 0's decision everywhere (e.g. a time-based checkpoint)."""
    if not context.distributed:
        return decision
    flag = torch.tensor([1 if decision else 0], device=context.device)
    dist.broadcast(flag, src=0)
    return bool(flag.item())


def sum_across_ranks(context: ParallelContext, *values: float) -> list[float]:
    if not context.distributed:
        return list(values)
    totals = torch.tensor(values, dtype=torch.float64, device=context.device)
    dist.all_reduce(totals)
    return [float(total) for total in totals.tolist()]


def smallest_across_ranks(context: ParallelContext, value: int) -> int:
    """Return the minimum over all ranks, so every rank makes the same choice."""
    if not context.distributed:
        return value
    smallest = torch.tensor([value], dtype=torch.int64, device=context.device)
    dist.all_reduce(smallest, op=dist.ReduceOp.MIN)
    return int(smallest.item())


def broadcast_parameters(
    context: ParallelContext, parameters: list[torch.nn.Parameter]
) -> None:
    """Give every replica rank 0's trainable weights (e.g. random LoRA init)."""
    if not context.distributed:
        return
    with torch.no_grad():
        for parameter in parameters:
            dist.broadcast(parameter.data, src=0)


def sum_gradients(
    context: ParallelContext, parameters: list[torch.nn.Parameter]
) -> None:
    """Sum replica gradients in place (ddp), once per optimizer update."""
    if not context.distributed:
        return
    pending = []
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        pending.append(dist.all_reduce(parameter.grad, async_op=True))
    for work in pending:
        work.wait()


def barrier(context: ParallelContext) -> None:
    if context.distributed:
        dist.barrier()
