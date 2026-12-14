"""Resumable training state for student training.

Saved right after an optimizer update: trainable weights, optimizer,
scheduler and data position, so a resumed run repeats and skips nothing.
Only the latest checkpoint is kept; it is removed after the final save.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

from parser.student.distributed import ParallelContext, barrier

_TRAINER_STATE = "trainer_state.pt"
_RNG_STATE = "rng_rank{rank}.pt"
_OPTIONS = StateDictOptions(ignore_frozen_params=True)
# Frozen weights (the LoRA base model) are not in the checkpoint; they come
# from the base model. dcp.load already fails if a trainable tensor is missing.
_LOAD_OPTIONS = StateDictOptions(ignore_frozen_params=True, strict=False)


def checkpoint_directory(output_dir: str | Path) -> Path:
    return Path(output_dir) / "training_checkpoint"


def run_fingerprint(**settings: Any) -> str:
    """Hash the settings a checkpoint must share to be resumed.

    Files are identified by content, so editing the training data or config
    starts a fresh run instead of resuming into a different one.
    """
    resolved = {}
    for key, value in sorted(settings.items()):
        if isinstance(value, str | Path) and key.endswith("_file"):
            path = Path(value)
            value = (
                hashlib.sha256(path.read_bytes()).hexdigest()
                if path.is_file()
                else str(path)
            )
        resolved[key] = value
    payload = json.dumps(resolved, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save(
    directory: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    progress: dict[str, int],
    fingerprint: str,
    context: ParallelContext,
    rng_state: dict[str, Any] | None = None,
) -> None:
    """Write the checkpoint next to the old one, then swap it in.

    ``rng_state`` must belong to the same moment as ``progress``; it defaults
    to the current random state.
    """
    staging = directory.with_name(directory.name + ".tmp")
    previous = directory.with_name(directory.name + ".old")

    if context.is_main:
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
    barrier(context)

    # Save each rank's random state so a resumed run matches an uninterrupted one.
    torch.save(
        rng_state if rng_state is not None else current_rng_state(),
        staging / _RNG_STATE.format(rank=context.rank),
    )
    model_state, optimizer_state = get_state_dict(model, optimizer, options=_OPTIONS)
    if torch.cuda.is_available():
        # Release cached GPU memory: NCCL allocates new buffers for the save
        # outside PyTorch's cache, and can fail if the GPU looks full.
        torch.cuda.empty_cache()
    dcp.save(
        {"model": model_state, "optimizer": optimizer_state},
        # No copy-ahead: the overlapping loader needs a GPU stream, which fails
        # on CPU when another library registers a custom device (e.g. torchax).
        storage_writer=dcp.FileSystemWriter(staging, per_thread_copy_ahead=0),
        no_dist=not context.distributed,
    )

    if context.is_main:
        torch.save(
            {
                "fingerprint": fingerprint,
                "world_size": context.world_size,
                "scheduler": scheduler.state_dict(),
                "progress": dict(progress),
            },
            staging / _TRAINER_STATE,
        )
        shutil.rmtree(previous, ignore_errors=True)
        if directory.exists():
            directory.rename(previous)
        staging.rename(directory)
        shutil.rmtree(previous, ignore_errors=True)
    barrier(context)


def load(
    directory: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    fingerprint: str,
    context: ParallelContext,
) -> dict[str, int] | None:
    """Restore a matching checkpoint and return its data position, else None."""
    # The trainer state is written last, so a folder that has it is complete.
    # The newest complete folder wins: the checkpoint, then a staged one whose
    # swap was interrupted, then the previous one.
    for candidate in (
        directory,
        directory.with_name(directory.name + ".tmp"),
        directory.with_name(directory.name + ".old"),
    ):
        if (candidate / _TRAINER_STATE).is_file():
            directory = candidate
            break
    else:
        return None

    state_path = directory / _TRAINER_STATE

    trainer_state = torch.load(state_path, map_location="cpu", weights_only=False)
    if trainer_state.get("fingerprint") != fingerprint:
        print(
            f"  Ignoring training checkpoint at {directory}: it belongs to a run "
            "with different data, settings or number of GPUs"
        )
        return None

    model_state, optimizer_state = get_state_dict(model, optimizer, options=_OPTIONS)
    state = {"model": model_state, "optimizer": optimizer_state}
    dcp.load(
        state,
        storage_reader=dcp.FileSystemReader(directory),
        no_dist=not context.distributed,
    )
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
        options=_LOAD_OPTIONS,
    )
    scheduler.load_state_dict(trainer_state["scheduler"])
    rng_path = directory / _RNG_STATE.format(rank=context.rank)
    if rng_path.is_file():
        _restore_rng_state(torch.load(rng_path, weights_only=False))
    return dict(trainer_state["progress"])


def current_rng_state() -> dict[str, Any]:
    """This process's random state (Python, torch, and CUDA when in use)."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def clear(directory: Path, context: ParallelContext) -> None:
    barrier(context)
    if context.is_main:
        for path in (
            directory,
            directory.with_name(directory.name + ".tmp"),
            directory.with_name(directory.name + ".old"),
        ):
            shutil.rmtree(path, ignore_errors=True)
    barrier(context)
