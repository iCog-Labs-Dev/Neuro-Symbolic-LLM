"""Strategy choice, launching, checkpoint resume and OOM handling for training."""

import os

import pytest
import torch

from parser.student import checkpoint, distributed
from parser.student.distributed import FullFinetuneEstimate, ParallelContext

SINGLE = ParallelContext(world_size=1, rank=0, local_rank=0, device=torch.device("cpu"))
TWO = ParallelContext(world_size=2, rank=0, local_rank=0, device=torch.device("cpu"))


def estimate(replica_gib, sharded_gib, gpu_gib=24.0):
    return FullFinetuneEstimate(replica_gib, sharded_gib, gpu_gib)


@pytest.mark.parametrize(
    "requested, method, context, memory, expected",
    [
        ("auto", "lora", SINGLE, None, "single"),
        ("ddp", "full", SINGLE, None, "single"),
        ("auto", "lora", TWO, None, "ddp"),
        ("auto", "full", TWO, estimate(10, 6), "ddp"),
        ("auto", "full", TWO, estimate(30, 16), "fsdp"),
        ("fsdp", "full", TWO, None, "fsdp"),
        ("ddp", "full", TWO, None, "ddp"),
    ],
)
def test_strategy_choice(requested, method, context, memory, expected):
    chosen = distributed.choose_strategy(
        requested, method=method, context=context, estimate=memory
    )
    assert chosen == expected


def test_fsdp_is_rejected_for_lora():
    with pytest.raises(ValueError, match="fsdp is for full fine-tuning"):
        distributed.choose_strategy("fsdp", method="lora", context=TWO, estimate=None)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="parallel must be one of"):
        distributed.validate_strategy("deepspeed")


@pytest.mark.parametrize(
    "available, gpus, requested, expected",
    [
        (False, 0, "auto", 1),
        (True, 1, "auto", 1),
        (True, 1, "ddp", 1),
        (True, 2, "auto", 2),
        (True, 4, "fsdp", 4),
        (True, 2, "single", 1),
    ],
)
def test_processes_to_launch(monkeypatch, available, gpus, requested, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    assert distributed.processes_to_launch(requested) == expected


def test_cpu_cores_never_exceed_affinity():
    cores = distributed.available_cpu_cores()
    assert 1 <= cores <= len(os.sched_getaffinity(0))


def test_allocator_default_respects_user_setting():
    environment = {"PYTORCH_ALLOC_CONF": "backend:native"}
    distributed.set_memory_allocator_defaults(environment)
    assert environment == {"PYTORCH_ALLOC_CONF": "backend:native"}
    environment = {}
    distributed.set_memory_allocator_defaults(environment)
    assert environment == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def test_fingerprint_follows_file_content(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text("a\n")
    first = checkpoint.run_fingerprint(train_file=data, method="lora")
    assert first == checkpoint.run_fingerprint(train_file=str(data), method="lora")
    data.write_text("b\n")
    assert first != checkpoint.run_fingerprint(train_file=data, method="lora")


def _training_state():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
    model[0].weight.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5**step)
    model(torch.ones(2, 3)).sum().backward()
    optimizer.step()
    scheduler.step()
    return model, optimizer, scheduler


def test_checkpoint_round_trip_restores_trainable_state(tmp_path):
    model, optimizer, scheduler = _training_state()
    directory = checkpoint.checkpoint_directory(tmp_path)
    progress = {"epoch": 1, "micro_batches_done": 4, "updates_done": 7}
    checkpoint.save(
        directory,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        progress=progress,
        fingerprint="run",
        context=SINGLE,
    )

    fresh, fresh_optimizer, fresh_scheduler = _training_state()
    with torch.no_grad():
        for parameter in fresh.parameters():
            parameter.add_(1.0)
    frozen = fresh[0].weight.detach().clone()

    restored = checkpoint.load(
        directory,
        model=fresh,
        optimizer=fresh_optimizer,
        scheduler=fresh_scheduler,
        fingerprint="run",
        context=SINGLE,
    )

    assert restored == progress
    torch.testing.assert_close(fresh[1].weight, model[1].weight)
    torch.testing.assert_close(fresh[0].weight, frozen)  # frozen weights not stored
    assert fresh_scheduler.state_dict()["last_epoch"] == 1
    assert fresh_optimizer.state_dict()["state"].keys() == {0, 1, 2}


def test_checkpoint_of_another_run_is_ignored(tmp_path):
    model, optimizer, scheduler = _training_state()
    directory = checkpoint.checkpoint_directory(tmp_path)
    options = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
    checkpoint.save(
        directory, progress={}, fingerprint="old", context=SINGLE, **options
    )
    assert (
        checkpoint.load(directory, fingerprint="new", context=SINGLE, **options) is None
    )
    checkpoint.clear(directory, SINGLE)
    assert not directory.exists()


def test_memory_estimate_from_model_config(tmp_path):
    from transformers import Qwen2Config

    Qwen2Config(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    ).save_pretrained(tmp_path)
    memory = distributed.estimate_full_finetune(
        str(tmp_path),
        bytes_per_value=2,
        sequence_length=100,
        batch_size=1,
        world_size=2,
        gpu_memory_bytes=1024**3,
    )
    parameters = (
        1000 * 64
        + 2 * (64 * 64 * 2 + 64 * 32 * 2 + 64 + 32 * 2 + 3 * 64 * 128 + 2 * 64)
        + 64
    )
    state = parameters * 2 * 4
    logits = 100 * 1000 * 12
    assert memory.replica_gib == pytest.approx((state + logits) / 1024**3)
    assert memory.sharded_gib == pytest.approx((state / 2 + logits) / 1024**3)
    assert memory.gpu_gib == 1.0
    assert memory.replica_fits()


@pytest.mark.parametrize("left_behind", [".tmp", ".old"])
def test_checkpoint_survives_an_interrupted_swap(tmp_path, left_behind):
    model, optimizer, scheduler = _training_state()
    directory = checkpoint.checkpoint_directory(tmp_path)
    options = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
    progress = {"epoch": 0, "micro_batches_done": 2, "updates_done": 1}
    checkpoint.save(
        directory, progress=progress, fingerprint="run", context=SINGLE, **options
    )
    # A crash between the two renames leaves only the staged or old folder.
    directory.rename(directory.with_name(directory.name + left_behind))

    restored = checkpoint.load(directory, fingerprint="run", context=SINGLE, **options)

    assert restored == progress


def test_checkpoint_saves_on_cpu_when_an_accelerator_is_reported(tmp_path, monkeypatch):
    # A registered custom device (e.g. torchax) makes torch report an
    # accelerator on a CPU-only machine; saving must not need GPU streams.
    model, optimizer, scheduler = _training_state()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    directory = checkpoint.checkpoint_directory(tmp_path)
    checkpoint.save(
        directory,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        progress={"epoch": 0, "micro_batches_done": 0, "updates_done": 0},
        fingerprint="run",
        context=SINGLE,
    )
    assert (directory / "trainer_state.pt").is_file()


def test_resume_restores_random_state(tmp_path):
    model, optimizer, scheduler = _training_state()
    directory = checkpoint.checkpoint_directory(tmp_path)
    options = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
    torch.manual_seed(123)
    checkpoint.save(
        directory, progress={}, fingerprint="run", context=SINGLE, **options
    )
    expected = torch.rand(4)  # what dropout would draw next without a stop

    torch.manual_seed(999)  # a fresh process has a different state
    checkpoint.load(directory, fingerprint="run", context=SINGLE, **options)

    torch.testing.assert_close(torch.rand(4), expected)


def test_checkpoint_saves_the_given_random_state(tmp_path):
    model, optimizer, scheduler = _training_state()
    directory = checkpoint.checkpoint_directory(tmp_path)
    options = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
    torch.manual_seed(123)
    at_update = checkpoint.current_rng_state()
    expected = torch.rand(4)
    torch.rand(10)  # failed batches drew more numbers before the save
    checkpoint.save(
        directory,
        progress={},
        fingerprint="run",
        context=SINGLE,
        rng_state=at_update,
        **options,
    )

    torch.manual_seed(999)
    checkpoint.load(directory, fingerprint="run", context=SINGLE, **options)

    torch.testing.assert_close(torch.rand(4), expected)
