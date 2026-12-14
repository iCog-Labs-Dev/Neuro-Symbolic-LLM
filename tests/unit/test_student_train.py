"""Exercise training settings with a tiny local model and real optimizer steps."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from parser.semantic.schema import SEMANTIC_CONTRACT_VERSION
from parser.student import train as training
from tests.semantic_fixtures import pair as canonical_pair
from tests.semantic_fixtures import write_checkpoint_metadata


def _stub_catalog_bundle_loader(monkeypatch):
    """Keep training unit tests independent of the optional miner package."""
    from parser.ontology.catalog import load_ontology_catalog

    module = ModuleType("parser.ontology.miner_bundle")
    module.load_catalog_bundle = lambda *_args, **_kwargs: (
        load_ontology_catalog(),
        None,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(use_cache=True)
        self.gradient_checkpointing_enabled = False
        self.gradient_checkpointing_kwargs = None

    def num_parameters(self):
        return 1

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs=None,
    ):
        self.gradient_checkpointing_enabled = True
        self.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs

    def forward(self, input_ids, attention_mask, labels):
        targets = labels[:, 1:].float()
        mask = targets != -100

        safe_targets = torch.where(
            mask,
            targets,
            torch.zeros_like(targets),
        )

        squared_error = (self.weight - safe_targets) ** 2

        loss = (squared_error * mask.float()).sum() / mask.sum().clamp_min(1)

        return SimpleNamespace(
            loss=loss,
            logits=torch.zeros((*input_ids.shape, 8)),
        )


@pytest.fixture
def run_training(monkeypatch, tmp_path):
    _stub_catalog_bundle_loader(monkeypatch)
    config = {
        "student": {"base_model": "tiny", "output_dir": str(tmp_path)},
        "data": {
            "val_split": 0,
            "max_length": 32,
            "contract_version": SEMANTIC_CONTRACT_VERSION,
            "ontology_bundle_manifest": (
                "parser/ontology/bundles/semantic-extraction-v1.yaml"
            ),
        },
        "training": {
            "batch_size": 1,
            "epochs": 2,
            "learning_rate": 0.1,
            "gradient_accumulation_steps": 4,
            "lr_scheduler": "cosine",
            "bf16": False,
        },
    }
    examples = [
        {
            "input": f"Example {i}",
            "input_ids": torch.ones(i + 2, dtype=torch.long),
            "attention_mask": torch.ones(i + 2, dtype=torch.long),
            "labels": torch.tensor([-100] + [i + 1] * (i + 1)),
        }
        for i in range(5)
    ]

    class FakeStudentDataset(list):
        def __init__(
            self,
            examples,
            tokenizer=None,
            max_length=None,
            *,
            catalog=None,
        ):
            super().__init__(examples)

            self.required_max_length = max(
                (len(example["input_ids"]) for example in examples),
                default=0,
            )

    monkeypatch.setattr(training, "load_config", lambda _: config)
    monkeypatch.setattr(training, "load_pairs", lambda _, **kwargs: examples)
    monkeypatch.setattr(training, "StudentDataset", FakeStudentDataset)
    monkeypatch.setattr(training, "save_model", lambda *args: None)
    monkeypatch.setattr(
        training.AutoTokenizer,
        "from_pretrained",
        lambda _: SimpleNamespace(pad_token="pad", pad_token_id=0),
    )
    original_adam = torch.optim.AdamW

    def run(*, stop_after_load=False, **settings):
        config["training"].update(settings)
        model = TinyModel()
        loaded = {}
        updates = []
        gradients = []

        class ModelLoadCapturedError(Exception):
            pass

        def load_model(*args, **kwargs):
            loaded.update(kwargs)
            if stop_after_load:
                raise ModelLoadCapturedError
            return model

        class RecordingAdam(original_adam):
            def step(self, closure=None):
                updates.append(self.param_groups[0]["lr"])
                gradients.append(model.weight.grad.item())
                return super().step(closure)

        monkeypatch.setattr(
            training.AutoModelForCausalLM, "from_pretrained", load_model
        )
        monkeypatch.setattr(torch.optim, "AdamW", RecordingAdam)
        if stop_after_load:
            # Precision tests need no optimizer execution or CUDA driver.
            with pytest.raises(ModelLoadCapturedError):
                training.train()
        else:
            training.train()
        return model.weight.detach(), updates, gradients, loaded

    return run


def test_accumulation_matches_combined_batches_and_flushes_each_epoch(run_training):
    accumulated, updates, gradients, loaded = run_training()
    combined, combined_updates, combined_gradients, _ = run_training(
        batch_size=4,
        gradient_accumulation_steps=1,
    )
    torch.testing.assert_close(accumulated, combined)
    assert gradients == pytest.approx(combined_gradients)
    assert updates == pytest.approx([0.1, 0.085355339, 0.05, 0.014644661])
    assert combined_updates == pytest.approx(updates)
    assert loaded["torch_dtype"] == torch.float32


def test_constant_scheduler_and_cpu_precision_fallback(run_training, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, updates, _, loaded = run_training(lr_scheduler="constant", bf16=True)
    assert updates == pytest.approx([0.1] * 4)
    assert loaded["torch_dtype"] == torch.float32


@pytest.mark.parametrize(
    "supported, enabled, expected",
    [
        (True, True, torch.bfloat16),
        (False, True, torch.float32),
        (True, False, torch.float32),
    ],
)
def test_cuda_precision_selection(
    run_training, monkeypatch, supported, enabled, expected
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: supported)
    _, updates, gradients, loaded = run_training(stop_after_load=True, bf16=enabled)
    assert loaded["torch_dtype"] == expected
    assert updates == gradients == []


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_accumulation_rejected(run_training, value):
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        run_training(gradient_accumulation_steps=value)


def test_invalid_precision_flag_rejected(run_training):
    with pytest.raises(ValueError, match="bf16 must be a boolean"):
        run_training(bf16="false")


@pytest.fixture
def capture_training_splits(monkeypatch, tmp_path):
    """Use real JSONL loading and stop before any model is downloaded."""
    import json

    _stub_catalog_bundle_loader(monkeypatch)
    config = {
        "student": {"base_model": "tiny", "output_dir": str(tmp_path / "model")},
        "data": {
            "val_split": 0.2,
            "max_length": 32,
            "contract_version": SEMANTIC_CONTRACT_VERSION,
            "ontology_bundle_manifest": (
                "parser/ontology/bundles/semantic-extraction-v1.yaml"
            ),
        },
        "training": {"seed": 42},
    }
    monkeypatch.setattr(training, "load_config", lambda _: config)
    monkeypatch.setattr(
        training.AutoTokenizer,
        "from_pretrained",
        lambda _: SimpleNamespace(pad_token="pad", pad_token_id=0),
    )

    class SplitsCapturedError(Exception):
        pass

    def capture(pairs, *, seed=42, val_ratio=0.2, validation=None):
        config["training"]["seed"] = seed
        config["data"]["val_split"] = val_ratio
        captured = []

        def dataset(records, *_, **kwargs):
            captured.append(records)
            if len(captured) == 2:
                raise SplitsCapturedError
            return records

        def write(name, records):
            path = tmp_path / name
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            return str(path)

        monkeypatch.setattr(training, "StudentDataset", dataset)
        train_file = write("train.jsonl", pairs)
        val_file = None if validation is None else write("val.jsonl", validation)
        with pytest.raises(SplitsCapturedError):
            training.train(train_file=train_file, val_file=val_file)
        return captured

    return capture


def test_fallback_split_removes_duplicate_inputs(capture_training_splits):
    pairs = [canonical_pair(f"Sentence {i}") for i in range(10)]
    pairs.append(canonical_pair("  Sentence 0  "))
    train_pairs, val_pairs = capture_training_splits(pairs)
    train_texts = {pair["input"].strip() for pair in train_pairs}
    val_texts = {pair["input"].strip() for pair in val_pairs}
    assert len(train_pairs) == len(train_texts) == 8
    assert len(val_pairs) == len(val_texts) == 2
    assert train_texts.isdisjoint(val_texts)
    assert train_texts | val_texts == {f"Sentence {i}" for i in range(10)}
    assert len(pairs) == 11


def test_fallback_split_uses_reproducible_seed(capture_training_splits):
    pairs = [canonical_pair(f"Sentence {i}") for i in range(20)]
    first = capture_training_splits(pairs, seed=42)
    assert first == capture_training_splits(pairs, seed=42)
    assert first != capture_training_splits(pairs, seed=7)


def test_fallback_zero_validation_keeps_all_unique_inputs(capture_training_splits):
    pairs = [canonical_pair("Dog")] * 2
    train_pairs, val_pairs = capture_training_splits(pairs, val_ratio=0)
    assert train_pairs == pairs[:1]
    assert val_pairs == []


def test_explicit_validation_is_preserved(capture_training_splits):
    pairs = [canonical_pair("Dog")]
    validation = [canonical_pair("Cat")]
    assert capture_training_splits(pairs, validation=validation) == [pairs, validation]


def test_explicit_validation_still_rejects_overlap(capture_training_splits):
    pairs = [canonical_pair("Dog")]
    validation = [canonical_pair(" Dog ")]
    with pytest.raises(ValueError, match="Train and validation sets overlap"):
        capture_training_splits(pairs, validation=validation)


@pytest.mark.parametrize("ratio", [-0.1, 1.1, float("nan"), float("inf")])
def test_fallback_rejects_invalid_ratios(capture_training_splits, ratio):
    with pytest.raises(ValueError, match="Split ratios"):
        capture_training_splits([canonical_pair("Dog")], val_ratio=ratio)


@pytest.mark.parametrize(
    "cuda_available, bf16_supported, expected",
    [
        (False, False, torch.float32),
        (True, False, torch.float32),
        (True, True, "auto"),
    ],
)
def test_evaluation_selects_safe_checkpoint_precision(
    monkeypatch, tmp_path, cuda_available, bf16_supported, expected
):
    write_checkpoint_metadata(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1 if cuda_available else 0)
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16_supported)
    monkeypatch.setattr(
        training.AutoTokenizer,
        "from_pretrained",
        lambda _: SimpleNamespace(pad_token="pad"),
    )
    loaded = {}

    class ModelLoadCapturedError(Exception):
        pass

    def load_model(path, **kwargs):
        loaded.update(kwargs)
        raise ModelLoadCapturedError

    monkeypatch.setattr(training.AutoModelForCausalLM, "from_pretrained", load_model)
    with pytest.raises(ModelLoadCapturedError):
        training.evaluate(str(tmp_path), test_sentences=["Dogs are animals."])
    assert loaded["torch_dtype"] == expected


@pytest.mark.parametrize(
    "content",
    [
        "null",
        "[]",
        "{broken",
        '{"input": null}',
        '{"input": "Dog", "label": null}',
        '{"input": "Dog", "label": "null"}',
        '{"input": "Dog", "label": "{broken"}',
    ],
)
def test_load_pairs_reports_bad_records(tmp_path, content):
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n" + content, encoding="utf-8")
    with pytest.raises(ValueError, match=r"pairs.jsonl:2"):
        training.load_pairs(str(path))


def test_load_pairs_preserves_utf8_with_a_non_utf8_system_default(
    tmp_path, monkeypatch
):
    path = tmp_path / "pairs.jsonl"
    import json

    example = canonical_pair("José left. 🙂")
    path.write_text(json.dumps(example, ensure_ascii=False) + "\n", encoding="utf-8")
    original_open = open

    def system_default_open(file, mode="r", *, encoding=None):
        return original_open(file, mode, encoding=encoding or "cp1252")

    monkeypatch.setattr(training, "open", system_default_open, raising=False)

    assert training.load_pairs(str(path)) == [example]


def test_out_of_memory_keeps_last_update_and_explains_fix(
    run_training, monkeypatch, tmp_path
):
    from parser.student import checkpoint

    original_step = training.standard_causal_lm_step
    calls = []

    def step_until_oom(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(training, "standard_causal_lm_step", step_until_oom)
    with pytest.raises(RuntimeError, match="GPU out of memory at epoch 1, batch 4"):
        run_training(gradient_accumulation_steps=2)

    state = torch.load(
        checkpoint.checkpoint_directory(tmp_path) / "trainer_state.pt",
        weights_only=False,
    )
    # Batches 3 and 4 form the unfinished update; the state is after update 1.
    assert state["progress"] == {
        "epoch": 0,
        "micro_batches_done": 2,
        "updates_done": 1,
    }


def test_out_of_memory_saves_the_random_state_of_the_last_update(
    run_training, monkeypatch, tmp_path
):
    from parser.student import checkpoint

    original_step = training.standard_causal_lm_step
    states = []

    def step_with_dropout_until_oom(*args, **kwargs):
        states.append(torch.get_rng_state())
        if len(states) == 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        torch.rand(8)  # stands in for this batch's dropout masks
        return original_step(*args, **kwargs)

    monkeypatch.setattr(
        training, "standard_causal_lm_step", step_with_dropout_until_oom
    )
    with pytest.raises(RuntimeError, match="GPU out of memory"):
        run_training(gradient_accumulation_steps=2)

    saved = torch.load(
        checkpoint.checkpoint_directory(tmp_path) / "rng_rank0.pt",
        weights_only=False,
    )
    # Update 1 ends after batch 2, so a resume replays batch 3 from this state.
    torch.testing.assert_close(saved["torch"], states[2])


@pytest.mark.parametrize(
    "every_rank_supports_bf16, expected",
    [(True, torch.bfloat16), (False, torch.float32)],
)
def test_all_ranks_load_the_model_in_one_precision(
    run_training, monkeypatch, every_rank_supports_bf16, expected
):
    from parser.student import distributed

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    shared = []

    def smallest_across_ranks(context, value):
        shared.append(value)
        return value if every_rank_supports_bf16 else 0

    monkeypatch.setattr(distributed, "smallest_across_ranks", smallest_across_ranks)
    *_, loaded = run_training(stop_after_load=True, bf16=True)

    assert shared == [1]  # this GPU supports BF16; the group decides
    assert loaded["torch_dtype"] == expected


def test_out_of_memory_message_suggests_only_what_applies(run_training, monkeypatch):
    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(training, "standard_causal_lm_step", out_of_memory)
    with pytest.raises(RuntimeError) as raised:
        run_training()

    message = str(raised.value)
    assert "Training state saved" in message
    assert "To fit: set max_length or use LoRA." in message
    # batch_size is already 1, and one process has no GPUs to split across.
    assert "batch_size" not in message
    assert "parallel=fsdp" not in message


def test_out_of_memory_message_suggests_smaller_batch_when_possible(
    run_training, monkeypatch
):
    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(training, "standard_causal_lm_step", out_of_memory)
    with pytest.raises(RuntimeError, match="To fit: lower batch_size"):
        run_training(batch_size=2)


def test_fsdp_out_of_memory_stops_without_waiting_for_other_ranks(
    run_training, monkeypatch, tmp_path
):
    from parser.student import checkpoint, distributed

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    def must_not_wait(*args):
        raise AssertionError("fsdp ranks can be inside a collective; do not wait")

    monkeypatch.setattr(training, "standard_causal_lm_step", out_of_memory)
    monkeypatch.setattr(distributed, "choose_strategy", lambda *a, **k: "fsdp")
    monkeypatch.setattr(training, "_shard_with_fsdp", lambda model, context: model)
    monkeypatch.setattr(distributed, "all_ranks_succeeded", must_not_wait)

    with pytest.raises(RuntimeError, match="GPU out of memory") as raised:
        run_training()

    assert isinstance(raised.value.__cause__, torch.cuda.OutOfMemoryError)
    assert "Training state saved" not in str(raised.value)
    assert "parallel=fsdp" not in str(raised.value)
    assert not checkpoint.checkpoint_directory(tmp_path).exists()


def test_multiple_gpus_launch_one_process_each(run_training, monkeypatch):
    from parser.student import distributed

    launched = []
    monkeypatch.setattr(distributed, "processes_to_launch", lambda requested: 2)
    monkeypatch.setattr(
        distributed, "launch", lambda count, arguments: launched.append(arguments)
    )
    output = training.train(
        train_file="train.jsonl", val_file="val.jsonl", method="lora", resume=False
    )
    (arguments,) = launched
    assert arguments[arguments.index("--method") + 1] == "lora"
    assert arguments[arguments.index("--parallel") + 1] == "auto"
    assert arguments[arguments.index("--val-file") + 1] == "val.jsonl"
    assert arguments[arguments.index("--output-dir") + 1] == output
    assert "--no-resume" in arguments
