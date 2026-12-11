"""Reference retrieval, replay admission and timing schedules; no GPU qualification."""

import copy
import hashlib
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from stages.stage_A.a4.benchmark import (
    _paired_samples,
    measure_latency,
    require_idle_gpu,
    training_state_comparison,
)
from stages.stage_A.a4.config import TRAINING_STATE_SOURCE
from stages.stage_A.a4.evaluation import (
    score_rankings,
    score_support_prior,
    validate_probes,
)
from stages.stage_A.a4.replay import (
    digest,
    recorded_training_state_source,
    source_changes,
    training_arguments,
)


def test_known_negative_probes_are_not_hidden_from_precision():
    result = score_rankings([["a", "b"], ["x", "y"]], [["a", "z"], []], [1, 2])
    assert result[0]["all_probe_micro_precision"] == 0.5
    assert result[1]["all_probe_micro_precision"] == 0.25
    assert result[1]["positive_only"]["macro_recall"] == 0.5
    assert result[1]["known_negative_probes"] == 1
    assert result[1]["negative_probes_with_returns"] == 1


def test_rejects_unmeasured_retrieval_depth_and_empty_positives():
    with pytest.raises(ValueError, match="depth"):
        score_rankings([["a"]], [["a"]], [8])
    with pytest.raises(ValueError, match="No positive"):
        score_rankings([["a"]], [[]], [1])


def test_support_prior_uses_bank_support_and_deterministic_ties():
    patterns = [
        SimpleNamespace(id=name, expensive_trace={"binding_types": [None] * count})
        for name, count in [("z", 2), ("b", 3), ("a", 3)]
    ]
    left = score_support_prior(patterns, [["z"]], [1, 2])
    right = score_support_prior(patterns, [["b"]], [1, 2])
    assert left["top_ids"] == right["top_ids"] == ["a", "b"]
    assert left["top_support_counts"] == [3, 3]


@pytest.fixture
def probe_input(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"bank_source_text_sha256": []}))
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"document_id": "train", "source_text": "training"}))
    replay = SimpleNamespace(
        arguments=SimpleNamespace(alignment_labels=labels, train_sources=train),
        bank=SimpleNamespace(
            input_snapshot_sha256="bank",
            records=[SimpleNamespace(template_id="a")],
            patterns=[
                SimpleNamespace(
                    provenance=SimpleNamespace(source_document_ids=["bank-source"])
                )
            ],
        ),
        config=SimpleNamespace(training=SimpleNamespace(seq_len=4, model="model")),
    )
    text = "new"
    sha = hashlib.sha256(text.encode()).hexdigest()
    payload = {
        "contract_version": "a4-retrieval-probes-v1",
        "split": "validation",
        "label_kind": "reference_graph_firing",
        "review_status": "reference annotations",
        "bank_snapshot": "bank",
        "seq_len": 4,
        "model": "model",
        "inputs": [],
        "documents": [
            {
                "corpus_id": "reference",
                "document_id": "new",
                "source_text": text,
                "text_sha256": sha,
            }
        ],
        "probes": [
            {
                "corpus_id": "reference",
                "document_id": "new",
                "window_start": 0,
                "window_end": 3,
                "token_index": 2,
                "input_ids": [1, 2, 3],
                "source_text_sha256": sha,
                "relevant_ids": ["a"],
            }
        ],
    }

    def tokenizer(text):
        return {"input_ids": list(range(1, len(text) + 1))}

    return payload, replay, tokenizer


def test_probe_data_retokenizes_and_checks_relevance(probe_input):
    payload, replay, tokenizer = probe_input
    assert len(validate_probes(payload, replay, tokenizer)) == 1
    payload["probes"][0]["relevant_ids"] = ["unknown"]
    with pytest.raises(ValueError, match="relevance"):
        validate_probes(payload, replay, tokenizer)


@pytest.mark.parametrize("name", ["train", "bank-source"])
def test_identity_overlap_rejected_even_when_text_differs(probe_input, name):
    payload, replay, tokenizer = probe_input
    payload["documents"][0]["document_id"] = name
    with pytest.raises(ValueError, match="overlaps"):
        validate_probes(payload, replay, tokenizer)


@pytest.mark.parametrize("change", ["future", "tokens", "duplicate"])
def test_future_or_modified_or_repeated_windows_rejected(probe_input, change):
    payload, replay, tokenizer = probe_input
    if change == "future":
        payload["probes"][0]["token_index"] = 1
    elif change == "tokens":
        payload["probes"][0]["input_ids"] = [9, 2, 3]
    else:
        payload["probes"].append(copy.deepcopy(payload["probes"][0]))
    with pytest.raises(ValueError):
        validate_probes(payload, replay, tokenizer)


def test_unmarked_runs_do_not_acquire_the_new_training_protocol():
    assert recorded_training_state_source({}, {}) == "unspecified-legacy"
    assert training_state_comparison(
        {}, {}, mode="deployment", allow_source_change=False
    ) == {
        "recorded": "unspecified-legacy",
        "runtime": TRAINING_STATE_SOURCE,
        "matches": False,
    }


@pytest.mark.parametrize("mode", ["training", "both"])
def test_legacy_training_comparison_requires_explicit_opt_in(mode):
    with pytest.raises(ValueError, match="Recorded training state source differs"):
        training_state_comparison({}, {}, mode=mode, allow_source_change=False)
    assert not training_state_comparison({}, {}, mode=mode, allow_source_change=True)[
        "matches"
    ]


def test_new_training_protocol_is_recorded_consistently():
    record = {"training_state_source": TRAINING_STATE_SOURCE}
    assert training_state_comparison(
        record, record, mode="both", allow_source_change=False
    )["matches"]


@pytest.mark.parametrize(
    "meta,result",
    [
        ({"training_state_source": TRAINING_STATE_SOURCE}, {}),
        ({}, {"training_state_source": TRAINING_STATE_SOURCE}),
        ({"training_state_source": ""}, {"training_state_source": ""}),
        ({"training_state_source": 1}, {"training_state_source": 1}),
    ],
)
def test_inconsistent_training_protocol_is_rejected(meta, result):
    with pytest.raises(ValueError, match="Training state source"):
        recorded_training_state_source(meta, result)


def test_recorded_inputs_resolve_against_training_directory(tmp_path):
    meta = {
        "working_directory": str(tmp_path),
        "training_arguments": {
            "patterns": "inputs/patterns.jsonl",
            "native_library": "native/retrieval.so",
            "test_sources": None,
            "max_grad_norm": 1,
        },
    }
    args = training_arguments(meta)
    assert args.patterns == tmp_path / "inputs/patterns.jsonl"
    assert args.native_library == tmp_path / "native/retrieval.so"
    assert args.test_sources is None
    assert meta["training_arguments"]["patterns"] == "inputs/patterns.jsonl"


def test_changed_source_is_detected(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("original", encoding="utf-8")
    meta = {"source_sha256": {"model.py": digest(path)}}
    assert source_changes(meta, root=tmp_path) == []
    path.write_text("changed", encoding="utf-8")
    assert source_changes(meta, root=tmp_path) == ["model.py"]


def test_recorded_source_cannot_escape_checkout(tmp_path):
    with pytest.raises(ValueError, match="leaves the checkout"):
        source_changes({"source_sha256": {"../outside.py": "unused"}}, root=tmp_path)


@pytest.mark.parametrize(
    "pids,allowed", [("", True), (str(os.getpid()), True), ("99999999", False)]
)
def test_only_own_gpu_process_is_allowed(monkeypatch, pids, allowed):
    monkeypatch.setattr(
        "stages.stage_A.a4.benchmark.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout=pids),
    )
    if allowed:
        require_idle_gpu()
    else:
        with pytest.raises(RuntimeError, match="Another GPU process"):
            require_idle_gpu()


@pytest.mark.parametrize(
    "settings",
    [
        {"samples": 0},
        {"samples": 2, "batches": 3},
        {"warmups": 0},
        {"mode": "invalid"},
        {"output_layout": "invalid"},
    ],
)
def test_invalid_settings_fail_before_loading_models(tmp_path, settings):
    with pytest.raises(ValueError):
        measure_latency(tmp_path, **settings)


@pytest.mark.parametrize(
    ("settings", "recorded", "layout"),
    [
        ({}, {}, "packed"),
        ({}, {"output_layout": "direct"}, "direct"),
        ({"output_layout": "packed"}, {"output_layout": "direct"}, "packed"),
        ({"output_layout": "direct"}, {"output_layout": "packed"}, "direct"),
    ],
)
def test_latency_saves_replay_output_layout(
    tmp_path, monkeypatch, settings, recorded, layout
):
    import numpy as np
    import yaml

    from stages.stage_A.a4 import benchmark, training

    run = tmp_path / "run"
    run.mkdir()
    library = run / "retrieval.so"
    library.write_bytes(b"native library")
    checkpoint = run / "a4-final.npz"
    checkpoint.write_bytes(b"checkpoint")
    meta = {
        "retrieval": recorded,
        "native_library_sha256": digest(library),
    }
    metadata = json.dumps(meta)
    (run / "meta.json").write_text(metadata)
    checkpoint_sha256 = digest(checkpoint)

    @contextmanager
    def replay(selected, **options):
        assert selected == run
        assert options["output_layout"] == settings.get("output_layout")
        assert options["native_library"] is None
        assert options["allow_sequential_aligned"]

        def retrieve(queries):
            return queries

        retrieve.info = {"output_layout": layout}
        vector = np.array([1.0], dtype=np.float32)
        yield SimpleNamespace(
            config=SimpleNamespace(
                training=SimpleNamespace(model="tiny", batch_size=1, seed=1, seq_len=2),
                top_m=1,
            ),
            data=SimpleNamespace(
                train=np.array([[1, 2]], dtype=np.int32),
                train_mask=None,
                batch_labels=lambda _: (np.array([[0, 1]]), np.array([0])),
            ),
            bank=SimpleNamespace(
                records=[SimpleNamespace(key_vector=vector, val_vector=vector)],
                input_snapshot_sha256="bank",
            ),
            model=SimpleNamespace(continuous=SimpleNamespace(layers=(0,))),
            arguments=SimpleNamespace(precision="highest", native_library=library),
            metadata=meta,
            result={},
            frozen=None,
            optimizer=None,
            params=None,
            state=None,
            retriever=retrieve,
            checkpoint_sha256=checkpoint_sha256,
            changed_sources=[],
        )

    monkeypatch.setattr(benchmark, "require_idle_gpu", lambda: None)
    monkeypatch.setattr(benchmark, "checkpoint_replay", replay)
    monkeypatch.setattr(training, "make_train_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        benchmark,
        "_paired_samples",
        lambda *args, **kwargs: [
            {
                "step_seconds": 0.01,
                "full_round_trip_seconds": 0.001,
                "cpu_index_seconds": 0.0005,
                "bridge_breakdown_seconds": {},
                "model_breakdown_seconds": {},
                "query_bytes": 4,
                "result_bytes": 16,
            }
        ],
    )
    output = measure_latency(
        run,
        output=tmp_path / "latency",
        samples=1,
        batches=1,
        warmups=1,
        mode="deployment",
        profile_transfers=False,
        **settings,
    )
    result = json.loads((output / "result.json").read_text())
    config = yaml.safe_load((output / "config.yaml").read_text())
    assert (
        result["output_layout"]
        == result["retrieval_backend"]["output_layout"]
        == layout
    )
    assert config["output_layout"] == layout
    assert result["checkpoint_sha256"] == digest(checkpoint) == checkpoint_sha256
    assert result["measurement_native_library_sha256"] == meta["native_library_sha256"]
    assert (run / "meta.json").read_text() == metadata


def test_sequential_aligned_latency_replays_task_batches_in_both_modes(
    tmp_path, monkeypatch
):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import yaml

    from stages.stage_A.a4 import benchmark, training
    from stages.stage_A.a4.data import AlignmentTask, SequentialAlignmentData

    task_blocks = (
        [[1, 2, 0], [2, 3, 4], [3, 4, 0]],
        [[4, 5, 6], [5, 6, 0]],
        [[6, 7, 0]],
    )
    tasks = []
    expected_targets = {}
    for index, rows in enumerate(task_blocks):
        blocks = np.array(rows, dtype=np.int32)
        targets = np.array([(1, row[0] + index) for row in rows], dtype=np.int32)
        tasks.append(
            AlignmentTask(f"task-{index}", 1, blocks, blocks != 0, targets, ())
        )
        expected_targets.update(zip(blocks[:, 0], targets[:, 1], strict=True))
    data = SequentialAlignmentData(
        tuple(tasks), tasks[0].train_blocks, tasks[0].train_mask, None, None, {}, {}
    )
    model_params = {"symbolic": {}, "value": {}}
    optimizer_state = {"step": jnp.asarray(7)}
    deployment_labels = []
    trained_rows = []
    sampled_inputs = {}

    def make_step(*args, detach_alignment_states):
        assert detach_alignment_states

        def step(params, state, ids, positions, targets, mask):
            assert params is model_params and state is optimizer_state
            expected = [expected_targets[row[0]] for row in np.asarray(ids)]
            np.testing.assert_array_equal(targets, expected)
            np.testing.assert_array_equal(mask, ids != 0)
            np.testing.assert_array_equal(
                positions, np.column_stack((np.arange(len(ids)), np.ones(len(ids))))
            )
            trained_rows.extend(np.asarray(ids).tolist())
            return params, {"step": state["step"] + 1}, {}, True

        return step

    def compute_loss(logits, labels, *, losses):
        assert losses == ("CE",)
        jax.debug.callback(
            lambda rows: deployment_labels.extend(rows.tolist()), labels, ordered=True
        )
        return jnp.asarray(1.0)

    continuous = SimpleNamespace(
        layers=(0,),
        clean_pass=lambda ids: (ids, None),
        predict_latents=lambda _frozen, clean: clean,
        sub=SimpleNamespace(compute_loss=compute_loss),
    )
    library = tmp_path / "native.so"
    library.write_bytes(b"library")

    @contextmanager
    def replay(run, **options):
        assert options["allow_sequential_aligned"]
        assert options["output_layout"] == "direct"

        def retrieve(queries):
            return queries

        retrieve.info = {"output_layout": "direct"}
        protocol = {"training_state_source": TRAINING_STATE_SOURCE}
        vector = np.array([1.0], dtype=np.float32)
        yield SimpleNamespace(
            config=SimpleNamespace(
                training=SimpleNamespace(model="tiny", seed=3, batch_size=2, seq_len=3),
                top_m=1,
            ),
            data=data,
            bank=SimpleNamespace(
                records=[SimpleNamespace(key_vector=vector, val_vector=vector)],
                input_snapshot_sha256="bank",
            ),
            model=SimpleNamespace(
                continuous=continuous,
                forward_at_latents=lambda *_args: SimpleNamespace(logits=None),
            ),
            params=model_params,
            state=optimizer_state,
            optimizer=object(),
            frozen=None,
            arguments=SimpleNamespace(native_library=library, precision="highest"),
            metadata={**protocol, "native_library_sha256": digest(library)},
            result=protocol,
            changed_sources=[],
            checkpoint_sha256="fixed",
            retriever=retrieve,
        )

    def sample(phase, invoke, _bridge, _retriever, selected, *_args, **_kwargs):
        sampled_inputs[phase] = selected
        for batch in selected:
            invoke(phase, batch)
        return [
            {
                "step_seconds": 0.01,
                "full_round_trip_seconds": 0.001,
                "cpu_index_seconds": 0.0005,
                "bridge_breakdown_seconds": {},
                "model_breakdown_seconds": {},
                "query_bytes": 4,
                "result_bytes": 16,
            }
        ]

    monkeypatch.setattr(benchmark, "require_idle_gpu", lambda: None)
    monkeypatch.setattr(benchmark, "checkpoint_replay", replay)
    monkeypatch.setattr(training, "make_train_step", make_step)
    monkeypatch.setattr(benchmark, "_paired_samples", sample)
    output = measure_latency(
        tmp_path,
        output=tmp_path / "latency",
        samples=4,
        batches=4,
        warmups=1,
        output_layout="direct",
        profile_transfers=False,
    )
    result = json.loads((output / "result.json").read_text())
    config = yaml.safe_load((output / "config.yaml").read_text())
    assert [row["mode"] for row in result["reports"]] == ["training", "deployment"]
    assert (
        config["batch_tasks"]
        == result["batch_tasks"]
        == ["task-0", "task-1", "task-2", "task-0"]
    )
    assert sampled_inputs["training"] is sampled_inputs["deployment"]
    assert [len(batch[0]) for batch in sampled_inputs["training"]] == [2, 2, 1, 1]
    np.testing.assert_array_equal(sorted(trained_rows), sorted(sum(task_blocks, [])))
    np.testing.assert_array_equal(
        deployment_labels, np.where(np.array(trained_rows) != 0, trained_rows, -100)
    )
    assert int(optimizer_state["step"]) == 7


@pytest.mark.parametrize(
    ("recorded", "override", "expected", "mode", "allow_sequential", "failure"),
    [
        ({}, None, "packed", "aligned", False, None),
        ({"output_layout": "direct"}, None, "direct", "sequential-aligned", True, None),
        (
            {"output_layout": "packed"},
            "direct",
            "direct",
            "sequential-aligned",
            True,
            None,
        ),
        ({"output_layout": "direct"}, "packed", "packed", "aligned", False, None),
        (
            {},
            None,
            None,
            "sequential-aligned",
            False,
            "diagnostics require an aligned run",
        ),
        (
            {},
            None,
            None,
            "runtime",
            True,
            "latency requires an aligned or sequential-aligned run",
        ),
        ({}, None, None, "sequential-aligned", True, "Replay data differs"),
    ],
)
def test_checkpoint_replay_passes_effective_layout_to_native_factory(
    tmp_path, monkeypatch, recorded, override, expected, mode, allow_sequential, failure
):
    from unittest.mock import Mock

    import jax

    import residual
    from stages.stage_A import a3
    from stages.stage_A.a4 import checkpoint, config, data, replay
    from symbolic_memory import bank
    from symbolic_memory.native_bridge import NativeJaxRetriever

    library = tmp_path / "retrieval.so"
    config_path = tmp_path / "residual.yaml"
    meta = {
        "retrieval_backend": "native",
        "retrieval": {**recorded, "return_mode": "event"},
        "source_sha256": {},
        "native_library_sha256": "same-digest",
        "residual_config_sha256": "same-digest",
        "bank_snapshot": "bank",
        "layers": [0],
        "training_arguments": {
            "native_library": str(library),
            "patterns": "patterns",
            "embeddings": "embeddings",
            "precision": "highest",
            "mork_url": "mock",
            "data_mode": mode,
        },
    }
    saved = {
        "status.json": {"stage": "A4", "status": "completed"},
        "results.json": {"stage": "A4"},
        "meta.json": meta,
        "data.json": {},
    }
    monkeypatch.setattr(replay, "read_json", lambda path: saved[path.name])
    monkeypatch.setattr(replay, "digest", lambda _path: "same-digest")
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu")])
    training = SimpleNamespace(jit=True, seed=0, model="tiny", seq_len=2, batch_size=1)
    monkeypatch.setattr(
        config,
        "load_config",
        lambda *a, **kw: SimpleNamespace(
            training=training,
            residual_config=config_path,
            minimum_templates=1,
            top_m=8,
        ),
    )
    adapter = SimpleNamespace(rank=1, activation="identity", scale=1)
    monkeypatch.setattr(
        config,
        "load_residual_config",
        lambda _path: SimpleNamespace(adapter=adapter, objective=None),
    )
    monkeypatch.setattr(residual, "ResidualAdapter", lambda *_args: adapter)
    monkeypatch.setattr(a3, "A3Model", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(replay, "checkpoint_weights", lambda *_args: ({}, {}, {}))
    monkeypatch.setattr(checkpoint, "restore_a3_weights", lambda *_args: None)

    def load_data(args, *_args):
        assert args.data_mode == mode
        if mode == "sequential-aligned":
            provenance = {"task_order": ["changed"]} if failure else {}
            return data.SequentialAlignmentData(
                (), None, None, None, None, provenance, {}
            )
        return SimpleNamespace(provenance={})

    monkeypatch.setattr(data, "load_data", load_data)
    loaded_bank = SimpleNamespace(input_snapshot_sha256="bank", records=[object()])
    monkeypatch.setattr(bank, "load_bank", lambda *_args: loaded_bank)

    # Stop at native construction so no GPU, MORK server or real library is needed.
    factory = Mock(side_effect=RuntimeError("native factory reached"))
    monkeypatch.setattr(NativeJaxRetriever, "from_mork", factory)
    with (
        pytest.raises(
            ValueError if failure else RuntimeError,
            match=failure or "native factory reached",
        ),
        replay.checkpoint_replay(
            tmp_path,
            output_layout=override,
            substrate=SimpleNamespace(architecture=object(), tokenizer=object()),
            allow_sequential_aligned=allow_sequential,
        ),
    ):
        pytest.fail("Mocked native factory should stop replay")
    if failure:
        factory.assert_not_called()
        return
    factory.assert_called_once_with(
        loaded_bank,
        server_url="mock",
        library_path=library,
        top_m=8,
        max_queries=1024,
        output_layout=expected,
        return_mode="event",
    )
    assert meta["retrieval"] == {**recorded, "return_mode": "event"}


class HostSchedule:
    def __init__(self):
        self.values = dict.fromkeys(
            (
                "calls",
                "d2h_seconds",
                "h2d_seconds",
                "host_search_seconds",
                "cpu_index_seconds",
            ),
            0.0,
        )
        self.info = {"return_mode": "sync", "max_top_m": 2, "record_count": 10}
        self.query = SimpleNamespace(size=8, shape=(2, 4))
        self.captured = None
        self.order = []

    def stats(self):
        return dict(self.values)

    @contextmanager
    def capture_queries(self):
        self.captured = []
        try:
            yield self.captured
        finally:
            self.captured = None

    def call(self, query):
        self.values["calls"] += 1
        for field, seconds in (
            ("d2h_seconds", 0.0001),
            ("h2d_seconds", 0.0001),
            ("host_search_seconds", 0.00025),
            ("cpu_index_seconds", 0.0002),
        ):
            self.values[field] += seconds
        if self.captured is not None:
            self.captured.append(query)

    def invoke(self, mode, batch):
        self.order.append("step")
        self.call(self.query)
        self.call(self.query)

    def bridge(self, query):
        self.order.append("bridge")
        self.call(query)


def test_paired_schedule_excludes_warmups_and_alternates_call_order():
    retriever = HostSchedule()
    ticks = iter(index * 0.001 for index in range(8))
    rows = _paired_samples(
        "deployment",
        retriever.invoke,
        retriever.bridge,
        retriever,
        [object()],
        2,
        1,
        lambda value: value,
        lambda value: value,
        expected_calls=2,
        clock=lambda: next(ticks),
    )
    assert len(rows) == 2
    assert retriever.order[-6:] == [
        "step",
        "bridge",
        "bridge",
        "bridge",
        "bridge",
        "step",
    ]
    assert all(row["step_seconds"] == pytest.approx(0.001) for row in rows)
    assert all(row["retrieval_calls_per_step"] == 2 for row in rows)
    assert rows[0]["query_bytes"] == 64
    assert rows[0]["result_bytes"] == 320


def test_capture_must_cover_all_attached_layers():
    retriever = HostSchedule()
    with pytest.raises(RuntimeError, match="attached layers"):
        _paired_samples(
            "deployment",
            retriever.invoke,
            retriever.bridge,
            retriever,
            [object()],
            2,
            1,
            lambda value: value,
            lambda value: value,
            expected_calls=3,
        )


def test_probe_rejects_changed_preparation_input(probe_input, tmp_path):
    payload, replay, tokenizer = probe_input
    source = tmp_path / "reference.json"
    source.write_text("edited")
    payload["inputs"] = [
        {
            "path": str(source),
            "sha256": hashlib.sha256(b"original").hexdigest(),
        }
    ]
    with pytest.raises(ValueError, match="preparation input changed"):
        validate_probes(payload, replay, tokenizer)


def test_probe_rejects_training_text_under_different_identity(probe_input):
    payload, replay, tokenizer = probe_input
    replay.arguments.train_sources.write_text(
        json.dumps(
            {
                "document_id": "other-id",
                "source_text": payload["documents"][0]["source_text"],
            }
        )
    )
    with pytest.raises(ValueError, match="overlaps"):
        validate_probes(payload, replay, tokenizer)
