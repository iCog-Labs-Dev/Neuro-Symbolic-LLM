"""Benchmark CLI, measurement, provenance and visualization regression tests."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from benchmark import benchmark as runner
from benchmark.benchmark import (
    DEFAULT_CONFIGS,
    DEFAULT_RUNTIME_CONFIG,
    EXTERNAL_METRIC_SPECS,
    INTERNAL_METRIC_SPECS,
    MEASURED_METRICS,
    REPORTED_METRICS,
    _a4_symbolic_metrics,
    _filter_adapter_params,
    _load_deployed_metrics,
    _materialize,
    _metric_samples,
    _select_headline_cohort,
    _write_json,
    aggregate_lm_rows,
    effective_condition,
    evaluate_manifest,
    expand_specs,
    finalize_attempt,
    make_manifest,
    measure_ablation_prediction,
    measurement_reason,
    metric_values_for_record,
    next_attempt_name,
    resolve_report_dir,
    select_a3_k,
    sha256_file,
    validate_complete_attempt,
)
from benchmark.summary import report_manifest
from benchmark.visualization import generate_visualizations
from metrics.performance import (
    calibration_stats,
    ece_from_stats,
    expected_calibration_error,
)


@pytest.fixture
def data_loader():
    """Keep report/formula tests runnable without the model training stack."""
    for package in ("datasets", "torch", "optax"):
        pytest.importorskip(package)
    from runtime import data_loader

    return data_loader


def test_ece_finite_when_bins_are_empty() -> None:
    logits = jnp.zeros((2, 5, 10), dtype=jnp.float32)
    logits = logits.at[:, :, 0].set(50.0)
    labels = jnp.zeros((2, 5), dtype=jnp.int32)

    ece = float(expected_calibration_error(logits, labels, bins=15))
    assert math.isfinite(ece)
    assert not math.isnan(ece)
    assert ece == pytest.approx(0.0, abs=1e-3)


def test_ece_confident_wrong_predictions_near_one() -> None:
    logits = jnp.zeros((2, 5, 10), dtype=jnp.float32)
    logits = logits.at[:, :, 0].set(50.0)
    labels = jnp.ones((2, 5), dtype=jnp.int32)

    ece = float(expected_calibration_error(logits, labels, bins=15))
    assert math.isfinite(ece)
    assert ece == pytest.approx(1.0, abs=1e-3)


def test_ece_jits_cleanly() -> None:
    logits = jax.random.normal(jax.random.PRNGKey(0), (2, 8, 16))
    labels = jnp.ones((2, 8), dtype=jnp.int32)

    jitted_ece = jax.jit(expected_calibration_error, static_argnames="bins")
    val1 = float(expected_calibration_error(logits, labels, bins=10))
    val2 = float(jitted_ece(logits, labels, bins=10))
    assert math.isfinite(val2)
    assert val1 == pytest.approx(val2, rel=1e-5)


def test_ece_ignores_masked_labels() -> None:
    logits = jnp.zeros((1, 4, 5), dtype=jnp.float32)
    logits = logits.at[:, :, 0].set(20.0)
    labels = jnp.array([[-100, -100, -100, -100]], dtype=jnp.int32)

    conf_sum, acc_sum, counts = calibration_stats(logits, labels, bins=5)
    assert float(counts.sum()) == 0.0
    ece = float(ece_from_stats(conf_sum, acc_sum, counts))
    assert ece == pytest.approx(0.0)


def test_pooled_ece_across_batches_equals_concatenated() -> None:
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    logits1 = jax.random.normal(k1, (2, 6, 8))
    labels1 = jax.random.randint(k2, (2, 6), 0, 8)
    logits2 = jax.random.normal(k3, (3, 6, 8))
    labels2 = jax.random.randint(k4, (3, 6), 0, 8)

    c1, a1, cnt1 = calibration_stats(logits1, labels1, bins=10)
    c2, a2, cnt2 = calibration_stats(logits2, labels2, bins=10)
    pooled_ece = float(ece_from_stats(c1 + c2, a1 + a2, cnt1 + cnt2))

    logits_cat = jnp.concatenate([logits1, logits2], axis=0)
    labels_cat = jnp.concatenate([labels1, labels2], axis=0)
    cat_ece = float(expected_calibration_error(logits_cat, labels_cat, bins=10))

    assert math.isfinite(pooled_ece)
    assert pooled_ece == pytest.approx(cat_ece, rel=1e-5)


def test_a3_k_sweep_curves_do_not_overwrite(tmp_path: Path) -> None:
    manifest = {
        "schema": 1,
        "runs": [
            {
                "run_id": "a3-seed0-r4-k1-sequential",
                "method": "a3",
                "seed": 0,
                "k": 1,
                "rank": 4,
                "config": str(tmp_path / "cfg.yaml"),
                "results": str(tmp_path / "r1.json"),
            },
            {
                "run_id": "a3-seed0-r16-k1-sequential",
                "method": "a3",
                "seed": 0,
                "k": 1,
                "rank": 16,
                "config": str(tmp_path / "cfg.yaml"),
                "results": str(tmp_path / "r2.json"),
            },
            {
                "run_id": "a3-seed0-r4-k4-sequential",
                "method": "a3",
                "seed": 0,
                "k": 4,
                "rank": 4,
                "config": str(tmp_path / "cfg.yaml"),
                "results": str(tmp_path / "r3.json"),
            },
            {
                "run_id": "a3-seed0-r16-k4-sequential",
                "method": "a3",
                "seed": 0,
                "k": 4,
                "rank": 16,
                "config": str(tmp_path / "cfg.yaml"),
                "results": str(tmp_path / "r4.json"),
            },
        ],
    }
    _write_json(tmp_path / "meta.json", {"runtime_data": {"task_order": ["d1", "d2"]}})
    _write_json(tmp_path / "manifest.json", manifest)
    (tmp_path / "cfg.yaml").write_text("adapter:\n  rank: 16\n", encoding="utf-8")

    _write_json(tmp_path / "r1.json", {"base_loss": [3.0], "loss": [[2.8]]})
    _write_json(tmp_path / "r2.json", {"base_loss": [3.0], "loss": [[2.6]]})
    _write_json(tmp_path / "r3.json", {"base_loss": [3.0], "loss": [[2.7]]})
    _write_json(tmp_path / "r4.json", {"base_loss": [3.0], "loss": [[2.4]]})

    evaluation = evaluate_manifest(tmp_path)
    records_by_id = {r["run_id"]: r for r in evaluation["records"]}

    rec_k1 = records_by_id["a3-seed0-r4-k1-sequential"]
    assert rec_k1["residual_compressibility"] is not None
    assert float(rec_k1["residual_compressibility"]["4"]) == pytest.approx(
        0.5, rel=1e-3
    )

    rec_k4 = records_by_id["a3-seed0-r4-k4-sequential"]
    assert rec_k4["residual_compressibility"] is not None
    assert float(rec_k4["residual_compressibility"]["4"]) == pytest.approx(
        0.5, rel=1e-3
    )


def test_nan_and_inf_sanitized_to_valid_json(tmp_path: Path) -> None:
    bad_data = {
        "metric_nan": float("nan"),
        "metric_inf": float("inf"),
        "metric_neg_inf": float("-inf"),
        "nested": {"val": float("nan")},
        "list": [1.0, float("nan"), 3.0],
    }
    out_file = tmp_path / "sanitized.json"
    _write_json(out_file, bad_data)

    raw_text = out_file.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    loaded = json.loads(raw_text)
    assert loaded["metric_nan"] is None
    assert loaded["metric_inf"] is None
    assert loaded["metric_neg_inf"] is None
    assert loaded["nested"]["val"] is None
    assert loaded["list"] == [1.0, None, 3.0]


def test_resume_rejects_unverified_result_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "test-run"
    run_dir.mkdir(parents=True)
    _write_json(run_dir / "results.json", {"test": {}})

    valid, reason = validate_complete_attempt(
        run_dir,
        condition_sha256="missing",
        config_sha256="missing",
    )
    assert not valid
    assert "missing artifacts" in str(reason)


def test_expand_specs_and_make_manifest(tmp_path: Path) -> None:
    manifest = make_manifest(
        tmp_path,
        seeds=[0, 1],
        methods=["a1", "a3"],
        k_values=[1, 4],
        rank_values=[16],
    )
    assert len(manifest["runs"]) == 6
    assert (tmp_path / "manifest.json").is_file()


def test_a4_command_uses_only_stage_a4_flags(tmp_path: Path) -> None:
    inputs = {}
    for name in (
        "a4_train_sources",
        "a4_validation_sources",
        "a4_alignment_labels",
        "a4_patterns",
        "a4_embeddings",
        "a4_test_sources",
        "a4_native_library",
    ):
        path = tmp_path / name
        path.write_text("input", encoding="utf-8")
        inputs[name] = str(path)
    (tmp_path / "a4_native_library.json").write_text("{}", encoding="utf-8")
    spec = expand_specs(
        tmp_path,
        seeds=[0],
        methods=["a4"],
        k_values=[1],
        rank_values=[16],
        a4_inputs=inputs,
    )[0]
    spec = replace(spec, a4_warm_start=str(tmp_path / "a3.npz"))
    command = runner._command(spec, Path(spec.config))
    assert command[1:4] == [str(runner.RUNNERS["a4"]), "--data-mode", "aligned"]
    assert command[command.index("--seed") + 1] == "0"
    assert command[command.index("--rank") + 1] == "16"
    assert "--runtime-config" not in command
    assert "--training-mode" not in command
    assert "--runtime-source" not in command
    assert "--task-order" not in command
    assert "--heldout-task" not in command
    assert "--arm" not in command


def test_a4_arms_plan_each_seed_and_rank_with_distinct_conditions(tmp_path):
    source = runner.DEFAULT_CONFIGS["a4"]
    base = yaml.safe_load(source.read_text())
    inputs = {
        "a4_data_mode": "aligned",
        "a4_retrieval_backend": "tcp",
        "a4_arms": ["ce_only", "key_only", "value_only", "full"],
    }
    for field in (*runner.A4_BANK_FIELDS, *runner.A4_ALIGNED_FIELDS):
        path = tmp_path / field
        path.write_text(field)
        inputs[field] = str(path)
    manifest = make_manifest(
        tmp_path,
        seeds=[3, 8],
        methods=["a3", "a4"],
        k_values=[1],
        rank_values=[4, 16],
        epochs=2,
        a4_inputs=inputs,
    )
    rows = [row for row in manifest["runs"] if row["method"] == "a4"]
    assert len(rows) == 16
    assert len({row["run_id"] for row in rows}) == 16
    assert len({row["condition_sha256"] for row in rows}) == 16
    expected_weights = {
        "ce_only": (0, 0),
        "key_only": (1, 0),
        "value_only": (0, 1),
        "full": (1, 1),
    }
    residual = source.parent / base["residual_config"]
    for row in rows:
        assert Path(row["config"]) == source
        assert row["a4_arm"] in row["run_id"]
        assert row["a4_data_mode"] == "aligned"
        assert row["a4_epochs"] == 2
        config = yaml.safe_load(Path(row["materialized_config"]).read_text())
        assert Path(config["residual_config"]) == residual
        assert config["retrieval"] == base["retrieval"]
        assert config["training"] == base["training"]
        key_weight, value_weight = expected_weights[row["a4_arm"]]
        assert config["objective"] == {
            "key_weight": key_weight,
            "value_weight": value_weight,
        }


@pytest.mark.parametrize("arm", ["ce_only", "key_only", "value_only"])
def test_sequential_aligned_a4_rejects_ablations_before_manifest(
    tmp_path: Path, arm: str
) -> None:
    output = tmp_path / "benchmark"
    with pytest.raises(
        ValueError, match="Sequential-aligned A4 supports only the full arm"
    ):
        make_manifest(
            output,
            seeds=[0],
            methods=["a4"],
            k_values=[1],
            rank_values=[16],
            a4_inputs={"a4_data_mode": "sequential-aligned", "a4_arms": [arm]},
        )
    assert not output.exists()


def test_runtime_a4_command_and_result(tmp_path):
    bank = {}
    for field in runner.A4_BANK_FIELDS:
        path = tmp_path / field
        path.touch()
        bank[field] = str(path)
    (spec,) = expand_specs(
        tmp_path,
        seeds=[8],
        methods=["a4"],
        k_values=[1],
        rank_values=[16],
        epochs=2,
        a4_inputs={
            **bank,
            "a4_data_mode": "runtime",
            "a4_arms": ["ce_only"],
            "a4_retrieval_backend": "tcp",
        },
    )
    assert spec.a4_arm == "ce_only"
    warm_start = tmp_path / "a3.npz"
    runtime = tmp_path / "materialized-runtime.yaml"
    command = runner._command(
        replace(spec, a4_warm_start=str(warm_start)), Path(spec.config), runtime
    )
    assert command[2:6] == ["--data-mode", "runtime", "--seed", "8"]
    assert command[command.index("--runtime-config") + 1] == str(runtime)
    assert command[command.index("--epochs") + 1] == "2"
    assert "--alignment-labels" not in command and "--train-sources" not in command

    validation = {"shared_validation": {"loss": 2, "ppl": 7, "tokens": 100}}
    record = runner._result_record(
        {
            "mode": "runtime_sequential",
            "seed": 8,
            "validation_scope": "shared",
            "task_order": ["stories_1"],
            "after_task": [validation],
            "test": {"stories": {"loss": 3, "ppl": 20}},
        },
        {"run_id": spec.run_id, "method": "a4", "seed": 8, "a4_arm": spec.a4_arm},
    )
    assert record["protocol"] == "sequential"
    assert record["task_order"] == ["stories_1"]
    assert record["final_mean_loss"] == 2
    assert record["final_mean_ppl"] == pytest.approx(math.exp(2))
    assert record["final_test_mean_loss"] == 3
    assert record["final_test_mean_ppl"] == pytest.approx(math.exp(3))
    assert record["mean_forgetting"] is None


@pytest.mark.parametrize("mode", ["aligned", "runtime", "sequential-aligned"])
def test_a4_follows_fresh_a3_runs_and_resumes_per_seed(tmp_path, monkeypatch, mode):
    from experiments import run_stage_a3
    from experiments.run_stage_a4 import _apply_config_overrides, parse_args
    from runtime.data_loader import RuntimeData, runtime_pairing_fingerprint
    from stages.stage_A.a4.config import load_config

    monkeypatch.setattr(
        runner, "source_fingerprint", lambda _: {"source_sha256": "test"}
    )
    inputs = {"a4_retrieval_backend": "tcp", "a4_data_mode": mode}
    fields = runner.A4_BANK_FIELDS + (
        runner.A4_ALIGNED_FIELDS if mode in {"aligned", "sequential-aligned"} else ()
    )
    for field in fields:
        path = tmp_path / field
        path.write_text(field)
        inputs[field] = str(path)
    output = tmp_path / "benchmark"
    make_manifest(
        output,
        seeds=[7, 19],
        methods=["a3", "a4"],
        k_values=[1],
        rank_values=[4],
        epochs=2,
        a4_inputs=inputs,
    )
    calls = []
    a3_checkpoints = {}

    order = ["first", "second"]
    frozen = {
        "revision": "immutable-commit",
        "architecture": {"hidden_size": 8, "num_layers": 1},
        "tokenizer_sha256": "a" * 64,
    }

    def load_runtime(**kwargs):
        blocks = np.arange(1024, dtype=np.int32).reshape(8, 128)
        tasks = tuple(
            _Task(name, blocks + index, (blocks + index + 2,), 2)
            for index, name in enumerate(order)
        )
        return RuntimeData(
            tasks,
            {"stories": blocks + 4},
            tuple(order),
            {
                "mode": kwargs["source"],
                "training_mode": kwargs["training_mode"],
                "sequence_length": kwargs["sequence_length"],
                "batch_size": kwargs["batch_size"],
                "task_order": order,
            },
        )

    def make_model(*args, rank, **kwargs):
        return SimpleNamespace(
            init_params=lambda key: {
                "layer_0": {
                    "A": jax.random.uniform(key, (8, rank)),
                    "B": np.zeros((rank, 8), dtype=np.float32),
                },
            },
            adapter_params=lambda params: params,
        )

    substrate = SimpleNamespace(
        architecture=SimpleNamespace(hidden_size=8, num_layers=1),
        params={},
        tokenizer=object(),
        pairing_identity=lambda: frozen,
        verify_frozen=lambda: {"params_unchanged": True},
    )
    monkeypatch.setattr(run_stage_a3, "FrozenSubstrate", lambda _: substrate)
    monkeypatch.setattr(
        run_stage_a3,
        "ResidualAdapter",
        lambda *_: SimpleNamespace(layers=(0,), scale=1),
    )
    monkeypatch.setattr(run_stage_a3, "A3Model", make_model)
    monkeypatch.setattr(run_stage_a3, "load_runtime_data", load_runtime)
    monkeypatch.setattr(
        run_stage_a3, "train", lambda **kwargs: (kwargs["params"], {"steps": 0})
    )
    monkeypatch.setattr(
        run_stage_a3, "evaluate_deployment", lambda *args, **kwargs: {"loss": 1.0}
    )
    monkeypatch.setattr(
        run_stage_a3, "log_experiment_header", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(run_stage_a3, "log_final_summary", lambda *args, **kwargs: None)

    real_run = subprocess.run

    def launch(command, **kwargs):
        if command[0] != sys.executable:
            return real_run(command, **kwargs)
        flags = command[2:]

        def option(name):
            return flags[flags.index(name) + 1]

        folder = Path(option("--output-dir")) / option("--run-name")
        config = Path(option("--config"))
        stage = Path(command[1]).stem
        calls.append(stage)
        if stage == "run_stage_a3":
            assert "--record-a4-pairing" in flags
            options = run_stage_a3.parse_args(flags)
            assert options.record_a4_pairing
            seed = yaml.safe_load(config.read_text())["training"]["seed"]
            assert run_stage_a3.main(flags) == 0
            a3_checkpoints[seed] = folder / "checkpoints/a3hybrid_final.npz"
            metadata = json.loads((folder / "meta.json").read_text())
            runtime_sha256 = sha256_file(options.runtime_config)
            data = load_runtime(
                source=options.runtime_source,
                training_mode=options.training_mode,
                sequence_length=128,
                batch_size=8,
            )
            assert metadata["a4_pairing"] == {
                "frozen": frozen,
                "runtime_sha256": runtime_pairing_fingerprint(
                    data,
                    runtime_config_sha256=runtime_sha256,
                ),
                "evaluation_split": "test",
            }
            return SimpleNamespace(returncode=0)
        else:
            checkpoints = folder / "checkpoints"
            checkpoints.mkdir(parents=True)
            meta = (
                {"runtime_data": {"task_order": order}}
                if mode == "runtime"
                else {"runtime_data": None, "task_order": order}
            )
            args = parse_args(flags)
            effective = _apply_config_overrides(load_config(config), args)
            weights = (effective.key_weight, effective.value_weight)
            assert weights == ((0.0, 0.0) if mode == "runtime" else (1.0, 1.0))
            checkpoint = a3_checkpoints[effective.training.seed]
            assert args.warm_start == checkpoint
            assert effective.residual_config == checkpoint.parents[1] / "config.yaml"
            assert args.rank == 4
            assert effective.training.epochs == 2
            (folder / "config.yaml").write_text(yaml.safe_dump(effective.to_dict()))
            (checkpoints / "a4-final.npz").touch()
            pair = json.loads(args.benchmark_pair.read_text())
            assert pair["task_order"] == order
            assert args.runtime_config.is_file()
            meta.update(
                a3_pairing=pair,
                seed=effective.training.seed,
                rank=args.rank,
                warm_start_sha256=sha256_file(checkpoint),
                residual_config_sha256=sha256_file(effective.residual_config),
            )
            result = {
                "mode": {
                    "aligned": "standalone_aligned",
                    "runtime": "runtime_sequential",
                    "sequential-aligned": "sequential_aligned",
                }[mode],
                "seed": effective.training.seed,
                "a3_pairing": pair,
                "task_order": (
                    order if mode in {"runtime", "sequential-aligned"} else []
                ),
                "checkpoints": ["checkpoints/a4-final.npz"],
            }
        _write_json(folder / "meta.json", meta)
        _write_json(folder / "results.json", result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    runner.train_manifest(output)
    manifest = runner._read_json(output / "manifest.json")
    a4_rows = [row for row in manifest["runs"] if row["method"] == "a4"]
    assert calls == ["run_stage_a3", "run_stage_a3", "run_stage_a4", "run_stage_a4"]
    assert all(row["status"] == "complete" for row in a4_rows)
    assert all(
        row["task_order"]
        == (["first", "second"] if mode in {"runtime", "sequential-aligned"} else [])
        for row in a4_rows
    )
    assert a4_rows[0]["a4_warm_start_sha256"] != a4_rows[1]["a4_warm_start_sha256"]
    runner.train_manifest(output)
    assert len(calls) == 4

    a4 = a4_rows[0]
    a3 = manifest["runs"][0]
    pair = a4["a4_pairing"]
    assert pair["run_id"] == a3["run_id"]
    assert pair["checkpoint"] == str(a3_checkpoints[7])
    assert pair["checkpoint_sha256"] == sha256_file(a3_checkpoints[7])
    assert pair["common_sha256"] == runner.fingerprint(a4["a3_a4_common"])
    assert pair["frozen"] == frozen
    result = json.loads(Path(a4["results"]).read_text())
    assert result["a3_pairing"] == pair
    assert runner._result_record(result, a4)["a3_pairing"] == pair

    for key, incompatible in (
        ("runtime_config_sha256", "different-split"),
        ("task_order", ["second", "first"]),
        ("training_mode", "joint"),
        ("model", "different-model"),
        ("seq_len", 256),
        ("layer_selection", {"layers": [2]}),
    ):
        wrong = {**a3, "a3_a4_common": {**a3["a3_a4_common"], key: incompatible}}
        assert runner._resolve_a4_warm_start({"runs": [wrong, a3]}, a4) == pair
        with pytest.raises(RuntimeError, match=key):
            runner._resolve_a4_warm_start({"runs": [wrong]}, a4)

    for wrong in ({**a3, "rank": 16}, {**a3, "seed": 19}):
        with pytest.raises(RuntimeError, match="requested seed, rank"):
            runner._resolve_a4_warm_start({"runs": [wrong]}, a4)
    with pytest.raises(RuntimeError, match="incomplete run"):
        runner._resolve_a4_warm_start({"runs": [{**a3, "status": "running"}]}, a4)
    alternate = {**a3, "run_id": "another-a3", "planned_run_id": "another-plan", "k": 2}
    with pytest.raises(RuntimeError, match="ambiguous compatible A3 runs"):
        runner._resolve_a4_warm_start({"runs": [a3, alternate]}, a4)
    assert (
        runner._resolve_a4_warm_start(
            {"runs": [alternate, a3]}, {**a4, "a4_a3_run_id": a3["run_id"]}
        )
        == pair
    )
    assert (
        runner._resolve_a4_warm_start({"runs": [alternate, a3]}, {**a4, "a4_a3_k": 1})
        == pair
    )
    a3_dir = Path(a3["run_dir"])
    meta_path = a3_dir / "meta.json"
    meta = runner._read_json(meta_path)
    pairing_metadata = meta.pop("a4_pairing")
    completion_spec = runner._read_json(a3_dir / "spec.json")
    _write_json(meta_path, meta)
    runner.finalize_attempt(a3_dir, completion_spec)
    with pytest.raises(RuntimeError, match="missing A4 pairing metadata"):
        runner._resolve_a4_warm_start({"runs": [a3]}, a4)
    for key, invalid in (
        ("evaluation_split", "train"),
        ("runtime_sha256", "invalid"),
        ("frozen", None),
    ):
        _write_json(
            meta_path, {**meta, "a4_pairing": {**pairing_metadata, key: invalid}}
        )
        runner.finalize_attempt(a3_dir, completion_spec)
        with pytest.raises(
            RuntimeError, match="incompatible or incomplete A4 pairing metadata"
        ):
            runner._resolve_a4_warm_start({"runs": [a3]}, a4)
    meta["a4_pairing"] = pairing_metadata
    for changes in (
        {"num_layers": 2},
        {"hidden_size": 16},
        {"adapted_layers": [1]},
        {"runtime_data": {**meta["runtime_data"], "training_mode": "joint"}},
        {"runtime_data": {**meta["runtime_data"], "task_order": list(reversed(order))}},
    ):
        _write_json(meta_path, {**meta, **changes})
        runner.finalize_attempt(a3_dir, completion_spec)
        with pytest.raises(
            RuntimeError, match="incompatible or missing realized configuration"
        ):
            runner._resolve_a4_warm_start({"runs": [a3]}, a4)
    _write_json(meta_path, meta)
    config_path = a3_dir / "config.yaml"
    config_text = config_path.read_text()
    for section, key, invalid in (("training", "seed", 19), ("adapter", "rank", 16)):
        config = yaml.safe_load(config_text)
        config[section][key] = invalid
        config_path.write_text(yaml.safe_dump(config))
        runner.finalize_attempt(a3_dir, completion_spec)
        with pytest.raises(
            RuntimeError, match="incompatible or missing realized configuration"
        ):
            runner._resolve_a4_warm_start({"runs": [a3]}, a4)
    config_path.write_text(config_text)
    runner.finalize_attempt(a3_dir, completion_spec)
    checkpoint = a3_checkpoints[7]
    with checkpoint.open("ab") as stream:
        stream.write(b"changed checkpoint")
    with pytest.raises(RuntimeError, match="artifact hash mismatch"):
        runner._resolve_a4_warm_start({"runs": [a3]}, a4)
    runner.finalize_attempt(a3_dir, completion_spec)
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 sidecar mismatch"):
        runner._resolve_a4_warm_start({"runs": [a3]}, a4)
    a3_checkpoints[7].unlink()
    with pytest.raises(RuntimeError, match="missing final checkpoint"):
        runner._resolve_a4_warm_start({"runs": [a3]}, a4)


def test_real_default_configs_materialize(tmp_path: Path) -> None:
    specs = expand_specs(
        tmp_path,
        seeds=[0],
        methods=["a1", "a2", "a3"],
        k_values=[4],
        rank_values=[4],
    )

    assert {Path(spec.config) for spec in specs} == {
        DEFAULT_CONFIGS[name] for name in ("a1", "a2", "a3")
    }
    for spec in specs:
        materialized = _materialize(spec, tmp_path, epochs=1)
        config = yaml.safe_load(materialized.read_text(encoding="utf-8"))
        assert "domains" not in config
        assert config["adapter"]["rank"] == 4
        assert config["training"]["epochs"] == 1
        stage = yaml.safe_load(Path(spec.config).read_text(encoding="utf-8"))
        shared = yaml.safe_load(
            (runner.ROOT / "configs/training.yaml").read_text(encoding="utf-8")
        )
        assert config["training"]["learning_rate"] == stage["training"]["learning_rate"]
        assert (
            config["training"]["reset_optimizer"]
            == shared["training"]["reset_optimizer"]
        )
        assert config["training"]["model"] == shared["model"]["name"]
        assert config["training"]["seq_len"] == shared["model"]["seq_len"]
        assert (
            config["training"]["eval_batches"]
            == shared["evaluation"]["validation_batches"]
        )


def test_default_rank_sweep_and_runtime_manifest_path(tmp_path):
    manifest = make_manifest(
        tmp_path, seeds=[0], methods=["a1", "a2", "a3"], k_values=[2, 4, 8]
    )
    assert runner.DEFAULT_RANKS == (4, 8, 16)
    assert manifest["rank_values"] == [4, 8, 16]
    assert len(manifest["runs"]) == 15
    assert manifest["runtime_config"] == str(DEFAULT_RUNTIME_CONFIG.resolve())
    assert {row["rank"] for row in manifest["runs"]} == {4, 8, 16}
    source = yaml.safe_load(DEFAULT_RUNTIME_CONFIG.read_text(encoding="utf-8"))
    for row in manifest["runs"]:
        runtime = yaml.safe_load(
            Path(row["materialized_runtime_config"]).read_text(encoding="utf-8")
        )
        assert runtime["datasets"] == source["datasets"]
        assert runtime["evaluation"] == source["evaluation"]
        assert runtime["runtime"]["max_tasks"] == source["runtime"]["max_tasks"]
    with pytest.raises(ValueError, match="positive integers"):
        expand_specs(tmp_path, seeds=[0], methods=["a1"], k_values=[2], rank_values=[])


def test_materialized_config_snapshots_shared_defaults_with_stage_precedence(
    tmp_path, monkeypatch
):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/training.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {
                    "name": "custom-model",
                    "seq_len": 64,
                    "batch_size": 2,
                    "rank": 32,
                },
                "training": {
                    "epochs": 7,
                    "reset_optimizer": True,
                    "learning_rate": 0.9,
                },
                "evaluation": {"validation_batches": 3, "test_batches": 5},
            }
        )
    )
    stage = tmp_path / "stage.yaml"
    stage.write_text(
        yaml.safe_dump({"training": {"learning_rate": 0.025, "batch_size": 4}})
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config = runner._load_stage_config(stage)
    assert config["training"] == {
        "model": "custom-model",
        "seq_len": 64,
        "batch_size": 4,
        "epochs": 7,
        "reset_optimizer": True,
        "learning_rate": 0.025,
        "eval_batches": 3,
        "test_batches": 5,
    }
    assert config["adapter"]["rank"] == 32


def test_runtime_source_override_ignores_yaml_default(
    monkeypatch: pytest.MonkeyPatch,
    data_loader,
) -> None:
    selected: list[str] = []

    def fake_separate(datasets, tokenizer, **kwargs):
        selected.extend(
            item["name"] for item in datasets if item.get("type") == "separate"
        )
        from types import SimpleNamespace

        return (SimpleNamespace(name="eurlex"),), {}, {}

    def fail_stories(*args, **kwargs):
        pytest.fail("stories loader should not be selected")

    monkeypatch.setattr(data_loader, "build_separate_tasks", fake_separate)
    monkeypatch.setattr(data_loader, "build_story_tasks", fail_stories)

    runtime_data = data_loader.load_runtime_data(
        DEFAULT_RUNTIME_CONFIG,
        tokenizer=object(),
        source="separate",
        sequence_length=2,
        batch_size=1,
        eval_batches=1,
    )

    assert runtime_data.metadata["mode"] == "separate"
    assert runtime_data.metadata["validation_scope"] == "task_specific"
    assert selected == ["eurlex", "ledgar", "scotus"]


def test_deployed_evaluation_filters_a2_auxiliary_params() -> None:
    layer_params = {"A": object(), "B": object()}
    full_a2_params = {
        "layer_5": layer_params,
        "cpc_q_5": {"weight": object()},
        "pred_layer_5": {"weight": object()},
    }

    assert _filter_adapter_params(full_a2_params) == {"layer_5": layer_params}


def test_compressibility_unreliable_when_reference_not_better_than_base(
    tmp_path: Path,
) -> None:
    manifest = {
        "schema": 1,
        "runs": [
            {
                "run_id": f"a3-r{r}",
                "method": "a3",
                "seed": 0,
                "k": 1,
                "rank": r,
                "config": str(tmp_path / "cfg.yaml"),
                "results": str(tmp_path / f"r{r}.json"),
            }
            for r in (4, 16)
        ],
    }
    _write_json(tmp_path / "meta.json", {"runtime_data": {"task_order": ["d1", "d2"]}})
    _write_json(tmp_path / "manifest.json", manifest)
    (tmp_path / "cfg.yaml").write_text("adapter:\n  rank: 16\n", encoding="utf-8")
    _write_json(
        tmp_path / "r4.json",
        {"domains": ["d1", "d2"], "base_loss": [3.0, 3.0], "loss": [[2.5, 2.5]]},
    )
    _write_json(
        tmp_path / "r16.json",
        {"domains": ["d1", "d2"], "base_loss": [3.0, 3.0], "loss": [[2.5, 3.5]]},
    )
    ev = evaluate_manifest(tmp_path)
    rec = next(r for r in ev["records"] if r["rank"] == 4)
    assert rec["compressibility_status"] == "unreliable_reference"
    assert rec["residual_compressibility"] is None
    by_domain = rec["residual_compressibility_by_domain"]
    assert by_domain["d1"]["status"] == "ok"
    assert by_domain["d1"]["curve"]["4"] == pytest.approx(1.0)
    assert by_domain["d2"]["status"] == "unreliable_reference"


ROOT = Path(__file__).resolve().parents[2]


def test_lm_aggregation_is_token_weighted() -> None:
    result = aggregate_lm_rows(
        [
            {
                "tokens": 1,
                "loss_sum": 1.0,
                "base_loss_sum": 2.0,
                "kl_sum": 0.1,
                "correct": 1,
            },
            {
                "tokens": 3,
                "loss_sum": 9.0,
                "base_loss_sum": 12.0,
                "kl_sum": 0.9,
                "correct": 0,
            },
        ]
    )

    expected = {
        "tokens": 4,
        "loss": 2.5,
        "base_loss": 3.5,
        "perplexity": math.exp(2.5),
        "base_perplexity": math.exp(3.5),
        "kl": 0.25,
        "token_accuracy": 0.25,
    }
    assert result["status"] == "measured"
    assert {key: result[key] for key in expected} == pytest.approx(expected)


def test_lm_aggregation_reports_no_evaluated_tokens() -> None:
    assert aggregate_lm_rows([]) == {"status": "insufficient_data", "tokens": 0}
    assert aggregate_lm_rows(
        [
            {
                "tokens": 0,
                "loss_sum": 0.0,
                "base_loss_sum": 0.0,
                "kl_sum": 0.0,
                "correct": 0,
            }
        ]
    ) == {"status": "insufficient_data", "tokens": 0}


@pytest.mark.parametrize("tokens", [-1, 1.5, True])
def test_lm_aggregation_rejects_invalid_token_counts(tokens: Any) -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        aggregate_lm_rows(
            [
                {
                    "tokens": tokens,
                    "loss_sum": 0.0,
                    "base_loss_sum": 0.0,
                    "kl_sum": 0.0,
                    "correct": 0,
                }
            ]
        )


def test_shipped_runtime_config_keeps_external_lm_protocols(data_loader) -> None:
    config = data_loader.load_runtime_config(ROOT / "configs/runtime_datasets.yaml")

    assert config["evaluation"]["anchor"]["name"] == "general_language_anchor"
    assert len(config["evaluation"]["anchor"]["texts"]) == 5
    assert all(
        isinstance(dataset.get("revision"), str) and len(dataset["revision"]) == 40
        for dataset in config["datasets"]
    )


class _Dataset:
    column_names = ["body"]

    def __getitem__(self, field: str) -> list[str]:
        assert field == "body"
        return [" first ", "", "second"]


def test_lm_text_loading_forwards_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
    data_loader,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def load_dataset(path: str, **kwargs: Any) -> _Dataset:
        calls.append((path, kwargs))
        return _Dataset()

    monkeypatch.setattr(data_loader, "load_dataset", load_dataset)
    texts = data_loader.load_split_texts(
        {
            "dataset": "owner/corpus",
            "config": "subset",
            "revision": "a" * 40,
            "text_field": "body",
        },
        "train[:10]",
    )

    assert texts == ["first", "second"]
    assert calls == [
        (
            "owner/corpus",
            {
                "name": "subset",
                "split": "train[:10]",
                "revision": "a" * 40,
                "streaming": False,
            },
        )
    ]


def test_array_fingerprint_captures_layout_independent_values_shape_and_dtype(
    data_loader,
) -> None:
    blocks = np.asarray([[1, 2], [3, 4]], dtype=np.int32)
    fingerprint = data_loader.array_fingerprint(blocks)

    assert data_loader.array_fingerprint(np.asfortranarray(blocks)) == fingerprint
    assert data_loader.array_fingerprint(blocks.reshape(1, 4)) != fingerprint
    assert data_loader.array_fingerprint(blocks.astype(np.int64)) != fingerprint


@dataclass(frozen=True)
class _Task:
    name: str
    train_blocks: np.ndarray
    eval_set: tuple[Any, ...]
    epochs: int


def test_runtime_data_applies_task_order_heldout_and_joint_protocols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_loader,
) -> None:
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        "runtime:\n"
        "  source: separate\n"
        "  task_order: [second, first]\n"
        "  training_mode: joint\n"
        "  heldout_tasks: [second]\n"
        "datasets:\n"
        "  - {name: first, type: separate}\n"
        "  - {name: second, type: separate}\n",
        encoding="utf-8",
    )
    first_blocks = np.arange(6, dtype=np.int32).reshape(3, 2)
    second_blocks = np.arange(8, dtype=np.int32).reshape(4, 2)

    def build_tasks(*_args: Any, **_kwargs: Any):
        tasks = (
            _Task("first", first_blocks, (), 2),
            _Task("second", second_blocks, (), 3),
        )
        return tasks, {"first": first_blocks, "second": second_blocks}, {}

    monkeypatch.setattr(data_loader, "build_separate_tasks", build_tasks)
    monkeypatch.setattr(data_loader, "Domain", _Task)

    runtime = data_loader.load_runtime_data(
        config_path,
        tokenizer=object(),
        sequence_length=2,
        batch_size=2,
        eval_batches=1,
    )

    assert [task.name for task in runtime.tasks] == ["first"]
    assert runtime.task_order == ("first",)
    assert runtime.heldout_tasks == ("second",)
    assert runtime.metadata["training_mode"] == "joint"
    assert runtime.training_tasks is not None
    assert [task.name for task in runtime.training_tasks] == ["joint"]
    np.testing.assert_array_equal(
        runtime.training_tasks[0].train_blocks,
        np.tile(first_blocks[:2], (2, 1)),
    )
    assert set(runtime.test_blocks) == {"first", "second"}

    sequential = data_loader.load_runtime_data(
        config_path,
        tokenizer=object(),
        task_order=("first", "second"),
        training_mode="sequential",
        heldout_tasks=(),
        sequence_length=2,
        batch_size=2,
        eval_batches=1,
        epochs_override=1,
    )
    assert sequential.training_tasks is sequential.tasks
    assert sequential.task_order == ("first", "second")
    assert [task.epochs for task in sequential.tasks] == [1, 1]


def test_runtime_pairing_checks_split_membership_and_realized_blocks(
    tmp_path, monkeypatch, data_loader
):
    config = tmp_path / "runtime.yaml"
    config.write_text(
        "runtime: {source: separate}\n"
        "datasets:\n"
        "  - {name: example, type: separate, dataset: example, train_split: train, "
        "validation_split: validation, test_split: test, separator: ' '}\n"
    )
    texts = {"train": ["11 12"], "validation": ["23 24"], "test": ["35 36"]}
    monkeypatch.setattr(data_loader, "load_split_texts", lambda _, split: texts[split])

    def tokenize(text, **_):
        return {"input_ids": [[int(token) for token in text.split()]]}

    def load(sources=None):
        return data_loader.load_runtime_data(
            config,
            tokenize,
            sequence_length=2,
            batch_size=1,
            eval_batches=1,
            source_texts=sources,
        )

    def fingerprint(data):
        return data_loader.runtime_pairing_fingerprint(
            data, runtime_config_sha256=sha256_file(config)
        )

    source_files = {split: set(records) for split, records in texts.items()}
    data = load(source_files)
    original = fingerprint(data)
    assert original == fingerprint(load())
    with pytest.raises(ValueError, match="outside the runtime split"):
        load({**source_files, "validation": {"11 12"}})
    for split in texts:
        saved = texts[split]
        texts[split] = ["24 25"]
        assert original != fingerprint(load()), split
        texts[split] = saved
    assert original != fingerprint(replace(data, task_order=("changed",)))
    assert original != fingerprint(
        replace(data, metadata={**data.metadata, "seed": 123})
    )
    config.write_text(
        config.read_text().replace("dataset: example", "dataset: different")
    )
    assert original != fingerprint(load())


def _condition(**overrides):
    values = {
        "method": "a3",
        "seed": 0,
        "rank": 16,
        "k": 4,
        "protocol": "sequential",
        "task_order": ("eurlex", "ledgar", "scotus"),
        "heldout_tasks": (),
        "a2_arm": None,
        "stage_config_sha256": "a" * 64,
        "runtime_config_sha256": "b" * 64,
        "runtime_source": "separate",
        "epochs": 3,
        "source_sha256": "c" * 64,
    }
    values.update(overrides)
    return effective_condition(**values)


@pytest.mark.parametrize(
    "override",
    [
        {"method": "a2", "a2_arm": "full"},
        {"seed": 1},
        {"rank": 8},
        {"k": 8},
        {"protocol": "joint"},
        {"task_order": ("scotus", "ledgar", "eurlex")},
        {"heldout_tasks": ("scotus",)},
        {"stage_config_sha256": "d" * 64},
        {"runtime_config_sha256": "e" * 64},
        {"runtime_source": "stories"},
        {"epochs": 4},
        {"source_sha256": "f" * 64},
    ],
)
def test_effective_condition_hashes_every_scientific_axis(override) -> None:
    base = _condition()
    assert base["condition_sha256"] != _condition(**override)["condition_sha256"]


def test_attempts_are_append_only(tmp_path: Path) -> None:
    assert next_attempt_name(tmp_path) == "attempt-0001"
    (tmp_path / "attempt-0001").mkdir()
    assert next_attempt_name(tmp_path) == "attempt-0002"


def test_completion_validation_rejects_mutation(tmp_path: Path) -> None:
    run = tmp_path / "attempt-0001"
    run.mkdir()
    (run / "results.json").write_text("{}\n", encoding="utf-8")
    (run / "config.yaml").write_text("adapter: {}\n", encoding="utf-8")
    provenance = run / "provenance"
    provenance.mkdir()
    (provenance / "materialized_stage.yaml").write_text(
        "adapter: {}\n", encoding="utf-8"
    )
    (provenance / "materialized_runtime.yaml").write_text(
        "runtime: {}\n", encoding="utf-8"
    )
    condition = _condition()
    spec = {
        **condition,
        "config_sha256": sha256_file(provenance / "materialized_stage.yaml"),
        "runtime_config_sha256": sha256_file(provenance / "materialized_runtime.yaml"),
    }
    finalize_attempt(run, spec)
    valid, reason = validate_complete_attempt(
        run,
        condition_sha256=condition["condition_sha256"],
        config_sha256=spec["config_sha256"],
    )
    assert valid and reason is None
    (run / "results.json").write_text(json.dumps({"changed": True}), encoding="utf-8")
    valid, reason = validate_complete_attempt(
        run,
        condition_sha256=condition["condition_sha256"],
        config_sha256=spec["config_sha256"],
    )
    assert not valid
    assert "hash mismatch" in str(reason)


def test_k_selection_uses_shared_seed_and_fingerprint():
    rows = []
    for k, seed, data, loss in [
        (1, 0, "shared", 1.0),
        (1, 1, "only-1", 0.01),
        (4, 0, "shared", 0.9),
        (4, 2, "only-4", 10.0),
    ]:
        rows.append(
            {
                "method": "a3",
                "protocol": "sequential",
                "rank": 4,
                "task_order": ["x"],
                "heldout_tasks": [],
                "k": k,
                "seed": seed,
                "runtime_data_sha256": data,
                "final_mean_loss": loss,
            }
        )
    result = select_a3_k(rows, protocol="sequential", rank=4, order=("x",), heldout=())
    assert result["selected_k"] == 4
    assert result["matched_seeds"] == [0]


def test_symbolic_audit_inputs_are_ignored(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("benchmark.benchmark._load_deployed_metrics", lambda *args: {})
    checkpoint = tmp_path / "outputs" / "run" / "params" / "task_0_x.npz"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    config = tmp_path / "config.yaml"
    config.write_text("adapter: {}", encoding="utf-8")
    result = tmp_path / "result.json"
    result.write_text(
        '{"domains": ["x"], "base_loss": [2], "loss": [[1]]}', encoding="utf-8"
    )
    run = {
        "run_id": "a1-0",
        "method": "a1",
        "seed": 0,
        "config": str(config),
        "results": str(result),
        "output_dir": str(tmp_path / "outputs"),
        "run_name": "run",
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps({"runs": [run]}), encoding="utf-8"
    )
    audit_dir = tmp_path / "measurement_inputs"
    audit_dir.mkdir()
    evidence = {
        "schema": "a1-a3-research-audit/v1",
        "run_id": "a1-0",
        "checkpoint_sha256": sha256_file(checkpoint),
        "protocol_sha256": "a" * 64,
        "factor_importance": [[1, 0]],
    }
    (audit_dir / "a1-0.json").write_text(json.dumps(evidence), encoding="utf-8")
    record = evaluate_manifest(tmp_path)["records"][0]
    assert "research_audits" not in record


def test_legacy_probe_metrics_are_not_reported():
    rows = []
    for method in ("a1", "a2", "a3"):
        rows.append(
            {
                "method": method,
                "seed": 0,
                "k": 1 if method == "a3" else None,
                "rank": 4,
                "protocol": "sequential",
                "task_order": ["x"],
                "heldout_tasks": [],
                "runtime_data_sha256": "data",
                "final_mean_loss": 1,
                "research_audits": {
                    "protocol_sha256": "other" if method == "a2" else "same",
                    "metrics": {"naturality_error": 0.1},
                },
            }
        )
    cohort = _select_headline_cohort(rows, 4)
    assert cohort is not None
    assert all(
        not values for values in _metric_samples(cohort, "naturality_error").values()
    )


def test_mixed_curvature_measures_known_cross_hessian():
    import jax.numpy as jnp

    from benchmark.benchmark import measure_mixed_curvature

    params = {"layer_0": {"A": jnp.ones((2,)), "B": jnp.ones((2,))}}
    result = measure_mixed_curvature(
        lambda p: 3 * jnp.sum(p["layer_0"]["A"] * p["layer_0"]["B"]),
        params,
        samples=3,
    )
    assert result["status"] == "measured"
    assert result["value"] == pytest.approx(3 * np.sqrt(2))
    independent = measure_mixed_curvature(
        lambda p: jnp.sum(p["layer_0"]["A"] ** 2) + jnp.sum(p["layer_0"]["B"] ** 2),
        params,
    )
    assert independent["value"] == 0
    with pytest.raises(ValueError, match="positive integer"):
        measure_mixed_curvature(lambda p: 0, params, samples=0)


def test_combined_configuration_covers_required_run_axes(tmp_path):
    manifest = make_manifest(
        tmp_path,
        seeds=[0],
        methods=["a1", "a2", "a3"],
        k_values=[4],
        rank_values=[4, 16],
        protocols=["sequential", "joint", "commutator"],
        task_order=["task_a", "task_b"],
        epochs=1,
    )
    assert len(manifest["runs"]) == 24
    for method in ("a1", "a2", "a3"):
        for rank in (4, 16):
            runs = [
                run
                for run in manifest["runs"]
                if run["method"] == method and run["rank"] == rank
            ]
            assert {run["protocol"] for run in runs} == {
                "sequential",
                "joint",
                "commutator",
            }
            orders = [
                tuple(run["task_order"])
                for run in runs
                if run["protocol"] == "commutator"
            ]
            assert len(orders) == 2 and orders[0] == orders[1][::-1]


def test_report_exact_metrics_and_missing_evidence(tmp_path):
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    _write_json(runs / "manifest.json", {"runtime_source": "stories"})
    _write_json(runs / "evaluation.json", {"records": []})
    path = report_manifest(runs, report_dir=reports)
    content = path.read_text()
    assert len(MEASURED_METRICS) == len(INTERNAL_METRIC_SPECS) + len(
        EXTERNAL_METRIC_SPECS
    )
    assert len(INTERNAL_METRIC_SPECS) == 16
    assert len(EXTERNAL_METRIC_SPECS) == 25
    for label, _, _ in INTERNAL_METRIC_SPECS + EXTERNAL_METRIC_SPECS:
        assert label in content
    assert "No evaluated runs" in content
    assert "Residual direction redundancy" in content
    assert "Invariant redundancy" not in content
    assert "![" not in content
    assert not (runs / "REPORT.md").exists()
    assert (reports / "index.html").is_file()
    assert not any(
        word in content
        for word in (
            "Effective rank",
            "Peak memory",
            "Trainable parameters",
            "Curvature",
        )
    )


def test_report_dir_resolves_from_repo(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert resolve_report_dir() == ROOT / "docs/stage_A_results"
    assert resolve_report_dir("custom") == ROOT / "custom"


def test_general_report_uses_methods_as_rows_and_one_evidence_table(tmp_path):
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    order = ["rocstories_task_1", "rocstories_task_2", "rocstories_task_3"]
    records = []
    for index, method in enumerate(("a1", "a2", "a3")):
        records.append(
            {
                "run_id": method,
                "method": method,
                "seed": 0,
                "rank": 4,
                "k": 4 if method == "a3" else None,
                "protocol": "sequential",
                "runtime_source": "stories",
                "runtime_data_sha256": "shared",
                "task_order": order,
                "heldout_tasks": [],
                "final_mean_loss": 3.0 + index / 10,
                "deployed_evaluation": {
                    "domains": {
                        "rocstories": {
                            "status": "measured",
                            "token_accuracy": 0.3 + index / 100,
                        }
                    }
                },
            }
        )
    records.append(
        {
            "run_id": "a4",
            "method": "a4",
            "seed": 0,
            "rank": 4,
            "k": None,
            "protocol": "a4",
            "runtime_source": "stories",
            "runtime_data_sha256": None,
            "task_order": [],
            "heldout_tasks": [],
            "final_mean_loss": 2.5,
            "deployed_evaluation": {
                "representation": {
                    "task_gradient_conflict": {"mean": 0.33},
                    "residual_direction_redundancy": {
                        "layers": {"layer_0": {"read": 0.1, "write": 0.14}}
                    },
                },
                "ablation_fidelity": {
                    "status": "measured",
                    "mae": 0.77,
                    "spearman": 0.42,
                },
                "a4": {
                    "symbolic": {
                        "a4_retrieval_macro_precision_at_8": 0.8,
                        "a4_retrieval_macro_recall_at_8": 0.7,
                    }
                },
            },
        }
    )
    _write_json(runs / "manifest.json", {"runtime_source": "stories"})
    _write_json(runs / "evaluation.json", {"records": records})
    content = report_manifest(runs, report_rank=4, report_dir=reports).read_text()
    assert "Realized task order: rocstories task 1, 2, 3" in content
    assert "| Method | Residual compressibility |" in content
    assert "| A1 |" in content and "| A2 |" in content and "| A3 |" in content
    lines = content.splitlines()
    header = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("| Method | Validation loss")
    )
    columns = [cell.strip() for cell in lines[header].strip("|").split("|")]
    values = [cell.strip() for cell in lines[header + 5].strip("|").split("|")]
    assert (
        dict(zip(columns, values, strict=True))["Retrieval macro precision @8"]
        == "0.8 (n=1)"
    )
    assert "0.12 (n=1) — final A4 checkpoint, continuous A/B" in content
    assert "0.33 (n=1)" in content
    assert "0.77 (n=1) — continuous rank channels" in content
    assert "0.42 (n=1) — continuous rank channels" in content
    assert "paired delta" not in content.lower()
    assert "| Run | Metric | Value |" not in content
    assert "## Per-dataset token accuracy" not in content
    assert "## Run conditions" not in content
    assert (
        "| Run | Method | Seed | Rank | K | Dataset/test split | Token accuracy | N/A metrics and reasons |"
        in content
    )
    assert "| a1 | A1 | 0 | 4 | None | rocstories | 0.3 (n=1) |" in content


def test_a4_probe_metrics(tmp_path):
    run_dir = tmp_path / "a4"
    _write_json(
        run_dir / "evaluation" / "representation" / "result.json",
        {
            "contract_version": "a4-representation-v1",
            "reports": [
                {
                    "condition": "trained",
                    "next_token_accuracy": 0.62,
                    "kl_base_to_model": 0.14,
                    "layers": [],
                }
            ],
        },
    )
    values, reason, _ = _a4_symbolic_metrics(run_dir)

    assert values["token_accuracy"] == pytest.approx(0.62)
    assert values["domain_kl"] == pytest.approx(0.14)
    assert reason is None


def test_a4_task_gradient_conflict_uses_mean_batch_gradients():
    from metrics.a4.internal import task_gradient_conflict
    from metrics.representation import gradient_conflict

    params = {"weight": jnp.zeros(2)}
    samples = {
        "first": [(3.0, 1.0), (-1.0, -1.0)],
        "second": [(-2.0, 1.0)],
        "third": [(1.0, -2.0)],
        "zero": [(0.0, 0.0)],
    }
    batches = {
        task: [(None, jnp.asarray(row)) for row in rows]
        for task, rows in samples.items()
    }
    measured = task_gradient_conflict(
        params, batches, lambda candidate, _, labels: candidate["weight"] @ labels
    )
    first, second, third = (
        {"weight": jnp.asarray(grad)} for grad in ((1.0, 0.0), (-2.0, 1.0), (1.0, -2.0))
    )
    expected = {
        "first:second": float(gradient_conflict(first, second)),
        "first:third": float(gradient_conflict(first, third)),
        "second:third": float(gradient_conflict(second, third)),
    }
    assert measured["pairs"] == pytest.approx(expected)
    assert measured["evaluation_batches"] == {
        task: len(rows) for task, rows in samples.items()
    }
    assert measured["mean"] == pytest.approx(np.mean(list(expected.values())))
    assert measured["max"] == pytest.approx(max(expected.values()))
    np.testing.assert_array_equal(params["weight"], np.zeros(2))


@pytest.mark.parametrize("mode", ["aligned", "runtime", "sequential-aligned"])
def test_a4_checkpoint_internal_metrics_and_extraction(tmp_path, monkeypatch, mode):
    import httpx
    import optax

    import residual as residual_module
    import stages.stage_A.a3 as a3
    from experiments import run_stage_a4
    from metrics.a4 import internal
    from metrics.representation import gradient_conflict_summary
    from residual.symbolic_head.jax_head import SymbolicHead
    from runtime import data_loader
    from stages.results import RunWriter
    from stages.stage_A.a4 import checkpoint as a4_checkpoint
    from stages.stage_A.a4 import data as a4_data
    from stages.stage_A.a4.config import TRAINING_STATE_SOURCE, load_config
    from stages.stage_A.a4.model import A4Model
    from stages.stage_A.a4.training import init_params, residual_fingerprint
    from symbolic_memory import bank, jax_bridge, service, storage

    def forward(ids, *, modify_fn, intercept_layers):
        hidden = jnp.stack((ids, jnp.ones_like(ids)), axis=-1).astype(jnp.float32)
        return SimpleNamespace(logits=modify_fn(hidden, intercept_layers[0]))

    def compute_loss(logits, labels, *, losses):
        assert losses == ("CE",)
        targets = labels[:, 1:]
        valid = targets != -100
        log_probs = jax.nn.log_softmax(logits[:, :-1], axis=-1)
        selected = jnp.take_along_axis(
            log_probs, jnp.where(valid, targets, 0)[..., None], axis=-1
        )[..., 0]
        return -jnp.sum(jnp.where(valid, selected, 0.0)) / jnp.sum(valid)

    residual = {
        "layer_0": {"A": jnp.eye(2), "B": jnp.asarray([[0.7, 0.0], [0.7, 0.0]])}
    }
    substrate = SimpleNamespace(
        architecture=object(),
        tokenizer=object(),
        run_with_interception=forward,
        compute_loss=compute_loss,
        pairing_identity=lambda: {"revision": "fixed"},
        verify_frozen=lambda: {"params_unchanged": True},
    )
    continuous = SimpleNamespace(
        hidden_size=2,
        layers=(0,),
        seq_len=3,
        scale=1,
        sub=substrate,
        clean_pass=lambda ids: (
            {0: jnp.stack((ids, jnp.ones_like(ids)), axis=-1)},
            jnp.stack((ids, jnp.ones_like(ids)), axis=-1),
        ),
        predict_latents=lambda params, clean: {0: clean[0] @ params["layer_0"]["A"]},
        projection=lambda params, layer: params[f"layer_{layer}"]["B"],
        adapter_params=lambda params: params,
    )

    template_ids = ("left", "right")

    def query_top_k(queries, top_m):
        vectors = np.broadcast_to(np.eye(2, dtype=np.float32), (len(queries), 2, 2))
        return SimpleNamespace(
            keys=vectors,
            values=vectors,
            scores=np.zeros((len(queries), 2), dtype=np.float32),
            template_ids=[template_ids] * len(queries),
        )

    client = SimpleNamespace(
        query_top_k=query_top_k,
        info={
            "record_count": 2,
            "vector_dimension": 2,
            "max_top_m": 8,
            "max_queries": 8,
        },
    )
    retrieve = jax_bridge.JaxRetriever(client, template_ids, top_m=8)
    model = A4Model(continuous, SymbolicHead(2, 2, (0,), retrieve))
    params = init_params(model, 0)
    head = params["symbolic"]
    head["layer_0"]["U_out"] = jnp.asarray([[0.2, -0.2], [0.3, 0.1]])
    config = load_config(DEFAULT_CONFIGS["a4"])
    config = replace(
        config,
        minimum_templates=1,
        training=replace(config.training, batch_size=1, seq_len=3),
    )
    ids = np.array([[1, 0, 1]], dtype=np.int32)
    mask = np.array([[True, True, False]])
    if mode == "runtime":
        data = data_loader.RuntimeData(
            tasks=(
                SimpleNamespace(name="first", train_blocks=ids, eval_set=(ids,)),
                SimpleNamespace(
                    name="second", train_blocks=np.ones_like(ids), eval_set=(ids,)
                ),
            ),
            test_blocks={"shared_test": ids},
            task_order=("first", "second"),
            metadata={"validation_scope": "shared"},
        )
        provenance = data.metadata
        domain, test_domain = "shared_validation", "shared_test"
        labels = jnp.asarray(ids)
    elif mode == "sequential-aligned":
        task_names = ("first", "second", "third")
        targets = np.zeros((1, 2), dtype=np.int32)
        tasks = tuple(
            a4_data.AlignmentTask(name, 1, blocks, mask, targets, ())
            for name, blocks in zip(
                task_names, (ids, np.ones_like(ids), 1 - ids), strict=True
            )
        )
        data = a4_data.SequentialAlignmentData(
            tasks,
            ids,
            mask,
            ids,
            mask,
            {},
            {name: (ids, mask) for name in a4_data.ROCSTORIES_EVAL_GROUPS},
        )
        provenance = data.provenance
        domain, test_domain = "shared_validation", "shared_test"
        labels = jnp.array([[1, 0, -100]])
    else:
        data = a4_data.A4Data(
            ids, ids, ids, np.zeros((1, 2)), {}, validation_mask=mask, test_mask=mask
        )
        provenance = data.provenance
        domain = test_domain = "a4"
        labels = jnp.array([[1, 0, -100]])
    tokens = int(jnp.sum(labels[:, 1:] != -100))
    metadata = {
        "layers": [0],
        "source_sha256": {"benchmark/benchmark.py": "historical-hash"},
        "bank_snapshot": "bank",
        "retrieval_backend": "tcp",
        "residual_config_sha256": sha256_file(config.residual_config),
        "training_arguments": {
            "precision": "highest",
            "max_grad_norm": 1.0,
            "data_mode": mode,
            "mork_url": "mock",
            "retrieval_host": "mock",
            "retrieval_port": 0,
            "patterns": "patterns.jsonl",
            "embeddings": "embeddings.jsonl",
            "runtime_config": str(DEFAULT_RUNTIME_CONFIG),
            "epochs": None,
        },
    }
    result = {
        "stage": "A4",
        "mode": {
            "runtime": "runtime_sequential",
            "aligned": "standalone_aligned",
            "sequential-aligned": "sequential_aligned",
        }[mode],
        "updates": 0,
        "frozen_residual_sha256": residual_fingerprint(model, residual),
    }
    if mode == "runtime":
        result["after_task"] = [{domain: {"loss": 0.4, "tokens": tokens}}]
        result["training_state_source"] = TRAINING_STATE_SOURCE
        metadata["training_state_source"] = TRAINING_STATE_SOURCE
        metadata["a3_pairing"] = result["a3_pairing"] = {
            "frozen": substrate.pairing_identity(),
            "runtime_data_sha256": data_loader.runtime_pairing_fingerprint(
                data, runtime_config_sha256=sha256_file(DEFAULT_RUNTIME_CONFIG)
            ),
        }
    elif mode == "sequential-aligned":
        result["after_task"] = [
            {
                name: {"loss": 0.4, "tokens": tokens}
                for name in (domain, *a4_data.ROCSTORIES_EVAL_GROUPS)
            }
        ]
    else:
        result["validation"] = {"loss": 0.4, "tokens": tokens}
    with RunWriter(tmp_path, "a4") as writer:
        writer.write_config(config.to_dict())
        writer.write_json("data.json", provenance)
        writer.write_json("meta.json", metadata)
        writer.write_json("results.json", result)
        writer.write_json("status.json", {"stage": "A4", "status": "completed"})
        frozen_path = writer.save_params("a3-frozen", residual)
        checkpoint = writer.save_checkpoint(
            "a4-final",
            a4_checkpoint.pack_head_params(params),
            frozen_residual_sha256=result["frozen_residual_sha256"],
            bank_snapshot_sha256="bank",
            updates=0,
        )
        run_dir = writer.dir
    checkpoint_sha256 = sha256_file(checkpoint)
    frozen_sha256 = sha256_file(frozen_path)

    def no_optimizer(*_args, **_kwargs):
        pytest.fail("Read-only A4 evaluation must skip optimizer setup")

    def check_gradient_parameters(gradients):
        for by_layer in gradients.values():
            assert set(by_layer) == set(head)
            assert all(
                set(layer) == {"W_sym", "b_sym", "U_out"} for layer in by_layer.values()
            )
        return gradient_conflict_summary(gradients)

    monkeypatch.setattr(optax, "chain", no_optimizer)
    monkeypatch.setattr(
        internal, "gradient_conflict_summary", check_gradient_parameters
    )
    monkeypatch.setattr(run_stage_a4, "_resolve_substrate", lambda *a, **kw: substrate)
    monkeypatch.setattr(
        residual_module, "ResidualAdapter", lambda *a: SimpleNamespace(scale=1)
    )
    monkeypatch.setattr(a3, "A3Model", lambda *a, **kw: continuous)
    monkeypatch.setattr(
        a4_checkpoint,
        "restore_a3_weights",
        lambda _, weights: jax.tree.map(jnp.asarray, weights),
    )
    monkeypatch.setattr(a4_data, "load_data", lambda *a: data)
    monkeypatch.setattr(data_loader, "load_runtime_data", lambda *a, **kw: data)
    monkeypatch.setattr(
        bank,
        "load_bank",
        lambda *a: SimpleNamespace(
            input_snapshot_sha256="bank",
            records=[SimpleNamespace(template_id=name) for name in template_ids],
            vector_dim=2,
        ),
    )
    monkeypatch.setattr(
        storage,
        "MorkTemplateStore",
        lambda *a: nullcontext(SimpleNamespace(check_bank=lambda _: {"matches": True})),
    )
    monkeypatch.setattr(service, "RetrievalClient", lambda *a: nullcontext(client))
    destination = tmp_path / "evaluation_artifacts"
    run = {
        "method": "a4",
        "run_dir": str(run_dir),
        "evaluation_output_dir": str(destination),
    }
    record = {
        "method": "a4",
        "deployed_evaluation": _load_deployed_metrics(run, result),
    }
    artifact = runner._read_json(destination / "internal/result.json")
    assert artifact["checkpoint_sha256"] == checkpoint_sha256 == sha256_file(checkpoint)
    assert sha256_file(frozen_path) == frozen_sha256
    assert artifact["changed_training_sources"] == ["benchmark/benchmark.py"]
    assert metric_values_for_record(record, "residual_direction_redundancy", 2) == [
        pytest.approx(0.5)
    ]
    audit = artifact["ablation_fidelity"]
    assert audit["status"] == "measured", audit
    assert audit["measured_components"] == 2
    assert audit["domains"][test_domain]["tokens"] == tokens
    clean, base_logits = continuous.clean_pass(ids)
    logits = model.forward_at_latents(
        residual, head, ids, continuous.predict_latents(residual, clean)
    ).logits
    assert audit["domains"][test_domain]["full_loss"] == pytest.approx(
        float(compute_loss(logits, labels, losses=("CE",)))
    )
    assert metric_values_for_record(record, "ablation_mae", 2) == [
        pytest.approx(audit["mae"])
    ]
    if audit["spearman"] is None:
        assert "nonconstant" in measurement_reason(record, "ablation_spearman")
    else:
        assert metric_values_for_record(record, "ablation_spearman", 2) == [
            pytest.approx(audit["spearman"])
        ]
    assert audit["symbolic_head"]["status"] == "not_applicable"
    if mode != "aligned":
        conflict = artifact["task_gradient_conflict"]
        assert conflict["status"] == "measured", conflict
        expected_pairs = {"first:second"}
        if mode == "sequential-aligned":
            expected_pairs.update(("first:third", "second:third"))
        assert set(conflict["pairs"]) == expected_pairs
        assert metric_values_for_record(record, "task_gradient_conflict", 2) == [
            conflict["mean"]
        ]
    else:
        assert "one training task" in measurement_reason(
            record, "task_gradient_conflict"
        )
    improvement = artifact["validation_improvement"]
    assert improvement["status"] == "measured", improvement
    assert improvement["loss_improvement"] == pytest.approx(
        float(compute_loss(base_logits, labels, losses=("CE",)))
        - audit["domains"][test_domain]["full_loss"]
    )

    def unavailable(*args):
        raise httpx.ConnectError("bank service unavailable")

    monkeypatch.setattr(storage, "MorkTemplateStore", unavailable)
    offline = _load_deployed_metrics(run, result)
    assert (
        offline["representation"]["residual_direction_redundancy"]["status"]
        == "measured"
    )
    assert offline["ablation_fidelity"]["status"] == "unavailable"
    assert "bank service unavailable" in offline["ablation_fidelity"]["reason"]

    # The companion file by itself cannot establish what the final head used.
    np.savez(
        run_dir / "params/a3-frozen.npz",
        **{"layer_0/A": np.eye(2), "layer_0/B": np.eye(2)},
    )
    rejected = _load_deployed_metrics(run, result)["representation"][
        "residual_direction_redundancy"
    ]
    assert rejected["status"] == "unavailable"
    assert "does not match the final A4 checkpoint" in rejected["reason"]


def test_a4_compressibility_groups_only_matched_ranks(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    runs = []
    for arm, rank, improvement in (
        ("full", 4, 0.2),
        ("full", 16, 0.4),
        ("full", 32, 1.0),
        ("key_only", 4, 0.2),
        ("key_only", 16, -0.1),
        ("ce_only", 8, 1.0),
    ):
        name = f"{arm}-{rank}"
        result = tmp_path / f"{name}.json"
        _write_json(
            result,
            {
                "mode": "standalone_aligned",
                "improvement": improvement,
                "split": "different-splits" if rank == 32 else "same-splits",
            },
        )
        runs.append(
            {
                "run_id": name,
                "method": "a4",
                "seed": 0,
                "rank": rank,
                "a4_arm": arm,
                "results": str(result),
                "config": str(config),
            }
        )
    _write_json(tmp_path / "manifest.json", {"runs": runs})
    monkeypatch.setattr(
        runner,
        "_load_deployed_metrics",
        lambda _, result: {
            "validation_improvement": {
                "status": "measured",
                "matched_condition_sha256": result["split"],
                "loss_improvement": result["improvement"],
                "domain_loss_improvement": {"a4": result["improvement"]},
            }
        },
    )
    records = {rec["run_id"]: rec for rec in evaluate_manifest(tmp_path)["records"]}
    assert records["full-4"]["residual_compressibility"] == {"4": 0.5, "16": 1.0}
    assert records["full-4"]["residual_compressibility_by_domain"]["a4"]["curve"] == {
        "4": 0.5,
        "16": 1.0,
    }
    assert records["key_only-4"]["compressibility_status"] == "unreliable_reference"
    assert records["ce_only-8"]["compressibility_status"] == "insufficient_ranks"
    assert records["full-32"]["compressibility_status"] == "insufficient_ranks"


def test_a4_compressibility_matches_rank_sweeps_by_effective_a3_k(
    tmp_path, monkeypatch
):
    from metrics.a4.internal import _validation_improvements
    from stages.stage_A.a4.config import load_config, load_residual_config
    from stages.stage_A.a4.data import A4Data

    config = load_config(DEFAULT_CONFIGS["a4"])
    inherited = load_residual_config(config.residual_config)
    blocks = np.zeros((1, config.training.seq_len), dtype=np.int32)
    data = A4Data(blocks, blocks, None, np.empty((0, 2)), {})
    runs = []
    for rank, a3_k, adapted_loss in ((4, 1, 0.75), (8, 1, 0.5), (16, 2, 0.25)):
        directory = tmp_path / str(rank)
        directory.mkdir()
        residual_path = directory / "config.yaml"
        effective = replace(
            inherited,
            adapter=replace(inherited.adapter, rank=rank),
            objective=replace(inherited.objective, infer_steps=a3_k),
        ).to_dict()
        effective["a3_hybrid"] = effective.pop("objective")
        residual_path.write_text(yaml.safe_dump(effective))
        result_path = directory / "results.json"
        _write_json(
            result_path,
            {
                "mode": "standalone_aligned",
                "validation": {"loss": adapted_loss, "tokens": blocks.shape[1] - 1},
            },
        )
        runs.append(
            {
                "run_id": directory.name,
                "method": "a4",
                "seed": config.training.seed,
                "rank": rank,
                "config": str(residual_path),
                "results": str(result_path),
            }
        )
    _write_json(tmp_path / "manifest.json", {"runs": runs})

    def deployed_metrics(run, result):
        residual_path = Path(run["config"])
        replay = SimpleNamespace(
            config=replace(config, residual_config=residual_path),
            result=result,
            data=data,
            arguments=SimpleNamespace(precision="highest", max_grad_norm=1.0),
            metadata={
                "layers": [0],
                "source_sha256": {},
                "bank_snapshot": "bank",
                "retrieval_backend": "tcp",
                "a3_pairing": {
                    "frozen": {"revision": "fixed"},
                    "residual_config_sha256": sha256_file(residual_path),
                    "runtime_data_sha256": "same-splits",
                },
            },
        )
        improvement = _validation_improvements(
            replay, lambda _ids, _labels: (1.0, result["validation"]["loss"])
        )
        return {"validation_improvement": improvement}

    monkeypatch.setattr(runner, "_load_deployed_metrics", deployed_metrics)
    rank4, rank8, rank16 = evaluate_manifest(tmp_path)["records"]
    assert rank4["a4_rank_condition_sha256"] == rank8["a4_rank_condition_sha256"]
    assert rank4["a4_rank_condition_sha256"] != rank16["a4_rank_condition_sha256"]
    assert rank4["residual_compressibility"] == {"4": 0.5, "8": 1.0}
    assert rank16["compressibility_status"] == "insufficient_ranks"


def test_effect_magnitudes_are_not_prediction_fidelity():
    record = {
        "deployed_evaluation": {
            "representation": {"adapter_ablations": {"mean_loss_increase": 1.5}}
        }
    }
    for key in ("ablation_mae", "ablation_spearman"):
        assert metric_values_for_record(record, key, 16) == []
        assert "predictor" in measurement_reason(record, key)
    for key in ("adapter_ablation", "causal_fingerprint", "cross_adapter_curvature"):
        assert metric_values_for_record(record, key, 16) == []


def test_compressibility_table_separates_conditions_and_deduplicates_sweeps():
    from benchmark.summary import _compressibility_tables

    records = []
    for seed, small in ((0, 1.1), (1, 1.3)):
        for rank in (4, 8, 16):
            records.append(
                {
                    "method": "a3",
                    "k": 2,
                    "seed": seed,
                    "rank": rank,
                    "protocol": "sequential",
                    "task_order": ["task_a"],
                    "runtime_data_sha256": f"data-{seed}",
                    "residual_compressibility": {"4": small, "8": 0.9, "16": 1.0},
                }
            )
    records.append(
        {
            **records[0],
            "k": 8,
            "residual_compressibility": {"4": -2.955, "8": 0.194, "16": 1.0},
        }
    )
    records.append({**records[0], "protocol": "joint"})
    records.append({**records[0], "status": "invalid", "k": 99})
    content = "\n".join(_compressibility_tables(records))
    assert "| Method/configuration | Rank 4 | Rank 8 | Rank 16 reference |" in content
    assert "| A3, K=2 | 1.200 (n=2) | 0.900 (n=2) | 1.000 (n=2) |" in content
    assert "| A3, K=8 | -2.955 (n=1) | 0.194 (n=1) | 1.000 (n=1) |" in content
    assert content.count("| Method/configuration |") == 2
    assert "K=99" not in content
    assert "N/A" in "\n".join(_compressibility_tables([]))


def test_reevaluation_replaces_old_metric_catalog_without_editing_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    _write_json(path, {"runs": [], "measured_metrics": ["invariant_redundancy"]})
    original = path.read_bytes()
    evaluation = evaluate_manifest(tmp_path)
    assert evaluation["measured_metrics"] == list(REPORTED_METRICS)
    assert "residual_direction_redundancy" in evaluation["measured_metrics"]
    assert "invariant_redundancy" not in evaluation["measured_metrics"]
    assert path.read_bytes() == original


def test_summary_has_no_plotting_dependency():
    import benchmark.summary as summary

    tree = ast.parse(Path(summary.__file__).read_text())
    imports = [
        node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)
    ]
    assert all(
        "matplotlib" not in ast.unparse(node)
        and "visualization" not in ast.unparse(node)
        for node in imports
    )


def test_empty_artifacts_generate_explicit_na_figures(tmp_path):
    pytest.importorskip("matplotlib")
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    reports.mkdir()
    sentinel = reports / "keep.txt"
    sentinel.write_text("keep")
    _write_json(runs / "manifest.json", {})
    _write_json(runs / "evaluation.json", {"records": []})
    generate_visualizations(runs, reports)
    assert sentinel.read_text() == "keep"
    for section in ("A1", "A2", "A3", "comparison"):
        folder = reports / "stage_A" / section
        assert len(list((folder / "figures").glob("*.png"))) == (
            len(INTERNAL_METRIC_SPECS) + len(EXTERNAL_METRIC_SPECS)
        )
        report = next(folder.glob("*.md")).read_text()
        assert "Figures are stored separately" in report
        assert "![" not in report
    assert "<img" not in (reports / "index.html").read_text()


def test_quadratic_gate_predictor_and_true_ablations_are_independent():
    params = {"layer_0": {"A": jnp.eye(2), "B": jnp.array([[1.0], [2.0]])}}
    original = np.asarray(params["layer_0"]["B"]).copy()
    ids = jnp.array([[0, 1, 1], [1, 0, 0]])

    def loss(p, batch):
        return 10 + (1 + batch[0, 0]) * p["layer_0"]["B"].sum()

    audit = measure_ablation_prediction(loss, params, {"shared_test": (ids,)})
    np.testing.assert_allclose(
        [point["gradient"] for point in audit["pairs"]], [1.5, 3]
    )
    np.testing.assert_allclose(
        [point["fisher_diagonal"] for point in audit["pairs"]], [2.5, 10]
    )
    np.testing.assert_allclose(
        [point["predicted"] for point in audit["pairs"]], [-0.25, 2]
    )
    np.testing.assert_allclose(
        [point["actual"] for point in audit["pairs"]], [-1.5, -3]
    )
    assert audit["mae"] == pytest.approx(3.125)
    assert audit["spearman"] == pytest.approx(-1)
    split = measure_ablation_prediction(
        loss, params, {"shared_test": (ids[:1], ids[1:])}
    )
    assert split["pairs"] == audit["pairs"]
    np.testing.assert_array_equal(params["layer_0"]["B"], original)


def test_constant_ablation_effects_have_mae_but_no_spearman():
    params = {"layer_0": {"A": jnp.eye(2), "B": jnp.zeros((2, 2))}}
    audit = measure_ablation_prediction(
        lambda p, ids: jnp.sum(p["layer_0"]["B"]),
        params,
        {"test": (jnp.ones((1, 3), dtype=jnp.int32),)},
    )
    assert audit["mae"] == 0
    assert audit["spearman"] is None
    record = {"deployed_evaluation": {"ablation_fidelity": audit}}
    assert metric_values_for_record(record, "ablation_mae", 2) == [0]
    assert metric_values_for_record(record, "ablation_spearman", 2) == []
    assert "nonconstant" in measurement_reason(record, "ablation_spearman")


def test_ablation_sampling_and_missing_test_data():
    params = {"layer_0": {"A": jnp.ones((1, 4)), "B": jnp.arange(4.0)[:, None]}}

    def loss(p, ids):
        return jnp.sum(p["layer_0"]["B"])

    with pytest.raises(ValueError, match="held-out"):
        measure_ablation_prediction(loss, params, {})
    with pytest.raises(ValueError, match="finite"):
        measure_ablation_prediction(
            lambda p, ids: loss(p, ids) * jnp.nan,
            params,
            {"test": (jnp.ones((1, 3)),)},
        )
    audit = measure_ablation_prediction(
        loss, params, {"test": (jnp.ones((1, 3)),)}, max_components=2
    )
    assert [row["channel"] for row in audit["pairs"]] == [0, 3]


@pytest.mark.parametrize("method", ["a1", "a2", "a3"])
@pytest.mark.parametrize("source", ["stories", "separate"])
def test_checkpoint_evaluation_respects_loader_test_keys(
    monkeypatch, tmp_path, method, source
):
    def module(name, **members):
        value = ModuleType(name)
        value.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, value)

    class Substrate:
        def __init__(self, model):
            self.tokenizer = object()
            self.architecture = object()

        def run_with_interception(self, ids, modify_fn, intercept_layers):
            hidden = jax.nn.one_hot(ids, 2)
            logits = modify_fn(hidden, 0)
            return SimpleNamespace(logits=logits, hidden_state=lambda layer: hidden)

        def compute_loss(self, logits, ids, losses):
            probabilities = jax.nn.log_softmax(logits[:, :-1], axis=-1)
            return -jnp.take_along_axis(probabilities, ids[:, 1:, None], axis=-1).mean()

    class Adapter:
        layers = (0,)
        scale = 1.0

        def __init__(self, config, architecture):
            pass

        def validate_params(self, params):
            assert params["layer_0"]["B"].shape == (2, 2)

        def encode(self, block, hidden):
            return hidden @ block["A"]

        def modify_fn(self, params):
            return lambda hidden, layer: (
                hidden + self.encode(params["layer_0"], hidden) @ params["layer_0"]["B"]
            )

    ids = jnp.array([[0, 1, 0], [1, 0, 1]])
    names = (
        ["rocstories_task_1", "rocstories_task_2"]
        if source == "stories"
        else ["left", "right"]
    )
    test_sets = (
        {"rocstories": (ids,)} if source == "stories" else dict.fromkeys(names, (ids,))
    )
    tasks = [
        SimpleNamespace(name=name, train_blocks=np.asarray([[index, index, 1 - index]]))
        for index, name in enumerate(names)
    ]
    runtime = SimpleNamespace(tasks=tasks, get_test_sets=lambda *args: test_sets)
    calls = []

    def load_runtime_data(**kwargs):
        calls.append(kwargs)
        return runtime

    module(
        "frozenllm.substrate",
        FrozenSubstrate=Substrate,
        identity_modify=lambda hidden, layer: hidden,
    )
    module(
        "residual",
        ResidualAdapter=Adapter,
        ResidualConfig=SimpleNamespace(from_dict=lambda config: config),
    )
    module(
        "runtime.data_loader",
        load_runtime_data=load_runtime_data,
        load_runtime_config=lambda path: {},
    )
    module(
        "stages.stage_base",
        TrainingConfig=SimpleNamespace(
            from_dict=lambda config: SimpleNamespace(
                model="tiny", seq_len=3, batch_size=2, eval_batches=1, epochs=1
            )
        ),
        make_eval_set=lambda blocks, *args: (jnp.asarray(blocks),),
    )
    module(
        "stages.results",
        load_params=lambda path: {
            "layer_0": {"A": jnp.eye(2), "B": jnp.array([[0.2, -0.1], [0.4, 0.3]])}
        },
    )
    config = tmp_path / "config.yaml"
    config.write_text("adapter: {}\n")
    checkpoint = tmp_path / "attempt" / "params"
    checkpoint.mkdir(parents=True)
    (checkpoint / "task_1_finished.npz").touch()
    run = {
        "method": method,
        "config": str(config),
        "materialized_runtime_config": str(config),
        "runtime_source": source,
        "task_order": names,
        "output_dir": str(tmp_path),
        "run_name": "attempt",
    }
    measured = _load_deployed_metrics(run, {})
    assert measured["status"] == "measured"
    assert set(measured["domains"]) == set(test_sets)
    assert calls[0]["task_order"] == names
    conflict = measured["representation"]["task_gradient_conflict"]
    assert conflict["status"] == "measured"
    assert list(conflict["evaluation_batches"]) == names
    assert conflict["split"].startswith("train")
    redundancy = measured["representation"]["residual_direction_redundancy"]["layer_0"]
    assert redundancy["read"] == pytest.approx(0)
    assert redundancy["write"] == pytest.approx(1 / np.sqrt(5))
    assert measured["ablation_fidelity"]["status"] == "measured"
    assert measured["ablation_fidelity"]["pairs"]
    record = {"deployed_evaluation": measured}
    for key in (
        "token_accuracy",
        "calibration",
        "domain_kl",
        "residual_direction_redundancy",
        "task_gradient_conflict",
        "ablation_mae",
        "ablation_spearman",
    ):
        assert metric_values_for_record(record, key, 2), key
    assert metric_values_for_record(record, "invariant_redundancy", 2) == []


@pytest.mark.parametrize("source", ["stories", "separate"])
def test_runtime_source_and_optional_order(tmp_path, source):
    config = tmp_path / "runtime.yaml"
    config.write_text(yaml.safe_dump({"runtime": {"source": source}, "datasets": []}))
    manifest = runner.make_manifest(
        tmp_path / "runs",
        seeds=[0],
        methods=["a1"],
        k_values=[1],
        runtime_config=config,
    )
    row = manifest["runs"][0]
    assert row["runtime_source"] == source
    assert row["task_order"] == []
    assert source in row["run_id"]
    spec = runner.expand_specs(
        tmp_path, seeds=[0], methods=["a1"], k_values=[1], runtime_config=config
    )[0]
    command = runner._command(spec, Path(row["materialized_config"]))
    assert "--task-order" not in command
    assert "--heldout-task" not in command
    overridden = runner.expand_specs(
        tmp_path,
        seeds=[0],
        methods=["a1"],
        k_values=[1],
        runtime_config=config,
        runtime_source="custom",
        task_order=["arbitrary"],
    )[0]
    assert overridden.runtime_source == "custom"
    assert runner._command(overridden, Path(overridden.config))[-2:] == [
        "--task-order",
        "arbitrary",
    ]


@pytest.mark.parametrize(
    "protocol,flag", [("heldout", "--heldout-task"), ("commutator", "--task-order")]
)
def test_named_protocols_fail_before_materialization(tmp_path, protocol, flag):
    with pytest.raises(ValueError, match=flag):
        runner.make_manifest(
            tmp_path, seeds=[0], methods=["a1"], k_values=[1], protocols=[protocol]
        )
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("source", ["stories", "separate"])
def test_realized_identity_and_resume(tmp_path, monkeypatch, source):
    monkeypatch.setattr(
        runner, "source_fingerprint", lambda root: {"source_sha256": "source"}
    )
    output = tmp_path / "runs"
    runner.make_manifest(
        output,
        seeds=[0],
        methods=["a1"],
        k_values=[1],
        rank_values=[16],
        runtime_source=source,
    )
    calls = []

    def subprocess_run(command, **kwargs):
        calls.append(command)
        folder = (
            Path(command[command.index("--output-dir") + 1])
            / command[command.index("--run-name") + 1]
        )
        folder.mkdir(parents=True)
        runtime = command[command.index("--runtime-config") + 1]
        config = command[command.index("--config") + 1]
        (folder / "config.yaml").write_bytes(Path(config).read_bytes())
        runner._write_json(
            folder / "meta.json",
            {"runtime_data": {"task_order": ["generated_task"], "source": source}},
        )
        runner._write_json(
            folder / "results.json",
            {"domains": ["generated_task"], "loss": [[2.0]], "base_loss": [3.0]},
        )
        assert yaml.safe_load(Path(runtime).read_text())["runtime"]["source"] == source
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", subprocess_run)
    runner.train_manifest(output)
    row = runner._read_json(output / "manifest.json")["runs"][0]
    assert row["task_order"] == ["generated_task"]
    assert row["run_id"] != row["planned_run_id"]
    spec = runner._read_json(Path(row["run_dir"]) / "spec.json")
    assert spec["condition_sha256"] == row["condition_sha256"]
    assert spec["run_id"] == row["run_id"]
    runner.train_manifest(output)
    assert len(calls) == 1

    def deployed(run, result):
        assert run["task_order"] == ["generated_task"]
        return {"status": "unavailable", "reason": "test stub"}

    monkeypatch.setattr(runner, "_load_deployed_metrics", deployed)
    result = runner.evaluate_manifest(output)
    assert result["records"][0]["task_order"] == ["generated_task"]
    runner.train_manifest(output, epochs=2)
    assert len(calls) == 2
    updated = runner._read_json(output / "manifest.json")["runs"][0]
    assert updated["run_name"] == "attempt-0002"


def test_default_cli_runs_plan_train_eval(tmp_path, monkeypatch):
    calls = []

    def plan(*args, **kwargs):
        assert tuple(kwargs["rank_values"]) == (4, 8, 16)
        assert kwargs["methods"] == ["a1", "a2", "a3", "a4"]
        calls.append("plan")
        return {"runs": []}

    monkeypatch.setattr(runner, "make_manifest", plan)
    monkeypatch.setattr(
        runner, "train_manifest", lambda *args, **kwargs: calls.append("train")
    )
    monkeypatch.setattr(
        runner,
        "evaluate_manifest",
        lambda *args: calls.append("eval") or {"completed_runs": 0, "planned_runs": 0},
    )
    assert runner.main(["--output-dir", str(tmp_path)]) == 0
    assert calls == ["plan", "train", "eval"]


def test_generated_reports_excluded_from_tracked_fingerprint(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    reports = tmp_path / "docs/stage_A_results"
    reports.mkdir(parents=True)
    file = reports / "report.md"
    file.write_text("first")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "fixture",
        ],
        check=True,
        capture_output=True,
    )
    before = runner.source_fingerprint(tmp_path)
    file.write_text("updated")
    assert runner.source_fingerprint(tmp_path) == before
    (reports / "extra.json").write_text(json.dumps({}))
    assert runner.source_fingerprint(tmp_path) == before


def test_sequential_aligned_a4_metrics_and_reporting(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    run_dir = runs / "a4-seq-aligned" / "attempt-0001"
    run_dir.mkdir(parents=True)
    cfg = tmp_path / "a4_config.yaml"
    cfg.write_text(yaml.safe_dump({"training": {"seed": 0}}), encoding="utf-8")

    # Emit the exact results.json and metrics.jsonl schema written by a4/training.py
    results = {
        "stage": "A4",
        "mode": "sequential_aligned",
        "seed": 0,
        "task_order": ["task_1", "task_2"],
        "validation_scope": "fixed_held_out_groups",
        "updates": 12,
        "initial": {
            "group_1": {"loss": 4.0, "ppl": math.exp(4.0)},
            "group_2": {"loss": 4.2, "ppl": math.exp(4.2)},
        },
        "after_task": [
            {
                "group_1": {"loss": 3.0, "ppl": math.exp(3.0), "tokens": 64},
                "group_2": {"loss": 3.8, "ppl": math.exp(3.8), "tokens": 64},
            },
            {
                "group_1": {"loss": 3.2, "ppl": math.exp(3.2), "tokens": 64},
                "group_2": {"loss": 2.6, "ppl": math.exp(2.6), "tokens": 64},
            },
        ],
        "test": {
            "group_1": {"loss": 3.3, "ppl": math.exp(3.3)},
            "group_2": {"loss": 2.7, "ppl": math.exp(2.7)},
        },
        "loss_matrix": [[3.0, 3.8], [3.2, 2.6]],
        "perplexity_matrix": [
            [math.exp(3.0), math.exp(3.8)],
            [math.exp(3.2), math.exp(2.6)],
        ],
        "mean_seen_loss": [3.0, 2.9],
        "mean_forgetting": [None, 0.2],
        "backward_transfer_ce": -0.2,
        "task_metrics": {
            "task_1": {
                "updates": 6,
                "examples_processed": 48,
                "optimizer_reset": False,
                "mean_per_update": {
                    "task": 3.1,
                    "key": 0.42,
                    "value": 0.18,
                    "total": 3.7,
                    "gradient_norm": 1.2,
                },
            },
            "task_2": {
                "updates": 6,
                "examples_processed": 48,
                "optimizer_reset": True,
                "mean_per_update": {
                    "task": 2.7,
                    "key": 0.24,
                    "value": 0.12,
                    "total": 3.06,
                    "gradient_norm": 0.8,
                },
            },
        },
        "frozen": {"params_unchanged": True},
    }
    _write_json(run_dir / "results.json", results)
    _write_json(
        run_dir / "meta.json",
        {"stage": "A4", "task_order": ["task_1", "task_2"]},
    )
    events = [
        {
            "event": "train",
            "domain": "task_1",
            "step": 2,
            "gradient_norm": 1.5,
            "W_sym_grad_norm": 0.9,
            "b_sym_grad_norm": 0.2,
            "U_out_grad_norm": 0.6,
            "V_pred_grad_norm": 0.4,
        },
        {
            "event": "train",
            "domain": "task_2",
            "step": 4,
            "gradient_norm": 0.5,
            "W_sym_grad_norm": 0.3,
            "b_sym_grad_norm": 0.1,
            "U_out_grad_norm": 0.2,
            "V_pred_grad_norm": 0.2,
        },
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(item) for item in events) + "\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "evaluation" / "retrieval" / "result.json",
        {
            "contract_version": "a4-retrieval-evaluation-v1",
            "reports": [
                {
                    "layers": [
                        {
                            "scores": [
                                {
                                    "top_k": k,
                                    "positive_only": {
                                        "macro_precision": 0.7,
                                        "macro_recall": 0.6,
                                        "micro_precision": 0.75,
                                        "micro_recall": 0.65,
                                        "hit_rate": 0.9,
                                        "mean_reciprocal_rank": 0.85,
                                    },
                                }
                                for k in (1, 4, 8, 16)
                            ]
                        }
                    ]
                }
            ],
        },
    )
    _write_json(
        run_dir / "evaluation" / "latency" / "result.json",
        {
            "contract_version": "a4-latency-v1",
            "reports": [
                {
                    "step_mean_ms": 12.0,
                    "cpu_index_mean_ms": 2.5,
                    "communication_mean_ms": 1.1,
                    "full_round_trip_p95_ms": 15.0,
                    "communication_p95_ms": 1.8,
                    "cuda_transfers": {"transfer_only_mean_ms": 0.4},
                }
            ],
        },
    )
    _write_json(
        runs / "manifest.json",
        {
            "schema": 1,
            "runtime_source": "stories",
            "runs": [
                {
                    "run_id": "a4-seq-aligned",
                    "planned_run_id": "a4-seq-aligned",
                    "method": "a4",
                    "seed": 0,
                    "rank": 16,
                    "protocol": "sequential",
                    "a4_data_mode": "sequential-aligned",
                    "a4_arm": "full",
                    "config": str(cfg),
                    "materialized_config": str(cfg),
                    "run_dir": str(run_dir),
                    "results": str(run_dir / "results.json"),
                    "run_wall_time_s": 42.5,
                    "status": "complete",
                },
                {
                    "run_id": "a4-seq-aborted",
                    "planned_run_id": "a4-seq-aborted",
                    "method": "a4",
                    "seed": 1,
                    "rank": 16,
                    "protocol": "sequential",
                    "a4_data_mode": "sequential-aligned",
                    "a4_arm": "full",
                    "config": str(cfg),
                    "status": "failed",
                    "results": "",
                },
            ],
        },
    )

    evaluation = evaluate_manifest(runs)
    assert evaluation["completed_runs"] == 1
    assert evaluation["failed_runs"] == 1
    assert evaluation["failed_runs_by_method"] == {"a4": 1}
    rec = evaluation["records"][0]
    assert rec["protocol"] == "sequential"
    assert rec["a4_mode"] == "sequential_aligned"
    assert rec["a4_data_mode"] == "sequential-aligned"
    assert rec["mean_seen_loss"] == pytest.approx(2.9)
    assert rec["mean_forgetting"] == pytest.approx(0.2)
    assert rec["run_wall_time_s"] == pytest.approx(42.5)
    assert rec["nonfinite_updates"] == 0

    report_path = report_manifest(runs, report_dir=reports)
    general_md = report_path.read_text(encoding="utf-8")
    assert "Failed runs in manifest: 1" in general_md
    assert "A4 sequential-aligned full r16" in general_md
    ext_lines = general_md.splitlines()
    ext_header = next(
        i
        for i, line in enumerate(ext_lines)
        if line.startswith("| Method | Validation loss")
    )
    ext_cols = [c.strip() for c in ext_lines[ext_header].strip("|").split("|")]
    ext_a4_row = next(
        line
        for line in ext_lines[ext_header + 2 :]
        if line.startswith("| A4 sequential-aligned full r16 |")
    )
    ext_vals = [c.strip() for c in ext_a4_row.strip("|").split("|")]
    assert (
        dict(zip(ext_cols, ext_vals, strict=True))["Backward transfer (CE)"]
        == "-0.2 (n=1)"
    )

    a4_md = (reports / "stage_A" / "A4" / "a4_result_and_visualization.md").read_text(
        encoding="utf-8"
    )
    assert "Mean seen loss is 2.9." in a4_md
    assert "Backward transfer in CE is -0.2." in a4_md
    assert "1 failed A4 runs" in a4_md
    assert "| Key loss (task_1) | 0.42 (n=1) |" in a4_md
    assert "| Value loss (task_2) | 0.12 (n=1) |" in a4_md
    assert "| Key loss (mean) | 0.33 (n=1) |" in a4_md
    assert "| Value loss (mean) | 0.15 (n=1) |" in a4_md
    assert "| Gradient norm mean | 1 (n=1) |" in a4_md
    assert "| Gradient norm max | 1.5 (n=1) |" in a4_md
    assert "| W_sym_grad_norm mean | 0.6 (n=1) |" in a4_md
    assert "| V_pred_grad_norm max | 0.4 (n=1) |" in a4_md
    assert "| Retrieval hit rate @8 | 0.9 (n=1) |" in a4_md
    assert "| Retrieval MRR @8 | 0.85 (n=1) |" in a4_md
    assert (
        "| Run wall time (s; includes evaluation and checkpointing) | 42.5 (n=1) |"
        in a4_md
    )
    assert "| Training step mean (ms) | N/A (" in a4_md
    assert (
        "| Non-finite updates (completed run; trainer aborts on first non-finite) | 0 |"
        in a4_md
    )


def test_runtime_sequential_a4_reports_explicit_na_reasons(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    run_dir = runs / "a4-runtime" / "attempt-0001"
    run_dir.mkdir(parents=True)
    cfg = tmp_path / "a4_runtime_cfg.yaml"
    cfg.write_text(yaml.safe_dump({"training": {"seed": 0}}), encoding="utf-8")
    _write_json(
        run_dir / "results.json",
        {
            "stage": "A4",
            "mode": "runtime_sequential",
            "seed": 0,
            "task_order": ["stories_1"],
            "validation_scope": "shared",
            "updates": 4,
            "initial": {"shared_validation": {"loss": 3.0, "ppl": math.exp(3.0)}},
            "after_task": [
                {"shared_validation": {"loss": 2.8, "ppl": math.exp(2.8), "tokens": 64}}
            ],
            "test": {"rocstories": {"loss": 2.9, "ppl": math.exp(2.9)}},
        },
    )
    _write_json(
        run_dir / "meta.json",
        {"stage": "A4", "runtime_data": {"task_order": ["stories_1"]}},
    )
    _write_json(
        runs / "manifest.json",
        {
            "schema": 1,
            "runtime_source": "stories",
            "runs": [
                {
                    "run_id": "a4-runtime",
                    "planned_run_id": "a4-runtime",
                    "method": "a4",
                    "seed": 0,
                    "rank": 16,
                    "protocol": "sequential",
                    "a4_data_mode": "runtime",
                    "a4_arm": "ce_only",
                    "config": str(cfg),
                    "materialized_config": str(cfg),
                    "run_dir": str(run_dir),
                    "results": str(run_dir / "results.json"),
                    "status": "complete",
                }
            ],
        },
    )

    evaluate_manifest(runs)
    report_path = report_manifest(runs, report_dir=reports)
    general_md = report_path.read_text(encoding="utf-8")
    for missing_label in (
        "Step mean (ms):",
        "CPU index mean (ms):",
        "GPU↔CPU copy mean (ms):",
        "Mean seen loss:",
        "Key loss:",
        "Value loss:",
    ):
        assert missing_label in general_md

    a4_md = (reports / "stage_A" / "A4" / "a4_result_and_visualization.md").read_text(
        encoding="utf-8"
    )
    assert "Mean seen loss is N/A (" in a4_md
    assert "| Key loss (mean) | N/A (" in a4_md
    assert "| Value loss (mean) | N/A (" in a4_md


def test_sequential_aligned_a4_train_manifest_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        runner, "source_fingerprint", lambda _root: {"source_sha256": "src"}
    )
    a4_inputs: dict[str, Any] = {
        "a4_data_mode": "sequential-aligned",
        "a4_arms": ["full"],
        "a4_retrieval_backend": "tcp",
    }
    for field in (
        *runner.A4_BANK_FIELDS,
        *runner.A4_ALIGNED_FIELDS,
        "a4_task_eval_sources",
    ):
        path = tmp_path / field
        path.write_text(field, encoding="utf-8")
        a4_inputs[field] = str(path)

    a3_dir = tmp_path / "a3_run" / "attempt-0001"
    (a3_dir / "checkpoints").mkdir(parents=True)
    a3_ckpt = a3_dir / "checkpoints" / "a3hybrid_final.npz"
    a3_ckpt.write_bytes(b"a3-ckpt")
    a3_cfg = a3_dir / "config.yaml"
    a3_cfg.write_text(yaml.safe_dump({"training": {"seed": 0}}), encoding="utf-8")

    output = tmp_path / "bench"
    manifest = make_manifest(
        output,
        seeds=[0],
        methods=["a4"],
        k_values=[1],
        rank_values=[16],
        epochs=2,
        a4_inputs=a4_inputs,
    )
    planned = manifest["runs"][0]
    assert planned["protocol"] == "sequential"
    assert planned["a4_data_mode"] == "sequential-aligned"
    assert planned["a4_arm"] == "full"
    assert (
        Path(planned["a4_task_eval_sources"])
        == Path(a4_inputs["a4_task_eval_sources"]).resolve()
    )

    pair = {
        "run_id": "a3-seed0",
        "checkpoint": str(a3_ckpt),
        "task_order": ["t1", "t2"],
    }
    monkeypatch.setattr(runner, "_resolve_a4_warm_start", lambda _m, _r: pair)

    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(command)
        assert command[command.index("--data-mode") + 1] == "sequential-aligned"
        assert (
            Path(command[command.index("--task-eval-sources") + 1])
            == Path(a4_inputs["a4_task_eval_sources"]).resolve()
        )
        folder = (
            Path(command[command.index("--output-dir") + 1])
            / command[command.index("--run-name") + 1]
        )
        config_path = Path(command[command.index("--config") + 1])
        (folder / "checkpoints").mkdir(parents=True)
        (folder / "checkpoints" / "a4-final.npz").touch()
        (folder / "config.yaml").write_bytes(config_path.read_bytes())
        _write_json(
            folder / "meta.json",
            {
                "stage": "A4",
                "seed": 0,
                "rank": 16,
                "a3_pairing": pair,
                "runtime_data": None,
                "task_order": ["t1", "t2"],
                "warm_start_sha256": sha256_file(a3_ckpt),
                "residual_config_sha256": sha256_file(a3_cfg),
            },
        )
        _write_json(
            folder / "results.json",
            {
                "stage": "A4",
                "mode": "sequential_aligned",
                "seed": 0,
                "a3_pairing": pair,
                "task_order": ["t1", "t2"],
                "checkpoints": ["checkpoints/a4-final.npz"],
                "validation_scope": "fixed_held_out_groups",
                "task_epochs": {"t1": 2, "t2": 2},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    runner.train_manifest(output)
    assert len(calls) == 1
    completed = runner._read_json(output / "manifest.json")["runs"][0]
    assert completed["status"] == "complete"
    assert completed["task_order"] == ["t1", "t2"]
    assert completed["run_wall_time_s"] >= 0.0

    # Resume should reuse the verified completed attempt without re-running subprocess.
    runner.train_manifest(output)
    assert len(calls) == 1


def test_summary_outputs_mean_step_time_and_training_step_mean_ms(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    _write_json(runs / "manifest.json", {"runtime_source": "stories"})
    _write_json(
        runs / "evaluation.json",
        {
            "records": [
                {
                    "run_id": "a1-seed0",
                    "method": "a1",
                    "seed": 0,
                    "rank": 16,
                    "k": None,
                    "mean_step_time": 0.45,
                    "run_wall_time_s": 12.0,
                    "deployed_evaluation": {"domains": {}},
                },
                {
                    "run_id": "a4-aligned",
                    "method": "a4",
                    "seed": 0,
                    "rank": 16,
                    "k": None,
                    "protocol": "a4",
                    "a4_mode": "standalone_aligned",
                    "a4_data_mode": "aligned",
                    "a4_arm": "full",
                    "mean_step_time": 14.25,
                    "run_wall_time_s": 30.0,
                    "nonfinite_updates": 0,
                    "deployed_evaluation": {
                        "domains": {},
                        "a4": {
                            "training_step_mean_ms": 14.25,
                            "symbolic": {},
                            "symbolic_detail": {},
                            "detail_reasons": {},
                        },
                    },
                },
            ]
        },
    )
    report_path = report_manifest(runs, report_dir=reports)
    report_md = report_path.read_text(encoding="utf-8")
    assert "## Training step time" in report_md
    assert (
        "| a1-seed0 | A1 | 0 | 16 | None | 0.45 (n=1) | s | 12 (n=1) | None |"
        in report_md
    )
    assert (
        "| a4-aligned | A4 | 0 | 16 | None | 14.25 (n=1) | ms | 30 (n=1) | None |"
        in report_md
    )

    a4_md = (reports / "stage_A" / "A4" / "a4_result_and_visualization.md").read_text(
        encoding="utf-8"
    )
    assert "| Training step mean (ms) | 14.25 (n=1) |" in a4_md

    metrics_payload = runner._read_json(reports / "metrics.json")
    assert metrics_payload["runs"][0]["mean_step_time"] == pytest.approx(0.45)
    assert metrics_payload["runs"][1]["mean_step_time"] == pytest.approx(14.25)
    assert metrics_payload["runs"][1]["training_step_mean_ms"] == pytest.approx(14.25)
    assert "Training step mean (ms)" not in metrics_payload["runs"][1]["na_reasons"]


def test_backward_transfer_computed_globally_from_loss_matrix(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    records = []
    # A1-A3 sequential runs emit raw["loss"] matrices in results.json without backward_transfer_ce.
    expected_bwt = {
        "a1": -0.2,
        "a2": 0.1,
        "a3": 0.35,
    }
    for method, bwt in expected_bwt.items():
        run_dir = runs / f"{method}-seq" / "attempt-0001"
        run_dir.mkdir(parents=True)
        cfg = tmp_path / f"{method}_cfg.yaml"
        cfg.write_text(yaml.safe_dump({"training": {"seed": 0}}), encoding="utf-8")
        # 2x2 L[t, j]: diagonal[:-1] - L[-1, :-1] == L[0, 0] - L[1, 0] == bwt
        l00 = 3.0
        l10 = l00 - bwt
        res_path = run_dir / "results.json"
        _write_json(
            res_path,
            {
                "domains": ["task_1", "task_2"],
                "loss": [[l00, 3.8], [l10, 2.5]],
                "ppl": [[math.exp(l00), math.exp(3.8)], [math.exp(l10), math.exp(2.5)]],
                "base_loss": [4.0, 4.0],
                "mean_forgetting": [None, max(0.0, -bwt)],
                "test": {
                    "task_1": {"loss": l10, "base_loss": 4.0},
                    "task_2": {"loss": 2.5, "base_loss": 4.0},
                },
            },
        )
        _write_json(
            run_dir / "meta.json",
            {"runtime_data": {"task_order": ["task_1", "task_2"]}},
        )
        records.append(
            runner._result_record(
                runner._read_json(res_path),
                {
                    "run_id": f"{method}-seq",
                    "method": method,
                    "seed": 0,
                    "rank": 16,
                    "k": 4 if method == "a3" else None,
                    "protocol": "sequential",
                    "runtime_source": "separate",
                    "runtime_data_sha256": "shared",
                    "task_order": ["task_1", "task_2"],
                    "heldout_tasks": [],
                    "config": str(cfg),
                    "materialized_config": str(cfg),
                    "run_dir": str(run_dir),
                    "results": str(res_path),
                    "status": "complete",
                },
            )
        )
    # Sequential A4 run with 3x3 loss_matrix only (no precomputed backward_transfer_ce)
    a4_dir = runs / "a4-seq" / "attempt-0001"
    a4_dir.mkdir(parents=True)
    a4_cfg = tmp_path / "a4_cfg.yaml"
    a4_cfg.write_text(yaml.safe_dump({"training": {"seed": 0}}), encoding="utf-8")
    a4_res_path = a4_dir / "results.json"
    _write_json(
        a4_res_path,
        {
            "stage": "A4",
            "mode": "sequential_aligned",
            "seed": 0,
            "task_order": ["task_1", "task_2", "task_3"],
            "validation_scope": "fixed_held_out_groups",
            "initial": {},
            "after_task": [
                {
                    "task_1": {"loss": 3.0, "ppl": math.exp(3.0)},
                    "task_2": {"loss": 3.4, "ppl": math.exp(3.4)},
                    "task_3": {"loss": 3.8, "ppl": math.exp(3.8)},
                },
                {
                    "task_1": {"loss": 2.9, "ppl": math.exp(2.9)},
                    "task_2": {"loss": 2.8, "ppl": math.exp(2.8)},
                    "task_3": {"loss": 3.7, "ppl": math.exp(3.7)},
                },
                {
                    "task_1": {"loss": 2.7, "ppl": math.exp(2.7)},
                    "task_2": {"loss": 3.0, "ppl": math.exp(3.0)},
                    "task_3": {"loss": 2.5, "ppl": math.exp(2.5)},
                },
            ],
            # mean([3.0 - 2.7, 2.8 - 3.0]) = mean([0.3, -0.2]) = 0.05
            "loss_matrix": [[3.0, 3.4, 3.8], [2.9, 2.8, 3.7], [2.7, 3.0, 2.5]],
            "mean_forgetting": [None, 0.0, 0.1],
            "test": {"task_1": {"loss": 2.8, "ppl": math.exp(2.8)}},
        },
    )
    records.append(
        runner._result_record(
            runner._read_json(a4_res_path),
            {
                "run_id": "a4-seq",
                "method": "a4",
                "seed": 0,
                "rank": 16,
                "protocol": "sequential",
                "a4_data_mode": "sequential-aligned",
                "a4_arm": "full",
                "config": str(a4_cfg),
                "materialized_config": str(a4_cfg),
                "run_dir": str(a4_dir),
                "results": str(a4_res_path),
                "status": "complete",
            },
        )
    )
    for rec in records:
        rec["deployed_evaluation"] = {"domains": {}, "a4": {}}
        if rec["method"] != "a4":
            rec["runtime_data_sha256"] = "shared"

    # Joint / shared-validation records must stay N/A even if a loss_matrix exists.
    joint_rec = {
        "run_id": "a1-joint",
        "method": "a1",
        "seed": 0,
        "rank": 16,
        "protocol": "joint",
        "loss_matrix": [[3.0, 3.5], [2.8, 2.6]],
    }
    assert metric_values_for_record(joint_rec, "backward_transfer", 16) == []
    assert "Joint protocol" in measurement_reason(joint_rec, "backward_transfer")

    _write_json(runs / "manifest.json", {"runtime_source": "separate"})
    _write_json(runs / "evaluation.json", {"records": records})
    general_md = report_manifest(runs, report_rank=16, report_dir=reports).read_text(
        encoding="utf-8"
    )
    lines = general_md.splitlines()
    header = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("| Method | Validation loss")
    )
    cols = [c.strip() for c in lines[header].strip("|").split("|")]
    by_method = {}
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        row_map = dict(zip(cols, cells, strict=True))
        by_method[row_map["Method"]] = row_map["Backward transfer (CE)"]

    assert by_method["A1"] == "-0.2 (n=1)"
    assert by_method["A2"] == "0.1 (n=1)"
    assert by_method["A3"] == "0.35 (n=1)"
    assert by_method["A4 sequential-aligned full r16"] == "0.05 (n=1)"

    metrics_payload = runner._read_json(reports / "metrics.json")
    assert "backward_transfer" in metrics_payload["metrics"]
    for row, expected in zip(
        metrics_payload["runs"], (-0.2, 0.1, 0.35, 0.05), strict=True
    ):
        assert row["backward_transfer_ce"] == pytest.approx(expected)
        assert row["metrics"]["backward_transfer"]["values"][0] == pytest.approx(
            expected
        )


def test_backward_transfer_incomplete_matrix_returns_na_with_reason(
    tmp_path: Path,
) -> None:
    complete = [[3.0, 3.4, 3.8], [2.9, 2.8, 3.7], [2.7, 3.0, 2.5]]
    assert runner._backward_transfer_from_loss_matrix(
        complete, protocol="sequential"
    ) == pytest.approx(0.05)

    # Unrequired upper-triangle / final-diagonal cells do not invalidate BWT.
    unrequired_nan = [[3.0, math.nan, None], [2.9, 2.8, math.nan], [2.7, 3.0, math.nan]]
    assert runner._backward_transfer_from_loss_matrix(
        unrequired_nan, protocol="sequential"
    ) == pytest.approx(0.05)

    # Non-finite or None in required diagonal or final-row cells must return None.
    nan_diag = [[3.0, 3.4, 3.8], [2.9, math.nan, 3.7], [2.7, 3.0, 2.5]]
    nan_last = [[3.0, 3.4, 3.8], [2.9, 2.8, 3.7], [math.nan, 3.0, 2.5]]
    none_last = [[3.0, 3.4, 3.8], [2.9, 2.8, 3.7], [2.7, None, 2.5]]
    for bad in (nan_diag, nan_last, none_last):
        assert (
            runner._backward_transfer_from_loss_matrix(bad, protocol="sequential")
            is None
        )

    # Caller with non-finite backward_transfer_ce falls back to incomplete matrix -> N/A + reason.
    record = runner._result_record(
        {
            "domains": ["t_alpha", "t_beta", "t_gamma"],
            "loss": nan_last,
            "ppl": [[math.exp(3.0)] * 3] * 3,
            "base_loss": [4.0, 4.0, 4.0],
            "backward_transfer_ce": float("nan"),
        },
        {
            "run_id": "a1-incomplete",
            "method": "a1",
            "seed": 0,
            "rank": 16,
            "protocol": "sequential",
            "task_order": ["t_alpha", "t_beta", "t_gamma"],
            "heldout_tasks": [],
        },
    )
    record["deployed_evaluation"] = {"domains": {}}
    assert record["backward_transfer_ce"] is None
    assert metric_values_for_record(record, "backward_transfer", 16) == []
    assert (
        measurement_reason(record, "backward_transfer")
        == "loss matrix incomplete: missing evaluation for task t_alpha"
    )

    # Also verify non-finite core value directly on a raw record dict with incomplete matrix.
    raw_nan_record = {
        **record,
        "backward_transfer_ce": float("nan"),
    }
    assert metric_values_for_record(raw_nan_record, "backward_transfer", 16) == []
    assert (
        measurement_reason(raw_nan_record, "backward_transfer")
        == "loss matrix incomplete: missing evaluation for task t_alpha"
    )

    runs = tmp_path / "runs"
    reports = tmp_path / "reports"
    _write_json(runs / "manifest.json", {"runtime_source": "separate"})
    _write_json(runs / "evaluation.json", {"records": [record]})
    report_md = report_manifest(runs, report_rank=16, report_dir=reports).read_text(
        encoding="utf-8"
    )
    assert (
        "Backward transfer (CE): loss matrix incomplete: missing evaluation for task t_alpha"
        in report_md
    )


def test_a4_materialize_keeps_original_config_and_a1_a3_unchanged(
    tmp_path: Path,
) -> None:
    from stages.stage_A.a4.config import load_config as load_a4_config

    bank: dict[str, Any] = {
        "a4_data_mode": "runtime",
        "a4_retrieval_backend": "tcp",
    }
    for field in runner.A4_BANK_FIELDS:
        path = tmp_path / field
        path.write_text("bank", encoding="utf-8")
        bank[field] = str(path)

    a4_spec = expand_specs(
        tmp_path,
        seeds=[0],
        methods=["a4"],
        k_values=[1],
        rank_values=[16],
        a4_inputs=bank,
    )[0]
    materialized = runner._materialize(a4_spec, tmp_path / "out", epochs=None)
    raw = yaml.safe_load(materialized.read_text(encoding="utf-8"))
    assert set(raw) == {"residual_config", "training", "objective", "retrieval"}
    assert set(raw["training"]) == {"learning_rate"}
    loaded = load_a4_config(materialized)
    assert loaded.training.learning_rate == pytest.approx(
        raw["training"]["learning_rate"]
    )

    # A1-A3 materialization still matches the shared _load_stage_config path byte-for-byte.
    for method in ("a1", "a2", "a3"):
        spec = expand_specs(
            tmp_path,
            seeds=[2],
            methods=[method],
            k_values=[4],
            rank_values=[8],
        )[0]
        actual_bytes = runner._materialize(
            spec, tmp_path / f"actual_{method}", epochs=3
        ).read_bytes()
        expected = runner._load_stage_config(Path(spec.config))
        runner._set_seed(expected, spec.method, spec.seed)
        runner._set_rank(expected, spec.rank)
        runner._set_epochs(expected, 3)
        runner._set_protocol(expected, spec.protocol)
        runner._set_method_variant(expected, spec)
        expected_bytes = yaml.safe_dump(expected, sort_keys=False).encode("utf-8")
        assert actual_bytes == expected_bytes


def test_sequential_aligned_overall_ce_ppl_uses_shared_validation(
    tmp_path: Path,
) -> None:
    # 4-key validation dict: shared_validation + 3 held-out groups with distinct losses.
    final_eval = {
        "shared_validation": {"loss": 2.1, "ppl": 8.5, "tokens": 100},
        "group_1": {"loss": 3.0, "ppl": math.exp(3.0), "tokens": 40},
        "group_2": {"loss": 3.4, "ppl": math.exp(3.4), "tokens": 40},
        "group_3": {"loss": 3.8, "ppl": math.exp(3.8), "tokens": 40},
    }
    raw_with_shared = {
        "stage": "A4",
        "mode": "sequential_aligned",
        "seed": 0,
        "task_order": ["task_1", "task_2", "task_3"],
        "validation_scope": "fixed_held_out_groups",
        "after_task": [final_eval],
        "loss_matrix": [[2.9, 3.3, 3.9], [3.1, 3.0, 3.8], [3.0, 3.4, 3.8]],
        "mean_forgetting": [None, 0.2, 0.25],
        "mean_seen_loss": [2.9, 3.05, 3.4],
        "backward_transfer_ce": -0.25,
        "test": {"shared_test": {"loss": 2.35, "ppl": math.exp(2.35)}},
    }
    run_meta = {
        "run_id": "a4-seq-shared",
        "method": "a4",
        "seed": 0,
        "rank": 16,
        "a4_data_mode": "sequential-aligned",
        "a4_arm": "full",
    }
    rec = runner._result_record(raw_with_shared, run_meta)
    rec["deployed_evaluation"] = {"domains": {}, "a4": {}}
    # Must match shared_validation directly (neither mean of 4 nor mean of 3 groups).
    assert rec["final_mean_loss"] == pytest.approx(2.1)
    assert rec["final_mean_ppl"] == pytest.approx(8.5)
    assert rec["domains"] == ["shared_validation", "group_1", "group_2", "group_3"]
    assert rec["after_task"] == [final_eval]
    assert rec["loss_matrix"] == raw_with_shared["loss_matrix"]
    assert rec["mean_forgetting"] == pytest.approx(0.25)
    assert rec["mean_seen_loss"] == pytest.approx(3.4)
    assert rec["backward_transfer_ce"] == pytest.approx(-0.25)
    assert rec["final_test_mean_loss"] == pytest.approx(2.35)
    assert rec["final_test_mean_ppl"] == pytest.approx(math.exp(2.35))

    # If shared_validation omits ppl, fall back to exp(shared_validation.loss).
    raw_no_ppl = {
        **raw_with_shared,
        "after_task": [
            {**final_eval, "shared_validation": {"loss": 2.1, "tokens": 100}}
        ],
    }
    rec_no_ppl = runner._result_record(raw_no_ppl, run_meta)
    assert rec_no_ppl["final_mean_loss"] == pytest.approx(2.1)
    assert rec_no_ppl["final_mean_ppl"] == pytest.approx(math.exp(2.1))

    # Non-finite shared_validation loss yields N/A (must not fall back to group mean).
    raw_nan_shared = {
        **raw_with_shared,
        "after_task": [
            {
                **final_eval,
                "shared_validation": {"loss": float("nan"), "ppl": float("nan")},
            }
        ],
    }
    rec_nan = runner._result_record(raw_nan_shared, run_meta)
    rec_nan["deployed_evaluation"] = {"domains": {}, "a4": {}}
    assert rec_nan["final_mean_loss"] is None
    assert rec_nan["final_mean_ppl"] is None
    assert metric_values_for_record(rec_nan, "validation_loss", 16) == []
    assert metric_values_for_record(rec_nan, "perplexity", 16) == []

    # Without shared_validation (e.g. runtime_sequential or group-only eval), keep averaging.
    raw_no_shared = {
        **raw_with_shared,
        "mode": "runtime_sequential",
        "after_task": [
            {
                "group_1": {"loss": 3.0, "ppl": math.exp(3.0)},
                "group_2": {"loss": 3.4, "ppl": math.exp(3.4)},
                "group_3": {"loss": 3.8, "ppl": math.exp(3.8)},
            }
        ],
    }
    rec_no_shared = runner._result_record(
        raw_no_shared, {**run_meta, "a4_data_mode": "runtime"}
    )
    assert rec_no_shared["final_mean_loss"] == pytest.approx(3.4)
    assert rec_no_shared["final_mean_ppl"] == pytest.approx(math.exp(3.4))
