"""Plan, train and evaluate Stage A benchmarks. Run with python -m benchmark.benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
import yaml

GENERATED_REPORT_PREFIX = "docs/stage_A_results/"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def source_fingerprint(root: Path) -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    commit = git("rev-parse", "HEAD")
    diff = git(
        "diff", "--binary", "HEAD", "--", ".", ":(exclude)docs/stage_A_results/**"
    )
    untracked = git("ls-files", "--others", "--exclude-standard")
    untracked_paths = (
        []
        if not untracked
        else sorted(
            path
            for path in untracked.splitlines()
            if path != GENERATED_REPORT_PREFIX.rstrip("/")
            and not path.startswith(GENERATED_REPORT_PREFIX)
        )
    )
    untracked_source_hashes = {
        relative: sha256_file(root / relative)
        for relative in untracked_paths
        if Path(relative).suffix.lower() in {".py", ".yaml", ".yml", ".toml"}
        and (root / relative).is_file()
    }
    payload = {
        "git_commit": commit,
        "tracked_diff_sha256": (
            None if diff is None else sha256_bytes(diff.encode("utf-8"))
        ),
        "untracked_paths": untracked_paths,
        "untracked_source_hashes": untracked_source_hashes,
    }
    payload["source_sha256"] = fingerprint(payload)
    return payload


def effective_condition(
    *,
    method: str,
    seed: int,
    rank: int,
    k: int | None,
    protocol: str,
    task_order: list[str] | tuple[str, ...],
    heldout_tasks: list[str] | tuple[str, ...],
    a2_arm: str | None,
    stage_config_sha256: str,
    runtime_config_sha256: str,
    runtime_source: str | None,
    epochs: int | None,
    source_sha256: str,
    a4_condition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    condition = {
        "schema": "nsllm.condition/v2",
        "method": method,
        "seed": int(seed),
        "rank": int(rank),
        "training_k": k,
        "deployment_k": 0 if method == "a3" else None,
        "protocol": protocol,
        "task_order": list(task_order),
        "heldout_tasks": sorted(heldout_tasks),
        "a2_arm": a2_arm,
        "stage_config_sha256": stage_config_sha256,
        "runtime_config_sha256": runtime_config_sha256,
        "runtime_source": runtime_source,
        "epochs": epochs,
        "source_sha256": source_sha256,
    }
    if a4_condition is not None:
        condition.update(a4_condition)
    condition["condition_sha256"] = fingerprint(condition)
    return condition


def next_attempt_name(condition_dir: Path) -> str:
    condition_dir.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while True:
        name = f"attempt-{attempt:04d}"
        if (condition_dir / name).exists():
            attempt += 1
            continue
        claim = condition_dir / f"{name}.claim"
        try:
            claim.open("x", encoding="utf-8").close()
        except FileExistsError:
            attempt += 1
            continue
        return name


def finalize_attempt(run_dir: Path, spec: dict[str, Any]) -> None:
    """Write immutable run identity, hash every artifact, and mark completion."""
    (run_dir / "spec.json").write_text(
        json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    ignored = {"artifacts.json", "COMPLETE", "FAILED"}
    artifacts = {}
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir).as_posix()
        if path.is_file() and relative not in ignored:
            artifacts[relative] = {
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    (run_dir / "artifacts.json").write_text(
        json.dumps(
            {"version": 1, "artifacts": artifacts},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "COMPLETE").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "artifact_index": "artifacts.json",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def validate_complete_attempt(
    run_dir: Path,
    *,
    condition_sha256: str,
    config_sha256: str,
) -> tuple[bool, str | None]:
    required = (
        run_dir / "COMPLETE",
        run_dir / "results.json",
        run_dir / "config.yaml",
        run_dir / "spec.json",
        run_dir / "artifacts.json",
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        return False, f"missing artifacts: {missing}"
    try:
        spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
        marker = json.loads((run_dir / "COMPLETE").read_text(encoding="utf-8"))
        index = json.loads((run_dir / "artifacts.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as error:
        return False, f"invalid completion metadata: {error}"
    if spec.get("condition_sha256") != condition_sha256:
        return False, "condition fingerprint mismatch"
    if spec.get("config_sha256") != config_sha256:
        return False, "effective config fingerprint mismatch"
    materialized_config = run_dir / "provenance" / "materialized_stage.yaml"
    if (
        not materialized_config.is_file()
        or sha256_file(materialized_config) != config_sha256
    ):
        return False, "materialized stage config artifact mismatch"
    runtime_config = run_dir / "provenance" / "materialized_runtime.yaml"
    expected_runtime = spec.get("runtime_config_sha256")
    if (
        not runtime_config.is_file()
        or not isinstance(expected_runtime, str)
        or sha256_file(runtime_config) != expected_runtime
    ):
        return False, "materialized runtime config artifact mismatch"
    if marker.get("status") != "COMPLETE":
        return False, "completion marker is not successful"
    artifacts = index.get("artifacts")
    if not isinstance(artifacts, dict):
        return False, "artifact index is invalid"
    actual_paths = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
        and path.relative_to(run_dir).as_posix()
        not in {"artifacts.json", "COMPLETE", "FAILED"}
    }
    if actual_paths != set(artifacts):
        return False, "artifact index coverage mismatch"
    for relative, metadata in artifacts.items():
        path = run_dir / relative
        if not path.is_file() or sha256_file(path) != metadata.get("sha256"):
            return False, f"artifact hash mismatch: {relative}"
    return True, None


def _finite_float(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def aggregate_lm_rows(
    rows: Sequence[Mapping[str, float | int]],
) -> dict[str, Any]:
    """Aggregate additive language-model statistics by evaluated token count."""
    if not rows:
        return {"status": "insufficient_data", "tokens": 0}

    tokens = 0
    totals: dict[str, list[float]] = {
        name: [] for name in ("loss_sum", "base_loss_sum", "kl_sum", "correct")
    }
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"LM row {index} must be a mapping")
        missing = {"tokens", *totals} - set(row)
        if missing:
            raise ValueError(f"LM row {index} is missing {sorted(missing)}")

        row_tokens = row["tokens"]
        if isinstance(row_tokens, bool) or not isinstance(row_tokens, Integral):
            raise ValueError(f"LM row {index} tokens must be a nonnegative integer")
        row_tokens = int(row_tokens)
        if row_tokens < 0:
            raise ValueError(f"LM row {index} tokens must be a nonnegative integer")

        values = {
            name: _finite_float(row[name], field=f"LM row {index} {name}")
            for name in totals
        }
        if not 0.0 <= values["correct"] <= row_tokens:
            raise ValueError(f"LM row {index} correct must be between 0 and tokens")

        tokens += row_tokens
        for name, value in values.items():
            totals[name].append(value)

    if tokens == 0:
        return {"status": "insufficient_data", "tokens": 0}

    loss = math.fsum(totals["loss_sum"]) / tokens
    base_loss = math.fsum(totals["base_loss_sum"]) / tokens
    try:
        perplexity = math.exp(loss)
        base_perplexity = math.exp(base_loss)
    except OverflowError as exc:
        raise ValueError("aggregated LM loss is too large to exponentiate") from exc

    return {
        "status": "measured",
        "tokens": tokens,
        "loss": loss,
        "base_loss": base_loss,
        "perplexity": perplexity,
        "base_perplexity": base_perplexity,
        "kl": math.fsum(totals["kl_sum"]) / tokens,
        "token_accuracy": math.fsum(totals["correct"]) / tokens,
    }


def evaluate_long_range(
    config: Mapping[str, Any],
    score_choice: Callable[[str, str], float],
) -> dict[str, Any]:
    """Evaluate inline multiple-choice prompts with an external scoring callback."""
    if not isinstance(config, Mapping):
        raise ValueError("long-range configuration must be a mapping")
    if config.get("schema") != "long-range/v1":
        raise ValueError("long-range probes must use schema 'long-range/v1'")
    if not callable(score_choice):
        raise ValueError("score_choice must be callable")

    items = config.get("items", [])
    if not isinstance(items, list):
        raise ValueError("long-range items must be a list")
    if not items:
        return {"status": "not_configured", "reason": "no long-range probes"}

    required = {
        "id",
        "family",
        "distance",
        "context",
        "question",
        "choices",
        "answer",
    }
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"long-range item {index} must be a mapping")
        missing = required - set(item)
        if missing:
            raise ValueError(f"long-range item is missing {sorted(missing)}")

        text_fields = ("id", "family", "distance", "context", "question")
        for field in text_fields:
            if not isinstance(item[field], str) or not item[field]:
                raise ValueError(
                    f"long-range item {index} {field} must be nonempty text"
                )
        item_id = item["id"]
        if item_id in seen_ids:
            raise ValueError(f"long-range item id {item_id!r} is duplicated")
        seen_ids.add(item_id)

        choices = item["choices"]
        if (
            not isinstance(choices, list)
            or len(choices) < 2
            or any(not isinstance(choice, str) or not choice for choice in choices)
        ):
            raise ValueError(
                f"long-range item {item_id!r} requires at least two text choices"
            )

        answer = item["answer"]
        if isinstance(answer, bool) or not isinstance(answer, Integral):
            raise ValueError(f"long-range item {item_id!r} answer must be an index")
        answer = int(answer)
        if not 0 <= answer < len(choices):
            raise ValueError(f"long-range item {item_id!r} answer is out of range")

        filler = item.get("filler", "")
        if not isinstance(filler, str):
            raise ValueError(f"long-range item {item_id!r} filler must be text")
        repeat = item.get("filler_repeat", 0)
        if isinstance(repeat, bool) or not isinstance(repeat, Integral) or repeat < 0:
            raise ValueError(
                f"long-range item {item_id!r} filler_repeat must be a nonnegative integer"
            )

        prompt = item["context"] + (filler * int(repeat)) + item["question"]
        scores = [
            _finite_float(
                score_choice(prompt, choice),
                field=f"long-range item {item_id!r} score {choice!r}",
            )
            for choice in choices
        ]
        predicted = max(range(len(scores)), key=scores.__getitem__)
        distractors = [score for choice, score in enumerate(scores) if choice != answer]
        rows.append(
            {
                "id": item_id,
                "family": item["family"],
                "distance": item["distance"],
                "answer": answer,
                "predicted": predicted,
                "correct": predicted == answer,
                "margin": scores[answer] - max(distractors),
                "scores": scores,
            }
        )

    by_family: dict[str, dict[str, float]] = {}
    for family in sorted({row["family"] for row in rows}):
        selected = [row for row in rows if row["family"] == family]
        by_family[family] = {
            "accuracy": math.fsum(row["correct"] for row in selected) / len(selected),
            "mean_margin": math.fsum(row["margin"] for row in selected) / len(selected),
        }

    by_distance: dict[str, float] = {}
    for distance in sorted({row["distance"] for row in rows}):
        selected = [row for row in rows if row["distance"] == distance]
        by_distance[distance] = math.fsum(row["correct"] for row in selected) / len(
            selected
        )

    near_far_gap = None
    if "near" in by_distance and "far" in by_distance:
        near_far_gap = by_distance["near"] - by_distance["far"]

    return {
        "status": "measured",
        "accuracy": math.fsum(row["correct"] for row in rows) / len(rows),
        "mean_margin": math.fsum(row["margin"] for row in rows) / len(rows),
        "by_family": by_family,
        "by_distance": by_distance,
        "near_far_gap": near_far_gap,
        "items": rows,
    }


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_CONFIG = ROOT / "configs" / "runtime_datasets.yaml"
BENCHMARK_RUNTIME_SOURCE = None
METHODS = ("a1", "a2", "a3", "a4")
DEFAULT_RANKS = (4, 8, 16)
DEFAULT_CONFIGS = {
    "a1": ROOT / "configs" / "stage_A" / "a1_lora_baseline.yaml",
    "a2": ROOT / "configs" / "stage_A" / "a2_pc_inspired.yaml",
    "a3": ROOT / "configs" / "stage_A" / "a3_hybrid_pc.yaml",
    "a4": ROOT / "configs" / "stage_A" / "a4_symbolic_head.yaml",
}
RUNNERS = {
    "a1": ROOT / "experiments" / "run_stage_a1.py",
    "a2": ROOT / "experiments" / "run_stage_a2.py",
    "a3": ROOT / "experiments" / "run_stage_a3.py",
    "a4": ROOT / "experiments" / "run_stage_a4.py",
}
A4_ARM_OVERRIDES: dict[str, dict[str, float]] = {
    "ce_only": {"key_weight": 0.0, "value_weight": 0.0},
    "key_only": {"key_weight": 1.0, "value_weight": 0.0},
    "value_only": {"key_weight": 0.0, "value_weight": 1.0},
    "full": {},
}
A4_BANK_FIELDS = ("a4_patterns", "a4_embeddings")
A4_ALIGNED_FIELDS = (
    "a4_train_sources",
    "a4_validation_sources",
    "a4_alignment_labels",
    "a4_test_sources",
)
DEFAULT_A4_MORK_URL = "http://127.0.0.1:8000"


def _default_a4_mork_url() -> str:
    return os.environ.get("MORK_SERVER_URL") or DEFAULT_A4_MORK_URL


EXTERNAL_METRIC_SPECS = (
    ("Validation loss", "validation_loss", "lower"),
    ("Perplexity", "perplexity", "lower"),
    ("Held-out test loss", "test_loss", "lower"),
    ("Held-out test perplexity", "test_perplexity", "lower"),
    ("Validation-loss forgetting", "forgetting", "lower"),
    ("Backward transfer (CE)", "backward_transfer", "higher"),
    ("On-domain KL drift", "domain_kl", "lower"),
    ("Token accuracy", "token_accuracy", "higher"),
    ("Calibration ECE", "calibration", "lower"),
    ("Retrieval macro precision @1", "a4_retrieval_macro_precision_at_1", "higher"),
    ("Retrieval macro recall @1", "a4_retrieval_macro_recall_at_1", "higher"),
    ("Retrieval micro precision @1", "a4_retrieval_micro_precision_at_1", "higher"),
    ("Retrieval micro recall @1", "a4_retrieval_micro_recall_at_1", "higher"),
    ("Retrieval macro precision @4", "a4_retrieval_macro_precision_at_4", "higher"),
    ("Retrieval macro recall @4", "a4_retrieval_macro_recall_at_4", "higher"),
    ("Retrieval micro precision @4", "a4_retrieval_micro_precision_at_4", "higher"),
    ("Retrieval micro recall @4", "a4_retrieval_micro_recall_at_4", "higher"),
    ("Retrieval macro precision @8", "a4_retrieval_macro_precision_at_8", "higher"),
    ("Retrieval macro recall @8", "a4_retrieval_macro_recall_at_8", "higher"),
    ("Retrieval micro precision @8", "a4_retrieval_micro_precision_at_8", "higher"),
    ("Retrieval micro recall @8", "a4_retrieval_micro_recall_at_8", "higher"),
    ("Retrieval macro precision @16", "a4_retrieval_macro_precision_at_16", "higher"),
    ("Retrieval macro recall @16", "a4_retrieval_macro_recall_at_16", "higher"),
    ("Retrieval micro precision @16", "a4_retrieval_micro_precision_at_16", "higher"),
    ("Retrieval micro recall @16", "a4_retrieval_micro_recall_at_16", "higher"),
)
INTERNAL_METRIC_SPECS = (
    ("Residual compressibility", "residual_compressibility", "higher"),
    ("Task-gradient conflict", "task_gradient_conflict", "lower"),
    ("Residual direction redundancy", "residual_direction_redundancy", "lower"),
    ("Ablation prediction MAE", "ablation_mae", "lower"),
    ("Ablation rank correlation (Spearman)", "ablation_spearman", "higher"),
    ("Representation fracture", "a4_representation_fracture", "lower"),
    ("Mean off-diagonal overlap", "a4_mean_off_diagonal_overlap", "lower"),
    ("Bank-key mean absolute cosine", "a4_bank_key_mean_absolute_cosine", "lower"),
    ("Query silhouette", "a4_query_silhouette", "higher"),
    (
        "Capacity sensitivity Δ recall @8",
        "a4_capacity_sensitivity_delta_recall_at_8",
        "lower",
    ),
    ("Step mean (ms)", "a4_step_mean_ms", "lower"),
    ("CPU index mean (ms)", "a4_cpu_index_mean_ms", "lower"),
    ("Communication mean (ms)", "a4_communication_mean_ms", "lower"),
    ("GPU↔CPU copy mean (ms)", "a4_transfer_only_mean_ms", "lower"),
    ("Full bridge p95 (ms)", "a4_full_bridge_p95_ms", "lower"),
    ("Communication p95 (ms)", "a4_communication_p95_ms", "lower"),
)
MEASURED_METRICS = tuple(
    key for _, key, _ in INTERNAL_METRIC_SPECS + EXTERNAL_METRIC_SPECS
)
REPORTED_METRICS = MEASURED_METRICS
AUDIT_METRICS = ("ablation_mae", "ablation_spearman")


def _mean_finite(values: list[Any]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]
    return float(np.mean(numeric)) if numeric else None


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


def _backward_transfer_missing_task(
    loss_matrix: Any,
    task_names: Sequence[str] = (),
) -> tuple[bool, str | None]:
    """Check whether required BWT cells exist; return (is_square_t2, missing_reason)."""
    if not isinstance(loss_matrix, list | tuple) or len(loss_matrix) < 2:
        return False, None
    num_tasks = len(loss_matrix)
    for row in loss_matrix:
        if not isinstance(row, list | tuple) or len(row) != num_tasks:
            return False, "loss matrix incomplete: non-square validation loss matrix."
    for j in range(num_tasks - 1):
        diag = loss_matrix[j][j]
        final = loss_matrix[num_tasks - 1][j]
        if not (_is_finite_number(diag) and _is_finite_number(final)):
            label = (
                str(task_names[j])
                if j < len(task_names) and task_names[j]
                else f"task_{j}"
            )
            return (
                True,
                f"loss matrix incomplete: missing evaluation for task {label}",
            )
    return True, None


def _backward_transfer_from_loss_matrix(
    loss_matrix: Any,
    *,
    protocol: str | None = None,
    validation_scope: str | None = None,
) -> float | None:
    """Compute mean backward transfer L[j, j] - L[-1, j] from a square T x T loss matrix."""
    if protocol == "joint" or validation_scope == "shared":
        return None
    is_square_t2, missing_reason = _backward_transfer_missing_task(loss_matrix)
    if not is_square_t2 or missing_reason is not None:
        return None
    num_tasks = len(loss_matrix)
    deltas = [
        float(loss_matrix[j][j]) - float(loss_matrix[num_tasks - 1][j])
        for j in range(num_tasks - 1)
    ]
    return float(np.mean(deltas))


def _a4_symbolic_metrics(
    run_dir: Path, post_eval_dir: Path | None = None
) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    """Extract only recorded A4 retrieval, representation and latency evidence."""
    roots = [run_dir]
    if post_eval_dir is not None and post_eval_dir.is_dir():
        roots.append(post_eval_dir)
    result_files = sorted(
        {
            path
            for root in roots
            for path in root.rglob("result.json")
            if path.is_file() and path.parent != run_dir
        }
    )
    retrieval, representation, latency = [], [], []
    for path in result_files:
        try:
            payload = _read_json(path)
        except (OSError, ValueError, TypeError):
            continue
        contract = payload.get("contract_version")
        if contract == "a4-retrieval-evaluation-v1":
            retrieval.append(payload)
        elif contract == "a4-representation-v1":
            representation.append(payload)
        elif contract == "a4-latency-v1":
            latency.append(payload)
    values: dict[str, list[Any]] = {}
    detail: dict[str, list[Any]] = {}
    for payload in retrieval:
        for report in payload.get("reports", []):
            for layer in report.get("layers", []):
                for score in layer.get("scores", []):
                    cutoff = score.get("top_k")
                    if cutoff not in {1, 4, 8, 16}:
                        continue
                    positive = score.get("positive_only", {})
                    for metric, field in (
                        ("macro_precision", "macro_precision"),
                        ("macro_recall", "macro_recall"),
                        ("micro_precision", "micro_precision"),
                        ("micro_recall", "micro_recall"),
                    ):
                        values.setdefault(
                            f"a4_retrieval_{metric}_at_{cutoff}", []
                        ).append(positive.get(field))
                    if cutoff == 8:
                        detail.setdefault("Retrieval hit rate @8", []).append(
                            positive.get("hit_rate")
                        )
                        detail.setdefault("Retrieval MRR @8", []).append(
                            positive.get("mean_reciprocal_rank")
                        )
    for payload in representation:
        for report in payload.get("reports", []):
            if report.get("condition") == "trained":
                values.setdefault("token_accuracy", []).append(
                    report.get("next_token_accuracy")
                )
                values.setdefault("domain_kl", []).append(
                    report.get("kl_base_to_model")
                )
            for layer in report.get("layers", []):
                organization = [
                    value
                    for value in [layer.get("factor_organization")]
                    if isinstance(value, dict)
                ]
                for item in organization:
                    values.setdefault("a4_representation_fracture", []).extend(
                        item.get("fracture", [])
                    )
                    values.setdefault("a4_mean_off_diagonal_overlap", []).append(
                        item.get("mean_off_diagonal_overlap")
                    )
                values.setdefault("a4_query_silhouette", []).append(
                    layer.get("query_clusters", {}).get("silhouette")
                )
                for label, field in (
                    ("Key NLL", "reference_pair_key_nll"),
                    ("Value squared error", "reference_pair_value_squared_error"),
                    ("Writeback norm ratio", "writeback_to_hidden_norm_mean"),
                    ("Writeback nonzero fraction", "writeback_nonzero_fraction"),
                ):
                    detail.setdefault(label, []).append(layer.get(field))
        geometry = payload.get("fixed_bank_geometry", {})
        values.setdefault("a4_bank_key_mean_absolute_cosine", []).append(
            geometry.get("mean_absolute_cosine")
        )
        capacity_recalls = []
        for layer_payload in payload.get("capacity", {}).values():
            agreement = layer_payload.get("ann_exact_id_agreement_at_8")
            if agreement is not None:
                detail.setdefault("HNSW-vs-exact agreement @8", []).append(agreement)
            for control in layer_payload.get("controls", []):
                for score in control.get("scores", []):
                    if score.get("top_k") == 8:
                        capacity_recalls.append(score.get("positive_macro_recall"))
        finite_recalls = [
            float(value)
            for value in capacity_recalls
            if isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ]
        if finite_recalls:
            values.setdefault("a4_capacity_sensitivity_delta_recall_at_8", []).append(
                max(finite_recalls) - min(finite_recalls)
            )
    for payload in latency:
        for report in payload.get("reports", []):
            for metric, field in (
                ("a4_step_mean_ms", "step_mean_ms"),
                ("a4_cpu_index_mean_ms", "cpu_index_mean_ms"),
                ("a4_communication_mean_ms", "communication_mean_ms"),
                ("a4_full_bridge_p95_ms", "full_round_trip_p95_ms"),
                ("a4_communication_p95_ms", "communication_p95_ms"),
            ):
                values.setdefault(metric, []).append(report.get(field))
            transfers = report.get("cuda_transfers", {})
            values.setdefault("a4_transfer_only_mean_ms", []).append(
                transfers.get("transfer_only_mean_ms")
            )
    extracted = {key: _mean_finite(items) for key, items in values.items()}
    details = {key: _mean_finite(items) for key, items in detail.items()}
    if not extracted:
        return (
            {},
            (
                "No completed metrics/a4 retrieval, representation, or latency "
                "result.json artifact was found."
            ),
            details,
        )
    return extracted, None, details


@dataclass(frozen=True)
class RunSpec:
    method: str
    seed: int
    protocol: str
    run_id: str
    config: str
    output_dir: str
    run_name: str
    k: int | None = None
    rank: int = 16
    runtime_source: str | None = BENCHMARK_RUNTIME_SOURCE
    runtime_config: str = str(DEFAULT_RUNTIME_CONFIG)
    task_order: tuple[str, ...] = ()
    heldout_tasks: tuple[str, ...] = ()
    a2_arm: str | None = None
    a4_data_mode: str = "aligned"
    a4_arm: str | None = None
    a4_epochs: int | None = None
    a4_warm_start: str | None = None
    a4_pairing: dict[str, Any] | None = None
    a3_record_pairing: bool = False
    a4_train_sources: str | None = None
    a4_validation_sources: str | None = None
    a4_alignment_labels: str | None = None
    a4_patterns: str | None = None
    a4_embeddings: str | None = None
    a4_test_sources: str | None = None
    a4_task_eval_sources: str | None = None
    a4_retrieval_backend: str = "native"
    a4_native_library: str | None = None
    a4_mork_url: str = DEFAULT_A4_MORK_URL
    a4_retrieval_host: str = "127.0.0.1"
    a4_retrieval_port: int = 19091


def _sanitize_value(value: Any) -> Any:
    """Recursively sanitize data structure by converting non-finite floats to None."""
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_value(v) for v in value]
    return value


def _jsonable(value: Any) -> Any:
    return _sanitize_value(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _jsonable(value)
    path.write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _a4_training_details(
    run_dir: Path | None,
    result: Mapping[str, Any],
    run: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, str]]:
    """Extract A4 key/value task means, train-event grad norms, wall time, and non-finite status."""
    detail: dict[str, float] = {}
    reasons: dict[str, str] = {}
    mode = result.get("mode")

    task_metrics = result.get("task_metrics")
    if isinstance(task_metrics, Mapping) and task_metrics:
        ordered_tasks = list(result.get("task_order") or [])
        for name in task_metrics:
            if name not in ordered_tasks:
                ordered_tasks.append(name)
        key_means: list[float] = []
        value_means: list[float] = []
        for task_name in ordered_tasks:
            entry = task_metrics.get(task_name)
            per_update = (
                entry.get("mean_per_update") if isinstance(entry, Mapping) else None
            )
            if not isinstance(per_update, Mapping):
                continue
            key_mean = _mean_finite([per_update.get("key")])
            value_mean = _mean_finite([per_update.get("value")])
            if key_mean is not None:
                detail[f"Key loss ({task_name})"] = key_mean
                key_means.append(key_mean)
            if value_mean is not None:
                detail[f"Value loss ({task_name})"] = value_mean
                value_means.append(value_mean)
        if key_means:
            detail["Key loss (mean)"] = float(np.mean(key_means))
        if value_means:
            detail["Value loss (mean)"] = float(np.mean(value_means))
    if "Key loss (mean)" not in detail or "Value loss (mean)" not in detail:
        if mode == "runtime_sequential":
            kv_reason = "Runtime sequential A4 trains CE-only without alignment labels or task_metrics."
        elif mode == "standalone_aligned":
            kv_reason = "Standalone aligned A4 does not emit sequential task_metrics."
        else:
            kv_reason = (
                "Aligned task_metrics did not record finite key/value loss means."
            )
        if "Key loss (mean)" not in detail:
            reasons["key_loss"] = kv_reason
        if "Value loss (mean)" not in detail:
            reasons["value_loss"] = kv_reason

    grad_series: dict[str, list[float]] = {}
    metrics_path = run_dir / "metrics.jsonl" if run_dir is not None else None
    if metrics_path is not None and metrics_path.is_file():
        for raw_line in metrics_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("event") != "train":
                continue
            for field, val in event.items():
                if field == "gradient_norm" or field.endswith("_grad_norm"):
                    numeric = _mean_finite([val])
                    if numeric is not None:
                        grad_series.setdefault(field, []).append(numeric)
    if grad_series:
        ordered_grad_fields = (
            ["gradient_norm"] if "gradient_norm" in grad_series else []
        ) + sorted(field for field in grad_series if field != "gradient_norm")
        for field in ordered_grad_fields:
            vals = grad_series[field]
            label = "Gradient norm" if field == "gradient_norm" else field
            detail[f"{label} mean"] = float(np.mean(vals))
            detail[f"{label} max"] = float(np.max(vals))
    else:
        reasons["gradient_norms"] = (
            "No train events with finite *_grad_norm or gradient_norm found in metrics.jsonl."
        )

    wall_time = _mean_finite([run.get("run_wall_time_s")])
    if wall_time is not None:
        detail["Run wall time (s; includes evaluation and checkpointing)"] = wall_time
    else:
        reasons["training_time"] = (
            "Run wall time (includes evaluation and checkpointing) was not recorded."
        )

    detail["Non-finite updates (completed run; trainer aborts on first non-finite)"] = (
        0.0
    )
    return detail, reasons


def _load_deployed_metrics(
    run: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate the final checkpoint with the common deployed function.

    Heavy JAX/model imports are intentionally local so ``plan`` remains usable
    in lightweight environments.
    """
    if run.get("method") == "a4":
        mode = result.get("mode")
        is_sequential = mode in {"runtime_sequential", "sequential_aligned"}
        history = result.get("after_task", [])
        validation = result.get("validation", history[-1] if history else {})
        test = result.get("test", {})
        test_domains = test if is_sequential else {"a4": test}
        run_dir_raw = run.get("run_dir") or result.get("_run_dir") or ""
        run_dir = Path(run_dir_raw) if run_dir_raw else None
        symbolic: dict[str, Any] = {}
        symbolic_reason: str | None = None
        symbolic_detail: dict[str, Any] = {}
        if run_dir is not None:
            symbolic, symbolic_reason, symbolic_detail = _a4_symbolic_metrics(
                run_dir,
                Path(run["a4_post_eval_dir"]) if run.get("a4_post_eval_dir") else None,
            )
        else:
            symbolic_reason = (
                "No completed metrics/a4 retrieval, representation, or latency "
                "result.json artifact was found."
            )
        training_detail, detail_reasons = _a4_training_details(run_dir, result, run)
        symbolic_detail = {**symbolic_detail, **training_detail}
        latency_keys = {
            "a4_step_mean_ms",
            "a4_cpu_index_mean_ms",
            "a4_communication_mean_ms",
            "a4_transfer_only_mean_ms",
            "a4_full_bridge_p95_ms",
            "a4_communication_p95_ms",
        }
        has_latency = any(symbolic.get(key) is not None for key in latency_keys)
        # The A4 report reads these two metrics from its symbolic section.
        for metric, field in (
            ("domain_kl", "kl"),
            ("token_accuracy", "token_accuracy"),
        ):
            values = _mean_finite([row.get(field) for row in test_domains.values()])
            if values is not None:
                symbolic[metric] = values
        latency_reason = (
            None
            if has_latency
            else (
                "Source-grounded diagnostics require an aligned A4 run; latency artifacts were not recorded."
                if mode == "runtime_sequential"
                else "Latency result.json (a4-latency-v1) was not recorded for this run."
            )
        )
        internal: dict[str, Any] = {}
        if run_dir is not None and run.get("evaluation_output_dir"):
            from metrics.a4.internal import evaluate_checkpoint

            internal = evaluate_checkpoint(run_dir, result, measure_ablation_prediction)
            _write_json(
                Path(run["evaluation_output_dir"]) / "internal" / "result.json",
                internal,
            )
        missing_internal = {
            "status": "unavailable",
            "reason": "No final-checkpoint A4 internal metrics were recorded.",
        }
        return {
            "status": "measured",
            "domains": {
                name: {"status": "measured", **metrics}
                for name, metrics in test_domains.items()
                if metrics
            },
            "representation": {
                metric: internal.get(metric, missing_internal)
                for metric in (
                    "task_gradient_conflict",
                    "residual_direction_redundancy",
                )
            },
            "ablation_fidelity": internal.get("ablation_fidelity", missing_internal),
            "validation_improvement": internal.get(
                "validation_improvement", missing_internal
            ),
            "a4": {
                "internal_checkpoint_sha256": internal.get("checkpoint_sha256"),
                "changed_training_sources": internal.get("changed_training_sources"),
                "validation": validation,
                "test": test,
                "training_step_mean_ms": result.get("training_step_mean_ms"),
                "symbolic": symbolic,
                "symbolic_detail": symbolic_detail,
                "detail_reasons": detail_reasons,
                "latency_reason": latency_reason,
                "symbolic_reason": (
                    "Source-grounded diagnostics require an aligned A4 run."
                    if mode == "runtime_sequential"
                    else symbolic_reason
                ),
            },
        }

    import jax
    import jax.numpy as jnp

    from frozenllm.substrate import FrozenSubstrate, identity_modify
    from metrics.performance import (
        calibration_stats,
        ece_from_stats,
        kl_to_base,
        token_accuracy,
    )
    from metrics.representation import (
        gradient_conflict_summary,
        residual_redundancy,
    )
    from residual import ResidualAdapter, ResidualConfig
    from runtime.data_loader import (
        load_runtime_config,
        load_runtime_data,
    )
    from stages.results import load_params
    from stages.stage_base import TrainingConfig, make_eval_set

    if run.get("method") not in DEFAULT_CONFIGS:
        return {"status": "unavailable", "reason": "unsupported Stage A method"}

    config_path = Path(run.get("materialized_config", run["config"]))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    training = TrainingConfig.from_dict(config.get("training") or {})
    checkpoint_dir = Path(run["output_dir"]) / run["run_name"] / "params"
    checkpoint_paths = sorted(checkpoint_dir.glob("task_*.npz"))
    if not checkpoint_paths:
        return {"status": "unavailable", "reason": "no checkpoint found"}
    substrate = FrozenSubstrate(training.model)
    adapter = ResidualAdapter(
        ResidualConfig.from_dict(config["adapter"]), substrate.architecture
    )

    def load_adapter_params(path: Path) -> dict[str, dict[str, jax.Array]]:
        loaded = _filter_adapter_params(load_params(path))
        return {
            layer: {name: jnp.asarray(value) for name, value in values.items()}
            for layer, values in loaded.items()
        }

    checkpoint_rows = []
    for path in checkpoint_paths:
        fields = path.stem.split("_", 2)
        if len(fields) != 3 or not fields[1].isdigit():
            continue
        checkpoint_rows.append(
            {
                "index": int(fields[1]),
                "task": fields[2],
                "path": path,
                "params": load_adapter_params(path),
            }
        )
    checkpoint_rows.sort(key=lambda row: int(row["index"]))
    if not checkpoint_rows:
        return {"status": "unavailable", "reason": "no valid task checkpoint found"}
    params = checkpoint_rows[-1]["params"]
    adapter.validate_params(params)
    runtime_config_path = Path(run["materialized_runtime_config"])
    runtime_data = load_runtime_data(
        config_path=runtime_config_path,
        tokenizer=substrate.tokenizer,
        source=run.get("runtime_source"),
        task_order=run.get("task_order") or None,
        heldout_tasks=run.get("heldout_tasks") or None,
        sequence_length=training.seq_len,
        batch_size=training.batch_size,
        eval_batches=training.eval_batches,
        default_epochs=training.epochs,
    )
    runtime_config = load_runtime_config(runtime_config_path)
    evaluation_config = runtime_config.get("evaluation", {})
    calibration_bins = int(evaluation_config.get("calibration_bins", 15))
    test_sets = runtime_data.get_test_sets(
        training.batch_size,
        training.eval_batches,
    )
    metrics_by_domain: dict[str, dict[str, Any]] = {}
    # Stories tasks are training chunks sharing one dataset-level test split.
    # Keep its loader-provided key; duplicating it per task invents task evidence.
    task_probes = {
        task.name: make_eval_set(
            task.train_blocks, training.batch_size, training.eval_batches
        )
        for task in runtime_data.tasks
    }

    def deployed_with_params(
        deployed_params: dict[str, dict[str, jax.Array]],
        ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array, Any]:
        if run["method"] != "a3":
            base_result = substrate.run_with_interception(
                ids, modify_fn=identity_modify, intercept_layers=adapter.layers
            )
            adapted_result = substrate.run_with_interception(
                ids,
                modify_fn=adapter.modify_fn(deployed_params),
                intercept_layers=adapter.layers,
            )
            return base_result.logits, adapted_result.logits, adapted_result
        clean = substrate.run_with_interception(
            ids, modify_fn=identity_modify, intercept_layers=adapter.layers
        )
        latent = {
            layer: adapter.encode(
                deployed_params[f"layer_{layer}"], clean.hidden_state(layer)
            )
            for layer in adapter.layers
        }

        def modify(hidden: jax.Array, layer: int) -> jax.Array:
            block = deployed_params.get(f"layer_{layer}")
            if block is None:
                return hidden
            return hidden + adapter.scale * (latent[layer] @ block["B"]).astype(
                hidden.dtype
            )

        adapted_result = substrate.run_with_interception(
            ids, modify_fn=modify, intercept_layers=adapter.layers
        )
        return clean.logits, adapted_result.logits, adapted_result

    def deployed(ids: jax.Array) -> tuple[jax.Array, jax.Array, Any]:
        return deployed_with_params(params, ids)

    def loss_for(p: dict[str, dict[str, jax.Array]], ids: jax.Array) -> jax.Array:
        if run["method"] != "a3":
            adapted = substrate.run_with_interception(
                ids, modify_fn=adapter.modify_fn(p), intercept_layers=adapter.layers
            ).logits
        else:
            clean = substrate.run_with_interception(
                ids, modify_fn=identity_modify, intercept_layers=adapter.layers
            )
            latent = {
                layer: adapter.encode(p[f"layer_{layer}"], clean.hidden_state(layer))
                for layer in adapter.layers
            }

            def modify(hidden: jax.Array, layer: int) -> jax.Array:
                block = p.get(f"layer_{layer}")
                if block is None:
                    return hidden
                return hidden + adapter.scale * (latent[layer] @ block["B"]).astype(
                    hidden.dtype
                )

            adapted = substrate.run_with_interception(
                ids, modify_fn=modify, intercept_layers=adapter.layers
            ).logits
        return substrate.compute_loss(adapted, ids, losses=("CE",))

    for name, batches in test_sets.items():
        rows: list[dict[str, float | int]] = []
        conf_sums = []
        acc_sums = []
        count_sums = []
        for ids in batches:
            if run["method"] == "a3":
                base, adapted, _ = deployed(ids)
            else:
                base = substrate.run_with_interception(
                    ids,
                    modify_fn=identity_modify,
                    intercept_layers=adapter.layers,
                ).logits
                jax.block_until_ready(base)
                adapted = substrate.run_with_interception(
                    ids,
                    modify_fn=adapter.modify_fn(params),
                    intercept_layers=adapter.layers,
                ).logits
            jax.block_until_ready(adapted)
            c_sum, a_sum, cnt = calibration_stats(adapted, ids, bins=calibration_bins)
            conf_sums.append(c_sum)
            acc_sums.append(a_sum)
            count_sums.append(cnt)
            token_count = int(np.asarray(ids[:, 1:] != -100).sum())
            adapted_loss = float(substrate.compute_loss(adapted, ids, losses=("CE",)))
            base_loss = float(substrate.compute_loss(base, ids, losses=("CE",)))
            rows.append(
                {
                    "tokens": token_count,
                    "loss_sum": adapted_loss * token_count,
                    "base_loss_sum": base_loss * token_count,
                    "kl_sum": float(kl_to_base(base, adapted, ids)) * token_count,
                    "correct": float(token_accuracy(adapted, ids)) * token_count,
                }
            )
        if conf_sums:
            pooled_conf = jnp.sum(jnp.stack(conf_sums), axis=0)
            pooled_acc = jnp.sum(jnp.stack(acc_sums), axis=0)
            pooled_cnt = jnp.sum(jnp.stack(count_sums), axis=0)
            pooled_ece = float(ece_from_stats(pooled_conf, pooled_acc, pooled_cnt))
        else:
            pooled_ece = None
        aggregate = aggregate_lm_rows(rows)
        metrics_by_domain[name] = {
            "status": aggregate["status"],
            "loss": aggregate.get("loss"),
            "ppl": aggregate.get("perplexity"),
            "token_accuracy": aggregate.get("token_accuracy"),
            "ece": pooled_ece,
            "kl": aggregate.get("kl"),
        }

    gradients: dict[str, Any] = {}
    for name, batches in task_probes.items():
        if not batches:
            continue
        gradients[name] = jax.grad(
            lambda p, task_batches=batches: jnp.mean(
                jnp.stack([loss_for(p, ids) for ids in task_batches])
            )
        )(params)
    names = list(gradients)
    conflict_pairs = {}
    if names:
        summary = gradient_conflict_summary(gradients)
        conflict_matrix = np.asarray(summary["conflict"])
        for i, left in enumerate(names):
            for j in range(i + 1, len(names)):
                if np.isfinite(conflict_matrix[i, j]):
                    conflict_pairs[f"{left}:{names[j]}"] = float(conflict_matrix[i, j])

    representation: dict[str, Any] = {
        "residual_direction_redundancy": {},
        "task_gradient_conflict": {
            "status": "measured" if conflict_pairs else "insufficient_data",
            "estimator": "gradient_of_mean_ce_over_fixed_task_training_batches",
            "split": "train (diagnostic only; no parameter updates)",
            "reason": (
                None if conflict_pairs else "Requires at least two task gradients."
            ),
            "evaluation_batches": {name: len(task_probes[name]) for name in names},
            "pairs": conflict_pairs,
            "mean": (
                float(np.mean(list(conflict_pairs.values())))
                if conflict_pairs
                else None
            ),
            "max": max(conflict_pairs.values()) if conflict_pairs else None,
        },
    }
    for layer_name, block in params.items():
        if not layer_name.startswith("layer_"):
            continue
        a, b = block["A"], block["B"]
        representation["residual_direction_redundancy"][layer_name] = {
            direction: float(value)
            for direction, value in residual_redundancy(a, b).items()
        }

    # A probe failure must not discard already measured external metrics.
    try:
        ablations = measure_ablation_prediction(loss_for, params, test_sets)
    except (RuntimeError, ValueError) as exc:
        ablations = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}

    return {
        "status": "measured",
        "domains": metrics_by_domain,
        "representation": representation,
        "ablation_fidelity": ablations,
    }


def measure_ablation_prediction(
    loss_for: Callable[[Any, Any], Any],
    params: dict[str, Any],
    test_sets: dict[str, Any],
    *,
    max_components: int = 16,
) -> dict[str, Any]:
    """Compare a gate-space quadratic predictor with actual held-out ablations.

    One atom is one rank channel (one row of B). Gating that row scales its
    entire hidden contribution. At the full model (gate=1), removal has delta=-1.
    The prediction is -g + F/2, using a diagonal, sequence-level empirical Fisher
    E[(d CE_sequence / d gate)^2]. This is a declared curvature approximation,
    not an exact Hessian or a predictor fitted to the true ablation outcomes.
    """
    import jax
    import jax.numpy as jnp

    if isinstance(max_components, bool) or max_components < 1:
        raise ValueError("max_components must be positive")
    atoms = [
        (layer, i)
        for layer in sorted(params)
        for i in range(params[layer]["B"].shape[0])
    ]
    if not atoms:
        raise ValueError("No residual rank channels to ablate")
    selected: Any = np.linspace(
        0, len(atoms) - 1, min(max_components, len(atoms)), dtype=int
    )
    components = [atoms[i] for i in selected]
    full = jnp.ones(len(components), dtype=jnp.float32)

    def gated(gates: Any) -> dict[str, Any]:
        out = {layer: dict(block) for layer, block in params.items()}
        for i, (layer, channel) in enumerate(components):
            out[layer]["B"] = (
                out[layer]["B"].at[channel].set(params[layer]["B"][channel] * gates[i])
            )
        return out

    pairs = []
    domains = {}
    for name, batches in test_sets.items():
        gradient_sum = np.zeros(len(components))
        fisher_sum = np.zeros(len(components))
        baseline_sum = 0.0
        tokens = 0
        sequences = []
        # Iterate sequences to define the empirical Fisher independently of batch size.
        # Accumulate on the host so no full-model gradient tape spans the dataset.
        for batch in batches:
            for index in range(len(batch)):
                ids = batch[index : index + 1]
                count = int(np.asarray(ids[:, 1:] != -100).sum())
                if not count:
                    continue
                loss, grad = jax.value_and_grad(
                    lambda gates, ids=ids: loss_for(gated(gates), ids)
                )(full)
                grad = np.asarray(grad, dtype=np.float64)
                baseline_sum += float(loss) * count
                gradient_sum += grad * count
                fisher_sum += grad**2 * count
                tokens += count
                sequences.append((ids, count))
        if not tokens:
            continue
        baseline = baseline_sum / tokens
        gradient = gradient_sum / tokens
        fisher = fisher_sum / tokens
        predicted = -gradient + 0.5 * fisher
        domains[name] = {
            "full_loss": baseline,
            "tokens": tokens,
            "sequences": len(sequences),
        }
        for i, (layer, channel) in enumerate(components):
            ablated_params = gated(full.at[i].set(0.0))
            ablated = (
                sum(
                    float(loss_for(ablated_params, ids)) * count
                    for ids, count in sequences
                )
                / tokens
            )
            pairs.append(
                {
                    "dataset": name,
                    "layer": layer,
                    "channel": channel,
                    "gradient": float(gradient[i]),
                    "fisher_diagonal": float(fisher[i]),
                    "predicted": float(predicted[i]),
                    "actual": ablated - baseline,
                    "ablated_loss": ablated,
                }
            )
    if not pairs:
        raise ValueError("No held-out test tokens for paired ablation measurements")
    scores = _ablation_fidelity(
        [row["predicted"] for row in pairs], [row["actual"] for row in pairs]
    )
    return {
        "status": "measured",
        "predictor": "negative gate gradient plus half diagonal sequence empirical Fisher",
        "split": "test",
        "component": "one residual rank channel at one layer",
        "intervention": "zero one row of B; hold all other parameters fixed",
        "selection": "evenly spaced channels across sorted layers; no outcome-based selection",
        "max_components": max_components,
        "total_components": len(atoms),
        "measured_components": len(components),
        "domains": domains,
        "pairs": pairs,
        **scores,
        "spearman_reason": (
            None
            if scores["spearman"] is not None
            else "Spearman requires at least two pairs and nonconstant predicted and actual effects."
        ),
    }


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _ablation_fidelity(predicted: Any, actual: Any) -> dict[str, float | None]:
    """MAE and tie-aware Spearman correlation for measured channel ablations."""
    p, a = np.asarray(predicted, dtype=float), np.asarray(actual, dtype=float)
    for values in (p, a):
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("ablation values must be nonempty finite 1-D arrays")
    if p.shape != a.shape:
        raise ValueError("ablation arrays must have equal lengths")

    def ranks(values: np.ndarray) -> Any:
        order = np.argsort(values, kind="stable")
        result: Any = np.empty(len(values), dtype=float)
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and values[order[end]] == values[order[start]]:
                end += 1
            result[order[start:end]] = (start + end - 1) / 2
            start = end
        return result

    rp, ra = ranks(p), ranks(a)
    correlation = (
        float(np.corrcoef(rp, ra)[0, 1])
        if len(p) >= 2 and np.std(rp) > 0 and np.std(ra) > 0
        else None
    )
    return {"mae": float(np.mean(np.abs(p - a))), "spearman": correlation}


def _config_fingerprint(config: dict[str, Any]) -> str:
    return _sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def measure_mixed_curvature(
    loss_fn: Callable[[Any], Any],
    params: dict[str, Any],
    *,
    samples: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate ||d²L/dA dB||_F with Rademacher HVPs, without dense Hessians.

    Blocks are the A/B factors within each adapter layer. The reported value is
    the RMS of their Frobenius estimates; it is parameterization dependent.
    """
    import jax
    import jax.numpy as jnp

    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("curvature samples must be a positive integer")
    blocks = {}
    key = jax.random.PRNGKey(seed)
    for name, block in sorted(params.items()):
        if not isinstance(block, dict) or not {"A", "B"} <= block.keys():
            continue

        def block_loss(a: Any, b: Any, name: str = name, block: Any = block) -> Any:
            return loss_fn({**params, name: {**block, "A": a, "B": b}})

        squared = []
        for _ in range(samples):
            key, draw = jax.random.split(key)
            direction = jax.random.rademacher(draw, block["B"].shape).astype(
                block["B"].dtype
            )
            _, product = jax.jvp(
                lambda b, a=block["A"], objective=block_loss: jax.grad(
                    objective, argnums=0
                )(a, b),
                (block["B"],),
                (direction,),
            )
            squared.append(float(jnp.sum(jnp.square(product.astype(jnp.float32)))))
        blocks[name] = float(np.sqrt(np.mean(squared)))
    if not blocks:
        return {"status": "unavailable", "reason": "no adapter A/B blocks found"}
    if not all(math.isfinite(value) for value in blocks.values()):
        return {"status": "undefined", "reason": "non-finite mixed Hessian product"}
    return {
        "status": "measured",
        "estimator": "Rademacher HVP Frobenius norm; RMS across within-layer A/B blocks",
        "samples_per_block": samples,
        "seed": seed,
        "blocks": blocks,
        "value": float(np.sqrt(np.mean(np.square(list(blocks.values()))))),
    }


def _filter_adapter_params(params: dict[str, Any]) -> dict[str, Any]:
    """Keep only deployable residual-adapter parameter blocks."""
    return {name: block for name, block in params.items() if name.startswith("layer_")}


def _compressibility_curve(deltas: dict[int, float]) -> dict[int, float]:
    return _compressibility_detail(deltas)["curve"] or {}


def _compressibility_detail(deltas: dict[int, float]) -> dict[str, Any]:
    from metrics.representation import guarded_compressibility

    return guarded_compressibility(deltas)


def _set_seed(config: dict[str, Any], method: str, seed: int) -> None:
    config.setdefault("adapter", {})["seed"] = seed
    config.setdefault("training", {})["seed"] = seed
    if method == "a2":
        config.setdefault("objective", {})["seed"] = seed
        hid = config["objective"].setdefault("hid", {})
        if not isinstance(hid, dict):
            raise ValueError("objective.hid must be a mapping")
        predictor = hid.setdefault("predictor", {})
        if not isinstance(predictor, dict):
            raise ValueError("objective.hid.predictor must be a mapping")
        predictor["seed"] = seed


def _set_epochs(config: dict[str, Any], epochs: int | None) -> None:
    if epochs is None:
        return
    config.setdefault("training", {})["epochs"] = epochs
    for domain in config.get("domains", []):
        if isinstance(domain, dict):
            domain["epochs"] = epochs


def _set_protocol(config: dict[str, Any], protocol: str) -> None:
    if protocol not in {"sequential", "joint", "heldout", "commutator", "a4"}:
        raise ValueError(f"Unsupported protocol: {protocol!r}")


def _set_rank(config: dict[str, Any], rank: int) -> None:
    if rank < 1:
        raise ValueError("rank must be >= 1")
    config.setdefault("adapter", {})["rank"] = rank


def _load_stage_config(path: Path) -> dict[str, Any]:
    """Snapshot shared defaults with explicit stage settings taking precedence.

    Use the same model/evaluation aliases as stages.stage_base.load_configs,
    without importing the model stack during planning.
    """
    shared = (
        yaml.safe_load((ROOT / "configs" / "training.yaml").read_text(encoding="utf-8"))
        or {}
    )
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model = shared.get("model") or {}
    training = dict(shared.get("training") or {})
    model_training = {
        key: model[key] for key in ("seq_len", "batch_size", "seed") if key in model
    }
    if "name" in model:
        model_training["model"] = model["name"]
    training = {**model_training, **training}
    evaluation = shared.get("evaluation") or {}
    for source, target in (
        ("validation_batches", "eval_batches"),
        ("test_batches", "test_batches"),
    ):
        if source in evaluation:
            training[target] = evaluation[source]
    config["training"] = {**training, **(config.get("training") or {})}
    adapter = {
        key: model[key]
        for key in ("rank", "alpha", "activation", "init_std", "layers", "seed")
        if key in model
    }
    config["adapter"] = {**adapter, **(config.get("adapter") or {})}
    return config


def _set_method_variant(config: dict[str, Any], spec: RunSpec) -> None:
    if spec.method == "a2" and spec.a2_arm == "full":
        objective = config.setdefault("objective", {})
        objective["cpc"] = {
            **objective.get("cpc", {}),
            "weight": 0.05,
            "positive": "base",
        }
        objective["stab"] = {
            **objective.get("stab", {}),
            "weight": 0.1,
            "w_anch": 1.0,
            "w_smooth": 0.0,
        }
        hid = {**objective.get("hid", {}), "weight": 0.1}
        hid["predictor"] = {**hid.get("predictor", {}), "detach_input": False}
        objective["hid"] = hid
        objective["hid_detach_input"] = False
    if spec.method == "a3" and spec.k is not None:
        config.setdefault("a3_hybrid", {})["infer_steps"] = spec.k


def expand_specs(
    output_dir: Path,
    *,
    seeds: list[int],
    methods: list[str],
    k_values: list[int],
    rank_values: Sequence[int] | None = None,
    epochs: int | None = None,
    protocol: str = "sequential",
    task_order: list[str] | tuple[str, ...] | None = None,
    heldout_tasks: list[str] | tuple[str, ...] | None = None,
    runtime_config: Path = DEFAULT_RUNTIME_CONFIG,
    runtime_source: str | None = None,
    a4_inputs: Mapping[str, Any] | None = None,
) -> list[RunSpec]:
    runtime_config = Path(runtime_config).resolve()
    runtime_settings = yaml.safe_load(runtime_config.read_text(encoding="utf-8")) or {}
    runtime_source = runtime_source or runtime_settings.get("runtime", {}).get("source")
    if not runtime_source:
        raise ValueError("Specify runtime.source in YAML or --runtime-source")
    if not seeds:
        raise ValueError("At least one seed is required.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    unknown = sorted(set(methods) - set(DEFAULT_CONFIGS))
    if unknown:
        raise ValueError(
            f"Unknown methods: {unknown}; choose from {sorted(DEFAULT_CONFIGS)}"
        )
    a4_inputs = dict(a4_inputs or {})
    a4_mode = a4_inputs.get("a4_data_mode", "aligned")
    a4_arms = a4_inputs.get("a4_arms") or (
        ("ce_only",) if a4_mode == "runtime" else ("full",)
    )
    inputs = {}
    if "a4" in methods:
        if a4_mode not in {"aligned", "runtime", "sequential-aligned"}:
            raise ValueError(f"Unknown A4 data mode: {a4_mode}")
        if len(set(a4_arms)) != len(a4_arms) or any(
            arm not in A4_ARM_OVERRIDES for arm in a4_arms
        ):
            raise ValueError("A4 arms must be unique and use known arm names")
        if a4_mode == "runtime" and tuple(a4_arms) != ("ce_only",):
            raise ValueError("Runtime A4 supports only the ce_only arm")
        if a4_mode == "sequential-aligned" and tuple(a4_arms) != ("full",):
            raise ValueError("Sequential-aligned A4 supports only the full arm")
        if a4_mode == "runtime" and any(
            a4_inputs.get(name) for name in A4_ALIGNED_FIELDS
        ):
            raise ValueError(
                "Runtime A4 uses runtime YAML; omit aligned source and label inputs"
            )
        if a4_mode != "sequential-aligned" and a4_inputs.get("a4_task_eval_sources"):
            raise ValueError(
                "a4_task_eval_sources requires sequential-aligned A4 data mode"
            )
        if any(not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("A4 seeds must be unsigned 32-bit integers")
        if epochs is not None and epochs < 0:
            raise ValueError("A4 epochs must be nonnegative")
        required = A4_BANK_FIELDS + (
            A4_ALIGNED_FIELDS if a4_mode in {"aligned", "sequential-aligned"} else ()
        )
        missing = [
            name
            for name in required
            if not isinstance(a4_inputs.get(name), str)
            or not Path(a4_inputs[name]).is_file()
        ]
        if (
            a4_mode == "sequential-aligned"
            and (task_eval := a4_inputs.get("a4_task_eval_sources")) is not None
            and (not isinstance(task_eval, str) or not Path(task_eval).is_file())
        ):
            missing.append("a4_task_eval_sources")
        if missing:
            raise ValueError(
                "A4 requires existing input artifacts: " + ", ".join(missing)
            )
        if a4_inputs.get("a4_retrieval_backend", "native") == "native":
            library = a4_inputs.get("a4_native_library")
            if (
                not isinstance(library, str)
                or not Path(library).is_file()
                or not Path(library)
                .with_suffix(Path(library).suffix + ".json")
                .is_file()
            ):
                raise ValueError(
                    "A4 native retrieval requires a library and its .json manifest"
                )
        inputs = {
            field: str(Path(value).resolve())
            for field in (
                *A4_BANK_FIELDS,
                *A4_ALIGNED_FIELDS,
                "a4_task_eval_sources",
                "a4_native_library",
            )
            if (value := a4_inputs.get(field))
        }
    if not k_values or any(k < 0 for k in k_values):
        raise ValueError("k_values must contain non-negative integers.")
    if len(set(k_values)) != len(k_values):
        raise ValueError("k_values must be unique")
    ranks = DEFAULT_RANKS if rank_values is None else rank_values
    if not ranks or any(rank < 1 for rank in ranks):
        raise ValueError("rank_values must contain positive integers.")
    if len(set(ranks)) != len(ranks):
        raise ValueError("rank_values must be unique")
    specs: list[RunSpec] = []
    order = tuple(task_order or ())
    heldout = tuple(heldout_tasks or ())
    for method in methods:
        for seed in seeds:
            ks: list[int | None] = (
                [int(k) for k in k_values] if method == "a3" else [None]
            )
            for rank in ranks:
                for k in ks:
                    suffix = f"-r{rank}" + (f"-k{k}" if k is not None else "")
                    order_tag = "-".join(order) or re.sub(
                        r"[^a-zA-Z0-9_-]", "_", runtime_source
                    )
                    heldout_tag = "" if not heldout else f"-holdout-{'-'.join(heldout)}"
                    run_id = f"{method}-seed{seed}{suffix}-{protocol}-{order_tag}{heldout_tag}"
                    for arm in a4_arms if method == "a4" else (None,):
                        protocol_id = f"{run_id}-{a4_mode}-{arm}" if arm else run_id
                        attempts = output_dir / "runs" / protocol_id / "attempts"
                        specs.append(
                            RunSpec(
                                method=method,
                                seed=seed,
                                protocol=protocol,
                                run_id=protocol_id,
                                config=str(DEFAULT_CONFIGS[method]),
                                output_dir=str(attempts),
                                run_name="attempt-0001",
                                k=k,
                                rank=rank,
                                runtime_config=str(runtime_config),
                                runtime_source=runtime_source,
                                task_order=order,
                                heldout_tasks=heldout,
                                a2_arm="full" if method == "a2" else None,
                                a4_data_mode=a4_mode if method == "a4" else "aligned",
                                a4_arm=arm,
                                a4_epochs=epochs if method == "a4" else None,
                                a4_train_sources=inputs.get("a4_train_sources"),
                                a4_validation_sources=inputs.get(
                                    "a4_validation_sources"
                                ),
                                a4_alignment_labels=inputs.get("a4_alignment_labels"),
                                a4_patterns=inputs.get("a4_patterns"),
                                a4_embeddings=inputs.get("a4_embeddings"),
                                a4_test_sources=inputs.get("a4_test_sources"),
                                a4_task_eval_sources=inputs.get("a4_task_eval_sources"),
                                a4_retrieval_backend=a4_inputs.get(
                                    "a4_retrieval_backend", "native"
                                ),
                                a4_native_library=inputs.get("a4_native_library"),
                                a4_mork_url=(
                                    a4_inputs.get("a4_mork_url")
                                    or _default_a4_mork_url()
                                ),
                                a4_retrieval_host=a4_inputs.get(
                                    "a4_retrieval_host", "127.0.0.1"
                                ),
                                a4_retrieval_port=int(
                                    a4_inputs.get("a4_retrieval_port", 19091)
                                ),
                            )
                        )
    return specs


def _materialize(spec: RunSpec, root: Path, epochs: int | None) -> Path:
    source = Path(spec.config)
    if spec.method == "a4":
        config = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if spec.a4_arm is not None:
            config["objective"].update(A4_ARM_OVERRIDES[spec.a4_arm])
        inherited = (
            Path(spec.a4_warm_start).resolve().parents[1] / "config.yaml"
            if spec.a4_warm_start
            else source.resolve().parent / config["residual_config"]
        )
        config["residual_config"] = str(inherited.resolve(strict=True))
    else:
        config = _load_stage_config(source)
        _set_seed(config, spec.method, spec.seed)
        _set_rank(config, spec.rank)
        _set_epochs(config, epochs)
        _set_protocol(config, spec.protocol)
        _set_method_variant(config, spec)
    target = root / "configs" / f"{spec.run_id}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


def _materialize_runtime(spec: RunSpec, root: Path) -> Path:
    source = Path(spec.runtime_config)
    config = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    config.setdefault("runtime", {})["source"] = spec.runtime_source
    config["runtime"]["training_mode"] = (
        "joint" if spec.protocol == "joint" else "sequential"
    )
    if spec.task_order:
        config["runtime"]["task_order"] = list(spec.task_order)
    if spec.heldout_tasks:
        config["runtime"]["heldout_tasks"] = list(spec.heldout_tasks)
    target = root / "configs" / f"{spec.run_id}.runtime.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


def _condition(
    spec: RunSpec,
    config: Path,
    runtime_config: Path,
    epochs: int | None,
    source_sha256: str,
) -> dict[str, Any]:
    a4_condition = None
    if spec.method == "a4":
        inputs = {
            field: sha256_file(value)
            for field in (
                *A4_BANK_FIELDS,
                *A4_ALIGNED_FIELDS,
                "a4_task_eval_sources",
                "a4_native_library",
            )
            if (value := getattr(spec, field)) is not None
        }
        if spec.a4_retrieval_backend == "native" and spec.a4_native_library:
            inputs["a4_native_manifest"] = sha256_file(spec.a4_native_library + ".json")
        a4_condition = {
            "a4_data_mode": spec.a4_data_mode,
            "a4_arm": spec.a4_arm,
            "a4_input_sha256": inputs,
            "a4_retrieval_backend": spec.a4_retrieval_backend,
            "a4_residual_config_sha256": sha256_file(
                yaml.safe_load(config.read_text(encoding="utf-8"))["residual_config"]
            ),
            "a4_pairing": spec.a4_pairing,
            "a4_warm_start_sha256": (
                sha256_file(spec.a4_warm_start) if spec.a4_warm_start else None
            ),
        }
    return effective_condition(
        method=spec.method,
        seed=spec.seed,
        rank=spec.rank,
        k=spec.k,
        protocol=spec.protocol,
        task_order=spec.task_order,
        heldout_tasks=spec.heldout_tasks,
        a2_arm=spec.a2_arm,
        stage_config_sha256=sha256_file(config),
        runtime_config_sha256=sha256_file(runtime_config),
        runtime_source=spec.runtime_source,
        epochs=epochs,
        source_sha256=source_sha256,
        a4_condition=a4_condition,
    )


def _a3_a4_common(
    spec: RunSpec, stage_path: Path, runtime_path: Path
) -> dict[str, Any]:
    """Describe the shared condition independently of the A3 objective and A4 head."""
    shared = yaml.safe_load(
        (ROOT / "configs/training.yaml").read_text(encoding="utf-8")
    )
    stage = yaml.safe_load(stage_path.read_text(encoding="utf-8"))
    if spec.method == "a4":
        stage = yaml.safe_load(
            Path(stage["residual_config"]).read_text(encoding="utf-8")
        )
    training = {**shared.get("training", {}), **stage.get("training", {})}
    adapter = {**shared["model"], **stage.get("adapter", {})}
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))["runtime"]
    return {
        "seed": spec.seed,
        "rank": spec.rank,
        "model": training.get("model", shared["model"]["name"]),
        "seq_len": training.get("seq_len", shared["model"]["seq_len"]),
        "batch_size": training.get("batch_size", shared["model"]["batch_size"]),
        "eval_batches": training.get(
            "eval_batches", shared["evaluation"]["validation_batches"]
        ),
        "layer_selection": {
            key: adapter.get(key) for key in ("layers", "late_start", "late_end")
        },
        "runtime_config_sha256": sha256_file(runtime_path),
        "runtime_source": runtime["source"],
        "training_mode": runtime["training_mode"],
        "task_order": runtime.get("task_order") or [],
        "heldout_tasks": sorted(runtime.get("heldout_tasks") or []),
    }


def make_manifest(
    output_dir: Path,
    *,
    seeds: list[int],
    methods: list[str],
    k_values: list[int],
    rank_values: Sequence[int] | None = None,
    epochs: int | None = None,
    protocol: str = "sequential",
    protocols: list[str] | tuple[str, ...] | None = None,
    task_order: list[str] | tuple[str, ...] | None = None,
    heldout_tasks: list[str] | tuple[str, ...] | None = None,
    profile: str = "custom",
    runtime_config: Path = DEFAULT_RUNTIME_CONFIG,
    runtime_source: str | None = None,
    a4_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    runtime_config = Path(runtime_config).resolve()
    runtime_settings = yaml.safe_load(runtime_config.read_text(encoding="utf-8")) or {}
    runtime_source = runtime_source or runtime_settings.get("runtime", {}).get("source")
    if not runtime_source:
        raise ValueError("Specify runtime.source in YAML or --runtime-source")
    selected_protocols = tuple(protocols or (protocol,))
    a4_a3_k = (a4_inputs or {}).get("a4_a3_k")
    if a4_a3_k is not None and a4_a3_k not in k_values:
        raise ValueError("--a4-a3-k must be one of the planned A3 K values")
    if len(set(selected_protocols)) != len(selected_protocols):
        raise ValueError("protocols must be unique")
    specs = []
    base_order = tuple(task_order or ())
    orders: tuple[tuple[str, ...], ...]
    heldout_variants: tuple[tuple[str, ...], ...]
    for selected in selected_protocols:
        if selected == "commutator" and not task_order:
            raise ValueError(
                "commutator requires explicit --task-order names; the loader owns task discovery"
            )
        if selected == "heldout" and not heldout_tasks:
            raise ValueError(
                "heldout requires explicit --heldout-task names; the loader owns task discovery"
            )
        if selected == "commutator":
            orders = (base_order, tuple(reversed(base_order)))
            heldout_variants = ((),)
        else:
            orders = (base_order,)
            heldout_variants = (tuple(heldout_tasks or ()),)
        for order in orders:
            for heldout in heldout_variants:
                specs.extend(
                    expand_specs(
                        output_dir,
                        seeds=seeds,
                        methods=[method for method in methods if method != "a4"],
                        k_values=k_values,
                        rank_values=rank_values,
                        epochs=epochs,
                        protocol=selected,
                        task_order=order,
                        heldout_tasks=heldout,
                        runtime_config=runtime_config,
                        runtime_source=runtime_source,
                    )
                )
    if "a4" in methods:
        sequential_a4 = (a4_inputs or {}).get("a4_data_mode") in {
            "runtime",
            "sequential-aligned",
        }
        specs.extend(
            expand_specs(
                output_dir,
                seeds=seeds,
                methods=["a4"],
                k_values=k_values,
                rank_values=rank_values,
                epochs=epochs,
                protocol="sequential" if sequential_a4 else "a4",
                task_order=base_order,
                heldout_tasks=heldout_tasks,
                runtime_config=runtime_config,
                runtime_source=runtime_source,
                a4_inputs=a4_inputs,
            )
        )
    source = source_fingerprint(ROOT)
    run_rows = []
    for spec in specs:
        config = _materialize(spec, output_dir, epochs)
        materialized_runtime = _materialize_runtime(spec, output_dir)
        condition = _condition(
            spec, config, materialized_runtime, epochs, str(source["source_sha256"])
        )
        common = (
            _a3_a4_common(spec, config, materialized_runtime)
            if "a4" in methods and spec.method in {"a3", "a4"}
            else None
        )
        run_rows.append(
            {
                **asdict(spec),
                **({"a3_a4_common": common} if common is not None else {}),
                **({"a4_a3_k": a4_a3_k} if spec.method == "a4" else {}),
                "status": "pending",
                "requested_task_order": list(spec.task_order),
                "requested_heldout_tasks": list(spec.heldout_tasks),
                "planned_run_id": spec.run_id,
                "planned_condition_sha256": condition["condition_sha256"],
                "materialized_config": str(config),
                "materialized_runtime_config": str(materialized_runtime),
                **condition,
            }
        )
    manifest = {
        "schema": 2,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repository": str(ROOT),
        "protocols": list(selected_protocols),
        "profile": profile,
        "methods": methods,
        "seeds": seeds,
        "k_values": k_values,
        "rank_values": list(DEFAULT_RANKS if rank_values is None else rank_values),
        "epochs": epochs,
        "domains": list(base_order),
        "runtime_config": str(runtime_config),
        "runtime_source": runtime_source,
        "a4_inputs": dict(a4_inputs or {}),
        "source": source,
        "measured_metrics": list(REPORTED_METRICS),
        "runs": run_rows,
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def _update_manifest(path: Path, run_id: str, **fields: Any) -> None:
    manifest = _read_json(path)
    for run in manifest["runs"]:
        if run.get("planned_run_id", run["run_id"]) == run_id:
            run.update(fields)
            break
    else:
        raise KeyError(run_id)
    _write_json(path, manifest)


def _command(
    spec: RunSpec, config: Path, runtime_config: Path | None = None
) -> list[str]:
    if spec.method == "a4":
        if not spec.a4_warm_start:
            raise RuntimeError("A4 requires a completed A3 checkpoint as --warm-start")
        command = [
            sys.executable,
            str(RUNNERS["a4"]),
            "--data-mode",
            spec.a4_data_mode,
            "--seed",
            str(spec.seed),
            "--rank",
            str(spec.rank),
            "--config",
            str(config),
            "--output-dir",
            spec.output_dir,
            "--run-name",
            spec.run_name,
            "--warm-start",
            str(spec.a4_warm_start),
            "--patterns",
            str(spec.a4_patterns),
            "--embeddings",
            str(spec.a4_embeddings),
            "--retrieval-backend",
            spec.a4_retrieval_backend,
            "--mork-url",
            spec.a4_mork_url,
            "--retrieval-host",
            spec.a4_retrieval_host,
            "--retrieval-port",
            str(spec.a4_retrieval_port),
        ]
        if spec.a4_epochs is not None:
            command.extend(["--epochs", str(spec.a4_epochs)])
        if spec.a4_pairing is not None:
            command.extend(
                ["--benchmark-pair", str(config.with_suffix(".a3-pair.json"))]
            )
        if spec.a4_pairing is not None or spec.a4_data_mode in {
            "runtime",
            "sequential-aligned",
        }:
            command.extend(
                ["--runtime-config", str(runtime_config or spec.runtime_config)]
            )
        if spec.a4_data_mode in {"aligned", "sequential-aligned"}:
            for field in A4_ALIGNED_FIELDS:
                value = getattr(spec, field)
                if value is None:
                    raise ValueError(f"Aligned A4 requires {field}")
                command.extend(
                    ["--" + field.removeprefix("a4_").replace("_", "-"), value]
                )
            if spec.a4_data_mode == "sequential-aligned" and spec.a4_task_eval_sources:
                command.extend(["--task-eval-sources", spec.a4_task_eval_sources])
        elif spec.a4_data_mode != "runtime":
            raise ValueError(f"Unknown A4 data mode: {spec.a4_data_mode}")
        if spec.a4_retrieval_backend == "native":
            command.extend(["--native-library", str(spec.a4_native_library)])
        return command
    runtime_config = runtime_config or Path(spec.runtime_config)
    command = [
        sys.executable,
        str(RUNNERS[spec.method]),
        "--config",
        str(config),
        "--output-dir",
        spec.output_dir,
        "--run-name",
        spec.run_name,
        "--runtime-config",
        str(runtime_config),
        "--training-mode",
        "joint" if spec.protocol == "joint" else "sequential",
    ]
    if spec.method == "a3" and spec.a3_record_pairing:
        command.append("--record-a4-pairing")
    if spec.runtime_source:
        command.extend(["--runtime-source", spec.runtime_source])
    if spec.task_order:
        command.extend(["--task-order", *spec.task_order])
    for name in spec.heldout_tasks:
        command.extend(["--heldout-task", name])
    if spec.method == "a2" and spec.a2_arm is not None:
        command.extend(["--arm", spec.a2_arm])
    return command


def _valid_a3_checkpoint(path: Path, layers: list[int], hidden: int, rank: int) -> bool:
    expected = {
        f"params/layer_{layer}/{name}": shape
        for layer in layers
        for name, shape in (("A", (hidden, rank)), ("B", (rank, hidden)))
    }
    if not expected or hidden < 1 or len(set(layers)) != len(layers):
        return False
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(expected) != {
                key for key in archive.files if key.startswith("params/")
            }:
                return False
            for key, shape in expected.items():
                value = archive[key]
                if (
                    value.shape != shape
                    or not np.issubdtype(value.dtype, np.floating)
                    or not np.isfinite(value).all()
                ):
                    return False
    except (OSError, ValueError, EOFError, BadZipFile):
        return False
    return True


def _resolve_a4_warm_start(
    manifest: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    run_id = raw["run_id"]
    common = raw.get("a3_a4_common")
    if not common:
        raise RuntimeError(
            f"{run_id}: missing A3/A4 shared condition; replan the benchmark"
        )
    matches = []
    rejected = []
    for row in manifest["runs"]:
        if row.get("method") != "a3" or (row.get("seed"), row.get("rank")) != (
            common["seed"],
            common["rank"],
        ):
            continue
        candidate = row["run_id"]
        if raw.get("a4_a3_run_id") not in (None, candidate, row.get("planned_run_id")):
            continue
        if raw.get("a4_a3_k") not in (None, row.get("k")):
            continue
        expected = row.get("a3_a4_common") or {}
        different = [key for key in common if expected.get(key) != common[key]]
        if different:
            rejected.append(
                f"{candidate}: differing shared settings ({', '.join(different)})"
            )
            continue
        if row.get("status") != "complete" or not all(
            row.get(key) for key in ("run_dir", "condition_sha256", "config_sha")
        ):
            rejected.append(f"{candidate}: incomplete run or missing provenance")
            continue
        directory = Path(row["run_dir"])
        checkpoint = directory / "checkpoints/a3hybrid_final.npz"
        if not checkpoint.is_file():
            rejected.append(f"{candidate}: missing final checkpoint")
            continue
        valid, reason = validate_complete_attempt(
            directory,
            condition_sha256=row["condition_sha256"],
            config_sha256=row["config_sha"],
        )
        if not valid:
            rejected.append(f"{candidate}: {reason}")
            continue
        config_path = directory / "config.yaml"
        try:
            meta = _read_json(directory / "meta.json")
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            training, adapter = config["training"], config["adapter"]
            runtime = meta["runtime_data"]
            if not all(
                isinstance(value, dict) for value in (training, adapter, runtime)
            ):
                raise ValueError("Expected configuration and runtime mappings")
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            rejected.append(f"{candidate}: invalid recorded configuration or metadata")
            continue
        pairing = meta.get("a4_pairing")
        if not isinstance(pairing, dict):
            rejected.append(
                f"{candidate}: missing A4 pairing metadata; rerun A3 with --record-a4-pairing"
            )
            continue
        frozen = pairing.get("frozen")
        runtime_sha256 = pairing.get("runtime_sha256")
        if (
            not isinstance(frozen, dict)
            or not isinstance(frozen.get("revision"), str)
            or not frozen["revision"]
            or not isinstance(frozen.get("architecture"), dict)
            or not isinstance(frozen.get("tokenizer_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", frozen["tokenizer_sha256"])
            or not isinstance(runtime_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", runtime_sha256)
            or pairing.get("evaluation_split") != "test"
        ):
            rejected.append(
                f"{candidate}: incompatible or incomplete A4 pairing metadata"
            )
            continue
        architecture = frozen["architecture"]
        num_layers, hidden_size = meta.get("num_layers"), meta.get("hidden_size")
        layers = meta.get("adapted_layers")
        order = runtime.get("task_order")
        heldout = runtime.get("heldout_tasks", [])
        requested_order = [
            name for name in common["task_order"] if name not in common["heldout_tasks"]
        ]
        if (
            meta.get("stage") != "A3"
            or meta.get("model") != common["model"]
            or not isinstance(num_layers, int)
            or isinstance(num_layers, bool)
            or not isinstance(hidden_size, int)
            or isinstance(hidden_size, bool)
            or hidden_size < 1
            or architecture.get("num_layers") != num_layers
            or architecture.get("hidden_size") != hidden_size
            or not isinstance(layers, list)
            or not layers
            or any(
                not isinstance(layer, int)
                or isinstance(layer, bool)
                or not 0 <= layer < num_layers
                for layer in layers
            )
            or any(
                training.get(key) != common[key]
                for key in ("model", "seed", "seq_len", "batch_size", "eval_batches")
            )
            or adapter.get("rank") != common["rank"]
            or adapter.get("seed") != common["seed"]
            or any(
                adapter.get(key) != value
                for key, value in common["layer_selection"].items()
            )
            or sha256_file(directory / "provenance/materialized_runtime.yaml")
            != common["runtime_config_sha256"]
            or runtime.get("mode") != common["runtime_source"]
            or common["training_mode"] != "sequential"
            or runtime.get("training_mode") != common["training_mode"]
            or runtime.get("sequence_length") != common["seq_len"]
            or runtime.get("batch_size") != common["batch_size"]
            or not isinstance(heldout, list)
            or not all(isinstance(task, str) for task in heldout)
            or sorted(heldout) != common["heldout_tasks"]
            or not isinstance(order, list)
            or not order
            or order != row.get("task_order")
            or (requested_order and order != requested_order)
        ):
            rejected.append(
                f"{candidate}: incompatible or missing realized configuration"
            )
            continue
        if not _valid_a3_checkpoint(checkpoint, layers, hidden_size, common["rank"]):
            rejected.append(f"{candidate}: invalid final checkpoint parameters")
            continue
        try:
            checkpoint_sha256 = sha256_file(checkpoint)
            recorded_sha256 = (
                checkpoint.with_suffix(".npz.sha256")
                .read_text(encoding="utf-8")
                .strip()
            )
        except (OSError, ValueError):
            rejected.append(
                f"{candidate}: missing or unreadable checkpoint SHA-256 sidecar"
            )
            continue
        if recorded_sha256 != checkpoint_sha256:
            rejected.append(f"{candidate}: final checkpoint SHA-256 sidecar mismatch")
            continue
        matches.append(
            {
                "run_id": candidate,
                "condition_sha256": row["condition_sha256"],
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_sha256,
                "residual_config_sha256": sha256_file(config_path),
                "common": common,
                "common_sha256": fingerprint(common),
                "runtime_data_sha256": runtime_sha256,
                "task_order": order,
                "layers": layers,
                "frozen": frozen,
            }
        )
    if len(matches) > 1:
        ids = ", ".join(match["run_id"] for match in matches)
        raise RuntimeError(
            f"{run_id}: ambiguous compatible A3 runs ({ids}); select --a4-a3-k or set a4_a3_run_id in the manifest"
        )
    if not matches:
        details = (
            "; ".join(rejected)
            or "no A3 run has the requested seed, rank and selection"
        )
        raise RuntimeError(f"{run_id}: no compatible completed A3 run: {details}")
    return matches[0]


def _run_a4_post_eval(
    *,
    output_dir: Path,
    run_id: str,
    run_dir: Path,
    probes: Path,
    native_library: Path | None,
    skip_latency: bool,
) -> Path:
    """Run optional A4 diagnostics outside immutable A4 training artifacts."""
    destination = output_dir / "a4_post_eval" / run_id
    destination.mkdir(parents=True, exist_ok=True)
    commands = [
        (
            "retrieval",
            [
                sys.executable,
                "-m",
                "metrics.a4",
                "measure-retrieval",
                str(run_dir),
                "--probes",
                str(probes),
                "--output",
                str(destination / "retrieval"),
            ],
        ),
        (
            "representation",
            [
                sys.executable,
                "-m",
                "metrics.a4",
                "measure-representation",
                str(run_dir),
                "--probes",
                str(probes),
                "--output",
                str(destination / "representation"),
            ],
        ),
    ]
    if not skip_latency:
        commands.append(
            (
                "latency",
                [
                    sys.executable,
                    "-m",
                    "metrics.a4",
                    "measure-latency",
                    str(run_dir),
                    "--output",
                    str(destination / "latency"),
                ],
            )
        )
    for name, command in commands:
        target = destination / name
        result = target / "result.json"
        if result.is_file():
            try:
                payload = _read_json(result)
            except (OSError, ValueError, TypeError):
                payload = {}
            if payload.get("status") == "completed":
                continue
        if native_library is not None and name in {"retrieval", "representation"}:
            command.extend(["--native-library", str(native_library)])
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            _write_json(
                target / "failure.json",
                {
                    "status": "failed",
                    "command": command,
                    "returncode": completed.returncode,
                    "reason": (
                        completed.stderr.strip()
                        or completed.stdout.strip()
                        or "A4 post-hoc evaluation failed without output."
                    ),
                },
            )
    return destination


def train_manifest(
    output_dir: Path,
    *,
    resume: bool = True,
    epochs: int | None = None,
    a4_post_eval: bool = False,
    a4_probes: Path | None = None,
    a4_native_library: Path | None = None,
    a4_skip_latency: bool = False,
) -> None:
    manifest_path = output_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    config_root = output_dir
    planned_source_sha = str(manifest.get("source", {}).get("source_sha256", ""))
    for run_index, raw in enumerate(manifest["runs"], start=1):
        current_source = source_fingerprint(ROOT)
        if planned_source_sha and current_source["source_sha256"] != planned_source_sha:
            raise RuntimeError(
                "Repository source changed after planning; create a new manifest before training."
            )
        spec = RunSpec(
            method=raw["method"],
            seed=raw["seed"],
            protocol=raw["protocol"],
            run_id=raw.get("planned_run_id", raw["run_id"]),
            config=raw["config"],
            output_dir=raw["output_dir"],
            run_name=raw["run_name"],
            k=raw.get("k"),
            rank=raw.get("rank", 16),
            runtime_source=raw.get("runtime_source", BENCHMARK_RUNTIME_SOURCE),
            runtime_config=raw.get("runtime_config", str(DEFAULT_RUNTIME_CONFIG)),
            task_order=tuple(
                raw.get("requested_task_order", raw.get("task_order", ()))
            ),
            heldout_tasks=tuple(
                raw.get("requested_heldout_tasks", raw.get("heldout_tasks", ()))
            ),
            a2_arm=raw.get("a2_arm", "full" if raw["method"] == "a2" else None),
            a3_record_pairing=raw["method"] == "a3" and bool(raw.get("a3_a4_common")),
            a4_data_mode=raw.get("a4_data_mode", "aligned"),
            a4_arm=raw.get("a4_arm", "full"),
            a4_train_sources=raw.get("a4_train_sources"),
            a4_validation_sources=raw.get("a4_validation_sources"),
            a4_alignment_labels=raw.get("a4_alignment_labels"),
            a4_patterns=raw.get("a4_patterns"),
            a4_embeddings=raw.get("a4_embeddings"),
            a4_test_sources=raw.get("a4_test_sources"),
            a4_task_eval_sources=raw.get("a4_task_eval_sources"),
            a4_retrieval_backend=raw.get("a4_retrieval_backend", "native"),
            a4_native_library=raw.get("a4_native_library"),
            a4_mork_url=raw.get("a4_mork_url") or _default_a4_mork_url(),
            a4_retrieval_host=raw.get("a4_retrieval_host", "127.0.0.1"),
            a4_retrieval_port=int(raw.get("a4_retrieval_port", 19091)),
        )
        effective_epochs = epochs if epochs is not None else manifest.get("epochs")
        if spec.method == "a4":
            pairing = _resolve_a4_warm_start(_read_json(manifest_path), raw)
            spec = replace(
                spec,
                a4_warm_start=pairing["checkpoint"],
                a4_pairing=pairing,
                a4_epochs=effective_epochs,
            )
        config = _materialize(
            spec,
            config_root,
            effective_epochs,
        )
        runtime_config = _materialize_runtime(spec, config_root)
        condition = _condition(
            spec,
            config,
            runtime_config,
            effective_epochs,
            str(current_source["source_sha256"]),
        )
        if (
            spec.method == "a4"
            and raw.get("a4_input_sha256", {}) != condition["a4_input_sha256"]
        ):
            raise RuntimeError(
                f"{spec.run_id}: A4 input artifacts changed after planning"
            )
        config_sha = sha256_file(config)
        previous_run = Path(raw["run_dir"]) if raw.get("run_dir") else None
        if resume and previous_run is not None:
            reusable, reason = validate_complete_attempt(
                previous_run,
                condition_sha256=raw.get(
                    "condition_sha256", condition["condition_sha256"]
                ),
                config_sha256=config_sha,
            )
            if condition["condition_sha256"] != raw.get(
                "planned_condition_sha256", condition["condition_sha256"]
            ):
                reusable, reason = (
                    False,
                    "requested runtime or training condition changed",
                )
            if reusable:
                if (
                    a4_post_eval
                    and spec.method == "a4"
                    and spec.a4_data_mode in {"aligned", "sequential-aligned"}
                    and a4_probes is not None
                ):
                    post_eval_dir = _run_a4_post_eval(
                        output_dir=output_dir,
                        run_id=spec.run_id,
                        run_dir=previous_run,
                        probes=a4_probes,
                        native_library=a4_native_library,
                        skip_latency=a4_skip_latency,
                    )
                    _update_manifest(
                        manifest_path,
                        spec.run_id,
                        a4_post_eval_dir=str(post_eval_dir),
                    )
                _update_manifest(
                    manifest_path,
                    spec.run_id,
                    status="complete",
                    results=str(previous_run / "results.json"),
                    resume_validation="verified",
                )
                continue
            raw["resume_rejection"] = reason

        attempts_root = Path(spec.output_dir)
        attempt_name = next_attempt_name(attempts_root)
        attempt_spec = replace(spec, run_name=attempt_name)
        run_dir = attempts_root / attempt_name
        results = run_dir / "results.json"
        _update_manifest(
            manifest_path,
            spec.run_id,
            status="running",
            materialized_config=str(config),
            materialized_runtime_config=str(runtime_config),
            config_sha=config_sha,
            run_name=attempt_name,
            run_dir=str(run_dir),
            planned_condition_sha256=condition["condition_sha256"],
            **condition,
            **(
                {"a4_warm_start": spec.a4_warm_start, "a4_epochs": spec.a4_epochs}
                if spec.method == "a4"
                else {}
            ),
            started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        log_path = output_dir / "logs" / f"{spec.run_id}-{attempt_name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"Training {run_index}/{len(manifest['runs'])}: {spec.run_id}\nLog: {log_path}",
            flush=True,
        )
        if spec.a4_pairing is not None:
            _write_json(config.with_suffix(".a3-pair.json"), spec.a4_pairing)
        run_start = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                _command(attempt_spec, config, runtime_config),
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        run_wall_time_s = time.perf_counter() - run_start
        if run_dir.is_dir():
            run_log = run_dir / "logs" / "stdout.log"
            run_log.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, run_log)
        if completed.returncode != 0:
            internal_log = run_dir / "logs" / "stdout.log"
            _update_manifest(
                manifest_path,
                spec.run_id,
                status="failed",
                returncode=completed.returncode,
                run_wall_time_s=run_wall_time_s,
                log=str(internal_log if internal_log.is_file() else log_path),
                run_dir=str(run_dir),
            )
            try:
                log_tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                        -40:
                    ]
                )
            except OSError as exc:
                log_tail = f"Unable to read failure log: {exc}"
            raise RuntimeError(
                f"{spec.run_id} failed with exit code {completed.returncode}; "
                f"see {log_path}\n\nLast log lines:\n{log_tail}"
            )
        if not results.is_file():
            raise RuntimeError(
                f"{spec.run_id} exited successfully but wrote no results.json"
            )
        provenance_dir = run_dir / "provenance"
        provenance_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config, provenance_dir / "materialized_stage.yaml")
        shutil.copy2(runtime_config, provenance_dir / "materialized_runtime.yaml")
        meta = _read_json(run_dir / "meta.json")
        a4_result_fields = {}
        if spec.method == "a4":
            expected_mode = {
                "aligned": "standalone_aligned",
                "runtime": "runtime_sequential",
                "sequential-aligned": "sequential_aligned",
            }[spec.a4_data_mode]
            result = _read_json(results)
            if (
                meta.get("a3_pairing") != spec.a4_pairing
                or result.get("a3_pairing") != spec.a4_pairing
                or meta.get("seed") != spec.seed
                or meta.get("rank") != spec.rank
                or meta.get("warm_start_sha256") != condition["a4_warm_start_sha256"]
                or meta.get("residual_config_sha256")
                != condition["a4_residual_config_sha256"]
                or result.get("mode") != expected_mode
                or result.get("seed") != spec.seed
            ):
                raise RuntimeError(
                    f"{spec.run_id}: A4 results differ from the requested condition"
                )
            checkpoints = result["checkpoints"]
            for checkpoint in checkpoints:
                if not (run_dir / checkpoint).is_file():
                    raise RuntimeError(
                        f"{spec.run_id}: missing A4 checkpoint {checkpoint}"
                    )
            a4_result_fields = {
                "checkpoints": checkpoints,
                "validation_scope": result.get("validation_scope"),
                "task_epochs": result.get("task_epochs"),
            }
        if spec.method == "a4" and spec.a4_data_mode == "aligned":
            realized_id = spec.run_id
        else:
            realized_order = (meta.get("runtime_data") or {}).get(
                "task_order"
            ) or meta.get("task_order")
            if not realized_order:
                raise RuntimeError(
                    f"{spec.run_id}: meta.json has no runtime_data.task_order or task_order"
                )
            realized_id = spec.run_id + "-tasks-" + fingerprint(realized_order)[:12]
            condition["task_order"] = list(realized_order)
            condition["heldout_tasks"] = sorted(
                (meta.get("runtime_data") or {}).get(
                    "heldout_tasks", spec.heldout_tasks
                )
            )
        condition.pop("condition_sha256", None)
        condition["condition_sha256"] = fingerprint(condition)
        _update_manifest(
            manifest_path, spec.run_id, realized_run_id=realized_id, **condition
        )
        completed_manifest = _read_json(manifest_path)
        completed_manifest["domains"] = list(
            dict.fromkeys(
                name
                for row in completed_manifest["runs"]
                for name in row.get("task_order", [])
            )
        )
        _write_json(manifest_path, completed_manifest)
        completion_spec = {
            **condition,
            "run_id": realized_id,
            "attempt": attempt_name,
            "config_sha256": config_sha,
            "runtime_config_sha256": sha256_file(runtime_config),
            "source": current_source,
        }
        finalize_attempt(run_dir, completion_spec)
        _update_manifest(
            manifest_path,
            spec.run_id,
            status="complete",
            returncode=0,
            run_wall_time_s=run_wall_time_s,
            results=str(results),
            materialized_config=str(provenance_dir / "materialized_stage.yaml"),
            materialized_runtime_config=str(
                provenance_dir / "materialized_runtime.yaml"
            ),
            log=str(run_dir / "logs" / "stdout.log"),
            run_dir=str(run_dir),
            finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **a4_result_fields,
        )
        if (
            a4_post_eval
            and spec.method == "a4"
            and spec.a4_data_mode in {"aligned", "sequential-aligned"}
            and a4_probes is not None
        ):
            post_eval_dir = _run_a4_post_eval(
                output_dir=output_dir,
                run_id=spec.run_id,
                run_dir=run_dir,
                probes=a4_probes,
                native_library=a4_native_library,
                skip_latency=a4_skip_latency,
            )
            _update_manifest(
                manifest_path,
                spec.run_id,
                a4_post_eval_dir=str(post_eval_dir),
            )
        completed_manifest = _read_json(manifest_path)
        for row in completed_manifest["runs"]:
            if row.get("planned_run_id") == spec.run_id:
                row["run_id"] = realized_id
        _write_json(manifest_path, completed_manifest)


def _result_record(raw: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    if run.get("method") == "a4":
        mode = raw.get("mode")
        sequential = mode in {"runtime_sequential", "sequential_aligned"}
        runtime = mode == "runtime_sequential"
        data_mode = {
            "runtime_sequential": "runtime",
            "sequential_aligned": "sequential-aligned",
            "standalone_aligned": "aligned",
        }.get(str(mode), run.get("a4_data_mode", "aligned"))
        history = raw.get("after_task", [])
        validation = (
            (history[-1] if history else {})
            if sequential
            else {"a4": raw.get("validation", {})}
        )
        test = raw.get("test", {}) if sequential else {"a4": raw.get("test", {})}
        forgetting = raw.get("mean_forgetting", [])
        mean_seen = raw.get("mean_seen_loss")
        mean_seen_final = (
            _mean_finite([mean_seen[-1]])
            if isinstance(mean_seen, list) and mean_seen
            else (
                _mean_finite([mean_seen]) if not isinstance(mean_seen, list) else None
            )
        )
        shared_entry = validation.get("shared_validation") if sequential else None
        if isinstance(shared_entry, Mapping) or (
            sequential and "shared_validation" in validation
        ):
            validation_loss = (
                _mean_finite([shared_entry.get("loss")])
                if isinstance(shared_entry, Mapping)
                else None
            )
            if validation_loss is None:
                validation_ppl = None
            else:
                shared_ppl = (
                    _mean_finite([shared_entry.get("ppl")])
                    if isinstance(shared_entry, Mapping)
                    else None
                )
                use_shared_ppl = shared_ppl is not None and (
                    mode == "sequential_aligned" or len(validation) > 1
                )
                validation_ppl = (
                    shared_ppl if use_shared_ppl else math.exp(validation_loss)
                )
        else:
            validation_loss = _mean_finite(
                [row.get("loss") for row in validation.values()]
            )
            validation_ppl = (
                math.exp(validation_loss)
                if sequential and validation_loss is not None
                else validation.get("a4", {}).get("ppl")
            )
        test_loss = _mean_finite([row.get("loss") for row in test.values()])
        backward_transfer = _mean_finite([raw.get("backward_transfer_ce")])
        if backward_transfer is None and sequential:
            backward_transfer = _backward_transfer_from_loss_matrix(
                raw.get("loss_matrix"),
                protocol="sequential",
                validation_scope=raw.get("validation_scope"),
            )
        return {
            "run_id": run["run_id"],
            "method": "a4",
            "seed": raw.get("seed", run["seed"]),
            "k": None,
            "rank": run.get("rank", 16),
            "protocol": "sequential" if sequential else "a4",
            "a4_mode": mode,
            "a4_data_mode": data_mode,
            "a4_arm": run.get("a4_arm") or ("ce_only" if runtime else "full"),
            "runtime_source": run.get("runtime_source"),
            "validation_scope": raw.get("validation_scope"),
            "task_order": raw.get("task_order", []),
            "heldout_tasks": run.get("heldout_tasks", []),
            "condition_sha256": run.get("condition_sha256"),
            "domains": list(validation),
            "final_mean_loss": validation_loss,
            "final_mean_ppl": validation_ppl,
            "final_test_mean_loss": test_loss,
            "final_test_mean_ppl": (
                math.exp(test_loss)
                if sequential and test_loss is not None
                else test.get("a4", {}).get("ppl")
            ),
            "loss_matrix": raw.get("loss_matrix", []),
            "perplexity_matrix": raw.get("perplexity_matrix", []),
            "mean_forgetting": forgetting[-1] if forgetting else None,
            "mean_seen_loss": mean_seen_final,
            "mean_seen_loss_history": (
                mean_seen if isinstance(mean_seen, list) else None
            ),
            "backward_transfer_ce": backward_transfer,
            "after_task": history,
            "initial": raw.get("initial", {}),
            "task_epochs": raw.get("task_epochs", {}),
            "task_metrics": raw.get("task_metrics", {}),
            "checkpoints": raw.get("checkpoints", []),
            "frozen_a3_baseline": raw.get("frozen_a3_baseline", {}),
            "a3_pairing": raw.get("a3_pairing"),
            "steps": raw.get("updates"),
            "tokens": sum(row.get("tokens", 0) for row in validation.values()) or None,
            "mean_step_time": raw.get("training_step_mean_ms"),
            "run_wall_time_s": _mean_finite([run.get("run_wall_time_s")]),
            "nonfinite_updates": 0,
            "params_unchanged": raw.get("frozen", {}).get("params_unchanged"),
            "results": run.get("results"),
            "heldout_transfer": None,
        }
    test = raw.get("test", {})
    domains = raw.get("domains", [])
    losses = raw.get("loss", [])
    final_losses = losses[-1] if losses else []
    perplexities = raw.get("ppl", [])
    base_losses = raw.get("base_loss", [])
    final_mean_loss = sum(final_losses) / len(final_losses) if final_losses else None
    base_mean_loss = sum(base_losses) / len(base_losses) if base_losses else None
    final_improvement = {
        str(name): float(base) - float(loss)
        for name, base, loss in zip(domains, base_losses, final_losses, strict=False)
    } or None
    return {
        "run_id": run["run_id"],
        "method": run["method"],
        "seed": run["seed"],
        "k": run.get("k"),
        "rank": run.get("rank", 16),
        "protocol": run.get("protocol", "sequential"),
        "task_order": run.get("task_order", []),
        "heldout_tasks": run.get("heldout_tasks", []),
        "condition_sha256": run.get("condition_sha256"),
        "domains": domains,
        "final_mean_loss": final_mean_loss,
        "domain_loss_improvement": final_improvement,
        "loss_improvement": (
            base_mean_loss - final_mean_loss
            if base_mean_loss is not None
            and final_mean_loss is not None
            and len(base_losses) == len(final_losses)
            else None
        ),
        "final_mean_ppl": (
            math.exp(final_mean_loss) if final_mean_loss is not None else None
        ),
        "final_test_mean_loss": (
            sum(float(row["loss"]) for row in test.values()) / len(test)
            if test
            else None
        ),
        "final_test_mean_ppl": (
            math.exp(sum(float(row["loss"]) for row in test.values()) / len(test))
            if test
            else None
        ),
        "loss_matrix": losses,
        "perplexity_matrix": perplexities,
        "mean_forgetting": (
            raw.get("mean_forgetting", [])[-1] if raw.get("mean_forgetting") else None
        ),
        "backward_transfer_ce": (
            _mean_finite([raw.get("backward_transfer_ce")])
            if _mean_finite([raw.get("backward_transfer_ce")]) is not None
            else _backward_transfer_from_loss_matrix(
                losses,
                protocol=run.get("protocol", "sequential"),
                validation_scope=raw.get("validation_scope"),
            )
        ),
        "steps": raw.get("steps"),
        "tokens": raw.get("tokens"),
        "mean_step_time": raw.get("mean_step_time"),
        "params_unchanged": raw.get("params_unchanged"),
        "results": run.get("results"),
        "heldout_transfer": {
            name: float(test[name]["base_loss"]) - float(test[name]["loss"])
            for name in run.get("heldout_tasks", [])
            if name in test
        }
        or None,
    }


def _rank_sweep_key(record: dict[str, Any]) -> tuple[Any, ...]:
    key = (
        record["method"],
        record["seed"],
        record.get("k"),
        record.get("protocol"),
        tuple(record.get("task_order", ())),
        tuple(record.get("heldout_tasks", ())),
    )
    if record["method"] == "a4":
        return (
            *key,
            record.get("a4_data_mode"),
            record.get("a4_arm"),
            record.get("a4_rank_condition_sha256"),
        )
    return (*key, record.get("runtime_data_sha256"))


def evaluate_manifest(output_dir: Path) -> dict[str, Any]:
    manifest = _read_json(output_dir / "manifest.json")
    records = []
    fingerprints = {}
    for run in manifest["runs"]:
        result_path = Path(run.get("results", ""))
        if not result_path.is_file():
            continue
        config_path = Path(run.get("materialized_config", run["config"]))
        config_bytes = config_path.read_bytes()
        fingerprints[run["run_id"]] = _sha256(config_bytes)
        if manifest.get("schema", 1) >= 2:
            run_dir = Path(run.get("run_dir", result_path.parent))
            valid, reason = validate_complete_attempt(
                run_dir,
                condition_sha256=str(run.get("condition_sha256", "")),
                config_sha256=sha256_file(config_path),
            )
            if not valid:
                records.append(
                    {
                        "run_id": run["run_id"],
                        "method": run["method"],
                        "seed": run["seed"],
                        "rank": run.get("rank", 16),
                        "k": run.get("k"),
                        "protocol": run.get("protocol"),
                        "status": "invalid",
                        "reason": reason,
                    }
                )
                continue
        raw_result = _read_json(result_path)
        record = _result_record(raw_result, run)
        meta_path = result_path.parent / "meta.json"
        if meta_path.is_file():
            meta = _read_json(meta_path)
            record["trainable_params"] = meta.get("trainable_params")
            record["trainable_params_by_group"] = meta.get("trainable_params_by_group")
            if isinstance(meta.get("runtime_data"), dict):
                record["task_order"] = meta["runtime_data"].get(
                    "task_order", record["task_order"]
                )
                record["runtime_data_sha256"] = _config_fingerprint(
                    meta["runtime_data"]
                )
        try:
            evaluation_run = {
                **run,
                "task_order": record["task_order"],
                "evaluation_output_dir": str(
                    output_dir / "evaluation_artifacts" / run["run_id"]
                ),
                "a4_post_eval_dir": run.get(
                    "a4_post_eval_dir",
                    str(
                        output_dir
                        / "a4_post_eval"
                        / run.get("planned_run_id", run["run_id"])
                    ),
                ),
            }
            deployed = _load_deployed_metrics(evaluation_run, raw_result)
            record["deployed_evaluation"] = deployed
            improvement = deployed.get("validation_improvement", {})
            if record["method"] == "a4" and improvement.get("status") == "measured":
                record["a4_rank_condition_sha256"] = improvement[
                    "matched_condition_sha256"
                ]
                record["loss_improvement"] = improvement["loss_improvement"]
                record["domain_loss_improvement"] = improvement[
                    "domain_loss_improvement"
                ]
            evaluation_dir = Path(evaluation_run["evaluation_output_dir"])
            if evaluation_dir.is_dir():
                record["evaluation_artifacts"] = {
                    path.relative_to(evaluation_dir).as_posix(): sha256_file(path)
                    for path in sorted(evaluation_dir.rglob("*"))
                    if path.is_file()
                }
        except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
            record["deployed_evaluation"] = {
                "status": "unavailable",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        records.append(record)
    by_group: dict[tuple[Any, ...], dict[int, float]] = {}
    by_group_domain: dict[tuple[Any, ...], dict[str, dict[int, float]]] = {}
    for record in records:
        if record.get("status") == "invalid":
            continue
        group_key = _rank_sweep_key(record)
        if not group_key[-1]:
            continue
        loss = record.get("loss_improvement")
        if loss is not None:
            by_group.setdefault(group_key, {})[record["rank"]] = loss
        for name, value in (record.get("domain_loss_improvement") or {}).items():
            by_group_domain.setdefault(group_key, {}).setdefault(name, {})[
                record["rank"]
            ] = value
    for record in records:
        if record.get("status") == "invalid":
            continue
        group_key = _rank_sweep_key(record)
        detail = _compressibility_detail(by_group.get(group_key, {}))
        record["compressibility_status"] = detail["status"]
        record["compressibility_detail"] = {
            k: v for k, v in detail.items() if k != "curve"
        }
        record["residual_compressibility"] = (
            {str(rank): float(v) for rank, v in detail["curve"].items()}
            if detail["curve"]
            else None
        )
        per_domain = {}
        for name, deltas in by_group_domain.get(group_key, {}).items():
            d = _compressibility_detail(deltas)
            per_domain[name] = {
                "status": d["status"],
                "reference_improvement": d["reference_improvement"],
                "curve": (
                    {str(r): float(v) for r, v in d["curve"].items()}
                    if d["curve"]
                    else None
                ),
            }
        record["residual_compressibility_by_domain"] = per_domain or None
    failed_rows = [row for row in manifest["runs"] if row.get("status") == "failed"]
    failed_by_method: dict[str, int] = {}
    for row in failed_rows:
        method = str(row.get("method", "unknown"))
        failed_by_method[method] = failed_by_method.get(method, 0) + 1
    evaluation = {
        "schema": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "domains": manifest.get("domains", []),
        # A saved manifest may predate a metric replacement. Describe this
        # evaluation, without rewriting the immutable training plan.
        "measured_metrics": list(REPORTED_METRICS),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "config_fingerprints": fingerprints,
        "records": records,
        "completed_runs": sum(row.get("status") != "invalid" for row in records),
        "invalid_runs": sum(row.get("status") == "invalid" for row in records),
        "failed_runs": len(failed_rows),
        "failed_runs_by_method": failed_by_method,
        "planned_runs": len(manifest["runs"]),
    }
    _write_json(output_dir / "evaluation.json", evaluation)
    return evaluation


def _numeric_values(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float) and math.isfinite(float(value)):
        return [float(value)]
    if isinstance(value, dict):
        values: list[float] = []
        for item in value.values():
            values.extend(_numeric_values(item))
        return values
    if isinstance(value, list | tuple):
        values = []
        for item in value:
            values.extend(_numeric_values(item))
        return values
    return []


def _report_metric_value(record: dict[str, Any], metric: str, rank: int) -> list[float]:
    if record.get("status") == "invalid":
        return []
    fields = {
        "validation_loss": "final_mean_loss",
        "perplexity": "final_mean_ppl",
        "test_loss": "final_test_mean_loss",
        "test_perplexity": "final_test_mean_ppl",
        "forgetting": "mean_forgetting",
        "backward_transfer": "backward_transfer_ce",
    }
    deployed = record.get("deployed_evaluation", {})
    representation = deployed.get("representation", {})
    value: Any
    if metric == "backward_transfer":
        value = (
            None
            if record.get("protocol") == "joint"
            or record.get("validation_scope") == "shared"
            else _mean_finite([record.get("backward_transfer_ce")])
        )
        if value is None:
            value = _backward_transfer_from_loss_matrix(
                record.get("loss_matrix"),
                protocol=record.get("protocol"),
                validation_scope=record.get("validation_scope"),
            )
    elif metric in fields:
        value = record.get(fields[metric])
    elif record.get("method") == "a4" and metric in {
        "domain_kl",
        "token_accuracy",
    }:
        value = deployed.get("a4", {}).get("symbolic", {}).get(metric)
    elif metric == "residual_compressibility":
        value = (record.get(metric) or {}).get(str(rank))
    elif metric == "residual_direction_redundancy":
        value = representation.get(metric)
        if record.get("method") == "a4":
            directions = _numeric_values((value or {}).get("layers"))
            value = _mean_finite(directions)
    elif metric in AUDIT_METRICS:
        audit = deployed.get("ablation_fidelity", {})
        field = "mae" if metric == "ablation_mae" else "spearman"
        value = audit.get(field) if audit.get("status") == "measured" else None
    elif metric == "task_gradient_conflict":
        value = representation.get(metric, {}).get("mean")
    elif metric in {"domain_kl", "token_accuracy", "calibration"}:
        field = {
            "domain_kl": "kl",
            "token_accuracy": "token_accuracy",
            "calibration": "ece",
        }[metric]
        value = [
            row.get(field)
            for row in deployed.get("domains", {}).values()
            if row.get("status") == "measured"
        ]
    else:
        value = deployed.get("a4", {}).get("symbolic", {}).get(metric)
    return _numeric_values(value)


def measurement_reason(record: dict[str, Any], metric: str) -> str:
    if record.get("status") == "invalid":
        return str(record.get("reason", "invalid run artifacts"))
    if metric in AUDIT_METRICS:
        audit = record.get("deployed_evaluation", {}).get("ablation_fidelity", {})
        return str(
            (audit.get("spearman_reason") if metric == "ablation_spearman" else None)
            or audit.get("reason")
            or record.get("deployed_evaluation", {}).get("reason")
            or "No paired predictor/ablation measurements saved; rerun checkpoint eval."
        )
    if metric == "residual_compressibility":
        if record.get("method") == "a4":
            reason = (
                record.get("deployed_evaluation", {})
                .get("validation_improvement", {})
                .get("reason")
            )
            if reason:
                return str(reason)
        return (
            "Requires a matched rank sweep with positive reference improvement: "
            + str(record.get("compressibility_status", "unavailable"))
        )
    if metric == "forgetting" and record.get("validation_scope") == "shared":
        return "Shared ROCStories validation measures CE/PPL after each task."
    if metric == "backward_transfer":
        if record.get("validation_scope") == "shared":
            return (
                "Shared ROCStories validation measures CE/PPL after each task "
                "without per-task matrices for backward transfer."
            )
        if record.get("protocol") == "joint":
            return "Joint protocol has no sequential task order for backward transfer."
        if record.get("a4_mode") == "standalone_aligned" or (
            record.get("method") == "a4" and record.get("a4_data_mode") == "aligned"
        ):
            return "Standalone single-task A4 has no sequential task matrix."
        task_names = record.get("task_order") or record.get("domains") or ()
        _, missing_reason = _backward_transfer_missing_task(
            record.get("loss_matrix"), task_names
        )
        if missing_reason is not None:
            return missing_reason
        return (
            "Requires a sequential multi-task validation loss matrix (T >= 2) "
            "with distinct task splits."
        )
    if metric.startswith("a4_"):
        a4_eval = record.get("deployed_evaluation", {}).get("a4", {})
        if metric in {
            "a4_step_mean_ms",
            "a4_cpu_index_mean_ms",
            "a4_communication_mean_ms",
            "a4_transfer_only_mean_ms",
            "a4_full_bridge_p95_ms",
            "a4_communication_p95_ms",
        }:
            return str(
                a4_eval.get("latency_reason")
                or a4_eval.get("symbolic_reason")
                or "Latency measurement was not recorded."
            )
        return str(
            a4_eval.get("symbolic_reason")
            or "A4 symbolic measurement was not recorded."
        )
    return str(
        record.get("deployed_evaluation", {})
        .get("representation", {})
        .get(metric, {})
        .get("reason")
        or record.get("deployed_evaluation", {}).get("reason")
        or "Required measurement absent or insufficient held-out data."
    )


def resolve_report_dir(value: Path | str | None = None) -> Path:
    path = Path(value or GENERATED_REPORT_PREFIX)
    destination = (path if path.is_absolute() else ROOT / path).resolve()
    if destination == ROOT or destination in ROOT.parents:
        raise ValueError(
            "Report directory must not be the repository root or its ancestor"
        )
    return destination


def a4_comparison_groups(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if row.get("method") != "a4" or row.get("status") == "invalid":
            continue
        mode = row.get("a4_data_mode")
        label = f"A4 {mode} {row['a4_arm']} r{row['rank']}" if mode else "A4"
        groups.setdefault(label, []).append(row)
    return groups


def metric_values_for_record(
    record: dict[str, Any], metric: str, rank: int
) -> list[float]:
    """Public read-only metric extraction shared by reports and visualizations."""
    return _report_metric_value(record, metric, rank)


def select_a3_k(
    records: list[dict[str, Any]],
    *,
    protocol: str,
    rank: int,
    order: tuple[str, ...],
    heldout: tuple[str, ...],
) -> dict[str, Any]:
    """Apply the report's validation-loss A3 K-selection rule."""
    candidates: dict[int, dict[tuple[int, str], float]] = {}
    for row in records:
        if (
            row.get("method") == "a3"
            and row.get("protocol") == protocol
            and row.get("rank", 16) == rank
            and tuple(row.get("task_order", ())) == order
            and tuple(row.get("heldout_tasks", ())) == heldout
            and row.get("k") is not None
            and row.get("final_mean_loss") is not None
            and isinstance(row.get("runtime_data_sha256"), str)
            and row.get("runtime_data_sha256")
        ):
            key = (int(row["seed"]), row["runtime_data_sha256"])
            group = candidates.setdefault(int(row["k"]), {})
            if key in group:
                raise ValueError(
                    f"duplicate A3 K-selection run for K={row['k']}, seed={key[0]}"
                )
            value = float(row["final_mean_loss"])
            if math.isfinite(value):
                group[key] = value
    common = (
        set.intersection(*(set(values) for values in candidates.values()))
        if candidates
        else set()
    )
    means = (
        {
            k: float(np.mean([values[key] for key in sorted(common)]))
            for k, values in candidates.items()
        }
        if common
        else {}
    )
    selected = min(means, key=lambda value: (means[value], value)) if means else None
    return {
        "selected_k": selected,
        "mean_validation_loss_by_k": means,
        "matched_seeds": sorted(seed for seed, _ in common),
        "rule": "lowest mean validation loss on seeds with matching data across all K values; smaller K breaks ties",
    }


@dataclass(frozen=True)
class HeadlineCohort:
    protocol: str
    rank: int
    order: tuple[str, ...]
    heldout: tuple[str, ...]
    selected_k: int | None
    selection: dict[str, Any]
    records: dict[str, tuple[dict[str, Any], ...]]
    matched_seeds: tuple[int, ...]


def _read_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _condition_key(
    record: Mapping[str, Any],
) -> tuple[str, int, tuple[str, ...], tuple[str, ...]]:
    return (
        str(record.get("protocol", "sequential")),
        int(record.get("rank", 16)),
        tuple(record.get("task_order", ())),
        tuple(record.get("heldout_tasks", ())),
    )


def _select_headline_cohort(
    records: Sequence[dict[str, Any]], report_rank: int
) -> HeadlineCohort | None:
    valid = [record for record in records if record.get("status") != "invalid"]
    conditions = sorted({_condition_key(record) for record in valid})
    candidates = []
    for condition in conditions:
        protocol, rank, order, heldout = condition
        methods = {
            str(record.get("method"))
            for record in valid
            if _condition_key(record) == condition
        }
        if {"a1", "a2", "a3"} <= methods:
            candidates.append(condition)
    if not candidates:
        return None

    def preference(condition):
        protocol, rank, order, heldout = condition
        return (
            protocol != "sequential",
            bool(heldout),
            rank != report_rank,
            -rank,
            protocol,
            order,
            heldout,
        )

    protocol, rank, order, heldout = min(candidates, key=preference)
    selection = select_a3_k(
        valid,
        protocol=protocol,
        rank=rank,
        order=order,
        heldout=heldout,
    )
    selected_k = selection["selected_k"]
    comparison_methods = ("a1", "a2", "a3")
    method_records = {}
    for method in comparison_methods:
        rows = [
            record
            for record in valid
            if record.get("method") == method
            and _condition_key(record) == (protocol, rank, order, heldout)
            and (method != "a3" or record.get("k") == selected_k)
        ]
        method_records[method] = tuple(rows)
    seed_sets = [
        {int(row["seed"]) for row in method_records[m]} for m in comparison_methods
    ]
    common = set.intersection(*seed_sets) if all(seed_sets) else set()
    matched = []
    for seed in sorted(common):
        fingerprints = {
            row.get("runtime_data_sha256")
            for method in comparison_methods
            for row in method_records[method]
            if int(row["seed"]) == seed
        }
        if (
            len(fingerprints) == 1
            and None not in fingerprints
            and "" not in fingerprints
        ):
            matched.append(seed)
    return HeadlineCohort(
        protocol=protocol,
        rank=rank,
        order=order,
        heldout=heldout,
        selected_k=selected_k,
        selection=selection,
        records=method_records,
        matched_seeds=tuple(matched),
    )


def _metric_samples(
    cohort: HeadlineCohort, metric: str
) -> dict[str, list[tuple[int, float]]]:
    by_seed: dict[str, dict[int, float]] = {}
    for method in ("a1", "a2", "a3"):
        samples = {}
        for record in cohort.records[method]:
            seed = int(record["seed"])
            if seed not in cohort.matched_seeds:
                continue
            values = metric_values_for_record(record, metric, cohort.rank)
            if values:
                samples[seed] = float(np.mean(values))
        by_seed[method] = samples
    seed_sets = [set(by_seed[method]) for method in ("a1", "a2", "a3")]
    common = set.intersection(*seed_sets) if all(seed_sets) else set()
    return {
        method: [(seed, samples[seed]) for seed in sorted(common)]
        for method, samples in by_seed.items()
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=("run", "plan", "train", "eval"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/benchmark"))
    parser.add_argument(
        "--profile", choices=("smoke", "headline", "full"), default="headline"
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--k", nargs="+", type=int)
    parser.add_argument("--ranks", nargs="+", type=int)
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=("sequential", "joint", "heldout", "commutator"),
    )
    parser.add_argument("--task-order", nargs="+")
    parser.add_argument("--heldout-task", action="append")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--runtime-config", type=Path, default=DEFAULT_RUNTIME_CONFIG)
    parser.add_argument("--runtime-source")
    parser.add_argument(
        "--a4-data-mode",
        choices=("aligned", "runtime", "sequential-aligned"),
        default="aligned",
    )
    parser.add_argument("--a4-arms", choices=tuple(A4_ARM_OVERRIDES), nargs="+")
    parser.add_argument("--a4-a3-k", type=int, help="Select the paired A3 training K.")
    parser.add_argument("--a4-train-sources", type=Path)
    parser.add_argument("--a4-validation-sources", type=Path)
    parser.add_argument("--a4-alignment-labels", type=Path)
    parser.add_argument("--a4-patterns", type=Path)
    parser.add_argument("--a4-embeddings", type=Path)
    parser.add_argument("--a4-test-sources", type=Path)
    parser.add_argument("--a4-task-eval-sources", type=Path)
    parser.add_argument(
        "--a4-retrieval-backend", choices=("native", "tcp"), default="native"
    )
    parser.add_argument("--a4-native-library", type=Path)
    parser.add_argument("--a4-post-eval", action="store_true")
    parser.add_argument("--a4-probes", type=Path)
    parser.add_argument("--a4-skip-latency", action="store_true")
    parser.add_argument(
        "--a4-mork-url",
        default=None,
        help=f"MORK server URL (default: $MORK_SERVER_URL or {DEFAULT_A4_MORK_URL}).",
    )
    parser.add_argument("--a4-retrieval-host", default="127.0.0.1")
    parser.add_argument("--a4-retrieval-port", type=int, default=19091)
    args = parser.parse_args(argv)
    if args.a4_post_eval:
        if "a4" not in (args.methods or METHODS):
            parser.error("--a4-post-eval requires a4 in --methods")
        if args.a4_probes is None or not args.a4_probes.is_file():
            parser.error(
                "--a4-probes must be an existing path when --a4-post-eval is set"
            )
    output_dir = args.output_dir.resolve()
    profiles = {
        "smoke": ([0], DEFAULT_RANKS, [4], ["sequential"]),
        "headline": ([0, 1, 2], DEFAULT_RANKS, [1, 2, 4, 8], ["sequential", "joint"]),
        "full": (
            [0, 1, 2, 3, 4],
            DEFAULT_RANKS,
            [1, 2, 4, 8],
            ["sequential", "joint", "heldout", "commutator"],
        ),
    }
    seeds, ranks, ks, protocols = profiles[args.profile]
    a4_inputs = {
        "a4_data_mode": args.a4_data_mode,
        "a4_arms": args.a4_arms,
        "a4_a3_k": args.a4_a3_k,
        "a4_train_sources": (
            str(args.a4_train_sources) if args.a4_train_sources else None
        ),
        "a4_validation_sources": (
            str(args.a4_validation_sources) if args.a4_validation_sources else None
        ),
        "a4_alignment_labels": (
            str(args.a4_alignment_labels) if args.a4_alignment_labels else None
        ),
        "a4_patterns": str(args.a4_patterns) if args.a4_patterns else None,
        "a4_embeddings": str(args.a4_embeddings) if args.a4_embeddings else None,
        "a4_test_sources": str(args.a4_test_sources) if args.a4_test_sources else None,
        "a4_task_eval_sources": (
            str(args.a4_task_eval_sources) if args.a4_task_eval_sources else None
        ),
        "a4_retrieval_backend": args.a4_retrieval_backend,
        "a4_native_library": (
            str(args.a4_native_library) if args.a4_native_library else None
        ),
        "a4_mork_url": args.a4_mork_url or _default_a4_mork_url(),
        "a4_retrieval_host": args.a4_retrieval_host,
        "a4_retrieval_port": args.a4_retrieval_port,
    }
    manifest_path = output_dir / "manifest.json"
    if args.command == "plan" or args.command == "run" and not manifest_path.is_file():
        manifest = make_manifest(
            output_dir,
            seeds=args.seeds or seeds,
            methods=args.methods,
            k_values=args.k or ks,
            rank_values=args.ranks or ranks,
            epochs=args.epochs,
            protocols=args.protocols or protocols,
            task_order=args.task_order,
            heldout_tasks=args.heldout_task,
            profile=args.profile,
            runtime_config=args.runtime_config,
            runtime_source=args.runtime_source,
            a4_inputs=a4_inputs,
        )
        print(f"Planned {len(manifest['runs'])} runs: {manifest_path}", flush=True)
    elif args.command == "run":
        print(
            f"Resuming existing manifest: {manifest_path}. Use a new output directory for a different experiment.",
            flush=True,
        )
    if args.command in {"run", "train"}:
        train_manifest(
            output_dir,
            resume=not args.no_resume,
            epochs=args.epochs,
            a4_post_eval=args.a4_post_eval,
            a4_probes=args.a4_probes,
            a4_native_library=args.a4_native_library,
            a4_skip_latency=args.a4_skip_latency,
        )
        print(f"Training complete: {output_dir}", flush=True)
    if args.command == "eval" and args.a4_post_eval:
        manifest = _read_json(manifest_path)
        for row in manifest.get("runs", []):
            if (
                row.get("method") != "a4"
                or row.get("status") != "complete"
                or row.get("a4_data_mode", "aligned")
                not in {"aligned", "sequential-aligned"}
            ):
                continue
            run_dir = Path(row.get("run_dir", ""))
            if run_dir.is_dir():
                post_eval_dir = _run_a4_post_eval(
                    output_dir=output_dir,
                    run_id=row.get("planned_run_id", row.get("run_id", "a4")),
                    run_dir=run_dir,
                    probes=args.a4_probes,
                    native_library=args.a4_native_library,
                    skip_latency=args.a4_skip_latency,
                )
                _update_manifest(
                    manifest_path,
                    row.get("planned_run_id", row.get("run_id", "a4")),
                    a4_post_eval_dir=str(post_eval_dir),
                )
    if args.command in {"run", "eval"}:
        evaluation = evaluate_manifest(output_dir)
        print(
            f"Evaluated {evaluation['completed_runs']}/{evaluation['planned_runs']} runs",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
