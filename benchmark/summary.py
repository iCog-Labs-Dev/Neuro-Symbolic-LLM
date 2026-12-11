"""Render saved benchmark measurements as Markdown, JSON and HTML."""

from __future__ import annotations

import argparse
import html
import math
import re
from collections.abc import Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

from benchmark.benchmark import (
    EXTERNAL_METRIC_SPECS,
    INTERNAL_METRIC_SPECS,
    METHODS,
    _metric_samples,
    _read_json,
    _select_headline_cohort,
    _write_json,
    a4_comparison_groups,
    measurement_reason,
    metric_values_for_record,
    resolve_report_dir,
)


def _cell(values: list[float]) -> str:
    return f"{fmean(values):.6g} (n={len(values)})" if values else "N/A"


def _safe_text(value: Any) -> str:
    return str(value).replace("|", "/").replace("\n", " ")


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _a4_training_step_mean_ms(record: Mapping[str, Any]) -> float | None:
    a4_eval = record.get("deployed_evaluation", {}).get("a4", {})
    step_ms = _finite_float(a4_eval.get("training_step_mean_ms"))
    if step_ms is not None:
        return step_ms
    if record.get("method") == "a4":
        return _finite_float(record.get("mean_step_time"))
    return None


def _record_mean_step_time(record: Mapping[str, Any]) -> float | None:
    if record.get("method") == "a4":
        return _a4_training_step_mean_ms(record)
    return _finite_float(record.get("mean_step_time"))


def _a4_training_step_time_reason(
    record: Mapping[str, Any], detail_reasons: Mapping[str, Any]
) -> str:
    if detail_reasons.get("training_step_mean_ms"):
        return str(detail_reasons["training_step_mean_ms"])
    if record.get("a4_mode") in {
        "runtime_sequential",
        "sequential_aligned",
    } or record.get("a4_data_mode") in {"runtime", "sequential-aligned"}:
        return "Sequential A4 runner does not record training_step_mean_ms in results.json."
    return "training_step_mean_ms was not recorded in results.json."


def _format_task_order(order: list[str]) -> str:
    matches = [re.fullmatch(r"(.+)_task_(\d+)", name) for name in order]
    if matches and all(matches):
        prefixes = {match.group(1) for match in matches if match is not None}
        if len(prefixes) == 1:
            prefix = next(iter(prefixes)).replace("_", " ")
            indices = ", ".join(
                match.group(2) for match in matches if match is not None
            )
            return f"{prefix} task {indices}"
    return ", ".join(name.replace("_", " ") for name in order) or "N/A"


def _realized_task_orders(records: list[dict[str, Any]]) -> str:
    orders: list[tuple[str, ...]] = []
    for record in records:
        order = tuple(str(name) for name in record.get("task_order", []))
        if order and order not in orders:
            orders.append(order)
    return "; ".join(_format_task_order(list(order)) for order in orders) or "N/A"


def _comparison_table(
    cohort, specs, records: list[dict[str, Any]] | None = None
) -> list[str]:
    labels = [label for label, _, _ in specs]
    lines = [
        f"| Method | {' | '.join(labels)} |",
        f"|---|{'---:|' * len(labels)}",
    ]
    metric_samples: dict[str, dict[str, list[tuple[int, float]]]] = {
        key: (
            _metric_samples(cohort, key)
            if cohort
            else {method: [] for method in METHODS}
        )
        for _, key, _ in specs
    }
    for method in METHODS:
        if method == "a4":
            continue
        cells = [
            _cell([value for _, value in metric_samples[key][method]])
            for _, key, _ in specs
        ]
        lines.append(f"| {method.upper()} | {' | '.join(cells)} |")
    groups = a4_comparison_groups(records or []) or {"A4": []}
    for label, rows in groups.items():
        cells = []
        for _, key, _ in specs:
            values = [
                value
                for row in rows
                for value in metric_values_for_record(
                    row, key, int(row.get("rank", 16))
                )
            ]
            cell = _cell(values)
            if key == "residual_direction_redundancy" and values:
                cell += " — final A4 checkpoint, continuous A/B"
            if key in {"ablation_mae", "ablation_spearman"} and values:
                cell += " — continuous rank channels"
            cells.append(cell)
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines.append("")
    return lines


def _compressibility_tables(records: list[dict[str, Any]]) -> list[str]:
    """Show complete saved rank curves, counting each matched sweep once."""
    lines = [
        "## Residual compressibility by rank",
        "",
        "Values are validation-loss improvement divided by improvement at the reference rank. "
        "The reference is 1 by definition; values above 1 exceed its improvement, and negative "
        "values mean worse loss than the base model. n counts measured sweeps (seeds/data).",
        "",
    ]
    groups: dict[
        tuple[Any, ...], dict[str, dict[tuple[Any, Any], dict[str, float]]]
    ] = {}
    for record in records:
        curve = record.get("residual_compressibility")
        if record.get("status") == "invalid" or not curve:
            continue
        ranks = tuple(sorted(int(rank) for rank in curve))
        reference = (record.get("compressibility_detail") or {}).get(
            "reference_rank"
        ) or max(ranks)
        condition = (
            record.get("protocol", "sequential"),
            tuple(record.get("task_order", ())),
            tuple(record.get("heldout_tasks", ())),
            record.get("runtime_source", "unknown"),
            reference,
            ranks,
        )
        method = str(record["method"]).upper()
        label = f"{method}, K={record.get('k')}" if method == "A3" else method
        if method == "A4" and record.get("a4_data_mode"):
            label = f"A4 {record['a4_data_mode']} {record['a4_arm']}"
        sweeps = groups.setdefault(condition, {}).setdefault(label, {})
        # Every rank record repeats the curve for its sweep. Do not count it again.
        sweep = (
            record.get("seed"),
            record.get("a4_rank_condition_sha256") or record.get("runtime_data_sha256"),
        )
        sweeps[sweep] = curve
    if not groups:
        return lines + [
            "N/A: no valid matched rank sweeps with a reliable reference.",
            "",
        ]
    for condition, methods in sorted(groups.items(), key=lambda item: str(item[0])):
        protocol, order, heldout, source, reference, ranks = condition
        lines += [
            f"Protocol: {_safe_text(protocol)}; runtime source: {_safe_text(source)}; "
            f"task order: {_safe_text(_format_task_order(list(order)))}; "
            f"held-out tasks: {_safe_text(', '.join(heldout) or 'none')}.",
            "",
            "| Method/configuration | "
            + " | ".join(
                f"Rank {rank}" + (" reference" if rank == reference else "")
                for rank in ranks
            )
            + " |",
            "|---|" + "---:|" * len(ranks),
        ]
        for label, sweeps in sorted(methods.items()):
            cells = []
            for rank in ranks:
                values = [
                    value
                    for curve in sweeps.values()
                    for value in metric_values_for_record(
                        {"residual_compressibility": curve},
                        "residual_compressibility",
                        rank,
                    )
                ]
                cells.append(
                    f"{fmean(values):.3f} (n={len(values)})" if values else "N/A"
                )
            lines.append(f"| {_safe_text(label)} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def _a4_mean_seen_loss_reason(record: Mapping[str, Any]) -> str:
    if record.get("validation_scope") == "shared":
        return (
            "Shared ROCStories validation measures CE/PPL after each task without "
            "per-task seen-loss averages."
        )
    if (
        record.get("a4_mode") == "runtime_sequential"
        or record.get("a4_data_mode") == "runtime"
    ):
        return "Runtime sequential A4 does not record mean_seen_loss in results.json."
    if (
        record.get("a4_mode") == "standalone_aligned"
        or record.get("a4_data_mode") == "aligned"
    ):
        return "Standalone single-task A4 has no sequential task matrix."
    return "mean_seen_loss was not recorded in results.json."


def _a4_missing_detail_metrics(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    if record.get("status") == "invalid":
        return []
    a4_eval = record.get("deployed_evaluation", {}).get("a4", {})
    detail = a4_eval.get("symbolic_detail", {})
    detail_reasons = a4_eval.get("detail_reasons", {})
    missing: list[tuple[str, str]] = []
    if record.get("mean_seen_loss") is None:
        missing.append(("Mean seen loss", _a4_mean_seen_loss_reason(record)))
    if "Key loss (mean)" not in detail:
        missing.append(
            (
                "Key loss",
                detail_reasons.get(
                    "key_loss",
                    (
                        "Runtime sequential A4 trains CE-only without alignment labels or task_metrics."
                        if record.get("a4_data_mode") == "runtime"
                        else "Aligned task_metrics did not record finite key loss means."
                    ),
                ),
            )
        )
    if "Value loss (mean)" not in detail:
        missing.append(
            (
                "Value loss",
                detail_reasons.get(
                    "value_loss",
                    (
                        "Runtime sequential A4 trains CE-only without alignment labels or task_metrics."
                        if record.get("a4_data_mode") == "runtime"
                        else "Aligned task_metrics did not record finite value loss means."
                    ),
                ),
            )
        )
    if "gradient_norms" in detail_reasons:
        missing.append(("Gradient norms", detail_reasons["gradient_norms"]))
    if _a4_training_step_mean_ms(record) is None:
        missing.append(
            (
                "Training step mean (ms)",
                _a4_training_step_time_reason(record, detail_reasons),
            )
        )
    if (
        "Run wall time (s; includes evaluation and checkpointing)" not in detail
        and record.get("run_wall_time_s") is None
    ):
        missing.append(
            (
                "Run wall time (includes evaluation and checkpointing)",
                detail_reasons.get(
                    "training_time",
                    "Run wall time (includes evaluation and checkpointing) was not recorded.",
                ),
            )
        )
    return missing


def _combined_evidence_table(records: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Run evidence, dataset token accuracy, and N/A reasons",
        "",
        "Next-token accuracy is measured on loader-provided test splits; it is not labeled task accuracy.",
        "",
        "| Run | Method | Seed | Rank | K | Dataset/test split | Token accuracy | N/A metrics and reasons |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    specs = INTERNAL_METRIC_SPECS + EXTERNAL_METRIC_SPECS
    for record in records:
        missing = []
        for label, key, _ in specs:
            values = metric_values_for_record(record, key, int(record.get("rank", 16)))
            if not values:
                reason = measurement_reason(record, key)
                missing.append(f"{label}: {reason}")
        if record.get("method") == "a4":
            for label, reason in _a4_missing_detail_metrics(record):
                missing.append(f"{label}: {reason}")
            symbolic_ablation = (
                record.get("deployed_evaluation", {})
                .get("ablation_fidelity", {})
                .get("symbolic_head", {})
            )
            if symbolic_ablation.get("reason"):
                missing.append(f"Symbolic-head ablation: {symbolic_ablation['reason']}")
        reason_cell = _safe_text("; ".join(missing) if missing else "None")
        domains = record.get("deployed_evaluation", {}).get("domains", {})
        rows = list(domains.items()) if domains else [("N/A", {})]
        for dataset, measurement in rows:
            value = measurement.get("token_accuracy")
            accuracy = (
                _cell([float(value)])
                if value is not None and measurement.get("status") == "measured"
                else "N/A"
            )
            lines.append(
                f"| {_safe_text(record.get('run_id', 'N/A'))} | "
                f"{_safe_text(str(record.get('method', 'N/A')).upper())} | "
                f"{record.get('seed', 'N/A')} | {record.get('rank', 'N/A')} | "
                f"{record.get('k', 'N/A')} | {_safe_text(dataset)} | {accuracy} | "
                f"{reason_cell} |"
            )
    if not records:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A | No evaluated runs |")
    lines.append("")
    return lines


def _figure_notice() -> list[str]:
    return [
        "Figures are stored separately in the [`figures/`](figures/) folder.",
        "",
    ]


def _step_time_table(records: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Training step time",
        "",
        "A1-A3 runners record `mean_step_time` in seconds (excluding the first traced step); "
        "A4 records `training_step_mean_ms` in milliseconds when emitted.",
        "",
        "| Run | Method | Seed | Rank | K | Mean step time | Unit | Run wall time (s) | Note |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for record in records:
        if record.get("status") == "invalid":
            continue
        method = str(record.get("method", "N/A"))
        step_time = _record_mean_step_time(record)
        wall_time = _finite_float(record.get("run_wall_time_s"))
        wall_cell = _cell([wall_time]) if wall_time is not None else "N/A"
        if method == "a4":
            unit = "ms"
            detail_reasons = (
                record.get("deployed_evaluation", {})
                .get("a4", {})
                .get("detail_reasons", {})
            )
            note = (
                "None"
                if step_time is not None
                else _a4_training_step_time_reason(record, detail_reasons)
            )
        else:
            unit = "s"
            note = (
                "None"
                if step_time is not None
                else "mean_step_time was not recorded in results.json."
            )
        step_cell = _cell([step_time]) if step_time is not None else "N/A"
        lines.append(
            f"| {_safe_text(record.get('run_id', 'N/A'))} | "
            f"{_safe_text(method.upper())} | "
            f"{record.get('seed', 'N/A')} | {record.get('rank', 'N/A')} | "
            f"{record.get('k', 'N/A')} | {step_cell} | {unit} | {wall_cell} | "
            f"{_safe_text(note)} |"
        )
    if len(lines) == 6:
        lines.append(
            "| N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No valid evaluated runs |"
        )
    lines.append("")
    return lines


def _a4_detail_table(
    records: list[dict[str, Any]], failed_a4_runs: int = 0
) -> list[str]:
    lines = ["## A4 Run Evidence", ""]
    has_a4 = any(
        record.get("method") == "a4" and record.get("status") != "invalid"
        for record in records
    )
    if not has_a4 and not failed_a4_runs:
        return []
    lines.extend(
        [
            "Non-finite updates limitation: the A4 trainer aborts on the first non-finite "
            f"value, so completed runs record 0 non-finite updates and failed/aborted runs "
            f"are counted separately ({failed_a4_runs} failed A4 runs).",
            "",
            "Validation aggregation rule: when `shared_validation` is present, overall "
            "validation CE/PPL equals `shared_validation` directly (reporting N/A if "
            "non-finite instead of falling back to group means so overlapping partitions "
            "are not double-counted), while continual-learning metrics (loss matrix, "
            "forgetting, mean seen loss, backward transfer) use only the three held-out "
            "groups and test CE/PPL uses `shared_test`.",
            "",
        ]
    )
    for record in records:
        if record.get("method") != "a4" or record.get("status") == "invalid":
            continue
        lines.extend(
            [
                f"### {_safe_text(record['run_id'])}",
                "",
                f"Mode {_safe_text(record.get('a4_data_mode', 'aligned'))}, "
                f"arm {_safe_text(record.get('a4_arm', 'full'))}, seed {record['seed']}.",
                "",
            ]
        )
        history = record.get("after_task", [])
        if history:
            lines.extend(
                [
                    f"Validation scope is {_safe_text(record['validation_scope'])}.",
                    "",
                    "| After task | Validation set | CE | Perplexity |",
                    "|---|---|---:|---:|",
                ]
            )
            for name, evaluations in zip(
                ["Initial", *record["task_order"]],
                [record["initial"], *history],
                strict=True,
            ):
                for dataset, metrics in evaluations.items():
                    lines.append(
                        f"| {_safe_text(name)} | {_safe_text(dataset)} | "
                        f"{metrics['loss']:.4g} | {metrics['ppl']:.4g} |"
                    )
            if record.get("backward_transfer_ce") is not None:
                lines.extend(
                    [
                        "",
                        f"Backward transfer in CE is {record['backward_transfer_ce']:.4g}.",
                    ]
                )
            if record.get("mean_seen_loss") is not None:
                lines.extend(
                    [
                        "",
                        f"Mean seen loss is {record['mean_seen_loss']:.4g}.",
                    ]
                )
            else:
                lines.extend(
                    [
                        "",
                        f"Mean seen loss is N/A ({_a4_mean_seen_loss_reason(record)}).",
                    ]
                )
            lines.append("")
        elif record.get("mean_seen_loss") is not None:
            lines.extend([f"Mean seen loss is {record['mean_seen_loss']:.4g}.", ""])
        baseline = record.get("frozen_a3_baseline", {})
        if baseline:
            lines.extend(
                [
                    "| Frozen A3 split | CE | Perplexity |",
                    "|---|---:|---:|",
                    *(
                        f"| {_safe_text(split)} | {metrics['loss']:.4g} | {metrics['ppl']:.4g} |"
                        for split, metrics in baseline.items()
                    ),
                    "",
                ]
            )
        a4_eval = record.get("deployed_evaluation", {}).get("a4", {})
        detail = a4_eval.get("symbolic_detail", {})
        detail_reasons = a4_eval.get("detail_reasons", {})
        detail_rows: list[tuple[str, str]] = []
        for label, value in detail.items():
            if label.startswith("Non-finite updates"):
                detail_rows.append((label, f"{int(value)}"))
            elif isinstance(value, int | float) and not isinstance(value, bool):
                detail_rows.append((label, _cell([float(value)])))
            elif value is not None:
                detail_rows.append((label, _safe_text(value)))
        step_mean_ms = _a4_training_step_mean_ms(record)
        if all(r[0] != "Training step mean (ms)" for r in detail_rows):
            if step_mean_ms is not None:
                detail_rows.append(("Training step mean (ms)", _cell([step_mean_ms])))
            else:
                detail_rows.append(
                    (
                        "Training step mean (ms)",
                        f"N/A ({_a4_training_step_time_reason(record, detail_reasons)})",
                    )
                )
        for reason_key, label in (
            ("key_loss", "Key loss (mean)"),
            ("value_loss", "Value loss (mean)"),
            ("gradient_norms", "Gradient norms"),
            (
                "training_time",
                "Run wall time (s; includes evaluation and checkpointing)",
            ),
        ):
            if reason_key in detail_reasons and all(r[0] != label for r in detail_rows):
                detail_rows.append((label, f"N/A ({detail_reasons[reason_key]})"))
        if detail_rows:
            lines.extend(
                [
                    "| Symbolic metric | Value |",
                    "|---|---:|",
                    *(
                        f"| {_safe_text(label)} | {_safe_text(val)} |"
                        for label, val in detail_rows
                    ),
                    "",
                ]
            )
    return lines


def report_manifest(
    output_dir: Path, report_rank: int = 16, report_dir: Path | str | None = None
) -> Path:
    destination = resolve_report_dir(report_dir)
    if (
        destination == output_dir.resolve()
        or output_dir.resolve() in destination.parents
    ):
        raise ValueError("Reports must be outside the raw runs directory")
    manifest = _read_json(output_dir / "manifest.json")
    evaluation = _read_json(output_dir / "evaluation.json")
    records = evaluation.get("records", [])
    failed_runs = int(evaluation.get("failed_runs", 0))
    failed_by_method = evaluation.get("failed_runs_by_method") or {}
    failed_a4_runs = int(failed_by_method.get("a4", 0))
    destination.mkdir(parents=True, exist_ok=True)
    stage_root = destination / "stage_A"
    comparison = stage_root / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    cohort = _select_headline_cohort(records, report_rank)
    lines = [
        "# Stage A General Report",
        "",
        f"Runtime source: {manifest.get('runtime_source', 'unknown')}",
        f"Realized task order: {_realized_task_orders(records)}",
        f"Failed runs in manifest: {failed_runs}",
        "",
        "Only measured values are reported; missing evidence is N/A.",
        "",
    ]
    if cohort is None or not cohort.matched_seeds:
        lines += [
            "No complete matched A1/A2/A3 cohort is available; A4 is reported independently.",
            "",
        ]
    else:
        lines += [
            f"Selected A3 K: {cohort.selected_k}. Selection rule: {cohort.selection['rule']}",
            f"Matched seeds: {list(cohort.matched_seeds)}",
            "",
        ]
    for category, specs in (
        ("Internal", INTERNAL_METRIC_SPECS),
        ("External", EXTERNAL_METRIC_SPECS),
    ):
        lines += [
            f"## {category} Metrics",
            "",
            *_comparison_table(cohort, specs, records),
        ]
    lines += [
        "Measurement notes: task-gradient conflict uses fixed task-specific training "
        "batches at the final checkpoint. Residual direction redundancy averages "
        "read/write overlap across layers. Ablation fidelity compares predicted and "
        "actual held-out loss changes for sampled rank channels.",
        "",
        *_compressibility_tables(records),
        *_combined_evidence_table(records),
        *_step_time_table(records),
        *_figure_notice(),
    ]
    general = comparison / "stage_a_general_report.md"
    general.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reports = {}
    for method in METHODS:
        folder = stage_root / method.upper()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{method}_result_and_visualization.md"
        content = [
            f"# {method.upper()} Results",
            "",
            "Numeric comparisons and run evidence are consolidated in the "
            "[Stage A general report](../comparison/stage_a_general_report.md).",
            "",
            *_figure_notice(),
        ]
        if method == "a4":
            content[4:4] = _a4_detail_table(records, failed_a4_runs=failed_a4_runs)
        path.write_text("\n".join(content) + "\n", encoding="utf-8")
        reports[method] = path
    report = destination / "REPORT.md"
    report.write_text(
        general.read_text(encoding="utf-8").replace(
            "](figures/", "](stage_A/comparison/figures/"
        ),
        encoding="utf-8",
    )
    _write_json(
        destination / "metrics.json",
        {
            "metrics": [
                key for _, key, _ in (INTERNAL_METRIC_SPECS + EXTERNAL_METRIC_SPECS)
            ],
            "failed_runs": failed_runs,
            "failed_runs_by_method": failed_by_method,
            "runs": [
                {
                    "run_id": row["run_id"],
                    "task_order": row.get("task_order", []),
                    "mean_step_time": _record_mean_step_time(row),
                    "backward_transfer_ce": next(
                        iter(
                            metric_values_for_record(
                                row, "backward_transfer", int(row.get("rank", 16))
                            )
                        ),
                        None,
                    ),
                    **(
                        {
                            **{
                                key: row.get(key)
                                for key in (
                                    "a4_mode",
                                    "a4_data_mode",
                                    "a4_arm",
                                    "seed",
                                    "rank",
                                    "protocol",
                                    "validation_scope",
                                    "after_task",
                                    "mean_seen_loss",
                                    "run_wall_time_s",
                                    "nonfinite_updates",
                                    "task_epochs",
                                    "checkpoints",
                                    "frozen_a3_baseline",
                                )
                            },
                            "training_step_mean_ms": _a4_training_step_mean_ms(row),
                            "symbolic_detail": (
                                row.get("deployed_evaluation", {})
                                .get("a4", {})
                                .get("symbolic_detail", {})
                            ),
                            "na_reasons": dict(_a4_missing_detail_metrics(row)),
                        }
                        if row.get("method") == "a4"
                        else {}
                    ),
                    "params_unchanged": row.get("params_unchanged"),
                    "metrics": {
                        key: {
                            "values": metric_values_for_record(
                                row, key, int(row.get("rank", 16))
                            ),
                            "reason": (
                                None
                                if metric_values_for_record(
                                    row, key, int(row.get("rank", 16))
                                )
                                else measurement_reason(row, key)
                            ),
                        }
                        for _, key, _ in (INTERNAL_METRIC_SPECS + EXTERNAL_METRIC_SPECS)
                    },
                }
                for row in records
            ],
        },
    )
    (destination / "README.md").write_text(
        "# Stage A results\n\n[Dashboard](index.html) · [Comparison](stage_A/comparison/stage_a_general_report.md)\n",
        encoding="utf-8",
    )
    _write_dashboard(destination, general, reports)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--report-rank", type=int, default=16)
    args = parser.parse_args(argv)
    print(report_manifest(args.output_dir.resolve(), args.report_rank, args.report_dir))
    return 0


def _write_dashboard(
    destination: Path,
    general_report: Path,
    stage_reports: Mapping[str, Path],
) -> Path:
    """Put both metric groups and every generated figure in one browser view."""

    def inline(value: str) -> str:
        value = html.escape(value)
        value = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", value)
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", value)

    sections = []
    for label, report in [
        ("Comparison", general_report),
        *[(key.upper(), value) for key, value in stage_reports.items()],
    ]:
        blocks = []
        table_open = False
        for line in report.read_text(encoding="utf-8").splitlines():
            if line.startswith("|"):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    continue
                if not table_open:
                    blocks.append('<div class="table-wrap"><table>')
                tag = "td" if table_open else "th"
                blocks.append(
                    "<tr>"
                    + "".join(f"<{tag}>{inline(cell)}</{tag}>" for cell in cells)
                    + "</tr>"
                )
                table_open = True
                continue
            if table_open:
                blocks.append("</table></div>")
                table_open = False
            image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line.strip())
            if image_match:
                continue
            elif line.startswith("#"):
                level = min(len(line) - len(line.lstrip("#")) + 1, 6)
                blocks.append(
                    f"<h{level}>{inline(line.lstrip('# ').strip())}</h{level}>"
                )
            elif line.strip():
                blocks.append(f"<p>{inline(line)}</p>")
        if table_open:
            blocks.append("</table></div>")
        sections.append(f'<section id="{label.lower()}">{"".join(blocks)}</section>')
    banner = "Measured benchmark outputs. Missing measurements are shown as N/A."
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    page += "<title>A1 / A2 / A3 / A4 benchmark</title><style>body{margin:0;background:#f3f6fb;color:#142338;font:16px system-ui}header,main{max-width:1280px;margin:auto;padding:28px}header{background:#142338;color:white}nav{display:flex;gap:24px;flex-wrap:wrap}nav a{color:#b9d9ff}section{background:white;margin:24px 0;padding:24px;border-radius:12px}img{width:100%;height:auto;margin:16px 0}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #d9e2ee}th{background:#eaf1fb}code{overflow-wrap:anywhere}p{line-height:1.6;overflow-wrap:anywhere}</style>"
    page += f'<header><h1>A1 / A2 / A3 / A4 benchmark</h1><p>{html.escape(banner)}</p><nav><a href="#comparison">Comparison</a><a href="#a1">A1</a><a href="#a2">A2</a><a href="#a3">A3</a><a href="#a4">A4</a></nav></header><main>{"".join(sections)}</main></html>'
    path = destination / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


if __name__ == "__main__":
    raise SystemExit(main())
