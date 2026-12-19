"""Measure the semantic checks against hand-labeled parser assertions.

Inputs are the accepted parse results (JSONL) and the labels (CSV with one row
per assertion). Run: python -m scripts.evaluate_semantic_check --help
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

from parser.semantic.schema import SemanticParseResult
from parser.semantic.semantic_check import check_embedding, check_meaning

# Label codes that each finding category is meant to catch.
OWN_CODES = {
    "polarity": {"S01"},
    "modality": {"S02"},
    "unsupported": {
        "A01",
        "A02",
        "A03",
        "A04",
        "A05",
        "P01",
        "P02",
        "P03",
        "T01",
    },
}
CODES = [
    "A01",
    "A02",
    "A03",
    "A04",
    "A05",
    "P01",
    "P02",
    "P03",
    "T01",
    "S01",
    "S02",
    "S03",
    "S04",
]
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def load_results(path: Path) -> dict[str, SemanticParseResult]:
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result = SemanticParseResult.model_validate_json(line)
            results[result.document.document_id] = result
    return results


def load_labels(path: Path) -> dict[tuple[str, int], dict]:
    labels = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            wrong = "no" in (row["predicate_ok"], row["arguments_ok"], row["type_ok"])
            codes = set(filter(None, row["error_category"].split("|")))
            labels[row["document_id"], int(row["assertion_id"])] = {
                "wrong": wrong,
                "codes": codes,
                "any_error": wrong or bool(codes),
            }
    return labels


def load_subset(path: Path) -> set[tuple[str, int]]:
    with path.open(encoding="utf-8", newline="") as file:
        return {
            (row["document_id"], int(row["assertion_id"]))
            for row in csv.DictReader(file)
        }


def rate(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def run(method: str, results: dict[str, SemanticParseResult]):
    """Return findings per (document, assertion) and the timing numbers."""
    documents = list(results.values())
    count = sum(len(r.extraction.assertions) for r in documents)
    if not count:
        raise ValueError("The results file has no assertions to check")
    started = time.perf_counter()
    check_meaning(documents[0], method)  # the first call also loads the model
    first = time.perf_counter() - started
    started = time.perf_counter()
    findings: dict[tuple[str, int], list] = {}
    for result in documents:
        for finding in check_meaning(result, method):
            key = result.document.document_id, finding.assertion_index
            findings.setdefault(key, []).append(finding)
    total = time.perf_counter() - started
    return findings, {
        "load_s": first,
        "ms_doc": 1000 * total / len(documents),
        "ms_assertion": 1000 * total / count,
    }


def interval(part: int, whole: int) -> str:
    """Rate with its 95% Wilson range, e.g. '64% (46%-79%)'."""
    if not whole:
        return "-"
    z = 1.96
    share = part / whole
    scale = 1 + z * z / whole
    centre = (share + z * z / (2 * whole)) / scale
    spread = (
        z * math.sqrt(share * (1 - share) / whole + z * z / (4 * whole * whole)) / scale
    )
    low, high = max(0.0, centre - spread), min(1.0, centre + spread)
    return f"{share:.0%} ({low:.0%}-{high:.0%})"


def overall(keys: set, findings: dict, labels: dict) -> list:
    flagged = {k for k in keys if k in findings}
    wrong = {k for k in keys if labels[k]["wrong"]}
    anyerr = {k for k in keys if labels[k]["any_error"]}
    return [
        len(flagged),
        interval(len(flagged & wrong), len(flagged)),
        interval(len(flagged & wrong), len(wrong)),
        interval(len(flagged & anyerr), len(flagged)),
        interval(len(flagged & anyerr), len(anyerr)),
    ]


def by_category(keys: set, findings: dict, labels: dict) -> list[list]:
    rows = []
    for category in sorted({f.category for fs in findings.values() for f in fs}):
        own_codes = OWN_CODES.get(category, set())
        flagged = {
            k for k in keys if any(f.category == category for f in findings.get(k, []))
        }
        gold = {k for k in keys if labels[k]["codes"] & own_codes}
        wrong = len({k for k in flagged if labels[k]["wrong"]})
        found = len(flagged & gold)
        rows.append(
            [
                category,
                len(flagged),
                interval(wrong, len(flagged)),
                interval(found, len(flagged)),
                len(gold),
                interval(found, len(gold)),
                rate(len(gold), len(keys)),
            ]
        )
    return rows


def by_code(keys: set, findings_by_method: dict, labels: dict) -> list[list]:
    rows = []
    for code in CODES:
        gold = {k for k in keys if code in labels[k]["codes"]}
        row = [code, len(gold)]
        for findings in findings_by_method.values():
            row.append(interval(len({k for k in gold if k in findings}), len(gold)))
        rows.append(row)
    return rows


def sweep(results: dict, keys: set, labels: dict) -> list[list]:
    """Embedding scores are kept for every assertion so thresholds can be compared."""
    scores = {}
    for result in results.values():
        for finding in check_embedding(result, threshold=2.0):
            scores[result.document.document_id, finding.assertion_index] = finding.score
    rows = []
    for threshold in THRESHOLDS:
        findings = {k: [1] for k, score in scores.items() if score < threshold}
        rows.append([threshold, *overall(keys, findings, labels)])
    return rows


def report(results: dict, labels: dict, methods: list[str], subset: set | None) -> str:
    all_keys = set(labels)
    missing = all_keys - {
        (r.document.document_id, i)
        for r in results.values()
        for i in range(len(r.extraction.assertions))
    }
    if missing:
        raise ValueError(f"{len(missing)} labeled assertions have no parse result")
    scopes = [("all labeled assertions", all_keys)]
    if subset is not None:
        scopes.append(("hand-checked subset", all_keys & subset))
    runs = {method: run(method, results) for method in methods}
    sections = []
    for name, keys in scopes:
        wrong = sum(labels[k]["wrong"] for k in keys)
        anyerr = sum(labels[k]["any_error"] for k in keys)
        sections.append(
            f"## {name}\n\n{len(keys)} assertions; {wrong} wrong ({rate(wrong, len(keys))}, "
            f"the precision of flagging at random); {anyerr} with any labeled error.\n"
        )
        header = [
            "method",
            "flagged",
            "precision (wrong)",
            "recall (wrong)",
            "precision (any)",
            "recall (any)",
        ]
        sections.append(
            table(header, [[m, *overall(keys, runs[m][0], labels)] for m in methods])
        )
        for method in methods:
            sections.append(f"\n### {method}: by finding category\n")
            sections.append(
                table(
                    [
                        "category",
                        "flagged",
                        "precision (wrong)",
                        "precision (own code)",
                        "own-code cases",
                        "recall (own code)",
                        "random rate (own code)",
                    ],
                    by_category(keys, runs[method][0], labels),
                )
            )
        sections.append(
            "\n### recall by label code (assertion flagged by any finding)\n"
        )
        sections.append(
            table(
                ["code", "count", *methods],
                by_code(keys, {m: runs[m][0] for m in methods}, labels),
            )
        )
        if "embedding" in methods:
            sections.append("\n### embedding: score below threshold is flagged\n")
            header = [
                "threshold",
                "flagged",
                "precision (wrong)",
                "recall (wrong)",
                "precision (any)",
                "recall (any)",
            ]
            sections.append(table(header, sweep(results, keys, labels)))
    timing = [
        [
            m,
            f"{runs[m][1]['load_s']:.1f}",
            f"{runs[m][1]['ms_doc']:.1f}",
            f"{runs[m][1]['ms_assertion']:.1f}",
        ]
        for m in methods
    ]
    sections.append("\n## time (CPU)\n")
    sections.append(
        table(
            ["method", "first call (s)", "ms per document", "ms per assertion"], timing
        )
    )
    docs = len(results)
    count = sum(len(r.extraction.assertions) for r in results.values())
    sections.append(f"\nMeasured on {docs} documents, {count} assertions.\n")
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, required=True, help="accepted parse results JSONL"
    )
    parser.add_argument("--annotations", type=Path, required=True, help="labels CSV")
    parser.add_argument(
        "--hand-checked",
        type=Path,
        help="CSV with document_id and assertion_id of the hand-checked labels",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["text", "embedding", "nli"],
        choices=["text", "embedding", "nli"],
    )
    parser.add_argument("--output", type=Path, help="write the report here as Markdown")
    arguments = parser.parse_args()
    subset = load_subset(arguments.hand_checked) if arguments.hand_checked else None
    text = report(
        load_results(arguments.results),
        load_labels(arguments.annotations),
        arguments.methods,
        subset,
    )
    if arguments.output:
        arguments.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
