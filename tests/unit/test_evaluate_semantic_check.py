"""Tests for the semantic-check evaluation script."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from parser.semantic.schema import SemanticParseResult
from parser.semantic.semantic_check import SemanticChecker
from scripts.evaluate_semantic_check import (
    _semantic_method,
    by_category,
    load_labels,
    load_results,
    load_subset,
    report,
    run,
)

SOURCE = "The Supplier shall not deliver the Goods."
QUOTE = {"text": "The Supplier shall not deliver the Goods", "occurrence": 0}
COLUMNS = [
    "document_id",
    "assertion_id",
    "predicate_ok",
    "arguments_ok",
    "type_ok",
    "error_category",
]


def _result(polarity: str) -> SemanticParseResult:
    entity = {"origin": "explicit", "entity_type": "Entity", "kind": None}
    return SemanticParseResult.model_validate(
        {
            "document": {
                "document_id": "doc-1",
                "corpus_id": "corpus-1",
                "source_text": SOURCE,
            },
            "provenance": {
                "provider": "test",
                "model": "test",
                "parser_version": "1.0.0",
                "prompt_version": "test",
                "ontology_versions": ["general-v1"],
            },
            "extraction": {
                "entities": [
                    {**entity, "id": "supplier", "mention": {"text": "Supplier"}},
                    {**entity, "id": "goods", "mention": {"text": "Goods"}},
                ],
                "assertions": [
                    {
                        "predicate": "Evaluation",
                        "relation": "deliver",
                        "fallback": True,
                        "polarity": polarity,
                        "modality": "obligation",
                        "confidence": 0.9,
                        "arguments": [
                            {"entity_id": "supplier", "role": "agent"},
                            {"entity_id": "goods", "role": "patient"},
                        ],
                        "evidence": [QUOTE],
                    }
                ],
            },
        }
    )


def _write_labels(path: Path, wrong: bool, polarity_only: bool = False) -> Path:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "document_id": "doc-1",
                "assertion_id": "0",
                "predicate_ok": "yes",
                "arguments_ok": "no" if wrong and not polarity_only else "yes",
                "type_ok": "yes",
                "error_category": "S01" if wrong else "",
            }
        )
    return path


def _write_results(path: Path, polarity: str) -> Path:
    path.write_text(_result(polarity).model_dump_json() + "\n", encoding="utf-8")
    return path


def test_labels_mark_wrong_assertions_and_codes(tmp_path: Path) -> None:
    labels = load_labels(_write_labels(tmp_path / "labels.csv", wrong=True))
    assert labels == {
        ("doc-1", 0): {"wrong": True, "codes": {"S01"}, "any_error": True}
    }


def test_report_counts_a_correct_flag(tmp_path: Path) -> None:
    results = load_results(_write_results(tmp_path / "r.jsonl", "positive"))
    labels = load_labels(
        _write_labels(tmp_path / "labels.csv", wrong=True, polarity_only=True)
    )
    text = report(results, labels, ["text"], None)
    assert "| text | 1 | 0% (0%-79%) | - | 100% (21%-100%) | 100% (21%-100%) |" in text
    assert (
        "| polarity | 1 | 0% (0%-79%) | 100% (21%-100%) | 1 "
        "| 100% (21%-100%) | 100% |"
    ) in text
    assert "hand-checked" not in text


def test_polarity_category_own_code_metrics_and_random_rate() -> None:
    key = ("doc-1", 0)
    findings = {key: [SimpleNamespace(category="polarity")]}
    labels = {key: {"wrong": False, "codes": {"S01"}, "any_error": True}}
    assert by_category({key}, findings, labels) == [
        [
            "polarity",
            1,
            "0% (0%-79%)",
            "100% (21%-100%)",
            1,
            "100% (21%-100%)",
            "100%",
        ]
    ]


def test_report_prints_wilson_ranges(tmp_path: Path) -> None:
    results = load_results(_write_results(tmp_path / "r.jsonl", "positive"))
    labels = load_labels(
        _write_labels(tmp_path / "labels.csv", wrong=True, polarity_only=True)
    )
    text = report(results, labels, ["text"], None)
    assert "100% (21%-100%)" in text
    assert "0% (0%-79%)" in text


def test_report_counts_a_missed_error(tmp_path: Path) -> None:
    results = load_results(_write_results(tmp_path / "r.jsonl", "negative"))
    labels = load_labels(_write_labels(tmp_path / "labels.csv", wrong=True))
    text = report(results, labels, ["text"], None)
    assert "| text | 0 | - | 0% (0%-79%) | - | 0% (0%-79%) |" in text


def test_report_adds_the_hand_checked_subset(tmp_path: Path) -> None:
    subset_path = tmp_path / "subset.csv"
    subset_path.write_text("document_id,assertion_id\ndoc-1,0\n", encoding="utf-8")
    results = load_results(_write_results(tmp_path / "r.jsonl", "positive"))
    labels = load_labels(_write_labels(tmp_path / "labels.csv", wrong=True))
    text = report(results, labels, ["text"], load_subset(subset_path))
    assert "## hand-checked subset" in text


def test_report_rejects_labels_without_a_parse_result(tmp_path: Path) -> None:
    results = load_results(_write_results(tmp_path / "r.jsonl", "positive"))
    labels = load_labels(_write_labels(tmp_path / "labels.csv", wrong=True))
    labels["doc-2", 0] = dict(labels["doc-1", 0])
    with pytest.raises(ValueError, match="no parse result"):
        report(results, labels, ["text"], None)


def test_run_rejects_an_empty_results_file() -> None:
    with pytest.raises(ValueError, match="The results file has no assertions to check"):
        run("text", {})


def test_run_combines_text_and_nli(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        SemanticChecker,
        "ensure_available",
        lambda self: calls.append("available"),
    )
    monkeypatch.setattr(
        SemanticChecker,
        "_predict",
        lambda self, pairs: [[0.9, 0.05, 0.05]],
    )
    findings, _ = run("text+nli", {"doc-1": _result("positive")})
    assert calls == ["available"]
    assert {
        finding.category for findings in findings.values() for finding in findings
    } == {
        "polarity",
        "contradicted",
    }


def test_semantic_method_rejects_an_invalid_method() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="Unknown semantic check"):
        _semantic_method("txt")
