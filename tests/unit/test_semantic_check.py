"""Tests for the semantic checker."""

from types import SimpleNamespace as NS

from parser.semantic.semantic_check import check_text


def _result(evidence_text: str, polarity: str = "positive", modality: str = "none") -> NS:
    assertion = NS(polarity=polarity, modality=modality, evidence=[NS(text=evidence_text)])
    return NS(extraction=NS(assertions=[assertion]))


def test_negation_with_positive_polarity_is_flagged() -> None:
    findings = check_text(_result("Nora did not open the gate", "positive"))
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "polarity")]


def test_negation_with_negative_polarity_is_fine() -> None:
    assert check_text(_result("Nora did not open the gate", "negative")) == []


def test_no_negation_is_fine() -> None:
    assert check_text(_result("Nora sang", "positive")) == []


def test_contraction_is_flagged() -> None:
    findings = check_text(_result("Nora didn't leave", "positive"))
    assert [f.category for f in findings] == ["polarity"]


def test_obligation_word_with_modality_none_is_flagged() -> None:
    findings = check_text(_result("The Supplier shall deliver the Goods", modality="none"))
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "modality")]


def test_obligation_word_with_modality_obligation_is_fine() -> None:
    assert check_text(_result("The Supplier shall deliver the Goods", modality="obligation")) == []
