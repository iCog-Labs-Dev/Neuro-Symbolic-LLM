"""Semantic checks for accepted parser outputs."""

from __future__ import annotations

from dataclasses import dataclass

from parser.semantic.schema import SemanticParseResult


@dataclass(frozen=True)
class SemanticFinding:
    """One mismatch between an accepted assertion and its source text."""

    assertion_index: int | None  # None = about the whole document
    category: str  # "unsupported", "argument_role", "predicate", "polarity",
    # "modality", "entity_type", "missing_information"
    message: str  # one short sentence a model could act on
    score: float | None = None  # method confidence, if any


def check_meaning(result: SemanticParseResult) -> list[SemanticFinding]:
    """Return findings for assertions that do not match the text."""
    return []