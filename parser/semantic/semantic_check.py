"""Semantic checks for accepted parser outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from parser.semantic.schema import SemanticParseResult

_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot)\b|n[’']t\b", re.IGNORECASE)


@dataclass(frozen=True)
class SemanticFinding:
    """One mismatch between an accepted assertion and its source text."""

    assertion_index: int | None  # None = about the whole document
    category: str  # "unsupported", "argument_role", "predicate", "polarity",
    # "modality", "entity_type", "missing_information"
    message: str  # one short sentence a model could act on
    score: float | None = None  # method confidence, if any


_OBLIGATION_RE = re.compile(
    r"\b(?:shall|must|required|(?:has|have) to)\b", re.IGNORECASE
)


def check_text(result: SemanticParseResult) -> list[SemanticFinding]:
    """Cheap text checks of each assertion against its own evidence."""
    findings: list[SemanticFinding] = []
    for index, assertion in enumerate(result.extraction.assertions):
        evidence = " ".join(quote.text for quote in assertion.evidence)
        if assertion.polarity == "positive" and _NEGATION_RE.search(evidence):
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="polarity",
                    message="The evidence contains a negation but polarity is positive.",
                )
            )
        if assertion.modality == "none" and _OBLIGATION_RE.search(evidence):
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="modality",
                    message="The evidence states an obligation but modality is none.",
                )
            )
    return findings


def check_meaning(result: SemanticParseResult) -> list[SemanticFinding]:
    """Return findings for assertions that do not match the text."""
    return check_text(result)