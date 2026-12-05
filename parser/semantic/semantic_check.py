"""Semantic checks for accepted parser outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from parser.semantic.schema import SemanticParseResult

_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot)\b|n[’']t\b", re.IGNORECASE)
_OBLIGATION_RE = re.compile(
    r"\b(?:shall|must|required|(?:has|have) to)\b", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class SemanticFinding:
    """One mismatch between an accepted assertion and its source text."""

    assertion_index: int | None  # None = about the whole document
    category: str  # "unsupported", "argument_role", "predicate", "polarity",
    # "modality", "entity_type", "missing_information"
    message: str  # one short sentence a model could act on
    score: float | None = None  # method confidence, if any


def check_text(result: SemanticParseResult) -> list[SemanticFinding]:
    """Cheap text checks of each assertion against its own evidence."""
    findings: list[SemanticFinding] = []
    entities = {entity.id: entity for entity in result.extraction.entities}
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
        if assertion.modality != "obligation" and _OBLIGATION_RE.search(evidence):
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="modality",
                    message=f"The evidence states an obligation but modality is {assertion.modality}.",
                )
            )
        evidence_numbers = set(_NUMBER_RE.findall(evidence))
        for argument in assertion.arguments:
            entity = entities.get(argument.entity_id)
            mention = entity.mention.text if entity and entity.mention else ""
            for number in _NUMBER_RE.findall(mention):
                if number not in evidence_numbers:
                    findings.append(
                        SemanticFinding(
                            assertion_index=index,
                            category="unsupported",
                            message=f"The number {number} is not in the evidence.",
                        )
                    )
    return findings


def check_meaning(result: SemanticParseResult) -> list[SemanticFinding]:
    """Return findings for assertions that do not match the text."""
    return check_text(result)