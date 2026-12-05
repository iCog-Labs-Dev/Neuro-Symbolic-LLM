"""Semantic checks for accepted parser outputs."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from dataclasses import dataclass

from parser.semantic.schema import SemanticParseResult

_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot)\b|n[’']t\b", re.IGNORECASE)
_OBLIGATION_RE = re.compile(
    r"\b(?:shall|must|required|(?:has|have) to)\b", re.IGNORECASE
)
_PERMISSION_RE = re.compile(
    r"\b(?:permitted|allowed|entitled to|(?:has|have) the right to)\b", re.IGNORECASE
)
_MAY_RE = re.compile(r"\bmay\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class SemanticFinding:
    """One mismatch between an accepted assertion and its source text."""

    assertion_index: int | None  # None = about the whole document
    category: str  # "unsupported", "argument_role", "predicate", "polarity",
    # "modality", "entity_type", "missing_information"
    message: str  # one short sentence a model could act on
    score: float | None = None  # method confidence, if any

def _expected_modality(evidence: str, factuality: str) -> tuple[str | None, bool]:
    """Modality the evidence expresses, and whether that guess is weak."""
    obliged = bool(_OBLIGATION_RE.search(evidence))
    strong = bool(_PERMISSION_RE.search(evidence))
    may = bool(_MAY_RE.search(evidence)) and factuality == "asserted"
    if obliged == (strong or may):  # neither, or both: do not judge
        return None, False
    if obliged:
        return "obligation", False
    return "permission", not strong  # weak when only "may" decided it


def _found(mention: str, evidence: str) -> bool:
    """True if the mention is in the evidence, allowing small spelling differences."""
    mention, evidence = mention.lower(), evidence.lower()
    if mention in evidence:
        return True
    words = evidence.split()
    size = len(mention.split())
    for i in range(len(words) - size + 1):
        window = " ".join(words[i : i + size])
        if SequenceMatcher(None, mention, window).ratio() >= 0.8:
            return True
    return False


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
        expected, weak = _expected_modality(evidence, assertion.factuality)
        if expected and assertion.modality != expected:
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="modality",
                    message=f"The evidence expresses {expected} but modality is {assertion.modality}.",
                    score=0.5 if weak else None,
                )
            )
        evidence_numbers = set(_NUMBER_RE.findall(evidence))
        for argument in assertion.arguments:
            entity = entities.get(argument.entity_id)
            mention = entity.mention.text if entity and entity.mention else ""
            if mention and not _NUMBER_RE.search(mention) and not _found(mention, evidence):
                findings.append(
                    SemanticFinding(
                        assertion_index=index,
                        category="unsupported",
                        message=f'"{mention}" is not in the evidence.',
                    )
                )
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