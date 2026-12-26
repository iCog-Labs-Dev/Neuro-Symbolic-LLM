"""Check accepted assertions against evidence.

This does not check entity types, predicate, argument roles, factuality,
rules, discourse relations, or missing assertions.
"""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from typing import Any, Literal

from parser.semantic.schema import SemanticParseResult

_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot)\b|n[’']t\b", re.IGNORECASE)
_OBLIGATION_RE = re.compile(
    r"\b(?:shall|must|required|(?:has|have) to)\b", re.IGNORECASE
)
_PERMISSION_RE = re.compile(
    r"\b(?:permitted|allowed|entitled to|(?:has|have) the right to)\b", re.IGNORECASE
)
_MAY_RE = re.compile(r"\bmay\b")  # lowercase only: "May 28" is a date


@dataclass(frozen=True)
class SemanticFinding:
    """One mismatch between an accepted assertion and its source text."""

    assertion_index: int | None  # None = about the whole document
    category: Literal["polarity", "modality", "contradicted"]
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


def _negation_is_inner(assertion, entity_types: dict[str, str]) -> bool:
    """True when a negation word in the evidence cannot show a polarity error.

    The predicate Negated carries the negation itself, and an assertion that
    links a Proposition or a Clause (Concession, Contrast, ...) leaves the
    negation to that clause.
    """
    if assertion.predicate == "Negated":
        return True
    return any(
        entity_types.get(argument.entity_id) in ("Proposition", "Clause")
        for argument in assertion.arguments
    )


def check_rules(result: SemanticParseResult) -> list[SemanticFinding]:
    """Cheap text checks of each assertion against its own evidence."""
    findings: list[SemanticFinding] = []
    entity_types = {
        entity.id: entity.entity_type for entity in result.extraction.entities
    }
    for index, assertion in enumerate(result.extraction.assertions):
        evidence = " ".join(quote.text for quote in assertion.evidence)
        if (
            assertion.polarity == "positive"
            and _NEGATION_RE.search(evidence)
            and not _negation_is_inner(assertion, entity_types)
        ):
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
    return findings


_SUBJECT_ROLES = ("agent", "actor", "experiencer")


def _entity_words(entity) -> str | None:
    """The words for an entity: its mention, else its content or its kind."""
    if entity is None:
        return None
    words: str | None = (
        entity.mention.text
        if entity.mention
        else entity.content or (entity.kind or "").replace("_", " ")
    )
    return words or None


def _assertion_phrase(assertion, entities) -> str:
    """Write an assertion as a short phrase, e.g. 'supplier deliver goods'."""
    name = assertion.relation or re.sub(r"(?<!^)(?=[A-Z])", " ", assertion.predicate)
    arguments = sorted(assertion.arguments, key=lambda a: a.role not in _SUBJECT_ROLES)
    found = [_entity_words(entities.get(a.entity_id)) for a in arguments]
    words = [word for word in found if word]
    return " ".join(words[:1] + [name.lower().replace("_", " ")] + words[1:])


DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
_NLI_MODELS: dict[str, Any] = {}


def _default_nli(pairs: list[tuple[str, str]], model_name: str = DEFAULT_NLI_MODEL):
    """Score (evidence, assertion) pairs: [contradiction, entailment, neutral]."""
    if model_name not in _NLI_MODELS:
        from sentence_transformers import CrossEncoder

        _NLI_MODELS[model_name] = CrossEncoder(model_name)
    return _NLI_MODELS[model_name].predict(pairs)


def check_nli(
    result: SemanticParseResult, predict=_default_nli
) -> list[SemanticFinding]:
    """Flag assertions that the evidence contradicts."""
    assertions = result.extraction.assertions
    if not assertions:
        return []
    entities = {entity.id: entity for entity in result.extraction.entities}
    rendered = [_assertion_phrase(a, entities) for a in assertions]
    evidence = [" ".join(q.text for q in a.evidence) for a in assertions]
    scores = predict(list(zip(evidence, rendered, strict=True)))
    findings: list[SemanticFinding] = []
    for index, row in enumerate(scores):
        if max(range(3), key=lambda k: row[k]) == 0:  # contradiction
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="contradicted",
                    message=f'The evidence contradicts "{rendered[index]}".',
                    score=float(row[0]),
                )
            )
    return findings


METHODS = ("off", "text", "nli")


@dataclass(frozen=True)
class SemanticCheckSettings:
    """Which checks to run, and which model the nli check uses."""

    methods: tuple[str, ...] = ()
    nli_model: str = DEFAULT_NLI_MODEL

    def __post_init__(self) -> None:
        for method in self.methods:
            if method not in ("text", "nli"):
                raise ValueError(
                    f"Unknown semantic check {method!r}; use text, nli or off"
                )

    @classmethod
    def from_text(
        cls, text: str, nli_model: str | None = None
    ) -> SemanticCheckSettings:
        """Read 'off', 'text', 'nli' or a combination such as 'text+nli'."""
        names = tuple(part.strip() for part in text.split("+") if part.strip())
        if names == ("off",) or not names:
            names = ()
        settings = cls(methods=names)
        if nli_model:
            settings = cls(methods=names, nli_model=nli_model)
        return settings


_MISSING_PACKAGE = (
    'The "nli" check needs sentence-transformers: pip install -e ".[semantic-check]"'
)


class SemanticChecker:
    """Runs the chosen semantic checks on a parse result."""

    def __init__(self, settings: SemanticCheckSettings) -> None:
        self.settings = settings

    def ensure_available(self) -> None:
        """Raise when the configured NLI check has no installed package."""
        if "nli" not in self.settings.methods:
            return
        if importlib.util.find_spec("sentence_transformers") is None:
            raise ValueError(_MISSING_PACKAGE)

    def _predict(self, pairs):
        return _default_nli(pairs, self.settings.nli_model)

    def check(self, result: SemanticParseResult) -> list[SemanticFinding]:
        """Run every configured check and combine its findings."""
        findings: list[SemanticFinding] = []
        for method in self.settings.methods:
            if method == "text":
                findings.extend(check_rules(result))
            else:
                findings.extend(check_nli(result, self._predict))
        return findings


def check_meaning(
    result: SemanticParseResult, method: str = "text"
) -> list[SemanticFinding]:
    """Return findings for assertions that do not match the selected checks."""
    checker = SemanticChecker(SemanticCheckSettings.from_text(method))
    checker.ensure_available()
    return checker.check(result)
