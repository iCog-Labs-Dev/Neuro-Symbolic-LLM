"""Semantic checks for accepted parser outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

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


def check_text(result: SemanticParseResult) -> list[SemanticFinding]:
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


_MODEL = None


def _default_encode(texts: list[str]):
    """Encode texts with a small CPU model (loaded once, on first use)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL.encode(texts, normalize_embeddings=True)


_SUBJECT_ROLES = ("agent", "actor", "experiencer")


def _entity_words(entity) -> str | None:
    """The words for an entity: its mention, else its content or its kind."""
    if entity is None:
        return None
    if entity.mention:
        return entity.mention.text
    return entity.content or (entity.kind or "").replace("_", " ") or None


def _render(assertion, entities) -> str:
    """Write an assertion as a short phrase, e.g. 'supplier deliver goods'.

    The agent, actor or experiencer comes first, then the relation, then the
    other arguments in their order.
    """
    name = assertion.relation or re.sub(r"(?<!^)(?=[A-Z])", " ", assertion.predicate)
    arguments = sorted(assertion.arguments, key=lambda a: a.role not in _SUBJECT_ROLES)
    words = [_entity_words(entities.get(a.entity_id)) for a in arguments]
    words = [word for word in words if word]
    return " ".join(words[:1] + [name.lower().replace("_", " ")] + words[1:])


def check_embedding(
    result: SemanticParseResult, encode=_default_encode, threshold: float = 0.3
) -> list[SemanticFinding]:
    """Flag assertions whose meaning is far from their evidence."""
    assertions = result.extraction.assertions
    if not assertions:
        return []
    entities = {entity.id: entity for entity in result.extraction.entities}
    rendered = [_render(a, entities) for a in assertions]
    evidence = [" ".join(q.text for q in a.evidence) for a in assertions]
    vectors = encode(rendered + evidence)
    findings: list[SemanticFinding] = []
    for index in range(len(assertions)):
        left, right = vectors[index], vectors[len(assertions) + index]
        similarity = float(sum(x * y for x, y in zip(left, right, strict=True)))
        if similarity < threshold:
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="unsupported",
                    message=f'"{rendered[index]}" is far from the evidence.',
                    score=similarity,
                )
            )
    return findings


_NLI = None


def _default_nli(pairs: list[tuple[str, str]]):
    """Score (evidence, assertion) pairs: [contradiction, entailment, neutral]."""
    global _NLI
    if _NLI is None:
        from sentence_transformers import CrossEncoder

        _NLI = CrossEncoder("cross-encoder/nli-deberta-v3-xsmall")
    return _NLI.predict(pairs)


def check_nli(
    result: SemanticParseResult, predict=_default_nli
) -> list[SemanticFinding]:
    """Flag assertions that the evidence contradicts."""
    assertions = result.extraction.assertions
    if not assertions:
        return []
    entities = {entity.id: entity for entity in result.extraction.entities}
    rendered = [_render(a, entities) for a in assertions]
    evidence = [" ".join(q.text for q in a.evidence) for a in assertions]
    scores = predict(list(zip(evidence, rendered, strict=True)))
    findings: list[SemanticFinding] = []
    for index, row in enumerate(scores):
        if max(range(3), key=lambda k: row[k]) == 0:  # contradiction
            findings.append(
                SemanticFinding(
                    assertion_index=index,
                    category="unsupported",
                    message=f'The evidence contradicts "{rendered[index]}".',
                    score=float(row[0]),
                )
            )
    return findings


METHODS = ("off", "text", "embedding", "nli")


def check_meaning(
    result: SemanticParseResult, method: str = "text"
) -> list[SemanticFinding]:
    """Return findings for assertions that do not match the text."""
    if method == "off":
        return []
    checks = {"text": check_text, "embedding": check_embedding, "nli": check_nli}
    if method not in checks:
        raise ValueError(f"Unknown semantic check {method!r}; use one of {METHODS}")
    try:
        return checks[method](result)
    except ImportError as error:
        raise ValueError(
            f'The "{method}" check needs sentence-transformers: '
            'pip install -e ".[semantic-check]"'
        ) from error
