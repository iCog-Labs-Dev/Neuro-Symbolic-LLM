"""Semantic parser output contract, version 2.

The parser's own types: what the model extracts from one source document and
the record the parser builds around it. This module does not depend on
hybrid-miner; the parser-miner adapter converts a SemanticParseResult into
hybrid-miner's SemanticDocument.

1. Source pointers: SourceQuote.
2. Model output (the generation target): SemanticEntity, SemanticArgument,
   SemanticAssertion, SemanticRuleVariable, SemanticRule, SemanticExtraction.
3. Parse record: SourceDocument (the input), plus SemanticRepair,
   SemanticParseProvenance and SemanticParseResult (added by the parser).
"""

from __future__ import annotations

from collections.abc import Iterator
from reprlib import repr as short_repr
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SEMANTIC_CONTRACT_VERSION: Final = "1.0.0"

_SNAKE_CASE = r"^[a-z][a-z0-9_]*$"
_VARIABLE = r"^\$[a-z][a-z0-9_]*$"
_NO_WHITESPACE = r"^\S+$"
_NOT_BLANK = r"\S"


_FieldIssue = tuple[tuple[str | int, ...], object, str]


class SemanticSchemaModel(BaseModel):
    """Base model shared by every structured semantic value."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def _field_error(
        self, location: tuple[str | int, ...], value: object, message: str
    ) -> ValidationError:
        """Attach a cross-field failure to its location within this model."""
        return self._field_errors([(location, value, message)])

    def _field_errors(self, errors: list[_FieldIssue]) -> ValidationError:
        """Keep separate field locations when reporting related failures together."""
        return ValidationError.from_exception_data(
            type(self).__name__,
            [
                {
                    "type": "value_error",
                    "loc": location,
                    "input": value,
                    "ctx": {"error": ValueError(message)},
                }
                for location, value, message in errors
            ],
        )


# ── Source pointers ──────────────────────────────────────────────────────────


class SourceQuote(SemanticSchemaModel):
    """Exact words from the source text, located by occurrence number.

    The model copies the words. ``occurrence`` selects which copy to locate
    when the same words appear more than once (0 is the first).
    """

    text: str = Field(pattern=_NOT_BLANK)
    occurrence: int = Field(default=0, ge=0)

    def locate(self, source: str) -> tuple[int, int]:
        """Return the half-open offsets of this occurrence in the source."""
        start = -1

        for _ in range(self.occurrence + 1):
            start = source.find(self.text, start + 1)
            if start == -1:
                raise ValueError(
                    f"Quote {short_repr(self.text)} occurrence {self.occurrence} "
                    "is not in the source text"
                )

        return start, start + len(self.text)


# ── Model output ─────────────────────────────────────────────────────────────


class PropositionSymbolicContent(SemanticSchemaModel):
    """Symbolic meaning of an implicit proposition.

    This describes an expected or inferred proposition,
    not a fact asserted by the source.
    """

    predicate: str = Field(pattern=_NO_WHITESPACE)
    relation: str | None = Field(default=None, pattern=_SNAKE_CASE)
    arguments: list[SemanticArgument] = Field(default_factory=list)
    fallback: bool = False
    polarity: Literal["positive", "negative"] = "positive"
    factuality: Literal["hypothetical"] = "hypothetical"

    @model_validator(mode="after")
    def validate_symbolic_content(self):
        if self.predicate == "Evaluation":
            if not self.relation:
                raise self._field_error(
                    ("relation",),
                    self.relation,
                    "Evaluation symbolic content requires a relation",
                )
            if not self.fallback:
                raise self._field_error(
                    ("fallback",),
                    self.fallback,
                    "Evaluation symbolic content requires fallback=true",
                )
        elif not self.arguments:
            raise self._field_error(
                ("arguments",),
                self.arguments,
                "Catalog predicates require symbolic arguments",
            )

        return self


class SemanticEntity(SemanticSchemaModel):
    """A document-local semantic entity, explicitly mentioned or implicitly
    extracted as a proposition.

    ``id`` links every assertion and rule about the same thing.
    ``entity_type`` is the ontology type checked against predicate slots.
    ``kind`` is the lemma of the noun or verb that names the entity.

    Explicit entities have a source-grounded ``mention``.
    Implicit entities are currently restricted to propositions. They have
    canonical semantic ``content`` and supporting source ``evidence``,
    but no fabricated source mention.

    The confidence of an implicit proposition is represented by the
    assertion that introduces or evokes it.
    """

    id: str = Field(pattern=_SNAKE_CASE)
    kind: str | None = Field(default=None, pattern=_SNAKE_CASE)
    entity_type: str = Field(pattern=_NO_WHITESPACE)

    origin: Literal["explicit", "implicit"] = "explicit"

    mention: SourceQuote | None = None
    content: str | None = None
    evidence: list[SourceQuote] = Field(default_factory=list)
    symbolic_content: PropositionSymbolicContent | None = None

    @model_validator(mode="after")
    def validate_origin(self) -> SemanticEntity:
        if self.origin == "explicit":
            if self.mention is None:
                raise self._field_error(
                    ("mention",),
                    self.mention,
                    "Explicit entities require a source mention",
                )

            message = (
                "Explicit entities cannot contain implicit "
                "content, evidence, or symbolic_content"
            )
            if self.content is not None:
                raise self._field_error(("content",), self.content, message)
            if self.evidence:
                raise self._field_error(("evidence",), self.evidence, message)
            if self.symbolic_content is not None:
                raise self._field_error(
                    ("symbolic_content",), self.symbolic_content, message
                )

        elif self.origin == "implicit":
            if self.entity_type != "Proposition":
                raise self._field_error(
                    ("entity_type",),
                    self.entity_type,
                    "Only implicit propositions are supported",
                )

            if not self.content or not self.content.strip():
                raise self._field_error(
                    ("content",),
                    self.content,
                    "Implicit propositions require semantic content",
                )

            if not self.evidence:
                raise self._field_error(
                    ("evidence",),
                    self.evidence,
                    "Implicit propositions require supporting evidence",
                )

            if self.mention is not None:
                raise self._field_error(
                    ("mention",),
                    self.mention,
                    "Implicit propositions cannot have a source mention",
                )

            if self.symbolic_content is None:
                raise self._field_error(
                    ("symbolic_content",),
                    self.symbolic_content,
                    "Implicit propositions require symbolic_content",
                )

        return self


class SemanticArgument(SemanticSchemaModel):
    """One participant in a relation and its role, such as agent or patient.

    ``entity_id`` refers to a declared entity or, in a universal rule, to one
    of the rule's variables.
    """

    entity_id: str = Field(min_length=1)
    role: str = Field(min_length=1)


class SemanticAssertion(SemanticSchemaModel):
    """A relation extracted from the text, such as a fact, opinion, or obligation.

    A catalog predicate carries its own meaning. When none fits, the model uses
    ``Evaluation`` with ``fallback`` set to true and ``relation`` set to the
    base form of the verb (``deliver``). ``factuality`` says how the text
    presents the claim; ``modality`` marks obligations and permissions, and
    "shall not" or "may not" use negative polarity. ``alternatives`` lists
    other readings when the text is genuinely ambiguous. Rule parts use the
    same type.
    """

    predicate: str = Field(pattern=_NO_WHITESPACE)
    relation: str | None = Field(default=None, pattern=_SNAKE_CASE)

    arguments: list[SemanticArgument] = Field(default_factory=list)

    fallback: bool = False

    polarity: Literal[
        "positive",
        "negative",
    ] = "positive"

    factuality: Literal[
        "asserted",
        "opinion",
        "speculative",
        "hypothetical",
    ] = "asserted"

    modality: Literal[
        "none",
        "obligation",
        "permission",
    ] = "none"

    confidence: float = Field(ge=0.0, le=1.0)

    evidence: list[SourceQuote] = Field(min_length=1)

    alternatives: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_argument_presence(self) -> SemanticAssertion:
        """Require arguments for every predicate except Evaluation.

        Evaluation may describe an event with no participants, but it must
        name its relation. The exact arity of other predicates is checked by
        the parser against the predicate catalog.
        """

        if self.predicate == "Proposition":
            raise self._field_error(
                ("predicate",),
                self.predicate,
                "Proposition is an entity type, not an assertion predicate. "
                "Represent implicit propositions as SemanticEntity "
                "with entity_type='Proposition' and symbolic_content.",
            )

        if self.predicate == "Evaluation" and not self.relation:
            raise self._field_error(
                ("relation",), self.relation, "Evaluation must specify a relation"
            )

        return self


class SemanticRuleVariable(SemanticSchemaModel):
    """A variable for any entity of one type in a universal rule, such as $party."""

    id: str = Field(pattern=_VARIABLE)
    entity_type: str = Field(pattern=_NO_WHITESPACE)


class SemanticRule(SemanticSchemaModel):
    """An if-then rule: its consequents hold when its antecedents hold.

    A ``universal`` rule speaks about any entity through variables ("Each
    Party shall ..."); a ``specific`` rule speaks about entities in this text
    ("If the Supplier fails ..."). No part of a rule is asserted on its own,
    so every antecedent and consequent must be hypothetical.
    """

    scope: Literal[
        "universal",
        "specific",
    ]
    variables: list[SemanticRuleVariable] = Field(default_factory=list)

    antecedents: list[SemanticAssertion] = Field(min_length=1)
    consequents: list[SemanticAssertion] = Field(min_length=1)

    evidence: list[SourceQuote] = Field(min_length=1)

    def located_literals(self) -> Iterator[tuple[str, int, SemanticAssertion]]:
        """Yield each literal with its field name and index within the rule."""
        for index, literal in enumerate(self.antecedents):
            yield "antecedents", index, literal
        for index, literal in enumerate(self.consequents):
            yield "consequents", index, literal

    @model_validator(mode="after")
    def validate_rule(self) -> SemanticRule:
        """Validate scope, variables, and hypothetical literals."""

        if self.scope == "universal" and not self.variables:
            raise self._field_error(
                ("variables",), self.variables, "Universal rules must contain variables"
            )

        if self.scope == "specific" and self.variables:
            raise self._field_error(
                ("variables",),
                self.variables,
                "Specific rules must not contain variables",
            )

        variable_ids: set[str] = set()
        for index, variable in enumerate(self.variables):
            if variable.id in variable_ids:
                raise self._field_error(
                    ("variables", index, "id"),
                    variable.id,
                    f"Rule variable IDs must be unique, got duplicate {short_repr(variable.id)}",
                )
            variable_ids.add(variable.id)

        for field, index, literal in self.located_literals():
            if literal.factuality != "hypothetical":
                raise self._field_error(
                    (field, index, "factuality"),
                    literal.factuality,
                    "Every assertion in a rule must have hypothetical factuality, "
                    f"got {literal.factuality!r}",
                )

        return self


class SemanticExtraction(SemanticSchemaModel):
    """The entities, assertions, and rules extracted from one source document.

    This is the only part the model generates; document IDs, provenance, and
    character offsets are added by the parser.
    """

    entities: list[SemanticEntity] = Field(default_factory=list)
    assertions: list[SemanticAssertion] = Field(default_factory=list)
    rules: list[SemanticRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_extraction(self) -> SemanticExtraction:
        """Require content, unique entity IDs, and resolvable arguments."""

        if not self.assertions and not self.rules:
            raise ValueError("Extraction must contain at least one assertion or rule")

        known: set[str] = set()
        for index, entity in enumerate(self.entities):
            if entity.id in known:
                raise self._field_error(
                    ("entities", index, "id"),
                    entity.id,
                    f"Entity IDs must be unique, got duplicate {short_repr(entity.id)}",
                )
            known.add(entity.id)

        errors: list[_FieldIssue] = []
        reported: set[str] = set()

        def check_arguments(
            arguments: list[SemanticArgument],
            allowed: set[str],
            path: tuple[str | int, ...],
            proposition: str | None = None,
        ) -> None:
            """Report the first location of each missing ID in this scope."""
            for slot, argument in enumerate(arguments):
                identifier = argument.entity_id
                if identifier in allowed or identifier in reported:
                    continue
                reported.add(identifier)
                role = short_repr(argument.role)
                if proposition is None:
                    message = (
                        f"Role {role} refers to unknown entity or rule variable "
                        f"{short_repr(identifier)}. Use a declared ID."
                    )
                else:
                    message = (
                        f"Implicit proposition {short_repr(proposition)} references unknown entity "
                        f"{short_repr(identifier)} for role {role}"
                    )
                errors.append(
                    ((*path, "arguments", slot, "entity_id"), identifier, message)
                )

        for index, entity in enumerate(self.entities):
            if entity.symbolic_content is not None:
                check_arguments(
                    entity.symbolic_content.arguments,
                    known,
                    ("entities", index, "symbolic_content"),
                    entity.id,
                )
        for index, assertion in enumerate(self.assertions):
            check_arguments(assertion.arguments, known, ("assertions", index))

        for index, rule in enumerate(self.rules):
            # A variable is local to its own rule, even when other rules reuse its name.
            reported.clear()
            allowed = known | {variable.id for variable in rule.variables}
            for field, slot, literal in rule.located_literals():
                check_arguments(
                    literal.arguments, allowed, ("rules", index, field, slot)
                )

        if errors:
            raise self._field_errors(errors)
        return self


class DiscourseExtraction(SemanticSchemaModel):
    """The entities and discourse assertions extracted from one document.

    Unlike SemanticExtraction, this intermediate result may be empty when
    no discourse relationship is identified.

    Existing clause, event, and entity IDs are preserved. Referenced
    entities are included so the intermediate result is self-contained.
    The merger reconciles these entities with the general extraction,
    rejecting conflicting definitions of an existing ID.

    Implicit propositions are represented as SemanticEntity instances
    with origin="implicit", canonical content, and supporting evidence.
    """

    entities: list[SemanticEntity] = Field(default_factory=list)
    assertions: list[SemanticAssertion] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_discourse_extraction(self) -> DiscourseExtraction:
        """Validate unique IDs.

        References to general extraction entities are resolved
        during merging, when both entity namespaces are available.
        """
        entity_ids = [entity.id for entity in self.entities]

        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("Discourse entity IDs must be unique")

        return self


class ParserRoute(SemanticSchemaModel):
    """Whether discourse-aware extraction is required."""

    run_discourse: bool


# ── Parse record ─────────────────────────────────────────────────────────────


class SourceDocument(SemanticSchemaModel):
    """The source text and its identifiers, with optional background context.

    ``context`` is shown to the model but never quoted: quoting it would count
    the same facts once for every document that repeats it.
    """

    document_id: str = Field(pattern=_NO_WHITESPACE)
    corpus_id: str = Field(pattern=_NO_WHITESPACE)

    source_text: str = Field(pattern=_NOT_BLANK)
    context: str = ""


class SemanticRepair(SemanticSchemaModel):
    """One change the parser made to the model's output, and why.

    Repairs are never silent: each one is recorded in the provenance, so its
    rate per kind can be measured as a signal of parser quality. An
    ``unresolved_pronoun`` record changes nothing; it marks a pronoun the
    model left unresolved and the parser kept as a document participant.
    """

    kind: Literal[
        "predicate_contract",
        "pronoun_kind",
        "pronoun_in_rule",
        "unresolved_pronoun",
        "rule_duplicate",
        "quote_case",
        "content_dropped",
        "model_correction",
    ]
    detail: str = Field(pattern=_NOT_BLANK)


class SemanticParseProvenance(SemanticSchemaModel):
    """The provider, model, parser, prompt, and ontology versions behind a parse.

    Recorded by the parser from its configuration; never generated by the model.
    ``repairs`` lists every change the parser made to the model's output.
    """

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_revision: str | None = None

    parser_version: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    ontology_versions: list[str] = Field(min_length=1)

    repairs: list[SemanticRepair] = Field(default_factory=list)


class SemanticParseResult(SemanticSchemaModel):
    """The complete parser output: source document, provenance, and extraction.

    Validation guarantees that every quote resolves inside the source text.
    """

    contract_version: Literal["1.0.0"] = SEMANTIC_CONTRACT_VERSION
    document: SourceDocument
    provenance: SemanticParseProvenance
    extraction: SemanticExtraction

    def locate(self, quote: SourceQuote) -> tuple[int, int]:
        """Return the half-open character offsets of a quote in the source text."""

        return quote.locate(self.document.source_text)

    @model_validator(mode="after")
    def validate_quotes(self) -> SemanticParseResult:
        """Resolve every mention and evidence quote at its extraction path."""

        def check(quote: SourceQuote, *path: str | int) -> None:
            try:
                self.locate(quote)
            except ValueError as error:
                raise self._field_error(
                    ("extraction", *path), quote.text, str(error)
                ) from error

        for index, entity in enumerate(self.extraction.entities):
            if entity.mention is not None:
                check(entity.mention, "entities", index, "mention")
            for slot, quote in enumerate(entity.evidence):
                check(quote, "entities", index, "evidence", slot)

        for index, assertion in enumerate(self.extraction.assertions):
            for slot, quote in enumerate(assertion.evidence):
                check(quote, "assertions", index, "evidence", slot)

        for index, rule in enumerate(self.extraction.rules):
            for slot, quote in enumerate(rule.evidence):
                check(quote, "rules", index, "evidence", slot)
            for field, position, literal in rule.located_literals():
                for slot, quote in enumerate(literal.evidence):
                    check(quote, "rules", index, field, position, "evidence", slot)

        return self
