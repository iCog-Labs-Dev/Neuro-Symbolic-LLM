"""Tests for the semantic checker."""

from types import SimpleNamespace

import pytest

from parser.semantic.semantic_check import (
    SemanticChecker,
    SemanticCheckSettings,
    _assertion_phrase,
    check_nli,
    check_rules,
)


def _result(
    evidence_text,
    polarity="positive",
    modality="none",
    mention=None,
    factuality="asserted",
    predicate="Evaluation",
    entity_type="Entity",
    assertion_count=1,
    evidence_texts=None,
    evidence_quotes=None,
):
    entities = (
        [
            SimpleNamespace(
                id="e1",
                entity_type=entity_type,
                mention=SimpleNamespace(text=mention),
            )
        ]
        if mention
        else []
    )
    arguments = [SimpleNamespace(entity_id="e1", role="measure")] if mention else []
    texts = evidence_texts or [evidence_text] * assertion_count
    assertions = []
    for text in texts:
        evidence = (
            [SimpleNamespace(text=quote) for quote in evidence_quotes]
            if evidence_quotes is not None
            else [SimpleNamespace(text=text)]
        )
        assertions.append(
            SimpleNamespace(
                predicate=predicate,
                relation="sit",
                polarity=polarity,
                modality=modality,
                factuality=factuality,
                arguments=arguments,
                evidence=evidence,
            )
        )
    return SimpleNamespace(
        extraction=SimpleNamespace(entities=entities, assertions=assertions)
    )


def test_negation_with_positive_polarity_is_flagged() -> None:
    findings = check_rules(_result("Nora did not open the gate", "positive"))
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "polarity")]


def test_negated_predicate_is_not_a_polarity_error() -> None:
    result = _result("Nora did not open the gate", "positive", predicate="Negated")
    assert check_rules(result) == []


def test_negation_inside_a_proposition_is_not_a_polarity_error() -> None:
    result = _result(
        "he agrees that you do not have a choice",
        "positive",
        mention="a choice",
        entity_type="Proposition",
    )
    assert check_rules(result) == []


def test_negation_inside_a_clause_is_not_a_polarity_error() -> None:
    result = _result(
        "the second vendor did it, which A&E does not",
        "positive",
        mention="A&E",
        entity_type="Clause",
    )
    assert check_rules(result) == []


def test_negation_next_to_an_ordinary_entity_is_still_flagged() -> None:
    result = _result(
        "Nora did not open the gate", "positive", mention="gate", entity_type="Entity"
    )
    assert [f.category for f in check_rules(result)] == ["polarity"]


def test_negation_with_negative_polarity_is_fine() -> None:
    assert check_rules(_result("Nora did not open the gate", "negative")) == []


def test_no_negation_is_fine() -> None:
    assert check_rules(_result("Nora sang", "positive")) == []


def test_contraction_is_flagged() -> None:
    findings = check_rules(_result("Nora didn't leave", "positive"))
    assert [f.category for f in findings] == ["polarity"]


def test_obligation_word_with_modality_none_is_flagged() -> None:
    findings = check_rules(
        _result("The Supplier shall deliver the Goods", modality="none")
    )
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "modality")]


def test_obligation_word_with_modality_obligation_is_fine() -> None:
    assert (
        check_rules(
            _result("The Supplier shall deliver the Goods", modality="obligation")
        )
        == []
    )


def test_obligation_word_with_modality_permission_is_flagged() -> None:
    findings = check_rules(
        _result("The Supplier shall deliver the Goods", modality="permission")
    )
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "modality")]


def test_permission_word_with_modality_none_is_flagged():
    findings = check_rules(_result("The Buyer is permitted to cancel"))
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "modality")]


def test_permission_word_with_obligation_is_flagged():
    assert check_rules(_result("The Buyer is allowed to cancel", modality="obligation"))


def test_permission_word_with_permission_is_fine():
    assert (
        check_rules(_result("The Buyer is permitted to cancel", modality="permission"))
        == []
    )


def test_may_asserted_with_none_is_flagged():
    assert check_rules(_result("The Buyer may cancel"))


def test_may_speculative_is_skipped():
    assert check_rules(_result("It may rain", factuality="speculative")) == []


def test_can_is_never_permission():
    assert check_rules(_result("A bird can fly")) == []


def test_both_words_are_not_judged():
    assert check_rules(_result("The Buyer shall pay and may cancel")) == []


def test_may_finding_is_weak_but_permitted_is_not():
    weak = check_rules(_result("The Buyer may cancel"))
    strong = check_rules(_result("The Buyer is permitted to cancel"))
    assert weak[0].score == 0.5
    assert strong[0].score is None


def test_may_in_a_date_is_not_permission():
    assert check_rules(_result("Game 1: Monday, May 28 @ 2:00PM")) == []


def _fake_nli(pairs):
    return [[5.0, 0.0, 0.0] if "cat" in h else [0.0, 5.0, 0.0] for _, h in pairs]


def test_nli_contradiction_is_flagged():
    findings = check_nli(_result("a dog barked", mention="cat"), _fake_nli)
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "contradicted")]


def test_nli_entailment_is_fine():
    assert check_nli(_result("a dog barked", mention="dog"), _fake_nli) == []


def test_rules_find_only_the_second_of_three_assertions() -> None:
    result = _result(
        "Nora opened.",
        evidence_texts=[
            "Nora opened.",
            "Nora did not open.",
            "Nora opened.",
        ],
    )
    findings = check_rules(result)
    assert len(findings) == 1
    assert findings[0].assertion_index == 1


def test_nli_finds_only_the_second_of_three_assertions(monkeypatch) -> None:
    checker = SemanticChecker(SemanticCheckSettings(methods=("nli",)))
    monkeypatch.setattr(
        checker,
        "_predict",
        lambda pairs: [[0, 5, 0], [5, 0, 0], [0, 5, 0]],
    )
    findings = checker.check(
        _result(
            "Nora opened.",
            evidence_texts=[
                "Nora opened.",
                "Nora did not open.",
                "Nora opened.",
            ],
        )
    )
    assert len(findings) == 1
    assert findings[0].assertion_index == 1


def test_rules_use_both_evidence_quotes() -> None:
    result = _result(
        "ignored",
        evidence_quotes=("Nora opened.", "Nora did not open."),
    )
    findings = check_rules(result)
    assert [(f.assertion_index, f.category) for f in findings] == [(0, "polarity")]


def test_nli_joins_both_evidence_quotes(monkeypatch) -> None:
    checker = SemanticChecker(SemanticCheckSettings(methods=("nli",)))
    pairs = []

    def predict(value):
        pairs.extend(value)
        return [[0, 5, 0]]

    monkeypatch.setattr(checker, "_predict", predict)
    checker.check(
        _result(
            "ignored",
            evidence_quotes=("Nora opened.", "Nora did not open."),
        )
    )
    assert pairs == [("Nora opened. Nora did not open.", "sit")]


def test_all_finding_categories_are_known(monkeypatch) -> None:
    checker = SemanticChecker(SemanticCheckSettings(methods=("text", "nli")))
    monkeypatch.setattr(checker, "_predict", lambda pairs: [[5, 0, 0]])
    findings = checker.check(_result("He did not pay."))
    assert all(
        finding.category in {"polarity", "modality", "contradicted"}
        for finding in findings
    )


def test_check_meaning_off_returns_nothing():
    from parser.semantic.semantic_check import check_meaning

    assert check_meaning(_result("Nora did not open the gate"), "off") == []


def test_check_meaning_default_is_text():
    from parser.semantic.semantic_check import check_meaning

    findings = check_meaning(_result("Nora did not open the gate"))
    assert [f.category for f in findings] == ["polarity"]


def test_check_meaning_unknown_method_raises():
    import pytest

    from parser.semantic.semantic_check import check_meaning

    with pytest.raises(ValueError):
        check_meaning(_result("Nora sang"), "bogus")


def _entity(id, mention=None, content=None, kind=None):
    words = SimpleNamespace(text=mention) if mention else None
    return SimpleNamespace(id=id, mention=words, content=content, kind=kind)


def _assertion(arguments, relation="deliver", predicate="Evaluation"):
    return SimpleNamespace(
        relation=relation,
        predicate=predicate,
        arguments=[SimpleNamespace(entity_id=e, role=r) for e, r in arguments],
    )


def test_render_puts_the_agent_first() -> None:
    entities = {"g": _entity("g", "Goods"), "s": _entity("s", "Supplier")}
    assertion = _assertion([("g", "patient"), ("s", "agent")])
    assert _assertion_phrase(assertion, entities) == "Supplier deliver Goods"


def test_render_uses_the_content_of_an_entity_without_a_mention() -> None:
    entities = {
        "s": _entity("s", "Supplier"),
        "p": _entity("p", content="the order is late"),
    }
    assertion = _assertion([("s", "agent"), ("p", "theme")], relation="report")
    assert _assertion_phrase(assertion, entities) == "Supplier report the order is late"


def test_render_falls_back_to_the_predicate_name() -> None:
    entities = {"p": _entity("p", "Paris"), "s": _entity("s", "the shop")}
    assertion = _assertion(
        [("p", "object"), ("s", "place")], relation=None, predicate="LocatedIn"
    )
    assert _assertion_phrase(assertion, entities) == "Paris located in the shop"


def test_settings_read_a_combination() -> None:
    settings = SemanticCheckSettings.from_text("text+nli")
    assert settings.methods == ("text", "nli")


def test_settings_off_runs_nothing_and_a_typo_is_refused() -> None:
    assert SemanticCheckSettings.from_text("off").methods == ()
    with pytest.raises(ValueError, match="Unknown semantic check"):
        SemanticCheckSettings.from_text("txt")


def test_checker_combines_text_and_nli(monkeypatch) -> None:
    checker = SemanticChecker(SemanticCheckSettings(methods=("text", "nli")))
    monkeypatch.setattr(checker, "_predict", lambda pairs: [[0.9, 0.05, 0.05]])
    findings = checker.check(_result("He did not pay."))
    assert {finding.category for finding in findings} == {"polarity", "contradicted"}


def test_ensure_available_names_the_missing_package(monkeypatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(ValueError, match="pip install"):
        SemanticChecker(SemanticCheckSettings(methods=("nli",))).ensure_available()
    SemanticChecker(SemanticCheckSettings(methods=("text",))).ensure_available()
