"""Integration tests for the export of parse results and the miner hand-off."""

# ruff: noqa: E402

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

pytest.importorskip("hybrid_miner.contracts.semantic_document")

from hybrid_miner.contracts.semantic_document import SemanticDocument

from parser.ontology.catalog import load_ontology_catalog
from parser.semantic import catalog_document_cli, cli, model_config
from parser.semantic.backends import (
    AnthropicBackend,
    CallableBackend,
    OpenAICompatibleBackend,
    OutputTruncatedError,
    TransformersBackend,
)
from parser.semantic.catalog_document_export import export_catalog_documents
from parser.semantic.catalog_student import validate_catalog_student_pair
from parser.semantic.schema import SEMANTIC_CONTRACT_VERSION, SemanticParseResult
from parser.semantic.semantic_parser import (
    ModelGenerationError,
    ModelOutputTruncatedError,
    ReferenceSemanticParser,
    SemanticParseError,
    SemanticParserConfig,
)
from symbolic_pipeline.document_export import export_semantic_documents
from symbolic_pipeline.miner_bundle import load_catalog_bundle
from tests.semantic_fixtures import target


def _source_line(
    document_id: str, source_text: str, corpus_id: str = "corpus-1"
) -> str:
    return json.dumps(
        {
            "document_id": document_id,
            "corpus_id": corpus_id,
            "source_text": source_text,
        },
        ensure_ascii=False,
    )


def _source_text(prompt: str) -> str:
    marker = "Source text:\n"

    if marker not in prompt:
        raise AssertionError(
            "Current parser prompt does not contain the source-text section"
        )

    return prompt.rsplit(marker, 1)[1]


def _answer(*, prompt: str, model: str) -> str:
    """Answer every prompt with a valid extraction of its own source text."""
    return json.dumps(target(_source_text(prompt)))


def _parser(
    generate=_answer,
    catalog=None,
    model_name="teacher-model",
    semantic_checker=None,
    semantic_checker_id=None,
    **config,
):
    config.setdefault("enable_routing", False)
    return ReferenceSemanticParser(
        backend=CallableBackend(generate, provider_name="test-provider"),
        semantic_checker=semantic_checker,
        semantic_checker_id=semantic_checker_id,
        config=SemanticParserConfig(
            model_name=model_name,
            **config,
        ),
        catalog=catalog,
    )


@pytest.fixture(autouse=True)
def disable_routing_for_export_tests(monkeypatch):
    """Build CLI teachers without routing unless a test supplies its own parser."""
    monkeypatch.setattr(
        model_config,
        "SemanticParserConfig",
        partial(SemanticParserConfig, enable_routing=False),
    )


def test_exports_parse_results_and_auditable_rejections(tmp_path: Path) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    student_pairs_path = tmp_path / "student-pairs.jsonl"
    source_text = "  Mira left. 🙂  "
    input_path.write_text(
        "\n".join(
            [
                _source_line("doc-1", source_text),
                "not-json",
                _source_line("doc-1", "A duplicate."),
                _source_line("bad id", "An invalid identifier."),
                _source_line("doc-2", "Sol arrived."),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    calls: list[str] = []

    def generate(*, prompt: str, model: str) -> str:
        calls.append(prompt)
        return _answer(prompt=prompt, model=model)

    result = export_catalog_documents(
        _parser(generate, catalog=load_ontology_catalog(modules=("upper",))),
        input_path=input_path,
        output_path=output_path,
        rejected_path=rejected_path,
        student_pairs_path=student_pairs_path,
    )

    assert (result.accepted, result.rejected) == (2, 3)
    assert len(calls) == 2
    accepted_lines = output_path.read_text(encoding="utf-8").splitlines()
    results = [SemanticParseResult.model_validate_json(line) for line in accepted_lines]
    assert [item.document.document_id for item in results] == ["doc-1", "doc-2"]
    assert results[0].document.source_text == source_text
    assert results[0].provenance.ontology_versions == ["upper-v1"]
    assert accepted_lines == [item.model_dump_json() for item in results]
    rejections = [
        json.loads(line)
        for line in rejected_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [rejection["line_number"] for rejection in rejections] == [2, 3, 4]
    assert "Duplicate source document" in rejections[1]["error"]
    assert rejections[0]["raw_line"] == "not-json"
    pairs = [
        json.loads(line)
        for line in student_pairs_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [pair["document_id"] for pair in pairs] == ["doc-1", "doc-2"]
    assert pairs[0]["contract_version"] == SEMANTIC_CONTRACT_VERSION
    assert json.loads(pairs[0]["label"]) == results[0].extraction.model_dump(
        mode="json"
    )
    assert pairs[0]["parser"] == results[0].provenance.model_dump(mode="json")


def test_rejects_colliding_paths_and_existing_outputs(tmp_path: Path) -> None:
    input_path = tmp_path / "source.jsonl"
    input_path.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    parser = _parser()
    rejected_path = tmp_path / "rejected.jsonl"

    with pytest.raises(ValueError, match="must all differ"):
        export_catalog_documents(
            parser,
            input_path=input_path,
            output_path=input_path,
            rejected_path=rejected_path,
        )
    assert input_path.read_text(encoding="utf-8").startswith('{"document_id"')

    output_path = tmp_path / "parsed.jsonl"
    output_path.write_text("existing\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Output already exists"):
        export_catalog_documents(
            parser,
            input_path=input_path,
            output_path=output_path,
            rejected_path=rejected_path,
        )
    assert output_path.read_text(encoding="utf-8") == "existing\n"


def test_backend_failure_stops_export_without_partial_output(tmp_path: Path) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    input_path.write_text(
        _source_line("doc-1", "Mira left.")
        + "\n"
        + _source_line("doc-2", "Sol arrived.")
        + "\n",
        encoding="utf-8",
    )

    def generate(*, prompt: str, model: str) -> str:
        if "Sol arrived." in prompt:
            raise ConnectionError("model server unavailable")
        return _answer(prompt=prompt, model=model)

    with pytest.raises(ModelGenerationError, match="parser failed"):
        export_catalog_documents(
            _parser(generate),
            input_path=input_path,
            output_path=output_path,
            rejected_path=rejected_path,
        )

    assert not output_path.exists()
    assert not rejected_path.exists()
    assert output_path.with_name(output_path.name + ".partial").exists()
    assert output_path.with_name(output_path.name + ".checkpoint.json").exists()
    assert input_path.read_text(encoding="utf-8").count("\n") == 2


def test_truncated_answer_rejects_only_that_document(tmp_path: Path) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    input_path.write_text(
        _source_line("doc-1", "Mira left.")
        + "\n"
        + _source_line("doc-2", "Sol arrived.")
        + "\n"
        + _source_line("doc-3", "Ana waited.")
        + "\n",
        encoding="utf-8",
    )

    def generate(*, prompt: str, model: str) -> str:
        if "Sol arrived." in prompt:
            raise OutputTruncatedError(
                "ollama stopped at the output-token limit; "
                "raise the profile's token budget"
            )
        return _answer(prompt=prompt, model=model)

    summary = export_catalog_documents(
        _parser(generate),
        input_path=input_path,
        output_path=output_path,
        rejected_path=rejected_path,
    )

    assert (summary.accepted, summary.rejected) == (2, 1)
    results = [
        SemanticParseResult.model_validate_json(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [item.document.document_id for item in results] == ["doc-1", "doc-3"]
    rejection = json.loads(rejected_path.read_text(encoding="utf-8"))
    assert rejection["line_number"] == 2
    assert "output-token limit" in rejection["error"]


def test_truncated_correction_rejects_only_that_document(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        _source_line("doc-1", "Mira left.")
        + "\n"
        + _source_line("doc-2", "Sol arrived."),
        encoding="utf-8",
    )
    output = tmp_path / "accepted.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        if "## VALIDATION CORRECTION" in prompt:
            raise OutputTruncatedError("output-token limit")
        if "Mira left." in prompt:
            return "{}"
        return _answer(prompt=prompt, model=model)

    summary = export_catalog_documents(
        _parser(generate, max_corrections=3),
        input_path=source,
        output_path=output,
        rejected_path=rejected,
    )
    assert len(calls) == 3
    assert (summary.accepted, summary.rejected) == (1, 1)
    assert json.loads(output.read_text())["document"]["document_id"] == "doc-2"
    rejection = json.loads(rejected.read_text())
    assert rejection["line_number"] == 1
    assert "output-token limit" in rejection["error"]


@pytest.mark.parametrize("command", ["export-documents", "build-dataset", None])
def test_export_commands_use_the_requested_correction_budget(
    command, tmp_path, monkeypatch, capsys
):
    source = tmp_path / "source.jsonl"
    annotations = {"source_dataset": "pilot", "source_domain": "news"}
    source.write_text(
        json.dumps({"text": "Mira left.", **annotations}), encoding="utf-8"
    )
    output = tmp_path / "results.jsonl"
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        return "{}" if len(calls) < 3 else json.dumps(target("Mira left."))

    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    main = cli.main if command else catalog_document_cli.main
    args = [command] if command else []
    args.extend(
        ["--input", str(source), "--output", str(output), "--max-corrections", "2"]
    )
    assert main(args) == 0
    assert "Rescued by correction: 1" in capsys.readouterr().out
    assert len(calls) == 3
    assert all("## VALIDATION CORRECTION" in prompt for prompt in calls[1:])
    document = json.loads(output.read_text())["document"]
    assert document["source_text"] == "Mira left."
    metadata = json.loads((tmp_path / "results.metadata.jsonl").read_text())
    assert metadata["document_id"] == document["document_id"]
    assert metadata["corpus_id"] == document["corpus_id"] == "pilot"
    assert annotations.items() <= metadata.items()


def test_e2e_applies_budget_to_teacher_export(tmp_path, monkeypatch, capsys):
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        return "{}"

    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    status = cli.main(
        [
            "e2e",
            "--sentences",
            "Mira left.",
            "--output-dir",
            str(tmp_path / "run"),
            "--max-corrections",
            "2",
        ]
    )
    assert status == 1
    assert "contains no examples" in capsys.readouterr().err
    assert len(calls) == 3
    assert all("## VALIDATION CORRECTION" in prompt for prompt in calls[1:])


def test_cli_uses_selected_catalog_and_reports_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "source.jsonl"
    output_path = tmp_path / "parsed.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    input_path.write_text(
        _source_line("doc-1", "Mira left.") + "\n" + "not-json\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(_answer)
    )

    exit_code = catalog_document_cli.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--rejected-output",
            str(rejected_path),
            "--ontology-module",
            "upper",
        ]
    )

    assert exit_code == 2
    result = SemanticParseResult.model_validate_json(
        output_path.read_text(encoding="utf-8").strip()
    )
    assert result.provenance.ontology_versions == ["upper-v1"]
    assert len(rejected_path.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("command", ["export-documents", "build-dataset", None])
def test_export_commands_refuse_student_profiles(
    command, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        model_config, "create_backend", lambda _: pytest.fail("backend created")
    )
    source = tmp_path / "source.txt"
    source.write_text("Mira left.", encoding="utf-8")
    output = tmp_path / "results.jsonl"
    args = ["--profile", "semantic_document_student"]
    if command:
        args.append(command)
    args.extend(["--input", str(source), "--output", str(output)])

    main = cli.main if command else catalog_document_cli.main
    assert main(args) == 1
    assert "distilled parser" in capsys.readouterr().err
    assert not output.exists()


def test_cli_exports_results_with_the_selected_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    selected = []

    def backend(profile):
        selected.append(profile.name)
        return CallableBackend(_answer)

    monkeypatch.setattr(model_config, "create_backend", backend)
    status = cli.main(
        [
            "--profile",
            "ollama_catalog",
            "export-documents",
            "--input",
            str(source),
            "--output",
            str(tmp_path / "results.jsonl"),
            "--rejected-output",
            str(tmp_path / "rejected.jsonl"),
            "--student-pairs-output",
            str(tmp_path / "pairs.jsonl"),
        ]
    )
    assert status == 0
    assert selected == ["ollama_catalog"]
    assert (tmp_path / "pairs.jsonl").read_text(encoding="utf-8")


def test_miner_export_includes_the_same_bundle_used_to_validate_documents(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    catalog, bundle = load_catalog_bundle()
    export_catalog_documents(
        _parser(catalog=catalog),
        input_path=source,
        output_path=tmp_path / "results.jsonl",
        rejected_path=tmp_path / "rejected.jsonl",
    )
    result = export_semantic_documents(
        tmp_path / "results.jsonl",
        tmp_path / "documents.jsonl",
        tmp_path / "documents.rejected.jsonl",
        bundle=bundle,
        bundle_path=tmp_path / "bundle.json",
    )
    assert result.bundle_path is not None
    assert (
        result.bundle_path.read_text(encoding="utf-8") == bundle.canonical_json() + "\n"
    )


def test_build_dataset_label_matches_export_and_student_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(_source_line("doc-1", "Mira left.") + "\n", encoding="utf-8")
    draft = {
        "entities": [
            {"id": "Departure", "entity_type": " Event ", "mention": {"text": "left"}}
        ],
        "assertions": [
            {
                "predicate": " Event ",
                "arguments": [{"entity_id": "Departure", "role": "Event ID"}],
                "factuality": " Asserted ",
                "confidence": 0.9,
                "evidence": [{"text": "left"}],
            }
        ],
    }
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return json.dumps(draft)

    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    pairs = tmp_path / "pairs.jsonl"
    results = tmp_path / "results.jsonl"
    status = cli.main(
        [
            "build-dataset",
            "--target",
            SEMANTIC_CONTRACT_VERSION,
            "--input",
            str(source),
            "--output",
            str(results),
            "--student-pairs-output",
            str(pairs),
            "--rejected-output",
            str(tmp_path / "rejected.jsonl"),
            "--ontology-module",
            "upper",
        ]
    )
    assert status == 0
    assert len(calls) == 1
    pair = json.loads(pairs.read_text(encoding="utf-8"))
    _, label, rebuilt = validate_catalog_student_pair(
        pair, catalog=load_ontology_catalog(modules=("upper",))
    )
    assert rebuilt.model_dump_json() + "\n" == results.read_text(encoding="utf-8")
    assert json.loads(label) == json.loads(pair["label"])
    assertion = json.loads(label)["assertions"][0]
    assert assertion["predicate"] == "Event"
    assert assertion["factuality"] == "asserted"
    assert assertion["arguments"] == [{"entity_id": "departure", "role": "event_id"}]


def test_dataset_keeps_complete_results_with_a_filtered_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = target("Mira left.")
    payload["assertions"][0]["factuality"] = "speculative"
    monkeypatch.setattr(
        model_config,
        "create_backend",
        lambda _: CallableBackend(lambda **__: json.dumps(payload)),
    )
    (tmp_path / "source.jsonl").write_text(
        _source_line("one", "Mira left.") + "\n", encoding="utf-8"
    )
    assert (
        cli.main(
            [
                "build-dataset",
                "--input",
                str(tmp_path / "source.jsonl"),
                "--output",
                str(tmp_path / "results.jsonl"),
                "--rejected-output",
                str(tmp_path / "rejected.jsonl"),
                "--asserted-only",
            ]
        )
        == 0
    )
    result = SemanticParseResult.model_validate_json(
        (tmp_path / "results.jsonl").read_text(encoding="utf-8")
    )
    assert result.extraction.assertions[0].factuality == "speculative"
    metadata = json.loads(
        (tmp_path / "results.metadata.jsonl").read_text(encoding="utf-8")
    )
    assert metadata["metta"] == []
    assert metadata["metta_asserted_only"] is True


def test_resume_preserves_work_and_does_not_repeat_completed_calls(tmp_path):
    calls = []
    available = False

    def generate(*, prompt, model):
        text = _source_text(prompt)
        calls.append(text)
        if text == "Second." and not available:
            raise ConnectionError("offline")
        return json.dumps(target(text))

    parser = _parser(generate, model_name="resume-review")
    source = tmp_path / "source.txt"
    source.write_text("First.\nSecond.\n", encoding="utf-8")
    options = {
        "input_path": source,
        "output_path": tmp_path / "results.jsonl",
        "rejected_path": tmp_path / "rejected.jsonl",
        "student_pairs_path": tmp_path / "pairs.jsonl",
    }
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "results.jsonl.checkpoint.json"
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["accepted"] == 1
    assert not options["output_path"].exists()
    available = True
    result = export_catalog_documents(parser, **options, resume=True)
    assert result.accepted == 2
    assert calls == ["First.", "Second.", "Second."]
    assert not checkpoint.exists()
    assert len(options["output_path"].read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("changed", ["source", "artifact"])
def test_resume_rejects_changed_inputs_before_generation(tmp_path, changed):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise ConnectionError("offline")

    parser = _parser(generate, model_name="resume-review")
    source = tmp_path / "source.txt"
    source.write_text("First.\n", encoding="utf-8")
    options = {
        "input_path": source,
        "output_path": tmp_path / "results.jsonl",
        "rejected_path": tmp_path / "rejected.jsonl",
    }
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    if changed == "source":
        source.write_text("Changed.\n", encoding="utf-8")
    else:
        partial = tmp_path / "results.jsonl.partial"
        partial.write_text("corrupt", encoding="utf-8")
        state_path = tmp_path / "results.jsonl.checkpoint.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["files"]["documents"]["size"] = 7
        state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 1


def test_exported_results_convert_to_valid_miner_documents(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        _source_line("doc-1", "Mira left.")
        + "\n"
        + _source_line("doc-2", "Sol sang.")
        + "\n",
        encoding="utf-8",
    )
    catalog, bundle = load_catalog_bundle()
    export_catalog_documents(
        _parser(catalog=catalog),
        input_path=source,
        output_path=tmp_path / "results.jsonl",
        rejected_path=tmp_path / "rejected.jsonl",
    )

    converted = export_semantic_documents(
        tmp_path / "results.jsonl",
        tmp_path / "documents.jsonl",
        tmp_path / "documents.rejected.jsonl",
        bundle=bundle,
    )

    assert (converted.accepted, converted.rejected) == (2, 0)
    documents = [
        SemanticDocument.model_validate_json(line)
        for line in (tmp_path / "documents.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [document.document_id for document in documents] == ["doc-1", "doc-2"]
    assert documents[0].assertions[0].predicate == "Event"
    assert documents[0].parser.ontology_versions == catalog.versions


def _outputs(tmp_path, stem):
    return {
        "output_path": tmp_path / f"{stem}.jsonl",
        "rejected_path": tmp_path / f"{stem}.rejected.jsonl",
    }


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_rejections_preserve_raw_source_state_and_annotations(tmp_path):
    source = tmp_path / "input.jsonl"
    text = "ሚራ left.\nSecond line."
    annotations = {"source_dataset": "pilot", "source_domain": "news"}
    raw = json.dumps({"text": text, **annotations}, ensure_ascii=False)
    source.write_text(
        "\n".join(
            [raw, "bad", _source_line("doc-2", "A."), _source_line("doc-3", "B.")]
        ),
        encoding="utf-8",
    )
    candidate = target(text)
    candidate["assertions"][0]["confidence"] = 9
    answers = iter(["{}", json.dumps(candidate), "bad", "[]", json.dumps(target("B."))])
    parser = _parser(lambda **kw: next(answers), max_corrections=2)
    output = _outputs(tmp_path, "parsed")
    result = export_catalog_documents(parser, input_path=source, **output)
    assert (result.accepted, result.rejected) == (1, 3)
    row, invalid, malformed = _rows(result.rejected_path)
    assert (row["kind"], row["line_number"], row["raw_line"]) == (
        "malformed_correction",
        1,
        raw,
    )
    assert row["attempts"] == 3 and row["candidate_attempt"] == 2
    assert row["failed_json"] == candidate and row["annotations"] == annotations
    assert (
        row["document"]["source_text"] == text
        and row["document"]["corpus_id"] == "pilot"
    )
    assert (
        "confidence" in row["errors"][0] and "at least one" in row["initial_errors"][0]
    )
    assert "invalid correction JSON" in row["error"]
    assert row["original_assertion_count"] == row["original_entity_count"] == 0
    assert invalid["kind"] == "invalid_source" and invalid["attempts"] == 0
    assert malformed["kind"] == "initial_response" and malformed["attempts"] == 1
    assert malformed["document"]["document_id"] == "doc-2"
    assert "failed_json" not in malformed and "failed_json" not in invalid
    (accepted,) = _rows(result.output_path)
    assert accepted["document"]["document_id"] == "doc-3"
    assert "attempts" not in accepted


def _failed_export(tmp_path, *texts):
    source = tmp_path / "input.txt"
    source.write_text("".join(text + "\n" for text in texts), encoding="utf-8")
    result = export_catalog_documents(
        _parser(lambda **_: "{}", max_corrections=0),
        input_path=source,
        **_outputs(tmp_path, "first"),
    )
    return result.rejected_path


@pytest.mark.parametrize("command", ["export-documents", "build-dataset", None])
def test_replay_cli_preserves_source_identity_and_uses_normal_writers(
    tmp_path,
    monkeypatch,
    command,
    capsys,
):
    source = tmp_path / "source.jsonl"
    text = "Mira left."
    manifest = {"text": text, "source_dataset": "pilot", "source_domain": "news"}
    source.write_text(
        json.dumps(manifest) + "\n" + _source_line("d2", "Sol arrived."),
        encoding="utf-8",
    )
    initial = iter(
        [{"run_discourse": True}, {}, {"run_discourse": False}, target("Sol arrived.")]
    )
    parser = _parser(
        lambda **_: json.dumps(next(initial)), enable_routing=True, max_corrections=0
    )
    original = export_catalog_documents(
        parser, input_path=source, **_outputs(tmp_path, "original")
    )
    (saved,) = _rows(original.rejected_path)
    before = original.rejected_path.read_bytes()
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        return json.dumps(target(text))

    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    args = [command] if command else []
    args.extend(
        [
            "--retry-rejected",
            str(original.rejected_path),
            "--output",
            str(tmp_path / "recovered.jsonl"),
            "--student-pairs-output",
            str(tmp_path / "pairs.jsonl"),
            "--include-metta",
            "--max-corrections",
            "1",
        ]
    )
    main = cli.main if command else catalog_document_cli.main
    assert main(args) == 0
    assert "Rescued by correction: 1" in capsys.readouterr().out
    (prompt,) = calls
    assert (
        "## VALIDATION CORRECTION" in prompt
        and "Discourse ontology versions:" in prompt
    )
    assert json.loads(prompt.split("Previous JSON:\n")[1]) == saved["failed_json"]
    assert "\n".join(saved["errors"]) in prompt
    (accepted,) = _rows(tmp_path / "recovered.jsonl")
    assert accepted["document"] == saved["document"]
    assert accepted["provenance"]["prompt_version"] == saved["prompt_version"]
    assert (
        accepted["document"]["document_id"]
        != _rows(original.output_path)[0]["document"]["document_id"]
    )
    assert _rows(tmp_path / "recovered.rejected.jsonl") == []
    (metadata,) = _rows(tmp_path / "recovered.metadata.jsonl")
    (pair,) = _rows(tmp_path / "pairs.jsonl")
    assert metadata["metta"] == ["(Event e1)"]
    for row in (metadata, pair):
        assert row["document_id"] == saved["document"]["document_id"]
        assert row["source_dataset"] == "pilot" and row["source_domain"] == "news"
    assert original.rejected_path.read_bytes() == before


def test_repeated_replay_continues_from_last_decoded_candidate(tmp_path):
    source = tmp_path / "input.jsonl"
    raw = _source_line("doc-one", "Mira left.", "corpus")
    source.write_text(raw, encoding="utf-8")
    invalid = target("Mira left.")
    invalid["assertions"][0]["confidence"] = 7
    replies = iter(
        ["{}", "{}", json.dumps(invalid), "{}", "bad", json.dumps(target("Mira left."))]
    )
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        return next(replies)

    teacher = _parser(generate, max_corrections=2)
    first = export_catalog_documents(
        teacher, input_path=source, **_outputs(tmp_path, "first")
    )
    second = export_catalog_documents(
        teacher, retry_rejected=first.rejected_path, **_outputs(tmp_path, "second")
    )
    (original,) = _rows(first.rejected_path)
    (saved,) = _rows(second.rejected_path)
    assert original["attempts"] == original["candidate_attempt"] == 3
    assert saved["kind"] == "malformed_correction"
    assert (saved["attempts"], saved["candidate_attempt"]) == (5, 4)
    for key in (
        "line_number",
        "raw_line",
        "document",
        "initial_errors",
        "original_assertion_count",
        "original_entity_count",
    ):
        assert saved[key] == original[key]
    assert saved["raw_line"] == raw
    assert saved["failed_json"] == {} and saved["errors"] == original["initial_errors"]
    last = export_catalog_documents(
        teacher, retry_rejected=second.rejected_path, **_outputs(tmp_path, "last")
    )
    assert last.accepted == 1 and last.rejected == 0 and len(calls) == 6
    assert first.rescued == second.rescued == 0 and last.rescued == 1
    assert _rows(last.output_path)[0]["provenance"]["repairs"] == [
        {"kind": "model_correction", "detail": "accepted after 5 corrections"}
    ]
    for prompt, state in [(calls[3], original), (calls[4], saved), (calls[5], saved)]:
        details = prompt.split("## VALIDATION CORRECTION")[1]
        errors, previous = details.split("Validation errors:\n")[1].split(
            "\n\nPrevious JSON:\n"
        )
        assert errors == "\n".join(state["errors"])
        assert json.loads(previous) == state["failed_json"]


def test_replay_quarantines_corrupt_state_and_carries_other_kinds(tmp_path):
    source = _failed_export(tmp_path, "Mira left.")
    (valid,) = _rows(source)
    legacy = {"line_number": 11, "raw_line": "raw", "error": "earlier failure"}
    other = [
        legacy,
        dict(valid, kind=None),
        *[
            dict(legacy, kind=kind)
            for kind in ("routing", "initial_response", "parse_error", "other")
        ],
    ]
    corrupt = [
        dict(valid, **fields)
        for fields in [
            {"attempts": True},
            {"attempts": 2},
            {"candidate_attempt": 2},
            {"kind": "malformed_correction"},
            {"annotations": {"bad": "value"}},
            {"errors": []},
            {"original_entity_count": 9},
            {"failed_json": []},
            {"initial_errors": ["stale"]},
            {"document": {}},
        ]
    ]
    old = valid.copy()
    del old["initial_errors"]
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        "bad JSON\n" + "\n".join(map(json.dumps, [*other, *corrupt, old])),
        encoding="utf-8",
    )
    before = mixed.read_bytes()

    def unexpected(**kw):
        pytest.fail("unexpected correction")

    zero = export_catalog_documents(
        _parser(unexpected, max_corrections=0),
        retry_rejected=mixed,
        **_outputs(tmp_path, "zero"),
    )
    rows = _rows(zero.rejected_path)
    assert [row["kind"] for row in rows] == [
        "invalid_rejection",
        "unknown",
        "unknown",
        "routing",
        "initial_response",
        "parse_error",
        "other",
        *(["invalid_rejection"] * len(corrupt)),
        "validation",
    ]
    assert all(row["replay_reason"] for row in rows)
    assert rows[0]["raw_line"] == "bad JSON"
    assert dict(valid, kind="unknown").items() <= rows[2].items()
    assert all(rows[-1][key] == value for key, value in old.items())
    assert mixed.read_bytes() == before
    calls = []

    def generate(**kw):
        calls.append(kw["prompt"])
        return json.dumps(target("Mira left."))

    result = export_catalog_documents(
        _parser(generate),
        retry_rejected=zero.rejected_path,
        **_outputs(tmp_path, "next"),
    )
    assert result.accepted == len(calls) == 1 and result.rejected == len(rows) - 1
    assert "## VALIDATION CORRECTION" in calls[0]


@pytest.mark.parametrize("command", ["export-documents", "build-dataset", None])
def test_replay_requires_exactly_one_input(command, capsys):
    main = cli.main if command else catalog_document_cli.main
    args = [command] if command else []
    with pytest.raises(SystemExit) as help_exit:
        main([*args, "--help"])
    assert help_exit.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "without repeating routing or extraction" in help_text
    assert "interrupted export or replay" in help_text
    parser = (
        cli.build_argument_parser()
        if command
        else catalog_document_cli.build_argument_parser()
    )
    options = parser.parse_args(
        [*args, "--input", "input.txt", "--output", "out.jsonl"]
    )
    assert options.progress_every == 5
    assert (
        f"checkpoint/report interval (default: {options.progress_every} records)"
        in help_text
    )
    for inputs in ([], ["--input", "input.txt", "--retry-rejected", "errors.jsonl"]):
        with pytest.raises(SystemExit) as error:
            main([*args, *inputs, "--output", "out.jsonl"])
        assert error.value.code == 2
        assert "--retry-rejected" in capsys.readouterr().err


def test_replay_incompatible_catalog_or_route_is_preserved(tmp_path):
    source = _failed_export(tmp_path, "One.", "Two.", "Three.")
    rows = _rows(source)
    rows[0]["ontology_versions"] = ["other"]
    rows[1]["prompt_version"] = "unrecognized"
    rows[2]["run_discourse"] = True
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    result = export_catalog_documents(
        _parser(lambda **_: pytest.fail("unexpected call")),
        retry_rejected=source,
        **_outputs(tmp_path, "next"),
    )
    carried = _rows(result.rejected_path)
    assert "ontology" in carried[0].pop("replay_reason")
    for row in carried[1:]:
        assert "prompt" in row.pop("replay_reason")
    assert carried == rows


@pytest.mark.parametrize(
    "collision",
    [
        "same",
        "relative",
        "checkpoint",
        "temporary",
        "partial",
        "existing",
        "symlink",
        "hardlink",
        "dangling",
        "existing-temp",
        "existing-checkpoint",
    ],
)
def test_replay_protects_inputs_and_artifacts(tmp_path, monkeypatch, collision):
    monkeypatch.chdir(tmp_path)
    source = Path("input.jsonl")
    source.write_bytes(b"input")
    output = Path("out.jsonl")
    rejected = Path("errors.jsonl")
    checkpoint = Path("out.jsonl.checkpoint.json")
    temporary = Path("out.jsonl.checkpoint.json.tmp")
    if collision == "same":
        rejected = output
    elif collision == "relative":
        rejected = source.absolute()
    elif collision == "checkpoint":
        rejected = checkpoint
    elif collision == "temporary":
        rejected = temporary
    elif collision == "partial":
        rejected = Path("out.jsonl.partial")
    elif collision == "existing":
        output.write_bytes(b"keep")
    elif collision == "symlink":
        rejected.symlink_to(source)
    elif collision == "hardlink":
        output.hardlink_to(source)
    elif collision == "dangling":
        temporary.symlink_to("missing")
    elif collision == "existing-temp":
        temporary.write_bytes(b"keep")
    else:
        checkpoint.write_bytes(b"keep")

    def snapshot():
        return {
            p: p.readlink() if p.is_symlink() else p.read_bytes()
            for p in tmp_path.iterdir()
        }

    before = snapshot()
    with pytest.raises((FileExistsError, ValueError)):
        export_catalog_documents(
            _parser(), retry_rejected=source, output_path=output, rejected_path=rejected
        )
    assert snapshot() == before


def test_interrupted_replay_requires_same_input_and_settings(tmp_path):
    source = _failed_export(tmp_path, "One.", "Two.")
    original = source.read_bytes()
    options = _outputs(tmp_path, "next")
    calls = []

    def generate(*, prompt, model):
        calls.append(prompt)
        if len(calls) == 2:
            raise ConnectionError("offline")
        return json.dumps(target("One." if len(calls) == 1 else "Two."))

    parser = _parser(generate, max_corrections=2)
    with pytest.raises(ModelGenerationError, match="ConnectionError"):
        export_catalog_documents(parser, retry_rejected=source, **options)
    checkpoint = tmp_path / "next.jsonl.checkpoint.json"
    snapshot = checkpoint.read_bytes()
    state = json.loads(snapshot)
    assert state["line_number"] == state["accepted"] == 1
    assert state["identity"]["max_corrections"] == 2
    partial = tmp_path / "next.jsonl.partial"
    with partial.open("ab") as handle:
        handle.write(b"incomplete")
    prefix = partial.read_bytes()
    for settings in (
        {"max_corrections": 1},
        {"model_name": "other", "max_corrections": 2},
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            export_catalog_documents(
                _parser(generate, **settings),
                retry_rejected=source,
                resume=True,
                **options,
            )
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(parser, input_path=source, resume=True, **options)
    source.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(parser, retry_rejected=source, resume=True, **options)
    source.write_bytes(original)

    alias = tmp_path / "unrelated"
    alias.hardlink_to(partial)
    with pytest.raises(ValueError, match="hard link"):
        export_catalog_documents(parser, retry_rejected=source, resume=True, **options)
    assert alias.read_bytes() == prefix
    alias.unlink()
    temp = tmp_path / "next.jsonl.checkpoint.json.tmp"
    temp.symlink_to(source)
    with pytest.raises(ValueError):
        export_catalog_documents(parser, retry_rejected=source, resume=True, **options)
    temp.unlink()
    assert checkpoint.read_bytes() == snapshot and partial.read_bytes() == prefix
    assert len(calls) == 2
    result = export_catalog_documents(
        parser, retry_rejected=source, resume=True, **options
    )
    assert result.accepted == 2 and result.rejected == 0
    assert [row["document"]["source_text"] for row in _rows(result.output_path)] == [
        "One.",
        "Two.",
    ]
    assert len(_rows(result.metadata_path)) == 2
    assert len(calls) == 3 and calls[2] == calls[1]
    assert all("## VALIDATION CORRECTION" in prompt for prompt in calls)
    assert source.read_bytes() == original and not checkpoint.exists()


def test_default_export_checkpoint_retains_legacy_budget(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("One.", encoding="utf-8")
    options = _outputs(tmp_path, "old")

    def offline(**kwargs):
        raise ConnectionError

    with pytest.raises(ModelGenerationError):
        export_catalog_documents(_parser(offline), input_path=source, **options)
    state = json.loads((tmp_path / "old.jsonl.checkpoint.json").read_bytes())
    assert (
        "max_corrections" not in state["identity"] and "mode" not in state["identity"]
    )
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(
            _parser(max_corrections=0), input_path=source, resume=True, **options
        )
    result = export_catalog_documents(
        _parser(), input_path=source, resume=True, **options
    )
    assert result.accepted == 1


def _scripted_responses(*responses):
    prompts = []
    replies = iter(responses)

    def generate(*, prompt, model):
        prompts.append(prompt)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return json.dumps(reply)

    return generate, prompts


@pytest.mark.parametrize("routing", [True, False])
def test_truncation_before_candidate_continues_without_replay(tmp_path, routing):
    source = tmp_path / "input.jsonl"
    raw = json.dumps(
        {"text": "First.", "source_dataset": "pilot", "source_domain": "news"}
    )
    source.write_text(raw + "\n" + _source_line("second", "Second."), encoding="utf-8")
    replies = [{"run_discourse": False}] if routing else []
    generate, calls = _scripted_responses(
        OutputTruncatedError("token limit"), *replies, target("Second.")
    )
    teacher = _parser(generate, enable_routing=routing, max_corrections=3)
    first = export_catalog_documents(
        teacher, input_path=source, **_outputs(tmp_path, "first")
    )
    (row,) = _rows(first.rejected_path)
    assert row["kind"] == ("routing" if routing else "initial_response")
    assert row["attempts"] == (0 if routing else 1)
    assert "truncated" in row["error"] and "token limit" in row["error"]
    assert row["document"]["source_text"] == "First." and row["raw_line"] == raw
    assert row["annotations"] == {"source_dataset": "pilot", "source_domain": "news"}
    assert (
        not {"failed_json", "errors", "candidate_attempt", "initial_errors"}
        & row.keys()
    )
    assert _rows(first.output_path)[0]["document"]["document_id"] == "second"
    next_run = export_catalog_documents(
        teacher, retry_rejected=first.rejected_path, **_outputs(tmp_path, "replay")
    )
    (carried,) = _rows(next_run.rejected_path)
    assert carried.pop("replay_reason") and carried == row
    assert len(calls) == 2 + len(replies)


@pytest.mark.parametrize("later", [False, True])
def test_truncated_corrections_resume_from_last_decoded_response(
    tmp_path, monkeypatch, later
):
    source = tmp_path / "input.txt"
    source.write_text("One.\nTwo.\n", encoding="utf-8")
    first = target("One.")
    first["assertions"][0]["predicate"] = "UnknownEvent"
    extra = [{}] if later else []
    generate, calls = _scripted_responses(
        first,
        *extra,
        OutputTruncatedError("limit"),
        target("Two."),
        OutputTruncatedError("limit"),
        target("One."),
    )
    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )

    def run(option, path, name):
        return cli.main(
            [
                "export-documents",
                option,
                str(path),
                "--output",
                str(tmp_path / f"{name}.jsonl"),
                "--max-corrections",
                "3",
            ]
        )

    assert run("--input", source, "original") == 2
    original = tmp_path / "original.rejected.jsonl"
    (saved,) = _rows(original)
    assert saved["kind"] == "malformed_correction" and "truncated" in saved["error"]
    assert saved["attempts"] == 2 + len(extra) and saved[
        "candidate_attempt"
    ] == 1 + len(extra)
    assert saved["original_assertion_count"] == saved["original_entity_count"] == 1
    assert "UnknownEvent" in saved["initial_errors"][0]
    assert ("at least one assertion" if later else "UnknownEvent") in saved["errors"][0]
    assert saved["failed_json"] == ({} if later else first)
    assert _rows(tmp_path / "original.jsonl")[0]["document"]["source_text"] == "Two."
    assert len(calls) == saved["attempts"] + 1
    assert run("--retry-rejected", original, "replay") == 2
    replay = tmp_path / "replay.rejected.jsonl"
    (updated,) = _rows(replay)
    assert updated == dict(saved, attempts=saved["attempts"] + 1)
    assert run("--retry-rejected", replay, "final") == 0
    (recovered,) = _rows(tmp_path / "final.jsonl")
    assert recovered["document"] == saved["document"]
    assert recovered["provenance"]["repairs"] == [
        {
            "kind": "model_correction",
            "detail": f"accepted after {updated['attempts']} corrections",
        }
    ]
    assert _rows(tmp_path / "final.rejected.jsonl") == []
    assert len(calls) == saved["attempts"] + 3
    assert calls[-1] == calls[-2] == calls[-4]
    assert "## VALIDATION CORRECTION" in calls[-1]
    assert "\n".join(saved["errors"]) in calls[-1]
    assert json.loads(calls[-1].split("Previous JSON:\n")[1]) == saved["failed_json"]


@pytest.mark.parametrize("replay", [False, True])
def test_fatal_failure_after_truncation_resumes_without_duplicates(
    tmp_path, monkeypatch, capsys, replay
):
    texts = ["One.", "Two.", "Three."]
    if replay:
        source = _failed_export(tmp_path, *texts)
        option = "--retry-rejected"
    else:
        source = tmp_path / "input.txt"
        source.write_text("\n".join(texts), encoding="utf-8")
        option = "--input"
    before = source.read_bytes()
    generate, calls = _scripted_responses(
        target("One."),
        *([] if replay else [{}]),
        OutputTruncatedError("limit"),
        ConnectionError("offline"),
        target("Three."),
    )
    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    args = [
        option,
        str(source),
        "--output",
        str(tmp_path / "out.jsonl"),
        "--max-corrections",
        "3",
    ]
    assert catalog_document_cli.main(args) == 1
    assert "ConnectionError" in capsys.readouterr().err
    checkpoint = tmp_path / "out.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    assert (state["line_number"], state["accepted"], state["rejected"]) == (2, 1, 1)
    assert not (tmp_path / "out.jsonl").exists()
    assert catalog_document_cli.main([*args, "--resume"]) == 2
    assert [r["document"]["source_text"] for r in _rows(tmp_path / "out.jsonl")] == [
        "One.",
        "Three.",
    ]
    (row,) = _rows(tmp_path / "out.rejected.jsonl")
    assert row["line_number"] == 2 and row["document"]["source_text"] == "Two."
    assert (row["attempts"], row["candidate_attempt"]) == (2, 1)
    assert "truncated" in row["error"] and row["failed_json"] == {}
    assert calls[-2] == calls[-1] and len(calls) == (4 if replay else 5)
    assert not checkpoint.exists() and source.read_bytes() == before


def test_internal_error_is_fatal_during_replay(tmp_path, monkeypatch):
    source = _failed_export(tmp_path, "One.")
    parser = _parser(lambda **_: json.dumps(target("One.")))

    def broken(*args, **kwargs):
        raise ValueError("unexpected failure")

    monkeypatch.setattr(parser, "_validate_or_errors", broken)
    with pytest.raises(ValueError, match="unexpected failure"):
        export_catalog_documents(
            parser, retry_rejected=source, **_outputs(tmp_path, "next")
        )
    assert (tmp_path / "next.rejected.jsonl.partial").read_bytes() == b""
    assert (
        json.loads((tmp_path / "next.jsonl.checkpoint.json").read_bytes())[
            "line_number"
        ]
        == 0
    )


def test_checker_failure_keeps_completed_export_progress(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("One.\nTwo.", encoding="utf-8")
    options = _outputs(tmp_path, "checked")
    checked = []

    def checker(result):
        checked.append(result.document.source_text)
        if len(checked) == 2:
            raise ConnectionError("checker unavailable")
        return []

    parser = _parser(semantic_checker=checker, semantic_checker_id="review-v1")
    with pytest.raises(ConnectionError, match="checker unavailable"):
        export_catalog_documents(parser, input_path=source, **options)
    result = export_catalog_documents(parser, input_path=source, resume=True, **options)
    assert checked == ["One.", "Two.", "Two."]
    assert result.accepted == 2 and result.rejected == 0
    assert [r["document"]["source_text"] for r in _rows(result.output_path)] == [
        "One.",
        "Two.",
    ]


@pytest.mark.parametrize(
    "failure", [RuntimeError, SemanticParseError, ModelOutputTruncatedError]
)
def test_checker_failure_stops_cli_export_and_allows_resume(
    tmp_path, monkeypatch, capsys, failure
):
    source = tmp_path / "input.txt"
    source.write_text("One.\nTwo.", encoding="utf-8")
    output = tmp_path / "out.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    checked = []

    def checker(result):
        checked.append(result.document.source_text)
        if len(checked) == 2:
            raise failure("checker unavailable")
        return []

    parser = _parser(semantic_checker=checker, semantic_checker_id="review-v1")
    monkeypatch.setattr(
        catalog_document_cli,
        "build_reference_semantic_parser",
        lambda *args, **kwargs: parser,
    )
    args = [
        "--input",
        str(source),
        "--output",
        str(output),
        "--rejected-output",
        str(rejected),
    ]
    assert catalog_document_cli.main(args) == 1
    assert capsys.readouterr().err == "error: Semantic checker failed\n"
    checkpoint = tmp_path / "out.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    assert (state["line_number"], state["accepted"], state["rejected"]) == (1, 1, 0)
    assert not output.exists()
    assert (tmp_path / "rejected.jsonl.partial").read_bytes() == b""

    assert cli.main(["export-documents", *args, "--resume"]) == 0
    assert checked == ["One.", "Two.", "Two."]
    assert [r["document"]["source_text"] for r in _rows(output)] == ["One.", "Two."]
    assert rejected.read_bytes() == b""


def test_parse_cli_handles_only_checker_runtime_errors(monkeypatch, capsys):
    def checker(result):
        raise RuntimeError("checker unavailable")

    parser = _parser(semantic_checker=checker)
    monkeypatch.setattr(
        cli, "build_reference_semantic_parser", lambda *args, **kwargs: parser
    )
    assert cli.main(["parse", "One."]) == 1
    assert capsys.readouterr().err == "error: Semantic checker failed\n"

    def broken(*args, **kwargs):
        raise RuntimeError("unrelated parser bug")

    monkeypatch.setattr(parser, "parse", broken)
    with pytest.raises(RuntimeError, match="unrelated parser bug"):
        cli.main(["parse", "One."])


def test_structural_rescue_round_trips_through_student_and_miner(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("One.\nTwo.\nThree.", encoding="utf-8")
    catalog, bundle = load_catalog_bundle()
    generate, calls = _scripted_responses(
        {"assertions": [{}, {}]}, target("One."), target("Two."), {}, {}
    )
    result = export_catalog_documents(
        _parser(generate, catalog=catalog),
        input_path=source,
        include_metta=True,
        student_pairs_path=tmp_path / "pairs.jsonl",
        **_outputs(tmp_path, "results"),
    )
    assert (result.accepted, result.rejected, result.rescued) == (2, 1, 1)
    assert len(calls) == 5
    first, second = _rows(result.output_path)
    assert not second["provenance"]["repairs"]
    _, _, rebuilt = validate_catalog_student_pair(
        _rows(result.student_pairs_path)[0], catalog=catalog
    )
    assert rebuilt == SemanticParseResult.model_validate(first)
    assert [item.kind for item in rebuilt.provenance.repairs] == [
        "content_dropped",
        "model_correction",
    ]
    assert _rows(result.metadata_path)[0]["metta"] == ["(Event e1)"]
    converted = export_semantic_documents(
        result.output_path,
        tmp_path / "miner.jsonl",
        tmp_path / "miner.rejected.jsonl",
        bundle=bundle,
    )
    assert converted.accepted == 2 and converted.rejected == 0
    document = SemanticDocument.model_validate(_rows(tmp_path / "miner.jsonl")[0])
    assert document.document_id == rebuilt.document.document_id


@pytest.mark.parametrize("replay", [False, True])
def test_resume_counts_only_completed_structural_rescues(tmp_path, replay):
    texts = ["One.", "Two."]
    options = _outputs(tmp_path, "run")
    if replay:
        options["retry_rejected"] = _failed_export(tmp_path, *texts)
    else:
        options["input_path"] = tmp_path / "source.txt"
        options["input_path"].write_text("\n".join(texts), encoding="utf-8")
    generate, calls = _scripted_responses(
        *([] if replay else [{}]),
        target("One."),
        ConnectionError("offline"),
        target("Two."),
    )
    parser = _parser(generate)
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    assert state["rescued"] == state["accepted"] == 1
    for invalid in (-1, 2, True, 1.0, None, "1", 0):
        checkpoint.write_text(
            json.dumps(dict(state, rescued=invalid)), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="checkpoint"):
            export_catalog_documents(parser, **options, resume=True)
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    result = export_catalog_documents(parser, **options, resume=True)
    assert result.accepted == 2 and result.rescued == (2 if replay else 1)
    assert len(calls) == (3 if replay else 4)
    assert len(_rows(result.output_path)) == 2


@pytest.mark.parametrize("accepted", [0, 1])
def test_legacy_rescued_total_is_unknown_with_prior_acceptances(
    tmp_path, accepted, capsys, monkeypatch
):
    source = tmp_path / "source.txt"
    source.write_text("One.\nTwo." if accepted else "Two.", encoding="utf-8")
    generate, _ = _scripted_responses(
        *([target("One.")] if accepted else []),
        ConnectionError("offline"),
        {},
        target("Two."),
    )
    monkeypatch.setattr(
        model_config, "create_backend", lambda profile: CallableBackend(generate)
    )
    args = ["--input", str(source), "--output", str(tmp_path / "out.jsonl")]
    assert catalog_document_cli.main(args) == 1
    checkpoint = tmp_path / "out.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    del state["rescued"]
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    assert catalog_document_cli.main([*args, "--resume"]) == 0
    label = "unavailable (historical checkpoint)" if accepted else "1"
    assert f"Rescued by correction: {label}" in capsys.readouterr().out


def test_completed_rescue_count_survives_interrupted_finalization(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.txt"
    source.write_text("One.", encoding="utf-8")
    generate, calls = _scripted_responses({}, target("One."))
    parser = _parser(generate)
    options = _outputs(tmp_path, "run")
    rename = Path.rename

    def interrupt(path, destination):
        if destination == options["rejected_path"]:
            raise OSError("rename interrupted")
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(OSError, match="rename interrupted"):
            export_catalog_documents(parser, input_path=source, **options)
    assert options["output_path"].exists()
    result = export_catalog_documents(parser, input_path=source, resume=True, **options)
    assert result.rescued == result.accepted == len(_rows(result.output_path)) == 1
    assert len(calls) == 2


def test_semantic_only_improvement_is_not_a_structural_rescue(tmp_path):
    from types import SimpleNamespace

    source = tmp_path / "source.txt"
    source.write_text("One.", encoding="utf-8")
    improved = target("One.")
    improved["assertions"][0]["confidence"] = 0.8
    generate, calls = _scripted_responses(target("One."), improved)
    finding = SimpleNamespace(
        assertion_index=0, category="confidence", message="Review confidence"
    )

    def checker(result):
        return [finding] if result.extraction.assertions[0].confidence > 0.8 else []

    result = export_catalog_documents(
        _parser(generate, semantic_checker=checker, semantic_checker_id="review-v1"),
        input_path=source,
        **_outputs(tmp_path, "run"),
    )
    assert result.accepted == 1 and result.rescued == 0 and len(calls) == 2
    (row,) = _rows(result.output_path)
    assert row["extraction"]["assertions"][0]["confidence"] == 0.8
    assert row["provenance"]["repairs"] == []


def _resume_options(tmp_path, replay):
    options = _outputs(tmp_path, "run")
    if replay:
        options["retry_rejected"] = _failed_export(tmp_path, "One.", "Two.")
    else:
        options["input_path"] = tmp_path / "source.txt"
        options["input_path"].write_text("One.\nTwo.", encoding="utf-8")
    return options


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "setting,initial,changed",
    [
        ("_max_tokens", 256, 512),
        ("_add_special_tokens", False, True),
        ("_max_output_tokens", 256, 512),
    ],
)
def test_resume_requires_matching_provider_controls(
    tmp_path, monkeypatch, replay, setting, initial, changed
):
    options = _resume_options(tmp_path, replay)
    generate, calls = _scripted_responses(
        target("One."), ConnectionError("offline"), target("Two.")
    )

    def teacher(value):
        if setting == "_max_tokens":
            backend = AnthropicBackend(client=object(), max_tokens=value)
        elif setting == "_add_special_tokens":
            backend = TransformersBackend(
                tokenizer=object(), model=object(), add_special_tokens=value
            )
        else:
            backend = OpenAICompatibleBackend(client=object(), max_output_tokens=value)
        monkeypatch.setattr(backend, "generate", generate)
        return ReferenceSemanticParser(
            backend=backend,
            config=SemanticParserConfig(model_name="test", enable_routing=False),
        )

    with pytest.raises(ModelGenerationError, match="ConnectionError"):
        export_catalog_documents(teacher(initial), **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    snapshot = checkpoint.read_bytes()
    settings = json.loads(snapshot)["identity"]["generation_settings"]
    ordinary = {
        "_max_output_tokens",
        "_max_new_tokens",
        "_think",
        "_temperature",
        "_seed",
        "_num_ctx",
    }
    assert set(settings) == ordinary | {setting}
    assert settings[setting] == initial
    if initial is False:
        assert settings[setting] is False
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(teacher(changed), **options, resume=True)
    assert checkpoint.read_bytes() == snapshot and len(calls) == 2
    if setting in ("_max_tokens", "_add_special_tokens"):
        historical = json.loads(snapshot)
        del historical["identity"]["generation_settings"][setting]
        checkpoint.write_text(json.dumps(historical), encoding="utf-8")
        with pytest.raises(ValueError, match="checkpoint"):
            export_catalog_documents(teacher(initial), **options, resume=True)
        assert len(calls) == 2
        checkpoint.write_bytes(snapshot)
    result = export_catalog_documents(teacher(initial), **options, resume=True)
    assert result.accepted == 2 and result.rescued == (2 if replay else 0)
    assert len(calls) == 3
    assert [r["document"]["source_text"] for r in _rows(result.output_path)] == [
        "One.",
        "Two.",
    ]


@pytest.mark.parametrize("replay", [False, True])
def test_null_provider_controls_match_missing_settings(tmp_path, monkeypatch, replay):
    options = _resume_options(tmp_path, replay)
    generate, calls = _scripted_responses(
        ConnectionError("offline"), target("One."), target("Two.")
    )
    with monkeypatch.context() as patch:
        patch.setattr(CallableBackend, "_max_tokens", None, raising=False)
        patch.setattr(CallableBackend, "_add_special_tokens", None, raising=False)
        with pytest.raises(ModelGenerationError):
            export_catalog_documents(_parser(generate), **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    settings = state["identity"]["generation_settings"]
    assert (
        len(settings) == 6
        and "_max_tokens" not in settings
        and "_add_special_tokens" not in settings
    )
    settings.update(_max_tokens=None, _add_special_tokens=None)
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    result = export_catalog_documents(_parser(generate), **options, resume=True)
    assert result.accepted == 2 and len(calls) == 3


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("routing", [False, True])
def test_normal_resume_checks_routing_and_accepted_prompt_versions(
    tmp_path, routing, legacy
):
    options = _resume_options(tmp_path, False)
    route = [{"run_discourse": True}] if routing else []
    generate, calls = _scripted_responses(
        *route, target("One."), ConnectionError("offline"), *route, target("Two.")
    )
    parser = _parser(generate, enable_routing=routing)
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    identity = state["identity"]
    assert identity["enable_routing"] is routing
    assert identity["ontology_versions"] == parser.ontology_versions
    assert "semantic_checker_id" not in identity
    if legacy:
        for key in ("enable_routing", "ontology_versions", "route_prompt_versions"):
            del identity[key]
        checkpoint.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(
            _parser(generate, enable_routing=not routing), **options, resume=True
        )
    assert len(calls) == 2 + len(route)
    result = export_catalog_documents(parser, **options, resume=True)
    assert result.accepted == 2 and len(calls) == 3 + 2 * len(route)
    assert [r["document"]["source_text"] for r in _rows(result.output_path)] == [
        "One.",
        "Two.",
    ]


def test_historical_unknown_route_with_rejections_refuses_continuation(tmp_path):
    options = _resume_options(tmp_path, False)
    generate, calls = _scripted_responses([], ConnectionError("offline"))
    parser = _parser(generate)
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    for key in ("enable_routing", "ontology_versions", "route_prompt_versions"):
        del state["identity"][key]
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="routing"):
        export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 2


@pytest.mark.parametrize("replay", [False, True])
def test_resume_checks_prompt_and_ontology_without_rerouting_replay(
    tmp_path, monkeypatch, replay
):
    from parser.semantic import semantic_parser

    options = _resume_options(tmp_path, replay)
    generate, calls = _scripted_responses(
        ConnectionError("offline"), target("One."), target("Two.")
    )
    parser = _parser(generate, enable_routing=True)
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    catalog = load_ontology_catalog()
    changed = replace(catalog, versions=(*catalog.versions, "discourse-v2"))
    with pytest.raises(ValueError, match="checkpoint"):
        export_catalog_documents(
            _parser(generate, enable_routing=True, catalog=changed),
            **options,
            resume=True,
        )
    for function in ("build_router_prompt", "build_routed_extraction_prompt"):
        original = getattr(semantic_parser, function)

        def updated(*args, build=original, **kwargs):
            return replace(build(*args, **kwargs), version="changed")

        with monkeypatch.context() as patch:
            patch.setattr(semantic_parser, function, updated)
            with pytest.raises(ValueError, match="checkpoint"):
                export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 1
    if replay:
        result = export_catalog_documents(
            _parser(generate, enable_routing=False), **options, resume=True
        )
        assert result.accepted == 2 and len(calls) == 3
        assert all("## VALIDATION CORRECTION" in prompt for prompt in calls)


@pytest.mark.parametrize("replay", [False, True])
def test_semantic_checker_identity_is_stable_across_resume(tmp_path, replay):
    options = _resume_options(tmp_path, replay)
    generate, calls = _scripted_responses(
        target("One."), ConnectionError("offline"), target("Two.")
    )

    def teacher(identifier):
        return _parser(
            generate, semantic_checker=lambda result: [], semantic_checker_id=identifier
        )

    with pytest.raises(ValueError, match="semantic_checker_id"):
        export_catalog_documents(teacher(None), **options)
    assert not calls
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(teacher("external-v1"), **options)
    for incompatible in (teacher("external-v2"), _parser(generate)):
        with pytest.raises(ValueError, match="checkpoint"):
            export_catalog_documents(incompatible, **options, resume=True)
    assert len(calls) == 2
    result = export_catalog_documents(teacher("external-v1"), **options, resume=True)
    assert result.accepted == 2 and len(calls) == 3


def test_disabled_checker_has_no_export_identity(tmp_path):
    options = _resume_options(tmp_path, False)
    generate, calls = _scripted_responses(
        ConnectionError("offline"), target("One."), target("Two.")
    )
    parser = _parser(
        generate, semantic_checker=lambda _: pytest.fail("disabled"), max_corrections=0
    )
    with pytest.raises(ModelGenerationError):
        export_catalog_documents(parser, **options)
    result = export_catalog_documents(
        _parser(generate, max_corrections=0), **options, resume=True
    )
    assert result.accepted == 2 and len(calls) == 3


def test_historical_mixed_prefix_cannot_prove_rejected_document_route(tmp_path):
    source = tmp_path / "mixed.txt"
    source.write_text("One.\nTwo.\nThree.", encoding="utf-8")
    generate, calls = _scripted_responses(
        target("One."), [], ConnectionError("offline"), target("Three.")
    )
    parser = _parser(generate)
    options = dict(input_path=source, **_outputs(tmp_path, "run"))
    with pytest.raises(ModelGenerationError, match="ConnectionError"):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    current = checkpoint.read_bytes()
    state = json.loads(current)
    assert (state["accepted"], state["rejected"]) == (1, 1)
    for key in ("enable_routing", "ontology_versions", "route_prompt_versions"):
        del state["identity"][key]
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    prefix = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="cannot establish prior routing"):
        export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 3 and prefix == {p: p.read_bytes() for p in tmp_path.iterdir()}
    checkpoint.write_bytes(current)
    run = export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 4 and (run.accepted, run.rejected) == (2, 1)
    assert [r["document"]["source_text"] for r in _rows(run.output_path)] == [
        "One.",
        "Three.",
    ]
    assert [r["raw_line"] for r in _rows(run.rejected_path)] == ["Two."]


def test_legacy_resume_checks_ontology_even_when_general_prompt_matches(tmp_path):
    options = _resume_options(tmp_path, False)
    generate, calls = _scripted_responses(
        target("One."), ConnectionError("offline"), target("Two.")
    )
    parser = _parser(generate)
    with pytest.raises(ModelGenerationError, match="ConnectionError"):
        export_catalog_documents(parser, **options)
    checkpoint = tmp_path / "run.jsonl.checkpoint.json"
    state = json.loads(checkpoint.read_bytes())
    for key in ("enable_routing", "ontology_versions", "route_prompt_versions"):
        del state["identity"][key]
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    catalog = load_ontology_catalog()
    changed = replace(catalog, versions=(*catalog.versions, "discourse-v2"))
    other = _parser(generate, catalog=changed)
    assert other.prompt_version == parser.prompt_version
    with pytest.raises(ValueError, match="route or ontology differs"):
        export_catalog_documents(other, **options, resume=True)
    assert len(calls) == 2
    result = export_catalog_documents(parser, **options, resume=True)
    assert len(calls) == 3 and result.accepted == 2
