"""Export validated semantic parse results from source-record JSONL.

Each accepted source becomes one SemanticParseResult line. The export keeps a
fingerprinted checkpoint, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import re
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from parser.semantic.document_metadata import document_metadata, metadata_path
from parser.semantic.schema import SemanticParseResult, SourceDocument
from parser.semantic.semantic_parser import (
    CorrectionState,
    ModelOutputTruncatedError,
    ReferenceSemanticParser,
    SemanticParseError,
)

_SOURCE_FIELDS = frozenset({"document_id", "corpus_id", "source_text"})
_ANNOTATION_FIELDS = ("source_dataset", "source_domain")
_OPTIONAL_SETTINGS = ("_max_tokens", "_add_special_tokens")
_IDENTIFIER = re.compile(r"^[^\s]+$")


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Counts and paths for one export. Historical rescue totals can be unknown."""

    accepted: int
    rejected: int
    output_path: Path
    rejected_path: Path
    student_pairs_path: Path | None = None
    metadata_path: Path | None = None
    rescued: int | None = None


def _source_fields(raw_line: str) -> tuple[str, str, str]:
    if not raw_line.strip():
        raise ValueError("Source JSONL line cannot be empty")
    value = json.loads(raw_line)
    if not isinstance(value, dict) or set(value) != _SOURCE_FIELDS:
        raise ValueError(
            "Source record requires exactly document_id, corpus_id, and source_text"
        )
    document_id = value["document_id"]
    corpus_id = value["corpus_id"]
    source_text = value["source_text"]
    for name, identifier in (("document_id", document_id), ("corpus_id", corpus_id)):
        if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
            raise ValueError(f"{name} must be a nonempty identifier without whitespace")
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError("source_text must contain non-whitespace text")
    return document_id, corpus_id, source_text


def source_record(
    raw_line: str,
    *,
    jsonl: bool,
    corpus_id: str,
) -> tuple[str, str, str, dict[str, str]]:
    """Reuse sentence and pilot-manifest inputs without losing their metadata."""
    if jsonl:
        value = json.loads(raw_line)
        if isinstance(value, dict) and set(value) == _SOURCE_FIELDS:
            return (*_source_fields(raw_line), {})
        if (
            not isinstance(value, dict)
            or "text" not in value
            or set(value) - {"text", *_ANNOTATION_FIELDS}
        ):
            raise ValueError(
                "Expected source IDs/text or the text/dataset/domain manifest"
            )
        text = value["text"]
        metadata = {}
        for field in _ANNOTATION_FIELDS:
            item = value.get(field)
            if item is not None:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{field} must be nonempty text or null")
                metadata[field] = item
        dataset = metadata.get("source_dataset", corpus_id)
        namespace = dataset if _IDENTIFIER.fullmatch(dataset) else corpus_id
    else:
        text, metadata, namespace = raw_line, {}, corpus_id
    if not isinstance(text, str) or not text.strip():
        raise ValueError("source_text must contain non-whitespace text")
    if not _IDENTIFIER.fullmatch(namespace):
        raise ValueError(
            "Corpus/dataset ID must not contain whitespace; supply --corpus-id"
        )
    identifier = "text-" + sha256(text.encode("utf-8")).hexdigest()
    return identifier, namespace, text, metadata


def _read_rejection(
    raw: str, number: int
) -> tuple[dict[str, Any], CorrectionState | None]:
    """Carry other kinds forward and flag corrupt replayable rows without guessing state."""
    try:
        row = json.loads(raw)
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("line_number"), int)
            or isinstance(row["line_number"], bool)
            or row["line_number"] < 1
            or not isinstance(row.get("raw_line"), str)
            or not isinstance(row.get("error"), str)
        ):
            raise ValueError(
                "Expected a rejection with line_number, raw_line and error"
            )
    except ValueError as error:
        return {
            "line_number": number,
            "raw_line": raw,
            "error": str(error),
            "kind": "invalid_rejection",
            "replay_reason": "Invalid rejection record",
        }, None

    if row.get("kind") is None:
        row["kind"] = "unknown"
    kind = row["kind"]
    if kind not in ("validation", "malformed_correction"):
        row.setdefault(
            "replay_reason", f"No replayable candidate for rejection kind {kind!r}"
        )
        return row, None

    try:
        state = CorrectionState.model_validate(
            {key: row[key] for key in CorrectionState.model_fields if key in row}
        )
        if state.annotations.keys() - set(_ANNOTATION_FIELDS):
            raise ValueError("Unexpected source annotations")
        if (kind == "validation") != (state.attempts == state.candidate_attempt):
            raise ValueError("Candidate attempt does not match the rejection kind")
    except ValueError as error:
        if isinstance(error, ValidationError):
            problem = error.errors(include_url=False, include_input=False)[0]
            field = ".".join(map(str, problem["loc"]))
            reason = f"{field}: {problem['msg']}" if field else problem["msg"]
        else:
            reason = str(error)
        row.update(
            kind="invalid_rejection",
            replay_reason=f"Invalid correction state: {reason}",
        )
        return row, None
    return row, state


def _process_record(
    parser: ReferenceSemanticParser,
    raw: str,
    number: int,
    *,
    replay: bool,
    jsonl: bool,
    corpus_id: str,
    seen: set[tuple[str, str]],
    completed: bool,
) -> tuple[SemanticParseResult | None, dict[str, str], dict[str, Any]]:
    """Resolve one input, rebuilding only its identity for completed records."""
    row: dict[str, Any] = {"line_number": number, "raw_line": raw}
    saved = None
    if replay:
        row, saved = _read_rejection(raw, number)
        if saved is None:
            return None, {}, row
        document, annotations = saved.document, saved.annotations
    else:
        try:
            doc_id, corpus, text, annotations = source_record(
                raw, jsonl=jsonl, corpus_id=corpus_id
            )
            document = SourceDocument(
                document_id=doc_id, corpus_id=corpus, source_text=text
            )
        except ValueError as error:
            row.update(kind="invalid_source", attempts=0, error=str(error))
            return None, {}, row

    key = document.corpus_id, document.document_id
    if key in seen:
        row.update(
            kind="duplicate",
            error=f"Duplicate source document {key!r}",
            document=document.model_dump(mode="json"),
            annotations=annotations,
        )
        row.setdefault("attempts", 0)
        return None, annotations, row
    seen.add(key)
    if completed:
        return None, annotations, row

    if saved is not None:
        reason = (
            "No additional corrections requested"
            if parser.max_corrections == 0
            else parser.replay_incompatibility(saved)
        )
        if reason:
            row["replay_reason"] = reason
            return None, annotations, row
        row.pop("replay_reason", None)

    try:
        if saved is None:
            result = parser.parse_document(document, annotations=annotations)
        else:
            result = parser.retry_rejected(saved)
    except (SemanticParseError, ModelOutputTruncatedError) as error:
        message = str(error)
        if isinstance(error, ModelOutputTruncatedError):
            message = (
                f"Document {document.document_id!r}: truncated model output: {error}"
            )
        row.update(kind=error.kind, attempts=error.attempts, error=message)
        if error.correction is not None:
            row.update(error.correction.model_dump(mode="json"))
        else:
            row.update(
                document=document.model_dump(mode="json"), annotations=annotations
            )
        return None, annotations, row
    return result, annotations, row


def export_catalog_documents(
    parser: ReferenceSemanticParser,
    *,
    input_path: str | Path | None = None,
    retry_rejected: str | Path | None = None,
    output_path: str | Path,
    rejected_path: str | Path,
    student_pairs_path: str | Path | None = None,
    corpus_id: str | None = None,
    metadata_output: str | Path | None = None,
    include_metta: bool = False,
    asserted_only: bool = False,
    resume: bool = False,
    progress_every: int = 100,
) -> ExportResult:
    """Export one source or replay saved failures, checkpointing both modes.

    Use distinct, new output paths. Resume requires matching settings and
    unchanged input and output prefixes. A prior acceptance cannot establish
    which route produced a rejection lacking prompt and ontology metadata.
    """
    import sys

    if not isinstance(parser, ReferenceSemanticParser):
        raise ValueError("Document export requires a teacher parser")
    if progress_every < 1:
        raise ValueError("progress_every must be positive")
    replay = retry_rejected is not None
    source_path = retry_rejected if retry_rejected is not None else input_path
    if source_path is None or (replay and input_path is not None):
        raise ValueError("Supply exactly one input file or retry_rejected file")
    source, accepted, rejected = (
        Path(source_path),
        Path(output_path),
        Path(rejected_path),
    )
    outputs = {
        "documents": accepted,
        "rejected": rejected,
        "metadata": (
            Path(metadata_output)
            if metadata_output is not None
            else metadata_path(accepted)
        ),
    }
    if student_pairs_path is not None:
        outputs["pairs"] = Path(student_pairs_path)
    checkpoint = accepted.with_name(accepted.name + ".checkpoint.json")
    partials = {
        name: path.with_name(path.name + ".partial") for name, path in outputs.items()
    }
    temporary = checkpoint.with_name(checkpoint.name + ".tmp")
    paths = [source, checkpoint, temporary, *outputs.values(), *partials.values()]
    resolved = {path.resolve() for path in paths}
    if len(resolved) != len(paths) or any(
        resolved.intersection(path.parents) for path in resolved
    ):
        raise ValueError("Input and output paths must all differ")
    if not source.is_file():
        raise FileNotFoundError(f"Source file not found: {source}")
    for path in paths[1:]:
        if path.is_symlink():
            raise ValueError(f"Export artifacts must not use symlinks: {path}")
        if path.exists():
            if path.samefile(source) or path.stat().st_nlink > 1:
                raise ValueError(
                    "Input and output paths must all differ and avoid hard links"
                )
            if not resume or path == temporary:
                raise FileExistsError(f"Output already exists: {path}")
            if not path.is_file():
                raise ValueError(f"Expected a regular export artifact: {path}")
    generation_settings = {
        name: getattr(parser._backend, name, None)
        for name in (
            "_max_output_tokens",
            "_max_new_tokens",
            "_think",
            "_temperature",
            "_seed",
            "_num_ctx",
        )
    }
    for name in _OPTIONAL_SETTINGS:
        value = getattr(parser._backend, name, None)
        if value is not None:
            generation_settings[name] = value
    identity = {
        "source_sha256": _file_digest(source),
        "source_path": str(source.resolve()),
        "outputs": {name: str(path.resolve()) for name, path in outputs.items()},
        "model": parser.model_name,
        "provider": parser.provider_name,
        "prompt_version": parser.prompt_version,
        "model_revision": getattr(parser, "_model_revision", None),
        "generation_settings": generation_settings,
        "ontology_versions": parser.ontology_versions,
        "route_prompt_versions": parser.export_prompt_versions(replay=replay),
        "corpus_id": corpus_id,
        "include_metta": include_metta,
        "asserted_only": asserted_only,
    }
    # Omitting one keeps default-budget export checkpoints compatible.
    if replay or parser.max_corrections != 1:
        identity["max_corrections"] = parser.max_corrections
    if replay:
        identity["mode"] = "retry_rejected"
    else:
        identity["enable_routing"] = parser.enable_routing
    if replay or parser.require_structured_output:
        identity["require_structured_output"] = parser.require_structured_output
    if parser.max_corrections and parser.semantic_checker is not None:
        checker_id = parser.semantic_checker_id
        if not isinstance(checker_id, str) or not checker_id.strip():
            raise ValueError(
                "Export with an active semantic checker requires a stable semantic_checker_id"
            )
        identity["semantic_checker_id"] = checker_id
    state: dict[str, Any] = {
        "identity": identity,
        "line_number": 0,
        "accepted": 0,
        "rescued": 0,
        "rejected": 0,
        "complete": False,
        "files": {},
    }
    if resume:
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or not isinstance(state.get("identity"), dict):
            raise ValueError("Invalid export checkpoint identity")
        if not isinstance(state.get("files"), dict) or set(state["files"]) != set(
            outputs
        ):
            raise ValueError("Export checkpoint has an invalid artifact set")
        if any(
            not isinstance(state.get(name), int)
            or isinstance(state[name], bool)
            or state[name] < 0
            for name in ("line_number", "accepted", "rejected")
        ) or not isinstance(state.get("complete"), bool):
            raise ValueError("Export checkpoint has invalid counters")
        if state["accepted"] + state["rejected"] != state["line_number"]:
            raise ValueError("Export checkpoint has inconsistent counters")
        _check_resume_identity(state, identity)
        # A missing counter stays unknown if older accepted rows lack provenance.
        if "rescued" not in state and not state["accepted"]:
            state["rescued"] = 0
        if "rescued" in state and (
            not isinstance(state["rescued"], int)
            or isinstance(state["rescued"], bool)
            or not 0 <= state["rescued"] <= state["accepted"]
        ):
            raise ValueError("Export checkpoint has an invalid rescued count")
        for name, partial in partials.items():
            path = partial if partial.exists() else outputs[name]
            if not partial.exists() and not state["complete"]:
                raise ValueError(f"Missing partial export: {partial}")
            record = state["files"][name]
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("size"), int)
                or isinstance(record["size"], bool)
                or record["size"] < 0
                or not isinstance(record.get("sha256"), str)
            ):
                raise ValueError("Export checkpoint has invalid artifact fingerprints")
            if state["complete"] and path.stat().st_size != record["size"]:
                raise ValueError(f"Completed export artifact differs: {path}")
            if (
                path.stat().st_size < record["size"]
                or _file_digest(
                    path,
                    record["size"],
                    documents=state if name == "documents" else None,
                )
                != record["sha256"]
            ):
                raise ValueError(f"Export checkpoint artifact differs: {path}")
            if outputs[name].exists() and partial.exists():
                raise FileExistsError(f"Output already exists: {outputs[name]}")
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    if not state["complete"]:
        seen: set[tuple[str, str]] = set()
        try:
            with ExitStack() as files:
                handles, hashes = {}, {}
                for name, partial in partials.items():
                    handle = files.enter_context(
                        partial.open("r+b" if resume else "x+b")
                    )
                    offset = state["files"][name]["size"] if resume else 0
                    handle.truncate(offset)
                    handle.seek(0)
                    digest = sha256()
                    while chunk := handle.read(1024 * 1024):
                        digest.update(chunk)
                    handles[name], hashes[name] = handle, digest

                def write(name: str, payload: str) -> None:
                    content = (payload + "\n").encode("utf-8")
                    handles[name].write(content)
                    hashes[name].update(content)

                def mark() -> None:
                    state["files"] = {
                        name: {
                            "size": handle.tell(),
                            "sha256": hashes[name].hexdigest(),
                        }
                        for name, handle in handles.items()
                    }

                def persist() -> None:
                    for handle in handles.values():
                        handle.flush()
                    _write_checkpoint(checkpoint, state)

                if not resume:
                    mark()
                    persist()
                with source.open(encoding="utf-8") as source_file:
                    for number, line in enumerate(source_file, 1):
                        raw = line.removesuffix("\n").removesuffix("\r")
                        completed = number <= state["line_number"]
                        result, annotations, row = _process_record(
                            parser,
                            raw,
                            number,
                            replay=replay,
                            jsonl=source.suffix.lower() == ".jsonl",
                            corpus_id=corpus_id or source.stem,
                            seen=seen,
                            completed=completed,
                        )
                        if completed:
                            continue
                        if result is None:
                            write(
                                "rejected",
                                json.dumps(
                                    row, ensure_ascii=False, separators=(",", ":")
                                ),
                            )
                            state["rejected"] += 1
                        else:
                            metadata = document_metadata(result, **annotations)
                            if include_metta or asserted_only:
                                from parser.semantic.metta_renderer import (
                                    render_metta,
                                    validate_rendered_metta,
                                )

                                try:
                                    expressions = render_metta(
                                        result, asserted_only=asserted_only
                                    )
                                    validate_rendered_metta(expressions)
                                    metadata["metta"] = expressions
                                    metadata["metta_asserted_only"] = asserted_only
                                except ValueError as error:
                                    metadata["rendering_error"] = str(error)
                            payloads = {
                                "documents": result.model_dump_json(),
                                "metadata": json.dumps(metadata, ensure_ascii=False),
                            }
                            if "pairs" in handles:
                                from parser.semantic.catalog_student import (
                                    make_student_pair,
                                )

                                payloads["pairs"] = json.dumps(
                                    make_student_pair(result, **annotations),
                                    ensure_ascii=False,
                                )
                            for name, payload in payloads.items():
                                write(name, payload)
                            state["accepted"] += 1
                            if "rescued" in state and any(
                                repair.kind == "model_correction"
                                for repair in result.provenance.repairs
                            ):
                                state["rescued"] += 1
                        state["line_number"] = number
                        mark()
                        if number % progress_every == 0:
                            persist()
                            print(
                                f"Processed {number} records | accepted={state['accepted']} rejected={state['rejected']}",
                                file=sys.stderr,
                            )
                state["complete"] = True
                persist()
        except BaseException:
            if state["files"]:
                _write_checkpoint(checkpoint, state)
            raise
    for name, partial in partials.items():
        if partial.exists():
            if outputs[name].exists() or outputs[name].is_symlink():
                raise FileExistsError(f"Output already exists: {outputs[name]}")
            partial.rename(outputs[name])
    checkpoint.unlink()
    return ExportResult(
        state["accepted"],
        state["rejected"],
        accepted,
        rejected,
        outputs.get("pairs"),
        outputs["metadata"],
        rescued=state.get("rescued"),
    )


def _check_resume_identity(state: dict[str, Any], expected: dict[str, Any]) -> None:
    """Compare settings, deferring legacy route checks to the saved document prefix."""
    saved = state["identity"]
    settings = saved.get("generation_settings")
    if isinstance(settings, dict):
        for name in _OPTIONAL_SETTINGS:
            if settings.get(name) is None:
                settings.pop(name, None)
    if "route_prompt_versions" not in saved:
        # Legacy accepted rows can prove their routes during prefix verification.
        # Rejected rows may have no prompt identity at all.
        if state["rejected"] and not state["complete"]:
            raise ValueError(
                "Export checkpoint cannot establish prior routing settings"
            )
        for key in ("route_prompt_versions", "enable_routing", "ontology_versions"):
            if key in expected:
                saved.setdefault(key, expected[key])
    if saved != expected:
        raise ValueError(
            "Export checkpoint does not match input, outputs, or parser settings"
        )


def _file_digest(
    path: Path, limit: int | None = None, *, documents: dict[str, Any] | None = None
) -> str:
    """Verify accepted and rescued totals during the existing prefix hash pass."""
    digest = sha256()
    accepted = rescued = 0
    with path.open("rb") as file:
        remaining = path.stat().st_size if limit is None else limit
        while remaining:
            if documents is None:
                chunk = file.read(min(remaining, 1024 * 1024))
            else:
                chunk = file.readline(remaining)
                if not chunk.endswith(b"\n"):
                    raise ValueError("Export checkpoint ends inside a document")
                try:
                    provenance = json.loads(chunk)["provenance"]
                    prompt_version = provenance["prompt_version"]
                    ontology_versions = provenance["ontology_versions"]
                    repairs = provenance["repairs"]
                    rescued += any(
                        note["kind"] == "model_correction" for note in repairs
                    )
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError("Invalid export checkpoint document") from error
                identity = documents["identity"]
                if (
                    prompt_version not in identity["route_prompt_versions"]
                    or ontology_versions != identity["ontology_versions"]
                ):
                    raise ValueError(
                        "Export checkpoint document route or ontology differs"
                    )
                accepted += 1
            if not chunk:
                raise ValueError(f"Incomplete artifact: {path}")
            digest.update(chunk)
            remaining -= len(chunk)
    if documents is not None and (
        accepted != documents["accepted"]
        or rescued != documents.get("rescued", rescued)
    ):
        raise ValueError("Export checkpoint counters disagree with accepted documents")
    return digest.hexdigest()


def _write_checkpoint(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False)
    temporary.replace(path)
