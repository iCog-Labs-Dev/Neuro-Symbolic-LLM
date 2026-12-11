"""Restore a completed A4 run for read-only checkpoint evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from runtime.data_loader import RuntimeData
    from stages.stage_A.a4.data import A4Data, SequentialAlignmentData

REPO_ROOT = Path(__file__).resolve().parents[3]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def recorded_training_state_source(meta: dict[str, Any], result: dict[str, Any]) -> str:
    """Validate an explicit protocol identity without guessing for old runs."""
    source = meta.get("training_state_source")
    if source != result.get("training_state_source"):
        raise ValueError("Training state source differs between metadata and results")
    if source is None:
        return "unspecified-legacy"
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Training state source must be a nonempty string")
    return source


def training_arguments(
    meta: dict[str, Any], *, native_library: Path | None = None
) -> argparse.Namespace:
    """Resolve recorded inputs independently of the measurement's working directory."""
    values = meta.get("training_arguments")
    if values is None:
        from experiments.run_stage_a4 import parse_args

        argv = list(meta["argv"][1:])
        if native_library is not None:
            if "--native-library" in argv:
                index = argv.index("--native-library")
                argv[index + 1] = str(native_library.resolve(strict=True))
            else:
                argv.extend(
                    ("--native-library", str(native_library.resolve(strict=True)))
                )
        values = vars(parse_args(argv))
    else:
        values = dict(values)
    base = Path(meta.get("working_directory", REPO_ROOT))
    for name in (
        "config",
        "warm_start",
        "train_sources",
        "validation_sources",
        "test_sources",
        "task_eval_sources",
        "alignment_labels",
        "runtime_config",
        "patterns",
        "embeddings",
        "native_library",
    ):
        if values.get(name) is not None:
            values[name] = (base / values[name]).resolve()
    return argparse.Namespace(**values)


def source_changes(meta: dict[str, Any], *, root: Path = REPO_ROOT) -> list[str]:
    changed = []
    for name, expected in meta["source_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Recorded source path leaves the checkout")
        if not path.is_file() or digest(path) != expected:
            changed.append(name)
    return changed


def _data_identity(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _data_identity(item) for key, item in value.items() if key != "path"
        }
    if isinstance(value, list):
        return [_data_identity(item) for item in value]
    return value


@dataclass
class A4Replay:
    model: Any
    params: Any
    state: Any
    optimizer: Any
    frozen: Any
    data: Any
    bank: Any
    config: Any
    retriever: Any
    arguments: argparse.Namespace
    metadata: dict[str, Any]
    result: dict[str, Any]
    changed_sources: list[str]
    checkpoint_sha256: str


def checkpoint_weights(run: Path, result: dict[str, Any]):
    """Read the final head and its frozen A/B companion without optimizer state."""
    import numpy as np

    from stages.results import load_params

    checkpoint = run / "checkpoints/a4-final.npz"
    with np.load(checkpoint, allow_pickle=False) as archive:
        checkpoint_meta = json.loads(str(archive["__metadata__"]))
    weights = load_params(checkpoint)
    if not weights or not all(
        name.startswith(("symbolic.", "value.")) for name in weights
    ):
        raise ValueError("Expected A4 head weights in the final checkpoint")
    residual = load_params(run / "params/a3-frozen.npz")
    fingerprint = hashlib.sha256()
    for layer, matrices in sorted(residual.items()):
        if not layer.startswith("layer_") or set(matrices) != {"A", "B"}:
            raise ValueError("Expected continuous residual A/B matrices")
        a, b = matrices["A"], matrices["B"]
        if (
            a.ndim != 2
            or a.shape != b.T.shape
            or not a.size
            or any(
                not np.issubdtype(value.dtype, np.floating)
                or not np.isfinite(value).all()
                for value in matrices.values()
            )
        ):
            raise ValueError("Invalid continuous residual A/B matrices")
        # Same byte layout as training.residual_fingerprint.
        for name, value in sorted(matrices.items()):
            fingerprint.update(f"{layer}/{name}".encode())
            fingerprint.update(value.tobytes())
    if not residual or any(
        record.get("frozen_residual_sha256") != fingerprint.hexdigest()
        for record in (checkpoint_meta, result)
    ):
        raise ValueError("Frozen residual does not match the final A4 checkpoint")
    return weights, residual, checkpoint_meta


@contextmanager
def checkpoint_replay(
    run: Path,
    *,
    native_library: Path | None = None,
    output_layout: str | None = None,
    allow_source_change: bool = False,
    substrate: Any = None,
    internal_metrics: bool = False,
    allow_sequential_aligned: bool = False,
) -> Iterator[A4Replay]:
    status, result = read_json(run / "status.json"), read_json(run / "results.json")
    if (
        any(row.get("stage") != "A4" for row in (status, result))
        or status.get("status") != "completed"
    ):
        raise ValueError("A completed Stage A4 run is required")
    meta = read_json(run / "meta.json")
    training_state_source = recorded_training_state_source(meta, result)
    changed = source_changes(meta)
    if changed and not allow_source_change:
        raise ValueError(
            "Training source changed: "
            + ", ".join(changed)
            + "; use --allow-source-change only for an explicitly recorded runtime comparison"
        )
    native = meta["retrieval_backend"] == "native"
    if not internal_metrics and not native:
        raise ValueError("Latency measurement requires a native-backend A4 run")
    original = training_arguments(meta, native_library=native_library)
    mode = getattr(original, "data_mode", "aligned")
    supported_modes = (
        {"aligned", "sequential-aligned"} if allow_sequential_aligned else {"aligned"}
    )
    if not internal_metrics and mode not in supported_modes:
        if allow_sequential_aligned:
            raise ValueError(
                "A4 latency requires an aligned or sequential-aligned run with source provenance"
            )
        raise ValueError("A4 diagnostics require an aligned run with source provenance")

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import torch

    from experiments.run_stage_a4 import _resolve_substrate
    from residual import ResidualAdapter
    from residual.symbolic_head.jax_head import Retriever, SymbolicHead
    from stages.stage_A.a3 import A3Model
    from stages.stage_A.a4.checkpoint import restore_a3_weights, unpack_head_params
    from stages.stage_A.a4.config import load_config, load_residual_config
    from stages.stage_A.a4.data import SequentialAlignmentData, load_data
    from stages.stage_A.a4.model import A4Model
    from stages.stage_A.a4.training import init_params, residual_fingerprint
    from symbolic_memory.bank import load_bank

    if native and not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("A real JAX GPU is required")
    config = load_config(run / "config.yaml", recorded=True)
    if not internal_metrics and not config.training.jit:
        raise ValueError("Latency measurement requires the compiled A4 path")
    jax.config.update("jax_default_matmul_precision", original.precision)
    torch.set_num_threads(2)
    torch.manual_seed(config.training.seed)
    bank = load_bank(original.patterns, original.embeddings)
    if (
        bank.input_snapshot_sha256 != meta["bank_snapshot"]
        or len(bank.records) < config.minimum_templates
    ):
        raise ValueError(
            "Bank differs from the run or does not meet its configured size requirement"
        )
    if digest(config.residual_config) != meta["residual_config_sha256"]:
        raise ValueError("Inherited residual configuration changed")
    inherited = load_residual_config(config.residual_config)
    pair = meta.get("a3_pairing")
    substrate = _resolve_substrate(
        config.training.model,
        substrate,
        revision=pair["frozen"]["revision"] if pair else None,
    )
    if pair and substrate.pairing_identity() != pair["frozen"]:
        raise ValueError(
            "Replay frozen model revision or tokenizer differs from the paired A3 run"
        )
    adapter = ResidualAdapter(inherited.adapter, substrate.architecture)
    continuous = A3Model(
        substrate,
        layers=meta["layers"],
        rank=inherited.adapter.rank,
        seq_len=config.training.seq_len,
        scale=adapter.scale,
        activation=inherited.adapter.activation,
        config=inherited.objective,
    )
    weights, residual, checkpoint_meta = checkpoint_weights(run, result)
    frozen = restore_a3_weights(continuous, residual)
    data: RuntimeData | A4Data | SequentialAlignmentData
    if mode == "runtime":
        from runtime.data_loader import load_runtime_data, runtime_pairing_fingerprint

        if not pair:
            raise ValueError(
                "Runtime checkpoint replay requires recorded token split fingerprints from its A3 pairing"
            )
        runtime_path = original.runtime_config
        snapshot = run / "provenance/materialized_runtime.yaml"
        if snapshot.is_file():
            runtime_path = snapshot
        training = config.training
        runtime_data = load_runtime_data(
            runtime_path,
            substrate.tokenizer,
            sequence_length=training.seq_len,
            batch_size=training.batch_size,
            eval_batches=training.eval_batches,
            default_epochs=training.epochs,
            epochs_override=original.epochs,
            training_mode="sequential",
        )
        provenance = runtime_data.metadata
        if (
            runtime_pairing_fingerprint(
                runtime_data, runtime_config_sha256=digest(runtime_path)
            )
            != pair["runtime_data_sha256"]
        ):
            raise ValueError("Replay runtime splits differ from the paired A3 run")
        data = runtime_data
    else:
        aligned_data = load_data(original, substrate.tokenizer, bank, config.training)
        if mode == "sequential-aligned" and not isinstance(
            aligned_data, SequentialAlignmentData
        ):
            raise ValueError(
                "Sequential-aligned replay requires task-specific alignment data"
            )
        provenance = aligned_data.provenance
        data = aligned_data
    if _data_identity(provenance) != _data_identity(read_json(run / "data.json")):
        raise ValueError("Replay data differs from the completed training run")
    checkpoint = run / "checkpoints/a4-final.npz"
    checkpoint_hash = digest(checkpoint)
    backend = meta.get("retrieval", {})
    retriever: Retriever
    with ExitStack() as stack:
        if native:
            from symbolic_memory.native_bridge import NativeJaxRetriever

            library = (
                native_library.resolve(strict=True)
                if native_library
                else original.native_library
            )
            if (
                native_library is None
                and digest(library) != meta["native_library_sha256"]
            ):
                raise ValueError(
                    "Native library changed; supply an explicit replacement"
                )
            retriever = stack.enter_context(
                NativeJaxRetriever.from_mork(
                    bank,
                    server_url=original.mork_url,
                    library_path=library,
                    top_m=config.top_m,
                    max_queries=max(
                        1024, config.training.batch_size * config.training.seq_len
                    ),
                    output_layout=(
                        backend.get("output_layout", "packed")
                        if output_layout is None
                        else output_layout
                    ),
                    return_mode=backend.get("return_mode", "sync"),
                )
            )
        else:
            from symbolic_memory.jax_bridge import JaxRetriever
            from symbolic_memory.service import RetrievalClient
            from symbolic_memory.storage import MorkTemplateStore

            with MorkTemplateStore(original.mork_url) as store:
                if not store.check_bank(bank)["matches"]:
                    raise ValueError("MORK readback does not match the bank")
            client = stack.enter_context(
                RetrievalClient(
                    original.retrieval_host,
                    original.retrieval_port,
                    bank.input_snapshot_sha256,
                )
            )
            retriever = JaxRetriever(
                client, [row.template_id for row in bank.records], top_m=config.top_m
            )
        try:
            model = A4Model(
                continuous,
                SymbolicHead(
                    continuous.hidden_size,
                    bank.vector_dim,
                    continuous.layers,
                    retriever,
                ),
            )
            params = unpack_head_params(weights)
            expected = init_params(model, config.training.seed)
            if jax.tree.structure(params) != jax.tree.structure(expected):
                raise ValueError("Checkpoint parameter structure differs from A4")
            for actual, template in zip(
                jax.tree.leaves(params), jax.tree.leaves(expected), strict=True
            ):
                if (
                    actual.shape != template.shape
                    or actual.dtype != template.dtype
                    or not np.isfinite(np.asarray(actual)).all()
                ):
                    raise ValueError(
                        "Invalid checkpoint parameter shape, dtype or value"
                    )
            optimizer = (
                None
                if internal_metrics
                else optax.chain(
                    optax.clip_by_global_norm(original.max_grad_norm),
                    optax.adam(config.training.learning_rate),
                )
            )
            state = None
            if optimizer is not None:
                leaves, tree = jax.tree.flatten(optimizer.init(params))
                with np.load(checkpoint, allow_pickle=False) as archive:
                    if {name for name in archive.files if name.startswith("opt/")} != {
                        f"opt/leaf_{i}" for i in range(len(leaves))
                    }:
                        raise ValueError(
                            "Checkpoint optimizer does not match the A4 optimizer"
                        )
                    saved = []
                    for index, template in enumerate(leaves):
                        value = archive[f"opt/leaf_{index}"]
                        if (
                            value.shape != template.shape
                            or value.dtype != template.dtype
                            or not np.isfinite(value).all()
                        ):
                            raise ValueError("Invalid optimizer state")
                        saved.append(jnp.asarray(value))
                state = jax.tree.unflatten(tree, saved)
            fingerprint = residual_fingerprint(model, frozen)
            checkpoint_state_source = checkpoint_meta.get(
                "training_state_source", "unspecified-legacy"
            )
            if (
                internal_metrics
                and mode == "runtime"
                and "training_state_source" not in checkpoint_meta
            ):
                # Runtime checkpoints record this identity in meta.json and
                # results.json, but omit it from the final head archive.
                checkpoint_state_source = training_state_source
            if (
                checkpoint_meta["bank_snapshot_sha256"] != bank.input_snapshot_sha256
                or any(
                    fingerprint != record["frozen_residual_sha256"]
                    for record in (checkpoint_meta, result)
                )
                or checkpoint_meta["updates"] != result["updates"]
                or checkpoint_state_source != training_state_source
            ):
                raise ValueError(
                    "Checkpoint bank, frozen residual, update or training-state identity mismatch"
                )
            before = [
                np.asarray(value).copy() for value in jax.tree.leaves((params, state))
            ]
            yield A4Replay(
                model,
                params,
                state,
                optimizer,
                frozen,
                data,
                bank,
                config,
                retriever,
                original,
                meta,
                result,
                changed,
                checkpoint_hash,
            )
            jax.effects_barrier()
            for left, right in zip(
                before, jax.tree.leaves((params, state)), strict=True
            ):
                np.testing.assert_array_equal(left, np.asarray(right))
            if (
                residual_fingerprint(model, frozen) != fingerprint
                or not substrate.verify_frozen()["params_unchanged"]
            ):
                raise RuntimeError(
                    "Frozen model or residual changed during measurement"
                )
            if digest(checkpoint) != checkpoint_hash:
                raise RuntimeError("Checkpoint file changed during measurement")
        finally:
            jax.effects_barrier()
