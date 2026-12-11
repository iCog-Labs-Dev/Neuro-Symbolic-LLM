"""Read-only Stage A4 internal benchmark measurements."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import httpx
import jax
import jax.numpy as jnp
import numpy as np

from metrics.representation import gradient_conflict_summary, residual_redundancy
from stages.stage_A.a4.data import A4Data, SequentialAlignmentData
from stages.stage_A.a4.replay import (
    _data_identity,
    checkpoint_replay,
    checkpoint_weights,
    digest,
)

SYMBOLIC_ABLATION_REASON = (
    "The shared predictor gates continuous residual rank channels. The A4 "
    "query and writeback projections act across retrieval and attention and "
    "have no equivalent paired rank channel. The value predictor is training-only."
)


def _masked_batches(blocks, mask, training, count):
    from stages.stage_base import make_eval_set

    batches = make_eval_set(blocks, training.batch_size, count)
    output = []
    for index, ids in enumerate(batches):
        labels = ids
        if mask is not None:
            start = index * training.batch_size
            real = mask[start : start + len(ids)]
            valid = real[:, :-1] & real[:, 1:]
            labels = labels.at[:, 1:].set(jnp.where(valid, ids[:, 1:], -100))
        if bool(jnp.any(labels[:, 1:] != -100)):
            output.append((ids, labels))
    return tuple(output)


def task_gradient_conflict(params, task_batches, batch_loss):
    """Summarize gradients of per-task mean batch CE at the same checkpoint."""
    gradients = {}
    gradient = jax.jit(jax.grad(batch_loss))
    for name, batches in task_batches.items():
        if batches:
            per_batch = [gradient(params, ids, labels) for ids, labels in batches]
            gradients[name] = jax.tree.map(
                lambda *leaves: jnp.mean(jnp.stack(leaves), axis=0), *per_batch
            )
    names = list(gradients)
    pairs = {}
    if len(names) >= 2:
        matrix = np.asarray(gradient_conflict_summary(gradients)["conflict"])
        pairs = {
            f"{left}:{names[j]}": float(matrix[i, j])
            for i, left in enumerate(names)
            for j in range(i + 1, len(names))
            if np.isfinite(matrix[i, j])
        }
    return {
        "status": "measured" if pairs else "insufficient_data",
        "estimator": "gradient_of_mean_ce_over_fixed_task_training_batches",
        "parameters": ["W_sym", "b_sym", "U_out"],
        "split": "train (diagnostic only; no parameter updates)",
        "evaluation_batches": {name: len(task_batches[name]) for name in names},
        "pairs": pairs,
        "mean": float(np.mean(list(pairs.values()))) if pairs else None,
        "max": max(pairs.values()) if pairs else None,
        "reason": None if pairs else "Requires two finite, nonzero task gradients.",
    }


def _validation_batches(data, training):
    if isinstance(data, A4Data):
        return {
            "a4": _masked_batches(
                data.validation, data.validation_mask, training, training.eval_batches
            )
        }
    if isinstance(data, SequentialAlignmentData):
        sets = {
            "shared_validation": (data.validation, data.validation_mask),
            **data.task_eval,
        }
        return {
            name: _masked_batches(blocks, mask, training, training.eval_batches)
            for name, (blocks, mask) in sets.items()
        }
    if data.metadata["validation_scope"] == "shared":
        return {
            "shared_validation": tuple((ids, ids) for ids in data.tasks[0].eval_set)
        }
    return {
        task.name: tuple((ids, ids) for ids in task.eval_set) for task in data.tasks
    }


def _validation_improvements(replay, loss_pair):
    """Use the same validation tokens for fitted and frozen-base CE."""
    from runtime.data_loader import array_fingerprint
    from stages.stage_A.a4.config import load_residual_config

    result = replay.result
    training = replay.config.training
    history = result.get("after_task", [])
    if "validation" not in result and not history:
        raise ValueError("Final A4 validation losses were not recorded")
    recorded = {"a4": result["validation"]} if "validation" in result else history[-1]
    batches_by_domain = _validation_batches(replay.data, training)
    # Sequential aligned groups overlap the shared validation set. The overall
    # improvement uses the shared split, as does the benchmark validation loss.
    primary = (
        ["shared_validation"] if "shared_validation" in recorded else list(recorded)
    )
    improvements = {}
    validation = {}
    for name, batches in batches_by_domain.items():
        counts = [int(jnp.sum(labels[:, 1:] != -100)) for _, labels in batches]
        if not counts or sum(counts) != recorded[name].get("tokens"):
            raise ValueError(
                f"Validation targets differ from the saved A4 evaluation: {name}"
            )
        losses = np.asarray([loss_pair(ids, labels) for ids, labels in batches])
        base, adapted = np.average(losses, axis=0, weights=counts).tolist()
        improvement = base - adapted
        if not np.isfinite(improvement):
            raise ValueError(f"Nonfinite validation improvement: {name}")
        improvements[name] = improvement
        validation[name] = {"base_loss": base, "loss": adapted, "tokens": sum(counts)}
    inherited = load_residual_config(replay.config.residual_config)
    config = replay.config.to_dict()
    del config["residual_config"], config["training"]["output_dir"]
    adapter = asdict(inherited.adapter)
    del adapter["rank"]
    inherited_training = asdict(inherited.training)
    del inherited_training["output_dir"]
    pair = replay.metadata.get("a3_pairing") or {}
    data = replay.data
    provenance = data.provenance if hasattr(data, "provenance") else data.metadata
    condition = {
        "config": config,
        "inherited_adapter": adapter,
        "inherited_objective": asdict(inherited.objective),
        "inherited_training": inherited_training,
        "layers": replay.metadata["layers"],
        "frozen": pair.get("frozen") or replay.model.continuous.sub.pairing_identity(),
        "source": replay.metadata["source_sha256"],
        "bank": replay.metadata["bank_snapshot"],
        "retrieval_backend": replay.metadata["retrieval_backend"],
        "native_library": replay.metadata.get("native_library_sha256"),
        "precision": replay.arguments.precision,
        "max_grad_norm": replay.arguments.max_grad_norm,
        "runtime_pairing": pair.get("runtime_data_sha256"),
        "dataset": _data_identity(provenance),
        "validation": {
            name: [
                (array_fingerprint(ids), array_fingerprint(labels))
                for ids, labels in batches
            ]
            for name, batches in batches_by_domain.items()
        },
    }
    return {
        "status": "measured",
        "baseline": "frozen base model without A3 residual or A4 head",
        "validation": validation,
        "loss_improvement": float(np.mean([improvements[name] for name in primary])),
        "domain_loss_improvement": improvements,
        "matched_condition_sha256": hashlib.sha256(
            json.dumps(condition, sort_keys=True).encode()
        ).hexdigest(),
    }


def _forward_metrics(replay, ablate):
    from stages.stage_A.a3.a3_tail import residual_modify

    model, data = replay.model, replay.data
    continuous, frozen = model.continuous, replay.frozen
    symbolic = replay.params["symbolic"]
    training = replay.config.training

    def ce(logits, labels):
        return continuous.sub.compute_loss(logits, labels, losses=("CE",))

    def losses_at_head(params, ids, labels):
        clean, base_logits = continuous.clean_pass(ids)
        latents = continuous.predict_latents(frozen, clean)
        result = model.forward_at_latents(frozen, params, ids, latents)
        return ce(base_logits, labels), ce(result.logits, labels)

    def head_loss(params, ids, labels):
        return losses_at_head(params, ids, labels)[1]

    tasks = getattr(data, "tasks", ())
    task_batches = {
        task.name: _masked_batches(
            task.train_blocks,
            getattr(task, "train_mask", None),
            training,
            training.eval_batches,
        )
        for task in tasks
    }
    if isinstance(data, A4Data):
        test = {"a4": (data.test, data.test_mask)}
    elif isinstance(data, SequentialAlignmentData):
        test = {"shared_test": (data.test, data.test_mask)}
    else:
        test = {name: (blocks, None) for name, blocks in data.test_blocks.items()}
    test_sets = {
        name: tuple(
            labels
            for _, labels in _masked_batches(
                blocks, mask, training, training.test_batches
            )
        )
        for name, (blocks, mask) in test.items()
        if blocks is not None
    }

    @jax.jit
    def gated_loss(params, labels):
        # All excluded labels are padding in the replayed A4 test sets. A safe
        # token ID there leaves earlier valid predictions unchanged by causality.
        ids = jnp.where(labels == -100, 0, labels)
        clean, _ = continuous.clean_pass(ids)
        latents = continuous.predict_latents(frozen, clean)
        projections = {
            layer: params[f"layer_{layer}"]["B"] for layer in continuous.layers
        }
        modify = residual_modify(latents, projections, continuous.scale)
        result = continuous.sub.run_with_interception(
            ids,
            modify_fn=model.symbolic.modify_fn(symbolic, modify),
            intercept_layers=continuous.layers,
        )
        return ce(result.logits, labels)

    return {
        "task_gradient_conflict": (
            _measure(lambda: task_gradient_conflict(symbolic, task_batches, head_loss))
            if tasks
            else {
                "status": "insufficient_data",
                "reason": "Standalone aligned A4 has one training task.",
            }
        ),
        "validation_improvement": _measure(
            lambda: _validation_improvements(
                replay,
                jax.jit(lambda ids, labels: losses_at_head(symbolic, ids, labels)),
            )
        ),
        "ablation_fidelity": _measure(
            lambda: ablate(gated_loss, continuous.adapter_params(frozen), test_sets)
        ),
    }


def _measure(operation):
    try:
        return operation()
    except (
        ArithmeticError,
        AttributeError,
        BadZipFile,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        httpx.HTTPError,
    ) as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}


def evaluate_checkpoint(
    run_dir: Path, result: dict[str, Any], ablate: Any
) -> dict[str, Any]:
    """Measure separate diagnostics so unavailable inputs do not hide valid evidence."""

    def redundancy():
        _, residual, checkpoint_meta = checkpoint_weights(run_dir, result)
        return {
            "status": "measured",
            "checkpoint_sha256": digest(run_dir / "checkpoints/a4-final.npz"),
            "scope": "continuous A/B matrices bound to the final A4 checkpoint",
            "frozen_residual_sha256": checkpoint_meta["frozen_residual_sha256"],
            "layers": {
                name: {
                    key: float(value)
                    for key, value in residual_redundancy(
                        block["A"], block["B"]
                    ).items()
                }
                for name, block in residual.items()
            },
        }

    def forward_metrics():
        with checkpoint_replay(
            run_dir, internal_metrics=True, allow_source_change=True
        ) as replay:
            if replay.checkpoint_sha256 != residual["checkpoint_sha256"]:
                raise ValueError("Final A4 checkpoint changed during evaluation")
            return {
                **_forward_metrics(replay, ablate),
                "changed_training_sources": replay.changed_sources,
            }

    residual = _measure(redundancy)
    forward = (
        _measure(forward_metrics) if residual["status"] == "measured" else residual
    )
    metrics: dict[str, Any] = {
        name: forward.get(name, forward)
        for name in (
            "task_gradient_conflict",
            "ablation_fidelity",
            "validation_improvement",
        )
    }
    metrics["ablation_fidelity"] = {
        **metrics["ablation_fidelity"],
        "scope": "continuous residual rank channels with the trained A4 head active",
        "symbolic_head": {
            "status": "not_applicable",
            "reason": SYMBOLIC_ABLATION_REASON,
        },
    }
    return {
        "contract_version": "a4-internal-metrics-v1",
        "checkpoint_sha256": residual.get("checkpoint_sha256"),
        "changed_training_sources": forward.get("changed_training_sources"),
        "residual_direction_redundancy": residual,
        **metrics,
    }
