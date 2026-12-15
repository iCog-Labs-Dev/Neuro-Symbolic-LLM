"""Unit tests for residual compressibility. No model needed."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from metrics.representation import (
    MIN_REFERENCE_IMPROVEMENT,
    compressibility_curve,
    gradient_conflict_summary,
    guarded_compressibility,
    loss_improvement,
    residual_compressibility,
    summarize_gradient_conflicts,
)


def test_loss_improvement_sign() -> None:
    assert float(loss_improvement(3.0, 2.5)) == pytest.approx(0.5)
    assert float(loss_improvement(3.0, 3.2)) == pytest.approx(-0.2)


def test_residual_compressibility() -> None:
    assert float(residual_compressibility(0.4, 0.5)) == pytest.approx(0.8)
    # eps keeps a zero denominator finite.
    assert float(residual_compressibility(0.0, 0.0, eps=1e-3)) == 0.0


def test_negative_eps_raises() -> None:
    with pytest.raises(ValueError, match="eps"):
        residual_compressibility(0.1, 0.2, eps=-1.0)


def test_compressibility_curve_is_relative_to_largest_rank() -> None:
    curve = compressibility_curve({64: 0.50, 1: 0.10, 16: 0.45}, eps=0.0)
    assert list(curve) == [1, 16, 64]
    assert float(curve[1]) == pytest.approx(0.2)
    assert float(curve[16]) == pytest.approx(0.9)
    assert float(curve[64]) == pytest.approx(1.0)


@pytest.mark.parametrize("deltas", [{}, {0: 0.1, 4: 0.2}])
def test_compressibility_curve_rejects_bad_input(deltas: dict[int, float]) -> None:
    with pytest.raises(ValueError):
        compressibility_curve(deltas)


def test_guarded_compressibility_states_and_validation() -> None:
    single = guarded_compressibility({16: 0.2, 8: float("nan")})
    assert single["status"] == "insufficient_ranks"
    assert single["curve"] is None

    small_ref = guarded_compressibility({4: -0.01, 16: MIN_REFERENCE_IMPROVEMENT / 2})
    assert small_ref["status"] == "unreliable_reference"
    assert small_ref["reference_rank"] == 16
    assert small_ref["negative_ranks"] == [4]
    assert small_ref["curve"] is None

    ok = guarded_compressibility({4: 0.05, 8: 0.08, 16: 0.10})
    assert ok["status"] == "ok"
    assert ok["curve"] == pytest.approx({4: 0.5, 8: 0.8, 16: 1.0})

    with pytest.raises(ValueError):
        guarded_compressibility({4: 0.1, 8: 0.2}, min_reference=0.0)
    with pytest.raises(ValueError):
        guarded_compressibility({0: 0.1, 4: 0.2})


def test_gradient_conflict_summary_modes_and_edge_cases() -> None:
    assert summarize_gradient_conflicts is gradient_conflict_summary
    summary = gradient_conflict_summary(
        {
            "t1": {"w": jnp.array([1.0, 0.0])},
            "t2": {"w": jnp.array([-1.0, 0.0])},
            "t3": {"w": jnp.array([0.0, 0.0])},
        }
    )
    assert summary["status"] == "ok"
    assert summary["labels"] == ("t1", "t2", "t3")
    assert int(summary["pair_count"]) == 1
    assert float(summary["mean"]) == pytest.approx(1.0)
    assert float(summary["max"]) == pytest.approx(1.0)
    assert float(summary["fraction_conflicting"]) == pytest.approx(1.0)

    unavailable = gradient_conflict_summary(
        [jnp.array([1.0, 0.0]), jnp.array([0.0, 0.0])]
    )
    assert unavailable["status"] == "unavailable"
    assert int(unavailable["pair_count"]) == 0

    with pytest.raises(ValueError):
        gradient_conflict_summary([])
