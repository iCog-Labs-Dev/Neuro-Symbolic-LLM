"""A3 true PC: iterative inference on the FabricPC graph (independent states, local forces, one hop per step).

Run: pytest tests/residual/stage_A/test_a3_true_pc_inference.py -v
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("fabricpc.graph_assembly", reason="A3 true PC needs FabricPC >= 0.6")

from fabricpc.core.inference import run_inference  # noqa: E402
from fabricpc.graph_initialization.state_initializer import initialize_graph_state  # noqa: E402
from fabricpc.training.trainer import build_clamps  # noqa: E402

from stages.stage_A.a3.a3_graph import (
    compute_energy_curve,
    refresh_state,
)  # noqa: E402
from tests.frozenllm.conftest import BATCH, NUM_TOKENS, SEQ, make_substrate  # noqa: E402
from tests.residual.stage_A._true_pc_reference import (
    LAYER_KW,
    moved,
    rand_ids,
    ref_prepare,
    ref_step,
)  # noqa: E402
from tests.residual.stage_A.test_a3_true_pc_model import make_model  # noqa: E402

LAYERS = LAYER_KW["layers"]
TOL = {"atol": 2e-4, "rtol": 2e-3}


@pytest.fixture(scope="module")
def substrate():
    return make_substrate("gpt2")[1]


def start(model, params, ids):
    batch, _, _ = model.make_batch(ids)
    clamps = build_clamps(batch, model.structure, clamp_target=True)
    state = initialize_graph_state(
        model.structure, ids.shape[0], jax.random.PRNGKey(1), clamps, params=params
    )
    return clamps, state


def test_initial_states_are_the_feedforward_model_with_zero_errors(substrate):
    model = make_model(substrate)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    clamps, state = start(model, params, ids)
    state = refresh_state(model.structure, params, state, clamps)
    for name in [*(f"H{i}" for i in model.window), *(f"z{l}" for l in LAYERS)]:
        np.testing.assert_allclose(
            state.nodes[name].energy, 0.0, atol=1e-5
        )  # every error is 0 before inference
    h0, base, f, B, hs, zs = ref_prepare(model, params, ids)
    for i in model.window:
        np.testing.assert_allclose(
            state.nodes[f"H{i}"].z_latent, hs[i], **TOL
        )  # states = augmented feedforward pass


@pytest.mark.parametrize("lam", [0.0, 0.5])
@pytest.mark.parametrize("k", [1, 3])
def test_fabricpc_inference_matches_the_independent_reference(substrate, k, lam):
    """FabricPC per-node autodiff == plain autodiff of the summed energy over independent states (also with KL)."""
    model = make_model(substrate, k=k, lam=lam)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    clamps, state0 = start(model, params, ids)
    state = run_inference(params, state0, clamps, model.structure)
    h0, base, f, B, hs, zs = ref_prepare(model, params, ids)
    for _ in range(k):
        hs, zs = ref_step(model, ids, hs, zs, f, B, base)
    for i in model.window:
        np.testing.assert_allclose(state.nodes[f"H{i}"].z_latent, hs[i], **TOL)
    for l in LAYERS:
        np.testing.assert_allclose(state.nodes[f"z{l}"].z_latent, zs[l], **TOL)
    assert (
        max(
            float(jnp.abs(state.nodes[f"H{i}"].z_latent - state0.nodes[f"H{i}"].z_latent).max())
            for i in model.window
        )
        > 1e-6
    )


def test_supervision_travels_one_hop_per_step_without_hep(substrate):
    """After k steps only the top k block states have moved: the loss reaches a node through its neighbour's error."""
    depth = len(make_model(substrate).window)
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    for k in range(1, depth + 1):
        # a large step keeps the far-hop signal (it shrinks by about eta per hop) above float32 resolution
        model = make_model(substrate, k=k, eta_z=0.4)
        params = model.init_params(jax.random.PRNGKey(0))
        clamps, state0 = start(model, params, ids)
        state = run_inference(params, state0, clamps, model.structure)
        flags = [
            moved(state.nodes[f"H{i}"].z_latent, state0.nodes[f"H{i}"].z_latent)
            for i in reversed(model.window)
        ]
        assert flags[:k] == [True] * k and not any(
            flags[k:]
        ), f"k={k}: top-first moved flags {flags}"


def test_latent_z_moves_one_step_after_its_block_node(substrate):
    """z_l is pulled only through the hidden error of H_l: it first moves at step (last - l + 2)."""
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    base_model = make_model(substrate)
    last = base_model.sub.architecture.num_layers - 1
    # large step and small latent values keep the far-hop signal above float32 resolution
    for l in LAYERS:
        first_move = last - l + 2
        for k, expect in ((first_move - 1, False), (first_move, True)):
            model = make_model(substrate, k=k, eta_z=0.4, predictor_init_std=0.01)
            params = model.init_params(jax.random.PRNGKey(0))
            clamps, state0 = start(model, params, ids)
            state = run_inference(params, state0, clamps, model.structure)
            assert (
                moved(state.nodes[f"z{l}"].z_latent, state0.nodes[f"z{l}"].z_latent, tol=1e-9)
                == expect
            ), (l, k)


def test_clamped_nodes_never_move(substrate):
    model = make_model(substrate, k=3)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    clamps, state0 = start(model, params, ids)
    state = run_inference(params, state0, clamps, model.structure)
    for name in ["hin", "ids", "readout", *(f"h0_{l}" for l in LAYERS)]:
        np.testing.assert_array_equal(
            np.asarray(state.nodes[name].z_latent), np.asarray(state0.nodes[name].z_latent)
        )


def test_inference_lowers_the_energy_and_the_curve_is_refreshed_at_every_step(substrate):
    model = make_model(substrate, k=4, eta_z=0.01)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    curve = model.energy_curve(params, ids, jax.random.PRNGKey(2))
    assert (
        len(curve) == 5
        and curve[-1] < curve[0]
        and all(b <= a + 1e-6 for a, b in zip(curve, curve[1:]))
    )
    # the final curve value is the energy of the final state, not the stale energy of the previous step
    batch, _, _ = model.make_batch(ids)
    again = compute_energy_curve(model.structure, params, batch, jax.random.PRNGKey(2), steps=3)
    assert curve[3] == pytest.approx(again[-1], rel=1e-5) and curve[4] < curve[3]


def test_zero_inference_steps_leave_every_state_at_the_feedforward_value(substrate):
    model = make_model(substrate, k=0)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    clamps, state0 = start(model, params, ids)
    state = run_inference(params, state0, clamps, model.structure)
    for name in [*(f"H{i}" for i in model.window), *(f"z{l}" for l in LAYERS)]:
        np.testing.assert_array_equal(
            np.asarray(state.nodes[name].z_latent), np.asarray(state0.nodes[name].z_latent)
        )