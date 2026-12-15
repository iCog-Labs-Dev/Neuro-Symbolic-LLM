"""A3 true PC: local parameter learning (A from the latent spring, B from the hidden error, states fixed).

Run: pytest tests/residual/stage_A/test_a3_true_pc_learning.py -v
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

pytest.importorskip("fabricpc.graph_assembly", reason="A3 true PC needs FabricPC >= 0.6")

from stages.stage_A.a3.a3_graph import infer_and_compute_grads  # noqa: E402
from tests.frozenllm.conftest import BATCH, NUM_TOKENS, SEQ, make_substrate  # noqa: E402
from tests.residual.stage_A._true_pc_reference import LAYER_KW, rand_ids  # noqa: E402
from tests.residual.stage_A.test_a3_true_pc_model import make_model  # noqa: E402

LAYERS = LAYER_KW["layers"]
TOL = {"atol": 2e-4, "rtol": 2e-3}
SIGMA_H2, SIGMA_Z2 = 0.8, 0.7  # the values make_model() uses


@pytest.fixture(scope="module")
def substrate():
    return make_substrate("gpt2")[1]


def settled(model, params, ids):
    batch, h0, _ = model.make_batch(ids)
    res = infer_and_compute_grads(
        model.structure, params, batch, jax.random.PRNGKey(2), model.layers
    )
    return res, h0


def test_local_gradients_match_closed_forms(substrate):
    """dB = -s z^T e_h / (sh2 N);  dA = -h0^T (z - f) / (sz2 N): each from ITS OWN node's settled error."""
    model = make_model(substrate, k=model_steps(substrate))
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    res, h0 = settled(model, params, ids)
    n = BATCH * (SEQ - 1)
    for l in LAYERS:
        z, f = res.z_star[l], res.pred[l]
        e_h = res.state.nodes[f"H{l}"].error
        gB = res.grads.nodes[f"H{l}"].weights[f"z{l}->H{l}:z"]
        gA = res.grads.nodes[f"z{l}"].weights[f"h0_{l}->z{l}:in"]
        np.testing.assert_allclose(
            gB, -model.scale * jnp.einsum("btr,btd->rd", z, e_h) / (SIGMA_H2 * n), **TOL
        )
        np.testing.assert_allclose(
            gA, -jnp.einsum("btd,btr->dr", h0[l].astype(jnp.float32), z - f) / (SIGMA_Z2 * n), **TOL
        )
    assert any(
        float(jnp.abs(res.grads.nodes[f"H{l}"].weights[f"z{l}->H{l}:z"]).max()) > 0 for l in LAYERS
    )


def model_steps(substrate):
    return make_model(
        substrate
    ).sub.architecture.num_layers  # enough steps for every column to be reached


def test_no_gradient_reaches_the_columns_without_inference(substrate):
    """K = 0: all errors are 0, so A and B receive nothing: the task acts on them only through settled errors."""
    model = make_model(substrate, k=0)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    grads, _ = model.train_grads(params, ids, jax.random.PRNGKey(2))
    for leaf in jax.tree_util.tree_leaves(grads):
        np.testing.assert_allclose(np.asarray(leaf), 0.0, atol=1e-6)


def test_column_gradient_exists_only_once_supervision_has_reached_it(substrate):
    """B_l needs K >= last - l + 1 steps, A_l needs one more (design table of the A3 true-PC plan)."""
    last = make_model(substrate).sub.architecture.num_layers - 1
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    for l in LAYERS:
        for k, b_expect, a_expect in (
            (last - l, False, False),
            (last - l + 1, True, False),
            (last - l + 2, True, True),
        ):
            model = make_model(substrate, k=k, eta_z=0.4, predictor_init_std=0.01)
            params = model.init_params(jax.random.PRNGKey(0))
            grads, _ = model.train_grads(params, ids, jax.random.PRNGKey(2))
            gB = float(jnp.abs(grads.nodes[f"H{l}"].weights[f"z{l}->H{l}:z"]).max())
            gA = float(jnp.abs(grads.nodes[f"z{l}"].weights[f"h0_{l}->z{l}:in"]).max())
            assert (gB > 1e-12) == b_expect and (gA > 1e-12) == a_expect, (l, k, gB, gA)


def test_frozen_substrate_survives_optimizer_steps_and_B_learns_from_near_zero(substrate):
    model = make_model(substrate, k=model_steps(substrate), eta_z=0.2, projection_init_std=1e-3)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    opt = optax.adam(1e-2)
    opt_state = opt.init(params)
    before = [model.projection(params, l) for l in LAYERS]
    assert substrate.verify_frozen()["params_unchanged"]
    for i in range(3):
        grads, aux = model.train_grads(params, ids, jax.random.PRNGKey(i))
        assert all(bool(jnp.isfinite(g).all()) for g in jax.tree_util.tree_leaves(grads))
        assert jax.tree_util.tree_structure(grads) == jax.tree_util.tree_structure(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
    assert substrate.verify_frozen()["params_unchanged"]
    assert len(jax.tree_util.tree_leaves(params)) == 2 * len(
        LAYERS
    )  # only A and B exist as parameters
    assert (
        max(float(jnp.abs(model.projection(params, l) - b).max()) for l, b in zip(LAYERS, before))
        > 1e-4
    )


def test_training_lowers_the_deployed_loss_on_a_fixed_batch(substrate):
    model = make_model(substrate, k=model_steps(substrate), eta_z=0.2, projection_init_std=1e-3)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)

    def deployed_ce(p):
        logits, _ = model.deploy_logits(p, ids)
        return float(model.sub.compute_loss(logits, ids, losses=("CE",)))

    opt = optax.adam(3e-2)
    opt_state = opt.init(params)
    start = deployed_ce(params)
    for i in range(25):
        grads, _ = model.train_grads(params, ids, jax.random.PRNGKey(i))
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
    assert deployed_ce(params) < start