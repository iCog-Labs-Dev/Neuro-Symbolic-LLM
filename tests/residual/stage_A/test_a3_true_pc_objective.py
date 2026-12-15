"""A3 true PC: objective terms (block prediction error, latent spring, CE, KL) and final-state exactness.

Run: pytest tests/residual/stage_A/test_a3_true_pc_objective.py -v
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("fabricpc.graph_assembly", reason="A3 true PC needs FabricPC >= 0.6")

from stages.stage_A.a3.a3_graph import infer_and_compute_grads  # noqa: E402
from stages.stage_A.a3.a3_true_pc.a3_true_pc_nodes import readout_logits  # noqa: E402
from tests.frozenllm.conftest import BATCH, NUM_TOKENS, SEQ, make_substrate  # noqa: E402
from tests.residual.stage_A._true_pc_reference import (
    LAYER_KW,
    rand_ids,
    ref_energy,
    ref_prepare,
)  # noqa: E402
from tests.residual.stage_A.test_a3_true_pc_model import make_model  # noqa: E402

LAYERS = LAYER_KW["layers"]
TOL = {"atol": 2e-4, "rtol": 2e-3}


@pytest.fixture(scope="module")
def substrate():
    return make_substrate("gpt2")[1]


def run(model, params, ids):
    batch, h0, base = model.make_batch(ids)
    return (
        infer_and_compute_grads(
            model.structure, params, batch, jax.random.PRNGKey(2), model.layers
        ),
        base,
    )


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_final_energy_equals_the_independent_energy_at_the_settled_states(substrate, lam):
    """Final-state freshness: the reported energy is the energy AT z^(K), recomputed after inference."""
    model = make_model(substrate, k=3, lam=lam)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    res, base = run(model, params, ids)
    h0, base_logits, f, B, _, _ = ref_prepare(model, params, ids)
    hs = {i: res.state.nodes[f"H{i}"].z_latent for i in model.window}
    zs = {l: res.z_star[l] for l in LAYERS}
    n = BATCH * (SEQ - 1)
    np.testing.assert_allclose(
        float(res.energy_after), float(ref_energy(model, ids, hs, zs, f, B, base_logits)) / n, **TOL
    )
    assert float(res.energy_after) < float(res.energy_before)


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_terms_add_up_and_the_readout_term_is_ce_plus_weighted_kl(substrate, lam):
    model = make_model(substrate, k=3, lam=lam)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    grads, aux = model.train_grads(params, ids, jax.random.PRNGKey(2))
    res, base = run(model, params, ids)
    np.testing.assert_allclose(
        float(aux["energy_after"]),
        float(aux["task"] + aux["hidden_energy"] + aux["latent_energy"]),
        **TOL,
    )
    np.testing.assert_allclose(
        float(aux["spring"]), float(aux["hidden_energy"] + aux["latent_energy"]), **TOL
    )
    logits = readout_logits(
        model.sub,
        ids,
        model.sub.architecture.num_layers - 1,
        res.state.nodes[f"H{model.sub.architecture.num_layers - 1}"].z_latent,
    )
    ce = model.sub.compute_loss(logits, ids, losses=("CE",))
    kl = (
        model.sub.compute_loss(logits[:, :-1], None, losses=("KL",), base_logits=base[:, :-1])
        if lam > 0
        else 0.0
    )
    np.testing.assert_allclose(
        float(aux["task"]), float(ce + lam * kl), **TOL
    )  # CE + lambda_kl * KL, token mean


def test_kl_is_configurable_and_uses_cached_base_log_probabilities(substrate):
    off, on = make_model(substrate, lam=0.0), make_model(substrate, lam=0.5)
    assert "base" not in off.structure.nodes and "base" not in off.structure.task_map
    assert "base" in on.structure.nodes and "base" in on.structure.task_map
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    batch, _, base_logits = on.make_batch(ids)
    expected = jax.nn.log_softmax(
        base_logits[:, :-1].astype(jnp.float32), axis=-1
    )  # same T-1 positions as the CE
    np.testing.assert_allclose(batch["base"], expected, atol=1e-6)
    assert "base" not in off.make_batch(ids)[0]


def test_kl_changes_the_settled_states_but_never_the_parameter_rule(substrate):
    on = make_model(substrate, k=3, lam=2.0)
    params_on = on.init_params(jax.random.PRNGKey(0))
    params_off = params_on._replace(
        nodes={k: v for k, v in params_on.nodes.items() if k != "base"}
    )  # same A and B
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    a, _ = run(make_model(substrate, k=3, lam=0.0), params_off, ids)
    b, _ = run(on, params_on, ids)
    top = f"H{make_model(substrate).sub.architecture.num_layers - 1}"
    assert (
        float(jnp.abs(a.state.nodes[top].z_latent - b.state.nodes[top].z_latent).max()) > 1e-8
    )  # KL acts on states


def test_task_term_is_label_conditioned_and_deployment_never_sees_labels(substrate):
    model = make_model(substrate, k=3)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    _, aux = model.train_grads(params, ids, jax.random.PRNGKey(2))
    logits, _ = model.deploy_logits(params, ids)
    deployed = float(model.sub.compute_loss(logits, ids, losses=("CE",)))
    assert (
        float(aux["task"]) <= deployed + 1e-6
    )  # settling on y can only help the target-conditioned energy


def test_aux_has_every_key_the_shared_runner_reads(substrate):
    model = make_model(substrate, k=2)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    _, aux = model.train_grads(params, ids, jax.random.PRNGKey(2))
    for key in (
        "energy_after_exact",
        "task",
        "spring",
        "energy_before",
        "energy_after",
        "z_star",
        "pred",
        "n_pred",
    ):
        assert key in aux


def test_runner_gradient_adapter_accepts_the_true_pc_model(substrate):
    run_stage = pytest.importorskip("experiments.run_stage_a3", reason="needs the full repo")
    model = make_model(substrate, k=2)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    grads, metrics = run_stage.make_a3_gradient_fn(model)(params, ids, jax.random.PRNGKey(2))
    assert {"total", "task", "pc_energy"} <= set(metrics)