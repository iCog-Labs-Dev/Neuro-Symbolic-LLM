"""A3 true PC in DELTA coordinates (states = deviations from the feedforward reference, predictions via jax.jvp).

Why it exists: on a real model the hidden states are large (10^2..10^3) and the local learning signal shrinks by about
eta per hop, so in absolute coordinates the errors e = h - mu drown in float32 rounding noise (measured on GPT-2:
cosine with the exact gradient about 0). Delta coordinates remove the cancellation. These tests run the same
checks on a stand-in whose hidden states are made large (offset 300) to emulate that regime.

Run: pytest tests/residual/stage_A/test_a3_true_pc_delta.py -v
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

pytest.importorskip("fabricpc.graph_assembly", reason="A3 true PC needs FabricPC >= 0.6")

from fabricpc.core.inference import run_inference  # noqa: E402
from fabricpc.graph_initialization.state_initializer import initialize_graph_state  # noqa: E402
from fabricpc.training.trainer import build_clamps  # noqa: E402

from stages.stage_A.a3.a3_graph import refresh_state  # noqa: E402
from stages.stage_A.a3.a3_true_pc import A3TruePCConfig, A3TruePCModel  # noqa: E402
from tests.frozenllm.conftest import BATCH, NUM_TOKENS, SEQ, make_substrate  # noqa: E402
from tests.residual.stage_A._true_pc_reference import LAYER_KW, rand_ids  # noqa: E402

LAYERS = LAYER_KW["layers"]
TOL = {"atol": 2e-4, "rtol": 2e-3}
SIGMA_H2, SIGMA_Z2 = 0.8, 0.7


def make_model(sub, k=8, delta=True, grad_rms=0.0, eta=0.03, lam=0.0):
    cfg = A3TruePCConfig(
        infer_steps=k,
        eta_z=eta,
        sigma2=SIGMA_Z2,
        lambda_kl=lam,
        predictor_init_std=0.3,
        projection_init_std=0.3,
        sigma_h2=SIGMA_H2,
        delta_states=delta,
        grad_rms=grad_rms,
    )
    return A3TruePCModel(sub, seq_len=SEQ, config=cfg, **LAYER_KW)


@pytest.fixture(scope="module")
def substrate():
    return make_substrate("gpt2")[1]


@pytest.fixture(scope="module")
def big_substrate():
    """Stand-in with large hidden states (offset 300), like a real GPT-2 at depth."""
    from tests.residual.stage_A._mock_substrate import (
        MockSubstrate,
    )  # noqa: PLC0415  (tiny causal stand-in, no downloads)

    return MockSubstrate(vocab=NUM_TOKENS, d=16, L=12, offset=300.0)


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na == 0 or nb == 0 else float(a @ b / (na * nb))


def exact_grads(model, params, ids):
    """Gradient of the deployed CE (diagnostics only)."""

    def loss(p):
        logits, _ = model.deploy_logits(p, ids)
        return model.sub.compute_loss(logits, ids, losses=("CE",))

    return jax.grad(loss)(params)


def start(model, params, ids):
    batch, _, _ = model.full_batch(params, ids)
    clamps = build_clamps(batch, model.structure, clamp_target=True)
    return clamps, initialize_graph_state(
        model.structure, ids.shape[0], jax.random.PRNGKey(1), clamps, params=params
    )


def test_forward_mode_derivative_through_the_substrate_matches_finite_differences(substrate):
    """Delta coordinates need jax.jvp through run_with_interception. First thing to check on a real model."""
    from stages.stage_A.a3.a3_true_pc.a3_true_pc_nodes import block_output  # noqa: PLC0415

    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    i = min(LAYERS) + 1
    clean = substrate.run_with_interception(
        ids,
        modify_fn=lambda h, idx: h,
        intercept_layers=tuple(range(substrate.architecture.num_layers)),
    )
    ref = clean.hidden_state(i - 1).astype(jnp.float32)
    d = jax.random.normal(jax.random.PRNGKey(5), ref.shape) * 0.01 * (jnp.abs(ref).mean() + 1e-3)
    _, jd = jax.jvp(lambda h: block_output(substrate, ids, i, h), (ref,), (d,))
    eps = 1.0
    fd = (
        block_output(substrate, ids, i, ref + eps * d)
        - block_output(substrate, ids, i, ref - eps * d)
    ) / (2 * eps)
    err = float(jnp.linalg.norm(jd - fd) / (jnp.linalg.norm(fd) + 1e-12))
    assert err < 5e-2, f"jvp and finite difference disagree (relative error {err:.3g})"


def test_initial_delta_states_and_errors_are_exactly_zero(substrate):
    model = make_model(substrate)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    clamps, state = start(model, params, ids)
    state = refresh_state(model.structure, params, state, clamps)
    for name in [*(f"H{i}" for i in model.window), *(f"z{l}" for l in LAYERS)]:
        assert (
            float(jnp.abs(state.nodes[name].z_latent).max()) == 0.0
        ), name  # state = deviation = 0
        assert (
            float(jnp.abs(state.nodes[name].energy).max()) == 0.0
        ), name  # error = 0 exactly, not "about 0"


def test_delta_parameters_keep_the_a1_layout(substrate):
    model = make_model(substrate)
    params = model.init_params(jax.random.PRNGKey(0))
    d = model.hidden_size
    for l in LAYERS:
        assert model.predictor_weight(params, l).shape == (d, LAYER_KW["rank"])
        assert model.projection(params, l).shape == (LAYER_KW["rank"], d)
    assert len(jax.tree_util.tree_leaves(params)) == 2 * len(LAYERS)
    assert set(model.adapter_params(params)) == {f"layer_{l}" for l in LAYERS}


def test_delta_inference_matches_an_independent_linearised_reference(substrate):
    """FabricPC per-node autodiff == plain autodiff of the linearised energy over independent deviations."""
    k = 3
    model = make_model(substrate, k=k)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)
    clamps, state0 = start(model, params, ids)
    state = run_inference(params, state0, clamps, model.structure)

    batch, h0, _ = model.full_batch(params, ids)
    ref = {i: batch[f"ref{i}"] for i in model.window}
    ref_in, n = batch["refin"], BATCH * (SEQ - 1)
    B = {l: model.projection(params, l) for l in LAYERS}

    def blk(i, h):  # independent block: override the previous layer, record the block output
        out = {}

        def modify(hidden, idx):
            if idx == i - 1:
                return h
            if idx == i:
                out["y"] = hidden
            return hidden

        model.sub.run_with_interception(ids, modify_fn=modify, intercept_layers=(i - 1, i))
        return out["y"]

    def energy(ds, dz):
        e_h, prev_ref, prev_d = 0.0, ref_in, jnp.zeros_like(ref_in)
        for i in model.window:
            _, jd = jax.jvp(lambda h, i=i: blk(i, h), (prev_ref,), (prev_d,))
            mu = jd + (model.scale * (dz[i] @ B[i]) if i in dz else 0.0)
            e_h += 0.5 / SIGMA_H2 * jnp.sum((ds[i] - mu) ** 2)
            prev_ref, prev_d = ref[i], ds[i]
        e_z = sum(
            0.5 / SIGMA_Z2 * jnp.sum(dz[l] ** 2) for l in LAYERS
        )  # prediction of dz is 0 at the reference
        logits = model.sub.run_with_interception(
            ids,
            modify_fn=lambda hid, idx: (ref[idx] + ds[idx]) if idx == model.window[-1] else hid,
            intercept_layers=(model.window[-1],),
        ).logits
        return e_h + e_z + n * model.sub.compute_loss(logits, ids, losses=("CE",))

    ds = {i: jnp.zeros_like(ref[i]) for i in model.window}
    dz = {l: jnp.zeros((BATCH, SEQ, LAYER_KW["rank"])) for l in LAYERS}
    for _ in range(k):
        gd, gz = jax.grad(energy, argnums=(0, 1))(ds, dz)
        ds = {i: ds[i] - model.cfg.eta_z * gd[i] for i in ds}
        dz = {l: dz[l] - model.cfg.eta_z * gz[l] for l in dz}
    for i in model.window:
        np.testing.assert_allclose(state.nodes[f"H{i}"].z_latent, ds[i], rtol=2e-3, atol=1e-8)
    for l in LAYERS:
        np.testing.assert_allclose(state.nodes[f"z{l}"].z_latent, dz[l], rtol=2e-3, atol=1e-8)
    assert max(float(jnp.abs(ds[i]).max()) for i in model.window) > 0


def test_local_gradient_points_along_the_exact_gradient_even_with_large_hidden_states(
    big_substrate,
):
    """The regression this mode exists for. With hidden states ~300, absolute coordinates lose the signal in float32;
    delta coordinates keep the local PC gradient aligned (cosine ~ 1) with the exact gradient of the deployed loss.
    """
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    model = make_model(big_substrate, k=12, delta=True)
    params = model.init_params(jax.random.PRNGKey(0))
    grads, _ = model.train_grads(params, ids, jax.random.PRNGKey(2))
    exact = exact_grads(model, params, ids)
    for l in LAYERS:
        assert cos(model.projection(grads, l), model.projection(exact, l)) > 0.95, ("B", l)
        assert cos(model.predictor_weight(grads, l), model.predictor_weight(exact, l)) > 0.95, (
            "A",
            l,
        )


def test_absolute_coordinates_lose_that_signal_on_large_hidden_states(big_substrate):
    """The contrast: same model, same settings, absolute states."""
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    model = make_model(big_substrate, k=12, delta=False)
    params = model.init_params(jax.random.PRNGKey(0))
    grads, _ = model.train_grads(params, ids, jax.random.PRNGKey(2))
    exact = exact_grads(model, params, ids)
    scores = [cos(model.projection(grads, l), model.projection(exact, l)) for l in LAYERS]
    assert not all(s > 0.95 for s in scores)  # nan (exact zeros) or weak


def test_no_gradient_without_inference_and_exact_zero_before_the_signal_arrives(substrate):
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    last = substrate.architecture.num_layers - 1
    model = make_model(substrate, k=0)
    g, _ = model.train_grads(model.init_params(jax.random.PRNGKey(0)), ids, jax.random.PRNGKey(2))
    assert all(
        float(jnp.abs(x).max()) == 0.0 for x in jax.tree_util.tree_leaves(g)
    )  # exact zeros, no noise
    for l in LAYERS:  # B_l needs K >= last - l + 1 steps, A_l one more
        for k, b_expect, a_expect in (
            (last - l, False, False),
            (last - l + 1, True, False),
            (last - l + 2, True, True),
        ):
            m = make_model(substrate, k=k)
            grads, _ = m.train_grads(
                m.init_params(jax.random.PRNGKey(0)), ids, jax.random.PRNGKey(2)
            )
            assert (float(jnp.abs(m.projection(grads, l)).max()) > 0) == b_expect, ("B", l, k)
            assert (float(jnp.abs(m.predictor_weight(grads, l)).max()) > 0) == a_expect, ("A", l, k)


def test_gradient_rescale_sets_the_rms_and_keeps_zeros_zero(substrate):
    ids = rand_ids(BATCH, SEQ, NUM_TOKENS)
    last = substrate.architecture.num_layers - 1
    model = make_model(
        substrate, k=last - max(LAYERS) + 1, grad_rms=1e-3
    )  # only the top column has a signal
    grads, _ = model.train_grads(
        model.init_params(jax.random.PRNGKey(0)), ids, jax.random.PRNGKey(2)
    )
    top, low = max(LAYERS), min(LAYERS)
    b_top = np.asarray(model.projection(grads, top))
    assert np.sqrt((b_top.astype(np.float64) ** 2).mean()) == pytest.approx(1e-3, rel=1e-3)
    assert (
        float(jnp.abs(model.projection(grads, low)).max()) == 0.0
    )  # no signal yet: stays exactly zero


def test_training_in_delta_mode_lowers_the_deployed_loss_and_keeps_the_base_frozen(big_substrate):
    model = make_model(big_substrate, k=12, grad_rms=1e-3, eta=0.03)
    params, ids = model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)

    def deployed_ce(p):
        logits, _ = model.deploy_logits(p, ids)
        return float(model.sub.compute_loss(logits, ids, losses=("CE",)))

    opt = optax.adam(3e-2)
    st = opt.init(params)
    start_loss = deployed_ce(params)
    for i in range(20):
        grads, _ = model.train_grads(params, ids, jax.random.PRNGKey(i))
        assert all(bool(jnp.isfinite(g).all()) for g in jax.tree_util.tree_leaves(grads))
        u, st = opt.update(grads, st, params)
        params = optax.apply_updates(params, u)
    assert deployed_ce(params) < start_loss
    assert big_substrate.verify_frozen()["params_unchanged"]


def test_config_validation_and_defaults():
    ok = A3TruePCConfig.from_dict(
        {
            "infer_steps": 2,
            "eta_z": 0.1,
            "sigma2": 1.0,
            "lambda_kl": 0.0,
            "predictor_init_std": 0.1,
            "projection_init_std": 0.1,
            "sigma_h2": 1.0,
            "delta_states": True,
            "grad_rms": 1e-3,
        }
    )
    assert ok.delta_states and ok.grad_rms == 1e-3
    with pytest.raises(ValueError):
        A3TruePCConfig(
            infer_steps=2,
            eta_z=0.1,
            sigma2=1.0,
            lambda_kl=0.0,
            predictor_init_std=0.1,
            projection_init_std=0.1,
            grad_rms=-1.0,
        )