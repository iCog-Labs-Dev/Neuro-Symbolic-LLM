"""A3 true PC: model construction, graph wiring, parameter layout, per-block gate, deployment.

Run: pytest tests/residual/stage_A/test_a3_true_pc_model.py -v   (skips without FabricPC >= 0.6)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("fabricpc.graph_assembly", reason="A3 true PC needs FabricPC >= 0.6")

from stages.stage_A.a3.a3_tail import residual_modify  # noqa: E402
from stages.stage_A.a3.a3_true_pc import A3TruePCConfig, A3TruePCModel  # noqa: E402
from stages.stage_A.a3.a3_true_pc.a3_true_pc_nodes import block_output, readout_logits  # noqa: E402
from tests.frozenllm.conftest import BATCH, NUM_TOKENS, SEQ, make_substrate  # noqa: E402
from tests.residual.stage_A._true_pc_reference import LAYER_KW, rand_ids  # noqa: E402

LAYERS = LAYER_KW["layers"]
TOL = {"atol": 2e-4, "rtol": 2e-3}


def make_model(sub, k=2, lam=0.0, **over):
    kw = dict(
        infer_steps=k,
        eta_z=0.05,
        sigma2=0.7,
        lambda_kl=lam,
        predictor_init_std=0.3,
        projection_init_std=0.3,
        sigma_h2=0.8,
    )
    kw.update(over)
    return A3TruePCModel(sub, seq_len=SEQ, config=A3TruePCConfig(**kw), **LAYER_KW)


@pytest.fixture(scope="module")
def substrate():
    return make_substrate("gpt2")[1]


@pytest.fixture(scope="module")
def env(substrate):
    model = make_model(substrate)
    return model, model.init_params(jax.random.PRNGKey(0)), rand_ids(BATCH, SEQ, NUM_TOKENS)


def test_graph_has_one_node_per_block_from_first_adapted_layer_to_the_readout(env):
    model, _, _ = env
    L = model.sub.architecture.num_layers
    names = set(model.structure.nodes)
    assert {f"H{i}" for i in range(min(LAYERS), L)} <= names
    assert {
        "hin",
        "ids",
        "readout",
        *(f"z{l}" for l in LAYERS),
        *(f"h0_{l}" for l in LAYERS),
    } <= names
    assert not any(n == "tail" for n in names)  # no whole-suffix node any more
    h_in = lambda n: set(model.structure.nodes[n].node_info.slots["h"].in_neighbors)  # noqa: E731
    assert h_in(f"H{min(LAYERS)}") == {"hin"}
    for i in range(min(LAYERS) + 1, L):
        assert h_in(f"H{i}") == {f"H{i - 1}"}  # each block sees only its predecessor
    assert set(model.structure.nodes["readout"].node_info.slots["z"].in_neighbors) == {f"H{L - 1}"}


def test_parameter_layout_matches_a1_and_only_a_and_b_are_trainable(env):
    model, params, _ = env
    d = model.hidden_size
    for l in LAYERS:
        assert model.predictor_weight(params, l).shape == (d, LAYER_KW["rank"])
        assert model.projection(params, l).shape == (LAYER_KW["rank"], d)
    assert len(jax.tree_util.tree_leaves(params)) == 2 * len(
        LAYERS
    )  # blocks without a column and the readout: no weights
    assert set(model.adapter_params(params)) == {f"layer_{l}" for l in LAYERS}


def test_each_block_node_reproduces_the_frozen_model_gate(env):
    """Chaining the per-block forwards from the clamped h_(first-1) must give the clean states and logits."""
    model, _, ids = env
    sub, L, first = model.sub, model.sub.architecture.num_layers, min(LAYERS)
    clean = sub.run_with_interception(
        ids, modify_fn=lambda h, i: h, intercept_layers=tuple(range(L))
    )
    for i in range(first, L):
        np.testing.assert_allclose(
            block_output(sub, ids, i, clean.hidden_state(i - 1)), clean.hidden_state(i), **TOL
        )
    np.testing.assert_allclose(
        readout_logits(sub, ids, L - 1, clean.hidden_state(L - 1)), clean.logits, **TOL
    )


def test_block_output_depends_only_on_the_state_it_is_given(env):
    model, _, ids = env
    sub, first = model.sub, min(LAYERS)
    h = jax.random.normal(jax.random.PRNGKey(3), (BATCH, SEQ, model.hidden_size))
    out = block_output(sub, ids, first + 1, h)
    other = rand_ids(BATCH, SEQ, NUM_TOKENS, seed=9)
    np.testing.assert_allclose(
        out, block_output(sub, other, first + 1, h), **TOL
    )  # tokens only matter through earlier layers
    assert out.shape == h.shape and bool(jnp.isfinite(out).all())


def test_deployment_is_label_free_and_equals_the_residual_forward(env):
    model, params, ids = env
    logits, base = model.deploy_logits(params, ids)
    h0, _ = model.clean_pass(ids)
    z = model.predict_latents(params, h0)
    b = {l: model.projection(params, l) for l in LAYERS}
    expected = model.sub.run_with_interception(
        ids, modify_fn=residual_modify(z, b, model.scale), intercept_layers=LAYERS
    ).logits
    np.testing.assert_allclose(logits, expected, **TOL)


def test_deployment_is_causal(env):
    model, params, ids = env
    t = SEQ // 2
    changed = ids.at[:, t + 1 :].set((ids[:, t + 1 :] + 1) % NUM_TOKENS)
    a, _ = model.deploy_logits(params, ids)
    b, _ = model.deploy_logits(params, changed)
    np.testing.assert_allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5)


def test_configuration_validation(substrate):
    with pytest.raises(ValueError):
        A3TruePCConfig(
            infer_steps=2,
            eta_z=0.1,
            sigma2=1.0,
            lambda_kl=0.0,
            predictor_init_std=0.1,
            projection_init_std=0.1,
            sigma_h2=0.0,
        )
    with pytest.raises(ValueError):
        A3TruePCConfig.from_dict(
            {
                "infer_steps": 2,
                "eta_z": 0.1,
                "sigma2": 1.0,
                "lambda_kl": 0.0,
                "predictor_init_std": 0.1,
                "projection_init_std": 0.1,
                "bogus": 1,
            }
        )
    ok = A3TruePCConfig.from_dict(
        {
            "infer_steps": 2,
            "eta_z": 0.1,
            "sigma2": 1.0,
            "lambda_kl": 0.0,
            "predictor_init_std": 0.1,
            "projection_init_std": 0.1,
            "sigma_h2": 2.0,
        }
    )
    assert ok.sigma_h2 == 2.0
    from stages.stage_A.a3 import A3HybridConfig

    hybrid = A3HybridConfig(
        infer_steps=1,
        eta_z=0.1,
        sigma2=1.0,
        lambda_kl=0.0,
        predictor_init_std=0.1,
        projection_init_std=0.1,
    )
    with pytest.raises(TypeError):
        A3TruePCModel(substrate, seq_len=SEQ, config=hybrid, **LAYER_KW)
    with pytest.raises(ValueError):  # first adapted layer 0 has no clamped input state
        A3TruePCModel(
            substrate,
            layers=(0, 1),
            rank=4,
            seq_len=SEQ,
            config=A3TruePCConfig(
                infer_steps=1,
                eta_z=0.1,
                sigma2=1.0,
                lambda_kl=0.0,
                predictor_init_std=0.1,
                projection_init_std=0.1,
            ),
        )
