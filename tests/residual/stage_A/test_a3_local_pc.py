"""Regression tests for the A3 runner's adjacent-block objective."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stages.stage_A.a3.local_pc import LocalConfig, LocalPCModel
from tests.frozenllm.conftest import NUM_TOKENS, SEQ, make_substrate


@pytest.mark.parametrize("auxiliary", [False, True])
def test_local_pc_uses_successor_and_keeps_k_zero_valid(auxiliary):
    weight = float(auxiliary)
    cfg = LocalConfig(2, 0.001, 1.0, 0.0, 0.2, 0.1, weight, weight, weight)
    _, substrate = make_substrate('gpt2')
    model = LocalPCModel(substrate, layers=[6], rank=4, seq_len=SEQ, config=cfg)
    key = jax.random.PRNGKey(2)
    ids = jnp.arange(SEQ)[None] % NUM_TOKENS
    params = model.init_params(key)
    states, _ = model._observations(ids)
    mu = model.predict_latents(params, states)[6]
    prediction = states[6] + model.scale * mu @ model.projection(params, 6)
    expected = 0.5 * jnp.mean(jnp.sum((states[7] - prediction) ** 2, axis=-1))
    curve = model.energy_curve(params, ids, key)
    np.testing.assert_allclose(curve[0], expected, rtol=1e-5)
    if not auxiliary:
        assert curve[-1] < curve[0]
    grads, metrics = model.train_grads(params, ids, key)
    np.testing.assert_allclose(metrics["pc_energy"], curve[-1], rtol=1e-5)
    assert bool(metrics["stability"] > 0) == auxiliary
    assert "task" not in metrics
    assert jnp.linalg.norm(model.predictor_weight(grads, 6)) > 0
    np.testing.assert_allclose(model.energy_curve(params, ids, key, steps=0), [expected], rtol=1e-5)
