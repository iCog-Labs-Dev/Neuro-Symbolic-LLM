"""Independent reference for A3 true PC, shared by the four test_a3_true_pc_*.py files.

It never uses the FabricPC graph: one substrate pass with a modify_fn that REPLACES every window layer's output by
its free state (and records the block's own prediction) gives all predictions from independent states, and plain
jax.grad of the summed energy gives the local forces. FabricPC's per-node autodiff must agree with it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


LAYER_KW = {"layers": (6, 7), "rank": 4, "scale": 1.0}


def ref_prepare(model, params, ids):
    """Clean pass, predictor latents f, feedforward states (h, z) of the augmented model."""
    h0, base_logits = model.clean_pass(ids)
    f = model.predict_latents(params, h0)
    B = {l: model.projection(params, l) for l in model.layers}
    rec = {}

    def modify(hidden, idx):
        if idx in f:
            hidden = hidden + model.scale * (f[idx] @ B[idx])
        if idx in model.window:
            rec[idx] = hidden
        return hidden

    model.sub.run_with_interception(ids, modify_fn=modify, intercept_layers=model.window)
    return h0, base_logits, f, B, dict(rec), dict(f)


def ref_energy(model, ids, hs, zs, f, B, base_logits):
    """Sum-over-tokens energy of the true-PC graph at independent states (hs, zs)."""
    cfg, n = model.cfg, ids.shape[0] * (ids.shape[1] - 1)
    mus = {}

    def modify(hidden, idx):
        if idx not in model.window:
            return hidden
        mu = hidden + (model.scale * (zs[idx] @ B[idx]) if idx in zs else 0.0)
        mus[idx] = mu
        return hs[idx]

    logits = model.sub.run_with_interception(
        ids, modify_fn=modify, intercept_layers=model.window
    ).logits
    e_h = sum(0.5 / cfg.sigma_h2 * jnp.sum((hs[i] - mus[i]) ** 2) for i in model.window)
    e_z = sum(0.5 / cfg.sigma2 * jnp.sum((zs[l] - f[l]) ** 2) for l in model.layers)
    task = model.sub.compute_loss(logits, ids, losses=("CE",))
    if cfg.lambda_kl > 0:
        task += cfg.lambda_kl * model.sub.compute_loss(
            logits[:, :-1], None, losses=("KL",), base_logits=base_logits[:, :-1]
        )
    return e_h + e_z + n * task


def ref_step(model, ids, hs, zs, f, B, base_logits):
    """One synchronous inference step: x <- x - eta * dE/dx for every free state."""
    gh, gz = jax.grad(lambda a, b: ref_energy(model, ids, a, b, f, B, base_logits), argnums=(0, 1))(
        hs, zs
    )
    eta = model.cfg.eta_z
    return ({i: hs[i] - eta * gh[i] for i in hs}, {l: zs[l] - eta * gz[l] for l in zs})


def moved(a, b, tol=1e-7):
    return float(jnp.max(jnp.abs(a - b))) > tol


def rand_ids(batch, seq, vocab, seed=0):
    return jnp.asarray(
        np.random.default_rng(seed).integers(0, vocab, (batch, seq)), dtype=jnp.int32
    )