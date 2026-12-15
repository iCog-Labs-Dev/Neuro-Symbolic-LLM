"""Tiny causal JAX stand-in for FrozenSubstrate (same API surface A3 uses). Test-only."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np


class _Out:
    def __init__(self, logits, hs):
        self.logits, self._hs = logits, hs

    def hidden_state(self, layer):
        return self._hs[layer]


class MockSubstrate:
    def __init__(self, vocab=32, d=16, L=6, seed=0, offset=0.0):
        k = jax.random.split(jax.random.PRNGKey(seed), L + 2)
        self.emb = 0.5 * jax.random.normal(k[0], (vocab, d)) + offset
        self.W = [0.4 * jax.random.normal(k[i + 1], (d, d)) for i in range(L)]
        self.out = 0.5 * jax.random.normal(k[L + 1], (d, vocab))
        self.architecture = SimpleNamespace(num_layers=L, hidden_size=d, vocab_size=vocab)
        self._snap = [np.asarray(x).copy() for x in (self.emb, *self.W, self.out)]

    def run_with_interception(self, ids, modify_fn, intercept_layers):
        if not isinstance(ids, jax.Array):  # same rule as the real FrozenSubstrate
            raise TypeError(f"input_ids must be jax.Array or torch.Tensor, got {type(ids)}")
        h, hs = self.emb[ids], {}
        T = ids.shape[1]
        denom = jnp.arange(1, T + 1)[None, :, None]
        for i, w in enumerate(
            self.W
        ):  # causal: each position sees only its prefix (cumulative mean)
            h = h + jnp.tanh((jnp.cumsum(h, axis=1) / denom) @ w)
            h = modify_fn(h, i)
            if i in intercept_layers:
                hs[i] = h
        return _Out(h @ self.out, hs)

    def compute_loss(self, logits, ids, losses=("CE",), base_logits=None):
        if losses == ("CE",):
            logp = jax.nn.log_softmax(logits[:, :-1].astype(jnp.float32), axis=-1)
            tgt = ids[:, 1:]
            return -jnp.mean(jnp.take_along_axis(logp, tgt[..., None], axis=-1))
        if losses == ("KL",):  # logits / base_logits already aligned to the T-1 positions
            logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
            lb = jax.nn.log_softmax(base_logits.astype(jnp.float32), axis=-1)
            return jnp.mean(jnp.sum(jnp.exp(lb) * (lb - logp), axis=-1))
        raise ValueError(losses)

    def verify_frozen(self):
        cur = [np.asarray(x) for x in (self.emb, *self.W, self.out)]
        return {
            "params_unchanged": all(
                np.array_equal(a, b) for a, b in zip(self._snap, cur, strict=True)
            )
        }