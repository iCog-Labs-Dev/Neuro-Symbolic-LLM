"""A3 true PC model: the hybrid A3Model with the true-PC graph and objective bookkeeping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from frozenllm.substrate import identity_modify

from ..a3_graph import compute_energy_curve, infer_and_compute_grads
from ..a3_model import (
    A3HybridConfig,
    A3Model,
    _ACTIVATIONS,
    _require_nonnegative,
    _require_positive,
)
from .a3_true_pc_graph import READOUT, block_name, build_true_pc_graph


@dataclass(frozen=True)
class A3TruePCConfig(A3HybridConfig):
    """Hybrid fields (infer_steps, eta_z = inference rate of every node, sigma2 = latent spring variance, lambda_kl,
    predictor/projection init std) plus:
      sigma_h2      hidden-node prediction variance
      delta_states  True: states are deviations from the feedforward reference and predictions use jax.jvp (no
                    cancellation on real models); False: absolute hidden states
      grad_rms      > 0: rescale every non-zero A/B gradient tensor to this RMS before the optimizer. The local gradient
                    of layer l shrinks by about eta per hop; the rescale keeps it above Adam's epsilon. Zero stays zero.
    """

    sigma_h2: float = 1.0
    delta_states: bool = False
    grad_rms: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_positive("sigma_h2", self.sigma_h2)
        _require_nonnegative("grad_rms", self.grad_rms)


class A3TruePCModel(A3Model):
    def __init__(
        self,
        substrate,
        *,
        layers: Sequence[int],
        rank: int,
        seq_len: int,
        scale: float = 1.0,
        activation: str = "identity",
        config: A3TruePCConfig,
    ) -> None:
        if not isinstance(config, A3TruePCConfig):
            raise TypeError(f"config must be an A3TruePCConfig, got {type(config).__name__}")
        super().__init__(
            substrate,
            layers=layers,
            rank=rank,
            seq_len=seq_len,
            scale=scale,
            activation=activation,
            config=config,
        )  # validation + shared attributes
        self._first = min(self.layers)
        self._last = int(substrate.architecture.num_layers) - 1
        if self._first < 1:
            raise ValueError(
                "true PC needs the first adapted layer >= 1 (its input state h_(first-1) is clamped)"
            )
        self.delta = bool(config.delta_states)
        self.window = tuple(range(self._first, self._last + 1))
        # replace the hybrid graph built by the parent constructor
        self.structure, self._tail_name = build_true_pc_graph(
            substrate=self.sub,
            layers=self.layers,
            rank=self.rank,
            seq_len=self.seq_len,
            scale=self.scale,
            activation_class=_ACTIVATIONS[activation],
            config=self.cfg,
        )

    # ---- parameter layout: A_l lives in the latent node z<l> (inherited layout); B_l in the block node H<l>
    def predictor_weight(self, params, layer: int) -> jax.Array:
        slot = "h0" if self.delta else "in"
        return params.nodes[f"z{layer}"].weights[f"h0_{layer}->z{layer}:{slot}"]

    def projection(self, params, layer: int) -> jax.Array:
        name = block_name(layer)
        return params.nodes[name].weights[f"z{layer}->{name}:z"]

    # ---- clean pass additionally returns the clamped input state of the window, h_(first-1)
    def clean_pass(self, ids):
        wanted = (self._first - 1, *self.layers)
        clean = self.sub.run_with_interception(
            ids, modify_fn=identity_modify, intercept_layers=wanted
        )
        h0 = {l: jax.lax.stop_gradient(clean.hidden_state(l)) for l in wanted}
        return h0, jax.lax.stop_gradient(clean.logits)

    def make_batch(self, ids):
        batch, h0, base_logits = super().make_batch(ids)
        if not self.delta:
            batch["hin"] = h0[self._first - 1].astype(jnp.float32)
        return batch, h0, base_logits

    def _reference(self, params, ids, h0):
        """Feedforward augmented trajectory h0_i (window) and latents z0_l = act(h0 A) at the CURRENT parameters."""
        sg = jax.lax.stop_gradient
        act = self._activation
        z0 = {
            l: type(act).forward(
                h0[l].astype(jnp.float32) @ sg(self.predictor_weight(params, l)), act.config
            )
            for l in self.layers
        }
        B = {l: sg(self.projection(params, l)) for l in self.layers}
        rec = {}

        def modify(hidden, idx):
            if idx in z0:
                hidden = hidden + (self.scale * (z0[idx] @ B[idx].astype(jnp.float32))).astype(
                    hidden.dtype
                )
            if idx in self.window:
                rec[idx] = hidden.astype(jnp.float32)
            return hidden

        self.sub.run_with_interception(ids, modify_fn=modify, intercept_layers=self.window)
        return {i: sg(v) for i, v in rec.items()}, {l: sg(v) for l, v in z0.items()}

    def full_batch(self, params, ids):
        """make_batch plus, in delta coordinates, the clamped reference trajectory (it depends on the parameters)."""
        batch, h0, base_logits = self.make_batch(ids)
        if self.delta:
            refs, zref = self._reference(params, batch["x"], h0)
            batch["din"] = jnp.zeros_like(h0[self._first - 1], dtype=jnp.float32)
            batch["refin"] = h0[self._first - 1].astype(jnp.float32)
            batch.update({f"ref{i}": refs[i] for i in self.window})
            batch.update({f"zref{l}": zref[l] for l in self.layers})
        return batch, h0, base_logits

    def _normalize(self, grads):
        target = self.cfg.grad_rms
        if target <= 0:
            return grads

        def rescale(g):
            rms = jnp.sqrt(jnp.mean(jnp.square(g.astype(jnp.float32))))
            return jnp.where(rms > 0, g * (target / jnp.maximum(rms, 1e-38)), g)

        return jax.tree_util.tree_map(rescale, grads)

    def train_grads(self, params, ids, key):
        """Local PC gradients (FabricPC node-level autodiff at the settled states) and the objective terms."""
        batch, _, _ = self.full_batch(params, ids)
        result = infer_and_compute_grads(self.structure, params, batch, key, self.layers)
        if getattr(result, "state", None) is None:
            raise RuntimeError(
                "A3GraphResult.state is missing: apply a3_true_pc_apply_patch.py (a3_graph.py edit)"
            )
        n, nodes = result.n_pred, result.state.nodes
        hidden = sum(jnp.sum(nodes[block_name(i)].energy) for i in self.window) / n
        latent = sum(jnp.sum(nodes[f"z{l}"].energy) for l in self.layers) / n
        task = jnp.sum(nodes[READOUT].energy) / n  # CE + lambda_kl * KL at the settled readout
        aux = {
            "n_pred": n,
            "energy_before": result.energy_before,
            "energy_after": result.energy_after,  # exact at z^(K): the state is refreshed after inference
            "energy_after_exact": result.energy_after,
            "task": task,  # settled-state CE + lambda_kl KL (label-conditioned: never a validation number)
            "spring": hidden + latent,  # predictive-coding energy
            "hidden_energy": hidden,
            "latent_energy": latent,
            "z_star": result.z_star,
            "pred": result.pred,
        }
        return self._normalize(result.grads), aux

    def energy_curve(self, params, ids, key, steps=None):
        batch, _, _ = self.full_batch(params, ids)
        return compute_energy_curve(
            structure=self.structure, params=params, batch=batch, key=key, steps=steps
        )