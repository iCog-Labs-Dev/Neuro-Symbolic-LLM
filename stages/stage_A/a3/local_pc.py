"""A3: local state inference on clamped, adjacent frozen-block observations."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from frozenllm.substrate import identity_modify
from metrics.representation import hep_nudge, hep_nudge_loss, output_error, settling_loss
from residual.hep import highway_for, init_hep

from .a3_model import A3HybridConfig, A3Model, _require_nonnegative
from .a3_tail import residual_modify


@dataclass(frozen=True)
class LocalConfig(A3HybridConfig):
    anchor_weight: float = 0.0
    step_weight: float = 0.0
    nudge_weight: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        for name in ("anchor_weight", "step_weight", "nudge_weight"):
            _require_nonnegative(name, getattr(self, name))


class LocalPCModel(A3Model):
    """Retain the deployed low-rank adapter; train it as an adjacent-block predictor."""

    def init_params(self, key):
        params = {"adapter": super().init_params(key)}
        if self.cfg.nudge_weight:
            params["hep"] = init_hep(
                "lowrank", int(jax.random.bits(key)), self.layers,
                self.vocab_size, self.rank, self.rank,
            )
        return params

    def predictor_weight(self, params, layer):
        return super().predictor_weight(params["adapter"], layer)

    def projection(self, params, layer):
        return super().projection(params["adapter"], layer)

    def _observations(self, ids):
        sites = sorted(set(self.layers) | {i + 1 for i in self.layers})
        clean = self.sub.run_with_interception(
            ids, modify_fn=identity_modify, intercept_layers=sites
        )
        states = {i: jax.lax.stop_gradient(clean.hidden_state(i)).astype(jnp.float32)
                  for i in sites}
        return states, jax.lax.stop_gradient(clean.logits)

    def _objective(self, params, ids, states, base, steps, *, curve=False):
        cfg = self.cfg
        prior = self.predict_latents(params, states)
        projections = {i: self.projection(params, i) for i in self.layers}
        settled = {}
        energies = []
        penalties = []
        curves = []
        if cfg.nudge_weight:
            eps, mask = output_error(base, ids)

        for i in self.layers:
            # The observation is the actual change across two frozen block outputs.
            target = states[i + 1] - states[i]
            b = projections[i]
            mu = prior[i]

            def energy(z):
                error = target - self.scale * (z @ b)
                return 0.5 * jnp.mean(
                    jnp.sum(error**2, axis=-1) / cfg.sigma2
                    + jnp.sum((z - mu)**2, axis=-1)
                )

            nudge = 0.0
            penalty = 0.0
            if cfg.nudge_weight:
                highway = highway_for(
                    "lowrank", i, params=params["hep"], d_out=self.vocab_size,
                    d_hidden=self.rank, rank=self.rank,
                )
                projected = hep_nudge(eps, highway)
                nudge = jnp.pad(projected, ((0, 0), (0, 1), (0, 0)))
                norm, _ = hep_nudge_loss(eps, highway, mask=mask, backend="jax")
                penalty = cfg.nudge_weight * norm

            def update(z, _):
                # Per-token derivative; batch and sequence length do not scale eta.
                error = self.scale * (z @ b) - target
                gradient = self.scale * (error @ b.T) / cfg.sigma2 + (z - mu)
                next_z = z - cfg.eta_z * (gradient + nudge)
                return next_z, next_z

            final, history = jax.lax.scan(update, mu, None, length=steps)
            settled[i] = jax.lax.stop_gradient(final)
            energies.append(energy(settled[i]))
            if curve or cfg.anchor_weight or cfg.step_weight:
                trajectory = jnp.concatenate((mu[None], history), axis=0)
                if curve:
                    curves.append(jax.vmap(energy)(trajectory))
                if cfg.anchor_weight or cfg.step_weight:
                    settling, _ = settling_loss(
                        {i: trajectory}, {i: mu}, anchor_weight=cfg.anchor_weight,
                        step_weight=cfg.step_weight,
                    )
                    penalty += settling
            penalties.append(penalty)

        pc = jnp.mean(jnp.stack(energies))
        stability = jnp.mean(jnp.stack(penalties))
        if curve:
            return jnp.mean(jnp.stack(curves), axis=0)
        kl = jnp.zeros(())
        if cfg.lambda_kl:
            logits = self.sub.run_with_interception(
                ids, modify_fn=residual_modify(settled, projections, self.scale),
                intercept_layers=self.layers,
            ).logits
            kl = self.sub.compute_loss(
                logits[:, :-1], None, losses=("KL",), base_logits=base[:, :-1]
            )
        total = pc + stability + cfg.lambda_kl * kl
        return total, {"total": total, "pc_energy": pc, "stability": stability, "kl": kl}

    def train_grads(self, params, ids, key):
        states, base = self._observations(self._check_ids(ids))
        (_, metrics), grads = jax.value_and_grad(self._objective, has_aux=True)(
            params, ids, states, base, self.cfg.infer_steps
        )
        return grads, metrics

    def energy_curve(self, params, ids, key, steps=None):
        states, base = self._observations(self._check_ids(ids))
        values = self._objective(
            params, ids, states, base, self.cfg.infer_steps if steps is None else steps,
            curve=True,
        )
        return values.tolist()
