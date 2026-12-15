"""FabricPC nodes for A3 true local-state predictive coding.

Two coordinate systems (chosen by the graph, detected by the presence of a ':ref' edge):
  absolute   the node state is the hidden state h_i itself; mu_i = F_i(h_(i-1)) + s z B.
  delta      the node state is the DEVIATION d_i = h_i - h0_i from the feedforward reference h0_i (an input, clamped);
             mu~_i = J_i d_(i-1) + s dz B  with J_i d computed by jax, Gaussian energy 1/(2 sh2)||h_i - mu_i||^2 (the stock GaussianEnergy of NodeBase).jvp (exact, linear in d). Errors are then exactly 0
             at the feedforward init and no large number is subtracted from a large number, so the learning signal
             (which shrinks by about eta per hop) stays above float32 resolution on real models whose hidden states
             have norms of 10^2..10^3. This is the same energy, linearised around the feedforward point."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import NormalInitializer, initialize
from fabricpc.core.types import NodeParams
from fabricpc.nodes.base import NodeBase, SlotSpec

from ..a3_tail import FrozenTail, _check_real, _is_int


def block_output(substrate, ids: jax.Array, layer: int, h_prev: jax.Array) -> jax.Array:
    """F_layer(h_prev): the frozen block's own output on an arbitrary input state (no residual added)."""
    if layer < 1:
        raise ValueError("block nodes need layer >= 1 (layer 0 would need the embedding as input)")
    rec: dict[str, jax.Array] = {}

    def modify(hidden, layer_idx):
        if layer_idx == layer - 1:
            return h_prev.astype(
                hidden.dtype
            )  # cut the chain: the block sees the node's own input state
        if layer_idx == layer:
            rec["out"] = hidden
        return hidden

    substrate.run_with_interception(ids, modify_fn=modify, intercept_layers=(layer - 1, layer))
    return rec["out"].astype(jnp.float32)


def readout_logits(substrate, ids: jax.Array, last_layer: int, h_top: jax.Array) -> jax.Array:
    """g(h_top): frozen final norm + head applied to an arbitrary last-block state."""

    def modify(hidden, layer_idx):
        return h_top.astype(hidden.dtype) if layer_idx == last_layer else hidden

    return substrate.run_with_interception(
        ids, modify_fn=modify, intercept_layers=(last_layer,)
    ).logits


class FrozenBlockColumn(NodeBase):
    _substrate: Any = None  # bound by make_true_pc_nodes()

    def __init__(
        self, shape, name, *, layer, hidden_size, scale=1.0, projection_scale=0.01, sigma_h2=1.0
    ):
        if not _is_int(layer) or layer < 1:
            raise ValueError(f"layer must be an integer >= 1, got {layer!r}")
        if not _is_int(hidden_size) or hidden_size <= 0:
            raise ValueError(f"hidden_size must be a positive integer, got {hidden_size!r}")
        scale = _check_real("scale", scale, allow_zero=False)
        projection_scale = _check_real("projection_scale", projection_scale, allow_zero=False)
        sigma_h2 = _check_real("sigma_h2", sigma_h2, allow_zero=False)
        super().__init__(
            shape=tuple(shape),
            name=name,
            activation=IdentityActivation(),
            energy=GaussianEnergy(precision=1.0 / sigma_h2),
            latent_init=NormalInitializer(),
            weight_init=NormalInitializer(mean=0.0, std=projection_scale),
            layer=int(layer),
            hidden_size=int(hidden_size),
            scale=scale,
        )

    @staticmethod
    def get_slots() -> dict[str, SlotSpec]:
        return {
            "h": SlotSpec(name="h", is_multi_input=False),  # previous node's state
            "z": SlotSpec(name="z", is_multi_input=False),  # latent code (adapted layers only)
            "ids": SlotSpec(name="ids", is_multi_input=False),  # clamped tokens, data
            "ref": SlotSpec(
                name="ref", is_multi_input=False
            ),  # delta mode: feedforward reference h0_(i-1)
            "zref": SlotSpec(
                name="zref", is_multi_input=False
            ),  # delta mode: feedforward reference z0_i of the column
        }

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config) -> NodeParams:
        z_keys = [k for k in input_shapes if k.endswith(":z")]
        if len(z_keys) > 1:
            raise ValueError("a block node takes at most one :z edge")
        if len([k for k in input_shapes if k.endswith(":h")]) != 1:
            raise ValueError("a block node requires exactly one :h edge")
        if len([k for k in input_shapes if k.endswith(":ids")]) != 1:
            raise ValueError("a block node requires exactly one :ids edge")
        if not z_keys:
            return NodeParams(weights={}, biases={})  # frozen block without a column
        rank = tuple(input_shapes[z_keys[0]])[-1]
        return NodeParams(
            weights={z_keys[0]: initialize(key, (rank, int(config["hidden_size"])), weight_init)},
            biases={},
        )

    @staticmethod
    def predict(params, inputs, state, node_info):
        cls, cfg = node_info.node_class, node_info.node_config
        sub = cls._substrate
        if sub is None:
            raise RuntimeError(
                "FrozenBlockColumn has no substrate; build it with make_true_pc_nodes()"
            )
        h_prev = next(v for k, v in inputs.items() if k.endswith(":h"))
        ids = next(v for k, v in inputs.items() if k.endswith(":ids")).astype(jnp.int32)
        ref = next((v for k, v in inputs.items() if k.endswith(":ref")), None)
        if ref is None:  # absolute coordinates
            mu = block_output(sub, ids, int(cfg["layer"]), h_prev)
        else:  # delta coordinates: J_i d_prev, exact to first order and free of cancellation
            layer = int(cfg["layer"])
            _, mu = jax.jvp(
                lambda h: block_output(sub, ids, layer, h),
                (ref.astype(jnp.float32),),
                (h_prev.astype(jnp.float32),),
            )
        z_key = next((k for k in inputs if k.endswith(":z")), None)
        if z_key is not None:  # the trainable column B_i: mu = F_i(h) + s z B
            B = params.weights[z_key].astype(jnp.float32)
            col = inputs[z_key].astype(jnp.float32) @ B
            zref = next((v for k, v in inputs.items() if k.endswith(":zref")), None)
            if zref is not None:
                # delta coordinates: the VALUE is s*dz*B (the reference part s*z0*B is already inside h0), but the
                # parameter DERIVATIVE must see the full latent z0 + dz: B - stop_gradient(B) is exactly 0 in value
                col = col + zref.astype(jnp.float32) @ (B - jax.lax.stop_gradient(B))
            mu = mu + float(cfg["scale"]) * col
        return mu, None

    @staticmethod
    def forward_and_latent_grads(params, inputs, state, node_info, is_clamped):
        """Autodiff w.r.t. every float input (previous state, latent) and the own state; ids are data."""
        node_class = node_info.node_class
        data = (
            ":ids",
            ":ref",
            ":zref",
        )  # tokens and feedforward references are data, never differentiated
        diff = {k: v for k, v in inputs.items() if not k.endswith(data)}
        fixed = {k: v for k, v in inputs.items() if k.endswith(data)}

        def energy_fn(d, z_latent):
            new_s = node_class.forward(
                params, {**fixed, **d}, state._replace(z_latent=z_latent), node_info
            )
            return jnp.sum(new_s.energy), new_s

        (_, new_state), (g_in, self_grad) = jax.value_and_grad(
            energy_fn, argnums=(0, 1), has_aux=True
        )(diff, state.z_latent)
        grads = dict(g_in)
        for k, v in fixed.items():
            grads[k] = jnp.zeros(v.shape, jnp.float32)
        return new_state, grads, self_grad


class FrozenReadout(FrozenTail):
    """g(h_top) + CE/KL energy. Reuses FrozenTail.energy and FrozenTail.forward_and_latent_grads: the top state
    arrives on the multi-input ':z' slot, which is the one FrozenTail differentiates. In delta coordinates the state
    is d_top and an optional ':ref' edge supplies h0_top (h_top = h0_top + d_top)."""

    @staticmethod
    def get_slots() -> dict[str, SlotSpec]:
        return {**FrozenTail.get_slots(), "ref": SlotSpec(name="ref", is_multi_input=False)}

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config) -> NodeParams:
        if len([k for k in input_shapes if k.endswith(":z")]) != 1:
            raise ValueError("FrozenReadout requires exactly one :z edge (the top block state)")
        ids_keys = [k for k in input_shapes if k.endswith(":ids")]
        if len(ids_keys) != 1:
            raise ValueError("FrozenReadout requires exactly one incoming :ids edge")
        seq = tuple(input_shapes[ids_keys[0]])[0]
        if len(node_shape) != 2 or node_shape[0] != seq - 1:
            raise ValueError(
                f"FrozenReadout shape {tuple(node_shape)} must have sequence length {seq - 1}"
            )
        base_keys = [k for k in input_shapes if k.endswith(":base_logp")]
        if float(config["lambda_kl"]) > 0.0 and len(base_keys) != 1:
            raise ValueError("lambda_kl > 0 requires an incoming :base_logp edge")
        if base_keys and tuple(input_shapes[base_keys[0]]) != tuple(node_shape):
            raise ValueError("base_logp shape must match the readout shape")
        return NodeParams(weights={}, biases={})

    @staticmethod
    def predict(params, inputs, state, node_info):
        cls, cfg = node_info.node_class, node_info.node_config
        sub = cls._substrate
        if sub is None:
            raise RuntimeError("FrozenReadout has no substrate; build it with make_true_pc_nodes()")
        h_top = next(v for k, v in inputs.items() if k.endswith(":z"))
        ids = next(v for k, v in inputs.items() if k.endswith(":ids")).astype(jnp.int32)
        base_logp = next((v for k, v in inputs.items() if k.endswith(":base_logp")), None)
        ref = next((v for k, v in inputs.items() if k.endswith(":ref")), None)
        if ref is not None:
            h_top = ref.astype(jnp.float32) + h_top.astype(jnp.float32)
        logits = readout_logits(sub, ids, int(cfg["layers"][0]), h_top)
        logp = jax.nn.log_softmax(logits[:, :-1, :].astype(jnp.float32), axis=-1)
        if float(cfg["lambda_kl"]) > 0.0:
            if base_logp is None or base_logp.shape != logp.shape:
                raise ValueError("lambda_kl > 0 requires base_logp matching the log-probabilities")
            base_logp = jax.lax.stop_gradient(base_logp.astype(jnp.float32))
        else:
            base_logp = None
        return jnp.exp(logp), (logp, base_logp)


class LatentColumn(NodeBase):
    """Delta-coordinate latent: state dz = z - z0, prediction act(h0 A) - z0 (z0 = the clamped reference). The weight A
    keeps the shape and the role of the hybrid predictor; at the reference point the prediction is exactly zero.
    """

    def __init__(self, shape, name, *, activation, sigma2=1.0, init_std=0.01):
        super().__init__(
            shape=tuple(shape),
            name=name,
            activation=activation,
            energy=GaussianEnergy(precision=1.0 / _check_real("sigma2", sigma2, allow_zero=False)),
            latent_init=NormalInitializer(),
            weight_init=NormalInitializer(
                mean=0.0, std=_check_real("init_std", init_std, allow_zero=False)
            ),
        )

    @staticmethod
    def get_slots() -> dict[str, SlotSpec]:
        return {
            "h0": SlotSpec(name="h0", is_multi_input=False),
            "ref": SlotSpec(name="ref", is_multi_input=False),
        }

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config) -> NodeParams:
        h0_keys = [k for k in input_shapes if k.endswith(":h0")]
        if len(h0_keys) != 1 or len([k for k in input_shapes if k.endswith(":ref")]) != 1:
            raise ValueError("a delta latent needs exactly one :h0 edge and one :ref edge")
        d, rank = tuple(input_shapes[h0_keys[0]])[-1], tuple(node_shape)[-1]
        return NodeParams(weights={h0_keys[0]: initialize(key, (d, rank), weight_init)}, biases={})

    @staticmethod
    def predict(params, inputs, state, node_info):
        key = next(k for k in inputs if k.endswith(":h0"))
        ref = next(v for k, v in inputs.items() if k.endswith(":ref"))
        act = node_info.activation
        pre = inputs[key].astype(jnp.float32) @ params.weights[key]
        return type(act).forward(pre, act.config) - ref.astype(jnp.float32), None


def make_true_pc_nodes(substrate):
    """(FrozenBlockColumn, FrozenReadout, LatentColumn): the first two bound to a substrate (run_with_interception)."""
    if substrate is None or not callable(getattr(substrate, "run_with_interception", None)):
        raise TypeError("make_true_pc_nodes requires a substrate with run_with_interception(...)")
    return (
        type("FrozenBlockColumn", (FrozenBlockColumn,), {"_substrate": substrate}),
        type("FrozenReadout", (FrozenReadout,), {"_substrate": substrate}),
        LatentColumn,
    )


__all__ = [
    "FrozenBlockColumn",
    "FrozenReadout",
    "LatentColumn",
    "block_output",
    "readout_logits",
    "make_true_pc_nodes",
]