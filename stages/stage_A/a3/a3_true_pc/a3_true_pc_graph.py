"""FabricPC graph for A3 true PC: one node per frozen block from the first adapted layer to the last block.
    hin (clamped h_(first-1)) -> H_first -> ... -> H_last -> readout (CE + KL, target y clamped)
    h0_l (clamped) --A_l--> z_l --B_l--> H_l          for every adapted layer l

"""

from __future__ import annotations

from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.initializers import NormalInitializer
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.nodes import IdentityNode, Linear

from .a3_true_pc_nodes import make_true_pc_nodes

READOUT = "readout"


def block_name(layer: int) -> str:
    return f"H{layer}"


def build_true_pc_graph(substrate, layers, rank, seq_len, scale, activation_class, config):
    d = int(substrate.architecture.hidden_size)
    vocab = int(substrate.architecture.vocab_size)
    last = (
        int(substrate.architecture.num_layers) - 1
    )  # the window reaches the readout (no clamped intermediate)
    first = min(layers)
    window = tuple(range(first, last + 1))
    Block, Readout, Latent = make_true_pc_nodes(substrate)
    delta = bool(getattr(config, "delta_states", False))

    ids = IdentityNode(shape=(seq_len,), name="ids")
    h0 = {l: IdentityNode(shape=(seq_len, d), name=f"h0_{l}") for l in layers}
    blocks = {
        i: Block(
            shape=(seq_len, d),
            name=block_name(i),
            layer=i,
            hidden_size=d,
            scale=scale,
            projection_scale=config.projection_init_std,
            sigma_h2=config.sigma_h2,
        )
        for i in window
    }
    readout = Readout(
        shape=(seq_len - 1, vocab),
        name=READOUT,
        layers=(last,),
        hidden_size=d,
        scale=1.0,
        projection_scale=config.projection_init_std,
        lambda_kl=config.lambda_kl,
    )
    if (
        delta
    ):  # states are deviations from the feedforward reference (clamped data nodes din, refin, ref<i>, zref<l>)
        z = {
            l: Latent(
                shape=(seq_len, rank),
                name=f"z{l}",
                activation=activation_class(),
                sigma2=config.sigma2,
                init_std=config.predictor_init_std,
            )
            for l in layers
        }
        din = IdentityNode(shape=(seq_len, d), name="din")
        refin = IdentityNode(shape=(seq_len, d), name="refin")
        refs = {i: IdentityNode(shape=(seq_len, d), name=f"ref{i}") for i in window}
        zrefs = {l: IdentityNode(shape=(seq_len, rank), name=f"zref{l}") for l in layers}
        first_in, first_ref = din, refin
        extra_nodes = [din, refin, *refs.values(), *zrefs.values()]
    else:  # absolute states
        z = {
            l: Linear(
                shape=(seq_len, rank),
                name=f"z{l}",
                activation=activation_class(),
                energy=GaussianEnergy(precision=1.0 / config.sigma2),
                use_bias=False,
                weight_init=NormalInitializer(mean=0.0, std=config.predictor_init_std),
            )
            for l in layers
        }
        hin = IdentityNode(shape=(seq_len, d), name="hin")
        first_in, first_ref, refs, zrefs = hin, None, {}, {}
        extra_nodes = [hin]

    nodes = [ids, *extra_nodes, *h0.values(), *z.values(), *blocks.values(), readout]
    edges = [
        Edge(source=ids, target=readout.slot("ids")),
        Edge(source=first_in, target=blocks[first].slot("h")),
    ]
    if delta:
        edges.append(Edge(source=first_ref, target=blocks[first].slot("ref")))
    for i in window:
        edges.append(Edge(source=ids, target=blocks[i].slot("ids")))
        if i > first:
            edges.append(Edge(source=blocks[i - 1], target=blocks[i].slot("h")))
            if delta:
                edges.append(Edge(source=refs[i - 1], target=blocks[i].slot("ref")))
    edges.append(Edge(source=blocks[last], target=readout.slot("z")))
    if delta:
        edges.append(Edge(source=refs[last], target=readout.slot("ref")))
    for l in layers:
        if delta:
            edges += [
                Edge(source=h0[l], target=z[l].slot("h0")),
                Edge(source=zrefs[l], target=z[l].slot("ref")),
                Edge(source=z[l], target=blocks[l].slot("z")),
                Edge(source=zrefs[l], target=blocks[l].slot("zref")),
            ]
        else:
            edges += [
                Edge(source=h0[l], target=z[l]),
                Edge(source=z[l], target=blocks[l].slot("z")),
            ]

    task = {"x": ids, "y": readout, **{f"h0_{l}": h0[l] for l in layers}}
    if delta:
        task.update(
            {
                "din": din,
                "refin": refin,
                **{f"ref{i}": refs[i] for i in window},
                **{f"zref{l}": zrefs[l] for l in layers},
            }
        )
    else:
        task["hin"] = hin
    if config.lambda_kl > 0:
        base = IdentityNode(shape=(seq_len - 1, vocab), name="base")
        nodes.append(base)
        edges.append(Edge(source=base, target=readout.slot("base_logp")))
        task["base"] = base

    structure = graph(
        nodes=nodes,
        edges=edges,
        task_map=TaskMap(**task),
        inference=InferenceSGD(eta_infer=config.eta_z, infer_steps=config.infer_steps),
    )
    return structure, READOUT