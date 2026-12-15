"""Is the local true-PC parameter update a descent direction for the deployed loss?

For one batch it compares, per adapted layer, the local-PC gradient (what training uses) with the EXACT gradient of the
deployed cross-entropy (what backprop would use), over a grid of inference steps K and step sizes eta_z:

    cos       = cosine similarity of the two gradients (1 = same direction, 0 = unrelated, < 0 = uphill)
    ratio     = ||PC gradient|| / ||exact gradient||
    pc_energy = PC energy per token at the settled states (huge = the inference diverged)

    python experiments/diagnose_a3_true_pc.py --model gpt2 --Ks 6 8 12 --etas 0.003 0.01
    python experiments/diagnose_a3_true_pc.py --absolute ...      # the old absolute-state version, for comparison
The exact gradient is used ONLY here, never in training. One batch per (K, eta): a few seconds each on a GPU.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

TEXT = (
    "The old lighthouse keeper climbed the spiral stairs every evening to light the lamp. One night a storm rolled "
    "in from the sea and the waves crashed against the rocks below. A small boat appeared in the distance, tossed by "
    "the wind. The keeper rang the bell and waved his lantern until the sailors found the harbour and were safe. "
)


def _cos(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na == 0 or nb == 0 else float(a @ b / (na * nb))


def _norm(a) -> float:
    return float(np.linalg.norm(np.asarray(a, np.float64).ravel()))


def run_diagnosis(
    sub,
    layers,
    scale,
    rank,
    ids,
    ks,
    etas,
    a_std=0.05,
    b_std=0.02,
    sigma_h2=1.0,
    sigma_z2=1.0,
    seed=0,
    delta=True,
):
    from stages.stage_A.a3.a3_true_pc import A3TruePCConfig, A3TruePCModel

    def make(k, eta):
        cfg = A3TruePCConfig(
            infer_steps=k,
            eta_z=eta,
            sigma2=sigma_z2,
            lambda_kl=0.0,
            predictor_init_std=a_std,
            projection_init_std=b_std,
            sigma_h2=sigma_h2,
            delta_states=delta,
            grad_rms=0.0,
        )  # raw gradients: the scale is part of what is being measured
        return A3TruePCModel(
            sub, layers=tuple(layers), rank=rank, seq_len=ids.shape[1], scale=scale, config=cfg
        )

    first = make(ks[0], etas[0])
    params = first.init_params(jax.random.PRNGKey(seed))  # the same A and B for every (K, eta)

    def deployed_ce(p):
        logits, _ = first.deploy_logits(p, ids)
        return sub.compute_loss(logits, ids, losses=("CE",))

    exact = jax.grad(deployed_ce)(params)  # exact gradient of the deployed loss (diagnostics only)
    rows = []
    for k in ks:
        for eta in etas:
            model = make(k, eta)
            grads, aux = model.train_grads(params, ids, jax.random.PRNGKey(1))
            row = {
                "K": k,
                "eta": eta,
                "pc_energy": float(aux["spring"]),
                "task": float(aux["task"]),
                "layers": {},
            }
            for l in model.layers:
                gB, eB = np.asarray(model.projection(grads, l)), np.asarray(
                    model.projection(exact, l)
                )
                gA, eA = np.asarray(model.predictor_weight(grads, l)), np.asarray(
                    model.predictor_weight(exact, l)
                )
                row["layers"][l] = {
                    "cosB": _cos(gB, eB),
                    "ratioB": _norm(gB) / max(_norm(eB), 1e-30),
                    "cosA": _cos(gA, eA),
                    "ratioA": _norm(gA) / max(_norm(eA), 1e-30),
                }
            rows.append(row)
    return rows


def format_rows(rows) -> str:
    lines = []
    for r in rows:
        bad = (not math.isfinite(r["pc_energy"])) or r["pc_energy"] > 1e4
        lines.append(
            f"K={r['K']:>3} eta={r['eta']:<7g} pc_energy={r['pc_energy']:.3g} {'DIVERGED' if bad else ''}"
        )
        for l, d in r["layers"].items():
            lines.append(
                f"    layer {l:>2}  B: cos {d['cosB']:+.3f} ratio {d['ratioB']:.2e}   "
                f"A: cos {d['cosA']:+.3f} ratio {d['ratioA']:.2e}"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="gpt2")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--Ks", type=int, nargs="+", default=[6, 8, 12])
    p.add_argument("--etas", type=float, nargs="+", default=[0.001, 0.003, 0.01])
    p.add_argument(
        "--a-std",
        type=float,
        default=0.05,
        help="non-zero A and B so both gradients are non-trivial",
    )
    p.add_argument("--b-std", type=float, default=0.02)
    p.add_argument("--sigma-h2", type=float, default=1.0)
    p.add_argument(
        "--absolute",
        action="store_true",
        help="absolute hidden states instead of delta coordinates",
    )
    a = p.parse_args(argv)

    from frozenllm.substrate import FrozenSubstrate
    from residual import ResidualAdapter, ResidualConfig

    sub = FrozenSubstrate(a.model)
    adapter = ResidualAdapter(ResidualConfig(rank=a.rank, alpha=16), sub.architecture)
    toks = sub.tokenizer(TEXT * 8)["input_ids"]
    ids = jnp.asarray([toks[i * 7 : i * 7 + a.seq_len] for i in range(a.batch)], dtype=jnp.int32)
    assert ids.shape == (
        a.batch,
        a.seq_len,
    ), f"not enough text for the requested batch/seq_len: {ids.shape}"
    rows = run_diagnosis(
        sub,
        tuple(adapter.layers),
        float(adapter.scale),
        a.rank,
        ids,
        a.Ks,
        a.etas,
        a.a_std,
        a.b_std,
        a.sigma_h2,
        delta=not a.absolute,
    )
    print(format_rows(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())