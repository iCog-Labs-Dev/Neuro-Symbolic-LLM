"""Benchmark A3 true PC against the hybrid A3: same data, eval size and seeds; one command, one result table.

Variants (each runs through its own existing runner):
  hybrid          the first A3, its own yaml
  hybrid_smallB   the first A3 with predictor_init_std 0.01 / projection_init_std 0.001 (the true-PC init scale)
  true_pc         A3 true PC, its own yaml
    python experiments/benchmark_a3_true_pc.py --K 8 --seeds 0 1 2 --epochs 1 --eval-batches 8 --model gpt2 \\
        --output-dir runs_bench
    python experiments/benchmark_a3_true_pc.py --from-json <output-dir>/<tag>_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SMALL_B = {"predictor_init_std": 0.01, "projection_init_std": 0.001}
VARIANTS = ("hybrid", "hybrid_smallB", "true_pc")
PAIRS = (("true_pc", "hybrid_smallB"), ("true_pc", "hybrid"), ("hybrid_smallB", "hybrid"))
METRICS = (
    ("test_ppl", "Test PPL", 2),
    ("test_loss", "Test loss (cross-entropy, nats per token)", 4),
    ("mean_seen_loss", "Mean seen loss after the last task", 4),
)


def _last(values):
    values = [v for v in (values or []) if v is not None]
    return values[-1] if values else None


def write_config(base: Path, seed: int, over: dict, path: Path) -> Path:
    import yaml

    cfg = yaml.safe_load(base.read_text())
    cfg.setdefault("adapter", {})["seed"] = seed
    cfg.setdefault("training", {})["seed"] = seed
    cfg["a3_hybrid"].update(over)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def summarize(name: str, k: int, seed: int, run_dir: Path, seconds: float, status: int) -> dict:
    """One row from a run's results.json (missing keys show as None instead of failing)."""
    path = run_dir / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    test = res.get("test") or {}
    domain = next(iter(test), None)
    row = test.get(domain) or {}
    return {
        "variant": name, "K": k, "seed": seed, "domain": domain,
        "test_loss": row.get("loss"), "test_ppl": row.get("ppl"), "base_ppl": row.get("base_ppl"),
        "mean_seen_loss": _last(res.get("mean_seen_loss")), "forgetting": _last(res.get("mean_forgetting")),
        "steps": res.get("steps"), "params_unchanged": res.get("params_unchanged"),
        "seconds": round(seconds, 1), "exit": status,
    }


def _fmt(v, nd=4):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def report(rows: list[dict], header: str) -> str:
    lines = [header, "", "## Every run", "",
             "| variant | K | seed | test loss | test PPL | base PPL | mean seen loss | forgetting | steps | frozen ok | s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['K']} | {r['seed']} | {_fmt(r['test_loss'])} | {_fmt(r['test_ppl'], 2)} | "
                     f"{_fmt(r['base_ppl'], 2)} | {_fmt(r['mean_seen_loss'])} | {_fmt(r['forgetting'])} | "
                     f"{_fmt(r['steps'])} | {_fmt(r['params_unchanged'])} | {_fmt(r['seconds'], 0)} |")
    base = next((r["base_ppl"] for r in rows if r["base_ppl"]), None)
    if base:
        lines += ["", f"Base GPT-2 (no adapter): test PPL {base:.2f}, test loss {math.log(base):.4f}."]

    vals = {}  # (metric, variant, K) -> {seed: value}
    for key, title, nd in METRICS:
        lines += ["", f"## {title} per variant (lower is better; std = population std over seeds)", "",
                  "| variant | K | per seed | mean | std |", "|---|---|---|---|---|"]
        for k in sorted({r["K"] for r in rows}):
            for v in VARIANTS:
                sel = {r["seed"]: r[key] for r in rows if r["variant"] == v and r["K"] == k and r[key] is not None}
                if not sel:
                    continue
                vals[(key, v, k)] = sel
                x = list(sel.values())
                lines.append(f"| {v} | {k} | {', '.join(f'{a:.{nd}f}' for a in x)} | {st.fmean(x):.{nd}f} | "
                             f"{(st.pstdev(x) if len(x) > 1 else 0.0):.{nd}f} |")

    lines += ["", "## Paired differences, same seed (negative = first variant is better)", ""]
    for key, _title, nd in METRICS:
        for k in sorted({r["K"] for r in rows}):
            for a, b in PAIRS:
                if (key, a, k) in vals and (key, b, k) in vals:
                    seeds = sorted(set(vals[(key, a, k)]) & set(vals[(key, b, k)]))
                    if not seeds:
                        continue
                    d = [vals[(key, a, k)][s] - vals[(key, b, k)][s] for s in seeds]
                    spread = max(st.pstdev(list(vals[(key, a, k)].values())), st.pstdev(list(vals[(key, b, k)].values())))
                    verdict = "within seed spread" if abs(st.fmean(d)) <= spread else "larger than seed spread"
                    lines.append(f"- {key} K={k}  {a} - {b}: {[round(x, nd) for x in d]}  "
                                 f"mean {st.fmean(d):+.{nd}f}  ({verdict})")

    for (key, v, k), sel in vals.items():
        if key == "test_ppl" and len(sel) > 1 and len({round(x, 6) for x in sel.values()}) == 1:
            lines.append(f"\n**WARNING: {v} K={k} gave identical PPL for every seed; "
                         "the seed has no effect on this variant.**")
    return "\n".join(lines) + "\n"


def run_benchmark(argv: Sequence[str] | None, variants: dict[str, tuple[Callable, Path, dict]]) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--K", type=int, nargs="+", default=[8], help="inference steps; each value runs every variant")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--output-dir", default="runs_bench")
    p.add_argument("--tag", default=time.strftime("bench%m%d-%H%M%S"))
    p.add_argument("--only", choices=VARIANTS, nargs="+", help="run only these variants")
    args, passthrough = p.parse_known_args(argv)
    out = Path(args.output_dir)
    rows = []
    for k in args.K:
        for seed in args.seeds:
            for name in args.only or VARIANTS:
                main, base_cfg, over = variants[name]
                run_name = f"{args.tag}-{name}-K{k}-s{seed}"
                cfg = write_config(base_cfg, seed, over, out / "cfgs" / f"{run_name}.yaml")
                t0 = time.time()
                status = main([*passthrough, "--config", str(cfg), "--K", str(k),
                               "--output-dir", str(out), "--run-name", run_name])
                rows.append(summarize(name, k, seed, out / run_name, time.time() - t0, status))
    header = (f"# A3 benchmark: hybrid vs true PC\n\nSeeds {args.seeds}, K {args.K}, shared flags: `{' '.join(passthrough)}`. "
              f"hybrid_smallB = hybrid with {SMALL_B}. Each variant otherwise keeps its own yaml.")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}_benchmark.json").write_text(json.dumps(rows, indent=2))
    (out / f"{args.tag}_benchmark.md").write_text(report(rows, header))
    print("\n" + report(rows, header))
    print(f"saved: {out / (args.tag + '_benchmark.md')}")
    return rows


def rebuild_from_json(path: Path) -> None:
    """Rewrite <name>.md next to <name>.json from saved rows; no training."""
    rows = json.loads(path.read_text())
    header = (f"# A3 benchmark: hybrid vs true PC\n\nSeeds {sorted({r['seed'] for r in rows})}, "
              f"K {sorted({r['K'] for r in rows})}. hybrid_smallB = hybrid with {SMALL_B}. "
              "Each variant otherwise keeps its own yaml. State the shared flags (epochs, eval batches, model) here.")
    out = path.with_suffix(".md")
    out.write_text(report(rows, header))
    print(out.read_text())
    print(f"saved: {out}")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--from-json" in argv:
        rebuild_from_json(Path(argv[argv.index("--from-json") + 1]))
        return 0

    from experiments.run_stage_a3 import DEFAULT_CONFIG as HYBRID_CFG
    from experiments.run_stage_a3 import main as hybrid_main
    from experiments.run_stage_a3_true_pc import DEFAULT_CONFIG as TRUE_CFG
    from experiments.run_stage_a3_true_pc import main as true_pc_main

    variants = {
        "hybrid": (hybrid_main, HYBRID_CFG, {}),
        "hybrid_smallB": (hybrid_main, HYBRID_CFG, SMALL_B),
        "true_pc": (true_pc_main, TRUE_CFG, {}),
    }
    rows = run_benchmark(argv, variants)
    return int(any(r["exit"] or r["params_unchanged"] is False for r in rows))


if __name__ == "__main__":
    sys.exit(main())