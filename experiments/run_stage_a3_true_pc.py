"""Run Stage A3 with true local-state predictive coding (FabricPC, one node per frozen block).
    python experiments/run_stage_a3_true_pc.py --K 8 --epochs 1 --eval-batches 2 --model gpt2
    python experiments/run_stage_a3_true_pc.py --K 6 8 --eta-z 0.05 0.1     # --K runs one experiment per value
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_stage_a3 import main as run_stage_a3_main  # noqa: E402
from stages.stage_A.a3.a3_true_pc import A3TruePCConfig, A3TruePCModel  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage_A" / "a3_true_pc.yaml"


def main(argv: Sequence[str] | None = None) -> int:
    return run_stage_a3_main(
        argv,
        config_cls=A3TruePCConfig,
        objective_section="a3_hybrid",
        model_cls=A3TruePCModel,
        default_config=DEFAULT_CONFIG,
        tag="a3truepc",
        stage="A3-true-pc",
    )


if __name__ == "__main__":
    sys.exit(main())