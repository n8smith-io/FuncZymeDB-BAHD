#!/usr/bin/env python3
"""Create paired uncertainty reports for completed structure comparisons."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code/ml"))

from provenance import config_hash, write_json  # noqa: E402
from run import load_config  # noqa: E402
from structure_matrix import (  # noqa: E402
    ACTIVE_LINEAR_CONFIGS,
    ACTIVE_LINEAR_CONTRASTS,
)


def result_dir(config_path: Path, results_root: Path) -> Path:
    return results_root / config_hash(load_config(config_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "data/ml/results")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--bootstrap-jobs", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/ml/eval")
    args = parser.parse_args()

    configs = ACTIVE_LINEAR_CONFIGS
    dirs = {name: result_dir(path, args.results_root) for name, path in configs.items()}
    contrasts = ACTIVE_LINEAR_CONTRASTS

    outputs = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for contrast, arm_a, arm_b in contrasts:
        for task in ("donor", "acceptor"):
            a_prediction = dirs[arm_a] / f"predictions_{task}.npz"
            b_prediction = dirs[arm_b] / f"predictions_{task}.npz"
            groups = dirs[arm_a] / "groups.tsv"
            missing = [p for p in (a_prediction, b_prediction, groups) if not p.is_file()]
            if missing:
                raise SystemExit(
                    f"{contrast}/{task}: incomplete prerequisite(s): "
                    + ", ".join(str(p) for p in missing)
                )
            output = args.out_dir / f"paired_{contrast}_{task}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "code/ml/paired_bootstrap.py"),
                    "--run-dir",
                    str(dirs[arm_a]),
                    "--baseline",
                    str(b_prediction),
                    "--task",
                    task,
                    "--n-boot",
                    str(args.n_boot),
                    "--bootstrap-jobs",
                    str(args.bootstrap_jobs),
                    "--baseline-score-field",
                    "auto",
                    "--out",
                    str(output),
                ],
                cwd=REPO_ROOT,
                check=True,
            )
            outputs.append(str(output.relative_to(REPO_ROOT)))

    write_json(
        {
            "n_boot": args.n_boot,
            "bootstrap_jobs": args.bootstrap_jobs,
            "score_field": "y_score (direct out-of-fold) for every arm",
            "result_dirs": {
                name: str(path.relative_to(REPO_ROOT)) for name, path in dirs.items()
            },
            "contrasts": [contrast[0] for contrast in contrasts],
            "outputs": outputs,
        },
        args.out_dir / "structure_comparison_index.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
