#!/usr/bin/env python3
"""Compare late-layer groups in the saved fixed-layer evaluations.

Is the late-layer advantage real, or is it the maximum of a noisy profile?

"The best layer is L34" is not evidence: with 36 layers swept, the argmax lands
somewhere by construction, and the winner is biased upward. Two questions that
are answerable instead, both resampled on the same 52 LOUGO@70 union groups so
every layer sees identical draws:

  1. **Block contrast.** Is the mean macro AUPR of the last k layers higher than
     the mean over the earlier layers? Paired per draw, so the shared fold noise
     cancels rather than inflating the interval.
  2. **Monotone trend.** Is macro AUPR associated with depth at all? Spearman
     rho between layer index and that draw's per-layer AUPR, which asks about
     the shape of the whole profile rather than one contrast.

Both are computed per bootstrap draw and reported as percentile intervals. A
contrast whose interval excludes zero is a claim about the representation; an
argmax is not.

Layers are not independent draws -- they are successive transformations of one
model on one dataset -- so these intervals describe uncertainty from the enzyme
sample, not from some population of layers.

    python code/ml/layer_depth_test.py --model esmc_600m --late 3 --n-boot 1000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from provenance import write_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "data/ml/results"
EVAL = REPO_ROOT / "data/ml/eval"
HEADLINE = "3c69acd2cc96"


def read_groups(enzyme_ids) -> np.ndarray:
    mapping = {}
    with (RESULTS / HEADLINE / "groups.tsv").open(encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            if line.strip():
                enzyme, group = line.rstrip("\n").split("\t")
                mapping[enzyme] = group
    return np.asarray([mapping[e] for e in enzyme_ids], dtype=object)


def macro_aupr(y: np.ndarray, s: np.ndarray) -> float:
    """Macro AUPR, dropping columns that are single-class in this draw."""
    vals = []
    for j in range(y.shape[1]):
        col = y[:, j]
        total = col.sum()
        if total == 0 or total == col.size:
            continue
        vals.append(average_precision_score(col, s[:, j]))
    return float(np.mean(vals)) if vals else np.nan


def draw_stats(seed: int, y, scores, group_index, late_idx, early_idx):
    """One group-bootstrap draw, evaluated identically for every layer."""
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, len(group_index), len(group_index))
    rows = np.concatenate([group_index[i] for i in picked])
    yb = y[rows]
    per_layer = np.array([macro_aupr(yb, s[rows]) for s in scores])
    if np.isnan(per_layer).any():
        return None
    depth = np.arange(len(per_layer), dtype=float)
    order_x = pd.Series(depth).rank().to_numpy()
    order_y = pd.Series(per_layer).rank().to_numpy()
    rho = float(np.corrcoef(order_x, order_y)[0, 1])
    return {
        "late_minus_early": float(per_layer[late_idx].mean()
                                  - per_layer[early_idx].mean()),
        "spearman_depth": rho,
        "late_mean": float(per_layer[late_idx].mean()),
        "early_mean": float(per_layer[early_idx].mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="esmc_600m")
    parser.add_argument("--late", type=int, default=3,
                        help="size of the late-layer block")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or EVAL / f"layer_depth_test_{args.model}.json"

    sweep = pd.read_csv(EVAL / f"layer_sweep_{args.model}.tsv", sep="\t")
    report: Dict[str, object] = {
        "model": args.model, "late_block": args.late, "n_boot": args.n_boot,
        "resampling_unit": "persisted union group (groups.tsv)",
        "note": ("layers are successive transformations of one model, not "
                 "independent samples; intervals reflect the enzyme sample"),
        "levels": {},
    }

    for level in sorted(set(sweep["level"])):
        sub = sweep[sweep["level"] == level].sort_values("layer")
        task = sub["task"].iloc[0]
        layers = sub["layer"].tolist()
        hashes = sub["hash"].tolist()

        ref = json.loads(
            (RESULTS / HEADLINE / f"metrics_{task}.json").read_text())
        node_names = ref["charter_report"]["endpoints"][level]["node_names"]

        scores: List[np.ndarray] = []
        y = None
        enzyme_ids = None
        for h in hashes:
            z = np.load(RESULTS / h / f"predictions_{task}.npz",
                        allow_pickle=True)
            names = [str(x) for x in z["node_names"]]
            cols = [names.index(n) for n in node_names]
            if y is None:
                y = np.asarray(z["y_true"], int)[:, cols]
                enzyme_ids = [str(x) for x in z["enzyme_ids"]]
            scores.append(np.asarray(z["y_score"], float)[:, cols])

        groups = read_groups(enzyme_ids)
        uniq = np.unique(groups)
        group_index = [np.flatnonzero(groups == g) for g in uniq]

        late_idx = np.arange(len(layers))[-args.late:]
        early_idx = np.arange(len(layers))[:-args.late]

        observed = np.array([macro_aupr(y, s) for s in scores])
        draws = Parallel(n_jobs=args.n_jobs)(
            delayed(draw_stats)(seed, y, scores, group_index, late_idx,
                                early_idx)
            for seed in range(args.n_boot)
        )
        draws = [d for d in draws if d is not None]

        entry: Dict[str, object] = {
            "task": task,
            "n_layers": len(layers),
            "late_layers": [int(layers[i]) for i in late_idx],
            "observed_late_mean": float(observed[late_idx].mean()),
            "observed_early_mean": float(observed[early_idx].mean()),
            "observed_late_minus_early": float(observed[late_idx].mean()
                                               - observed[early_idx].mean()),
            "n_draws_used": len(draws),
        }
        for key in ("late_minus_early", "spearman_depth"):
            vals = np.array([d[key] for d in draws])
            lo, hi = np.percentile(vals, [2.5, 97.5])
            entry[key] = {
                "point": float(np.mean(vals)),
                "lower": float(lo),
                "upper": float(hi),
                "excludes_zero": bool(lo > 0 or hi < 0),
                "fraction_at_or_below_zero": float(np.mean(vals <= 0)),
            }
        report["levels"][level] = entry

        d = entry["late_minus_early"]
        r = entry["spearman_depth"]
        star = "  <-- excludes 0" if d["excludes_zero"] else ""
        print(f"{level:11} late {entry['observed_late_mean']:.4f} vs early "
              f"{entry['observed_early_mean']:.4f} | delta "
              f"{d['point']:+.4f} [{d['lower']:+.4f}, {d['upper']:+.4f}]{star}")
        print(f"{'':11} spearman(depth, AUPR) {r['point']:+.3f} "
              f"[{r['lower']:+.3f}, {r['upper']:+.3f}]"
              f"{'  <-- excludes 0' if r['excludes_zero'] else ''}")

    write_json(report, out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
