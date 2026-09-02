#!/usr/bin/env python3
"""Cross-fit a partially pooled calibration map across acceptor labels.

The model has a shared score slope plus ridge-shrunk label-specific intercept
and slope deviations.  It is an exploratory comparator to independent Platt
maps, not a deployment promotion.  Every held-out LOUGO@70 group is transformed
by a map fit without that group.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
from calibration import calibrate_cross_fitted, expected_calibration_error  # noqa: E402

ROOT = ML_DIR.parents[1]
# Historical directory name retained as an immutable source-artifact locator.
RUN = ROOT / "data/ml/eval/bounded_global_lr/56f957c2c612"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=RUN / "predictions_acceptor.npz")
    p.add_argument("--folds", type=Path, default=RUN / "folds.json")
    p.add_argument("--C", type=float, default=1.0, help="Fixed ridge inverse penalty; no outcome-based selection.")
    p.add_argument("--output", type=Path, default=RUN / "hierarchical_calibration_acceptor.npz")
    p.add_argument("--report", type=Path, default=RUN / "hierarchical_calibration_acceptor.json")
    return p.parse_args()


def fold_indices(groups: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    values = np.asarray(groups, dtype=object)
    result = []
    for group in dict.fromkeys(groups):
        test = np.flatnonzero(values == group)
        train = np.flatnonzero(values != group)
        result.append((train, test))
    return result


def design(scores: np.ndarray) -> np.ndarray:
    """Cell-level shared + label-deviation design for an n by m matrix."""
    scores = np.asarray(scores, dtype=float)
    n, m = scores.shape
    flat = scores.reshape(-1)
    labels = np.tile(np.arange(m), n)
    X = np.zeros((n * m, 1 + 2 * m), dtype=np.float32)
    cells = np.arange(n * m)
    X[:, 0] = flat
    X[cells, 1 + labels] = 1.0
    X[cells, 1 + m + labels] = flat
    return X


def fit_map(scores: np.ndarray, truth: np.ndarray, C: float) -> LogisticRegression:
    model = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=2000)
    model.fit(design(scores), truth.reshape(-1))
    return model


def transform(model: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    return model.predict_proba(design(scores))[:, 1].reshape(scores.shape)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(p)
    return {
        "pooled_brier": float(np.mean((p[finite] - y[finite]) ** 2)),
        "pooled_log_loss": float(log_loss(y[finite], np.clip(p[finite], 1e-9, 1 - 1e-9))),
        "pooled_ece": float(expected_calibration_error(y, p)["ece"]),
        "macro_brier": float(np.mean([brier_score_loss(y[:, j], p[:, j]) for j in range(y.shape[1])])),
    }


def main() -> int:
    args = parse_args()
    z = np.load(args.predictions, allow_pickle=True)
    enzyme_ids = z["enzyme_ids"]
    nodes = z["node_names"]
    y = z["y_true"].astype(int)
    scores = z["y_score"].astype(float)
    groups = json.loads(args.folds.read_text(encoding="utf-8"))["groups"]
    if len(groups) != len(enzyme_ids):
        raise ValueError("Fold group vector does not match prediction rows")
    folds = fold_indices(groups)
    hierarchical = np.full_like(scores, np.nan)
    fold_slopes = []
    for fold, (train, test) in enumerate(folds):
        model = fit_map(scores[train], y[train], args.C)
        hierarchical[test] = transform(model, scores[test])
        m = scores.shape[1]
        slopes = model.coef_[0, 0] + model.coef_[0, 1 + m : 1 + 2 * m]
        fold_slopes.append(slopes)
    independent = calibrate_cross_fitted(y, scores, [str(x) for x in nodes], folds).Y_calibrated
    prevalence = y.mean(axis=0)
    baseline = np.broadcast_to(prevalence, y.shape)
    report = {
        "status": "exploratory_not_deployment",
        "method": "ridge_partially_pooled_label_intercept_and_slope_platt",
        "C_fixed_without_result_selection": args.C,
        "folds": len(folds),
        "estimand": "P(reported active); untested is not inactive",
        "raw": metrics(y, scores),
        "prevalence_baseline": metrics(y, baseline),
        "independent_cross_fitted_platt": metrics(y, independent),
        "hierarchical_cross_fitted": metrics(y, hierarchical),
        "hierarchical_nonpositive_fold_node_slopes": int((np.asarray(fold_slopes) <= 0).sum()),
        "hierarchical_total_fold_node_slopes": int(np.asarray(fold_slopes).size),
        "interpretation_rule": "Cross-class calibration is supported only if held-out Brier/log-loss improve over both raw scores and the prevalence baseline without widespread nonpositive slopes.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, enzyme_ids=enzyme_ids, node_names=nodes, y_true=y,
                        y_direct=scores, y_independent_platt=independent,
                        y_hierarchical=hierarchical, groups=np.asarray(groups, dtype=object))
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
