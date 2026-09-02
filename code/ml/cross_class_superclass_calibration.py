#!/usr/bin/env python3
"""Strictly nested, decision-matched superclass calibration experiment.

This experiment asks the question used by the assay portfolio: can scores from
different acceptor-superclass heads be compared when choosing the top labels
for one enzyme and when ranking enzymes by their maximum superclass score?

The fixed layer-33 LR artifact supplies only the outer-test predictions.  For
each outer LOUGO@70 fold, calibration-training scores are regenerated with a
five-fold stratified-group split *inside the outer training population*.  The
outer test group therefore enters neither the base fits that create calibration
scores nor the calibration-map fit.  Only superclass nodes with at least three
positive groups are included: after any outer group is removed, at least two
positive groups remain and honest inner out-of-group positive scores are still
possible.

The comparison is diagnostic and cannot alter the frozen candidate panel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from calibration import SmoothedPlattCalibrator, probability_to_logit  # noqa: E402
from data import sha256_file  # noqa: E402
from features import EmbeddingCache  # noqa: E402
from metrics import make_group_bootstrap_draws  # noqa: E402
from models import build_model  # noqa: E402
from provenance import git_sha, library_versions  # noqa: E402
from splitters import FoldSet, check_fold_integrity  # noqa: E402


ROOT = ML_DIR.parents[1]
DEFAULT_RUN = ROOT / "data/ml/results/42b4df69afe1"
DEFAULT_CALIBRATORS = (
    ROOT / "data/ml/eval/platt_calibration_correction/42b4df69afe1"
)
DEFAULT_OUTPUT = (
    ROOT / "data/ml/eval/cross_class_superclass_nested_l33/42b4df69afe1"
)
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--calibrators", type=Path, default=DEFAULT_CALIBRATORS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--min-positive-groups", type=int, default=3)
    parser.add_argument("--min-negative-groups", type=int, default=2)
    parser.add_argument("--partial-pool-lambda", type=float, default=1.0)
    parser.add_argument(
        "--partial-pool-lambda-sensitivity",
        type=float,
        nargs="+",
        default=(0.1, 1.0, 10.0),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=8)
    return parser.parse_args()


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def platt_targets(y: np.ndarray) -> np.ndarray:
    """Return Platt-smoothed targets independently for every label."""
    y = np.asarray(y, dtype=int)
    positives = y.sum(axis=0).astype(float)
    negatives = y.shape[0] - positives
    positive_target = (positives + 1.0) / (positives + 2.0)
    negative_target = 1.0 / (negatives + 2.0)
    return np.where(y == 1, positive_target, negative_target)


@dataclass
class SharedSlopeMap:
    """Positive shared slope with optional ridge-shrunk label intercepts."""

    intercept: float
    slope: float
    label_intercepts: np.ndarray
    penalty: float
    converged: bool
    iterations: int

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        return sigmoid(
            self.intercept
            + self.slope * scores
            + self.label_intercepts.reshape(1, -1)
        )


def fit_shared_slope_map(
    scores: np.ndarray,
    y: np.ndarray,
    *,
    label_intercept_penalty: float | None,
) -> SharedSlopeMap:
    """Fit a positive shared score slope and shrunk label intercept effects.

    A ``None`` penalty fixes every label effect at zero, giving one common
    monotone sigmoid that cannot change cross-label ordering. A finite positive
    penalty estimates label intercept deviations while retaining one shared,
    positive score slope. The objective uses label-wise Platt-smoothed targets.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    if scores.shape != y.shape or scores.ndim != 2:
        raise ValueError("scores and y must be same-shaped two-dimensional arrays")
    if np.any(~np.isfinite(scores)):
        raise ValueError("calibration scores must be finite")
    if label_intercept_penalty is not None and label_intercept_penalty <= 0:
        raise ValueError("label_intercept_penalty must be positive or None")

    targets = platt_targets(y)
    n_labels = y.shape[1]
    n_effects = 0 if label_intercept_penalty is None else n_labels
    prevalence = np.clip(targets.mean(), 1e-6, 1.0 - 1e-6)
    initial = np.zeros(2 + n_effects, dtype=float)
    initial[0] = math.log(prevalence / (1.0 - prevalence))
    initial[1] = 0.0  # log slope; slope starts at one and remains positive

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        intercept = params[0]
        slope = math.exp(float(np.clip(params[1], -20.0, 20.0)))
        effects = params[2:] if n_effects else np.zeros(n_labels, dtype=float)
        logits = intercept + slope * scores + effects.reshape(1, -1)
        probabilities = sigmoid(logits)
        loss = float(
            -np.sum(
                targets * np.log(np.clip(probabilities, EPS, 1.0))
                + (1.0 - targets)
                * np.log(np.clip(1.0 - probabilities, EPS, 1.0))
            )
        )
        residual = probabilities - targets
        gradient = np.empty_like(params)
        gradient[0] = residual.sum()
        gradient[1] = np.sum(residual * scores) * slope
        if n_effects:
            penalty = float(label_intercept_penalty)
            loss += 0.5 * penalty * float(effects @ effects)
            gradient[2:] = residual.sum(axis=0) + penalty * effects
        return loss, gradient

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not np.all(np.isfinite(result.x)):
        raise RuntimeError("shared-slope calibration returned non-finite parameters")
    return SharedSlopeMap(
        intercept=float(result.x[0]),
        slope=math.exp(float(np.clip(result.x[1], -20.0, 20.0))),
        label_intercepts=(
            np.asarray(result.x[2:], dtype=float)
            if n_effects
            else np.zeros(n_labels, dtype=float)
        ),
        penalty=(float(label_intercept_penalty) if n_effects else math.inf),
        converged=bool(result.success),
        iterations=int(result.nit),
    )


def eligible_superclass_columns(
    y: np.ndarray,
    node_names: Sequence[str],
    groups: Sequence[str],
    *,
    min_positive_groups: int,
    min_negative_groups: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Select superclass nodes estimable by the nested grouped design."""
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    rows: list[dict[str, Any]] = []
    kept: list[int] = []
    for column, node in enumerate(node_names):
        if not str(node).startswith("superclass::"):
            continue
        positive = y[:, column] == 1
        positive_groups = int(np.unique(groups[positive]).size)
        negative_groups = int(np.unique(groups[~positive]).size)
        keep = (
            positive_groups >= min_positive_groups
            and negative_groups >= min_negative_groups
        )
        if keep:
            kept.append(column)
        rows.append(
            {
                "node": str(node),
                "positives": int(positive.sum()),
                "positive_groups": positive_groups,
                "negative_groups": negative_groups,
                "included": keep,
                "reason": (
                    "nested_group_support"
                    if keep
                    else ";".join(
                        reason
                        for condition, reason in (
                            (
                                positive_groups < min_positive_groups,
                                f"positive_groups<{min_positive_groups}",
                            ),
                            (
                                negative_groups < min_negative_groups,
                                f"negative_groups<{min_negative_groups}",
                            ),
                        )
                        if condition
                    )
                ),
            }
        )
    if not kept:
        raise ValueError("nested support rule removed every superclass")
    return np.asarray(kept, dtype=int), rows


def inner_group_oof_scores(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    outer_train: np.ndarray,
    *,
    pipeline: Any,
    inner_splits: int,
) -> np.ndarray:
    """Generate one label's group-OOF decisions inside an outer train block."""
    local_y = np.asarray(y[outer_train], dtype=int)
    local_groups = np.asarray(groups[outer_train])
    splitter = StratifiedGroupKFold(n_splits=inner_splits, shuffle=False)
    scores = np.full(outer_train.size, np.nan, dtype=float)
    coverage = np.zeros(outer_train.size, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        inner = list(
            splitter.split(
                np.zeros((outer_train.size, 1)), local_y, local_groups
            )
        )
    check_fold_integrity(inner, local_groups)
    for inner_train, inner_test in inner:
        if np.unique(local_y[inner_train]).size != 2:
            raise ValueError(
                "nested support failure: an inner base fit is single-class"
            )
        estimator = clone(pipeline)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(X[outer_train[inner_train]], local_y[inner_train])
        scores[inner_test] = estimator.decision_function(
            X[outer_train[inner_test]]
        )
        coverage[inner_test] += 1
    if np.any(coverage != 1) or np.any(~np.isfinite(scores)):
        raise RuntimeError("inner grouped OOF scores do not cover each row once")
    return scores


def independent_platt(
    train_scores: np.ndarray,
    train_y: np.ndarray,
    test_scores: np.ndarray,
    node_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    transformed = np.empty_like(test_scores, dtype=float)
    slopes = np.empty(train_y.shape[1], dtype=float)
    for column, node in enumerate(node_names):
        calibrator = SmoothedPlattCalibrator(str(node)).fit(
            train_scores[:, column], train_y[:, column]
        )
        transformed[:, column] = calibrator.transform(test_scores[:, column])
        slopes[column] = calibrator.coef
    return transformed, slopes


def cross_fitted_independent_platt(
    scores: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    node_names: Sequence[str],
    *,
    n_splits: int,
) -> np.ndarray:
    """Create group-cross-fitted per-label Platt scores for a second stage.

    The second-stage shared map must not be trained on values produced by a
    first-stage calibrator that saw the same row. Each label is therefore
    Platt-scaled in its own stratified grouped split. These predictions are
    used only to fit the pooled second stage; the outer-test first stage is
    still fitted on all calibration rows in :func:`independent_platt`.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    if scores.shape != y.shape or scores.ndim != 2:
        raise ValueError("scores and y must be same-shaped two-dimensional arrays")
    if scores.shape[0] != groups.size:
        raise ValueError("scores and groups have different row counts")

    transformed = np.full_like(scores, np.nan, dtype=float)
    for column, node in enumerate(node_names):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            splits = list(
                splitter.split(
                    np.zeros((scores.shape[0], 1)), y[:, column], groups
                )
            )
        check_fold_integrity(splits, groups)
        coverage = np.zeros(scores.shape[0], dtype=int)
        for train, test in splits:
            calibrator = SmoothedPlattCalibrator(str(node)).fit(
                scores[train, column], y[train, column]
            )
            transformed[test, column] = calibrator.transform(
                scores[test, column]
            )
            coverage[test] += 1
        if np.any(coverage != 1):
            raise RuntimeError(
                f"cross-fitted Platt rows are not exactly-once for {node}"
            )
    if np.any(~np.isfinite(transformed)):
        raise RuntimeError("cross-fitted Platt scores contain non-finite values")
    return transformed


def expected_calibration_error(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    result = 0.0
    for index in range(10):
        member = (p >= bins[index]) & (
            p <= bins[index + 1] if index == 9 else p < bins[index + 1]
        )
        if member.any():
            result += float(member.mean()) * abs(
                float(y[member].mean()) - float(p[member].mean())
            )
    return result


def decision_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Metrics for cells, within-enzyme panels, and max-score triage."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("truth and score matrices differ")
    p_clip = np.clip(p, EPS, 1.0 - EPS)
    evaluable = y.sum(axis=1) > 0
    local_y = y[evaluable]
    local_p = p[evaluable]
    order = np.argsort(-local_p, axis=1, kind="stable")
    top1 = order[:, :1]
    top3 = order[:, : min(3, y.shape[1])]
    top1_hits = np.take_along_axis(local_y, top1, axis=1)[:, 0]
    top3_hits = np.take_along_axis(local_y, top3, axis=1)
    top_scores = np.take_along_axis(local_p, top1, axis=1)[:, 0]
    top_scores_clip = np.clip(top_scores, EPS, 1.0 - EPS)
    top_label_conditioned_gap = 0.0
    for label in np.unique(top1[:, 0]):
        selected_label = top1[:, 0] == label
        top_label_conditioned_gap += float(selected_label.mean()) * abs(
            float(top1_hits[selected_label].mean())
            - float(top_scores[selected_label].mean())
        )
    n_select = max(1, int(math.ceil(0.10 * evaluable.sum())))
    selected = np.argsort(-top_scores, kind="stable")[:n_select]
    if top1_hits.sum() == 0:
        max_score_ap = 0.0
    elif top1_hits.sum() == top1_hits.size:
        max_score_ap = 1.0
    else:
        max_score_ap = float(average_precision_score(top1_hits, top_scores))
    return {
        "pooled_brier": float(np.mean((p - y) ** 2)),
        "macro_brier": float(np.mean(np.mean((p - y) ** 2, axis=0))),
        "pooled_log_loss": float(
            -np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip))
        ),
        "hit_rate_at_1": float(top1_hits.mean()),
        "hit_rate_at_3": float((top3_hits.sum(axis=1) > 0).mean()),
        "precision_at_3": float(top3_hits.mean()),
        "top_score_brier": float(np.mean((top_scores - top1_hits) ** 2)),
        "top_score_log_loss": float(
            -np.mean(
                top1_hits * np.log(top_scores_clip)
                + (1 - top1_hits) * np.log(1 - top_scores_clip)
            )
        ),
        "top_score_ece": expected_calibration_error(top1_hits, top_scores),
        "top_label_conditioned_calibration_gap": top_label_conditioned_gap,
        "max_score_correctness_ap": max_score_ap,
        "top_decile_selected_pair_precision": float(top1_hits[selected].mean()),
        "n_evaluable_rows": int(evaluable.sum()),
        "n_top_decile_rows": int(n_select),
    }


def group_bootstrap_metrics(
    y: np.ndarray,
    methods: Mapping[str, np.ndarray],
    groups: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    reference_method: str = "direct_score",
) -> tuple[dict[str, Any], dict[str, Any]]:
    draws = make_group_bootstrap_draws(
        groups, n_boot=n_boot, random_state=seed, paired=True
    )
    rows_by_group = [
        np.flatnonzero(draws.group_index == index)
        for index in range(draws.unique_groups.size)
    ]
    point = {name: decision_metrics(y, values) for name, values in methods.items()}
    metric_names = [
        name for name, value in point[reference_method].items() if isinstance(value, float)
    ]
    samples = {
        method: {metric: np.empty(n_boot, dtype=float) for metric in metric_names}
        for method in methods
    }
    for draw_index, sampled_groups in enumerate(draws.sampled_group_indices):
        rows = np.concatenate([rows_by_group[index] for index in sampled_groups])
        for method, values in methods.items():
            local = decision_metrics(y[rows], values[rows])
            for metric in metric_names:
                samples[method][metric][draw_index] = local[metric]

    report: dict[str, Any] = {}
    for method, metrics in point.items():
        intervals = {}
        differences = {}
        for metric in metric_names:
            values = samples[method][metric]
            intervals[metric] = [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ]
            if method != reference_method:
                delta = values - samples[reference_method][metric]
                differences[metric] = {
                    "point": float(metrics[metric] - point[reference_method][metric]),
                    "interval": [
                        float(np.quantile(delta, 0.025)),
                        float(np.quantile(delta, 0.975)),
                    ],
                }
        report[method] = {
            "metrics": metrics,
            "group_bootstrap_95_interval": intervals,
            f"paired_difference_vs_{reference_method}": differences,
        }
    return report, draws.provenance


def top_label_agreement(reference: np.ndarray, candidate: np.ndarray) -> float:
    return float(np.mean(np.argmax(reference, axis=1) == np.argmax(candidate, axis=1)))


def top3_jaccard(reference: np.ndarray, candidate: np.ndarray) -> float:
    k = min(3, reference.shape[1])
    ref = np.argsort(-reference, axis=1, kind="stable")[:, :k]
    cand = np.argsort(-candidate, axis=1, kind="stable")[:, :k]
    values = []
    for left, right in zip(ref, cand):
        a, b = set(left.tolist()), set(right.tolist())
        values.append(len(a & b) / len(a | b))
    return float(np.mean(values))


def label_diagnostic_rows(
    y: np.ndarray,
    methods: Mapping[str, np.ndarray],
    node_names: Sequence[str],
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    """Expose label-level loss and predicted-top-label reliability."""
    rows: list[dict[str, Any]] = []
    for method, scores in methods.items():
        top = np.argmax(scores, axis=1)
        for column, node in enumerate(node_names):
            truth = y[:, column]
            probability = np.clip(scores[:, column], EPS, 1.0 - EPS)
            selected = top == column
            rows.append(
                {
                    "method": method,
                    "node": node,
                    "n_recorded_positives": int(truth.sum()),
                    "n_positive_groups": int(np.unique(groups[truth == 1]).size),
                    "prevalence": float(truth.mean()),
                    "brier": float(np.mean((probability - truth) ** 2)),
                    "log_loss": float(
                        -np.mean(
                            truth * np.log(probability)
                            + (1 - truth) * np.log(1 - probability)
                        )
                    ),
                    "n_top_label_calls": int(selected.sum()),
                    "n_top_label_call_groups": int(
                        np.unique(groups[selected]).size if selected.any() else 0
                    ),
                    "top_label_recorded_hit_rate": (
                        float(truth[selected].mean()) if selected.any() else ""
                    ),
                    "top_label_mean_score": (
                        float(scores[selected, column].mean()) if selected.any() else ""
                    ),
                }
            )
    return rows


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    columns = list(rows[0])
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(column, "")) for column in columns) + "\n")


def main() -> int:
    args = parse_args()
    if args.inner_splits < 2:
        raise ValueError("--inner-splits must be at least two")
    run = args.run.resolve()
    output = args.output_dir.resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    fixed_params = config["model"]["params"]
    if int(fixed_params["layer__layer"]) != 33 or not np.isclose(
        float(fixed_params["clf__C"]), 0.1
    ):
        raise ValueError("experiment requires the fixed L33/C=0.1 LR artifact")

    folds = FoldSet.from_json(run / "folds.json")
    with np.load(run / "predictions_acceptor.npz", allow_pickle=True) as payload:
        enzyme_ids = np.asarray(payload["enzyme_ids"], dtype=object)
        all_nodes = [str(value) for value in payload["node_names"]]
        all_y = np.asarray(payload["y_true"], dtype=int)
        outer_probability = np.asarray(payload["y_score"], dtype=float)
    columns, support_rows = eligible_superclass_columns(
        all_y,
        all_nodes,
        folds.groups,
        min_positive_groups=args.min_positive_groups,
        min_negative_groups=args.min_negative_groups,
    )
    nodes = [all_nodes[index] for index in columns]
    y = all_y[:, columns]
    direct_probability = outer_probability[:, columns]
    outer_decision = probability_to_logit(direct_probability)

    cache_path = ROOT / config["features"]["cache"]
    cache = EmbeddingCache.load(cache_path)
    layer = int(fixed_params["layer__layer"])
    cached = cache.matrix_for([str(value) for value in enzyme_ids])
    X = np.ascontiguousarray(cached[:, layer, :])
    spec = build_model("logistic")
    spec.pipeline.set_params(**fixed_params)
    pipeline = spec.pipeline

    methods: dict[str, np.ndarray] = {
        "direct_score": direct_probability.copy(),
        "cross_fitted_prevalence": np.full_like(y, np.nan, dtype=float),
        "shared_sigmoid": np.full_like(y, np.nan, dtype=float),
        "independent_platt": np.full_like(y, np.nan, dtype=float),
        "independent_platt_then_shared_sigmoid": np.full_like(
            y, np.nan, dtype=float
        ),
    }
    sensitivity_lambdas = sorted(
        set(
            [float(args.partial_pool_lambda)]
            + [float(value) for value in args.partial_pool_lambda_sensitivity]
        )
    )
    for penalty in sensitivity_lambdas:
        methods[f"partial_pool_intercepts_lambda_{penalty:g}"] = np.full_like(
            y, np.nan, dtype=float
        )
    diagnostics: list[dict[str, Any]] = []

    for outer_index, (outer_train, outer_test) in enumerate(folds):
        jobs = Parallel(n_jobs=args.n_jobs, verbose=0)(
            delayed(inner_group_oof_scores)(
                X,
                y[:, local_column],
                folds.groups,
                outer_train,
                pipeline=pipeline,
                inner_splits=args.inner_splits,
            )
            for local_column in range(y.shape[1])
        )
        calibration_scores = np.column_stack(jobs)
        calibration_y = y[outer_train]
        test_scores = outer_decision[outer_test]

        methods["cross_fitted_prevalence"][outer_test] = (
            calibration_y.sum(axis=0) + 1.0
        ) / (calibration_y.shape[0] + 2.0)
        shared = fit_shared_slope_map(
            calibration_scores,
            calibration_y,
            label_intercept_penalty=None,
        )
        methods["shared_sigmoid"][outer_test] = shared.transform(test_scores)
        independent, slopes = independent_platt(
            calibration_scores, calibration_y, test_scores, nodes
        )
        methods["independent_platt"][outer_test] = independent
        cross_fitted_independent = cross_fitted_independent_platt(
            calibration_scores,
            calibration_y,
            np.asarray(folds.groups)[outer_train],
            nodes,
            n_splits=args.inner_splits,
        )
        second_stage = fit_shared_slope_map(
            probability_to_logit(cross_fitted_independent),
            calibration_y,
            label_intercept_penalty=None,
        )
        methods["independent_platt_then_shared_sigmoid"][outer_test] = (
            second_stage.transform(probability_to_logit(independent))
        )
        diagnostic: dict[str, Any] = {
            "outer_fold": outer_index,
            "outer_test_groups": sorted(
                set(str(value) for value in folds.groups[outer_test])
            ),
            "n_outer_train": int(outer_train.size),
            "n_outer_test": int(outer_test.size),
            "shared_slope": shared.slope,
            "shared_converged": shared.converged,
            "independent_nonpositive_slopes": int((slopes <= 0).sum()),
            "platt_then_shared_intercept": second_stage.intercept,
            "platt_then_shared_slope": second_stage.slope,
            "platt_then_shared_converged": second_stage.converged,
        }
        for penalty in sensitivity_lambdas:
            name = f"partial_pool_intercepts_lambda_{penalty:g}"
            fitted = fit_shared_slope_map(
                calibration_scores,
                calibration_y,
                label_intercept_penalty=penalty,
            )
            methods[name][outer_test] = fitted.transform(test_scores)
            diagnostic[f"{name}_slope"] = fitted.slope
            diagnostic[f"{name}_converged"] = fitted.converged
        diagnostics.append(diagnostic)

    missing = {
        name: int(np.count_nonzero(~np.isfinite(values)))
        for name, values in methods.items()
    }
    if any(missing.values()):
        raise RuntimeError(f"nested experiment left missing predictions: {missing}")

    comparison, bootstrap = group_bootstrap_metrics(
        y,
        methods,
        folds.groups,
        n_boot=args.bootstrap_replicates,
        seed=args.bootstrap_seed,
    )
    two_stage_name = "independent_platt_then_shared_sigmoid"
    two_stage_comparison, two_stage_bootstrap = group_bootstrap_metrics(
        y,
        {
            "independent_platt": methods["independent_platt"],
            two_stage_name: methods[two_stage_name],
        },
        folds.groups,
        n_boot=args.bootstrap_replicates,
        seed=args.bootstrap_seed,
        reference_method="independent_platt",
    )
    if two_stage_bootstrap != bootstrap:
        raise RuntimeError("paired bootstrap provenance changed between comparisons")
    for name, values in methods.items():
        comparison[name]["top_label_agreement_with_direct"] = top_label_agreement(
            methods["direct_score"], values
        )
        comparison[name]["mean_top3_jaccard_with_direct"] = top3_jaccard(
            methods["direct_score"], values
        )

    full_oof_shared_map = fit_shared_slope_map(
        outer_decision, y, label_intercept_penalty=None
    )

    calibrator_manifest = args.calibrators / "calibrators_acceptor.json"
    report = {
        "status": "completed_diagnostic_not_panel_reselection",
        "question": (
            "Are fixed-L33 acceptor-superclass outputs useful on a shared scale "
            "for within-enzyme top-k panels and max-score candidate triage?"
        ),
        "estimand": "P(recorded active); unrecorded is not established inactive",
        "source": {
            "fixed_oof_run": str(run.relative_to(ROOT)),
            "fixed_oof_predictions_sha256": sha256_file(
                run / "predictions_acceptor.npz"
            ),
            "fixed_oof_manifest_sha256": sha256_file(run / "manifest.json"),
            "calibrator_sidecar": str(calibrator_manifest.relative_to(ROOT)),
            "calibrator_sidecar_sha256": sha256_file(calibrator_manifest),
            "embedding_cache": str(cache_path.relative_to(ROOT)),
            "embedding_cache_sha256": sha256_file(cache_path),
            "model": {"layer": layer, "C": float(fixed_params["clf__C"])},
        },
        "design": {
            "outer_split": "persisted 52-group LOUGO@70",
            "outer_fold_hash": folds.hash(),
            "inner_split": (
                f"{args.inner_splits}-fold label-stratified grouped OOF rebuilt "
                "inside each outer training population"
            ),
            "outer_test_isolation": (
                "outer test rows/groups enter neither inner base fits nor "
                "calibration-map fitting"
            ),
            "endpoint": "acceptor superclass only",
            "minimum_positive_groups": args.min_positive_groups,
            "minimum_negative_groups": args.min_negative_groups,
            "n_superclasses": len(nodes),
            "nodes": nodes,
            "partial_pool_primary_penalty": float(args.partial_pool_lambda),
            "partial_pool_penalty_sensitivity": sensitivity_lambdas,
            "partial_pool_parameterization": (
                "positive shared decision-score slope plus ridge-shrunk "
                "label intercept deviations; Platt-smoothed label targets"
            ),
            "two_stage_parameterization": (
                "group-cross-fitted per-label conventional Platt probabilities, "
                "converted to logits, followed by one pooled positive-slope "
                "sigmoid; the outer test group enters neither stage"
            ),
            "selection_policy": (
                "no method is promoted from this post-selection diagnostic and "
                "the frozen candidate panel is unchanged"
            ),
        },
        "full_oof_shared_map_for_new_candidates": {
            "status": "available_but_not_automatically_adopted",
            "intercept": full_oof_shared_map.intercept,
            "slope": full_oof_shared_map.slope,
            "converged": full_oof_shared_map.converged,
            "score_input": "fixed-L33 LR decision score",
            "scope": "same scalar map for every included superclass",
            "rank_effect": (
                "strictly preserves both within-label and cross-label ordering"
            ),
        },
        "bootstrap": {
            "n_replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
            **bootstrap,
        },
        "comparison": comparison,
        "two_stage_comparison_vs_independent_platt": two_stage_comparison[
            two_stage_name
        ]["paired_difference_vs_independent_platt"],
        "fold_diagnostics": {
            "n_outer_folds": len(diagnostics),
            "all_shared_maps_converged": all(
                row["shared_converged"] for row in diagnostics
            ),
            "all_platt_then_shared_maps_converged": all(
                row["platt_then_shared_converged"] for row in diagnostics
            ),
            "independent_nonpositive_fold_node_slopes": int(
                sum(row["independent_nonpositive_slopes"] for row in diagnostics)
            ),
            "independent_total_fold_node_slopes": int(len(diagnostics) * len(nodes)),
            "rows": diagnostics,
        },
        "interpretation_boundary": (
            "Decision-matched held-out performance can support an ordinal "
            "hypothesis panel. It cannot identify biochemical-activity "
            "probabilities under class-dependent incomplete reporting."
        ),
        "git_sha": git_sha(),
        "libraries": library_versions(),
        "script_sha256": sha256_file(Path(__file__)),
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "cross_class_superclass_calibration.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_tsv(output / "superclass_support.tsv", support_rows)
    write_tsv(
        output / "label_diagnostics.tsv",
        label_diagnostic_rows(y, methods, nodes, np.asarray(folds.groups)),
    )
    summary_rows = []
    for method, payload in comparison.items():
        metrics = payload["metrics"]
        summary_rows.append(
            {
                "method": method,
                "pooled_brier": metrics["pooled_brier"],
                "pooled_log_loss": metrics["pooled_log_loss"],
                "hit_rate_at_1": metrics["hit_rate_at_1"],
                "hit_rate_at_3": metrics["hit_rate_at_3"],
                "precision_at_3": metrics["precision_at_3"],
                "top_score_brier": metrics["top_score_brier"],
                "top_label_conditioned_calibration_gap": metrics[
                    "top_label_conditioned_calibration_gap"
                ],
                "max_score_correctness_ap": metrics[
                    "max_score_correctness_ap"
                ],
                "top_decile_selected_pair_precision": metrics[
                    "top_decile_selected_pair_precision"
                ],
                "top_label_agreement_with_direct": payload[
                    "top_label_agreement_with_direct"
                ],
                "mean_top3_jaccard_with_direct": payload[
                    "mean_top3_jaccard_with_direct"
                ],
            }
        )
    write_tsv(output / "method_summary.tsv", summary_rows)
    np.savez_compressed(
        output / "cross_class_superclass_predictions.npz",
        enzyme_ids=enzyme_ids,
        node_names=np.asarray(nodes, dtype=object),
        y_true=y,
        groups=np.asarray(folds.groups, dtype=object),
        **{f"score__{name}": values for name, values in methods.items()},
    )
    digest = hashlib.sha256(
        (output / "cross_class_superclass_calibration.json").read_bytes()
    ).hexdigest()
    print(json.dumps({"output": str(output), "report_sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
