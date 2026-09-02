#!/usr/bin/env python3
"""
calibration.py

Per-node probability calibration, reliability, and hierarchy diagnostics.

Calibration is a reviewer-requested analysis, not a cosmetic write-up step.
It tests whether a node-specific score can support reliability or threshold
language and supplies a monotone score for ranking enzymes when one label is
specified a priori. It does not make independently calibrated nodes a common
biochemical probability scale; reviewer R1 comment 4 requires this distinction
to remain visible.

Choices, each of which is stated in Methods:

- **Original sigmoid/Platt objective, not isotonic.** Logistic deployment uses
  the LR decision function, Platt's count-smoothed positive/negative targets,
  and an unpenalized two-parameter sigmoid. With sparse positives per node,
  isotonic overfits into a degenerate step function.
- **Cross-fit on out-of-fold scores.** Each row is transformed by a Platt map
  fitted without that row's outer evaluation group. There is no data to spare
  for a separate calibration holdout, but fitting and evaluating the map on the
  same out-of-fold rows would still make calibration diagnostics optimistic.
- **The cluster-aware fold list is passed through**, so calibration does not
  reintroduce the leakage the harness just removed.
- **One procedure is frozen globally.** Calibration methods are compared at
  task and endpoint level but are never selected label by label. The former
  hard-target/L2 fit on bounded probabilities remains an explicitly named
  archived comparison arm.

Hierarchy score ordering is observed after calibration but not repaired with a
maximum operation. Nodewise calibration does not establish a validated common
scale across a parent and its child. Hierarchical PRF instead performs its
ancestor expansion on thresholded label sets at metric time.

The PU caveat belongs wherever these numbers are introduced: negatives are
incomplete (untested is not inactive), so a calibrated value is
P(reported active), deflated in a class-dependent way -- not P(active).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

EPS = 1e-12


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise sigmoid."""
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def probability_to_logit(probabilities: np.ndarray) -> np.ndarray:
    """Convert binary probabilities to finite decision scores.

    Logistic-regression ``predict_proba`` is the sigmoid of its decision
    function.  Historical artifacts persisted only that probability, so this
    inverse supplies the algebraically equivalent score without refitting the
    classifier.  Clipping is limited to floating-point endpoints.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if np.any(~np.isfinite(probabilities)):
        raise ValueError("Probabilities contain non-finite values.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Probabilities must lie in [0, 1].")
    epsilon = np.finfo(probabilities.dtype).eps
    bounded = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return np.log(bounded) - np.log1p(-bounded)


@dataclass
class PlattCalibrator:
    """Archived bounded-probability/L2 sigmoid calibrator.

    This class is retained to read historical artifacts and to provide the
    pre-correction comparison arm.  It is not original Platt scaling: it uses
    hard labels, sklearn's default L2 penalty, and a probability as its input.
    New logistic-regression calibration uses :class:`SmoothedPlattCalibrator`.
    """

    node: str
    coef: float = 1.0
    intercept: float = 0.0
    fitted: bool = False
    n_positives: int = 0
    reason: str = ""

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        scores = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=int)
        self.n_positives = int(y.sum())
        if self.n_positives == 0 or self.n_positives == y.size:
            self.reason = "single_class"
            return self
        model = LogisticRegression(solver="lbfgs", max_iter=1000)
        model.fit(scores, y)
        self.coef = float(model.coef_[0, 0])
        self.intercept = float(model.intercept_[0])
        self.fitted = True
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if not self.fitted:
            return scores  # uncalibrated passthrough; flagged in the report
        return _sigmoid(self.coef * scores + self.intercept)


@dataclass
class SmoothedPlattCalibrator:
    """Original Platt objective on a one-dimensional decision score.

    The positive and negative targets are respectively ``(N+ + 1)/(N+ + 2)``
    and ``1/(N- + 2)``.  sklearn's public ``LogisticRegression`` API does not
    accept fractional targets, so each score is represented by a weighted
    positive and negative row.  The resulting unpenalized binomial likelihood
    is algebraically identical to minimizing cross-entropy against the soft
    targets and agrees with sklearn's sigmoid calibrator.
    """

    node: str
    coef: float = 1.0
    intercept: float = 0.0
    fitted: bool = False
    n_positives: int = 0
    n_negatives: int = 0
    target_positive: float = 1.0
    target_negative: float = 0.0
    fallback_probability: float = 0.5
    reason: str = ""
    optimizer_iterations: int = 0
    optimizer_warning: str = ""

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "SmoothedPlattCalibrator":
        scores = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=int)
        if scores.shape[0] != y.size:
            raise ValueError("scores and y have different lengths")
        if np.any(~np.isfinite(scores)):
            raise ValueError("Decision scores contain non-finite values.")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("Platt targets must be binary 0/1 labels.")

        self.n_positives = int(y.sum())
        self.n_negatives = int(y.size - self.n_positives)
        self.target_positive = (self.n_positives + 1.0) / (
            self.n_positives + 2.0
        )
        self.target_negative = 1.0 / (self.n_negatives + 2.0)
        self.fallback_probability = (self.n_positives + 1.0) / (y.size + 2.0)
        if self.n_positives == 0 or self.n_negatives == 0:
            self.reason = "single_class_smoothed_prevalence_fallback"
            return self

        targets = np.where(y == 1, self.target_positive, self.target_negative)
        expanded_scores = np.repeat(scores, 2, axis=0)
        expanded_labels = np.tile(np.asarray([0, 1], dtype=int), y.size)
        sample_weight = np.column_stack((1.0 - targets, targets)).reshape(-1)
        model = LogisticRegression(
            C=np.inf,
            solver="lbfgs",
            max_iter=1000,
            tol=1e-10,
        )
        # Preserve rare L-BFGS status warnings in the artifact instead of
        # losing them in a batch log. Some highly imbalanced fold/node fits
        # return an ABNORMAL status after reaching a map numerically identical
        # to sklearn's sigmoid-calibration reference; the conformance audit can
        # therefore distinguish a disclosed optimizer status from bad output.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(
                expanded_scores,
                expanded_labels,
                sample_weight=sample_weight,
            )
        self.optimizer_iterations = int(model.n_iter_[0])
        self.optimizer_warning = " | ".join(
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        )
        self.coef = float(model.coef_[0, 0])
        self.intercept = float(model.intercept_[0])
        self.fitted = True
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if not self.fitted:
            return np.full_like(scores, self.fallback_probability, dtype=float)
        return _sigmoid(self.coef * scores + self.intercept)


@dataclass
class CalibrationResult:
    """Calibrated score matrix plus per-node calibrators and diagnostics."""

    node_names: List[str]
    calibrators: Dict[str, Any]
    Y_calibrated: np.ndarray
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def uncalibrated_nodes(self) -> List[str]:
        return sorted(n for n, c in self.calibrators.items() if not c.fitted)


def calibrate_out_of_fold(
    Y_true: np.ndarray, Y_score: np.ndarray, node_names: Sequence[str]
) -> CalibrationResult:
    """Fit per-node Platt calibration on out-of-fold scores.

    The scores must be out-of-fold. Calibrating on in-fold scores would fit the
    sigmoid to a model's training-set confidence and produce probabilities that
    look excellent and mean nothing.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score = np.asarray(Y_score, dtype=float)
    if Y_true.shape != Y_score.shape:
        raise ValueError("Y_true and Y_score shapes differ.")

    calibrators: Dict[str, PlattCalibrator] = {}
    Y_cal = np.zeros_like(Y_score, dtype=float)
    for j, name in enumerate(node_names):
        calibrator = PlattCalibrator(node=name).fit(Y_score[:, j], Y_true[:, j])
        calibrators[name] = calibrator
        Y_cal[:, j] = calibrator.transform(Y_score[:, j])

    return CalibrationResult(
        node_names=list(node_names),
        calibrators=calibrators,
        Y_calibrated=Y_cal,
        diagnostics={
            "method": "platt_sigmoid",
            "isotonic_rejected": "degenerate for sparsely supported nodes",
            "n_nodes": len(node_names),
            "n_uncalibrated": sum(1 for c in calibrators.values() if not c.fitted),
        },
    )


def calibrate_cross_fitted(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    node_names: Sequence[str],
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> CalibrationResult:
    """Cross-fit per-node Platt maps over the persisted outer fold partition.

    The input scores must already be direct out-of-fold predictions.  For each
    outer test block, this function fits a one-dimensional calibrator using only
    the other blocks' scores and labels, then transforms that test block.  Thus
    a reported enzyme never helps fit the calibration map applied to itself.

    A fold/node training side can be single-class for a very rare label.  In
    that case the raw score is passed through for that fold and the event is
    surfaced in ``diagnostics``; no prevalence or constant prediction is
    imputed.  Primary group-support filtering should make these events rare.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score = np.asarray(Y_score, dtype=float)
    if Y_true.shape != Y_score.shape:
        raise ValueError("Y_true and Y_score shapes differ.")
    if Y_true.shape[1] != len(node_names):
        raise ValueError("node_names length does not match the score matrix.")

    folds = [
        (np.asarray(train, dtype=int), np.asarray(test, dtype=int))
        for train, test in folds
    ]
    test_counts = np.zeros(Y_true.shape[0], dtype=int)
    for _, test in folds:
        test_counts[test] += 1
    if np.any(test_counts != 1):
        bad = np.flatnonzero(test_counts != 1)
        raise ValueError(
            "Cross-fitted calibration requires each row in exactly one test "
            f"fold; {bad.size} row(s) violate this, e.g. {bad[:5].tolist()}."
        )

    Y_cal = np.full_like(Y_score, np.nan, dtype=float)
    calibrators: Dict[str, PlattCalibrator] = {}
    by_node: Dict[str, Dict[str, Any]] = {}
    n_passthrough = 0

    for j, name in enumerate(node_names):
        node_records: List[Dict[str, Any]] = []
        for fold_index, (train, test) in enumerate(folds):
            train_finite = np.isfinite(Y_score[train, j])
            test_finite = np.isfinite(Y_score[test, j])
            train_rows = train[train_finite]
            test_rows = test[test_finite]
            calibrator = PlattCalibrator(node=name).fit(
                Y_score[train_rows, j], Y_true[train_rows, j]
            )
            if test_rows.size:
                Y_cal[test_rows, j] = calibrator.transform(Y_score[test_rows, j])
            if not calibrator.fitted:
                n_passthrough += 1
            node_records.append(
                {
                    "fold": fold_index,
                    "n_train": int(train_rows.size),
                    "n_test": int(test_rows.size),
                    "n_train_positives": int(Y_true[train_rows, j].sum()),
                    "fitted": calibrator.fitted,
                    "reason": calibrator.reason,
                }
            )

        # A full-data calibrator is retained only for future truly independent
        # predictions.  It is not used to produce Y_calibrated here.
        finite = np.isfinite(Y_score[:, j])
        final_calibrator = PlattCalibrator(node=name).fit(
            Y_score[finite, j], Y_true[finite, j]
        )
        calibrators[name] = final_calibrator
        by_node[name] = {
            "n_passthrough_folds": sum(not row["fitted"] for row in node_records),
            "folds": node_records,
        }

    missing_from_input = np.isnan(Y_score)
    missing_from_output = np.isnan(Y_cal)
    unexpected = missing_from_output & ~missing_from_input
    if unexpected.any():
        raise RuntimeError(
            "Cross-fitted calibration failed to transform "
            f"{int(unexpected.sum())} finite input score(s)."
        )

    return CalibrationResult(
        node_names=list(node_names),
        calibrators=calibrators,
        Y_calibrated=Y_cal,
        diagnostics={
            "method": "cross_fitted_platt_sigmoid",
            "n_folds": len(folds),
            "n_nodes": len(node_names),
            "n_fold_node_passthrough": n_passthrough,
            "n_uncalibrated_final_maps": sum(
                1 for calibrator in calibrators.values() if not calibrator.fitted
            ),
            "row_test_coverage": "exactly_once",
            "by_node": by_node,
        },
    )


def calibrate_out_of_fold_smoothed(
    Y_true: np.ndarray, Y_decision: np.ndarray, node_names: Sequence[str]
) -> CalibrationResult:
    """Fit full-OOF original-Platt maps for later independent deployment.

    ``Y_decision`` must contain positive-class decision scores, not bounded
    probabilities.  The fitted maps see all OOF rows and therefore are not used
    to estimate their own calibration performance; use
    :func:`calibrate_cross_fitted_smoothed` for that purpose.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_decision = np.asarray(Y_decision, dtype=float)
    if Y_true.shape != Y_decision.shape:
        raise ValueError("Y_true and Y_decision shapes differ.")
    if Y_true.shape[1] != len(node_names):
        raise ValueError("node_names length does not match the score matrix.")

    calibrators: Dict[str, SmoothedPlattCalibrator] = {}
    Y_cal = np.zeros_like(Y_decision, dtype=float)
    for j, name in enumerate(node_names):
        calibrator = SmoothedPlattCalibrator(node=name).fit(
            Y_decision[:, j], Y_true[:, j]
        )
        calibrators[name] = calibrator
        Y_cal[:, j] = calibrator.transform(Y_decision[:, j])
    return CalibrationResult(
        node_names=list(node_names),
        calibrators=calibrators,
        Y_calibrated=Y_cal,
        diagnostics={
            "method": "platt_smoothed_targets_unpenalized",
            "score_input": "decision_function",
            "target_encoding": "platt_N_plus_N_minus_smoothed",
            "optimizer": "sklearn_LogisticRegression_lbfgs_C_infinity",
            "n_nodes": len(node_names),
            "n_uncalibrated": sum(not c.fitted for c in calibrators.values()),
        },
    )


def calibrate_cross_fitted_smoothed(
    Y_true: np.ndarray,
    Y_decision: np.ndarray,
    node_names: Sequence[str],
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> CalibrationResult:
    """Group-cross-fit original-Platt maps on OOF LR decision scores."""
    Y_true = np.asarray(Y_true, dtype=int)
    Y_decision = np.asarray(Y_decision, dtype=float)
    if Y_true.shape != Y_decision.shape:
        raise ValueError("Y_true and Y_decision shapes differ.")
    if Y_true.shape[1] != len(node_names):
        raise ValueError("node_names length does not match the score matrix.")

    folds = [
        (np.asarray(train, dtype=int), np.asarray(test, dtype=int))
        for train, test in folds
    ]
    test_counts = np.zeros(Y_true.shape[0], dtype=int)
    for _, test in folds:
        test_counts[test] += 1
    if np.any(test_counts != 1):
        bad = np.flatnonzero(test_counts != 1)
        raise ValueError(
            "Cross-fitted calibration requires each row in exactly one test "
            f"fold; {bad.size} row(s) violate this, e.g. {bad[:5].tolist()}."
        )

    Y_cal = np.full_like(Y_decision, np.nan, dtype=float)
    calibrators: Dict[str, SmoothedPlattCalibrator] = {}
    by_node: Dict[str, Dict[str, Any]] = {}
    n_fallback = 0
    n_optimizer_warnings = 0
    for j, name in enumerate(node_names):
        node_records: List[Dict[str, Any]] = []
        for fold_index, (train, test) in enumerate(folds):
            train_finite = np.isfinite(Y_decision[train, j])
            test_finite = np.isfinite(Y_decision[test, j])
            train_rows = train[train_finite]
            test_rows = test[test_finite]
            calibrator = SmoothedPlattCalibrator(node=name).fit(
                Y_decision[train_rows, j], Y_true[train_rows, j]
            )
            if test_rows.size:
                Y_cal[test_rows, j] = calibrator.transform(
                    Y_decision[test_rows, j]
                )
            if not calibrator.fitted:
                n_fallback += 1
            if calibrator.optimizer_warning:
                n_optimizer_warnings += 1
            node_records.append(
                {
                    "fold": fold_index,
                    "n_train": int(train_rows.size),
                    "n_test": int(test_rows.size),
                    "n_train_positives": int(Y_true[train_rows, j].sum()),
                    "target_positive": calibrator.target_positive,
                    "target_negative": calibrator.target_negative,
                    "fitted": calibrator.fitted,
                    "reason": calibrator.reason,
                    "optimizer_iterations": calibrator.optimizer_iterations,
                    "optimizer_warning": calibrator.optimizer_warning,
                }
            )

        finite = np.isfinite(Y_decision[:, j])
        final_calibrator = SmoothedPlattCalibrator(node=name).fit(
            Y_decision[finite, j], Y_true[finite, j]
        )
        calibrators[name] = final_calibrator
        by_node[name] = {
            "n_prevalence_fallback_folds": sum(
                not row["fitted"] for row in node_records
            ),
            "n_optimizer_warning_folds": sum(
                bool(row["optimizer_warning"]) for row in node_records
            ),
            "full_oof_optimizer_iterations": final_calibrator.optimizer_iterations,
            "full_oof_optimizer_warning": final_calibrator.optimizer_warning,
            "folds": node_records,
        }

    unexpected = np.isnan(Y_cal) & ~np.isnan(Y_decision)
    if unexpected.any():
        raise RuntimeError(
            "Cross-fitted calibration failed to transform "
            f"{int(unexpected.sum())} finite input score(s)."
        )
    return CalibrationResult(
        node_names=list(node_names),
        calibrators=calibrators,
        Y_calibrated=Y_cal,
        diagnostics={
            "method": "cross_fitted_platt_smoothed_targets_unpenalized",
            "score_input": "decision_function",
            "target_encoding": "t+=(N+ + 1)/(N+ + 2); t-=1/(N- + 2)",
            "optimizer": "sklearn_LogisticRegression_lbfgs_C_infinity",
            "n_folds": len(folds),
            "n_nodes": len(node_names),
            "n_fold_node_prevalence_fallback": n_fallback,
            "n_fold_node_optimizer_warnings": n_optimizer_warnings,
            "n_full_oof_optimizer_warnings": sum(
                bool(calibrator.optimizer_warning)
                for calibrator in calibrators.values()
            ),
            "n_uncalibrated_final_maps": sum(
                not calibrator.fitted for calibrator in calibrators.values()
            ),
            "row_test_coverage": "exactly_once",
            "by_node": by_node,
        },
    )


def cross_fitted_prevalence(
    Y_true: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Return an empirical training-prevalence prediction for each held-out row."""
    Y_true = np.asarray(Y_true, dtype=int)
    folds = [
        (np.asarray(train, dtype=int), np.asarray(test, dtype=int))
        for train, test in folds
    ]
    predicted = np.full_like(Y_true, np.nan, dtype=float)
    counts = np.zeros(Y_true.shape[0], dtype=int)
    for train, test in folds:
        prevalence = np.clip(Y_true[train].mean(axis=0), EPS, 1.0 - EPS)
        predicted[test] = prevalence
        counts[test] += 1
    if np.any(counts != 1):
        raise ValueError("Prevalence baseline requires exactly one test fold per row.")
    return predicted


def compare_calibration_methods(
    Y_true: np.ndarray,
    probabilities: Dict[str, np.ndarray],
    *,
    prevalence_method: str = "cross_fitted_prevalence",
) -> Dict[str, Any]:
    """Compare globally declared calibration procedures without node selection."""
    Y_true = np.asarray(Y_true, dtype=int)
    if prevalence_method not in probabilities:
        raise ValueError(f"Missing prevalence baseline {prevalence_method!r}.")
    prevalence = np.asarray(probabilities[prevalence_method], dtype=float)
    baseline_brier = float(np.mean((prevalence - Y_true) ** 2))
    methods: Dict[str, Any] = {}
    for name, raw in probabilities.items():
        values = np.asarray(raw, dtype=float)
        if values.shape != Y_true.shape:
            raise ValueError(f"{name}: probability matrix shape differs from truth.")
        if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
            raise ValueError(f"{name}: values must be finite probabilities.")
        brier = float(np.mean((values - Y_true) ** 2))
        methods[name] = {
            "pooled_log_loss": float(
                log_loss(
                    Y_true.ravel(),
                    np.clip(values.ravel(), EPS, 1.0 - EPS),
                    labels=[0, 1],
                )
            ),
            "pooled_brier": brier,
            "brier_skill_vs_cross_fitted_prevalence": (
                1.0 - brier / baseline_brier if baseline_brier > EPS else None
            ),
            "ece": expected_calibration_error(Y_true, values),
            "selective_precision": threshold_sweep(Y_true, values),
        }
    return {
        "selection_policy": "one procedure globally; never selected per node",
        "prevalence_baseline": prevalence_method,
        "methods": methods,
    }


def deployment_calibration(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    node_names: Sequence[str],
    calibrators: Dict[str, Any],
    *,
    score_input: str = "raw_probability",
    uncalibrated_probability: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Score the fold-invariant map that ships with the model bundle.

    ``calibrate_cross_fitted`` fits 52 fold-local maps to produce an honest
    estimate of calibration error, and separately retains one full-data map per
    node.  Only the full-data map can be applied to a new candidate, and it is
    the one the deployment bundle must carry.

    The two are not interchangeable, and the difference is the reason the
    charter's 2026-08-08 amendment moved rank metrics off the calibrated branch.
    A single map with a positive fitted coefficient is strictly increasing in
    the raw score, so it preserves per-node AUPR and AUROC. A negative fitted
    coefficient is instead strictly decreasing and reverses that node's raw
    ordering; such nodes are explicitly reported as rank violations below.
    Fifty-two fold-local maps can additionally carry different coefficients and
    intercepts, so pooling their outputs across folds can reorder rows that were
    never compared during fitting even when every local coefficient is positive.

    This function reports the deployment map's parameters, verifies the
    rank-preservation condition that must be checked before shipping it, and
    states the optimism: these maps saw every row they are scored on here, so
    their apparent calibration is better than a new candidate will get. The
    cross-fitted ECE remains the honest number.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score = np.asarray(Y_score, dtype=float)
    if score_input not in {"raw_probability", "decision_function"}:
        raise ValueError(f"Unsupported calibration score input: {score_input!r}")
    if uncalibrated_probability is None:
        raw_probability = (
            _sigmoid(Y_score) if score_input == "decision_function" else Y_score
        )
    else:
        raw_probability = np.asarray(uncalibrated_probability, dtype=float)
        if raw_probability.shape != Y_score.shape:
            raise ValueError("uncalibrated_probability shape differs from Y_score")
    Y_deploy = np.full_like(Y_score, np.nan, dtype=float)
    rank_violations: List[str] = []
    per_node: Dict[str, Any] = {}

    for j, name in enumerate(node_names):
        calibrator = calibrators[name]
        finite = np.isfinite(Y_score[:, j])
        Y_deploy[finite, j] = calibrator.transform(Y_score[finite, j])
        raw, mapped = Y_score[finite, j], Y_deploy[finite, j]
        # A decreasing sigmoid is a real fit outcome when a node's OOF scores
        # are anti-correlated with truth. It is also exactly the pathology that
        # inverts a pooled ranking, so it is named rather than averaged away.
        if calibrator.fitted and calibrator.coef <= 0:
            rank_violations.append(name)
        order = np.argsort(raw, kind="mergesort")
        monotone = bool(np.all(np.diff(mapped[order]) >= -1e-12))
        per_node[name] = {
            "fitted": calibrator.fitted,
            "coef": calibrator.coef,
            "intercept": calibrator.intercept,
            "n_positives": calibrator.n_positives,
            "reason": calibrator.reason,
            "rank_preserving": monotone,
        }

    honest = expected_calibration_error(Y_true, raw_probability)
    optimistic = expected_calibration_error(Y_true, Y_deploy)
    return {
        "method": (
            "full_data_out_of_fold_platt_smoothed_targets_unpenalized"
            if score_input == "decision_function"
            else "legacy_full_data_out_of_fold_probability_l2_sigmoid"
        ),
        "score_input": score_input,
        "role": "deployment; applied to new candidates by the prediction path",
        "fold_invariant": True,
        "rank_preserving": not rank_violations,
        "decreasing_nodes": sorted(rank_violations),
        "n_nodes": len(node_names),
        "n_uncalibrated": sum(1 for c in calibrators.values() if not c.fitted),
        "ece_on_fitting_rows": optimistic["ece"],
        "ece_uncalibrated_raw": honest["ece"],
        "optimism_caveat": (
            "These maps were fit on the rows scored here, so this ECE is "
            "optimistic. The cross-fitted ECE in the calibration block is the "
            "honest estimate of what a new candidate receives."
        ),
        "per_node": per_node,
        "Y_deployment": Y_deploy,
    }


# -- cross-level consistency --------------------------------------------


def rollup_violation_rate(
    Y_score: np.ndarray,
    node_names: Sequence[str],
    descendants: Dict[str, Set[str]],
) -> Dict[str, Any]:
    """How often an ancestor scores below one of its descendants.

    One-vs-rest per node does not guarantee P(ancestor) >= P(descendant).
    The rate is an observed internal-coherence diagnostic; it does not license
    editing a parent score to match its child.
    """
    Y_score = np.asarray(Y_score, dtype=float)
    index = {name: j for j, name in enumerate(node_names)}
    checked = 0
    violations = 0
    worst = 0.0
    for ancestor, children in descendants.items():
        if ancestor not in index:
            continue
        a = Y_score[:, index[ancestor]]
        for child in children:
            if child not in index:
                continue
            c = Y_score[:, index[child]]
            checked += int(c.size)
            gap = c - a
            violations += int(np.sum(gap > EPS))
            if gap.size:
                worst = max(worst, float(gap.max()))
    return {
        "pairs_checked": checked,
        "violations": violations,
        "violation_rate": round(violations / checked, 6) if checked else 0.0,
        "max_gap": round(worst, 6),
    }


def enforce_rollup(
    Y_score: np.ndarray,
    node_names: Sequence[str],
    descendants: Dict[str, Set[str]],
) -> np.ndarray:
    """Raise each ancestor to the max of itself and its descendants.

    Deprecated diagnostic helper; no primary reporting or deployment path uses
    it. Monotone: scores only increase, and only for ancestors. Restricted to
    unambiguous ontology edges, so a score never propagates across a conditional
    (multi-parent) edge -- predicting a compound is an Aminoacid must not imply
    predicting it is a shikimate.
    """
    Y_out = np.array(Y_score, dtype=float, copy=True)
    index = {name: j for j, name in enumerate(node_names)}
    for ancestor, children in descendants.items():
        if ancestor not in index:
            continue
        cols = [index[c] for c in children if c in index]
        if not cols:
            continue
        Y_out[:, index[ancestor]] = np.maximum(
            Y_out[:, index[ancestor]], Y_out[:, cols].max(axis=1)
        )
    return Y_out


# -- reliability ---------------------------------------------------------


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Dict[str, Any]:
    """Pooled ECE with its reliability bins.

    Pooled, not per class: per-class reliability diagrams on a few dozen held-out
    enzymes are uninterpretable, so they are not produced (spec C3).
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    n = y_true.size

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_prob > lo) & (y_prob <= hi) if b else (y_prob >= lo) & (y_prob <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {"bin_lower": lo, "bin_upper": hi, "count": 0,
                 "mean_predicted": None, "observed_frequency": None}
            )
            continue
        mean_pred = float(y_prob[mask].mean())
        observed = float(y_true[mask].mean())
        ece += (count / n) * abs(observed - mean_pred)
        bins.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "count": count,
                "mean_predicted": mean_pred,
                "observed_frequency": observed,
            }
        )
    return {"ece": float(ece), "n_bins": n_bins, "n": int(n), "bins": bins}


def brier_scores(
    Y_true: np.ndarray, Y_prob: np.ndarray, node_names: Sequence[str]
) -> Dict[str, Dict[str, Any]]:
    """Per-node Brier score against the prevalence baseline.

    A Brier score is only interpretable next to what always predicting the base
    rate would have achieved, which is prevalence * (1 - prevalence).
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_prob = np.asarray(Y_prob, dtype=float)
    out: Dict[str, Dict[str, Any]] = {}
    for j, name in enumerate(node_names):
        y = Y_true[:, j]
        p = Y_prob[:, j]
        prevalence = float(y.mean()) if y.size else 0.0
        brier = float(np.mean((p - y) ** 2)) if y.size else float("nan")
        baseline = prevalence * (1.0 - prevalence)
        out[name] = {
            "brier": brier,
            "brier_baseline": baseline,
            "skill": (1.0 - brier / baseline) if baseline > EPS else None,
            "prevalence": prevalence,
            "positives": int(y.sum()),
        }
    return out


def reliability_by_prevalence(
    Y_true: np.ndarray,
    Y_prob: np.ndarray,
    node_names: Sequence[str],
    *,
    strata: Sequence[Tuple[str, float, float]] = (
        ("rare", 0.0, 0.05),
        ("uncommon", 0.05, 0.15),
        ("common", 0.15, 1.01),
    ),
) -> Dict[str, Any]:
    """ECE within prevalence strata.

    This is the cross-class comparability question in R2/R3 comment 5: whether a
    0.9 from a well-populated class means the same as a 0.9 from a rare one.
    Answering it needs reliability stratified by prevalence, not a global number.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_prob = np.asarray(Y_prob, dtype=float)
    prevalences = Y_true.mean(axis=0)
    out: Dict[str, Any] = {}
    for name, lo, hi in strata:
        cols = [j for j in range(len(node_names)) if lo <= prevalences[j] < hi]
        if not cols:
            out[name] = {"n_nodes": 0}
            continue
        out[name] = {
            "n_nodes": len(cols),
            "nodes": [node_names[j] for j in cols],
            "prevalence_range": [float(lo), float(hi)],
            **expected_calibration_error(Y_true[:, cols], Y_prob[:, cols]),
        }
    return out


def threshold_sweep(
    Y_true: np.ndarray,
    Y_prob: np.ndarray,
    *,
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.05, 1.0, 0.05), 2)),
) -> List[Dict[str, Any]]:
    """Coverage, precision and recall as a function of calibrated score (R1 #4).

    Coverage here is the fraction of enzymes receiving at least one label above
    the threshold -- the quantity the manuscript's 99.9% refers to, which is a
    statement about coverage and not about correctness.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_prob = np.asarray(Y_prob, dtype=float)
    n_enzymes = Y_true.shape[0]
    rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        predicted = Y_prob >= threshold
        tp = int(np.sum(predicted & (Y_true == 1)))
        fp = int(np.sum(predicted & (Y_true == 0)))
        fn = int(np.sum(~predicted & (Y_true == 1)))
        covered = int(np.sum(predicted.any(axis=1)))
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": round(covered / n_enzymes, 4) if n_enzymes else 0.0,
                "n_covered": covered,
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
                "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
                "predicted_labels": int(predicted.sum()),
            }
        )
    return rows


__all__ = [
    "CalibrationResult",
    "PlattCalibrator",
    "SmoothedPlattCalibrator",
    "brier_scores",
    "calibrate_cross_fitted_smoothed",
    "calibrate_cross_fitted",
    "calibrate_out_of_fold_smoothed",
    "calibrate_out_of_fold",
    "compare_calibration_methods",
    "cross_fitted_prevalence",
    "deployment_calibration",
    "enforce_rollup",
    "expected_calibration_error",
    "probability_to_logit",
    "reliability_by_prevalence",
    "rollup_violation_rate",
    "threshold_sweep",
]
