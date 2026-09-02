#!/usr/bin/env python3
"""Leakage-safe evaluation for a shared-trunk multi-label MLP.

The standard harness fits one independent binary estimator for every
``(node, outer fold)`` cell.  This module defines the deliberately different
multi-task estimand: one MLP is fitted per ``(task, outer fold)`` and receives
the complete binary label matrix for that task.  Hidden-layer weights are
therefore updated by every label, while each label retains its own sigmoid
output.

Only pinned operating points are supported.  A hyperparameter search for a
shared model needs a task-level, group-aware scoring rule; silently reusing the
per-node search would define a different and ambiguous procedure.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from data import LabelSpace
from evaluation import EvaluationResult, materialize_fixed_representation
from metrics import (
    aggregate_node_metrics,
    hierarchical_prf,
    micro_metrics,
    node_metrics,
    precision_recall_at_k,
    predicted_sets,
)
from models import ModelSpec, assert_no_class_weight
from splitters import FoldSet


def _positive_probabilities(
    estimator: Any, X: np.ndarray, n_outputs: int
) -> np.ndarray:
    """Normalize sklearn binary/multi-label probability return conventions."""

    raw = estimator.predict_proba(X)
    if isinstance(raw, list):
        columns = []
        for values in raw:
            values = np.asarray(values, dtype=float)
            if values.ndim != 2:
                raise ValueError(
                    "multi-output predict_proba returned a non-matrix element"
                )
            columns.append(values[:, 1] if values.shape[1] > 1 else values[:, 0])
        scores = np.column_stack(columns)
    else:
        scores = np.asarray(raw, dtype=float)

    if n_outputs == 1:
        if scores.ndim == 1:
            scores = scores[:, None]
        elif scores.ndim == 2 and scores.shape[1] == 2:
            classes = list(getattr(estimator, "classes_", [0, 1]))
            positive = classes.index(1) if 1 in classes else 1
            scores = scores[:, positive : positive + 1]
    if scores.ndim != 2 or scores.shape[1] != n_outputs:
        raise ValueError(
            "multitask predict_proba shape mismatch: expected "
            f"(*, {n_outputs}), got {scores.shape}"
        )
    return scores


def _fit_multitask_fold(
    spec: ModelSpec,
    X: np.ndarray,
    Y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Fit one shared model using only one outer fold's training side."""

    Y_train = np.asarray(Y[train_idx], dtype=int)
    single_class = [
        j for j in range(Y_train.shape[1]) if np.unique(Y_train[:, j]).size < 2
    ]
    if single_class:
        preview = ",".join(str(value) for value in single_class[:8])
        return None, f"train_single_class:output_columns={preview}"

    estimator = clone(spec.pipeline)
    target: np.ndarray = (
        Y_train[:, 0] if Y_train.shape[1] == 1 else Y_train
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(X[train_idx], target)
        scores = _positive_probabilities(estimator, X[test_idx], Y.shape[1])
    except Exception as exc:  # surfaced in the result, never swallowed
        return None, f"fit_error:{type(exc).__name__}:{exc}"
    return scores, None


def _result_from_scores(
    *,
    task: str,
    label_space: LabelSpace,
    Y_score: np.ndarray,
    fold_summary: Dict[str, Any],
    skipped: Optional[List[Dict[str, Any]]] = None,
    k_values: Sequence[int] = (1, 3, 5),
    hierarchical_threshold: float = 0.5,
) -> EvaluationResult:
    """Build the common result contract from a multi-label score matrix."""

    Y = np.asarray(label_space.Y, dtype=int)
    node_names = list(label_space.node_names)
    skipped = [] if skipped is None else skipped
    failed_folds = len(skipped)

    per_node: Dict[str, Dict[str, Any]] = {}
    for j, node in enumerate(node_names):
        mask = np.isfinite(Y_score[:, j])
        per_node[node] = {
            **node_metrics(Y[mask, j], Y_score[mask, j]),
            "n_skipped_folds": failed_folds,
            "n_unevaluated": int((~mask).sum()),
            "n_fallback_folds": 0,
        }

    live = ~np.isnan(Y_score).all(axis=0)
    fully_scored = ~np.isnan(Y_score).any(axis=0)
    dead_nodes = [node_names[j] for j in np.flatnonzero(~live)]
    partial_nodes = [node_names[j] for j in np.flatnonzero(live & ~fully_scored)]
    reported_names = [node_names[j] for j in np.flatnonzero(fully_scored)]
    reported_per_node = {name: per_node[name] for name in reported_names}
    Y_true_c = Y[:, fully_scored]
    Y_score_c = Y_score[:, fully_scored]

    aggregates: Dict[str, Any] = {
        **aggregate_node_metrics(reported_per_node),
        "n_enzymes_complete": int(Y.shape[0]) if fully_scored.any() else 0,
        "n_enzymes_total": int(Y.shape[0]),
        "n_nodes_total": len(node_names),
        "n_nodes_live": int(live.sum()),
        "n_nodes_fully_scored": int(fully_scored.sum()),
        "n_nodes_partial": len(partial_nodes),
        "n_nodes_dead": len(dead_nodes),
        "partial_nodes": partial_nodes,
        "dead_nodes": dead_nodes,
    }
    if fully_scored.any():
        aggregates.update(micro_metrics(Y_true_c, Y_score_c))
    else:
        aggregates["micro_reason"] = "no_fully_scored_nodes"

    ranking: Dict[str, Any] = {}
    if fully_scored.any():
        for k in k_values:
            ranking.update(precision_recall_at_k(Y_true_c, Y_score_c, k))

    hierarchical: Dict[str, Any] = {}
    if label_space.descendants and fully_scored.any():
        truth_sets = [
            {reported_names[j] for j in np.flatnonzero(row)} for row in Y_true_c
        ]
        predictions = predicted_sets(
            Y_score_c, reported_names, hierarchical_threshold
        )
        hierarchical = {
            "threshold": hierarchical_threshold,
            "note": (
                "ontology-aware summary from direct shared-trunk outputs; "
                "hierarchy consistency is still enforced only after calibration"
            ),
            **hierarchical_prf(truth_sets, predictions),
        }

    return EvaluationResult(
        task=task,
        node_names=node_names,
        Y_true=Y,
        Y_score=Y_score,
        per_node=per_node,
        aggregates=aggregates,
        ranking=ranking,
        hierarchical=hierarchical,
        selection={
            "__shared_trunk__": {
                "fit_unit": "task_outer_fold",
                "n_outputs": len(node_names),
                "n_model_fits": int(fold_summary.get("n_model_fits", 0)),
                "cross_label_training": True,
                "cross_task_training": False,
            }
        },
        skipped=skipped,
        fold_summary=fold_summary,
    )


def evaluate_multitask(
    spec: ModelSpec,
    X: np.ndarray,
    label_space: LabelSpace,
    folds: FoldSet,
    *,
    task: str,
    inner_splits: int = 5,
    tune: bool = False,
    k_values: Sequence[int] = (1, 3, 5),
    hierarchical_threshold: float = 0.5,
    n_jobs: int = 1,
    require_complete_predictions: bool = False,
    fallback_params: Optional[Dict[str, Any]] = None,
) -> EvaluationResult:
    """Return OOF predictions from one shared multi-label MLP per outer fold."""

    del inner_splits
    if tune:
        raise ValueError(
            "multitask_mlp requires a pinned model.params operating point; "
            "task-level inner-CV selection is not implemented"
        )
    if fallback_params is not None:
        raise ValueError("multitask_mlp has no per-node inner-CV fallback")
    assert_no_class_weight(spec)

    X = np.asarray(X)
    spec = spec.with_layers(X.shape[1] if X.ndim == 3 else 1)
    X = materialize_fixed_representation(spec, X)
    Y = np.asarray(label_space.Y, dtype=int)
    fold_list = folds.as_cv()

    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_multitask_fold)(spec, X, Y, train_idx, test_idx)
        for train_idx, test_idx in fold_list
    )
    Y_score = np.full(Y.shape, np.nan, dtype=float)
    skipped: List[Dict[str, Any]] = []
    for fold_i, ((_, test_idx), (scores, reason)) in enumerate(
        zip(fold_list, results)
    ):
        if reason is not None:
            skipped.append(
                {
                    "node": "__all_nodes__",
                    "fold": fold_i,
                    "n_test": int(test_idx.size),
                    "reason": reason,
                }
            )
            continue
        Y_score[test_idx, :] = scores

    if require_complete_predictions and np.isnan(Y_score).any():
        reasons: Dict[str, int] = {}
        for item in skipped:
            reason = str(item["reason"]).split(":", 1)[0]
            reasons[reason] = reasons.get(reason, 0) + 1
        raise RuntimeError(
            "Primary multitask evaluation requires one out-of-fold prediction "
            "for every enzyme-node cell, but shared-fold fitting left missing "
            f"scores. Failure counts: {reasons}."
        )

    return _result_from_scores(
        task=task,
        label_space=label_space,
        Y_score=Y_score,
        fold_summary={
            **folds.summary(),
            "fit_unit": "task_outer_fold",
            "n_model_fits": len(fold_list),
            "n_outputs": label_space.n_nodes,
            "cross_label_training": True,
            "cross_task_training": False,
        },
        skipped=skipped,
        k_values=k_values,
        hierarchical_threshold=hierarchical_threshold,
    )


def fit_final_multitask_model(
    spec: ModelSpec, X: np.ndarray, label_space: LabelSpace
) -> Any:
    """Fit the locked shared model on the complete pre-holdout partition."""

    assert_no_class_weight(spec)
    X = np.asarray(X)
    spec = spec.with_layers(X.shape[1] if X.ndim == 3 else 1)
    X = materialize_fixed_representation(spec, X)
    Y = np.asarray(label_space.Y, dtype=int)
    bad = [j for j in range(Y.shape[1]) if np.unique(Y[:, j]).size < 2]
    if bad:
        raise ValueError(f"final multitask training has single-class outputs: {bad}")
    estimator = clone(spec.pipeline)
    target = Y[:, 0] if Y.shape[1] == 1 else Y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(X, target)
    return estimator


def evaluate_multitask_holdout(
    model: Any,
    X_holdout: np.ndarray,
    label_space: LabelSpace,
    *,
    task: str,
    k_values: Sequence[int] = (1, 3, 5),
) -> EvaluationResult:
    """Score an untouched holdout with one already-fitted shared model."""

    Y_score = _positive_probabilities(
        model, np.asarray(X_holdout), label_space.n_nodes
    )
    return _result_from_scores(
        task=task,
        label_space=label_space,
        Y_score=Y_score,
        fold_summary={
            "scheme": "holdout_single_shot",
            "fit_unit": "task",
            "n_model_fits": 1,
            "n_outputs": label_space.n_nodes,
            "cross_label_training": True,
            "cross_task_training": False,
        },
        k_values=k_values,
    )


__all__ = [
    "evaluate_multitask",
    "evaluate_multitask_holdout",
    "fit_final_multitask_model",
]
