#!/usr/bin/env python3
"""
evaluation.py

THE evaluation harness. One entry point, and every model and baseline goes
through it on identical folds.

The configuration space is (feature set x model family x outer splitter).
Primary comparisons use a frozen operating point and one shared outer fold set;
nested tuning remains available for explicitly supplementary analyses.

Two properties are enforced structurally rather than by convention:

1. **No fold-dependent quantity is computed outside a fold.** Scaling is fitted
   inside each outer fold. Primary layer and classifier parameters are frozen in
   the config; supplementary tuning uses materialised group-aware inner folds.
2. **Primary score matrices are complete.** Nodes without enough independent
   group support are declared not estimable before fitting. A primary run fails
   if any remaining enzyme-node prediction is missing. Supplementary runs keep
   skip diagnostics, but partial nodes never enter reported aggregates.

Held-out evaluation is a separate single-shot path (:func:`evaluate_holdout`)
that takes an already-frozen configuration. It cannot tune, by construction.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.model_selection import GridSearchCV

from data import LabelSpace
from metrics import (
    aggregate_node_metrics,
    hierarchical_prf,
    micro_metrics,
    node_metrics,
    precision_recall_at_k,
    predicted_sets,
)
from models import ModelSpec, assert_no_class_weight
from splitters import FoldSet, inner_folds

DEFAULT_K_VALUES = (1, 3, 5)


def materialize_fixed_representation(spec: ModelSpec, X: np.ndarray) -> np.ndarray:
    """Materialize one declared layer before process-parallel fitting.

    Layer selection is stateless and label-blind, so moving it ahead of the
    fold loop cannot leak information.  It does matter operationally: indexing
    ``X[train_idx]`` inside a worker otherwise copies a training slice of the
    complete ``(n, layers, d)`` tensor before ``LayerSelector`` discards all but
    one layer.  A contiguous 2-D matrix is small enough for joblib to memmap
    once and share across workers.

    ``ModelSpec.with_layers`` has already made the representation unique: a
    grid may contain only one common ``layer__layer`` value.  We honor that
    singleton when present; otherwise the pipeline's configured layer is used.
    The selector remains in the fitted sklearn pipeline and is a no-op on 2-D
    input, preserving the serialized estimator contract.
    """
    X = np.asarray(X)
    if X.ndim != 3:
        return X

    representation: Any = spec.pipeline.get_params()["layer__layer"]
    for block in spec.param_grid:
        if "layer__layer" not in block:
            continue
        values = block["layer__layer"]
        if not isinstance(values, (list, tuple, np.ndarray)):
            values = [values]
        representation = values[0]
        break

    selector = clone(spec.pipeline.named_steps["layer"])
    selector.set_params(layer=representation)
    return np.ascontiguousarray(selector.fit_transform(X))


@dataclass
class NodeOutcome:
    """Per-node out-of-fold predictions and the fits that failed."""

    node: str
    y_true: np.ndarray
    y_score: np.ndarray
    evaluated: np.ndarray
    best_params: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EvaluationResult:
    """Out-of-fold predictions, metrics and diagnostics for one task."""

    task: str
    node_names: List[str]
    Y_true: np.ndarray
    Y_score: np.ndarray
    per_node: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    aggregates: Dict[str, Any] = field(default_factory=dict)
    ranking: Dict[str, Any] = field(default_factory=dict)
    hierarchical: Dict[str, Any] = field(default_factory=dict)
    selection: Dict[str, Any] = field(default_factory=dict)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    fold_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "n_nodes": len(self.node_names),
            "per_node": self.per_node,
            "aggregates": self.aggregates,
            "ranking": self.ranking,
            "hierarchical": self.hierarchical,
            "selection": self.selection,
            "skipped": self.skipped,
            "folds": self.fold_summary,
        }


def _fit_fold(
    spec: ModelSpec,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
    *,
    inner_splits: int,
    tune: bool,
    scoring: str,
    fallback_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Optional[str]]:
    """Fit one outer fold, tuning on inner group-aware, label-stratified folds.

    Returns (scores, best_params, failure_reason). A failure reason is returned
    rather than raised so the caller can count it; it is never discarded.

    ``fallback_params`` is the predeclared operating point used when the inner
    CV cannot be formed at all. That is not a rare-corner nicety: 30 of the 3224
    acceptor (node, fold) cells have exactly one positive in their training
    block, and no split puts one positive into every inner training fold. Under
    ``require_complete_predictions`` a single such cell voids the entire run, so
    without a fallback the nested searches cannot produce a result on this
    dataset at any hyperparameter setting. Which rule produced each fold is
    recorded, so the tuned and fallback fits are never silently conflated.
    """
    y_train = y[train_idx]
    if np.unique(y_train).size < 2:
        return None, None, "train_single_class"

    estimator = clone(spec.pipeline)
    best_params: Optional[Dict[str, Any]] = None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            # A grid point that is invalid for this feature set (e.g. a layer index
            # beyond the cache) makes sklearn emit a full traceback per fit. The
            # count is what matters and is reported via n_invalid_grid_points; the
            # traceback flood is not.
            warnings.simplefilter("ignore", FitFailedWarning)
            # An inner fold with no positives is a real condition at 5-30
            # positives per node, not a bug. sklearn warns once per scored fold,
            # which buries the run; the outcome is captured in the per-node
            # metrics and skip report instead.
            warnings.filterwarnings(
                "ignore", message="No positive class found in y_true"
            )
            untunable: Optional[str] = None
            cv = None
            if tune and spec.param_grid:
                try:
                    cv = inner_folds(
                        train_idx, groups, n_splits=inner_splits, y=y
                    )
                except ValueError as exc:
                    untunable = f"inner_cv_unavailable:{exc}"
                # Inner folds may still lose a class entirely once stratified,
                # when the training block holds a single positive. That is an
                # arithmetic limit on this cell, not a failed fit.
                if untunable is None and any(
                    np.unique(y_train[tr]).size < 2 for tr, _ in cv
                ):
                    untunable = "inner_fold_single_class"

            if untunable is not None and fallback_params is None:
                # No declared fallback: preserve the historical behaviour of
                # reporting the cell as skipped rather than inventing a rule.
                return None, None, untunable

            if untunable is not None:
                estimator.set_params(**fallback_params)
                estimator.fit(X[train_idx], y_train)
                best_params = {
                    **{k: v for k, v in fallback_params.items()},
                    "tuning": "fallback_default",
                    "fallback_reason": untunable,
                }
            elif tune and spec.param_grid:
                search = GridSearchCV(
                    estimator,
                    spec.param_grid,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=1,
                    refit=True,
                    error_score=np.nan,
                )
                search.fit(X[train_idx], y_train)
                if not np.any(np.isfinite(search.cv_results_["mean_test_score"])):
                    return None, None, "all_grid_points_failed"
                estimator = search.best_estimator_
                best_params = dict(search.best_params_)
                best_params["tuning"] = "inner_cv"
                n_bad = int(
                    np.sum(~np.isfinite(search.cv_results_["mean_test_score"]))
                )
                if n_bad:
                    best_params["n_invalid_grid_points"] = n_bad
            else:
                estimator.fit(X[train_idx], y_train)

            proba = estimator.predict_proba(X[test_idx])
            classes = list(getattr(estimator, "classes_", [0, 1]))
            col = classes.index(1) if 1 in classes else proba.shape[1] - 1
            scores = np.asarray(proba[:, col], dtype=float)
    except Exception as exc:  # surfaced, never swallowed
        return None, None, f"fit_error:{type(exc).__name__}:{exc}"

    return scores, best_params, None


def _collect_node(
    node: str,
    y: np.ndarray,
    folds: FoldSet,
    fold_results: Sequence[
        Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Optional[str]]
    ],
) -> NodeOutcome:
    """Assemble one node's out-of-fold vector from its per-fold fit results.

    Split out of ``evaluate_node`` so the (node, fold) units can be dispatched
    independently and reassembled here; the assembly order is the fold order, so
    the result does not depend on how the work was scheduled.
    """
    n = y.shape[0]
    y_score = np.full(n, np.nan, dtype=float)
    evaluated = np.zeros(n, dtype=bool)
    best_params: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for fold_i, ((train_idx, test_idx), (scores, params, reason)) in enumerate(
        zip(folds, fold_results)
    ):
        del train_idx
        if reason is not None:
            skipped.append(
                {"node": node, "fold": fold_i, "n_test": int(test_idx.size), "reason": reason}
            )
            continue
        y_score[test_idx] = scores
        evaluated[test_idx] = True
        if params:
            best_params.append({"fold": fold_i, **params})

    return NodeOutcome(
        node=node,
        y_true=np.asarray(y, dtype=int),
        y_score=y_score,
        evaluated=evaluated,
        best_params=best_params,
        skipped=skipped,
    )


def evaluate_node(
    spec: ModelSpec,
    X: np.ndarray,
    y: np.ndarray,
    folds: FoldSet,
    node: str,
    *,
    inner_splits: int = 5,
    tune: bool = True,
    scoring: str = "average_precision",
    fallback_params: Optional[Dict[str, Any]] = None,
) -> NodeOutcome:
    """Out-of-fold predictions for one label node, fitted serially."""
    fold_results = [
        _fit_fold(
            spec,
            X,
            y,
            train_idx,
            test_idx,
            folds.groups,
            inner_splits=inner_splits,
            tune=tune,
            scoring=scoring,
            fallback_params=fallback_params,
        )
        for train_idx, test_idx in folds
    ]
    return _collect_node(node, y, folds, fold_results)


def evaluate(
    spec: ModelSpec,
    X: np.ndarray,
    label_space: LabelSpace,
    folds: FoldSet,
    *,
    task: str,
    inner_splits: int = 5,
    tune: bool = True,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    hierarchical_threshold: float = 0.5,
    n_jobs: int = 1,
    require_complete_predictions: bool = False,
    fallback_params: Optional[Dict[str, Any]] = None,
) -> EvaluationResult:
    """Run one task through the harness and return out-of-fold predictions.

    A feature-set layer axis is configuration-level state.  ``with_layers``
    validates that it is not searched inside the per-node/per-fold inner CV.

    ``n_jobs`` parallelises across **(node, fold) pairs**. Parallelising inside
    GridSearchCV is measurably slower here: a per-node grid is a few dozen
    sub-second fits, so process startup dominates. But a whole node is too coarse
    a unit. Two effects made it the binding constraint on the nested all-layer
    searches:

    * the donor task has exactly two nodes, so a node-grained dispatch ran two
      workers no matter how many cores were allocated -- on the ESMC-6B nested
      search that is one node's several hours of serial work on 3% of the box;
    * 62 acceptor nodes over 40 workers is two ragged waves, so the second wave
      leaves most workers idle for the whole of its duration.

    A (node, fold) pair is still a large unit -- one outer fold of the nested
    search is hundreds of fits -- so dispatch overhead stays negligible, while
    the unit count rises from 2-62 to 104-3224 and packs cleanly. The one fixed,
    label-blind representation is materialized as a contiguous 2-D matrix
    before dispatch. Joblib memory-maps that small matrix read-only, rather than
    making each worker index and copy the complete layer stack. BLAS is already
    single-threaded in this environment (OMP_NUM_THREADS=1), so worker processes
    do not oversubscribe.

    Results are reassembled in node-then-fold order, so out-of-fold scores are
    identical to the serial ordering regardless of ``n_jobs``.
    """
    assert_no_class_weight(spec)

    X = np.asarray(X)
    n_layers = X.shape[1] if X.ndim == 3 else 1
    spec = spec.with_layers(n_layers)
    X = materialize_fixed_representation(spec, X)

    Y = label_space.Y
    node_names = list(label_space.node_names)

    Y_score = np.full(Y.shape, np.nan, dtype=float)
    per_node: Dict[str, Dict[str, Any]] = {}
    selection: Dict[str, Any] = {}
    skipped: List[Dict[str, Any]] = []

    fold_list = folds.as_cv()
    units = [
        (j, fold_i)
        for j in range(len(node_names))
        for fold_i in range(len(fold_list))
    ]
    fold_results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_fold)(
            spec,
            X,
            Y[:, j],
            fold_list[fold_i][0],
            fold_list[fold_i][1],
            folds.groups,
            inner_splits=inner_splits,
            tune=tune,
            scoring="average_precision",
            fallback_params=fallback_params,
        )
        for j, fold_i in units
    )
    n_folds = len(fold_list)
    outcomes: List[NodeOutcome] = [
        _collect_node(
            node,
            Y[:, j],
            folds,
            fold_results[j * n_folds : (j + 1) * n_folds],
        )
        for j, node in enumerate(node_names)
    ]

    for j, (node, outcome) in enumerate(zip(node_names, outcomes)):
        Y_score[:, j] = outcome.y_score
        skipped.extend(outcome.skipped)
        if outcome.best_params:
            selection[node] = outcome.best_params

        mask = outcome.evaluated
        per_node[node] = {
            **node_metrics(outcome.y_true[mask], outcome.y_score[mask]),
            "n_skipped_folds": len(outcome.skipped),
            "n_unevaluated": int((~mask).sum()),
            # How many of this node's folds could not form an inner CV and fell
            # back to the declared operating point. Reported per node because it
            # concentrates entirely in the rare nodes, so a task-level rate would
            # hide that the affected nodes are exactly the hardest ones.
            "n_fallback_folds": sum(
                1
                for p in outcome.best_params
                if p.get("tuning") == "fallback_default"
            ),
        }

    if require_complete_predictions and np.isnan(Y_score).any():
        reasons: Dict[str, int] = {}
        for item in skipped:
            reason = str(item["reason"]).split(":", 1)[0]
            reasons[reason] = reasons.get(reason, 0) + 1
        missing_nodes = [
            node_names[j] for j in np.flatnonzero(np.isnan(Y_score).any(axis=0))
        ]
        raise RuntimeError(
            "Primary evaluation requires one out-of-fold prediction for every "
            "enzyme-node cell, but fitting left missing scores for "
            f"{len(missing_nodes)} node(s): {missing_nodes[:6]}. "
            f"Failure counts: {reasons}. Apply the group-support eligibility "
            "rule before fitting or run this configuration explicitly as a "
            "supplementary partial-coverage analysis."
        )

    # A reported node is all-or-nothing: it enters aggregates only if every
    # enzyme received an out-of-fold prediction. Partial columns remain in
    # `per_node` and the raw score artifact as diagnostics, but allowing them
    # into macro would make both the rows and the node denominator depend on
    # which model happened to fail. Imputation would be equally indefensible.
    live = ~np.isnan(Y_score).all(axis=0)
    dead_nodes = [node_names[j] for j in np.flatnonzero(~live)]
    fully_scored = ~np.isnan(Y_score).any(axis=0)
    partial_nodes = [node_names[j] for j in np.flatnonzero(live & ~fully_scored)]
    reported_names = [node_names[j] for j in np.flatnonzero(fully_scored)]
    Y_true_c = Y[:, fully_scored]
    Y_score_c = Y_score[:, fully_scored]
    reported_per_node = {name: per_node[name] for name in reported_names}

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
        pred = predicted_sets(Y_score_c, reported_names, hierarchical_threshold)
        hierarchical = {
            "threshold": hierarchical_threshold,
            "note": (
                "ontology-aware summary reported beside separate class and "
                "superclass endpoints; see code/ml/methods.md"
            ),
            **hierarchical_prf(truth_sets, pred),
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
        selection=selection,
        skipped=skipped,
        fold_summary=folds.summary(),
    )


def skip_report(result: EvaluationResult) -> Dict[str, Any]:
    """Counts and reasons for every fit that did not produce a prediction.

    Surfaced in the results summary because a silent skip rate is a correctness
    hazard at this sample size (spec H2).
    """
    reasons: Dict[str, int] = {}
    nodes: Dict[str, int] = {}
    for item in result.skipped:
        key = str(item["reason"]).split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
        nodes[item["node"]] = nodes.get(item["node"], 0) + 1
    return {
        "total_skipped_fits": len(result.skipped),
        "by_reason": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "worst_nodes": dict(
            sorted(nodes.items(), key=lambda kv: -kv[1])[:10]
        ),
    }


def subset_report(
    result: EvaluationResult,
    mask: np.ndarray,
    *,
    name: str,
    description: str = "",
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> Dict[str, Any]:
    """Re-aggregate existing out-of-fold scores over a subset of enzymes.

    Nothing is refit. The scores are the ones the fold structure already
    produced, so a subset report cannot be a second bite at the model -- it only
    asks how the same predictions look on a named group of enzymes.

    This is how the OG-orphan subset is reported: enzymes that are the only
    characterized member of their orthogroup, and so have no characterized
    ortholog anywhere in the database rather than merely none after their fold
    removes it. FuncPred-OG has nothing to transfer for them in production, not
    just under cross-validation.

    Per-node metrics are deliberately omitted. On a subset this small most nodes
    carry zero or one positive, and a per-node AUPR table would invite reading
    noise as signal.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != result.Y_true.shape[0]:
        raise ValueError(
            f"mask covers {mask.shape[0]} enzymes, results cover "
            f"{result.Y_true.shape[0]}."
        )

    Y_true = result.Y_true[mask]
    Y_score = result.Y_score[mask]
    complete = ~np.isnan(Y_score).any(axis=1)
    Y_true_c, Y_score_c = Y_true[complete], Y_score[complete]

    payload: Dict[str, Any] = {
        "name": name,
        "description": description,
        "n_enzymes": int(mask.sum()),
        "n_enzymes_complete": int(complete.sum()),
        "n_positives": int(Y_true.sum()),
    }
    if complete.sum() == 0:
        payload["note"] = "no enzyme in this subset has a complete score vector"
        return payload

    per_node = {
        node: node_metrics(Y_true_c[:, j], Y_score_c[:, j])
        for j, node in enumerate(result.node_names)
    }
    payload.update(aggregate_node_metrics(per_node))
    payload.update(micro_metrics(Y_true_c, Y_score_c))
    for k in k_values:
        payload.update(precision_recall_at_k(Y_true_c, Y_score_c, k))
    return payload


def evaluate_holdout(
    fitted_models: Dict[str, Any],
    X_holdout: np.ndarray,
    label_space: LabelSpace,
    *,
    task: str,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> EvaluationResult:
    """Single-shot held-out evaluation against already-fitted models.

    Deliberately unable to tune: it takes fitted estimators and returns numbers.
    Any selection against the held-out set would be the same test-set-informed
    selection the revision exists to remove, so there is no code path for it.
    """
    node_names = list(label_space.node_names)
    Y = label_space.Y
    Y_score = np.full(Y.shape, np.nan, dtype=float)
    per_node: Dict[str, Dict[str, Any]] = {}
    missing: List[Dict[str, Any]] = []

    for j, node in enumerate(node_names):
        model = fitted_models.get(node)
        if model is None:
            missing.append({"node": node, "reason": "no_fitted_model"})
            continue
        proba = model.predict_proba(X_holdout)
        classes = list(getattr(model, "classes_", [0, 1]))
        col = classes.index(1) if 1 in classes else proba.shape[1] - 1
        Y_score[:, j] = proba[:, col]
        per_node[node] = node_metrics(Y[:, j], Y_score[:, j])

    complete = ~np.isnan(Y_score).any(axis=1)
    Y_true_c, Y_score_c = Y[complete], Y_score[complete]

    ranking: Dict[str, Any] = {}
    for k in k_values:
        ranking.update(precision_recall_at_k(Y_true_c, Y_score_c, k))

    return EvaluationResult(
        task=task,
        node_names=node_names,
        Y_true=Y,
        Y_score=Y_score,
        per_node=per_node,
        aggregates={
            **aggregate_node_metrics(per_node),
            **micro_metrics(Y_true_c, Y_score_c),
            "n_enzymes_complete": int(complete.sum()),
        },
        ranking=ranking,
        skipped=missing,
        fold_summary={"scheme": "holdout_single_shot"},
    )


def _fit_final_node(
    spec: ModelSpec,
    X: np.ndarray,
    y: np.ndarray,
    cv: Optional[List[Tuple[np.ndarray, np.ndarray]]],
    scoring: str,
) -> Optional[Any]:
    """Refit one node on all rows, tuning on ``cv``. None if the node is single-class."""
    if np.unique(y).size < 2:
        return None
    estimator = clone(spec.pipeline)
    with warnings.catch_warnings():
        # Same three suppressions as the outer path, and for the same reasons:
        # invalid grid points, empty-positive inner folds and non-convergence are
        # all real conditions here, and the traceback flood buries the run.
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FitFailedWarning)
        warnings.filterwarnings("ignore", message="No positive class found in y_true")
        if cv is not None and spec.param_grid:
            search = GridSearchCV(
                estimator,
                spec.param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                refit=True,
                error_score=np.nan,
            )
            search.fit(X, y)
            return search.best_estimator_
        estimator.fit(X, y)
        return estimator


def fit_final_models(
    spec: ModelSpec,
    X: np.ndarray,
    label_space: LabelSpace,
    folds: FoldSet,
    *,
    inner_splits: int = 5,
    scoring: str = "average_precision",
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """Refit one estimator per node on all data, tuning on group-aware folds.

    These models exist to score the held-out partition. Tuning still runs on
    group-aware folds -- refitting on everything is about using all the data, not
    about relaxing the splitter.

    ``inner_splits`` is honoured, which it previously was not: this searched on
    ``folds.as_cv()``, the entire outer fold list, at ``n_jobs=1``. Under the
    temporal config that is 162 folds x 216 grid points serially per node --
    measured at 33 min/node, so ~26 h for the 48 acceptor nodes on one core. The
    inner folds are built once over all rows, since unlike the outer path there
    is no training block to slice; ``n_jobs`` then parallelises across nodes, the
    same grain and for the same reason as :func:`evaluate`.
    """
    assert_no_class_weight(spec)
    X = np.asarray(X)
    spec = spec.with_layers(X.shape[1] if X.ndim == 3 else 1)
    X = materialize_fixed_representation(spec, X)

    node_names = list(label_space.node_names)
    cv: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    if spec.param_grid:
        # Every row is training data here, so the inner split spans all of them.
        # A raised ValueError means too few groups to tune at all, which is a
        # configuration error and surfaces rather than silently pinning the grid.
        cv = inner_folds(np.arange(X.shape[0]), folds.groups, n_splits=inner_splits)

    estimators: List[Optional[Any]] = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_final_node)(spec, X, label_space.Y[:, j], cv, scoring)
        for j in range(len(node_names))
    )

    return {
        node: est
        for node, est in zip(node_names, estimators)
        if est is not None
    }


__all__ = [
    "DEFAULT_K_VALUES",
    "EvaluationResult",
    "NodeOutcome",
    "evaluate",
    "evaluate_holdout",
    "evaluate_node",
    "fit_final_models",
    "materialize_fixed_representation",
    "skip_report",
    "subset_report",
]
