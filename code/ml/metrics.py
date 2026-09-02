#!/usr/bin/env python3
"""
metrics.py

Metrics for the two declared tasks.

Three rules the reviews make non-negotiable:

- **AUPR is never reported bare.** Its baseline is class prevalence, not 0.5, so
  every AUPR carries the prevalence it should be read against. An AUPR of 0.74
  against a 0.11 baseline and one of 0.90 against a 0.54 baseline are not
  comparable, and the submitted version let the second stand in for overall
  accuracy (R2/R3 comment 7).
- **Macro alongside micro and weighted.** Weighted aggregation is dominated by
  well-populated classes and hides minority-class failure, and the minority
  classes are of equal biological interest.
- **Hierarchy-aware and resolution-specific metrics are complementary.** Class
  and superclass node-level endpoints remain explicit, while hierarchical
  precision/recall/F1 is the declared ontology-aware summary. It is derived
  from the published ontology, never from a confusion matrix.

MCC sits alongside AUPR rather than replacing it. AUPR is threshold-free and
prevalence-referenced; MCC is a single-threshold summary whose no-skill value is
0 at *any* prevalence, so it is the one number here that needs no baseline
printed beside it. The cost is that it requires a threshold, and a threshold
chosen to maximise it is selection on the same scores being reported. Both
values are therefore emitted under names that say which is which: ``mcc`` at the
declared 0.5 operating point, and ``mcc_max`` (with its threshold) as an
explicitly in-sample ceiling that is a diagnostic, never a reported result.

The hierarchical metric compares ancestor-closed *sets*. The true set comes
straight from the label matrix -- which is already closed -- so no schema
expansion happens here and a conditional (multi-parent) edge can never award
credit. See hierarchy.py.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-12


def _bootstrap_draw_provenance(
    *,
    random_state: int,
    unique_groups: np.ndarray,
    sampled_group_indices: Sequence[np.ndarray],
    paired: bool,
) -> Dict[str, Any]:
    """Return a compact, stable audit record for a group-bootstrap stream.

    A seed is enough to reproduce a stream only when the population and draw
    procedure are also fixed.  The digest commits to both the ordered LOUGO
    groups and every sampled group index without bloating a result JSON with
    thousands of draws.  ``np.unique`` supplies the canonical group order.
    """
    digest = hashlib.sha256()
    digest.update(b"funcpred-group-bootstrap-v1\0")
    digest.update(
        json.dumps(
            [str(group) for group in unique_groups],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for indices in sampled_group_indices:
        digest.update(np.asarray(indices, dtype="<i8").tobytes())
    return {
        "rng": "numpy.random.Generator(PCG64)",
        "seed": int(random_state),
        "draw_digest_sha256": digest.hexdigest(),
        "draw_population_order": "np.unique(groups)",
        "draws_shared_across_arms": bool(paired),
        "draws_shared_across_metrics": True,
    }


@dataclass(frozen=True)
class GroupBootstrapDraws:
    """Canonical materialized LOUGO group-bootstrap draws.

    ``sampled_group_indices`` preserves the ordered group draws used by the
    primary evaluation bootstrap. ``weights`` is the equivalent group-count
    representation used by calibration statistics that can be aggregated
    without reconstructing enzyme rows.
    """

    unique_groups: np.ndarray
    group_index: np.ndarray
    sampled_group_indices: np.ndarray
    weights: np.ndarray
    provenance: Dict[str, Any]


def make_group_bootstrap_draws(
    groups: Sequence[Any],
    *,
    n_boot: int = 2000,
    random_state: int = 0,
    paired: bool = False,
) -> GroupBootstrapDraws:
    """Materialize the project's canonical independent-group bootstrap.

    This is the single source of group draws for model-evaluation and
    calibration intervals. It deliberately retains the historical
    ``default_rng(...).choice(unique_groups, ...)`` stream so existing primary
    evaluation results and their provenance digests do not change.
    """

    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.size == 0:
        raise ValueError("groups must be a non-empty one-dimensional sequence.")
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")

    unique_groups, group_index = np.unique(groups, return_inverse=True)
    index_by_group = {group: index for index, group in enumerate(unique_groups)}
    rng = np.random.default_rng(random_state)
    sampled_group_indices: List[np.ndarray] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=unique_groups.size, replace=True)
        sampled_group_indices.append(
            np.asarray(
                [index_by_group[group] for group in sampled], dtype=np.int64
            )
        )

    sampled_matrix = np.stack(sampled_group_indices)
    weights = np.zeros((n_boot, unique_groups.size), dtype=np.int64)
    np.add.at(
        weights,
        (np.arange(n_boot, dtype=np.int64)[:, None], sampled_matrix),
        1,
    )
    provenance = _bootstrap_draw_provenance(
        random_state=random_state,
        unique_groups=unique_groups,
        sampled_group_indices=sampled_group_indices,
        paired=paired,
    )
    return GroupBootstrapDraws(
        unique_groups=unique_groups,
        group_index=group_index,
        sampled_group_indices=sampled_matrix,
        weights=weights,
        provenance=provenance,
    )


#: The operating point MCC is reported at. Declared, not searched: 0.5 is the
#: decision boundary the classifiers are fit to, and it is the threshold a
#: deployed model would use absent a stated policy.
DECLARED_THRESHOLD = 0.5

#: Grid for the MCC ceiling. Matches ``calibration.threshold_sweep`` so the two
#: can be read against each other.
MCC_THRESHOLDS: Tuple[float, ...] = tuple(
    float(t) for t in np.round(np.arange(0.05, 1.0, 0.05), 2)
)


# -- per-node ------------------------------------------------------------


def matthews(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews correlation coefficient from a binary prediction vector.

    Computed directly rather than via sklearn so that the degenerate case --
    a prediction vector that is all one class, which is common here at 0.5 on a
    rare node -- returns 0.0 quietly instead of warning inside a joblib worker.
    Zero is the correct value: a constant predictor has no correlation with the
    truth, which is exactly what the metric should say.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    tn = float(np.sum((y_pred == 0) & (y_true == 0)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator < EPS:
        return 0.0
    return float((tp * tn - fp * fn) / denominator)


def mcc_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> float:
    """MCC when scores at or above ``threshold`` are called positive."""
    return matthews(y_true, np.asarray(y_score, dtype=float) >= threshold)


def best_mcc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: Sequence[float] = MCC_THRESHOLDS,
) -> Tuple[float, Optional[float]]:
    """The largest MCC over ``thresholds``, and the threshold that gave it.

    In-sample by construction: the threshold is chosen on the same scores the
    value is read from. Reported only as a ceiling, and never as the operating
    point -- see the module docstring.
    """
    best_value = -2.0
    best_threshold: Optional[float] = None
    for threshold in thresholds:
        value = mcc_at_threshold(y_true, y_score, threshold)
        if value > best_value:
            best_value, best_threshold = value, float(threshold)
    if best_threshold is None:
        return 0.0, None
    return best_value, best_threshold


def node_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold_metrics: bool = True,
) -> Dict[str, Any]:
    """AUPR (with its prevalence baseline), AUROC, MCC and support for one node.

    ``threshold_metrics=False`` omits the MCC fields.  The charter's 2026-08-08
    amendment splits the score branches: rank-based and threshold-free metrics
    are computed from direct out-of-fold scores, while MCC at the declared
    operating threshold belongs to the cross-fitted calibrated, hierarchy-
    consistent branch.  Comparing a fixed 0.5 threshold against an uncalibrated
    decision function is not a meaningful statistic, so callers passing raw
    scores must turn these off rather than emit a number nobody may use.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = int(y_true.size)
    positives = int(y_true.sum())
    prevalence = positives / n if n else 0.0

    out: Dict[str, Any] = {
        "n": n,
        "positives": positives,
        "negatives": n - positives,
        "prevalence": round(prevalence, 6),
        "aupr": None,
        "aupr_baseline": round(prevalence, 6),
        "aupr_lift": None,
        "auroc": None,
    }
    if threshold_metrics:
        out.update(
            {
                "mcc": None,
                "mcc_threshold": DECLARED_THRESHOLD,
                "mcc_max": None,
                "mcc_max_threshold": None,
            }
        )
    if positives == 0 or positives == n:
        out["reason"] = "single_class"
        return out

    aupr = float(average_precision_score(y_true, y_score))
    out["aupr"] = aupr
    out["auroc"] = float(roc_auc_score(y_true, y_score))
    out["aupr_lift"] = round(aupr / prevalence, 4) if prevalence > 0 else None
    if threshold_metrics:
        out["mcc"] = mcc_at_threshold(y_true, y_score, DECLARED_THRESHOLD)
        ceiling, at_threshold = best_mcc(y_true, y_score)
        out["mcc_max"] = ceiling
        out["mcc_max_threshold"] = at_threshold
    return out


def aggregate_node_metrics(
    per_node: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Macro, weighted and prevalence-weighted-baseline aggregates.

    Micro aggregation lives in :func:`micro_metrics`, which needs the raw
    prediction pool rather than per-node summaries.
    """
    usable = {
        name: m
        for name, m in per_node.items()
        if m.get("aupr") is not None and m.get("positives", 0) > 0
    }
    if not usable:
        return {
            "n_nodes": 0,
            "macro_aupr": None,
            "weighted_aupr": None,
            "macro_mcc": None,
        }

    names = sorted(usable)
    aupr = np.array([usable[n]["aupr"] for n in names], dtype=float)
    auroc = np.array(
        [usable[n]["auroc"] if usable[n]["auroc"] is not None else np.nan for n in names]
    )
    support = np.array([usable[n]["positives"] for n in names], dtype=float)
    baseline = np.array([usable[n]["prevalence"] for n in names], dtype=float)
    weights = support / support.sum()

    # Same node set as macro AUPR, so the two aggregates share a denominator and
    # a run's MCC and AUPR always refer to the same labels.
    mcc = np.array(
        [usable[n]["mcc"] if usable[n].get("mcc") is not None else np.nan for n in names]
    )
    mcc_max = np.array(
        [
            usable[n]["mcc_max"] if usable[n].get("mcc_max") is not None else np.nan
            for n in names
        ]
    )

    return {
        "n_nodes": len(names),
        "macro_aupr": float(np.mean(aupr)),
        "macro_aupr_baseline": float(np.mean(baseline)),
        "weighted_aupr": float(np.sum(aupr * weights)),
        "weighted_aupr_baseline": float(np.sum(baseline * weights)),
        "macro_auroc": float(np.nanmean(auroc)),
        # No baseline key: a no-skill MCC is 0 at every prevalence, which is the
        # reason it is worth carrying next to AUPR.
        "macro_mcc": float(np.nanmean(mcc)) if not np.all(np.isnan(mcc)) else None,
        "macro_mcc_threshold": DECLARED_THRESHOLD,
        "macro_mcc_max": (
            float(np.nanmean(mcc_max)) if not np.all(np.isnan(mcc_max)) else None
        ),
        "weighted_mcc": (
            float(np.nansum(mcc * weights)) if not np.all(np.isnan(mcc)) else None
        ),
        "total_positives": int(support.sum()),
    }


def micro_metrics(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    *,
    threshold_metrics: bool = True,
) -> Dict[str, Any]:
    """Micro-averaged AUPR, AUROC and MCC over the pooled (enzyme, node) pairs.

    Every quantity :func:`node_metrics` computes for one node, computed once on
    the flattened pool, so micro and macro are the same measurements under a
    different average rather than two different metric families.
    """
    y_true = np.asarray(Y_true, dtype=int).ravel()
    y_score = np.asarray(Y_score, dtype=float).ravel()
    return {
        "micro_" + k: v
        for k, v in node_metrics(
            y_true, y_score, threshold_metrics=threshold_metrics
        ).items()
    }


def aggregate_over_columns(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    node_names: Sequence[str],
    columns: Sequence[int],
    *,
    prefix: str = "",
    threshold_metrics: bool = True,
) -> Dict[str, Any]:
    """Macro and micro aggregates restricted to a subset of label columns.

    The one path for "these nodes only" questions: an ontology level in the
    depth sweep, the nodes common to every cell of the sensitivity map, the
    viable node set. Nothing is refit -- these are the scores the folds already
    produced, re-averaged over a stated denominator.

    Completeness is resolved *within* the selected columns. Micro pools over
    enzymes scored at every node it averages, and if that were evaluated
    against the full label space then one dead node elsewhere would null a level
    that is itself perfectly well scored.
    """
    columns = list(columns)
    out: Dict[str, Any] = {f"{prefix}n_nodes_selected": len(columns)}
    if not columns:
        return out

    Y_true = np.asarray(Y_true)[:, columns]
    Y_score = np.asarray(Y_score, dtype=float)[:, columns]
    names = [node_names[j] for j in columns]

    # A node enters a reported aggregate only when every row was scored. Partial
    # columns are diagnostics, not a smaller model-dependent estimand.
    fully_scored = ~np.isnan(Y_score).any(axis=0)
    out[f"{prefix}n_nodes_fully_scored"] = int(fully_scored.sum())
    out[f"{prefix}excluded_partial_nodes"] = [
        names[j] for j in np.flatnonzero(~fully_scored)
    ]
    per_node: Dict[str, Dict[str, Any]] = {}
    for j, name in enumerate(names):
        if not fully_scored[j]:
            continue
        per_node[name] = node_metrics(
            Y_true[:, j], Y_score[:, j], threshold_metrics=threshold_metrics
        )

    Y_true = Y_true[:, fully_scored]
    Y_score = Y_score[:, fully_scored]
    aggregates = dict(aggregate_node_metrics(per_node))
    if fully_scored.any():
        aggregates.update(
            micro_metrics(Y_true, Y_score, threshold_metrics=threshold_metrics)
        )
        aggregates["n_enzymes_complete"] = int(Y_true.shape[0])
    else:
        aggregates["micro_reason"] = "no_fully_scored_nodes"
        aggregates["n_enzymes_complete"] = 0

    out.update({f"{prefix}{k}": v for k, v in aggregates.items()})
    return out


# -- ranking -------------------------------------------------------------


def precision_recall_at_k(
    Y_true: np.ndarray, Y_score: np.ndarray, k: int
) -> Dict[str, float]:
    """Precision@k, recorded-label Recall@k and hit-rate@k per enzyme.

    Recall uses the positive labels present in ``Y_true`` as its denominator.
    It is biological recall only when that label set came from an exhaustive
    functional screen; literature-derived annotation matrices generally do not
    satisfy that condition.  Keep the metric for diagnostics, but label the
    estimand explicitly in reporting built from incompletely observed labels.

    Hit-rate@k -- did any of the top k match -- is the metric the manuscript
    reported. It is the most forgiving of the three and says nothing about how
    many true labels were recovered, so all three are reported together
    (R2/R3 minor comment 8).
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score = np.asarray(Y_score, dtype=float)
    n, n_nodes = Y_true.shape
    k = min(k, n_nodes)

    precisions: List[float] = []
    recalls: List[float] = []
    hits: List[float] = []
    for i in range(n):
        truth = Y_true[i]
        n_true = int(truth.sum())
        if n_true == 0:
            continue  # an enzyme with no labels cannot be ranked against
        top = np.argsort(-Y_score[i], kind="stable")[:k]
        n_hit = int(truth[top].sum())
        precisions.append(n_hit / k)
        recalls.append(n_hit / n_true)
        hits.append(1.0 if n_hit > 0 else 0.0)

    if not precisions:
        return {f"precision_at_{k}": 0.0, f"recall_at_{k}": 0.0, f"hit_rate_at_{k}": 0.0}
    return {
        f"precision_at_{k}": float(np.mean(precisions)),
        f"recall_at_{k}": float(np.mean(recalls)),
        f"hit_rate_at_{k}": float(np.mean(hits)),
        f"n_evaluated_at_{k}": len(precisions),
    }


# -- hierarchical -------------------------------------------------------


def hierarchical_prf(
    true_sets: Sequence[Set[str]], pred_sets: Sequence[Set[str]]
) -> Dict[str, float]:
    """Hierarchical precision / recall / F1 over ancestor-closed label sets.

    Kiritchenko et al. 2006. Callers provide ancestor-closed sets: truth is
    closed by construction, while thresholded predictions are expanded for the
    metric only. This remains DAG-safe because an ancestor *set* needs no unique
    path.

    Reported beside the separate class and superclass endpoints. This is the
    declared ontology-aware replacement for label merging: it credits shared
    ancestors without the circularity of merging labels chosen from a confusion
    matrix. See Kiritchenko et al. 2006 (DOI: 10.1007/11766247_34) and the
    hierarchy policy in ``code/ml/methods.md``.
    """
    if len(true_sets) != len(pred_sets):
        raise ValueError("true_sets and pred_sets differ in length.")
    overlap = 0
    n_pred = 0
    n_true = 0
    for truth, pred in zip(true_sets, pred_sets):
        overlap += len(truth & pred)
        n_pred += len(pred)
        n_true += len(truth)
    precision = overlap / n_pred if n_pred else 0.0
    recall = overlap / n_true if n_true else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "hierarchical_precision": float(precision),
        "hierarchical_recall": float(recall),
        "hierarchical_f1": float(f1),
        "n_enzymes": len(true_sets),
    }


def predicted_sets(
    Y_score: np.ndarray, node_names: Sequence[str], threshold: float
) -> List[Set[str]]:
    """Threshold scores into per-enzyme predicted label sets."""
    Y_score = np.asarray(Y_score, dtype=float)
    return [
        {node_names[j] for j in np.flatnonzero(row >= threshold)} for row in Y_score
    ]


def ancestor_closed_predicted_sets(
    Y_score: np.ndarray,
    node_names: Sequence[str],
    threshold: float,
    ancestors: Mapping[str, Set[str]],
) -> List[Set[str]]:
    """Return thresholded calls with ancestors added for a metric only.

    This is deliberately set logic, not score post-processing: an ancestor's
    score is never raised and the expanded ancestors are not model calls.  It
    supplies the logically implied label set required by hierarchical PRF while
    preserving the independent per-node prediction outputs used everywhere
    else.
    """
    allowed = set(node_names)
    out: List[Set[str]] = []
    for calls in predicted_sets(Y_score, node_names, threshold):
        closed = set(calls)
        stack = list(calls)
        while stack:
            node = stack.pop()
            for ancestor in ancestors.get(node, set()):
                if ancestor in allowed and ancestor not in closed:
                    closed.add(ancestor)
                    stack.append(ancestor)
        out.append(closed)
    return out


# -- uncertainty ---------------------------------------------------------


def bootstrap_ci(
    values: np.ndarray,
    statistic,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    random_state: int = 0,
) -> Dict[str, float]:
    """Legacy percentile bootstrap CI, resampling enzymes rather than folds.

    Retained for exploratory single-arm utilities. It is not the frozen final
    uncertainty procedure: charter results resample the independent evaluation
    group and include both macro- and micro-AUPR and hierarchy/ranking metrics.
    """
    rng = np.random.default_rng(random_state)
    values = np.asarray(values)
    n = values.shape[0]
    if n == 0:
        return {"point": float("nan"), "lower": float("nan"), "upper": float("nan")}
    point = float(statistic(values))
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            draws[b] = statistic(values[idx])
        except Exception:
            draws[b] = np.nan
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return {"point": point, "lower": float("nan"), "upper": float("nan")}
    return {
        "point": point,
        "lower": float(np.percentile(finite, 100 * alpha / 2)),
        "upper": float(np.percentile(finite, 100 * (1 - alpha / 2))),
        "n_boot": int(finite.size),
    }


def bootstrap_hit_rate(
    Y_true: np.ndarray, Y_score: np.ndarray, k: int, **kwargs
) -> Dict[str, float]:
    """Bootstrap CI for hit-rate@k, resampling enzymes."""
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score = np.asarray(Y_score, dtype=float)
    index = np.arange(Y_true.shape[0])

    def statistic(rows: np.ndarray) -> float:
        return precision_recall_at_k(Y_true[rows], Y_score[rows], k)[f"hit_rate_at_{k}"]

    return bootstrap_ci(index, statistic, **kwargs)


def _macro_aupr_over(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    columns: Sequence[int],
    rows: np.ndarray,
) -> Tuple[float, List[int]]:
    """Macro AUPR over ``columns`` on ``rows``, and the columns that survived.

    A column survives only if the selected rows score it under *this* arm and
    are two-class there. The caller intersects the survivors across arms; this
    function must not decide that on its own, or the two arms would be averaged
    over different denominators.
    """
    kept: List[int] = []
    values: List[float] = []
    for j in columns:
        y = Y_true[rows, j]
        s = Y_score[rows, j]
        scored = ~np.isnan(s)
        if scored.sum() == 0:
            continue
        y, s = y[scored], s[scored]
        positives = int(y.sum())
        if positives == 0 or positives == y.size:
            continue
        kept.append(j)
        values.append(float(average_precision_score(y, s)))
    if not values:
        return float("nan"), []
    return float(np.mean(values)), kept


def paired_group_bootstrap_macro_aupr(
    Y_true: np.ndarray,
    Y_score_a: np.ndarray,
    Y_score_b: np.ndarray,
    groups: Sequence[Any],
    columns: Sequence[int],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Paired bootstrap of macro-AUPR(A) - macro-AUPR(B), resampling **groups**.

    The evaluation group -- the orthogroup-union block that leave-one-group-out
    holds out -- is the resampling unit, not the enzyme. Enzymes within a group
    are not independent draws from BAHD sequence space; that is the whole reason
    the group is the fold unit, and a bootstrap that resampled enzymes would
    quietly reassert the independence the split structure was built to deny.

    Both arms are scored on the identical resampled rows and the identical
    surviving node set, so the difference is paired at every level: the same
    enzymes, the same folds, the same labels.

    **The declared degeneracy rule.** Resampling groups will sometimes produce a
    draw in which a rare node has no positives left, and average precision is
    undefined there. Such a node is dropped *from both arms* for that draw only,
    and the draw still contributes. The alternatives are both worse: discarding
    the whole draw would throw away most of the sample at these prevalences, and
    scoring a degenerate node as zero would invent a difference where the data
    have nothing to say. The cost is that the per-draw denominator varies, so
    ``node_retention`` reports how often each node survived and
    ``mean_nodes_per_draw`` reports the average denominator. Read the interval
    against those, and treat a node retained in only a small fraction of draws
    as a node the interval is barely informed by.

    The point estimate is computed once on the observed data over the full
    ``columns`` set, not as the mean of the draws.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score_a = np.asarray(Y_score_a, dtype=float)
    Y_score_b = np.asarray(Y_score_b, dtype=float)
    groups = np.asarray(groups)
    columns = list(columns)

    all_rows = np.arange(Y_true.shape[0])
    point_a, kept_a = _macro_aupr_over(Y_true, Y_score_a, columns, all_rows)
    point_b, kept_b = _macro_aupr_over(Y_true, Y_score_b, columns, all_rows)
    observed_columns = sorted(set(kept_a) & set(kept_b))

    # Re-derive both point estimates on the common node set so the reported
    # difference is the difference of the two numbers actually printed.
    point_a, _ = _macro_aupr_over(Y_true, Y_score_a, observed_columns, all_rows)
    point_b, _ = _macro_aupr_over(Y_true, Y_score_b, observed_columns, all_rows)

    bootstrap = make_group_bootstrap_draws(
        groups, n_boot=n_boot, random_state=random_state, paired=True
    )
    unique_groups = bootstrap.unique_groups
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    draws: List[float] = []
    retained = {j: 0 for j in observed_columns}
    denominators: List[int] = []

    for sampled_indices in bootstrap.sampled_group_indices:
        rows = np.concatenate(
            [rows_by_group[unique_groups[index]] for index in sampled_indices]
        )
        _, keep_a = _macro_aupr_over(Y_true, Y_score_a, observed_columns, rows)
        _, keep_b = _macro_aupr_over(Y_true, Y_score_b, observed_columns, rows)
        common = sorted(set(keep_a) & set(keep_b))
        if not common:
            continue
        a, _ = _macro_aupr_over(Y_true, Y_score_a, common, rows)
        b, _ = _macro_aupr_over(Y_true, Y_score_b, common, rows)
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        draws.append(a - b)
        denominators.append(len(common))
        for j in common:
            retained[j] += 1

    result: Dict[str, Any] = {
        "n_groups": int(unique_groups.size),
        "n_enzymes": int(Y_true.shape[0]),
        "n_nodes_requested": len(columns),
        "n_nodes_observed": len(observed_columns),
        "observed_columns": observed_columns,
        "macro_aupr_a": point_a,
        "macro_aupr_b": point_b,
        "difference": point_a - point_b,
        "n_boot_requested": int(n_boot),
        "n_boot_used": len(draws),
        "bootstrap_provenance": bootstrap.provenance,
    }
    if not draws:
        result.update({"lower": float("nan"), "upper": float("nan"), "p_a_le_b": None})
        return result

    array = np.asarray(draws, dtype=float)
    result.update(
        {
            "lower": float(np.percentile(array, 100 * alpha / 2)),
            "upper": float(np.percentile(array, 100 * (1 - alpha / 2))),
            "alpha": alpha,
            # Bootstrap mass at or below zero. A tail proportion, not a p-value:
            # it is not a test of a null and must not be reported as one.
            "p_a_le_b": float(np.mean(array <= 0)),
            "mean_difference_over_draws": float(array.mean()),
            "mean_nodes_per_draw": float(np.mean(denominators)),
            "node_retention": {
                str(j): round(retained[j] / len(draws), 4) for j in observed_columns
            },
        }
    )
    return result


def score_matrix_metric_suite(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    columns: Sequence[int],
    *,
    rows: Optional[np.ndarray] = None,
    coverage: Optional[np.ndarray] = None,
    node_names: Optional[Sequence[str]] = None,
    hierarchy_ancestors: Optional[Mapping[str, Set[str]]] = None,
    k_values: Sequence[int] = (1, 3),
    threshold: float = DECLARED_THRESHOLD,
    include_resolution_metrics: bool = True,
    include_hierarchical: bool = False,
) -> Dict[str, float]:
    """Compute the charter metric family on one fixed set of rows and nodes.

    This is deliberately a pure aggregation function.  It does not fit a model,
    choose a threshold, or modify the score matrix, which lets the exact same
    statistic be used for observed estimates and every group-bootstrap draw.

    ``coverage`` is prediction availability when supplied (for example, at
    least one eligible OG donor).  Otherwise it is the fraction of rows with at
    least one score at or above the declared operating threshold.  The former
    keeps transfer abstention separate from error; the latter is the usual
    selective-classification coverage for a model that scores every row.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_score = np.asarray(Y_score, dtype=float)
    columns = list(columns)
    if Y_true.shape != Y_score.shape:
        raise ValueError("Y_true and Y_score shapes differ.")
    if not columns:
        return {}
    if rows is None:
        rows = np.arange(Y_true.shape[0], dtype=int)
    else:
        rows = np.asarray(rows, dtype=int)

    truth = Y_true[np.ix_(rows, columns)]
    score = Y_score[np.ix_(rows, columns)]
    if np.isnan(score).any():
        raise ValueError(
            "score_matrix_metric_suite requires complete scores on the selected "
            "rows and columns; exclude partial nodes before reporting."
        )

    out: Dict[str, float] = {}
    if include_resolution_metrics:
        macro, kept = _macro_aupr_over(Y_true, Y_score, columns, rows)
        out["macro_aupr"] = macro
        out["n_nodes_macro"] = float(len(kept))
        if kept:
            prevalence = [float(Y_true[rows, j].mean()) for j in kept]
            out["macro_aupr_baseline"] = float(np.mean(prevalence))
            out["macro_auroc"] = float(
                np.mean(
                    [
                        roc_auc_score(Y_true[rows, j], Y_score[rows, j])
                        for j in kept
                    ]
                )
            )

        pooled = truth.ravel()
        if pooled.size and 0 < int(pooled.sum()) < pooled.size:
            out["micro_aupr"] = float(
                average_precision_score(pooled, score.ravel())
            )
            out["micro_aupr_baseline"] = float(pooled.mean())
            out["micro_auroc"] = float(roc_auc_score(pooled, score.ravel()))

        for k in k_values:
            if int(k) <= len(columns):
                out.update(precision_recall_at_k(truth, score, int(k)))

    if coverage is None:
        out["coverage"] = float(np.mean(np.any(score >= threshold, axis=1)))
    else:
        coverage = np.asarray(coverage, dtype=bool)
        if coverage.shape != (Y_true.shape[0],):
            raise ValueError(
                f"coverage has shape {coverage.shape}; expected "
                f"({Y_true.shape[0]},)."
            )
        out["coverage"] = float(np.mean(coverage[rows])) if rows.size else 0.0

    if include_hierarchical:
        if node_names is None or len(node_names) != Y_true.shape[1]:
            raise ValueError(
                "include_hierarchical=True requires one node name per score column."
            )
        selected_names = [node_names[j] for j in columns]
        truth_sets = [
            {selected_names[j] for j in np.flatnonzero(row)} for row in truth
        ]
        pred_sets = ancestor_closed_predicted_sets(
            score, selected_names, threshold, hierarchy_ancestors or {}
        )
        h = hierarchical_prf(truth_sets, pred_sets)
        out.update(
            {
                "hierarchical_precision": h["hierarchical_precision"],
                "hierarchical_recall": h["hierarchical_recall"],
                "hierarchical_f1": h["hierarchical_f1"],
            }
        )
    return out


def _as_replicated_scores(Y_score: np.ndarray) -> np.ndarray:
    """Normalise ``(rows,nodes)`` or ``(replicates,rows,nodes)`` to 3-D."""
    array = np.asarray(Y_score, dtype=float)
    if array.ndim == 2:
        return array[None, :, :]
    if array.ndim != 3:
        raise ValueError(
            "score matrix must be 2-D or replicated 3-D "
            f"(received shape {array.shape})."
        )
    return array


def _as_replicated_coverage(
    coverage: Optional[np.ndarray], n_replicates: int, n_rows: int
) -> Optional[np.ndarray]:
    if coverage is None:
        return None
    array = np.asarray(coverage, dtype=bool)
    if array.ndim == 1:
        if array.shape != (n_rows,):
            raise ValueError(
                f"coverage has shape {array.shape}; expected ({n_rows},)."
            )
        return np.broadcast_to(array, (n_replicates, n_rows))
    if array.shape != (n_replicates, n_rows):
        raise ValueError(
            f"coverage has shape {array.shape}; expected "
            f"({n_replicates}, {n_rows})."
        )
    return array


def _mean_metric_dict(reports: Sequence[Dict[str, float]]) -> Dict[str, float]:
    keys = sorted({key for report in reports for key in report})
    out: Dict[str, float] = {}
    for key in keys:
        values = np.asarray(
            [report.get(key, float("nan")) for report in reports], dtype=float
        )
        finite = values[np.isfinite(values)]
        if finite.size:
            out[key] = float(finite.mean())
    return out


def _interval(values: Sequence[float], alpha: float) -> Dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"lower": None, "upper": None, "n_boot_used": 0}
    return {
        "lower": float(np.percentile(array, 100 * alpha / 2)),
        "upper": float(np.percentile(array, 100 * (1 - alpha / 2))),
        "n_boot_used": int(array.size),
    }


def _bootstrap_arm_reports(
    Y_true: np.ndarray,
    scores: np.ndarray,
    coverage: Optional[np.ndarray],
    rows: np.ndarray,
    columns: Sequence[int],
    *,
    condition_on_coverage: bool,
    node_names: Optional[Sequence[str]],
    hierarchy_ancestors: Optional[Mapping[str, Set[str]]],
    k_values: Sequence[int],
    threshold: float,
    include_resolution_metrics: bool,
    include_hierarchical: bool,
) -> List[Dict[str, float]]:
    reports: List[Dict[str, float]] = []
    for replicate in range(scores.shape[0]):
        selected_rows = rows
        if condition_on_coverage:
            assert coverage is not None
            selected_rows = rows[coverage[replicate, rows]]
            if selected_rows.size == 0:
                continue
        reports.append(
            score_matrix_metric_suite(
                Y_true,
                scores[replicate],
                columns,
                rows=selected_rows,
                coverage=(
                    coverage[replicate] if coverage is not None else None
                ),
                node_names=node_names,
                hierarchy_ancestors=hierarchy_ancestors,
                k_values=k_values,
                threshold=threshold,
                include_resolution_metrics=include_resolution_metrics,
                include_hierarchical=include_hierarchical,
            )
        )
    return reports


def _evaluate_group_bootstrap_draw(
    Y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: Optional[np.ndarray],
    cov_a: Optional[np.ndarray],
    cov_b: Optional[np.ndarray],
    rows: np.ndarray,
    observed_columns: Sequence[int],
    *,
    condition_on_coverage: bool,
    node_names: Optional[Sequence[str]],
    hierarchy_ancestors: Optional[Mapping[str, Set[str]]],
    k_values: Sequence[int],
    threshold: float,
    include_resolution_metrics: bool,
    include_hierarchical: bool,
) -> Tuple[
    Dict[str, float],
    Optional[Dict[str, float]],
    List[int],
    Dict[int, int],
]:
    """Evaluate one already-sampled group draw in an independent worker."""
    local_denominators: List[int] = []
    local_retention = {j: 0 for j in observed_columns}

    if condition_on_coverage:
        assert cov_a is not None
        for replicate in range(scores_a.shape[0]):
            conditional_rows = rows[cov_a[replicate, rows]]
            macro_columns = [
                j
                for j in observed_columns
                if conditional_rows.size
                and 0
                < int(Y_true[conditional_rows, j].sum())
                < conditional_rows.size
            ]
            local_denominators.append(len(macro_columns))
            for j in macro_columns:
                local_retention[j] += 1
    else:
        macro_columns = [
            j
            for j in observed_columns
            if 0 < int(Y_true[rows, j].sum()) < rows.size
        ]
        local_denominators.append(len(macro_columns))
        for j in macro_columns:
            local_retention[j] += 1

    shared = {
        "condition_on_coverage": condition_on_coverage,
        "node_names": node_names,
        "hierarchy_ancestors": hierarchy_ancestors,
        "k_values": k_values,
        "threshold": threshold,
        "include_resolution_metrics": include_resolution_metrics,
        "include_hierarchical": include_hierarchical,
    }
    report_a = _mean_metric_dict(
        _bootstrap_arm_reports(
            Y_true, scores_a, cov_a, rows, observed_columns, **shared
        )
    )
    report_b = (
        _mean_metric_dict(
            _bootstrap_arm_reports(
                Y_true, scores_b, cov_b, rows, observed_columns, **shared
            )
        )
        if scores_b is not None
        else None
    )
    return report_a, report_b, local_denominators, local_retention


def group_bootstrap_metrics(
    Y_true: np.ndarray,
    Y_score_a: np.ndarray,
    groups: Sequence[Any],
    columns: Sequence[int],
    *,
    Y_score_b: Optional[np.ndarray] = None,
    coverage_a: Optional[np.ndarray] = None,
    coverage_b: Optional[np.ndarray] = None,
    node_names: Optional[Sequence[str]] = None,
    hierarchy_ancestors: Optional[Mapping[str, Set[str]]] = None,
    k_values: Sequence[int] = (1, 3),
    threshold: float = DECLARED_THRESHOLD,
    include_resolution_metrics: bool = True,
    include_hierarchical: bool = False,
    condition_on_coverage: bool = False,
    n_boot: int = 2000,
    alpha: float = 0.05,
    random_state: int = 0,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """Absolute and paired percentile intervals from a group bootstrap.

    Scores may be a single matrix or repeated annotation-sparsity matrices.
    With repeated matrices, the statistic in each group draw is the mean over
    the predeclared sparsity replicates.  This keeps annotation masking as the
    simulation and the independent-group bootstrap as the uncertainty
    procedure, instead of pretending that replicate events are independent
    enzymes.

    When ``Y_score_b`` is supplied, every arm and difference uses the same
    sampled groups, rows, nodes, and sparsity replicate.  Macro-AUPR drops a
    node from both arms whenever that node is single-class in a draw.  Micro
    AUPR continues to pool all declared columns in that draw.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    groups = np.asarray(groups)
    columns = list(columns)
    scores_a = _as_replicated_scores(Y_score_a)
    if scores_a.shape[1:] != Y_true.shape:
        raise ValueError(
            f"Y_score_a has shape {scores_a.shape}; truth has shape {Y_true.shape}."
        )
    if groups.shape != (Y_true.shape[0],):
        raise ValueError(
            f"groups has shape {groups.shape}; expected ({Y_true.shape[0]},)."
        )

    scores_b: Optional[np.ndarray] = None
    if Y_score_b is not None:
        scores_b = _as_replicated_scores(Y_score_b)
        if scores_b.shape[1:] != Y_true.shape:
            raise ValueError(
                f"Y_score_b has shape {scores_b.shape}; truth has shape {Y_true.shape}."
            )
        if scores_b.shape[0] == 1 and scores_a.shape[0] > 1:
            scores_b = np.broadcast_to(scores_b, scores_a.shape)
        elif scores_a.shape[0] == 1 and scores_b.shape[0] > 1:
            scores_a = np.broadcast_to(scores_a, scores_b.shape)
        elif scores_a.shape[0] != scores_b.shape[0]:
            raise ValueError("The two arms have different replicate counts.")

    n_replicates, n_rows, _ = scores_a.shape
    cov_a = _as_replicated_coverage(coverage_a, n_replicates, n_rows)
    cov_b = _as_replicated_coverage(coverage_b, n_replicates, n_rows)
    if condition_on_coverage and cov_a is None:
        raise ValueError("condition_on_coverage=True requires coverage_a.")
    if condition_on_coverage and scores_b is not None and cov_b is None:
        raise ValueError(
            "condition_on_coverage=True with two arms requires coverage_b."
        )

    # Missing scores are an availability outcome at the row level, not a reason
    # for arms to be averaged over different label denominators.  Final reports
    # therefore use only columns complete in every replicate and every arm and
    # expose any excluded column explicitly.
    complete = np.all(np.isfinite(scores_a), axis=(0, 1))
    if scores_b is not None:
        complete &= np.all(np.isfinite(scores_b), axis=(0, 1))
    observed_columns = [j for j in columns if complete[j]]
    excluded_columns = [j for j in columns if not complete[j]]
    if not observed_columns:
        raise ValueError("No requested label column is complete in every arm.")

    all_rows = np.arange(n_rows, dtype=int)

    report_kwargs = {
        "condition_on_coverage": condition_on_coverage,
        "node_names": node_names,
        "hierarchy_ancestors": hierarchy_ancestors,
        "k_values": k_values,
        "threshold": threshold,
        "include_resolution_metrics": include_resolution_metrics,
        "include_hierarchical": include_hierarchical,
    }
    point_a = _mean_metric_dict(
        _bootstrap_arm_reports(
            Y_true, scores_a, cov_a, all_rows, observed_columns, **report_kwargs
        )
    )
    point_b = (
        _mean_metric_dict(
            _bootstrap_arm_reports(
                Y_true,
                scores_b,
                cov_b,
                all_rows,
                observed_columns,
                **report_kwargs,
            )
        )
        if scores_b is not None
        else None
    )

    if n_jobs == 0:
        raise ValueError("n_jobs must be nonzero.")

    bootstrap = make_group_bootstrap_draws(
        groups,
        n_boot=n_boot,
        random_state=random_state,
        paired=scores_b is not None,
    )
    unique_groups = bootstrap.unique_groups
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    # Materialise every group draw in the parent process.  Besides making the
    # expensive metric suites parallelisable, this preserves the exact random
    # stream and draw order used by the former serial loop.
    bootstrap_rows = []
    for sampled_indices in bootstrap.sampled_group_indices:
        bootstrap_rows.append(
            np.concatenate(
                [rows_by_group[unique_groups[index]] for index in sampled_indices]
            )
        )

    # joblib returns results in submission order.  The parent therefore reduces
    # draws in the same order as the old serial implementation, keeping numeric
    # results deterministic while allowing the independent draws to use the
    # requested CPU allocation.
    draw_results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_evaluate_group_bootstrap_draw)(
            Y_true,
            scores_a,
            scores_b,
            cov_a,
            cov_b,
            rows,
            observed_columns,
            **report_kwargs,
        )
        for rows in bootstrap_rows
    )

    draws_a: Dict[str, List[float]] = defaultdict(list)
    draws_b: Dict[str, List[float]] = defaultdict(list)
    draws_delta: Dict[str, List[float]] = defaultdict(list)
    retention = {j: 0 for j in observed_columns}
    macro_denominators: List[int] = []

    for report_a, report_b, denominators, retained in draw_results:
        macro_denominators.extend(denominators)
        for j, count in retained.items():
            retention[j] += count
        for key, value in report_a.items():
            if np.isfinite(value):
                draws_a[key].append(float(value))
        if report_b is not None:
            for key, value in report_b.items():
                if np.isfinite(value):
                    draws_b[key].append(float(value))
            for key in sorted(set(report_a) & set(report_b)):
                a_value, b_value = report_a[key], report_b[key]
                if np.isfinite(a_value) and np.isfinite(b_value):
                    draws_delta[key].append(float(a_value - b_value))

    def summarize_arm(
        point: Dict[str, float], draws: Dict[str, List[float]]
    ) -> Dict[str, Any]:
        return {
            "point": point,
            "intervals": {
                key: {"point": point.get(key), **_interval(values, alpha)}
                for key, values in sorted(draws.items())
            },
        }

    result: Dict[str, Any] = {
        "resampling_unit": "independent evaluation group",
        "n_groups": int(unique_groups.size),
        "n_rows": int(n_rows),
        "n_sparsity_replicates": int(n_replicates),
        "n_boot_requested": int(n_boot),
        "alpha": float(alpha),
        "bootstrap_provenance": bootstrap.provenance,
        "threshold": float(threshold),
        "condition_on_coverage": bool(condition_on_coverage),
        "n_nodes_requested": len(columns),
        "n_nodes_observed": len(observed_columns),
        "observed_columns": observed_columns,
        "excluded_incomplete_columns": excluded_columns,
        "arm_a": summarize_arm(point_a, draws_a),
    }
    if include_resolution_metrics:
        result["macro_degeneracy"] = {
            "rule": (
                "single-class nodes are excluded from every arm in that draw; "
                "micro-AUPR retains all declared observed nodes"
            ),
            "mean_nodes_per_draw": (
                float(np.mean(macro_denominators)) if macro_denominators else None
            ),
            "node_retention": {
                str(j): (
                    round(retention[j] / len(macro_denominators), 4)
                    if macro_denominators
                    else None
                )
                for j in observed_columns
            },
        }
    if point_b is not None:
        result["arm_b"] = summarize_arm(point_b, draws_b)
        result["difference_a_minus_b"] = {
            key: {
                "point": (
                    point_a[key] - point_b[key]
                    if key in point_a and key in point_b
                    else None
                ),
                **_interval(values, alpha),
                "tail_mass_at_or_below_zero": (
                    float(np.mean(np.asarray(values) <= 0)) if values else None
                ),
            }
            for key, values in sorted(draws_delta.items())
        }
    return result


__all__ = [
    "DECLARED_THRESHOLD",
    "GroupBootstrapDraws",
    "MCC_THRESHOLDS",
    "aggregate_node_metrics",
    "aggregate_over_columns",
    "ancestor_closed_predicted_sets",
    "best_mcc",
    "bootstrap_ci",
    "bootstrap_hit_rate",
    "hierarchical_prf",
    "matthews",
    "mcc_at_threshold",
    "micro_metrics",
    "node_metrics",
    "group_bootstrap_metrics",
    "make_group_bootstrap_draws",
    "paired_group_bootstrap_macro_aupr",
    "precision_recall_at_k",
    "predicted_sets",
    "score_matrix_metric_suite",
]
