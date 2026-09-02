#!/usr/bin/env python3
"""Compare label difficulty and OOF error diversity across active methods.

This is an exploratory, method-wide diagnostic.  It does not select a method
or an ensemble.  All inputs are previously generated predictions on the same
337 enzymes and 52 LOUGO@70 union groups.  Retired estimands and parameter-
surface points are intentionally excluded.  Stochastic families use the
predeclared deployment seed (seed 0) for instance-level comparisons; their
declared seed aggregates remain the selection unit for performance claims.

Outputs
-------
data/ml/eval/cross_method_label_performance.tsv
    One row per method and label with AP, prevalence, and group support.
data/ml/eval/cross_method_pairwise_diversity.tsv
    Every method pair at every endpoint: within-label score concordance,
    cross-label AP/error-topology concordance, top-1 error overlap, and a
    descriptive 50:50 percentile-rank blend.
data/ml/eval/cross_method_label_pair_errors.tsv
    Cross-label correlation of calibration-free rank-error magnitudes for each
    method, endpoint, and label pair.
data/ml/eval/cross_method_lr_anchor_uncertainty.tsv
    Union-group-bootstrap intervals for LR-versus-every-alternative score
    concordance and directional unique top-1 recovery.
data/ml/eval/cross_method_error_analysis.json
    Analysis contract and artifact provenance.
results/figures/ml/03_results_funcpred_ai_homology_guarded/cross_method_score_concordance.{svg,pdf}
    Four endpoint-specific pairwise concordance heatmaps.
data/ml/eval/lr_baseline_complementarity.tsv and
results/figures/ml/03_results_funcpred_ai_homology_guarded/lr_baseline_complementarity.{svg,pdf}
    Decision-facing directed summary for LR versus cosine kNN, MMseqs2, and
    Foldseek. The all-pairs outputs remain supplemental context only.
data/ml/eval/lr_baseline_label_differences.tsv
    Directed per-label AP, score-concordance, and positive/negative rank
    differences for LR versus each declared baseline.
data/ml/eval/lr_baseline_unique_top1_events.tsv and
data/ml/eval/lr_baseline_recovery_distribution.tsv
    Instance-level and concentration audits of directional unique correct
    top-1 calls across labels and LOUGO@70 union groups.
results/figures/ml/03_results_funcpred_ai_homology_guarded/lr_baseline_label_differences.{svg,pdf}
    Per-label LR-minus-baseline AP differences against positive-group support.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

from provenance import config_hash
from run import load_config
from structure_matrix import ACTIVE_LINEAR_CONFIGS


REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data/ml/eval"
RESULTS_DIR = REPO_ROOT / "data/ml/results"
CONFIG_ROOT = REPO_ROOT / "code/ml/configs"
FIGURE_DIR = REPO_ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded"
REFERENCE_KEY = "lr_600m"
DIRECTED_BASELINE_KEYS = ("knn_cosine", "mmseqs2", "foldseek")
ENDPOINTS: Mapping[str, Tuple[str, str]] = {
    "class": ("acceptor", "class::"),
    "superclass": ("acceptor", "superclass::"),
    "pathway": ("acceptor", "pathway::"),
    "donor": ("donor", "donor::"),
}


def result_hash(config_path: Path, *, seed: int | None = None) -> str:
    config = load_config(config_path)
    if seed is not None:
        config = copy.deepcopy(config)
        config.setdefault("model", {})["random_state"] = seed
    return config_hash(config)


def result_artifact(config_path: Path, *, seed: int | None = None) -> str:
    return f"data/ml/results/{result_hash(config_path, seed=seed)}/predictions_{{task}}.npz"


CURRENT_REFERENCE_HASH = result_hash(ACTIVE_LINEAR_CONFIGS["esmc"])
CURRENT_GLOBAL_HASH = result_hash(CONFIG_ROOT / "global_configuration_lr_loogo.yaml")
CURRENT_GLOBAL_DIR = f"data/ml/eval/bounded_global_lr/{CURRENT_GLOBAL_HASH}"


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    family: str
    role: str
    artifact: str
    stochastic_reading: str = "deterministic"

    def path(self, task: str) -> Path:
        return REPO_ROOT / self.artifact.format(task=task)


METHODS: Sequence[MethodSpec] = (
    MethodSpec(
        "lr_600m", "600M LR", "learned head", "pinned reference",
        result_artifact(ACTIVE_LINEAR_CONFIGS["esmc"]),
    ),
    MethodSpec(
        "knn_cosine", "600M kNN-cos", "embedding neighbor", "registered baseline",
        result_artifact(CONFIG_ROOT / "knn_esmc600m_loogo.yaml"),
    ),
    MethodSpec(
        "knn_euclidean", "600M kNN-euc", "embedding neighbor", "matched diagnostic",
        result_artifact(CONFIG_ROOT / "knn_euclidean_esmc600m_loogo.yaml"),
    ),
    MethodSpec(
        "svm_600m", "600M RBF-SVM", "learned head", "classifier panel",
        result_artifact(CONFIG_ROOT / "svm_esmc600m_loogo.yaml"),
    ),
    MethodSpec(
        "rf_600m_seed0", "600M RF-s0", "learned head", "classifier panel",
        result_artifact(CONFIG_ROOT / "random_forest_esmc600m_loogo.yaml", seed=0),
        "predeclared deployment seed 0; ten-seed aggregate governs family selection",
    ),
    MethodSpec(
        "mlp_600m_seed0", "600M MLP-s0", "learned head", "classifier panel",
        result_artifact(
            CONFIG_ROOT / "neural/panel/mlp_d1_w256_relu_esmc600m_loogo.yaml",
            seed=0,
        ),
        "d1/w256/ReLU deployment seed 0; architecture uses ten-seed aggregate",
    ),
    MethodSpec(
        "lr_6b", "6B LR-final", "learned head", "size comparison",
        result_artifact(CONFIG_ROOT / "logistic_esmc6b_loogo_final.yaml"),
    ),
    MethodSpec(
        "esm3_e", "ESM3-E LR", "representation comparison", "structure candidate",
        result_artifact(ACTIVE_LINEAR_CONFIGS["esm3_e"]),
    ),
    MethodSpec(
        "esm3_fl", "ESM3-FL LR", "representation comparison", "function-logit candidate",
        result_artifact(ACTIVE_LINEAR_CONFIGS["esm3_fl"]),
    ),
    MethodSpec(
        "esm3_e_fl", "ESM3-E+FL LR", "representation comparison", "fusion candidate",
        result_artifact(ACTIVE_LINEAR_CONFIGS["esm3_e_fl"]),
    ),
    MethodSpec(
        "mmseqs2", "MMseqs2", "sequence transfer", "external baseline",
        f"{CURRENT_GLOBAL_DIR}/mmseqs2_transfer_predictions_{{task}}_regime2_union_0.7.npz",
    ),
    MethodSpec(
        "foldseek", "Foldseek", "structure transfer", "external baseline",
        f"{CURRENT_GLOBAL_DIR}/foldseek_transfer_predictions_{{task}}_lddt.npz",
    ),
)


@dataclass
class PredictionSet:
    enzyme_ids: np.ndarray
    node_names: np.ndarray
    y_true: np.ndarray
    y_score: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_prediction(path: Path) -> PredictionSet:
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    required = {"enzyme_ids", "node_names", "y_true", "y_score"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}")
    scores = np.asarray(data["y_score"], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{path} contains non-finite direct scores")
    return PredictionSet(
        enzyme_ids=np.asarray(data["enzyme_ids"], dtype=str),
        node_names=np.asarray(data["node_names"], dtype=str),
        y_true=np.asarray(data["y_true"], dtype=int),
        y_score=scores,
    )


def assert_matched(reference: PredictionSet, candidate: PredictionSet, path: Path) -> None:
    for field in ("enzyme_ids", "node_names", "y_true"):
        if not np.array_equal(getattr(reference, field), getattr(candidate, field)):
            raise ValueError(f"{path} does not match reference {field}")
    if reference.y_score.shape != candidate.y_score.shape:
        raise ValueError(f"{path} score shape does not match reference")


def read_groups(enzyme_ids: Sequence[str]) -> np.ndarray:
    path = RESULTS_DIR / CURRENT_REFERENCE_HASH / "groups.tsv"
    with path.open(newline="") as handle:
        mapping = {
            row["enzyme_id"]: row["group"]
            for row in csv.DictReader(handle, delimiter="\t")
        }
    missing = [enzyme for enzyme in enzyme_ids if enzyme not in mapping]
    if missing:
        raise ValueError(f"group map lacks {len(missing)} enzymes")
    groups = np.asarray([mapping[enzyme] for enzyme in enzyme_ids], dtype=str)
    if len(np.unique(groups)) != 52:
        raise ValueError("expected exactly 52 LOUGO@70 union groups")
    return groups


def endpoint_columns(node_names: np.ndarray, prefix: str) -> np.ndarray:
    columns = np.flatnonzero(np.char.startswith(node_names.astype(str), prefix))
    if not len(columns):
        raise ValueError(f"no nodes found for {prefix}")
    return columns


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> float:
    """Spearman correlation after linear residualization of ranked covariates."""
    if len(x) < covariates.shape[1] + 3:
        return float("nan")
    ranked_x = rankdata(x, method="average")
    ranked_y = rankdata(y, method="average")
    ranked_covariates = np.column_stack(
        [rankdata(covariates[:, j], method="average") for j in range(covariates.shape[1])]
    )
    design = np.column_stack([np.ones(len(x)), ranked_covariates])
    residual_x = ranked_x - design @ np.linalg.lstsq(design, ranked_x, rcond=None)[0]
    residual_y = ranked_y - design @ np.linalg.lstsq(design, ranked_y, rcond=None)[0]
    return safe_spearman(residual_x, residual_y)


def percentile_ranks(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty_like(scores, dtype=float)
    denominator = max(scores.shape[0] - 1, 1)
    for column in range(scores.shape[1]):
        ranks[:, column] = (rankdata(scores[:, column], method="average") - 1.0) / denominator
    return ranks


def macro_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    values = [
        average_precision_score(y_true[:, j], scores[:, j])
        for j in range(y_true.shape[1])
    ]
    return float(np.mean(values))


def write_tsv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def weighted_column_correlations(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    total = float(weights.sum())
    wx = weights[:, None]
    mean_x = (wx * x).sum(axis=0) / total
    mean_y = (wx * y).sum(axis=0) / total
    dx = x - mean_x
    dy = y - mean_y
    covariance = (wx * dx * dy).sum(axis=0)
    variance_x = (wx * dx * dx).sum(axis=0)
    variance_y = (wx * dy * dy).sum(axis=0)
    denominator = np.sqrt(variance_x * variance_y)
    return np.divide(
        covariance,
        denominator,
        out=np.full_like(covariance, np.nan, dtype=float),
        where=denominator > 0,
    )


def column_correlation_matrix(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    cross = centered.T @ centered
    norms = np.sqrt(np.diag(cross))
    denominator = np.outer(norms, norms)
    return np.divide(
        cross,
        denominator,
        out=np.full_like(cross, np.nan, dtype=float),
        where=denominator > 0,
    )


def top1_correct(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    valid = y_true.sum(axis=1) > 0
    prediction = scores.argmax(axis=1)
    correct = y_true[np.arange(len(y_true)), prediction].astype(bool) & valid
    return valid, correct


def quantile_interval(values: Sequence[float], alpha: float = 0.05) -> Tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan")
    return tuple(np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0]))  # type: ignore[return-value]


def concentration_summary(values: Sequence[str]) -> Dict[str, Any]:
    """Summarize whether recovery events are spread or dominated by one value."""
    array = np.asarray(values, dtype=str)
    if not len(array):
        return {
            "n_distinct": 0,
            "largest_count": 0,
            "largest_share": float("nan"),
        }
    _, counts = np.unique(array, return_counts=True)
    largest = int(counts.max())
    return {
        "n_distinct": int(len(counts)),
        "largest_count": largest,
        "largest_share": float(largest / len(array)),
    }


def main() -> int:
    args = parse_args()
    if args.n_boot < 1:
        raise ValueError("--n-boot must be positive")

    predictions: Dict[str, Dict[str, PredictionSet]] = {}
    references: Dict[str, PredictionSet] = {}
    for task in ("acceptor", "donor"):
        task_sets: Dict[str, PredictionSet] = {}
        for spec in METHODS:
            path = spec.path(task)
            loaded = load_prediction(path)
            if task not in references:
                references[task] = loaded
            else:
                assert_matched(references[task], loaded, path)
            task_sets[spec.key] = loaded
        predictions[task] = task_sets

    groups = read_groups(references["acceptor"].enzyme_ids)
    if not np.array_equal(references["acceptor"].enzyme_ids, references["donor"].enzyme_ids):
        raise ValueError("acceptor and donor enzyme order differs")

    label_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    label_pair_rows: List[Dict[str, Any]] = []
    anchor_rows: List[Dict[str, Any]] = []
    directed_label_rows: List[Dict[str, Any]] = []
    unique_event_rows: List[Dict[str, Any]] = []
    recovery_rows: List[Dict[str, Any]] = []
    endpoint_cache: Dict[str, Dict[str, Any]] = {}

    for endpoint, (task, prefix) in ENDPOINTS.items():
        reference = references[task]
        columns = endpoint_columns(reference.node_names, prefix)
        y = reference.y_true[:, columns]
        prevalence = y.mean(axis=0)
        positive_groups = np.asarray(
            [len(np.unique(groups[y[:, j].astype(bool)])) for j in range(y.shape[1])],
            dtype=float,
        )
        support_covariates = np.column_stack([prevalence, np.log1p(positive_groups)])
        scores = {
            spec.key: predictions[task][spec.key].y_score[:, columns]
            for spec in METHODS
        }
        ranks = {key: percentile_ranks(value) for key, value in scores.items()}
        aps: Dict[str, np.ndarray] = {}
        macro: Dict[str, float] = {}
        micro: Dict[str, float] = {}
        top1: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        error_topology: Dict[str, np.ndarray] = {}

        for spec in METHODS:
            method_scores = scores[spec.key]
            aps[spec.key] = np.asarray(
                [average_precision_score(y[:, j], method_scores[:, j]) for j in range(y.shape[1])]
            )
            macro[spec.key] = float(aps[spec.key].mean())
            micro[spec.key] = float(average_precision_score(y.ravel(), method_scores.ravel()))
            top1[spec.key] = top1_correct(y, method_scores)
            # Calibration-free outcome-aligned error magnitude. For a positive
            # cell the error is 1-rank; for a negative it is rank. This asks
            # whether labels fail together without treating a direct score as
            # an already calibrated probability.
            rank_error = y * (1.0 - ranks[spec.key]) + (1 - y) * ranks[spec.key]
            error_topology[spec.key] = column_correlation_matrix(rank_error)
            for left in range(y.shape[1]):
                for right in range(left + 1, y.shape[1]):
                    label_pair_rows.append(
                        {
                            "method_key": spec.key,
                            "method": spec.label,
                            "family": spec.family,
                            "endpoint": endpoint,
                            "label_a": reference.node_names[columns[left]],
                            "label_b": reference.node_names[columns[right]],
                            "rank_error_correlation": float(
                                error_topology[spec.key][left, right]
                            ),
                            "reading": (
                                "calibration-free rank-error topology; descriptive because "
                                "truth co-occurrence and hierarchy can also induce correlation"
                            ),
                        }
                    )
            for local_j, global_j in enumerate(columns):
                positives = y[:, local_j].astype(bool)
                label_rows.append(
                    {
                        "method_key": spec.key,
                        "method": spec.label,
                        "family": spec.family,
                        "role": spec.role,
                        "stochastic_reading": spec.stochastic_reading,
                        "endpoint": endpoint,
                        "label": reference.node_names[global_j],
                        "n_positive": int(positives.sum()),
                        "n_positive_groups": int(len(np.unique(groups[positives]))),
                        "prevalence": float(positives.mean()),
                        "average_precision": float(aps[spec.key][local_j]),
                    }
                )

        for spec_a, spec_b in combinations(METHODS, 2):
            key_a, key_b = spec_a.key, spec_b.key
            correlations = np.asarray(
                [safe_spearman(scores[key_a][:, j], scores[key_b][:, j]) for j in range(y.shape[1])]
            )
            finite = correlations[np.isfinite(correlations)]
            ap_concordance = (
                safe_spearman(aps[key_a], aps[key_b]) if y.shape[1] >= 3 else float("nan")
            )
            support_adjusted_ap_concordance = partial_spearman(
                aps[key_a], aps[key_b], support_covariates
            )
            triangle = np.triu_indices(y.shape[1], k=1)
            topology_a = error_topology[key_a][triangle]
            topology_b = error_topology[key_b][triangle]
            topology_finite = np.isfinite(topology_a) & np.isfinite(topology_b)
            topology_concordance = (
                safe_spearman(topology_a[topology_finite], topology_b[topology_finite])
                if int(topology_finite.sum()) >= 3
                else float("nan")
            )
            topology_rmse = (
                float(np.sqrt(np.mean((topology_a[topology_finite] - topology_b[topology_finite]) ** 2)))
                if topology_finite.any()
                else float("nan")
            )
            valid_a, correct_a = top1[key_a]
            valid_b, correct_b = top1[key_b]
            valid = valid_a & valid_b
            denominator = int(valid.sum())
            both = int((correct_a & correct_b & valid).sum())
            a_only = int((correct_a & ~correct_b & valid).sum())
            b_only = int((correct_b & ~correct_a & valid).sum())
            neither = int((~correct_a & ~correct_b & valid).sum())
            disagree = int(((scores[key_a].argmax(1) != scores[key_b].argmax(1)) & valid).sum())
            blend = (ranks[key_a] + ranks[key_b]) / 2.0
            blend_macro = macro_ap(y, blend)
            better_base = max(macro_ap(y, ranks[key_a]), macro_ap(y, ranks[key_b]))
            pair_rows.append(
                {
                    "endpoint": endpoint,
                    "n_labels": y.shape[1],
                    "method_a_key": key_a,
                    "method_a": spec_a.label,
                    "method_b_key": key_b,
                    "method_b": spec_b.label,
                    "method_a_macro_aupr": macro[key_a],
                    "method_b_macro_aupr": macro[key_b],
                    "method_a_micro_aupr": micro[key_a],
                    "method_b_micro_aupr": micro[key_b],
                    "median_within_label_score_spearman": float(np.median(finite)),
                    "q25_within_label_score_spearman": float(np.quantile(finite, 0.25)),
                    "q75_within_label_score_spearman": float(np.quantile(finite, 0.75)),
                    "cross_label_ap_spearman": ap_concordance,
                    "cross_label_ap_partial_spearman_support": support_adjusted_ap_concordance,
                    "cross_label_rank_error_topology_spearman": topology_concordance,
                    "cross_label_rank_error_topology_rmse": topology_rmse,
                    "n_top1_evaluable": denominator,
                    "top1_both_correct": both,
                    "top1_method_a_only_correct": a_only,
                    "top1_method_b_only_correct": b_only,
                    "top1_neither_correct": neither,
                    "top1_label_disagreement_fraction": disagree / denominator,
                    "top1_oracle_gain_over_better_fraction": (
                        (both + a_only + b_only - max(both + a_only, both + b_only)) / denominator
                    ),
                    "rank_blend_macro_aupr": blend_macro,
                    "rank_blend_gain_over_better_base": blend_macro - better_base,
                    "rank_blend_reading": (
                        "descriptive only; percentiles fitted on the complete OOF sample"
                    ),
                }
            )

        endpoint_cache[endpoint] = {
            "task": task,
            "columns": columns,
            "node_names": reference.node_names[columns],
            "y": y,
            "prevalence": prevalence,
            "positive_groups": positive_groups,
            "scores": scores,
            "ranks": ranks,
            "aps": aps,
            "macro": macro,
            "micro": micro,
            "top1": top1,
            "error_topology": error_topology,
        }

    # Decision-facing learning-difference audit. This is deliberately limited
    # to the LR anchor and the three scientifically declared baselines. Per-
    # label percentiles are calibration-free descriptions of retrieval, not a
    # fitted combiner. Unique top-1 events expose whether complementarity is
    # distributed across held-out groups and labels or driven by a few cases.
    baseline_specs = {
        spec.key: spec for spec in METHODS if spec.key in DIRECTED_BASELINE_KEYS
    }
    enzyme_ids = references["acceptor"].enzyme_ids
    for endpoint, cache in endpoint_cache.items():
        y = cache["y"]
        node_names = cache["node_names"]
        lr_scores = cache["scores"][REFERENCE_KEY]
        lr_ranks = cache["ranks"][REFERENCE_KEY]
        lr_ap = cache["aps"][REFERENCE_KEY]
        valid_lr, correct_lr = cache["top1"][REFERENCE_KEY]
        lr_prediction = lr_scores.argmax(axis=1)
        for baseline_key in DIRECTED_BASELINE_KEYS:
            baseline = baseline_specs[baseline_key]
            baseline_scores = cache["scores"][baseline_key]
            baseline_ranks = cache["ranks"][baseline_key]
            baseline_ap = cache["aps"][baseline_key]
            valid_baseline, correct_baseline = cache["top1"][baseline_key]
            baseline_prediction = baseline_scores.argmax(axis=1)

            for j, label in enumerate(node_names):
                positives = y[:, j].astype(bool)
                negatives = ~positives
                lr_positive_rank = float(lr_ranks[positives, j].mean())
                baseline_positive_rank = float(baseline_ranks[positives, j].mean())
                lr_negative_rank = float(lr_ranks[negatives, j].mean())
                baseline_negative_rank = float(baseline_ranks[negatives, j].mean())
                directed_label_rows.append(
                    {
                        "endpoint": endpoint,
                        "baseline_key": baseline_key,
                        "baseline": baseline.label,
                        "label": label,
                        "n_positive": int(positives.sum()),
                        "n_positive_groups": int(len(np.unique(groups[positives]))),
                        "prevalence": float(positives.mean()),
                        "lr_average_precision": float(lr_ap[j]),
                        "baseline_average_precision": float(baseline_ap[j]),
                        "lr_minus_baseline_average_precision": float(
                            lr_ap[j] - baseline_ap[j]
                        ),
                        "within_label_score_spearman": safe_spearman(
                            lr_scores[:, j], baseline_scores[:, j]
                        ),
                        "lr_positive_mean_percentile_rank": lr_positive_rank,
                        "baseline_positive_mean_percentile_rank": baseline_positive_rank,
                        "lr_positive_rank_advantage": (
                            lr_positive_rank - baseline_positive_rank
                        ),
                        "lr_negative_mean_percentile_rank": lr_negative_rank,
                        "baseline_negative_mean_percentile_rank": baseline_negative_rank,
                        "lr_negative_rank_advantage": (
                            baseline_negative_rank - lr_negative_rank
                        ),
                        "reading": (
                            "positive advantage >0 means LR ranks positives higher; "
                            "negative advantage >0 means LR ranks negatives lower"
                        ),
                    }
                )

            valid = valid_lr & valid_baseline
            directions = {
                "lr_only": valid & correct_lr & ~correct_baseline,
                "baseline_only": valid & correct_baseline & ~correct_lr,
            }
            for direction, event_mask in directions.items():
                event_indices = np.flatnonzero(event_mask)
                recovered_indices = (
                    lr_prediction[event_indices]
                    if direction == "lr_only"
                    else baseline_prediction[event_indices]
                )
                recovered_labels = node_names[recovered_indices].astype(str)
                event_groups = groups[event_indices].astype(str)
                group_summary = concentration_summary(event_groups)
                label_summary = concentration_summary(recovered_labels)
                recovery_rows.append(
                    {
                        "endpoint": endpoint,
                        "baseline_key": baseline_key,
                        "baseline": baseline.label,
                        "direction": direction,
                        "n_evaluable": int(valid.sum()),
                        "n_events": int(len(event_indices)),
                        "event_fraction": float(len(event_indices) / valid.sum()),
                        "n_union_groups_with_event": group_summary["n_distinct"],
                        "fraction_union_groups_with_event": float(
                            group_summary["n_distinct"] / len(np.unique(groups))
                        ),
                        "largest_union_group_event_count": group_summary["largest_count"],
                        "largest_union_group_event_share": group_summary["largest_share"],
                        "n_recovered_labels": label_summary["n_distinct"],
                        "fraction_endpoint_labels_recovered": float(
                            label_summary["n_distinct"] / y.shape[1]
                        ),
                        "largest_recovered_label_event_count": label_summary["largest_count"],
                        "largest_recovered_label_event_share": label_summary["largest_share"],
                        "reading": (
                            "descriptive concentration audit; no threshold or pair is selected"
                        ),
                    }
                )
                for row_index, recovered_index in zip(event_indices, recovered_indices):
                    true_labels = node_names[y[row_index].astype(bool)].astype(str)
                    unique_event_rows.append(
                        {
                            "endpoint": endpoint,
                            "baseline_key": baseline_key,
                            "baseline": baseline.label,
                            "enzyme_id": enzyme_ids[row_index],
                            "union_group": groups[row_index],
                            "direction": direction,
                            "recovered_label": node_names[recovered_index],
                            "true_labels": ";".join(true_labels),
                            "lr_top1_prediction": node_names[lr_prediction[row_index]],
                            "baseline_top1_prediction": node_names[
                                baseline_prediction[row_index]
                            ],
                            "lr_top1_score": float(lr_scores[row_index, lr_prediction[row_index]]),
                            "baseline_top1_score": float(
                                baseline_scores[row_index, baseline_prediction[row_index]]
                            ),
                            "reading": (
                                "direct OOF score; compare ranks rather than raw score scale"
                            ),
                        }
                    )

    # Bootstrap only the declared LR anchor against every alternative.  This
    # avoids choosing a pair first and then quantifying only that pair.
    unique_groups, group_inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(args.seed)
    group_draws = rng.integers(0, len(unique_groups), size=(args.n_boot, len(unique_groups)))
    group_counts = np.zeros((args.n_boot, len(unique_groups)), dtype=float)
    for draw_index, draw in enumerate(group_draws):
        group_counts[draw_index] = np.bincount(draw, minlength=len(unique_groups))
    row_weights = group_counts[:, group_inverse]

    reference_spec = next(spec for spec in METHODS if spec.key == REFERENCE_KEY)
    for endpoint, cache in endpoint_cache.items():
        ref_ranks = cache["ranks"][REFERENCE_KEY]
        valid_ref, correct_ref = cache["top1"][REFERENCE_KEY]
        for spec in METHODS:
            if spec.key == REFERENCE_KEY:
                continue
            alt_ranks = cache["ranks"][spec.key]
            valid_alt, correct_alt = cache["top1"][spec.key]
            valid = valid_ref & valid_alt
            alt_unique = valid & correct_alt & ~correct_ref
            ref_unique = valid & correct_ref & ~correct_alt
            correlations: List[float] = []
            alt_unique_rates: List[float] = []
            ref_unique_rates: List[float] = []
            for weights in row_weights:
                per_label = weighted_column_correlations(ref_ranks, alt_ranks, weights)
                correlations.append(float(np.nanmedian(per_label)))
                denominator = float(np.dot(weights, valid.astype(float)))
                alt_unique_rates.append(float(np.dot(weights, alt_unique.astype(float)) / denominator))
                ref_unique_rates.append(float(np.dot(weights, ref_unique.astype(float)) / denominator))
            corr_lower, corr_upper = quantile_interval(correlations)
            alt_lower, alt_upper = quantile_interval(alt_unique_rates)
            ref_lower, ref_upper = quantile_interval(ref_unique_rates)
            point_corrs = weighted_column_correlations(
                ref_ranks, alt_ranks, np.ones(len(groups), dtype=float)
            )
            point_denom = int(valid.sum())
            anchor_rows.append(
                {
                    "endpoint": endpoint,
                    "reference_key": REFERENCE_KEY,
                    "reference": reference_spec.label,
                    "alternative_key": spec.key,
                    "alternative": spec.label,
                    "alternative_family": spec.family,
                    "n_labels": cache["y"].shape[1],
                    "median_within_label_rank_correlation": float(np.nanmedian(point_corrs)),
                    "correlation_lower": corr_lower,
                    "correlation_upper": corr_upper,
                    "alternative_unique_top1_fraction": float(alt_unique.sum() / point_denom),
                    "alternative_unique_lower": alt_lower,
                    "alternative_unique_upper": alt_upper,
                    "reference_unique_top1_fraction": float(ref_unique.sum() / point_denom),
                    "reference_unique_lower": ref_lower,
                    "reference_unique_upper": ref_upper,
                    "n_boot": args.n_boot,
                    "resampling_unit": "LOUGO@70 union group",
                }
            )

    label_fields = [
        "method_key", "method", "family", "role", "stochastic_reading", "endpoint",
        "label", "n_positive", "n_positive_groups", "prevalence", "average_precision",
    ]
    pair_fields = [
        "endpoint", "n_labels", "method_a_key", "method_a", "method_b_key", "method_b",
        "method_a_macro_aupr", "method_b_macro_aupr", "method_a_micro_aupr",
        "method_b_micro_aupr", "median_within_label_score_spearman",
        "q25_within_label_score_spearman", "q75_within_label_score_spearman",
        "cross_label_ap_spearman", "cross_label_ap_partial_spearman_support",
        "cross_label_rank_error_topology_spearman",
        "cross_label_rank_error_topology_rmse", "n_top1_evaluable", "top1_both_correct",
        "top1_method_a_only_correct", "top1_method_b_only_correct", "top1_neither_correct",
        "top1_label_disagreement_fraction", "top1_oracle_gain_over_better_fraction",
        "rank_blend_macro_aupr", "rank_blend_gain_over_better_base", "rank_blend_reading",
    ]
    label_pair_fields = [
        "method_key", "method", "family", "endpoint", "label_a", "label_b",
        "rank_error_correlation", "reading",
    ]
    anchor_fields = [
        "endpoint", "reference_key", "reference", "alternative_key", "alternative",
        "alternative_family", "n_labels", "median_within_label_rank_correlation",
        "correlation_lower", "correlation_upper", "alternative_unique_top1_fraction",
        "alternative_unique_lower", "alternative_unique_upper",
        "reference_unique_top1_fraction", "reference_unique_lower", "reference_unique_upper",
        "n_boot", "resampling_unit",
    ]
    directed_label_fields = [
        "endpoint", "baseline_key", "baseline", "label", "n_positive",
        "n_positive_groups", "prevalence", "lr_average_precision",
        "baseline_average_precision", "lr_minus_baseline_average_precision",
        "within_label_score_spearman", "lr_positive_mean_percentile_rank",
        "baseline_positive_mean_percentile_rank", "lr_positive_rank_advantage",
        "lr_negative_mean_percentile_rank", "baseline_negative_mean_percentile_rank",
        "lr_negative_rank_advantage", "reading",
    ]
    unique_event_fields = [
        "endpoint", "baseline_key", "baseline", "enzyme_id", "union_group",
        "direction", "recovered_label", "true_labels", "lr_top1_prediction",
        "baseline_top1_prediction", "lr_top1_score", "baseline_top1_score", "reading",
    ]
    recovery_fields = [
        "endpoint", "baseline_key", "baseline", "direction", "n_evaluable",
        "n_events", "event_fraction", "n_union_groups_with_event",
        "fraction_union_groups_with_event", "largest_union_group_event_count",
        "largest_union_group_event_share", "n_recovered_labels",
        "fraction_endpoint_labels_recovered", "largest_recovered_label_event_count",
        "largest_recovered_label_event_share", "reading",
    ]
    write_tsv(EVAL_DIR / "cross_method_label_performance.tsv", label_rows, label_fields)
    write_tsv(EVAL_DIR / "cross_method_pairwise_diversity.tsv", pair_rows, pair_fields)
    write_tsv(EVAL_DIR / "cross_method_label_pair_errors.tsv", label_pair_rows, label_pair_fields)
    write_tsv(EVAL_DIR / "cross_method_lr_anchor_uncertainty.tsv", anchor_rows, anchor_fields)
    write_tsv(
        EVAL_DIR / "lr_baseline_label_differences.tsv",
        directed_label_rows,
        directed_label_fields,
    )
    write_tsv(
        EVAL_DIR / "lr_baseline_unique_top1_events.tsv",
        unique_event_rows,
        unique_event_fields,
    )
    write_tsv(
        EVAL_DIR / "lr_baseline_recovery_distribution.tsv",
        recovery_rows,
        recovery_fields,
    )

    pair_lookup = {
        (str(row["endpoint"]), str(row["method_b_key"])): row
        for row in pair_rows
        if row["method_a_key"] == REFERENCE_KEY
    }
    anchor_lookup = {
        (str(row["endpoint"]), str(row["alternative_key"])): row
        for row in anchor_rows
    }
    directed_rows: List[Dict[str, Any]] = []
    for endpoint in ENDPOINTS:
        for alternative_key in DIRECTED_BASELINE_KEYS:
            pair = pair_lookup[(endpoint, alternative_key)]
            uncertainty = anchor_lookup[(endpoint, alternative_key)]
            directed_rows.append(
                {
                    "endpoint": endpoint,
                    "reference": pair["method_a"],
                    "baseline_key": alternative_key,
                    "baseline": pair["method_b"],
                    "lr_macro_aupr": pair["method_a_macro_aupr"],
                    "baseline_macro_aupr": pair["method_b_macro_aupr"],
                    "lr_micro_aupr": pair["method_a_micro_aupr"],
                    "baseline_micro_aupr": pair["method_b_micro_aupr"],
                    "median_within_label_score_spearman": uncertainty[
                        "median_within_label_rank_correlation"
                    ],
                    "score_correlation_lower": uncertainty["correlation_lower"],
                    "score_correlation_upper": uncertainty["correlation_upper"],
                    "baseline_unique_top1_fraction": uncertainty[
                        "alternative_unique_top1_fraction"
                    ],
                    "baseline_unique_lower": uncertainty["alternative_unique_lower"],
                    "baseline_unique_upper": uncertainty["alternative_unique_upper"],
                    "lr_unique_top1_fraction": uncertainty["reference_unique_top1_fraction"],
                    "lr_unique_lower": uncertainty["reference_unique_lower"],
                    "lr_unique_upper": uncertainty["reference_unique_upper"],
                    "cross_label_ap_spearman": pair["cross_label_ap_spearman"],
                    "cross_label_ap_partial_spearman_support": pair[
                        "cross_label_ap_partial_spearman_support"
                    ],
                    "cross_label_rank_error_topology_spearman": pair[
                        "cross_label_rank_error_topology_spearman"
                    ],
                    "descriptive_rank_blend_macro_aupr": pair["rank_blend_macro_aupr"],
                    "descriptive_rank_blend_gain_over_better_base": pair[
                        "rank_blend_gain_over_better_base"
                    ],
                    "inferential_scope": (
                        "complementarity diagnostic only; no baseline-specific rejection "
                        "decision and no selection from inspected blends"
                    ),
                }
            )
    directed_fields = [
        "endpoint", "reference", "baseline_key", "baseline", "lr_macro_aupr",
        "baseline_macro_aupr", "lr_micro_aupr", "baseline_micro_aupr",
        "median_within_label_score_spearman", "score_correlation_lower",
        "score_correlation_upper", "baseline_unique_top1_fraction",
        "baseline_unique_lower", "baseline_unique_upper", "lr_unique_top1_fraction",
        "lr_unique_lower", "lr_unique_upper", "cross_label_ap_spearman",
        "cross_label_ap_partial_spearman_support",
        "cross_label_rank_error_topology_spearman",
        "descriptive_rank_blend_macro_aupr",
        "descriptive_rank_blend_gain_over_better_base", "inferential_scope",
    ]
    write_tsv(EVAL_DIR / "lr_baseline_complementarity.tsv", directed_rows, directed_fields)

    method_labels = [spec.label for spec in METHODS]
    method_index = {spec.key: i for i, spec in enumerate(METHODS)}
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), constrained_layout=True)
    fig.suptitle(
        "Exploratory LOUGO@70 direct-score concordance — not method-selection evidence",
        fontsize=14,
    )
    for axis, endpoint in zip(axes.flat, ENDPOINTS):
        matrix = np.eye(len(METHODS), dtype=float)
        for row in pair_rows:
            if row["endpoint"] != endpoint:
                continue
            i = method_index[str(row["method_a_key"])]
            j = method_index[str(row["method_b_key"])]
            value = float(row["median_within_label_score_spearman"])
            matrix[i, j] = matrix[j, i] = value
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
        axis.set_title(f"{endpoint}: median within-label Spearman")
        axis.set_xticks(range(len(METHODS)), method_labels, rotation=55, ha="right", fontsize=8)
        axis.set_yticks(range(len(METHODS)), method_labels, fontsize=8)
        for i in range(len(METHODS)):
            for j in range(len(METHODS)):
                axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=5,
                          color="white" if matrix[i, j] < 0.55 else "black")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="score concordance")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "cross_method_score_concordance.svg")
    fig.savefig(FIGURE_DIR / "cross_method_score_concordance.pdf")
    plt.close(fig)

    baseline_labels = {
        "knn_cosine": "kNN",
        "mmseqs2": "MMseqs2",
        "foldseek": "Foldseek",
    }
    endpoint_labels = list(ENDPOINTS)
    x = np.arange(len(endpoint_labels), dtype=float)
    offsets = np.linspace(-0.22, 0.22, len(DIRECTED_BASELINE_KEYS))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for offset, alternative_key in zip(offsets, DIRECTED_BASELINE_KEYS):
        rows = [
            next(
                row for row in directed_rows
                if row["endpoint"] == endpoint and row["baseline_key"] == alternative_key
            )
            for endpoint in endpoint_labels
        ]
        correlations = np.asarray(
            [float(row["median_within_label_score_spearman"]) for row in rows]
        )
        corr_lower = np.asarray([float(row["score_correlation_lower"]) for row in rows])
        corr_upper = np.asarray([float(row["score_correlation_upper"]) for row in rows])
        unique = np.asarray([float(row["baseline_unique_top1_fraction"]) for row in rows])
        unique_lower = np.asarray([float(row["baseline_unique_lower"]) for row in rows])
        unique_upper = np.asarray([float(row["baseline_unique_upper"]) for row in rows])
        axes[0].errorbar(
            x + offset, correlations,
            yerr=np.vstack([correlations - corr_lower, corr_upper - correlations]),
            marker="o", capsize=3, label=baseline_labels[alternative_key],
        )
        axes[1].errorbar(
            x + offset, unique,
            yerr=np.vstack([unique - unique_lower, unique_upper - unique]),
            marker="o", capsize=3, label=baseline_labels[alternative_key],
        )
    axes[0].set_title("Within-label score concordance with LR")
    axes[0].set_ylabel("Median Spearman (95% union-group CI)")
    axes[0].set_ylim(0.0, 1.0)
    axes[1].set_title("Correct top-1 calls recovered only by baseline")
    axes[1].set_ylabel("Fraction of evaluable enzymes (95% union-group CI)")
    axes[1].set_ylim(bottom=0.0)
    for axis in axes:
        axis.set_xticks(x, endpoint_labels, rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Directed LR–baseline complementarity diagnostic; not pair selection")
    fig.savefig(FIGURE_DIR / "lr_baseline_complementarity.svg")
    fig.savefig(FIGURE_DIR / "lr_baseline_complementarity.pdf")
    plt.close(fig)

    baseline_style = {
        "knn_cosine": ("cosine kNN", "o", "#0072B2"),
        "mmseqs2": ("MMseqs2", "s", "#D55E00"),
        "foldseek": ("Foldseek", "^", "#009E73"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for axis, endpoint in zip(axes.flat, ENDPOINTS):
        endpoint_rows = [
            row for row in directed_label_rows if row["endpoint"] == endpoint
        ]
        for baseline_key in DIRECTED_BASELINE_KEYS:
            rows = [
                row for row in endpoint_rows if row["baseline_key"] == baseline_key
            ]
            label, marker, color = baseline_style[baseline_key]
            support = np.asarray([float(row["n_positive_groups"]) for row in rows])
            difference = np.asarray(
                [float(row["lr_minus_baseline_average_precision"]) for row in rows]
            )
            axis.scatter(
                support,
                difference,
                marker=marker,
                color=color,
                alpha=0.72,
                s=30,
                label=label,
            )
            if rows:
                extreme = int(np.argmax(np.abs(difference)))
                short_label = str(rows[extreme]["label"]).split("::", 1)[-1]
                axis.annotate(
                    short_label,
                    (support[extreme], difference[extreme]),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6.5,
                    color=color,
                )
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
        axis.set_xscale("log")
        axis.set_title(endpoint)
        axis.set_xlabel("Positive LOUGO@70 union groups (log scale)")
        axis.set_ylabel("Per-label AP: LR minus baseline")
        axis.margins(x=0.12, y=0.08)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Where LR and declared baselines differ by label — exploratory, not route selection"
    )
    fig.savefig(FIGURE_DIR / "lr_baseline_label_differences.svg")
    fig.savefig(FIGURE_DIR / "lr_baseline_label_differences.pdf")
    plt.close(fig)

    provenance = {
        "status": "exploratory; cannot select or promote a method or ensemble",
        "question": (
            "Do registered cosine kNN, MMseqs2, or Foldseek add distinct local or transfer "
            "evidence to the provisional LR anchor?"
        ),
        "decision_scope": (
            "LR versus the three declared baselines only; the all-arm calculation is a "
            "supplemental scope audit and creates no pairwise rejection family"
        ),
        "population": {"n_enzymes": 337, "n_union_groups": 52},
        "score_field": "direct OOF y_score",
        "methods": [asdict(spec) for spec in METHODS],
        "excluded": [
            "retired per-node nested tuning procedures",
            "LOUGO-inspected parameter-surface configurations",
            "nonrepresentative stochastic seeds and undeclared best-seed selection",
        ],
        "uncertainty": {
            "n_boot": args.n_boot,
            "seed": args.seed,
            "unit": "LOUGO@70 union group",
            "scope": "LR-versus-every-alternative rank concordance and unique top-1 recovery",
        },
        "rank_blend": (
            "Descriptive screen only. Per-label empirical percentile transforms use the full "
            "OOF sample, so blend results are not selection-eligible."
        ),
        "outputs": [
            "data/ml/eval/cross_method_label_performance.tsv",
            "data/ml/eval/cross_method_pairwise_diversity.tsv",
            "data/ml/eval/cross_method_label_pair_errors.tsv",
            "data/ml/eval/cross_method_lr_anchor_uncertainty.tsv",
            "data/ml/eval/lr_baseline_complementarity.tsv",
            "data/ml/eval/lr_baseline_label_differences.tsv",
            "data/ml/eval/lr_baseline_unique_top1_events.tsv",
            "data/ml/eval/lr_baseline_recovery_distribution.tsv",
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/cross_method_score_concordance.svg",
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/cross_method_score_concordance.pdf",
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/lr_baseline_complementarity.svg",
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/lr_baseline_complementarity.pdf",
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/lr_baseline_label_differences.svg",
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/lr_baseline_label_differences.pdf",
        ],
    }
    (EVAL_DIR / "cross_method_error_analysis.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"wrote {len(label_rows)} method-label rows")
    print(f"wrote {len(pair_rows)} method-pair endpoint rows")
    print(f"wrote {len(label_pair_rows)} method-label-pair error rows")
    print(f"wrote {len(anchor_rows)} LR-anchor uncertainty rows")
    print(f"wrote {len(directed_rows)} directed LR-baseline rows")
    print(f"wrote {len(directed_label_rows)} directed LR-baseline label rows")
    print(f"wrote {len(unique_event_rows)} directional unique top-1 events")
    print(f"wrote {len(recovery_rows)} recovery-concentration rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
