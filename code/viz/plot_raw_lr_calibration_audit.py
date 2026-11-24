#!/usr/bin/env python3
"""Audit out-of-the-box LR calibration before applying any recalibration.

This is the first, deliberately uncalibrated, branch of the calibration
argument requested by the reviewers.  It consumes the direct grouped
out-of-fold ``predict_proba`` matrices from one explicitly named LR run and
asks whether those values already behave like probabilities.  Platt outputs
are neither loaded nor drawn.

The script writes:

* pooled reliability diagrams for class, superclass, pathway, and donor;
* one reliability small multiple for every eligible binary classifier;
* pooled and per-classifier Brier skill against a cross-fitted prevalence
  predictor; and
* raw-score precision, recorded-label recall, coverage, and hit rate across
  score thresholds.

All intervals resample the persisted LOUGO@70 groups.  The reliability bins
are fixed probability intervals, so an empty high-probability bin remains
visibly empty rather than being filled by adaptive binning.

Example
-------

    python code/viz/plot_raw_lr_calibration_audit.py \
        --run data/ml/results/42b4df69afe1 \
        --output-dir results/figures/ml/04_results_deployment_and_close_homologs/raw_lr_calibration_42b4df69afe1 \
        --n-boot 2000 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

import palette as P  # noqa: E402
from calibration import cross_fitted_prevalence  # noqa: E402
from metrics import make_group_bootstrap_draws  # noqa: E402
from splitters import FoldSet  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
ENDPOINT_ORDER = ("class", "superclass", "pathway", "donor")
ENDPOINT_LABELS = {
    "class": "Acceptor class",
    "superclass": "Acceptor superclass",
    "pathway": "Acceptor pathway",
    "donor": "Donor-type",
}
BIN_EDGES = np.linspace(0.0, 1.0, 11)
EPS = np.finfo(float).eps


@dataclass(frozen=True)
class EndpointData:
    """One endpoint's raw OOF probability matrix and grouped baseline."""

    name: str
    node_names: tuple[str, ...]
    y_true: np.ndarray
    y_probability: np.ndarray
    y_prevalence: np.ndarray
    groups: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Explicit LR run containing predictions_*.npz, folds.json, and groups.tsv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Versioned destination for figures and their numerical sidecars.",
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _load_group_mapping(path: Path) -> Dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["enzyme_id", "group"]:
            raise ValueError(f"Unexpected groups.tsv header: {reader.fieldnames!r}")
        mapping = {row["enzyme_id"]: row["group"] for row in reader}
    if not mapping:
        raise ValueError(f"No groups in {path}")
    return mapping


def _task_payload(run_dir: Path, task: str) -> Dict[str, Any]:
    path = run_dir / f"predictions_{task}.npz"
    with np.load(path, allow_pickle=True) as payload:
        result = {
            "path": path,
            "enzyme_ids": tuple(str(value) for value in payload["enzyme_ids"]),
            "node_names": tuple(str(value) for value in payload["node_names"]),
            "y_true": np.asarray(payload["y_true"], dtype=int),
            "y_probability": np.asarray(payload["y_score"], dtype=float),
        }
    if result["y_true"].shape != result["y_probability"].shape:
        raise ValueError(f"{task}: truth and raw-probability shapes differ")
    if result["y_true"].shape[0] != len(result["enzyme_ids"]):
        raise ValueError(f"{task}: enzyme identifiers do not match prediction rows")
    probability = result["y_probability"]
    if not np.all(np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError(f"{task}: y_score is not a finite probability matrix")
    return result


def load_endpoints(run_dir: Path) -> tuple[Dict[str, EndpointData], Dict[str, Any]]:
    """Load raw OOF LR probabilities and reconstruct grouped prevalence."""

    run_dir = run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    folds_path = run_dir / "folds.json"
    groups_path = run_dir / "groups.tsv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("config", {}).get("model", {}).get("family") != "logistic":
        raise ValueError("The raw-LR audit requires a logistic-regression run")

    fold_set = FoldSet.from_json(folds_path)
    group_mapping = _load_group_mapping(groups_path)
    tasks = {task: _task_payload(run_dir, task) for task in ("acceptor", "donor")}
    if tasks["acceptor"]["enzyme_ids"] != tasks["donor"]["enzyme_ids"]:
        raise ValueError("Acceptor and donor prediction rows are not aligned")
    enzyme_ids = tasks["acceptor"]["enzyme_ids"]
    try:
        groups = np.asarray([group_mapping[name] for name in enzyme_ids], dtype=object)
    except KeyError as exc:
        raise ValueError(f"Missing persisted group for {exc.args[0]}") from exc
    if not np.array_equal(groups, fold_set.groups):
        raise ValueError("groups.tsv and folds.json do not agree in prediction-row order")

    endpoints: Dict[str, EndpointData] = {}
    for task, payload in tasks.items():
        prevalence = cross_fitted_prevalence(payload["y_true"], fold_set.as_cv())
        levels = ("class", "superclass", "pathway") if task == "acceptor" else ("donor",)
        for level in levels:
            columns = (
                list(range(len(payload["node_names"])))
                if task == "donor"
                else [
                    index
                    for index, node in enumerate(payload["node_names"])
                    if node.startswith(f"{level}::")
                ]
            )
            if not columns:
                raise ValueError(f"No eligible nodes found for endpoint {level}")
            endpoints[level] = EndpointData(
                name=level,
                node_names=tuple(payload["node_names"][index] for index in columns),
                y_true=payload["y_true"][:, columns],
                y_probability=payload["y_probability"][:, columns],
                y_prevalence=prevalence[:, columns],
                groups=groups,
            )

    provenance = {
        "source_run": str(run_dir),
        "source_config_hash": manifest.get("config_hash", run_dir.name),
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_folds_sha256": sha256_file(folds_path),
        "source_predictions": {
            task: {
                "path": str(payload["path"]),
                "sha256": sha256_file(payload["path"]),
            }
            for task, payload in tasks.items()
        },
        "model": manifest.get("config", {}).get("model", {}),
        "folds": {
            "scheme": fold_set.summary().get("scheme"),
            "n_groups": int(len(np.unique(groups))),
            "n_rows": int(len(groups)),
        },
    }
    return endpoints, provenance


def reliability_bins(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    group_index: np.ndarray,
    bootstrap_weights: np.ndarray,
    *,
    edges: np.ndarray = BIN_EDGES,
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Fixed-bin reliability with group-bootstrap frequency intervals."""

    y_true = np.asarray(y_true, dtype=int)
    y_probability = np.asarray(y_probability, dtype=float)
    if y_true.shape != y_probability.shape or y_true.ndim != 2:
        raise ValueError("Reliability inputs must be equally shaped 2D matrices")
    if y_true.shape[0] != len(group_index):
        raise ValueError("Group indices do not match reliability rows")

    n_groups = bootstrap_weights.shape[1]
    n_bins = len(edges) - 1
    bin_index = np.searchsorted(edges[1:-1], y_probability, side="right")
    flat_group = np.repeat(np.asarray(group_index, dtype=int), y_true.shape[1])
    flat_bin = bin_index.ravel()
    flat_true = y_true.ravel()
    flat_probability = y_probability.ravel()

    counts = np.zeros((n_groups, n_bins), dtype=float)
    positives = np.zeros((n_groups, n_bins), dtype=float)
    probability_sum = np.zeros((n_groups, n_bins), dtype=float)
    np.add.at(counts, (flat_group, flat_bin), 1.0)
    np.add.at(positives, (flat_group, flat_bin), flat_true)
    np.add.at(probability_sum, (flat_group, flat_bin), flat_probability)

    boot_counts = bootstrap_weights @ counts
    boot_positives = bootstrap_weights @ positives
    rows: List[Dict[str, Any]] = []
    for index in range(n_bins):
        count = float(counts[:, index].sum())
        positive = float(positives[:, index].sum())
        probability_total = float(probability_sum[:, index].sum())
        valid = boot_counts[:, index] > 0
        rates = np.divide(
            boot_positives[valid, index],
            boot_counts[valid, index],
        )
        rows.append(
            {
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": int(count),
                "mean_predicted": probability_total / count if count else None,
                "observed_frequency": positive / count if count else None,
                "observed_lower": (
                    float(np.quantile(rates, alpha / 2)) if rates.size else None
                ),
                "observed_upper": (
                    float(np.quantile(rates, 1 - alpha / 2)) if rates.size else None
                ),
            }
        )
    return rows


def pooled_metrics(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    y_prevalence: np.ndarray,
    bins: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    probability = np.clip(np.asarray(y_probability, dtype=float), EPS, 1.0 - EPS)
    truth = np.asarray(y_true, dtype=float)
    prevalence = np.asarray(y_prevalence, dtype=float)
    raw_brier = float(np.mean((probability - truth) ** 2))
    baseline_brier = float(np.mean((prevalence - truth) ** 2))
    ece = sum(
        row["count"]
        * abs(float(row["observed_frequency"]) - float(row["mean_predicted"]))
        for row in bins
        if row["count"]
    ) / truth.size
    return {
        "n_rows": int(truth.shape[0]),
        "n_nodes": int(truth.shape[1]),
        "n_positive_cells": int(truth.sum()),
        "positive_cell_prevalence": float(truth.mean()),
        "pooled_log_loss": float(
            np.mean(-(truth * np.log(probability) + (1.0 - truth) * np.log(1.0 - probability)))
        ),
        "pooled_brier": raw_brier,
        "cross_fitted_prevalence_brier": baseline_brier,
        "brier_skill_vs_cross_fitted_prevalence": (
            1.0 - raw_brier / baseline_brier if baseline_brier > 0 else float("nan")
        ),
        "pooled_ece_10_fixed_bins": float(ece),
    }


def brier_skill_interval(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    y_prevalence: np.ndarray,
    group_index: np.ndarray,
    bootstrap_weights: np.ndarray,
    *,
    alpha: float = 0.05,
) -> Dict[str, float]:
    n_groups = bootstrap_weights.shape[1]
    raw_error = np.sum((y_probability - y_true) ** 2, axis=1)
    baseline_error = np.sum((y_prevalence - y_true) ** 2, axis=1)
    raw_group = np.bincount(group_index, weights=raw_error, minlength=n_groups)
    baseline_group = np.bincount(
        group_index, weights=baseline_error, minlength=n_groups
    )
    raw_boot = bootstrap_weights @ raw_group
    baseline_boot = bootstrap_weights @ baseline_group
    valid = baseline_boot > 0
    skill = 1.0 - raw_boot[valid] / baseline_boot[valid]
    return {
        "lower": float(np.quantile(skill, alpha / 2)),
        "upper": float(np.quantile(skill, 1 - alpha / 2)),
    }


def selective_curve(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    group_index: np.ndarray,
    bootstrap_weights: np.ndarray,
    *,
    thresholds: Iterable[float] = np.linspace(0.01, 0.99, 99),
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Raw threshold performance with cluster-bootstrap confidence bands."""

    truth = np.asarray(y_true, dtype=bool)
    probability = np.asarray(y_probability, dtype=float)
    n_groups = bootstrap_weights.shape[1]
    rows_per_group = np.bincount(group_index, minlength=n_groups).astype(float)
    positives_per_row = truth.sum(axis=1)
    positives_per_group = np.bincount(
        group_index, weights=positives_per_row, minlength=n_groups
    )

    results: List[Dict[str, Any]] = []
    for threshold in thresholds:
        predicted = probability >= threshold
        true_calls_per_row = (predicted & truth).sum(axis=1)
        calls_per_row = predicted.sum(axis=1)
        covered = predicted.any(axis=1)
        hit = (predicted & truth).any(axis=1)
        aggregates = {
            "true_calls": np.bincount(
                group_index, weights=true_calls_per_row, minlength=n_groups
            ),
            "calls": np.bincount(group_index, weights=calls_per_row, minlength=n_groups),
            "covered": np.bincount(
                group_index, weights=covered.astype(float), minlength=n_groups
            ),
            "hits": np.bincount(
                group_index, weights=hit.astype(float), minlength=n_groups
            ),
        }
        boot = {name: bootstrap_weights @ values for name, values in aggregates.items()}
        boot_rows = bootstrap_weights @ rows_per_group
        boot_positives = bootstrap_weights @ positives_per_group

        point_true = float(aggregates["true_calls"].sum())
        point_calls = float(aggregates["calls"].sum())
        point_covered = float(aggregates["covered"].sum())
        point_hits = float(aggregates["hits"].sum())
        point_rows = float(rows_per_group.sum())
        point_positives = float(positives_per_group.sum())

        metric_arrays = {
            "precision": np.divide(
                boot["true_calls"],
                boot["calls"],
                out=np.full_like(boot["calls"], np.nan),
                where=boot["calls"] > 0,
            ),
            "recorded_label_recall": np.divide(
                boot["true_calls"],
                boot_positives,
                out=np.full_like(boot_positives, np.nan),
                where=boot_positives > 0,
            ),
            "coverage": np.divide(
                boot["covered"],
                boot_rows,
                out=np.full_like(boot_rows, np.nan),
                where=boot_rows > 0,
            ),
            "hit_rate_among_covered": np.divide(
                boot["hits"],
                boot["covered"],
                out=np.full_like(boot["covered"], np.nan),
                where=boot["covered"] > 0,
            ),
        }
        point_metrics = {
            "precision": point_true / point_calls if point_calls else None,
            "recorded_label_recall": (
                point_true / point_positives if point_positives else None
            ),
            "coverage": point_covered / point_rows if point_rows else None,
            "hit_rate_among_covered": (
                point_hits / point_covered if point_covered else None
            ),
        }
        row: Dict[str, Any] = {
            "threshold": float(threshold),
            "n_calls": int(point_calls),
            "n_covered": int(point_covered),
        }
        for name, values in metric_arrays.items():
            finite = values[np.isfinite(values)]
            row[name] = point_metrics[name]
            row[f"{name}_lower"] = (
                float(np.quantile(finite, alpha / 2)) if finite.size else None
            )
            row[f"{name}_upper"] = (
                float(np.quantile(finite, 1 - alpha / 2)) if finite.size else None
            )
        results.append(row)
    return results


def audit_endpoint(
    endpoint: EndpointData,
    group_index: np.ndarray,
    bootstrap_weights: np.ndarray,
) -> Dict[str, Any]:
    bins = reliability_bins(
        endpoint.y_true,
        endpoint.y_probability,
        group_index,
        bootstrap_weights,
    )
    metrics = pooled_metrics(
        endpoint.y_true,
        endpoint.y_probability,
        endpoint.y_prevalence,
        bins,
    )
    metrics["brier_skill_group_bootstrap_95ci"] = brier_skill_interval(
        endpoint.y_true,
        endpoint.y_probability,
        endpoint.y_prevalence,
        group_index,
        bootstrap_weights,
    )

    nodes: List[Dict[str, Any]] = []
    for column, name in enumerate(endpoint.node_names):
        node_bins = reliability_bins(
            endpoint.y_true[:, column : column + 1],
            endpoint.y_probability[:, column : column + 1],
            group_index,
            bootstrap_weights,
        )
        node_metrics = pooled_metrics(
            endpoint.y_true[:, column : column + 1],
            endpoint.y_probability[:, column : column + 1],
            endpoint.y_prevalence[:, column : column + 1],
            node_bins,
        )
        nodes.append({"node": name, "metrics": node_metrics, "reliability": node_bins})

    return {
        "endpoint": endpoint.name,
        "metrics": metrics,
        "reliability": bins,
        "selective_curve": selective_curve(
            endpoint.y_true,
            endpoint.y_probability,
            group_index,
            bootstrap_weights,
        ),
        "nodes": nodes,
    }


def _style_axis(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(P.FAINT_INK)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=P.MUTED_INK, width=0.8)
    ax.xaxis.label.set_color(P.INK)
    ax.yaxis.label.set_color(P.INK)


def _plot_reliability(ax, bins: Sequence[Mapping[str, Any]], color: str) -> None:
    populated = [row for row in bins if row["count"]]
    x = np.asarray([row["mean_predicted"] for row in populated], dtype=float)
    y = np.asarray([row["observed_frequency"] for row in populated], dtype=float)
    lower = np.asarray([row["observed_lower"] for row in populated], dtype=float)
    upper = np.asarray([row["observed_upper"] for row in populated], dtype=float)
    counts = np.asarray([row["count"] for row in populated], dtype=float)
    sizes = 10.0 + 42.0 * np.sqrt(counts / max(counts.max(), 1.0))
    ax.plot([0, 1], [0, 1], color=P.RULE, lw=1.0, ls=(0, (2, 2)), zorder=1)
    if x.size:
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y - lower, upper - y]),
            color=color,
            lw=1.25,
            elinewidth=0.85,
            capsize=1.8,
            zorder=2,
        )
        ax.scatter(
            x,
            y,
            s=sizes,
            facecolor=color,
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    _style_axis(ax)


def _save_figure(fig, stem: Path, dpi: int) -> List[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for suffix in (".pdf", ".svg", ".png"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


def plot_overview(
    audits: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    dpi: int,
    run_name: str,
) -> List[Path]:
    colors = dict(zip(ENDPOINT_ORDER, P.plasma_middle_colors(4)))
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.3), sharex=True, sharey=True)
    for letter, endpoint, ax in zip("ABCD", ENDPOINT_ORDER, axes.ravel()):
        audit = audits[endpoint]
        _plot_reliability(ax, audit["reliability"], colors[endpoint])
        metrics = audit["metrics"]
        ax.set_title(
            f"{letter}   {ENDPOINT_LABELS[endpoint]} ({metrics['n_nodes']} classifiers)",
            loc="left",
            fontsize=10,
            color=P.INK,
        )
        ax.text(
            0.98,
            0.04,
            f"ECE = {metrics['pooled_ece_10_fixed_bins']:.3f}\n"
            f"Brier = {metrics['pooled_brier']:.3f}\n"
            f"prevalence Brier = {metrics['cross_fitted_prevalence_brier']:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=P.MUTED_INK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.5},
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed recorded-positive frequency")
    for ax in axes[-1, :]:
        ax.set_xlabel("Mean raw LR probability")
    fig.suptitle(
        f"Out-of-the-box LR reliability before calibration — grouped OOF run {run_name}",
        x=0.07,
        ha="left",
        fontsize=12,
        color=P.INK,
    )
    fig.text(
        0.07,
        0.01,
        "Fixed 0.1 probability bins; vertical bars are 95% LOUGO-group bootstrap intervals; "
        "marker area reflects enzyme–classifier cells in a bin. The diagonal is perfect reliability.",
        fontsize=7.5,
        color=P.MUTED_INK,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.09, hspace=0.25, wspace=0.18)
    return _save_figure(fig, output_dir / "raw_lr_reliability_overview", dpi)


def plot_per_classifier(
    endpoint: str,
    audit: Mapping[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    run_name: str,
    color: str,
) -> List[Path]:
    nodes = audit["nodes"]
    n_columns = 4 if len(nodes) > 24 else (3 if len(nodes) > 2 else len(nodes))
    n_rows = int(math.ceil(len(nodes) / n_columns))
    figure_height = max(3.9, 2.55 * n_rows)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(3.0 * n_columns, figure_height),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for index, (node, ax) in enumerate(zip(nodes, axes.ravel())):
        _plot_reliability(ax, node["reliability"], color)
        label = node["node"].split("::", 1)[-1]
        ax.set_title(
            f"{index + 1}. {textwrap.fill(label, 24)}",
            loc="left",
            fontsize=7.1,
            color=P.INK,
            pad=3,
        )
        metrics = node["metrics"]
        ax.text(
            0.97,
            0.04,
            f"n+={metrics['n_positive_cells']}  "
            f"BSS={metrics['brier_skill_vs_cross_fitted_prevalence']:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.2,
            color=P.MUTED_INK,
        )
        ax.set_xticks((0.0, 0.5, 1.0))
        ax.set_yticks((0.0, 0.5, 1.0))
        ax.tick_params(labelsize=6.5)
    for ax in axes.ravel()[len(nodes) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel("Observed", fontsize=7)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Raw LR probability", fontsize=7)
    fig.suptitle(
        f"Raw grouped-OOF reliability for every {ENDPOINT_LABELS[endpoint].lower()} "
        f"classifier — run {run_name}",
        x=0.06,
        ha="left",
        fontsize=11,
        color=P.INK,
        y=0.992,
    )
    fig.text(
        0.06,
        0.006,
        "Fixed 0.1 bins; 95% LOUGO-group bootstrap intervals. "
        "BSS is Brier skill versus group-cross-fitted prevalence; BSS < 0 means the raw LR probability is worse.",
        fontsize=7,
        color=P.MUTED_INK,
    )
    fig.subplots_adjust(
        left=0.06,
        right=0.985,
        top=0.78 if n_rows == 1 else (0.945 if n_rows > 4 else 0.88),
        bottom=0.22 if n_rows == 1 else (0.035 if n_rows > 4 else 0.08),
        hspace=0.42,
        wspace=0.18,
    )
    return _save_figure(
        fig,
        output_dir / f"raw_lr_reliability_per_classifier_{endpoint}",
        dpi,
    )


def plot_brier(
    audits: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    dpi: int,
    run_name: str,
) -> List[Path]:
    colors = dict(zip(ENDPOINT_ORDER, P.plasma_middle_colors(4)))
    fig, (ax_summary, ax_nodes) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    positions = np.arange(len(ENDPOINT_ORDER))
    skills = np.asarray(
        [audits[name]["metrics"]["brier_skill_vs_cross_fitted_prevalence"] for name in ENDPOINT_ORDER]
    )
    intervals = [
        audits[name]["metrics"]["brier_skill_group_bootstrap_95ci"]
        for name in ENDPOINT_ORDER
    ]
    yerr = np.vstack(
        [
            skills - np.asarray([interval["lower"] for interval in intervals]),
            np.asarray([interval["upper"] for interval in intervals]) - skills,
        ]
    )
    ax_summary.axhline(0, color=P.FAINT_INK, lw=0.9, zorder=1)
    ax_summary.bar(
        positions,
        skills,
        color=[colors[name] for name in ENDPOINT_ORDER],
        edgecolor="white",
        linewidth=0.6,
        width=0.72,
        zorder=2,
    )
    ax_summary.errorbar(
        positions,
        skills,
        yerr=yerr,
        fmt="none",
        ecolor=P.INK,
        elinewidth=0.9,
        capsize=2.5,
        zorder=3,
    )
    ax_summary.set_xticks(positions)
    ax_summary.set_xticklabels([ENDPOINT_LABELS[name].replace("Acceptor ", "") for name in ENDPOINT_ORDER])
    ax_summary.set_ylabel("Pooled Brier skill vs grouped prevalence")
    ax_summary.set_title("A   Endpoint-level probability accuracy", loc="left", fontsize=10)

    for position, endpoint in enumerate(ENDPOINT_ORDER):
        values = np.asarray(
            [node["metrics"]["brier_skill_vs_cross_fitted_prevalence"] for node in audits[endpoint]["nodes"]]
        )
        offsets = np.linspace(-0.16, 0.16, len(values)) if len(values) > 1 else np.zeros(1)
        order = np.argsort(values)
        ax_nodes.scatter(
            position + offsets,
            values[order],
            s=28,
            facecolor=colors[endpoint],
            edgecolor="white",
            linewidth=0.55,
            alpha=0.9,
            zorder=2,
        )
        ax_nodes.plot(
            [position - 0.22, position + 0.22],
            [np.median(values), np.median(values)],
            color=P.INK,
            lw=1.3,
            zorder=3,
        )
    ax_nodes.axhline(0, color=P.FAINT_INK, lw=0.9, zorder=1)
    ax_nodes.set_xticks(positions)
    ax_nodes.set_xticklabels([ENDPOINT_LABELS[name].replace("Acceptor ", "") for name in ENDPOINT_ORDER])
    ax_nodes.set_ylabel("Per-classifier Brier skill")
    ax_nodes.set_title("B   Variation hidden by endpoint pooling", loc="left", fontsize=10)
    for ax in (ax_summary, ax_nodes):
        _style_axis(ax)
        ax.tick_params(axis="x", labelrotation=18)
    fig.suptitle(
        f"Do raw LR probabilities beat a grouped prevalence-only predictor? — run {run_name}",
        x=0.06,
        ha="left",
        fontsize=12,
        color=P.INK,
    )
    fig.text(
        0.06,
        0.012,
        "Positive Brier skill is better than predicting each classifier's training-fold prevalence. "
        "Bars carry 95% LOUGO-group bootstrap intervals; horizontal marks in B are medians.",
        fontsize=7.5,
        color=P.MUTED_INK,
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.2, wspace=0.28)
    return _save_figure(fig, output_dir / "raw_lr_brier_skill", dpi)


def plot_selective(
    audits: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    dpi: int,
    run_name: str,
) -> List[Path]:
    metric_styles = {
        "precision": ("Precision of label calls", "-"),
        "recorded_label_recall": ("Recorded-label recall", (0, (5, 2))),
        "coverage": ("Coverage", (0, (2, 1))),
        "hit_rate_among_covered": ("Hit rate among covered", (0, (1, 1))),
    }
    metric_colors = dict(zip(metric_styles, P.plasma_middle_colors(4)))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.7), sharex=True, sharey=True)
    for letter, endpoint, ax in zip("ABCD", ENDPOINT_ORDER, axes.ravel()):
        rows = audits[endpoint]["selective_curve"]
        threshold = np.asarray([row["threshold"] for row in rows])
        for metric, (label, linestyle) in metric_styles.items():
            value = np.asarray(
                [np.nan if row[metric] is None else row[metric] for row in rows],
                dtype=float,
            )
            lower = np.asarray(
                [np.nan if row[f"{metric}_lower"] is None else row[f"{metric}_lower"] for row in rows],
                dtype=float,
            )
            upper = np.asarray(
                [np.nan if row[f"{metric}_upper"] is None else row[f"{metric}_upper"] for row in rows],
                dtype=float,
            )
            ax.plot(
                threshold,
                value,
                color=metric_colors[metric],
                ls=linestyle,
                lw=1.7,
                label=label,
                zorder=3,
            )
            ax.fill_between(
                threshold,
                lower,
                upper,
                color=metric_colors[metric],
                alpha=0.08,
                linewidth=0,
                zorder=1,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(
            f"{letter}   {ENDPOINT_LABELS[endpoint]}",
            loc="left",
            fontsize=10,
            color=P.INK,
        )
        _style_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Metric value")
    for ax in axes[-1, :]:
        ax.set_xlabel("Raw LR probability threshold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.93),
        fontsize=8,
    )
    fig.suptitle(
        f"Raw-score operating behavior before calibration — grouped OOF run {run_name}",
        x=0.065,
        ha="left",
        fontsize=12,
        color=P.INK,
    )
    fig.text(
        0.065,
        0.012,
        "Shading is the 95% LOUGO-group bootstrap interval. Coverage is the fraction of enzymes with ≥1 call; "
        "hit rate is the fraction of covered enzymes with ≥1 recorded-positive call.",
        fontsize=7.3,
        color=P.MUTED_INK,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.09, hspace=0.23, wspace=0.2)
    return _save_figure(fig, output_dir / "raw_lr_selective_performance", dpi)


def write_sidecars(
    audits: Mapping[str, Mapping[str, Any]],
    provenance: Mapping[str, Any],
    bootstrap_provenance: Mapping[str, Any],
    output_dir: Path,
    *,
    n_boot: int,
    seed: int,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = output_dir / "raw_lr_calibration_audit.json"
    payload = {
        "status": "raw_grouped_oof_lr_calibration_audit_before_recalibration",
        "probability_semantics": (
            "Observed frequencies are frequencies of recorded positive labels; "
            "untested is not established inactive."
        ),
        "binning": {
            "scheme": "fixed_width_probability_bins",
            "edges": BIN_EDGES,
        },
        "uncertainty": {
            "procedure": "funcpred-group-bootstrap-v1",
            "resampling_unit": "persisted LOUGO@70 group",
            "n_boot": n_boot,
            "seed": seed,
            "interval": 0.95,
            "bootstrap_provenance": bootstrap_provenance,
        },
        "provenance": provenance,
        "endpoints": audits,
    }
    stats_path.write_text(json.dumps(_json_value(payload), indent=2) + "\n", encoding="utf-8")

    endpoint_path = output_dir / "raw_lr_calibration_endpoints.tsv"
    with endpoint_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "endpoint",
            "n_rows",
            "n_nodes",
            "n_positive_cells",
            "positive_cell_prevalence",
            "pooled_log_loss",
            "pooled_brier",
            "cross_fitted_prevalence_brier",
            "brier_skill_vs_cross_fitted_prevalence",
            "brier_skill_lower",
            "brier_skill_upper",
            "pooled_ece_10_fixed_bins",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for endpoint in ENDPOINT_ORDER:
            metrics = audits[endpoint]["metrics"]
            interval = metrics["brier_skill_group_bootstrap_95ci"]
            writer.writerow(
                {
                    **{field: metrics.get(field) for field in fields if field != "endpoint"},
                    "endpoint": endpoint,
                    "brier_skill_lower": interval["lower"],
                    "brier_skill_upper": interval["upper"],
                }
            )

    node_path = output_dir / "raw_lr_calibration_nodes.tsv"
    with node_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "endpoint",
            "node",
            "n_positive_cells",
            "positive_cell_prevalence",
            "pooled_log_loss",
            "pooled_brier",
            "cross_fitted_prevalence_brier",
            "brier_skill_vs_cross_fitted_prevalence",
            "pooled_ece_10_fixed_bins",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for endpoint in ENDPOINT_ORDER:
            for node in audits[endpoint]["nodes"]:
                metrics = node["metrics"]
                writer.writerow(
                    {
                        "endpoint": endpoint,
                        "node": node["node"],
                        **{field: metrics.get(field) for field in fields[2:]},
                    }
                )
    return [stats_path, endpoint_path, node_path]


def run(
    run_dir: Path,
    output_dir: Path,
    *,
    n_boot: int,
    seed: int,
    dpi: int,
) -> List[Path]:
    endpoints, provenance = load_endpoints(run_dir)
    bootstrap = make_group_bootstrap_draws(
        next(iter(endpoints.values())).groups,
        n_boot=n_boot,
        random_state=seed,
        paired=True,
    )
    audits = {
        endpoint: audit_endpoint(
            endpoints[endpoint], bootstrap.group_index, bootstrap.weights
        )
        for endpoint in ENDPOINT_ORDER
    }
    output_dir = output_dir.resolve()
    written: List[Path] = []
    written.extend(
        plot_overview(audits, output_dir, dpi=dpi, run_name=run_dir.name)
    )
    colors = dict(zip(ENDPOINT_ORDER, P.plasma_middle_colors(4)))
    for endpoint in ENDPOINT_ORDER:
        written.extend(
            plot_per_classifier(
                endpoint,
                audits[endpoint],
                output_dir,
                dpi=dpi,
                run_name=run_dir.name,
                color=colors[endpoint],
            )
        )
    written.extend(plot_brier(audits, output_dir, dpi=dpi, run_name=run_dir.name))
    written.extend(
        plot_selective(audits, output_dir, dpi=dpi, run_name=run_dir.name)
    )
    written.extend(
        write_sidecars(
            audits,
            provenance,
            bootstrap.provenance,
            output_dir,
            n_boot=n_boot,
            seed=seed,
        )
    )
    return written


def main() -> None:
    args = parse_args()
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.sans-serif": P.FONT_FAMILY}
    )
    written = run(
        args.run,
        args.output_dir,
        n_boot=args.n_boot,
        seed=args.seed,
        dpi=args.dpi,
    )
    for path in written:
        try:
            display = path.resolve().relative_to(REPO_ROOT)
        except ValueError:
            display = path.resolve()
        print(f"wrote {display}")


if __name__ == "__main__":
    main()
