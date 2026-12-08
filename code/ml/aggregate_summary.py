#!/usr/bin/env python3
"""Summarize the older pickle-based benchmark and render its comparison panels.

Produce:
1) one condensed TSV focused on train vs test donor/acceptor AP+AUROC
2) battery comparison plot with class-level point overlays and expected-random lines
3) architecture-only boxplots to summarize run-to-run metric variance
4) architecture grid-search boxplots across all tested parameter trials (5-fold CV)

Usage:
  python code/ml/aggregate_summary.py --run_name 20260318_174804

Optional:
  python code/ml/aggregate_summary.py \
    --input_glob "data/ml/results/v12/**/metrics_v12_*.json" \
    --run_name <run_name_from_training> \
    --output_tsv data/ml/results/v12/<run_name_from_training>/results/model_compare_condensed.tsv \
    --plot_prefix data/ml/results/v12/<run_name_from_training>/results/model_compare \
    --mixedlm_output_tsv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
try:
    from dummy_baseline import compute_dummy_baseline_from_metrics_payload
except Exception:  # pragma: no cover
    compute_dummy_baseline_from_metrics_payload = None
try:
    import statsmodels.formula.api as smf
except Exception:  # pragma: no cover
    smf = None
try:
    from scipy.stats import kruskal, mannwhitneyu, spearmanr, theilslopes, wilcoxon
except Exception:  # pragma: no cover
    kruskal = None
    mannwhitneyu = None
    spearmanr = None
    theilslopes = None
    wilcoxon = None

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"


DEFAULT_INPUT_GLOB = "data/ml/results/v12/**/metrics_v12_*.json"
DEFAULT_OUTPUT_TSV = "data/ml/results/v12/model_compare_condensed.tsv"
MODE_ALIAS_MAP = {
    "concat": "esm3_concat",
    "func_logit": "esm3_func_logit",
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}
TARGET_MODES = ["esmc_seq_embed", "esm3_struc_embed", "esm3_func_logit", "esm3_concat"]
BATTERY_MODE_ORDER = ["esmc_seq_embed", "esm3_struc_embed", "esm3_func_logit", "esm3_concat"]
MODE_LABELS = {
    "esm3_func_logit": "ESM3:FuncLogit",
    "esm3_struc_embed": "ESM3:StrucEmbed",
    "esm3_concat": "ESM3:FL-SE",
    "esmc_seq_embed": "ESMC:SeqEmbed",
}


def normalize_mode_name(mode: Any) -> str:
    return MODE_ALIAS_MAP.get(str(mode), str(mode))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize v12 battery train/test and architecture variance.")
    parser.add_argument("--input_glob", default=DEFAULT_INPUT_GLOB)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--output_tsv", default=None)
    parser.add_argument("--plot_prefix", default=None)
    parser.add_argument(
        "--show_outliers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show jittered outlier points in architecture grid variability plot (default: false).",
    )
    parser.add_argument(
        "--mixedlm_output_tsv",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Optional mixed-effects output path. If provided without value, uses default plot_prefix-based path.",
    )
    parser.add_argument(
        "--test_predictions_override",
        default=None,
        help=(
            "Optional predictions_v12 TSV used to recompute held-out test rows before plotting. "
            "Use this for appended assay/test predictions while keeping train metrics unchanged."
        ),
    )
    parser.add_argument(
        "--publication_subset_plot",
        nargs="?",
        const="__AUTO__",
        default=None,
        help=(
            "Optional compact donor/acceptor AP plot path. If provided without a value, "
            "uses <plot_prefix>_battery_train_test_publication_subset.pdf."
        ),
    )
    parser.add_argument(
        "--publication_test_variant",
        default="esm3_func_logit_struc_step10",
        help="Test variant to use for --publication_subset_plot and test prediction overrides.",
    )
    return parser.parse_args()


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(out):
        return None
    return out


def _format_p_value(p_value: Any) -> str:
    value = _safe_float(p_value)
    if value is None:
        return "p=n/a"
    if value < 1e-4:
        return "p<1e-4"
    return f"p={value:.3g}"


def _p_to_stars(p_value: Any) -> str:
    value = _safe_float(p_value)
    if value is None:
        return "n/a"
    if value < 1e-4:
        return "****"
    if value < 1e-3:
        return "***"
    if value < 1e-2:
        return "**"
    if value < 0.05:
        return "*"
    return "ns"


def _write_stats_tsv(rows: List[Dict[str, Any]], out_path: str) -> None:
    if not rows:
        return
    stats_path = str(Path(out_path).with_suffix("")) + "_stats.tsv"
    stats_df = pd.DataFrame(rows)
    for col in (
        "statistic",
        "p_value",
        "rho",
        "slope",
        "slope_a",
        "slope_b",
        "slope_low_95",
        "slope_high_95",
        "intercept",
        "median_slope",
        "slope_diff",
        "slope_diff_low_95",
        "slope_diff_high_95",
        "median_a",
        "median_b",
        "median_low",
        "median_high",
    ):
        if col in stats_df.columns:
            stats_df[col] = pd.to_numeric(stats_df[col], errors="coerce").round(6)
    stats_df.to_csv(stats_path, sep="\t", index=False)
    print(f"[INFO] Wrote stats -> {stats_path}")


def _extract_run_index(path: str) -> Optional[int]:
    match = re.search(r"metrics_v12_(\d+)\.json$", path)
    return int(match.group(1)) if match else None


def _extract_run_name(path: str) -> str:
    p = Path(path)
    parts = p.parts
    # Expected nested layout: .../v12/<run_name>/results/run_<i>/metrics_v12_<i>.json
    if "v12" in parts:
        idx = parts.index("v12")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    # Legacy fallback: .../v12/<run_name>/metrics_v12_<i>.json
    return p.parent.name


def _weighted_aggregate(block: Dict[str, Any]) -> Dict[str, Any]:
    return dict(((block or {}).get("aggregates") or {}).get("weighted_by_class_size") or {})


def _expected_random_from_labels(labels: Dict[str, Dict[str, Any]]) -> Optional[float]:
    if not labels:
        return None
    class_sizes: List[float] = []
    n_eval_vals: List[float] = []
    for item in labels.values():
        class_size = _safe_float(item.get("positive_total"))
        if class_size is None:
            class_size = _safe_float(item.get("class_size"))
        n_eval = _safe_float(item.get("num_evaluated"))
        if class_size is None or class_size <= 0:
            continue
        if n_eval is None or n_eval <= 0:
            continue
        class_sizes.append(class_size)
        n_eval_vals.append(n_eval)
    if not class_sizes or not n_eval_vals:
        return None
    n_eval = float(np.median(n_eval_vals))
    total = float(sum(class_sizes))
    if n_eval <= 0 or total <= 0:
        return None
    return float(sum(v * v for v in class_sizes) / (n_eval * total))


def _extract_rows(
    payload: Dict[str, Any], source_file: str, run_name: str, run_idx: Optional[int]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    battery_rows: List[Dict[str, Any]] = []
    class_rows: List[Dict[str, Any]] = []
    architecture_rows: List[Dict[str, Any]] = []
    architecture_trial_rows: List[Dict[str, Any]] = []

    for run in payload.get("architecture_runs") or []:
        mode = normalize_mode_name(run.get("mode"))
        arch_tasks: List[Tuple[str, str]] = [("donor_loocv", "donor")]
        for level in ("class", "superclass", "pathway"):
            key = f"acceptor_{level}_loocv"
            if key in run:
                arch_tasks.append((key, f"acceptor_{level}"))
        for task_key, task_name in arch_tasks:
            task_block = run.get(task_key) or {}
            block = task_block.get("max_identity_100") or {}
            agg = _weighted_aggregate(block)
            architecture_rows.append(
                {
                    "source_file": source_file,
                    "run_name": run_name,
                    "run_index": run_idx,
                    "mode": mode,
                    "task": task_name,
                    "aupr": _safe_float(agg.get("average_precision")),
                    "auroc": _safe_float(agg.get("auroc")),
                }
            )

    for trial in payload.get("architecture_tuning_trials") or []:
        mode = normalize_mode_name(trial.get("mode"))
        task_name = str(trial.get("task"))
        if task_name not in {"donor", "acceptor_class", "acceptor_superclass", "acceptor_pathway"}:
            continue
        architecture_trial_rows.append(
            {
                "source_file": source_file,
                "run_name": run_name,
                "run_index": run_idx,
                "mode": mode,
                "task": task_name,
                "aupr": _safe_float(trial.get("micro_aupr_cv")),
                "auroc": _safe_float(trial.get("micro_auroc_cv")),
                "n_splits": trial.get("n_splits"),
                "C": _safe_float(trial.get("C")),
                "penalty": trial.get("penalty"),
                "solver": trial.get("solver"),
                "tol": _safe_float(trial.get("tol")),
            }
        )

    for run in payload.get("battery_runs") or []:
        mode = normalize_mode_name(run.get("feature_set"))
        test_variant = run.get("test_variant")
        loocv_tasks: List[Tuple[str, str]] = [("donor_loocv", "donor")]
        for level in ("class", "superclass", "pathway"):
            key = f"acceptor_{level}_loocv"
            if key in run:
                loocv_tasks.append((key, f"acceptor_{level}"))
        for task_key, task_name in loocv_tasks:
            block_all = run.get(task_key) or {}
            threshold_blocks = [
                (str(k), dict(v or {}))
                for k, v in block_all.items()
                if str(k).startswith("max_identity_")
            ]
            if not threshold_blocks:
                threshold_blocks = [("max_identity_100", dict(block_all))]
            for threshold, block in threshold_blocks:
                agg = _weighted_aggregate(block)
                labels = dict(block.get("labels") or {})
                expected_random = _expected_random_from_labels(labels)
                battery_rows.append(
                    {
                        "source_file": source_file,
                        "run_name": run_name,
                        "run_index": run_idx,
                        "mode": mode,
                        "task": task_name,
                        "split": "train",
                        "threshold": threshold,
                        "train_variant": run.get("train_variant"),
                        "test_variant": test_variant,
                        "aupr": _safe_float(agg.get("average_precision")),
                        "auroc": _safe_float(agg.get("auroc")),
                        "expected_random_aupr": expected_random,
                        "n_labels": int(len(labels)),
                    }
                )
                for label_name, stats in labels.items():
                    class_rows.append(
                        {
                            "source_file": source_file,
                            "run_name": run_name,
                            "run_index": run_idx,
                            "mode": mode,
                            "task": task_name,
                            "split": "train",
                            "threshold": threshold,
                            "train_variant": run.get("train_variant"),
                            "test_variant": test_variant,
                            "label": label_name,
                            "class_size": _safe_float(stats.get("class_size")) or _safe_float(stats.get("positive_total")),
                            "num_evaluated": _safe_float(stats.get("num_evaluated")),
                            "positive_total": _safe_float(stats.get("positive_total")),
                            "negative_total": _safe_float(stats.get("negative_total")),
                            "aupr": _safe_float(stats.get("average_precision")),
                            "auroc": _safe_float(stats.get("auroc")),
                        }
                    )

        test_tasks: List[Tuple[str, str]] = [("donor_test", "donor")]
        for level in ("class", "superclass", "pathway"):
            key = f"acceptor_{level}_test"
            if key in run:
                test_tasks.append((key, f"acceptor_{level}"))
        for task_key, task_name in test_tasks:
            block = run.get(task_key) or {}
            agg = _weighted_aggregate(block)
            labels = dict(block.get("labels") or {})
            if not agg:
                continue
            expected_random = _expected_random_from_labels(labels)
            battery_rows.append(
                {
                    "source_file": source_file,
                    "run_name": run_name,
                    "run_index": run_idx,
                    "mode": mode,
                    "task": task_name,
                    "split": "test",
                    "threshold": "test_set",
                    "train_variant": run.get("train_variant"),
                    "test_variant": test_variant,
                    "aupr": _safe_float(agg.get("average_precision")),
                    "auroc": _safe_float(agg.get("auroc")),
                    "expected_random_aupr": expected_random,
                    "n_labels": int(len(labels)),
                }
            )
            for label_name, stats in labels.items():
                class_rows.append(
                    {
                        "source_file": source_file,
                        "run_name": run_name,
                        "run_index": run_idx,
                        "mode": mode,
                        "task": task_name,
                        "split": "test",
                        "threshold": "test_set",
                        "train_variant": run.get("train_variant"),
                        "test_variant": test_variant,
                        "label": label_name,
                        "class_size": _safe_float(stats.get("class_size")) or _safe_float(stats.get("positive_total")),
                        "num_evaluated": _safe_float(stats.get("num_evaluated")),
                        "positive_total": _safe_float(stats.get("positive_total")),
                        "negative_total": _safe_float(stats.get("negative_total")),
                        "aupr": _safe_float(stats.get("average_precision")),
                        "auroc": _safe_float(stats.get("auroc")),
                    }
                )
    return battery_rows, class_rows, architecture_rows, architecture_trial_rows


def _plasma_middle_colors() -> List[str]:
    cmap = plt.colormaps["plasma"]
    rgba = [cmap(x) for x in np.linspace(0.0, 1.0, 6)]
    hexes = [
        "#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        for c in rgba
    ]
    return hexes[1:-1]


def _mode_color_map(modes: Sequence[str]) -> Dict[str, str]:
    # Keep one global mode->color map so battery and architecture plots use identical base colors.
    palette = list(reversed(_plasma_middle_colors()))
    base_map: Dict[str, str] = {}
    for i, mode in enumerate(TARGET_MODES):
        base_map[mode] = palette[i % len(palette)]
    # Ensure colors are available for modes not in TARGET_MODES.
    unseen_modes = [m for m in modes if m not in base_map]
    for i, mode in enumerate(unseen_modes):
        base_map[mode] = palette[(len(TARGET_MODES) + i) % len(palette)]
    return {mode: base_map[mode] for mode in modes}


def _task_label(task_name: str) -> str:
    if task_name == "donor":
        return "Donor"
    if task_name == "acceptor_class":
        return "Acceptor"
    if task_name == "acceptor_superclass":
        return "Acceptor Superclass"
    if task_name == "acceptor_pathway":
        return "Acceptor Pathway"
    return str(task_name)


def _plot_battery_train_test(
    agg: pd.DataFrame, cls: pd.DataFrame, out_path: str
) -> None:
    if agg.empty:
        return
    # Main comparison plot: only primary setup (CD-HIT 100 LOOCV + base matched train/test variant).
    if "threshold" in agg.columns:
        agg = agg.loc[(agg["split"] != "train") | (agg["threshold"] == "max_identity_100")].copy()
    if "threshold" in cls.columns:
        cls = cls.loc[(cls["split"] != "train") | (cls["threshold"] == "max_identity_100")].copy()
    if {"train_variant", "test_variant"}.issubset(agg.columns):
        agg = agg.loc[agg["test_variant"] == agg["train_variant"]].copy()
    if {"train_variant", "test_variant"}.issubset(cls.columns):
        cls = cls.loc[cls["test_variant"] == cls["train_variant"]].copy()
    if agg.empty:
        return
    present_modes = set(agg["mode"].astype(str))
    modes = [m for m in BATTERY_MODE_ORDER if m in present_modes]
    modes.extend(sorted(present_modes.difference(modes)))
    colors = _mode_color_map(modes)
    task_order = ["donor", "acceptor_class", "acceptor_superclass", "acceptor_pathway"]
    tasks = [task for task in task_order if task in set(agg["task"].astype(str))]
    if not tasks:
        return
    metrics = ["aupr", "auroc"]
    height_ratios = [0.68 if task == "donor" else 1.0 for task in tasks]
    fig_height = max(4.2 * float(sum(height_ratios)), 5.2)
    fig, axes = plt.subplots(
        len(tasks),
        len(metrics),
        figsize=(13, fig_height),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios},
    )
    if len(tasks) == 1:
        axes = np.array([axes])
    split_order = ["train", "test"]
    split_style = {"train": {"alpha": 0.5, "hatch": ""}, "test": {"alpha": 0.75, "hatch": ""}}

    max_class = _safe_float(cls["class_size"].max()) or 1.0
    min_class = _safe_float(cls["class_size"].min()) or 1.0

    for r, task in enumerate(tasks):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            x = np.arange(len(modes))
            width = 0.36
            for si, split in enumerate(split_order):
                sub = agg.loc[(agg["task"] == task) & (agg["split"] == split)]
                vals = []
                exp_vals = []
                exp_strategies = []
                for mode in modes:
                    msub = sub.loc[sub["mode"] == mode]
                    value = _safe_float(msub[metric].mean())
                    vals.append(np.nan if value is None else value)
                    exp_vals.append(_safe_float(msub["expected_random_aupr"].mean()))
                    if "dummy_best_strategy" in msub.columns:
                        strat = None
                        if not msub["dummy_best_strategy"].dropna().empty:
                            strat = str(msub["dummy_best_strategy"].dropna().iloc[0])
                        exp_strategies.append(strat)
                offset = -width / 2 if split == "train" else width / 2
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width,
                    edgecolor="black",
                    linewidth=0.7,
                    alpha=split_style[split]["alpha"],
                    hatch=split_style[split]["hatch"],
                    label="Train" if split == "train" else "Test",
                )
                for i, bar in enumerate(bars):
                    bar.set_facecolor(colors[modes[i]])

                csub = cls.loc[(cls["task"] == task) & (cls["split"] == split)]
                for i, mode in enumerate(modes):
                    points = csub.loc[(csub["mode"] == mode) & csub[metric].notna() & csub["class_size"].notna()]
                    if points.empty:
                        continue
                    jitter = np.linspace(-0.08, 0.08, len(points))
                    if len(jitter) != len(points):
                        jitter = np.zeros(len(points))
                    sizes = []
                    for v in points["class_size"].astype(float).tolist():
                        if max_class <= min_class:
                            sizes.append(35.0)
                        else:
                            sizes.append(20.0 + 130.0 * ((v - min_class) / (max_class - min_class)))
                    ax.scatter(
                        np.full(len(points), x[i] + offset) + jitter,
                        points[metric].astype(float).to_numpy(),
                        s=np.array(sizes),
                        facecolor=colors[mode],
                        edgecolor="black",
                        linewidths=0.5,
                        alpha=0.6 if split == "test" else 0.5,
                        zorder=3,
                    )

                if metric == "aupr":
                    for split_i, exp in enumerate(exp_vals):
                        if exp is None:
                            continue
                    exp_line = _safe_float(np.nanmean([v for v in exp_vals if v is not None]))
                    if exp_line is not None:
                        legend_label = None
                        if r == 0 and c == 0:
                            legend_label = "Train Baseline AP" if split == "train" else "Test Baseline AP"
                        ax.axhline(
                            exp_line,
                            color="black",
                            linestyle="--" if split == "train" else ":",
                            linewidth=1.1,
                            alpha=0.9 if split == "train" else 0.9,
                            label=legend_label,
                        )

            metric_label = "AP" if metric == "aupr" else metric.upper()
            ax.set_title(f"{_task_label(task)} {metric_label}")
            if task == "donor":
                ax.set_ylim(0.4, 1.0)
                ax.set_yticks(np.round(np.arange(0.4, 1.01, 0.1), 2))
            else:
                ax.set_ylim(0.0, 1.05)
                ax.set_yticks(np.round(np.arange(0.0, 1.01, 0.1), 2))
            ax.grid(axis="y", alpha=0.2, linewidth=0.6)
            ax.set_axisbelow(True)
            if r == len(tasks) - 1:
                ax.set_xticks(x)
                ax.set_xticklabels(
                    [MODE_LABELS.get(m, m) for m in modes],
                    rotation=20,
                    ha="right",
                    rotation_mode="anchor",
                )
            else:
                ax.set_xticks(x)
                ax.set_xticklabels([])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        uniq: Dict[str, Any] = {}
        for h, l in zip(handles, labels):
            if l and l not in uniq:
                uniq[l] = h
        fig.legend(
            list(uniq.values()),
            list(uniq.keys()),
            loc="upper left",
            bbox_to_anchor=(0.70, 0.98),
            bbox_transform=fig.transFigure,
            ncol=1,
            frameon=False,
        )
    # Keep full canvas size but shrink panel area so legends fit inside the figure.
    fig.tight_layout(rect=(0, 0, 0.67, 1))
    fig.savefig(out_path)
    plt.close(fig)


def _compute_binary_metrics_from_prediction_rows(group: pd.DataFrame) -> Dict[str, Any]:
    y_true = group["y_true"].astype(int).to_numpy()
    y_score = group["y_score"].astype(float).to_numpy()
    out: Dict[str, Any] = {
        "num_evaluated": int(y_true.size),
        "positive_total": int(y_true.sum()),
        "negative_total": int(y_true.size - y_true.sum()),
        "aupr": np.nan,
        "auroc": np.nan,
        "mean_margin": np.nan,
    }
    if y_true.size and np.any(y_true == 1) and np.any(y_true == 0):
        out["aupr"] = float(average_precision_score(y_true, y_score))
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    if y_true.size:
        if "y_margin" in group.columns:
            y_margin = group["y_margin"].astype(float).to_numpy()
            signed = (2.0 * y_true.astype(float) - 1.0) * y_margin
        else:
            signed = (2.0 * y_true.astype(float) - 1.0) * (y_score - 0.5)
        out["mean_margin"] = float(np.mean(signed))
    return out


def _positive_dummy_proba(model: DummyClassifier, x_test: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(x_test)
    classes = list(model.classes_)
    if 1 in classes:
        return probs[:, classes.index(1)].astype(float, copy=False)
    return np.zeros(probs.shape[0], dtype=float)


def _best_dummy_aupr_for_test_counts(
    *,
    train_positive: int,
    train_total: int,
    y_test: np.ndarray,
) -> tuple[Optional[float], Optional[str]]:
    y_test = np.asarray(y_test, dtype=int)
    train_positive = int(train_positive)
    train_total = int(train_total)
    if (
        train_total <= 0
        or train_positive <= 0
        or train_positive >= train_total
        or y_test.size == 0
        or np.unique(y_test).size < 2
    ):
        return None, None
    y_train = np.concatenate(
        [
            np.ones(train_positive, dtype=int),
            np.zeros(train_total - train_positive, dtype=int),
        ]
    )
    x_train = np.zeros((y_train.shape[0], 1), dtype=float)
    x_test = np.zeros((y_test.shape[0], 1), dtype=float)
    strategies = [
        ("most_frequent", {"strategy": "most_frequent"}),
        ("prior", {"strategy": "prior"}),
        ("constant_0", {"strategy": "constant", "constant": 0}),
        ("constant_1", {"strategy": "constant", "constant": 1}),
    ]
    best_score: Optional[float] = None
    best_name: Optional[str] = None
    for name, kwargs in strategies:
        clf = DummyClassifier(**kwargs)
        clf.fit(x_train, y_train)
        score = _positive_dummy_proba(clf, x_test)
        ap = float(average_precision_score(y_test, score))
        if best_score is None or ap > best_score:
            best_score = ap
            best_name = name
    return best_score, best_name


def _best_dummy_aupr_for_evaluated_split(y_eval: np.ndarray) -> tuple[Optional[float], Optional[str]]:
    y_eval = np.asarray(y_eval, dtype=int)
    if y_eval.size == 0 or np.unique(y_eval).size < 2:
        return None, None
    x_eval = np.zeros((y_eval.shape[0], 1), dtype=float)
    strategies = [
        ("most_frequent", {"strategy": "most_frequent"}),
        ("prior", {"strategy": "prior"}),
        ("constant_0", {"strategy": "constant", "constant": 0}),
        ("constant_1", {"strategy": "constant", "constant": 1}),
    ]
    best_score: Optional[float] = None
    best_name: Optional[str] = None
    for name, kwargs in strategies:
        clf = DummyClassifier(**kwargs)
        clf.fit(x_eval, y_eval)
        score = _positive_dummy_proba(clf, x_eval)
        ap = float(average_precision_score(y_eval, score))
        if best_score is None or ap > best_score:
            best_score = ap
            best_name = name
    return best_score, best_name


def _weighted_mean_by_class_size(
    values: Dict[str, Optional[float]],
    class_sizes: Dict[str, int],
) -> Optional[float]:
    total = 0.0
    weight = 0.0
    for label, value in values.items():
        if value is None:
            continue
        try:
            value_float = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value_float):
            continue
        class_size = float(class_sizes.get(label, 0))
        if class_size <= 0:
            continue
        total += value_float * class_size
        weight += class_size
    if weight <= 0:
        return None
    return float(total / weight)


def _apply_test_prediction_override(
    battery_df: pd.DataFrame,
    class_df: pd.DataFrame,
    predictions_tsv: str,
    *,
    test_variant: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if battery_df.empty or class_df.empty:
        return battery_df, class_df
    pred = pd.read_csv(predictions_tsv, sep="\t")
    required = {
        "feature_set",
        "train_variant",
        "test_variant",
        "acceptor_label_type",
        "split",
        "threshold",
        "task",
        "label",
        "fasta_id",
        "y_true",
        "y_score",
    }
    missing = sorted(required.difference(pred.columns))
    if missing:
        raise ValueError(f"Prediction override TSV is missing required columns: {missing}")

    pred["mode"] = pred["feature_set"].map(normalize_mode_name)
    pred = pred.loc[
        (pred["split"].astype(str) == "test")
        & (pred["threshold"].astype(str) == "test_set")
        & (pred["test_variant"].astype(str) == str(test_variant))
        & (pred["acceptor_label_type"].astype(str) == "class")
        & (pred["task"].astype(str).isin({"donor", "acceptor_class"}))
    ].copy()
    if pred.empty:
        raise ValueError(
            f"No test/test_set rows found in {predictions_tsv} for test_variant={test_variant!r}."
        )

    train_labels = class_df.loc[
        (class_df["split"].astype(str) == "train")
        & (class_df["threshold"].astype(str) == "max_identity_100")
        & (class_df["test_variant"].astype(str) == str(test_variant))
        & (class_df["task"].astype(str).isin({"donor", "acceptor_class"}))
    ].copy()
    train_lookup = (
        train_labels[
            [
                "source_file",
                "run_name",
                "run_index",
                "mode",
                "task",
                "train_variant",
                "test_variant",
                "label",
                "class_size",
                "num_evaluated",
            ]
        ]
        .drop_duplicates()
        .set_index(["source_file", "run_name", "run_index", "mode", "task", "train_variant", "test_variant", "label"])
    )
    metadata = battery_df.loc[
        (battery_df["split"].astype(str) == "test")
        & (battery_df["threshold"].astype(str) == "test_set")
        & (battery_df["test_variant"].astype(str) == str(test_variant))
        & (battery_df["task"].astype(str).isin({"donor", "acceptor_class"}))
    ][["source_file", "run_name", "run_index", "mode", "task", "train_variant", "test_variant"]].drop_duplicates()

    new_class_rows: List[Dict[str, Any]] = []
    new_battery_rows: List[Dict[str, Any]] = []
    for _, meta in metadata.iterrows():
        mode = str(meta["mode"])
        task = str(meta["task"])
        train_variant = str(meta["train_variant"])
        variant = str(meta["test_variant"])
        sub = pred.loc[
            (pred["mode"].astype(str) == mode)
            & (pred["task"].astype(str) == task)
            & (pred["train_variant"].astype(str) == train_variant)
            & (pred["test_variant"].astype(str) == variant)
        ]
        if sub.empty:
            continue

        label_metrics: Dict[str, Dict[str, Any]] = {}
        class_sizes: Dict[str, int] = {}
        dummy_by_label: Dict[str, Optional[float]] = {}
        dummy_weights: Dict[str, int] = {}
        dummy_strategy_weight: Dict[str, float] = {}
        for label, group in sub.groupby("label", sort=False):
            label_text = str(label)
            metrics = _compute_binary_metrics_from_prediction_rows(group)
            lookup_key = (
                meta["source_file"],
                meta["run_name"],
                meta["run_index"],
                mode,
                task,
                train_variant,
                variant,
                label_text,
            )
            class_size = 0
            if lookup_key in train_lookup.index:
                class_size = int(_safe_float(train_lookup.loc[lookup_key, "class_size"]) or 0)
            class_sizes[label_text] = class_size
            label_metrics[label_text] = metrics
            dummy_ap, dummy_strategy = _best_dummy_aupr_for_evaluated_split(
                group["y_true"].astype(int).to_numpy()
            )
            dummy_by_label[label_text] = dummy_ap
            dummy_weight = int(metrics.get("positive_total") or 0)
            dummy_weights[label_text] = dummy_weight
            if dummy_strategy is not None and dummy_weight > 0:
                dummy_strategy_weight[dummy_strategy] = dummy_strategy_weight.get(dummy_strategy, 0.0) + float(dummy_weight)
            new_class_rows.append(
                {
                    **meta.to_dict(),
                    "split": "test",
                    "threshold": "test_set",
                    "label": label_text,
                    "class_size": class_size,
                    "num_evaluated": metrics["num_evaluated"],
                    "positive_total": metrics["positive_total"],
                    "negative_total": metrics["negative_total"],
                    "aupr": metrics["aupr"],
                    "auroc": metrics["auroc"],
                }
            )

        aggregate = {
            "aupr": _weighted_mean_by_class_size(
                {label: values.get("aupr") for label, values in label_metrics.items()},
                class_sizes,
            ),
            "auroc": _weighted_mean_by_class_size(
                {label: values.get("auroc") for label, values in label_metrics.items()},
                class_sizes,
            ),
        }
        dummy_baseline = _weighted_mean_by_class_size(dummy_by_label, dummy_weights)
        best_strategy = None
        if dummy_strategy_weight:
            best_strategy = max(dummy_strategy_weight.items(), key=lambda item: item[1])[0]
        new_battery_rows.append(
            {
                **meta.to_dict(),
                "split": "test",
                "threshold": "test_set",
                "aupr": aggregate["aupr"],
                "auroc": aggregate["auroc"],
                "expected_random_aupr": dummy_baseline,
                "n_labels": int(len(label_metrics)),
                "dummy_best_strategy": best_strategy,
            }
        )

    if not new_battery_rows:
        raise ValueError("Prediction override did not match any existing battery test rows.")

    override_keys = {
        (row["source_file"], row["run_name"], row["run_index"], row["mode"], row["task"], row["train_variant"], row["test_variant"])
        for row in new_battery_rows
    }

    def _keep_existing(df: pd.DataFrame) -> pd.Series:
        keys = list(
            zip(
                df["source_file"],
                df["run_name"],
                df["run_index"],
                df["mode"],
                df["task"],
                df["train_variant"],
                df["test_variant"],
            )
        )
        is_override_key = pd.Series([key in override_keys for key in keys], index=df.index)
        is_test_row = (df["split"].astype(str) == "test") & (df["threshold"].astype(str) == "test_set")
        return ~(is_test_row & is_override_key)

    battery_out = pd.concat(
        [battery_df.loc[_keep_existing(battery_df)].copy(), pd.DataFrame(new_battery_rows)],
        ignore_index=True,
        sort=False,
    )
    class_out = pd.concat(
        [class_df.loc[_keep_existing(class_df)].copy(), pd.DataFrame(new_class_rows)],
        ignore_index=True,
        sort=False,
    )
    for col in ("aupr", "auroc", "expected_random_aupr"):
        if col in battery_out.columns:
            battery_out[col] = pd.to_numeric(battery_out[col], errors="coerce").round(3)
    for col in ("aupr", "auroc"):
        if col in class_out.columns:
            class_out[col] = pd.to_numeric(class_out[col], errors="coerce")
    return battery_out, class_out


def _plot_publication_battery_subset(
    agg: pd.DataFrame,
    cls: pd.DataFrame,
    out_path: str,
    *,
    test_variant: str,
) -> None:
    if agg.empty or cls.empty:
        return
    agg = agg.loc[
        (agg["task"].astype(str).isin({"donor", "acceptor_class"}))
        & (agg["test_variant"].astype(str) == str(test_variant))
        & (
            ((agg["split"].astype(str) == "train") & (agg["threshold"].astype(str) == "max_identity_100"))
            | ((agg["split"].astype(str) == "test") & (agg["threshold"].astype(str) == "test_set"))
        )
    ].copy()
    cls = cls.loc[
        (cls["task"].astype(str).isin({"donor", "acceptor_class"}))
        & (cls["test_variant"].astype(str) == str(test_variant))
        & (
            ((cls["split"].astype(str) == "train") & (cls["threshold"].astype(str) == "max_identity_100"))
            | ((cls["split"].astype(str) == "test") & (cls["threshold"].astype(str) == "test_set"))
        )
    ].copy()
    if {"train_variant", "test_variant"}.issubset(agg.columns):
        agg = agg.loc[agg["train_variant"].astype(str) == agg["test_variant"].astype(str)].copy()
    if {"train_variant", "test_variant"}.issubset(cls.columns):
        cls = cls.loc[cls["train_variant"].astype(str) == cls["test_variant"].astype(str)].copy()
    modes = [mode for mode in BATTERY_MODE_ORDER if mode in set(agg["mode"].astype(str))]
    if not modes:
        return
    colors = _mode_color_map(modes)
    train_size_rows = cls.loc[
        (cls["split"].astype(str) == "train")
        & (cls["threshold"].astype(str) == "max_identity_100")
        & cls["class_size"].notna()
    ].copy()
    train_positive_by_label = (
        train_size_rows.groupby(["task", "label"], dropna=False)["class_size"]
        .max()
        .to_dict()
    )
    all_train_positive_counts = [
        float(value)
        for value in train_positive_by_label.values()
        if _safe_float(value) is not None and float(value) > 0
    ]
    global_min_count = min(all_train_positive_counts) if all_train_positive_counts else np.nan
    global_max_count = max(all_train_positive_counts) if all_train_positive_counts else np.nan

    def _marker_sizes(points: pd.DataFrame, task_name: str) -> np.ndarray:
        counts = []
        for _, point in points.iterrows():
            count = _safe_float(train_positive_by_label.get((task_name, point["label"])))
            if count is None:
                count = _safe_float(point.get("class_size"))
            counts.append(np.nan if count is None else float(count))
        counts_arr = np.asarray(counts, dtype=float)
        if np.isfinite(global_min_count) and np.isfinite(global_max_count) and global_max_count > global_min_count:
            sqrt_min = np.sqrt(global_min_count)
            sqrt_max = np.sqrt(global_max_count)
            scaled = (np.sqrt(counts_arr) - sqrt_min) / (sqrt_max - sqrt_min)
            scaled = np.clip(scaled, 0.0, 1.0)
            return 7.0 + 19.0 * scaled
        return np.full(len(points), 11.0)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(3.0, 3.5),
        sharex=True,
        gridspec_kw={"height_ratios": [0.38, 1.0], "hspace": 0.05},
    )
    tasks = ["donor", "acceptor_class"]
    split_order = ["train", "test"]
    x = np.arange(len(modes))
    width = 0.34
    for ax, task in zip(axes, tasks):
        for split in split_order:
            offset = -width / 2 if split == "train" else width / 2
            vals = []
            for mode in modes:
                rows = agg.loc[(agg["mode"] == mode) & (agg["task"] == task) & (agg["split"] == split)]
                value = _safe_float(rows["aupr"].mean())
                vals.append(np.nan if value is None else value)
            ax.bar(
                x + offset,
                vals,
                width=width,
                color=[colors[mode] for mode in modes],
                edgecolor="black",
                linewidth=0.45,
                alpha=0.48 if split == "train" else 0.78,
                label="Train" if split == "train" else "Test",
                zorder=2,
            )
            label_sub = cls.loc[(cls["task"] == task) & (cls["split"] == split)]
            for i, mode in enumerate(modes):
                points = label_sub.loc[(label_sub["mode"] == mode) & label_sub["aupr"].notna()].copy()
                if points.empty:
                    continue
                jitter = np.linspace(-0.045, 0.045, len(points)) if len(points) > 1 else np.array([0.0])
                sizes = _marker_sizes(points, task)
                ax.scatter(
                    np.full(len(points), x[i] + offset) + jitter,
                    points["aupr"].astype(float).to_numpy(),
                    s=sizes,
                    facecolor=colors[mode],
                    edgecolor="black",
                    linewidths=0.25,
                    alpha=0.55 if split == "train" else 0.70,
                    zorder=3,
                )
            baseline_vals = []
            for mode in modes:
                rows = agg.loc[(agg["mode"] == mode) & (agg["task"] == task) & (agg["split"] == split)]
                if not rows.empty:
                    baseline_vals.extend(pd.to_numeric(rows["expected_random_aupr"], errors="coerce").dropna().tolist())
            if baseline_vals:
                ax.axhline(
                    float(np.mean(baseline_vals)),
                    color="black",
                    linestyle="--" if split == "train" else ":",
                    linewidth=0.65,
                    alpha=0.85,
                    zorder=1,
                )
        ax.set_ylabel("")
        ax.grid(axis="y", alpha=0.22, linewidth=0.35)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=6, length=2, width=0.45)
        for spine in ax.spines.values():
            spine.set_linewidth(0.45)
        if task == "donor":
            ax.set_ylim(0.5, 1.02)
            ax.set_yticks(np.round(np.arange(0.5, 1.01, 0.1), 2))
        else:
            ax.set_ylim(0.0, 1.04)
            ax.set_yticks(np.round(np.arange(0.0, 1.01, 0.1), 2))

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([])
    axes[-1].tick_params(axis="x", length=0)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.985, bottom=0.07)
    fig.savefig(out_path)
    plt.close(fig)


def _threshold_numeric(value: Any) -> int:
    text = str(value)
    match = re.search(r"max_identity_(\d+)", text)
    if not match:
        return -1
    return int(match.group(1))


def _short_variant_label(value: Any) -> str:
    text = str(value)
    for prefix in ("esm3_func_logit_", "esm3_"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text


def _threshold_trend_from_class_rows(
    cls: pd.DataFrame,
    *,
    task: str,
    mode: str,
    split: str,
    thresholds: Sequence[int],
    test_variant_filter: bool = True,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "test": "Wilcoxon signed-rank on per-label Theil-Sen threshold slopes",
        "n_labels": 0,
        "statistic": np.nan,
        "p_value": np.nan,
        "stars": "n/a",
    }
    if cls.empty or wilcoxon is None:
        return out
    threshold_keys = [f"max_identity_{thr}" for thr in thresholds]
    sub = cls.loc[
        (cls["task"] == task)
        & (cls["mode"] == mode)
        & (cls["split"] == split)
        & (cls["threshold"].isin(threshold_keys))
        & cls["label"].notna()
        & cls["aupr"].notna()
    ].copy()
    if test_variant_filter and {"train_variant", "test_variant"}.issubset(sub.columns):
        sub = sub.loc[sub["test_variant"] == sub["train_variant"]].copy()
    if sub.empty:
        return out
    key_cols = ["run_name", "run_index", "mode", "task", "label"]
    if "train_variant" in sub.columns:
        key_cols.append("train_variant")
    wide = sub.pivot_table(index=key_cols, columns="threshold", values="aupr", aggfunc="mean")
    if any(key not in wide.columns for key in threshold_keys):
        return out
    complete = wide[threshold_keys].dropna()
    if len(complete) < 2:
        return out
    x_vals = np.asarray(thresholds, dtype=float)
    slopes = []
    for _, row in complete.iterrows():
        y_vals = row[threshold_keys].astype(float).to_numpy()
        if not np.all(np.isfinite(y_vals)):
            continue
        if theilslopes is not None:
            slope, _, _, _ = theilslopes(y_vals, x_vals, 0.95)
            slopes.append(float(slope))
        else:
            slopes.append(float(np.polyfit(x_vals, y_vals, 1)[0]))
    slopes_arr = np.asarray(slopes, dtype=float)
    slopes_arr = slopes_arr[np.isfinite(slopes_arr)]
    if slopes_arr.size < 2:
        return out
    if np.allclose(slopes_arr, 0.0):
        p_value = 1.0
        statistic = 0.0
    else:
        statistic, p_value = wilcoxon(slopes_arr, alternative="two-sided")
    out.update(
        {
            "n_labels": int(slopes_arr.size),
            "statistic": float(statistic),
            "p_value": float(p_value),
            "stars": _p_to_stars(p_value),
            "median_slope": float(np.median(slopes_arr)),
            "mean_slope": float(np.mean(slopes_arr)),
        }
    )
    return out


def _plot_battery_threshold_effect(agg: pd.DataFrame, cls: pd.DataFrame, out_path: str) -> None:
    if agg.empty:
        return
    sub = agg.loc[(agg["split"] == "train") & agg["threshold"].astype(str).str.startswith("max_identity_")].copy()
    if {"train_variant", "test_variant"}.issubset(sub.columns):
        sub = sub.loc[sub["test_variant"] == sub["train_variant"]].copy()
    if sub.empty:
        return
    present_modes = set(sub["mode"].astype(str))
    modes = [m for m in BATTERY_MODE_ORDER if m in present_modes]
    modes.extend(sorted(present_modes.difference(modes)))
    if not modes:
        return
    mode_colors = _mode_color_map(modes)

    thresholds = sorted({_threshold_numeric(t) for t in sub["threshold"].tolist() if _threshold_numeric(t) >= 0}, reverse=True)
    if not thresholds:
        return
    x = np.asarray(thresholds, dtype=float)
    tasks = ("donor", "acceptor_class")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.72), sharex=True, sharey=True)
    stats_rows: List[Dict[str, Any]] = []

    for ax, task in zip(axes, tasks):
        annotation_lines: List[str] = []
        for mode in modes:
            msub = sub.loc[(sub["mode"] == mode) & (sub["task"] == task)]
            vals = []
            for thr in thresholds:
                thr_key = f"max_identity_{thr}"
                v = _safe_float(msub.loc[(msub["threshold"] == thr_key), "aupr"].mean())
                vals.append(np.nan if v is None else float(v))
            ax.plot(
                x,
                vals,
                "o-",
                color=mode_colors[mode],
                linewidth=1.6,
                markersize=4.5,
                alpha=0.95,
                label=MODE_LABELS.get(mode, mode),
            )
            test = _threshold_trend_from_class_rows(
                cls,
                task=task,
                mode=mode,
                split="train",
                thresholds=thresholds,
            )
            stats_rows.append(
                {
                    "figure_panel": "SuppFig3A" if task == "donor" else "SuppFig3B",
                    "comparison": "threshold_trend",
                    "thresholds": ",".join(str(thr) for thr in thresholds),
                    "task": task,
                    "mode": mode,
                    **test,
                }
            )
            median_slope = _safe_float(test.get("median_slope"))
            annotation_lines.append(
                f"{MODE_LABELS.get(mode, mode)}: n={test.get('n_labels', 0)}, "
                f"median slope={(median_slope if median_slope is not None else np.nan):.3g}, "
                f"{_format_p_value(test.get('p_value'))}"
            )
        ax.set_title(f"{_task_label(task)} AP")
        ax.set_ylim(0.4, 1.0)
        ax.set_yticks(np.round(np.arange(0.4, 1.001, 0.05), 2))
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)
        if annotation_lines:
            annotation_text = "Wilcoxon signed-rank on per-label Theil-Sen threshold slopes\n" + "\n".join(annotation_lines)
            is_acceptor = task == "acceptor_class"
            ax.text(
                0.98 if is_acceptor else 0.02,
                0.95 if is_acceptor else 0.05,
                annotation_text,
                transform=ax.transAxes,
                ha="right" if is_acceptor else "left",
                va="top" if is_acceptor else "bottom",
                fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
            )

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([str(t) for t in thresholds], rotation=0)
    axes[-1].set_xlim(float(max(thresholds)) + 1.0, float(min(thresholds)) - 1.0)
    axes[-1].set_xlabel("CD-HIT Max Identity Threshold (%)")
    axes[0].set_ylabel("AP")
    axes[1].set_ylabel("AP")
    handles, labels = axes[0].get_legend_handles_labels()
    uniq: Dict[str, Any] = {}
    for h, l in zip(handles, labels):
        if l and l not in uniq:
            uniq[l] = h
    fig.legend(
        list(uniq.values()),
        list(uniq.keys()),
        loc="upper left",
        bbox_to_anchor=(0.77, 0.98),
        bbox_transform=fig.transFigure,
        ncol=1,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 0.75, 1))
    fig.savefig(out_path)
    plt.close(fig)
    _write_stats_tsv(stats_rows, out_path)


def _plot_acceptor_level_comparison(agg: pd.DataFrame, cls: pd.DataFrame, out_path: str) -> None:
    if agg.empty:
        return
    level_order = ["acceptor_class", "acceptor_superclass", "acceptor_pathway"]
    level_labels = {
        "acceptor_class": "Class",
        "acceptor_superclass": "Superclass",
        "acceptor_pathway": "Pathway",
    }
    sub = agg.loc[agg["task"].astype(str).isin(level_order)].copy()
    if sub.empty:
        return
    if {"train_variant", "test_variant"}.issubset(sub.columns):
        sub = sub.loc[sub["test_variant"] == sub["train_variant"]].copy()
    if sub.empty:
        return
    present_modes = set(sub["mode"].astype(str))
    modes = [m for m in BATTERY_MODE_ORDER if m in present_modes]
    modes.extend(sorted(present_modes.difference(modes)))
    if not modes:
        return
    mode_colors = _mode_color_map(modes)

    present_levels = [lvl for lvl in level_order if lvl in set(sub["task"].astype(str))]
    if not present_levels:
        return
    x = np.arange(len(present_levels))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True, sharey=True)
    split_defs = [("train", "Train"), ("test", "Test")]
    stats_rows: List[Dict[str, Any]] = []
    for ax, (split, split_label) in zip(axes, split_defs):
        ssub = sub.loc[sub["split"] == split]
        annotation_lines: List[str] = []
        for mode in modes:
            msub = ssub.loc[ssub["mode"] == mode]
            vals = []
            for level in present_levels:
                v = _safe_float(msub.loc[msub["task"] == level, "aupr"].mean())
                vals.append(np.nan if v is None else float(v))
            ax.plot(
                x,
                vals,
                "o-",
                color=mode_colors[mode],
                linewidth=1.6,
                markersize=4.5,
                alpha=0.95,
                label=MODE_LABELS.get(mode, mode),
            )
            groups: List[pd.Series] = []
            for level in present_levels:
                level_df = cls.loc[
                    (cls["mode"] == mode)
                    & (cls["task"] == level)
                    & (cls["split"] == split)
                    & cls["aupr"].notna()
                ].copy()
                if {"train_variant", "test_variant"}.issubset(level_df.columns):
                    level_df = level_df.loc[level_df["test_variant"] == level_df["train_variant"]].copy()
                if split == "train" and "threshold" in level_df.columns:
                    level_df = level_df.loc[level_df["threshold"] == "max_identity_100"].copy()
                if split == "test" and "threshold" in level_df.columns:
                    level_df = level_df.loc[level_df["threshold"] == "test_set"].copy()
                groups.append(level_df["aupr"].astype(float))
            p_value = np.nan
            statistic = np.nan
            if kruskal is not None and len(groups) >= 2 and all(len(g) >= 2 for g in groups):
                statistic, p_value = kruskal(*groups)
            stats_rows.append(
                {
                    "figure_panel": "SuppFig3C",
                    "comparison": "acceptor_label_levels",
                    "split": split,
                    "mode": mode,
                    "test": "Kruskal-Wallis",
                    "groups": ",".join(present_levels),
                    "n_groups": len(groups),
                    "n_total": int(sum(len(g) for g in groups)),
                    "statistic": float(statistic) if np.isfinite(statistic) else np.nan,
                    "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                    "stars": _p_to_stars(p_value),
                }
            )
            annotation_lines.append(
                f"{MODE_LABELS.get(mode, mode)}: {_format_p_value(p_value)}"
            )
        ax.set_title(f"Acceptor Level Comparison ({split_label} AP)")
        ax.set_ylim(0.0, 1.02)
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel("AP")
        if annotation_lines:
            ax.text(
                0.02,
                0.05,
                "\n".join(annotation_lines),
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
            )
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([level_labels.get(l, l) for l in present_levels], rotation=0)
    handles, labels = axes[0].get_legend_handles_labels()
    uniq: Dict[str, Any] = {}
    for h, l in zip(handles, labels):
        if l and l not in uniq:
            uniq[l] = h
    fig.legend(
        list(uniq.values()),
        list(uniq.keys()),
        loc="upper left",
        bbox_to_anchor=(0.80, 0.98),
        bbox_transform=fig.transFigure,
        ncol=1,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 0.78, 1))
    fig.savefig(out_path)
    plt.close(fig)
    _write_stats_tsv(stats_rows, out_path)


def _plot_battery_test_variant_effect(agg: pd.DataFrame, out_path: str) -> None:
    if agg.empty:
        return
    sub = agg.loc[(agg["split"] == "test") & (agg["threshold"] == "test_set")].copy()
    if sub.empty:
        return
    modes = [m for m in ("esm3_concat", "esm3_func_logit") if m in set(sub["mode"].astype(str))]
    if not modes:
        return

    base_variant: Optional[str] = None
    if {"train_variant", "test_variant"}.issubset(sub.columns):
        matched = sub.loc[sub["test_variant"] == sub["train_variant"], "test_variant"].dropna().astype(str)
        if not matched.empty:
            base_variant = str(matched.iloc[0])
    variant_order = sorted(sub["test_variant"].dropna().astype(str).unique().tolist())
    if base_variant and base_variant in variant_order:
        variant_order = [base_variant] + [v for v in variant_order if v != base_variant]
    desired_order = [
        "esm3_func_logit_struc_step10",
        "esm3_func_logit_struc_step1",
        "esm3_func_logit_seq_step10",
        "esm3_func_logit_seq_step1",
    ]
    variant_order = [v for v in desired_order if v in set(variant_order)] + [v for v in variant_order if v not in set(desired_order)]
    x = np.arange(len(variant_order))
    if len(variant_order) <= 1:
        return

    mode_colors = _mode_color_map(modes)
    tasks = ("donor", "acceptor_class")
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.6), sharex=True, sharey=True)

    for ax, task in zip(axes, tasks):
        for i, mode in enumerate(modes):
            msub = sub.loc[(sub["mode"] == mode) & (sub["task"] == task)]
            vals = []
            for variant in variant_order:
                v = _safe_float(msub.loc[(msub["test_variant"] == variant), "aupr"].mean())
                vals.append(np.nan if v is None else float(v))
            ax.plot(
                x,
                vals,
                "o-",
                color=mode_colors[mode],
                linewidth=1.7,
                markersize=5.0,
                alpha=0.95,
                label=MODE_LABELS.get(mode, mode),
            )
        ax.set_title(f"{_task_label(task)} AP")
        ax.set_ylim(0.7, 1.0)
        ax.set_yticks(np.round(np.arange(0.7, 1.001, 0.05), 2))
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)

    axes[-1].set_xticks(x)
    tick_labels = ["Steps 10", "Steps 1", "Steps 10", "Steps 1"][: len(variant_order)]
    if len(tick_labels) < len(variant_order):
        tick_labels.extend([_short_variant_label(v) for v in variant_order[len(tick_labels) :]])
    if base_variant and base_variant in variant_order:
        base_idx = variant_order.index(base_variant)
        tick_labels[base_idx] = f"{tick_labels[base_idx]}*"
    axes[-1].set_xticklabels(tick_labels, rotation=0)
    axes[-1].set_xlabel("Test Variant (train fixed to base architecture)", labelpad=34)
    bottom_trans = axes[-1].get_xaxis_transform()
    # Bracket and label for structure-input variants (first two points), positioned below bottom panel.
    if len(x) >= 2:
        axes[-1].plot([x[0], x[1]], [-0.19, -0.19], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
        axes[-1].plot([x[0], x[0]], [-0.19, -0.15], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
        axes[-1].plot([x[1], x[1]], [-0.19, -0.15], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
        axes[-1].text((x[0] + x[1]) / 2.0, -0.24, "Structure Input", transform=bottom_trans, ha="center", va="top")
    # Bracket and label for sequence-input variants (last two points), positioned below bottom panel.
    if len(x) >= 4:
        axes[-1].plot([x[2], x[3]], [-0.19, -0.19], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
        axes[-1].plot([x[2], x[2]], [-0.19, -0.15], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
        axes[-1].plot([x[3], x[3]], [-0.19, -0.15], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
        axes[-1].text((x[2] + x[3]) / 2.0, -0.24, "Sequence Input", transform=bottom_trans, ha="center", va="top")
    axes[0].set_ylabel("AP")
    axes[1].set_ylabel("AP")
    handles, labels = axes[0].get_legend_handles_labels()
    uniq: Dict[str, Any] = {}
    for h, l in zip(handles, labels):
        if l and l not in uniq:
            uniq[l] = h
    fig.legend(
        list(uniq.values()),
        list(uniq.keys()),
        loc="upper left",
        bbox_to_anchor=(0.77, 0.98),
        bbox_transform=fig.transFigure,
        ncol=1,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.22, 0.75, 1))
    fig.savefig(out_path)
    plt.close(fig)


def _model_class_size_trend(panel_df: pd.DataFrame, mode: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "test": "Spearman rank correlation",
        "x_transform": "log10(class_size)",
        "n": 0,
        "rho": np.nan,
        "p_value": np.nan,
        "stars": "n/a",
        "slope_test": "Theil-Sen",
        "slope": np.nan,
        "intercept": np.nan,
        "slope_low_95": np.nan,
        "slope_high_95": np.nan,
    }
    sub = panel_df.loc[
        (panel_df["mode"] == mode)
        & panel_df["class_size"].notna()
        & panel_df["aupr"].notna()
    ].copy()
    if sub.empty:
        return out
    class_sizes = sub["class_size"].astype(float).to_numpy()
    y_vals = sub["aupr"].astype(float).to_numpy()
    valid = np.isfinite(class_sizes) & np.isfinite(y_vals) & (class_sizes > 0)
    x_vals = np.log10(class_sizes[valid])
    y_vals = y_vals[valid]
    out["n"] = int(x_vals.size)
    if x_vals.size < 3 or np.unique(x_vals).size < 2:
        return out
    if spearmanr is not None:
        rho, p_value = spearmanr(x_vals, y_vals)
        out["rho"] = float(rho) if np.isfinite(rho) else np.nan
        out["p_value"] = float(p_value) if np.isfinite(p_value) else np.nan
        out["stars"] = _p_to_stars(p_value)
    if theilslopes is not None:
        slope, intercept, low, high = theilslopes(y_vals, x_vals, 0.95)
        out.update(
            {
                "slope": float(slope),
                "intercept": float(intercept),
                "slope_low_95": float(low),
                "slope_high_95": float(high),
            }
        )
    else:
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        out.update({"slope": float(slope), "intercept": float(intercept)})
    return out


def _bootstrap_model_slope_differences(
    panel_df: pd.DataFrame,
    modes: Sequence[str],
    *,
    n_bootstrap: int = 5000,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if theilslopes is None:
        return rows
    base = panel_df.loc[
        panel_df["mode"].isin(modes)
        & panel_df["class_size"].notna()
        & panel_df["aupr"].notna()
    ].copy()
    if base.empty:
        return rows
    base["label_key"] = base["task"].astype(str) + "::" + base["label"].astype(str)
    base["log10_class_size"] = np.log10(base["class_size"].astype(float))
    rng = np.random.default_rng(0)
    for idx, mode_a in enumerate(modes):
        for mode_b in modes[idx + 1 :]:
            pair = base.loc[base["mode"].isin([mode_a, mode_b])].copy()
            wide = pair.pivot_table(
                index=["label_key", "log10_class_size"],
                columns="mode",
                values="aupr",
                aggfunc="mean",
            )
            if mode_a not in wide.columns or mode_b not in wide.columns:
                continue
            wide = wide[[mode_a, mode_b]].dropna().reset_index()
            if len(wide) < 3 or wide["log10_class_size"].nunique() < 2:
                continue
            x_vals = wide["log10_class_size"].astype(float).to_numpy()
            y_a = wide[mode_a].astype(float).to_numpy()
            y_b = wide[mode_b].astype(float).to_numpy()
            slope_a = float(theilslopes(y_a, x_vals, 0.95)[0])
            slope_b = float(theilslopes(y_b, x_vals, 0.95)[0])
            observed = slope_a - slope_b
            boot = []
            for _ in range(n_bootstrap):
                sample_idx = rng.integers(0, len(wide), size=len(wide))
                sample_x = x_vals[sample_idx]
                if np.unique(sample_x).size < 2:
                    continue
                sample_a = y_a[sample_idx]
                sample_b = y_b[sample_idx]
                boot.append(
                    float(theilslopes(sample_a, sample_x, 0.95)[0])
                    - float(theilslopes(sample_b, sample_x, 0.95)[0])
                )
            boot_arr = np.asarray(boot, dtype=float)
            boot_arr = boot_arr[np.isfinite(boot_arr)]
            p_value = np.nan
            ci_low = np.nan
            ci_high = np.nan
            if boot_arr.size:
                ci_low, ci_high = np.percentile(boot_arr, [2.5, 97.5])
                p_value = min(1.0, 2.0 * min(np.mean(boot_arr <= 0.0), np.mean(boot_arr >= 0.0)))
            rows.append(
                {
                    "comparison": "model_slope_difference",
                    "mode_a": mode_a,
                    "mode_b": mode_b,
                    "test": "paired label bootstrap of Theil-Sen slope difference",
                    "x_transform": "log10(class_size)",
                    "n_shared_labels": int(len(wide)),
                    "slope_a": slope_a,
                    "slope_b": slope_b,
                    "slope_diff": observed,
                    "slope_diff_low_95": float(ci_low) if np.isfinite(ci_low) else np.nan,
                    "slope_diff_high_95": float(ci_high) if np.isfinite(ci_high) else np.nan,
                    "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                    "stars": _p_to_stars(p_value),
                }
            )
    return rows


def _theilsen_prediction_band(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    x_line: np.ndarray,
    *,
    rng: np.random.Generator,
    n_bootstrap: int = 2000,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if theilslopes is None:
        return None
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    x_vals = x_vals[valid]
    y_vals = y_vals[valid]
    if x_vals.size < 3 or np.unique(x_vals).size < 2:
        return None
    boot_lines: List[np.ndarray] = []
    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, x_vals.size, size=x_vals.size)
        sample_x = x_vals[sample_idx]
        if np.unique(sample_x).size < 2:
            continue
        sample_y = y_vals[sample_idx]
        slope, intercept, _, _ = theilslopes(sample_y, sample_x, 0.95)
        y_pred = slope * x_line + intercept
        if np.all(np.isfinite(y_pred)):
            boot_lines.append(y_pred)
    if not boot_lines:
        return None
    boot_arr = np.vstack(boot_lines)
    low, high = np.percentile(boot_arr, [2.5, 97.5], axis=0)
    return np.clip(low, 0.0, 1.05), np.clip(high, 0.0, 1.05)


def _plot_train_aupr_vs_class_size(cls: pd.DataFrame, out_path: str) -> None:
    if cls.empty:
        return
    base = cls.loc[cls["aupr"].notna() & cls["class_size"].notna()].copy()
    base = base.loc[base["task"].isin(["donor", "acceptor_class"])].copy()
    if {"train_variant", "test_variant"}.issubset(base.columns):
        base = base.loc[base["test_variant"] == base["train_variant"]].copy()
    if base.empty:
        return
    train_sub = base.loc[(base["split"] == "train")].copy()
    if "threshold" in train_sub.columns:
        train_sub = train_sub.loc[train_sub["threshold"] == "max_identity_100"].copy()
    if train_sub.empty:
        return

    present_modes = set(train_sub["mode"].astype(str))
    modes = [m for m in BATTERY_MODE_ORDER if m in present_modes]
    modes.extend(sorted(present_modes.difference(modes)))
    colors = _mode_color_map(modes)
    task_markers = {"donor": "o", "acceptor_class": "^"}
    tasks = [t for t in ("donor", "acceptor_class") if t in set(base["task"].astype(str))]
    fig, ax = plt.subplots(figsize=(7.0, 3.73))
    fit_drawn = False
    ci_drawn = False
    ci_rng = np.random.default_rng(0)
    stats_rows: List[Dict[str, Any]] = []
    for mode in modes:
        for task in tasks:
            msub = train_sub.loc[(train_sub["mode"] == mode) & (train_sub["task"] == task)]
            if msub.empty:
                continue
            ax.scatter(
                np.log10(msub["class_size"].astype(float).to_numpy()),
                msub["aupr"].astype(float).to_numpy(),
                s=42,
                marker=task_markers.get(task, "o"),
                facecolor=colors[mode],
                edgecolor="black",
                linewidth=0.5,
                alpha=0.5,
                zorder=3,
            )
    annotation_lines: List[str] = []
    for mode in modes:
        trend = _model_class_size_trend(train_sub, mode)
        stats_rows.append(
            {
                "figure_panel": "SuppFig3D",
                "comparison": "class_size_trend",
                "split": "train",
                "mode": mode,
                **trend,
            }
        )
        slope = _safe_float(trend.get("slope"))
        intercept = _safe_float(trend.get("intercept"))
        msub = train_sub.loc[
            (train_sub["mode"] == mode)
            & train_sub["class_size"].notna()
            & train_sub["aupr"].notna()
        ]
        if slope is not None and intercept is not None and len(msub) >= 2:
            x_vals = np.log10(msub["class_size"].astype(float).to_numpy())
            x_vals = x_vals[np.isfinite(x_vals)]
            if x_vals.size and np.unique(x_vals).size >= 2:
                x_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 200)
                y_line = slope * x_line + intercept
                band = None
                if mode == "esmc_seq_embed":
                    y_vals = msub["aupr"].astype(float).to_numpy()
                    band = _theilsen_prediction_band(x_vals, y_vals, x_line, rng=ci_rng)
                if band is not None:
                    low, high = band
                    ax.fill_between(
                        x_line,
                        low,
                        high,
                        color=colors[mode],
                        alpha=0.10,
                        linewidth=0,
                        zorder=1,
                    )
                    ci_drawn = True
                ax.plot(
                    x_line,
                    y_line,
                    color=colors[mode],
                    linestyle="--",
                    linewidth=1.4,
                    alpha=0.95,
                    zorder=4,
                )
                fit_drawn = True
        if trend.get("n", 0):
            annotation_lines.append(
                f"{MODE_LABELS.get(mode, mode)} rho={trend.get('rho', np.nan):.2f}, "
                f"{_format_p_value(trend.get('p_value'))}"
            )
    stats_rows.extend(
        {
            "figure_panel": "SuppFig3D",
            "split": "train",
            **row,
        }
        for row in _bootstrap_model_slope_differences(train_sub, modes)
    )
    if annotation_lines:
        ax.text(
            0.98,
            0.04,
            "\n".join(annotation_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
        )
    ax.set_title("Train AP vs Class Size")
    ax.set_xscale("linear")
    ax.set_yscale("linear")
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks(np.round(np.arange(0.0, 1.01, 0.1), 2))
    ax.grid(axis="both", alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel("AP")
    ax.set_xlabel("log10(Positive Label Count)")

    mode_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors[m],
            markeredgecolor="black",
            markersize=7,
            linestyle="None",
            label=MODE_LABELS.get(m, m),
            alpha=0.7,
        )
        for m in modes
    ]
    task_handles = [
        Line2D(
            [0],
            [0],
            marker=task_markers[t],
            color="black",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=7,
            linestyle="None",
            label=_task_label(t),
        )
        for t in tasks
    ]
    fit_handles = []
    if fit_drawn:
        fit_handles.append(
            Line2D(
                [0],
                [0],
                color="black",
                linestyle="--",
                linewidth=1.6,
                label="Theil-Sen trend",
            )
        )
    if ci_drawn:
        fit_handles.append(
            Patch(
                facecolor=colors.get("esmc_seq_embed", "black"),
                edgecolor="none",
                alpha=0.12,
                label="ESMC 95% CI",
            )
        )
    fig.legend(
        mode_handles + task_handles + fit_handles,
        [h.get_label() for h in (mode_handles + task_handles + fit_handles)],
        loc="upper left",
        bbox_to_anchor=(0.80, 0.98),
        bbox_transform=fig.transFigure,
        ncol=1,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 0.78, 1))
    fig.savefig(out_path)
    plt.close(fig)
    _write_stats_tsv(stats_rows, out_path)


def _plot_train_aupr_vs_class_size_acceptors_only(cls: pd.DataFrame, out_path: str) -> None:
    if cls.empty:
        return
    base = cls.loc[
        cls["aupr"].notna()
        & cls["class_size"].notna()
        & (cls["task"] == "acceptor_class")
    ].copy()
    if {"train_variant", "test_variant"}.issubset(base.columns):
        base = base.loc[base["test_variant"] == base["train_variant"]].copy()
    if base.empty:
        return
    train_sub = base.loc[base["split"] == "train"].copy()
    if "threshold" in train_sub.columns:
        train_sub = train_sub.loc[train_sub["threshold"] == "max_identity_100"].copy()
    if train_sub.empty:
        return

    present_modes = set(train_sub["mode"].astype(str))
    modes = [m for m in BATTERY_MODE_ORDER if m in present_modes]
    modes.extend(sorted(present_modes.difference(modes)))
    if not modes:
        return
    colors = _mode_color_map(modes)
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ci_rng = np.random.default_rng(0)
    annotation_lines: List[str] = []

    for mode in modes:
        msub = train_sub.loc[(train_sub["mode"] == mode) & train_sub["aupr"].notna()]
        if msub.empty:
            continue
        ax.scatter(
            np.log10(msub["class_size"].astype(float).to_numpy()),
            msub["aupr"].astype(float).to_numpy(),
            s=14,
            marker="^",
            facecolor=colors[mode],
            edgecolor="black",
            linewidth=0.25,
            alpha=0.58,
            zorder=3,
        )
        trend = _model_class_size_trend(train_sub, mode)
        slope = _safe_float(trend.get("slope"))
        intercept = _safe_float(trend.get("intercept"))
        if slope is None or intercept is None or len(msub) < 2:
            continue
        x_vals = np.log10(msub["class_size"].astype(float).to_numpy())
        x_vals = x_vals[np.isfinite(x_vals)]
        if not x_vals.size or np.unique(x_vals).size < 2:
            continue
        x_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 200)
        if mode == "esmc_seq_embed":
            y_vals = msub["aupr"].astype(float).to_numpy()
            band = _theilsen_prediction_band(x_vals, y_vals, x_line, rng=ci_rng)
            if band is not None:
                low, high = band
                ax.fill_between(
                    x_line,
                    low,
                    high,
                    color=colors[mode],
                    alpha=0.10,
                    linewidth=0,
                    zorder=1,
                )
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color=colors[mode],
            linestyle="--",
            linewidth=0.75,
            alpha=0.95,
            zorder=4,
        )
        if trend.get("n", 0):
            annotation_lines.append(
                f"{MODE_LABELS.get(mode, mode)} rho={trend.get('rho', np.nan):.2f}, "
                f"{_format_p_value(trend.get('p_value'))}"
            )

    x_all = np.log10(train_sub["class_size"].astype(float).to_numpy())
    x_all = x_all[np.isfinite(x_all)]
    if x_all.size:
        x_min = np.floor(float(np.min(x_all)) * 5.0) / 5.0
        x_max = np.ceil(float(np.max(x_all)) * 5.0) / 5.0
        ax.set_xlim(x_min, x_max)
        ax.set_xticks(np.round(np.arange(x_min, x_max + 0.001, 0.2), 2))
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks(np.round(np.arange(0.0, 1.01, 0.2), 2))
    ax.grid(axis="both", alpha=0.18, linewidth=0.35)
    ax.set_axisbelow(True)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    if annotation_lines:
        ax.text(
            0.98,
            0.04,
            "\n".join(annotation_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=4.7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
            zorder=5,
        )
    ax.tick_params(axis="both", labelsize=6, length=2, width=0.45)
    for spine in ax.spines.values():
        spine.set_linewidth(0.45)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.98, bottom=0.16)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_architecture_boxplots(arch: pd.DataFrame, out_path: str) -> None:
    if arch.empty:
        return
    modes = [m for m in TARGET_MODES if m in set(arch["mode"].astype(str))]
    if not modes:
        return
    colors = _mode_color_map(modes)
    task_order = ["donor", "acceptor_class", "acceptor_superclass", "acceptor_pathway"]
    metric_defs = []
    for task in task_order:
        if task not in set(arch["task"].astype(str)):
            continue
        metric_defs.append((task, "aupr", f"{_task_label(task)} AP"))
        metric_defs.append((task, "auroc", f"{_task_label(task)} AUROC"))
    if not metric_defs:
        return
    fig, axes = plt.subplots(1, len(modes), figsize=(3.2 * len(modes), max(4.8, 1.1 * len(metric_defs) + 5.2)), sharey=True)
    if len(modes) == 1:
        axes = [axes]
    y_ticks = np.round(np.arange(0.55, 1.001, 0.05), 2)
    for ax, mode in zip(axes, modes):
        sub = arch.loc[arch["mode"] == mode]
        data = []
        labels = []
        for task, metric, lbl in metric_defs:
            vals = sub.loc[(sub["task"] == task) & sub[metric].notna(), metric].astype(float).tolist()
            data.append(vals if vals else [np.nan])
            labels.append(lbl)
        bp = ax.boxplot(
            data,
            tick_labels=labels,
            patch_artist=True,
            widths=0.6,
            showmeans=True,
            meanline=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[mode])
            patch.set_alpha(0.55)
            patch.set_edgecolor("black")
        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.2)
        ax.set_title(MODE_LABELS.get(mode, mode))
        ax.set_ylim(0.55, 1.0)
        ax.set_yticks(y_ticks)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_architecture_grid_boxplots(
    arch_trials: pd.DataFrame,
    out_path: str,
    *,
    show_outliers: bool = False,
    aupr_baselines: Optional[Dict[str, float]] = None,
) -> None:
    if arch_trials.empty:
        return
    modes = [m for m in TARGET_MODES if m in set(arch_trials["mode"].astype(str))]
    if not modes:
        return
    colors = _mode_color_map(modes)
    task_order = ["donor", "acceptor_class", "acceptor_superclass", "acceptor_pathway"]
    metric_defs = []
    present_tasks = set(arch_trials["task"].astype(str))
    for task in task_order:
        if task not in present_tasks:
            continue
        metric_defs.append((task, "aupr", f"{_task_label(task)} AP"))
        metric_defs.append((task, "auroc", f"{_task_label(task)} AUROC"))
    if not metric_defs:
        return

    tick_label_prefix = {
        "donor": "",
        "acceptor_class": "Class",
        "acceptor_superclass": "Superclass",
        "acceptor_pathway": "Pathway",
    }

    def _short_metric_label(task: str, metric: str) -> str:
        prefix = tick_label_prefix.get(task, _task_label(task))
        metric_label = "AP" if metric == "aupr" else metric.upper()
        return metric_label if not prefix else f"{prefix} {metric_label}"

    donor_positions: List[float] = []
    acceptor_positions: List[float] = []
    positions: List[float] = []
    next_pos = 1.0
    section_gap = 0.9
    for task, _, _ in metric_defs:
        positions.append(next_pos)
        if task == "donor":
            donor_positions.append(next_pos)
        else:
            acceptor_positions.append(next_pos)
        next_pos += 1.0
        if task == "donor" and len(donor_positions) == 2 and acceptor_positions == []:
            next_pos += section_gap
    divider_x: Optional[float] = None
    if donor_positions and acceptor_positions:
        divider_x = 0.5 * (max(donor_positions) + min(acceptor_positions))

    fig, axes = plt.subplots(1, len(modes), figsize=(4.6 * len(modes), 6.2), sharey=True)
    if len(modes) == 1:
        axes = [axes]
    y_ticks = np.round(np.arange(0.0, 1.001, 0.05), 2)
    for ax, mode in zip(axes, modes):
        sub = arch_trials.loc[arch_trials["mode"] == mode]
        data = []
        labels = []
        for task, metric, _ in metric_defs:
            vals = sub.loc[(sub["task"] == task) & sub[metric].notna(), metric].astype(float).tolist()
            data.append(vals if vals else [np.nan])
            labels.append(_short_metric_label(task, metric))
        bp = ax.boxplot(
            data,
            positions=positions,
            patch_artist=True,
            widths=0.6,
            showmeans=True,
            meanline=False,
            showfliers=False,
            whis=1.5 if show_outliers else (0, 100),
            meanprops={
                "marker": "o",
                "markerfacecolor": "#bdbdbd",
                "markeredgecolor": "black",
                "markersize": 10,
            },
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[mode])
            patch.set_alpha(0.55)
            patch.set_edgecolor("black")
        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.2)
        if show_outliers:
            # Draw outlier points manually with horizontal jitter for readability.
            for pos, values in enumerate(data, start=1):
                vals = np.asarray(values, dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                q1 = float(np.percentile(vals, 25))
                q3 = float(np.percentile(vals, 75))
                iqr = q3 - q1
                if iqr <= 0:
                    continue
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = vals[(vals < lower) | (vals > upper)]
                if outliers.size == 0:
                    continue
                jitter = np.linspace(-0.08, 0.08, outliers.size) if outliers.size > 1 else np.array([0.0])
                ax.scatter(
                    np.full(outliers.size, float(positions[pos - 1])) + jitter,
                    outliers,
                    s=20,
                    marker="o",
                    facecolor="white",
                    edgecolor="black",
                    linewidths=0.7,
                    alpha=0.9,
                    zorder=3,
                )
        # Draw baseline AP reference segments only over relevant metric boxes.
        if aupr_baselines:
            for idx, (task, metric, _) in enumerate(metric_defs):
                if metric != "aupr":
                    continue
                baseline = _safe_float(aupr_baselines.get(task))
                if baseline is None:
                    continue
                x_pos = positions[idx]
                ax.hlines(
                    baseline,
                    xmin=x_pos - 0.50,
                    xmax=x_pos + 0.50,
                    colors="black",
                    linestyles=":",
                    linewidth=2.2,
                    alpha=0.9,
                )
        if divider_x is not None:
            ax.axvline(
                divider_x,
                color="black",
                linestyle="--",
                linewidth=1.0,
                alpha=0.75,
            )
        ax.set_title(MODE_LABELS.get(mode, mode))
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(y_ticks)
        ax.set_xticks(positions, labels)
        # Match battery-plot label formatting: right-aligned text anchored at tick marks.
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(20)
            lbl.set_ha("right")
            lbl.set_rotation_mode("anchor")
        bottom_trans = ax.get_xaxis_transform()
        bracket_y = -0.16
        bracket_top = -0.12
        label_y = -0.22
        if donor_positions:
            donor_min = min(donor_positions)
            donor_max = max(donor_positions)
            ax.plot([donor_min, donor_max], [bracket_y, bracket_y], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
            ax.plot([donor_min, donor_min], [bracket_y, bracket_top], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
            ax.plot([donor_max, donor_max], [bracket_y, bracket_top], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
            ax.text((donor_min + donor_max) / 2.0, label_y, "Donor", transform=bottom_trans, ha="center", va="top")
        if acceptor_positions:
            acceptor_min = min(acceptor_positions)
            acceptor_max = max(acceptor_positions)
            ax.plot([acceptor_min, acceptor_max], [bracket_y, bracket_y], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
            ax.plot([acceptor_min, acceptor_min], [bracket_y, bracket_top], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
            ax.plot([acceptor_max, acceptor_max], [bracket_y, bracket_top], transform=bottom_trans, color="black", lw=1.0, clip_on=False)
            ax.text((acceptor_min + acceptor_max) / 2.0, label_y, "Acceptor", transform=bottom_trans, ha="center", va="top")
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)
    legend_handles = []
    if show_outliers:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=6,
                linestyle="None",
                label="Outlier points (jittered)",
            )
        )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#bdbdbd",
            markeredgecolor="black",
            markersize=10.5,
            linestyle="None",
            label="Mean",
        )
    )
    if aupr_baselines and any(_safe_float(v) is not None for v in aupr_baselines.values()):
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="black",
                linestyle=":",
                linewidth=2.2,
                label="Baseline AP",
            )
        )
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.82, 0.98),
        bbox_transform=fig.transFigure,
        ncol=1,
        frameon=False,
    )
    # Keep full canvas size but shrink panel area so legends fit inside the figure.
    fig.tight_layout(rect=(0, 0.14, 0.78, 1))
    fig.savefig(out_path)
    plt.close(fig)


def _compute_architecture_mixedlm(arch_trials: pd.DataFrame) -> pd.DataFrame:
    if arch_trials.empty:
        return pd.DataFrame()
    if smf is None:
        print(
            "[WARN] statsmodels is not installed; writing an empty mixed-effects table."
        )
        return pd.DataFrame()

    task_order = ["donor", "acceptor_class", "acceptor_superclass", "acceptor_pathway"]
    metric_defs = [
        (task, metric)
        for task in task_order
        if task in set(arch_trials["task"].astype(str))
        for metric in ("aupr", "auroc")
    ]
    rows: List[Dict[str, Any]] = []
    for task, metric in metric_defs:
        base = arch_trials.loc[(arch_trials["task"] == task) & arch_trials[metric].notna()].copy()
        if base.empty:
            continue
        for param_col in ("C", "tol"):
            sub = base.loc[base[param_col].notna()].copy()
            if sub.empty:
                continue
            sub[param_col] = pd.to_numeric(sub[param_col], errors="coerce")
            sub = sub.loc[sub[param_col] > 0].copy()
            if sub.empty:
                continue
            sub["param_log10"] = np.log10(sub[param_col].astype(float))
            sub["mode"] = sub["mode"].astype(str)
            n_groups = int(sub["mode"].nunique())
            if n_groups < 2 or len(sub) <= n_groups:
                continue
            try:
                model = smf.mixedlm(f"{metric} ~ param_log10", data=sub, groups=sub["mode"])
                fit = model.fit(reml=False, method="lbfgs", maxiter=1000, disp=False)
                coef = float(fit.params.get("param_log10", np.nan))
                stderr = float(fit.bse.get("param_log10", np.nan))
                zval = float(fit.tvalues.get("param_log10", np.nan))
                pval = float(fit.pvalues.get("param_log10", np.nan))
                ci_low, ci_high = fit.conf_int().loc["param_log10"].tolist()
                converged = bool(getattr(fit, "converged", False))
                aic = float(getattr(fit, "aic", np.nan))
                bic = float(getattr(fit, "bic", np.nan))
            except Exception as exc:
                rows.append(
                    {
                        "task": task,
                        "metric": metric,
                        "parameter": param_col,
                        "n_obs": int(len(sub)),
                        "n_groups": int(n_groups),
                        "coef_param_log10": np.nan,
                        "stderr": np.nan,
                        "z_value": np.nan,
                        "p_value": np.nan,
                        "ci_low_95": np.nan,
                        "ci_high_95": np.nan,
                        "converged": False,
                        "aic": np.nan,
                        "bic": np.nan,
                        "fit_error": type(exc).__name__,
                    }
                )
                continue
            rows.append(
                {
                    "task": task,
                    "metric": metric,
                    "parameter": param_col,
                    "n_obs": int(len(sub)),
                    "n_groups": int(n_groups),
                    "coef_param_log10": coef,
                    "stderr": stderr,
                    "z_value": zval,
                    "p_value": pval,
                    "ci_low_95": float(ci_low),
                    "ci_high_95": float(ci_high),
                    "converged": converged,
                    "aic": aic,
                    "bic": bic,
                    "fit_error": "",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    paths = sorted(glob.glob(args.input_glob, recursive=True))
    if args.run_name:
        paths = [p for p in paths if _extract_run_name(p) == args.run_name]
    if not paths:
        raise SystemExit("No metrics_v12_*.json files found.")

    battery_rows: List[Dict[str, Any]] = []
    class_rows: List[Dict[str, Any]] = []
    architecture_rows: List[Dict[str, Any]] = []
    architecture_trial_rows: List[Dict[str, Any]] = []
    dummy_baseline_rows: List[Dict[str, Any]] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        b, c, a, at = _extract_rows(payload, os.path.basename(path), _extract_run_name(path), _extract_run_index(path))
        battery_rows.extend(b)
        class_rows.extend(c)
        architecture_rows.extend(a)
        architecture_trial_rows.extend(at)
        if compute_dummy_baseline_from_metrics_payload is not None:
            try:
                baseline = compute_dummy_baseline_from_metrics_payload(payload)
                for row in baseline:
                    dummy_baseline_rows.append(
                        {
                            "source_file": os.path.basename(path),
                            "task": row.get("task"),
                            "split": row.get("split"),
                            "threshold": row.get("threshold"),
                            "dummy_best_aupr": row.get("dummy_best_aupr"),
                            "dummy_best_strategy": row.get("best_dummy_strategy"),
                        }
                    )
            except Exception:
                pass

    battery_df = pd.DataFrame(battery_rows)
    class_df = pd.DataFrame(class_rows)
    arch_df = pd.DataFrame(architecture_rows)
    arch_trial_df = pd.DataFrame(architecture_trial_rows)

    if battery_df.empty and arch_df.empty:
        raise SystemExit("No architecture/battery rows extracted from metrics.")

    if not battery_df.empty:
        battery_df = battery_df.sort_values(
            ["run_name", "run_index", "mode", "task", "split", "test_variant"]
        ).reset_index(drop=True)
        if dummy_baseline_rows:
            baseline_df = pd.DataFrame(dummy_baseline_rows)
            if not baseline_df.empty:
                baseline_df["dummy_best_aupr"] = pd.to_numeric(baseline_df["dummy_best_aupr"], errors="coerce")
                baseline_df = baseline_df.drop_duplicates(
                    subset=["source_file", "task", "split", "threshold"], keep="last"
                )
                battery_df = battery_df.merge(
                    baseline_df,
                    on=["source_file", "task", "split", "threshold"],
                    how="left",
                )
                mask = battery_df["dummy_best_aupr"].notna()
                if mask.any():
                    battery_df.loc[mask, "expected_random_aupr"] = battery_df.loc[mask, "dummy_best_aupr"]
                battery_df = battery_df.drop(columns=["dummy_best_aupr"], errors="ignore")
        for col in ("aupr", "auroc", "expected_random_aupr"):
            battery_df[col] = pd.to_numeric(battery_df[col], errors="coerce").round(3)

    if args.test_predictions_override:
        battery_df, class_df = _apply_test_prediction_override(
            battery_df,
            class_df,
            args.test_predictions_override,
            test_variant=args.publication_test_variant,
        )
        print(f"[INFO] Recomputed held-out test rows from -> {args.test_predictions_override}")

    if args.output_tsv:
        output_tsv = args.output_tsv
    elif args.run_name:
        output_tsv = str(Path("data/ml/results/v12") / args.run_name / "results" / "model_compare_condensed.tsv")
    else:
        output_tsv = DEFAULT_OUTPUT_TSV
    os.makedirs(os.path.dirname(output_tsv) or ".", exist_ok=True)
    if battery_df.empty:
        pd.DataFrame().to_csv(output_tsv, sep="\t", index=False)
    else:
        battery_df.to_csv(output_tsv, sep="\t", index=False)
    print(f"[INFO] Wrote condensed TSV -> {output_tsv}")

    if args.plot_prefix:
        plot_prefix = args.plot_prefix
    elif args.run_name:
        plot_prefix = str(Path("data/ml/results/v12") / args.run_name / "results" / "model_compare")
    else:
        plot_prefix = str(Path("data/ml/results/v12") / "model_compare")
    os.makedirs(os.path.dirname(plot_prefix) or ".", exist_ok=True)

    battery_plot = f"{plot_prefix}_battery_train_test.pdf"
    battery_threshold_plot = f"{plot_prefix}_battery_threshold_effects.pdf"
    battery_acceptor_levels_plot = f"{plot_prefix}_battery_acceptor_level_effects.pdf"
    battery_variant_plot = f"{plot_prefix}_battery_test_variant_effects.pdf"
    train_aupr_scatter_plot = f"{plot_prefix}_train_aupr_vs_class_size.pdf"
    train_aupr_scatter_acceptors_only_plot = f"{plot_prefix}_train_aupr_vs_class_size_acceptors_only.pdf"
    arch_grid_plot = f"{plot_prefix}_architecture_grid_variability.pdf"
    arch_aupr_baselines: Dict[str, float] = {}
    if not battery_df.empty:
        for task_name in sorted(set(battery_df["task"].dropna().astype(str))):
            sub = battery_df.loc[
                (battery_df["task"] == task_name)
                & (battery_df["split"] == "train")
                & (battery_df["threshold"] == "max_identity_100")
                & battery_df["expected_random_aupr"].notna()
            ]
            if not sub.empty:
                val = _safe_float(sub["expected_random_aupr"].mean())
                if val is not None:
                    arch_aupr_baselines[task_name] = float(val)
    _plot_battery_train_test(battery_df, class_df, battery_plot)
    _plot_battery_threshold_effect(battery_df, class_df, battery_threshold_plot)
    _plot_acceptor_level_comparison(battery_df, class_df, battery_acceptor_levels_plot)
    _plot_battery_test_variant_effect(battery_df, battery_variant_plot)
    _plot_train_aupr_vs_class_size(class_df, train_aupr_scatter_plot)
    _plot_train_aupr_vs_class_size_acceptors_only(class_df, train_aupr_scatter_acceptors_only_plot)
    if args.publication_subset_plot:
        publication_plot = (
            f"{plot_prefix}_battery_train_test_publication_subset.pdf"
            if args.publication_subset_plot == "__AUTO__"
            else args.publication_subset_plot
        )
        _plot_publication_battery_subset(
            battery_df,
            class_df,
            publication_plot,
            test_variant=args.publication_test_variant,
        )
        print(f"[INFO] Wrote publication subset plot -> {publication_plot}")
    _plot_architecture_grid_boxplots(
        arch_trial_df,
        arch_grid_plot,
        show_outliers=bool(args.show_outliers),
        aupr_baselines=arch_aupr_baselines,
    )
    mixedlm_source_df = arch_trial_df
    mixedlm_df = _compute_architecture_mixedlm(mixedlm_source_df)
    mixedlm_output_tsv = (
        f"{plot_prefix}_architecture_mixedlm.tsv"
        if args.mixedlm_output_tsv in (None, "__AUTO__")
        else args.mixedlm_output_tsv
    )
    if mixedlm_df.empty:
        pd.DataFrame(
            columns=[
                "task",
                "metric",
                "parameter",
                "n_obs",
                "n_groups",
                "coef_param_log10",
                "stderr",
                "z_value",
                "p_value",
                "ci_low_95",
                "ci_high_95",
                "converged",
                "aic",
                "bic",
                "fit_error",
            ]
        ).to_csv(mixedlm_output_tsv, sep="\t", index=False)
    else:
        for col in ("coef_param_log10", "stderr", "z_value", "p_value", "ci_low_95", "ci_high_95", "aic", "bic"):
            mixedlm_df[col] = pd.to_numeric(mixedlm_df[col], errors="coerce").round(6)
        mixedlm_df = mixedlm_df.sort_values(["task", "metric", "parameter"]).reset_index(drop=True)
        mixedlm_df.to_csv(mixedlm_output_tsv, sep="\t", index=False)
    print(f"[INFO] Wrote plot -> {battery_plot}")
    if os.path.exists(battery_threshold_plot):
        print(f"[INFO] Wrote plot -> {battery_threshold_plot}")
    if os.path.exists(battery_acceptor_levels_plot):
        print(f"[INFO] Wrote plot -> {battery_acceptor_levels_plot}")
    if os.path.exists(battery_variant_plot):
        print(f"[INFO] Wrote plot -> {battery_variant_plot}")
    if os.path.exists(train_aupr_scatter_plot):
        print(f"[INFO] Wrote plot -> {train_aupr_scatter_plot}")
    if os.path.exists(train_aupr_scatter_acceptors_only_plot):
        print(f"[INFO] Wrote plot -> {train_aupr_scatter_acceptors_only_plot}")
    if not arch_trial_df.empty:
        print(f"[INFO] Wrote plot -> {arch_grid_plot}")
    print(f"[INFO] MixedLM source: architecture_tuning_trials ({len(arch_trial_df)} rows)")
    print(f"[INFO] Wrote mixed-effects table -> {mixedlm_output_tsv}")


if __name__ == "__main__":
    main()
