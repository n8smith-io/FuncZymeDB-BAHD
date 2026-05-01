#!/usr/bin/env python3
"""
aggregate_summary_v12.py

Produce:
1) one condensed TSV focused on train vs test donor/acceptor AUPR+AUROC
2) battery comparison plot with class-level point overlays and expected-random lines
3) architecture-only boxplots to summarize run-to-run metric variance
4) architecture grid-search boxplots across all tested parameter trials (5-fold CV)

Usage:
  python ML/aggregate_summary_v12.py --run_name 20260318_174804

Optional:
  python ML/aggregate_summary_v12.py \
    --input_glob "ML/results/v12/**/metrics_v12_*.json" \
    --run_name <run_name_from_training> \
    --output_tsv ML/results/v12/<run_name_from_training>/results/model_compare_condensed.tsv \
    --plot_prefix ML/results/v12/<run_name_from_training>/results/model_compare \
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
from matplotlib.lines import Line2D
try:
    from dummy_baseline_v12 import compute_dummy_baseline_from_metrics_payload
except Exception:  # pragma: no cover
    compute_dummy_baseline_from_metrics_payload = None
try:
    import statsmodels.formula.api as smf
except Exception:  # pragma: no cover
    smf = None

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"


DEFAULT_INPUT_GLOB = "ML/results/v12/**/metrics_v12_*.json"
DEFAULT_OUTPUT_TSV = "ML/results/v12/model_compare_condensed.tsv"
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
                    vals.append(_safe_float(msub[metric].mean()))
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
                            legend_label = "Train Baseline AUPR" if split == "train" else "Test Baseline AUPR"
                        ax.axhline(
                            exp_line,
                            color="black",
                            linestyle="--" if split == "train" else ":",
                            linewidth=1.1,
                            alpha=0.9 if split == "train" else 0.9,
                            label=legend_label,
                        )

            ax.set_title(f"{_task_label(task)} {metric.upper()}")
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


def _plot_battery_threshold_effect(agg: pd.DataFrame, out_path: str) -> None:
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
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True, sharey=True)

    for ax, task in zip(axes, tasks):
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
        ax.set_title(f"{_task_label(task)} AUPR")
        ax.set_ylim(0.4, 1.0)
        ax.set_yticks(np.round(np.arange(0.4, 1.001, 0.05), 2))
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([str(t) for t in thresholds], rotation=0)
    axes[-1].set_xlim(float(max(thresholds)) + 1.0, float(min(thresholds)) - 1.0)
    axes[-1].set_xlabel("CD-HIT Max Identity Threshold (%)")
    axes[0].set_ylabel("AUPR")
    axes[1].set_ylabel("AUPR")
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


def _plot_acceptor_level_comparison(agg: pd.DataFrame, out_path: str) -> None:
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
    for ax, (split, split_label) in zip(axes, split_defs):
        ssub = sub.loc[sub["split"] == split]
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
        ax.set_title(f"Acceptor Level Comparison ({split_label} AUPR)")
        ax.set_ylim(0.0, 1.02)
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel("AUPR")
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
        ax.set_title(f"{_task_label(task)} AUPR")
        ax.set_ylim(0.6, 1.0)
        ax.set_yticks(np.round(np.arange(0.6, 1.001, 0.05), 2))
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
    axes[0].set_ylabel("AUPR")
    axes[1].set_ylabel("AUPR")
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


def _plot_train_aupr_vs_class_size(cls: pd.DataFrame, out_path: str) -> None:
    if cls.empty:
        return
    base = cls.loc[cls["aupr"].notna() & cls["class_size"].notna()].copy()
    if {"train_variant", "test_variant"}.issubset(base.columns):
        base = base.loc[base["test_variant"] == base["train_variant"]].copy()
    if base.empty:
        return
    train_sub = base.loc[(base["split"] == "train")].copy()
    if "threshold" in train_sub.columns:
        train_sub = train_sub.loc[train_sub["threshold"] == "max_identity_100"].copy()
    if train_sub.empty:
        return

    # For test panel, use the train-set class size for each class/mode/task key.
    key_cols = ["mode", "task", "label"]
    for opt_col in ("run_name", "run_index", "train_variant"):
        if opt_col in train_sub.columns and opt_col in base.columns:
            key_cols.append(opt_col)
    train_size_lookup = (
        train_sub.groupby(key_cols, dropna=False, as_index=False)["class_size"].mean().rename(columns={"class_size": "train_class_size"})
    )
    test_sub = base.loc[(base["split"] == "test")].copy()
    if "threshold" in test_sub.columns:
        test_sub = test_sub.loc[test_sub["threshold"] == "test_set"].copy()
    if not test_sub.empty:
        test_sub = test_sub.merge(train_size_lookup, on=key_cols, how="left")
        test_sub["class_size"] = pd.to_numeric(test_sub["train_class_size"], errors="coerce")
        test_sub = test_sub.loc[test_sub["class_size"].notna()].copy()

    present_modes = set(train_sub["mode"].astype(str)) | set(test_sub["mode"].astype(str))
    modes = [m for m in BATTERY_MODE_ORDER if m in present_modes]
    modes.extend(sorted(present_modes.difference(modes)))
    colors = _mode_color_map(modes)
    task_markers = {"donor": "o", "acceptor_class": "^"}
    tasks = [t for t in ("donor", "acceptor_class") if t in set(base["task"].astype(str))]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True, sharey=True)
    panel_defs = [
        (axes[0], train_sub, "Train AUPR vs Class Size"),
        (axes[1], test_sub, "Test AUPR vs Train Class Size"),
    ]
    fit_drawn = False
    fit_note: Optional[str] = None
    train_fit_coef: Optional[Tuple[float, float]] = None
    test_fit_note: Optional[str] = None
    for ax, panel_df, title in panel_defs:
        for mode in modes:
            for task in tasks:
                msub = panel_df.loc[(panel_df["mode"] == mode) & (panel_df["task"] == task)]
                if msub.empty:
                    continue
                ax.scatter(
                    msub["class_size"].astype(float).to_numpy(),
                    msub["aupr"].astype(float).to_numpy(),
                    s=42,
                    marker=task_markers.get(task, "o"),
                    facecolor=colors[mode],
                    edgecolor="black",
                    linewidth=0.5,
                    alpha=0.5,
                )
        # Fit only the top (train) panel.
        y_line = None
        if title.startswith("Train"):
            fit_df = panel_df.loc[panel_df["class_size"].notna() & panel_df["aupr"].notna()].copy()
            if not fit_df.empty:
                x_vals = fit_df["class_size"].astype(float).to_numpy()
                y_vals = fit_df["aupr"].astype(float).to_numpy()
                valid = np.isfinite(x_vals) & np.isfinite(y_vals) & (x_vals > 0) & (y_vals > 0)
                x_vals = x_vals[valid]
                y_vals = y_vals[valid]
                if x_vals.size >= 2 and np.unique(x_vals).size >= 2:
                    x_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 200)
                    # Single model: y = a * sqrt(x) + b (intercept learned from data).
                    coef = np.polyfit(np.sqrt(x_vals), y_vals, 1)
                    train_fit_coef = (float(coef[0]), float(coef[1]))
                    yhat = coef[0] * np.sqrt(x_vals) + coef[1]
                    y_line = coef[0] * np.sqrt(x_line) + coef[1]
                    ss_tot = float(np.sum((y_vals - float(np.mean(y_vals))) ** 2))
                    ss_res = float(np.sum((y_vals - yhat) ** 2))
                    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
                    fit_note = f"sqrt(x), b={coef[1]:.3f}, R^2={r2:.3f}"
            if y_line is not None:
                ax.plot(
                    x_line,
                    y_line,
                    color="black",
                    linestyle="--",
                    linewidth=1.6,
                    alpha=0.9,
                    label="Fit",
                )
                fit_drawn = True
        elif title.startswith("Test") and train_fit_coef is not None:
            fit_df = panel_df.loc[panel_df["class_size"].notna() & panel_df["aupr"].notna()].copy()
            if not fit_df.empty:
                x_vals = fit_df["class_size"].astype(float).to_numpy()
                y_vals = fit_df["aupr"].astype(float).to_numpy()
                valid = np.isfinite(x_vals) & np.isfinite(y_vals) & (x_vals > 0) & (y_vals > 0)
                x_vals = x_vals[valid]
                y_vals = y_vals[valid]
                if x_vals.size >= 2 and np.unique(x_vals).size >= 2:
                    slope, intercept = train_fit_coef
                    x_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 200)
                    yhat = slope * np.sqrt(x_vals) + intercept
                    y_line = slope * np.sqrt(x_line) + intercept
                    ax.plot(
                        x_line,
                        y_line,
                        color="black",
                        linestyle="--",
                        linewidth=1.6,
                        alpha=0.9,
                    )
                    ss_tot = float(np.sum((y_vals - float(np.mean(y_vals))) ** 2))
                    ss_res = float(np.sum((y_vals - yhat) ** 2))
                    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
                    test_fit_note = f"train fit reused, R^2={r2:.3f}"
        ax.set_title(title)
        ax.set_xscale("linear")
        ax.set_yscale("linear")
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks(np.round(np.arange(0.0, 1.01, 0.1), 2))
        ax.grid(axis="both", alpha=0.2, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel("AUPR")
    axes[-1].set_xlabel("Train Class Size")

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
                label="Fit (train panel)",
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
    if fit_note:
        axes[0].text(0.98, 0.03, fit_note, transform=axes[0].transAxes, ha="right", va="bottom", fontsize=10, color="black")
    if test_fit_note:
        axes[1].text(0.98, 0.03, test_fit_note, transform=axes[1].transAxes, ha="right", va="bottom", fontsize=10, color="black")
    fig.tight_layout(rect=(0, 0, 0.78, 1))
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
        metric_defs.append((task, "aupr", f"{_task_label(task)} AUPR"))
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
        metric_defs.append((task, "aupr", f"{_task_label(task)} AUPR"))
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
        metric_label = metric.upper()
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
        # Draw baseline AUPR reference segments only over relevant metric boxes.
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
                label="Baseline AUPR",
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
        raise SystemExit(
            "statsmodels is required for mixed-effects output. "
            "Install statsmodels in your environment or run this script from an environment that has it."
        )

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

    if args.output_tsv:
        output_tsv = args.output_tsv
    elif args.run_name:
        output_tsv = str(Path("ML/results/v12") / args.run_name / "results" / "model_compare_condensed.tsv")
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
        plot_prefix = str(Path("ML/results/v12") / args.run_name / "results" / "model_compare")
    else:
        plot_prefix = str(Path("ML/results/v12") / "model_compare")
    os.makedirs(os.path.dirname(plot_prefix) or ".", exist_ok=True)

    battery_plot = f"{plot_prefix}_battery_train_test.pdf"
    battery_threshold_plot = f"{plot_prefix}_battery_threshold_effects.pdf"
    battery_acceptor_levels_plot = f"{plot_prefix}_battery_acceptor_level_effects.pdf"
    battery_variant_plot = f"{plot_prefix}_battery_test_variant_effects.pdf"
    train_aupr_scatter_plot = f"{plot_prefix}_train_aupr_vs_class_size.pdf"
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
    _plot_battery_threshold_effect(battery_df, battery_threshold_plot)
    _plot_acceptor_level_comparison(battery_df, battery_acceptor_levels_plot)
    _plot_battery_test_variant_effect(battery_df, battery_variant_plot)
    _plot_train_aupr_vs_class_size(class_df, train_aupr_scatter_plot)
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
    if not arch_trial_df.empty:
        print(f"[INFO] Wrote plot -> {arch_grid_plot}")
    print(f"[INFO] MixedLM source: architecture_tuning_trials ({len(arch_trial_df)} rows)")
    print(f"[INFO] Wrote mixed-effects table -> {mixedlm_output_tsv}")


if __name__ == "__main__":
    main()
