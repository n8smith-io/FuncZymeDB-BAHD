#!/usr/bin/env python3
"""
summarize_out_of_family_scores.py

Characterize FuncPred-AI score distributions on out-of-family input.

The reviewer question (R2/R3 comment 11; revision plan 6.2) is not "does the
model get out-of-family sequences right" -- there is no right answer for a
kinase. It is whether the model returns *confident but spurious* predictions on
input it was never trained to see. So the reported statistic is the per-sequence
maximum probability across labels within a task: the score a user would actually
act on. A panel whose maximum probabilities pile up near zero is evidence the
classifier is not confidently wrong; mass above the operating threshold is
evidence it is, and quantifies how much.

Every number is reported against the in-family distribution, because the
out-of-family scores are only interpretable relative to what real BAHDs score
under the same model.

Inputs are FuncPred-AI long-form TSVs (Query, Task, Label, Probability), so this
runs unchanged against whatever model version produced them -- the analysis does
not need to be rewritten when the classifiers are retrained under the
group-aware harness.

Usage:
    python code/ml/eval/summarize_out_of_family_scores.py \
      --out_of_family_tsv data/ml/eval/out_of_family_panel.funcpred_ai.long.tsv \
      --in_family_tsv data/ml/eval/in_family_reference.funcpred_ai.long.tsv \
      --provenance_tsv data/ml/eval/out_of_family_panel.provenance.tsv \
      --output_tsv results/out_of_family_score_summary.tsv \
      --output_figure results/out_of_family_score_distributions.png \
      --person NS
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

IN_FAMILY_TIER = "in_family"

# Fixed tier order -- distance from the BAHD family, nearest first. Colors are
# assigned by this order and never cycled.
TIER_ORDER: Sequence[str] = ("catlike", "acyltransfer", "unrelated", "shuffled")

TIER_LABELS: Dict[str, str] = {
    "catlike": "CAT-like fold relatives",
    "acyltransfer": "Other acyltransferases",
    "unrelated": "Unrelated proteins",
    "shuffled": "Shuffled BAHDs",
    IN_FAMILY_TIER: "BAHDs (in-family)",
}

# Categorical slots 1, 2, 3, 7 of the reference palette. Validated together with
# `validate_palette.js --pairs all --mode light`: worst CVD dE 9.2, worst
# normal-vision dE 16.3, both clear. Aqua warns below 3:1 on the light surface,
# so every panel carries a visible direct label and the companion TSV is the
# table view -- the relief rule this figure relies on.
TIER_COLORS: Dict[str, str] = {
    "catlike": "#2a78d6",
    "acyltransfer": "#eb6834",
    "unrelated": "#1baf7a",
    "shuffled": "#4a3aa7",
}
REFERENCE_COLOR = "#8a8a86"

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e4e0"
SURFACE = "#fcfcfb"

THRESHOLDS = (0.5, 0.7, 0.9)

SUMMARY_FIELDS = [
    "task",
    "tier",
    "tier_label",
    "n_sequences",
    "median_max_prob",
    "p90_max_prob",
    "p95_max_prob",
    "max_max_prob",
]


def load_long_tsv(path: str, label: str) -> pd.DataFrame:
    tsv_path = Path(path)
    if not tsv_path.exists():
        sys.exit(f"Error: {label} TSV {path} not found.")
    frame = pd.read_csv(tsv_path, sep="\t")
    required = {"Query", "Task", "Probability"}
    missing = required - set(frame.columns)
    if missing:
        sys.exit(
            f"Error: {path} is missing column(s): {', '.join(sorted(missing))}. "
            "Expected a FuncPred-AI long-form TSV."
        )
    frame["Probability"] = pd.to_numeric(frame["Probability"], errors="coerce")
    return frame.dropna(subset=["Probability"])


def max_probability_per_sequence(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce long-form predictions to one row per (sequence, task): its top score."""
    return (
        frame.groupby(["Query", "Task"], dropna=False)["Probability"]
        .max()
        .reset_index()
        .rename(columns={"Probability": "max_prob"})
    )


def attach_tiers(scores: pd.DataFrame, provenance_tsv: Optional[str]) -> pd.DataFrame:
    if not provenance_tsv:
        scores["tier"] = "out_of_family"
        return scores
    prov_path = Path(provenance_tsv)
    if not prov_path.exists():
        sys.exit(f"Error: provenance TSV {provenance_tsv} not found.")
    prov = pd.read_csv(prov_path, sep="\t")
    if "seq_id" not in prov.columns or "tier" not in prov.columns:
        sys.exit(f"Error: {provenance_tsv} must have seq_id and tier columns.")
    merged = scores.merge(
        prov[["seq_id", "tier"]], left_on="Query", right_on="seq_id", how="left"
    )
    unmapped = int(merged["tier"].isna().sum())
    if unmapped:
        print(f"Warning: {unmapped} scored sequence(s) had no provenance row; labeled 'unknown'.")
    merged["tier"] = merged["tier"].fillna("unknown")
    return merged.drop(columns=["seq_id"])


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (task, tier), group in scores.groupby(["Task", "tier"], dropna=False):
        values = group["max_prob"].to_numpy(dtype=float)
        if values.size == 0:
            continue
        row: Dict[str, object] = {
            "task": task,
            "tier": tier,
            "tier_label": TIER_LABELS.get(str(tier), str(tier)),
            "n_sequences": int(values.size),
            "median_max_prob": round(float(np.median(values)), 4),
            "p90_max_prob": round(float(np.percentile(values, 90)), 4),
            "p95_max_prob": round(float(np.percentile(values, 95)), 4),
            "max_max_prob": round(float(values.max()), 4),
        }
        for threshold in THRESHOLDS:
            fraction = float((values >= threshold).mean())
            row[f"frac_ge_{threshold}"] = round(fraction, 4)
            row[f"n_ge_{threshold}"] = int((values >= threshold).sum())
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    order = {tier: i for i, tier in enumerate([IN_FAMILY_TIER, *TIER_ORDER])}
    frame["_order"] = frame["tier"].map(lambda t: order.get(str(t), len(order)))
    return frame.sort_values(["task", "_order"], kind="stable").drop(columns=["_order"])


def ecdf(values: np.ndarray) -> tuple:
    ordered = np.sort(values)
    cumulative = np.arange(1, ordered.size + 1) / ordered.size
    return ordered, cumulative


def plot_distributions(scores: pd.DataFrame, output_path: str, title_suffix: str = "") -> None:
    tasks = [t for t in ("acceptor_class", "donor") if t in set(scores["Task"])]
    tasks += [t for t in sorted(set(scores["Task"])) if t not in tasks]
    tiers = [t for t in TIER_ORDER if t in set(scores["tier"])]
    if not tasks or not tiers:
        print("Warning: nothing to plot.")
        return

    fig, axes = plt.subplots(
        len(tasks), len(tiers),
        figsize=(3.1 * len(tiers), 2.9 * len(tasks)),
        sharex=True, sharey=True, squeeze=False,
    )
    fig.patch.set_facecolor(SURFACE)

    for row, task in enumerate(tasks):
        reference = scores[(scores["Task"] == task) & (scores["tier"] == IN_FAMILY_TIER)]
        ref_values = reference["max_prob"].to_numpy(dtype=float)
        for col, tier in enumerate(tiers):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(GRID_COLOR)
            ax.grid(True, color=GRID_COLOR, linewidth=0.8, alpha=0.9)
            ax.set_axisbelow(True)

            if ref_values.size:
                x, y = ecdf(ref_values)
                ax.plot(x, y, color=REFERENCE_COLOR, linewidth=2.0, linestyle="--",
                        label=TIER_LABELS[IN_FAMILY_TIER], zorder=2)

            subset = scores[(scores["Task"] == task) & (scores["tier"] == tier)]
            values = subset["max_prob"].to_numpy(dtype=float)
            if values.size:
                x, y = ecdf(values)
                ax.plot(x, y, color=TIER_COLORS.get(tier, "#000000"), linewidth=2.0,
                        label=TIER_LABELS.get(tier, tier), zorder=3)

            for threshold in (0.5, 0.9):
                ax.axvline(threshold, color=GRID_COLOR, linewidth=1.5, zorder=1)

            # Direct label per panel: identity is never color-alone, and this is
            # the relief the aqua contrast warning requires. Only the top row is
            # titled -- the panel columns are the same sequences in both rows,
            # so repeating the titles would be redundant ink.
            if row == 0:
                ax.set_title(
                    f"{TIER_LABELS.get(tier, tier)}  (n={values.size})",
                    fontsize=9, color=TEXT_PRIMARY, pad=6,
                )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
            if col == 0:
                ax.set_ylabel(f"{task}\ncumulative fraction", fontsize=9, color=TEXT_PRIMARY)
            if row == len(tasks) - 1:
                ax.set_xlabel("max predicted probability", fontsize=9, color=TEXT_PRIMARY)

    # Each panel carries a different tier color, so a tier legend built from one
    # panel would mislabel the rest. Tiers are direct-labeled by panel title;
    # the legend explains only the reference line common to every panel.
    reference_handle = Line2D([], [], color=REFERENCE_COLOR, linewidth=2.0, linestyle="--")
    fig.legend([reference_handle], [f"{TIER_LABELS[IN_FAMILY_TIER]} — reference, repeated in every panel"],
               loc="lower center", frameon=False, fontsize=9,
               labelcolor=TEXT_SECONDARY, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        "FuncPred-AI score distributions on out-of-family input" + title_suffix,
        fontsize=11, color=TEXT_PRIMARY, y=1.0,
    )
    fig.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote figure to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize FuncPred-AI score distributions on out-of-family sequences."
    )
    parser.add_argument("--out_of_family_tsv", required=True,
                        help="FuncPred-AI long-form TSV for the out-of-family panel.")
    parser.add_argument("--in_family_tsv", required=True,
                        help="FuncPred-AI long-form TSV for real BAHDs (the reference distribution).")
    parser.add_argument("--provenance_tsv", default=None,
                        help="Panel provenance TSV, used to group sequences by tier.")
    parser.add_argument("--output_tsv", required=True, help="Summary statistics TSV to write.")
    parser.add_argument("--output_figure", default=None, help="Optional figure path (PNG or PDF).")
    parser.add_argument("--scores_tsv", default=None,
                        help="Optional per-sequence max-probability table, for inspection.")
    parser.add_argument("--person", required=True, help="Initials or name for provenance.")
    args = parser.parse_args()

    oof = attach_tiers(
        max_probability_per_sequence(load_long_tsv(args.out_of_family_tsv, "out-of-family")),
        args.provenance_tsv,
    )
    in_family = max_probability_per_sequence(load_long_tsv(args.in_family_tsv, "in-family"))
    in_family["tier"] = IN_FAMILY_TIER

    scores = pd.concat([in_family, oof], ignore_index=True, sort=False)

    summary = summarize(scores)
    if summary.empty:
        sys.exit("Error: no scores to summarize.")

    out_tsv = Path(args.output_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_tsv, sep="\t", index=False)
    print(f"Wrote summary to {args.output_tsv}")

    if args.scores_tsv:
        scores_path = Path(args.scores_tsv)
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(scores_path, sep="\t", index=False)
        print(f"Wrote per-sequence scores to {args.scores_tsv}")

    if args.output_figure:
        plot_distributions(scores, args.output_figure)

    print(f"\nSummary ({args.person}):")
    for task in summary["task"].unique():
        print(f"\n  Task: {task}")
        block = summary[summary["task"] == task]
        for _, row in block.iterrows():
            print(
                f"    {row['tier_label']:<28s} n={row['n_sequences']:<5d} "
                f"median={row['median_max_prob']:.3f}  p95={row['p95_max_prob']:.3f}  "
                f"frac>=0.9={row['frac_ge_0.9']:.3f}"
            )


if __name__ == "__main__":
    main()
