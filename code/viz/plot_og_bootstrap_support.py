#!/usr/bin/env python3
"""
Plot FuncPred-OG bootstrap support from the annotation-masking analysis.

Answers R2/R3 major comment #10: how confident is orthogroup-based transfer when
characterized annotations are sparse? Characterized annotations are masked at
random, FuncPred-OG is re-run on the remainder, and recovery of the masked
substrate classes is measured across resamples.

Panel A reports pooled support against the number of characterized members that
survive masking in the query's orthogroup -- the sparse-annotation axis the
reviewers asked about. Panel B reports the distribution of per-enzyme support,
which is the per-prediction confidence value exposed in the web tool.

Note on terminology: the summary JSON calls the surviving characterized members
"donors" in the sense of annotation donors. That is unrelated to the acyl-donor
prediction task, so the axis is labelled "surviving characterized members".

Example:
    python code/viz/plot_og_bootstrap_support.py \
        --bootstrap-dir results/orthology/bootstrap \
        --output results/figures/orthology/02_results_funcpred_og_and_transfer/og_bootstrap_support.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]

# Hue encodes the prediction task; line style encodes the support definition.
# Validated as a categorical pair on a light surface (CVD dE 23.1, normal 32.5).
TASKS = ["donor", "acceptor"]
TASK_COLORS = {"donor": "#1668b0", "acceptor": "#d95f02"}
TASK_LABELS = {"donor": "Acyl donor-type", "acceptor": "Acceptor class"}

# Bucket keys as written by code/orthology/bootstrap_support.py, in reading order.
BUCKET_ORDER = ["0", "1", "2", "3-4", "5-9", "10+"]

SUPPORT_STYLES = {
    "support_union": ("-", "o", "any surviving member (union)"),
    "support_best_hit": ("--", "s", "single best hit"),
}

GRID_COLOR = "#BDBDBD"
MUTED_INK = "#4d4d4d"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap-dir",
        default="results/orthology/bootstrap",
        type=Path,
        help="Directory holding summary_<task>.json and enzyme_support_<task>.tsv.",
    )
    parser.add_argument(
        "--output",
        default="results/figures/orthology/02_results_funcpred_og_and_transfer/og_bootstrap_support.pdf",
        type=Path,
        help="Output path. An editable .svg sibling is always written alongside.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Raster DPI used for the saved figure.",
    )
    return parser.parse_args()


def load_summaries(bootstrap_dir: Path) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for task in TASKS:
        path = bootstrap_dir / f"summary_{task}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing bootstrap summary: {path}")
        with path.open() as handle:
            summaries[task] = json.load(handle)
    return summaries


def load_enzyme_support(bootstrap_dir: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for task in TASKS:
        path = bootstrap_dir / f"enzyme_support_{task}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Missing per-enzyme support table: {path}")
        df = pd.read_csv(path, sep="\t")
        # Enzymes never scored in any replicate carry no support value; they are
        # the abstentions and are counted separately rather than plotted as 0.
        frames[task] = df.loc[df["n_replicates_scored"] > 0].copy()
    return frames


def _bucket_series(summary: dict, field: str) -> tuple[list[int], list[float]]:
    buckets = summary["by_surviving_donors"]
    xs: list[int] = []
    ys: list[float] = []
    for i, key in enumerate(BUCKET_ORDER):
        value = buckets.get(key, {}).get(field)
        if value is None:
            continue
        xs.append(i)
        ys.append(float(value))
    return xs, ys


def plot_support_vs_occupancy(ax: plt.Axes, summaries: dict[str, dict]) -> None:
    for task in TASKS:
        for field, (linestyle, marker, _) in SUPPORT_STYLES.items():
            xs, ys = _bucket_series(summaries[task], field)
            ax.plot(
                xs,
                ys,
                linestyle=linestyle,
                marker=marker,
                markersize=6,
                linewidth=2.0,
                color=TASK_COLORS[task],
                markeredgecolor="white",
                markeredgewidth=0.8,
                zorder=3,
            )

    # The zero-survivor bucket has no support value by construction: with no
    # characterized member left in the orthogroup, FuncPred-OG returns nothing.
    ax.axvspan(-0.4, 0.5, color="#f0f0f0", zorder=0)
    abstain_n = sum(
        summaries[task]["by_surviving_donors"]["0"]["n_masked_events"] for task in TASKS
    )
    ax.text(
        0.05,
        0.72,
        "no surviving\ncharacterized\nmember:\nabstains\n(100% of\n"
        f"{abstain_n:,} events)",
        ha="left",
        va="center",
        fontsize=8.5,
        color=MUTED_INK,
        linespacing=1.35,
    )

    ax.set_xticks(range(len(BUCKET_ORDER)))
    ax.set_xticklabels(BUCKET_ORDER)
    ax.set_xlim(-0.4, len(BUCKET_ORDER) - 0.6)
    ax.set_ylim(0.6, 1.02)
    ax.set_xlabel("Surviving characterized members in orthogroup")
    ax.set_ylabel("Support (masked class recovered)")
    ax.set_title("A  Support vs. annotation sparsity", loc="left", fontsize=11, pad=8)

    task_handles = [
        Line2D([], [], color=TASK_COLORS[t], linewidth=2.0, label=TASK_LABELS[t])
        for t in TASKS
    ]
    style_handles = [
        Line2D(
            [],
            [],
            color=MUTED_INK,
            linewidth=2.0,
            linestyle=linestyle,
            marker=marker,
            markersize=6,
            label=label,
        )
        for linestyle, marker, label in SUPPORT_STYLES.values()
    ]
    legend = ax.legend(
        handles=task_handles + style_handles,
        loc="lower right",
        frameon=True,
        fontsize=8.5,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_alpha(1.0)


def plot_support_distribution(
    ax: plt.Axes, frames: dict[str, pd.DataFrame], summaries: dict[str, dict]
) -> None:
    # Support piles up hard at 1.0 with a thin tail near 0, so binned shares read
    # the distribution better than a near-flat cumulative curve.
    edges = [
        ("1.0", lambda s: s == 1.0),
        ("0.9-<1.0", lambda s: (s >= 0.9) & (s < 1.0)),
        ("0.75-<0.9", lambda s: (s >= 0.75) & (s < 0.9)),
        ("0.5-<0.75", lambda s: (s >= 0.5) & (s < 0.75)),
        ("<0.5", lambda s: s < 0.5),
    ]
    labels = [name for name, _ in edges] + ["abstained"]
    positions = np.arange(len(labels), dtype=float)
    width = 0.38

    for offset, task in zip((-0.5, 0.5), TASKS):
        values = frames[task]["support_best_hit"].dropna()
        n_total = summaries[task]["n_enzymes"]
        # Enzymes scored in no replicate are abstentions, not zero-support cases.
        n_abstained = n_total - len(values)
        shares = [100.0 * predicate(values).sum() / n_total for _, predicate in edges]
        shares.append(100.0 * n_abstained / n_total)

        bars = ax.bar(
            positions + offset * width,
            shares,
            width=width * 0.94,
            color=TASK_COLORS[task],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
            label=f"{TASK_LABELS[task]} (n={n_total})",
        )
        for bar, share in zip(bars, shares):
            ax.annotate(
                f"{share:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=MUTED_INK,
            )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Per-enzyme support (single best hit)")
    ax.set_ylabel("Enzymes (%)")
    ax.set_title("B  Per-prediction confidence", loc="left", fontsize=11, pad=8)

    legend = ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_alpha(1.0)


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.0)


def save_figure(fig: plt.Figure, output_path: Path, dpi: int) -> list[Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for path in (output_path, output_path.with_suffix(".svg")):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", format=path.suffix.lstrip("."))
        written.append(path)
    return written


def main() -> None:
    args = parse_args()
    summaries = load_summaries(args.bootstrap_dir)
    frames = load_enzyme_support(args.bootstrap_dir)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3))
    plot_support_vs_occupancy(axes[0], summaries)
    plot_support_distribution(axes[1], frames, summaries)
    for ax in axes:
        style_axes(ax)

    replicates = summaries["donor"]["n_replicates"]
    mask_fraction = summaries["donor"]["mask_fraction"]
    fig.text(
        0.5,
        -0.04,
        f"{replicates} resampling replicates, {mask_fraction:.0%} of characterized "
        "annotations masked per replicate.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED_INK,
    )

    fig.tight_layout()
    for path in save_figure(fig, args.output, args.dpi):
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
