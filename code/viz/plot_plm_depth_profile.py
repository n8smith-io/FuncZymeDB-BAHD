#!/usr/bin/env python3
"""
Plot the PLM transformer-layer depth profile from the nested layer sweep.

Answers R2/R3 major comment #1: if FuncPred-AI were doing little more than
similarity-based transfer, the transformer layer the embedding is taken from
would be largely irrelevant. A structured depth profile -- and a peak at
intermediate rather than final layers -- is positive evidence that the
classifier exploits learned representational features. The same figure carries
the ESMC-6B vs. ESMC-600M comparison, since both arms run the identical
group-aware harness.

Models differ in depth (ESMC-600M has 36 layers, ESMC-6B has 80), so the shared
x-axis is relative depth and the absolute layer index is annotated at each peak.

The annotated peak is descriptive. Layer selection for the reported models
happens on inner cross-validation folds only; nothing here selects on held-out
data.

Example:
    python code/viz/plot_plm_depth_profile.py \
        --sweep data/ml/results/sweeps/esmc_600m_depth.tsv \
        --sweep data/ml/results/sweeps/esmc_6b_depth.tsv \
        --output results/figures/ml/04_results_deployment_and_close_homologs/plm_depth_profile.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]

# Hue encodes the model. Validated as a categorical pair on a light surface
# (CVD dE 23.1 protan, normal-vision dE 32.5).
PLM_COLORS = {"esmc_600m": "#1668b0", "esmc_6b": "#d95f02"}
PLM_LABELS = {"esmc_600m": "ESMC-600M", "esmc_6b": "ESMC-6B"}
PLM_ORDER = ["esmc_600m", "esmc_6b"]

TASKS = ["donor", "acceptor"]
TASK_TITLES = {"donor": "Acyl donor type", "acceptor": "Acceptor class"}

GRID_COLOR = "#BDBDBD"
MUTED_INK = "#4d4d4d"
BASELINE_INK = "#8c8c8c"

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
        "--sweep",
        dest="sweeps",
        action="append",
        type=Path,
        help="Sweep TSV written by code/ml/run.py sweep. Repeat for each model. "
        "Missing files are skipped, so a pending arm can be listed ahead of time.",
    )
    parser.add_argument(
        "--metric",
        default="macro_aupr",
        help="Metric column to profile: macro_aupr (default), micro_aupr, "
        "macro_mcc, micro_mcc, or a per-level column such as "
        "macro_aupr_superclass.",
    )
    parser.add_argument(
        "--output",
        default="results/figures/ml/04_results_deployment_and_close_homologs/plm_depth_profile.pdf",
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


def load_sweeps(paths: list[Path], metric: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            print(f"skipping absent sweep: {path}")
            continue
        df = pd.read_csv(path, sep="\t")
        if metric not in df.columns:
            raise KeyError(f"{path} has no column {metric!r}")
        df["source"] = str(path)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No sweep TSVs found among the requested paths")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=[metric]).copy()
    combined["layer"] = combined["layer"].astype(int)
    # Relative depth puts models of different layer counts on one axis.
    max_layer = combined.groupby("plm")["layer"].transform("max")
    combined["relative_depth"] = combined["layer"] / max_layer
    return combined


def plot_task(ax: plt.Axes, df: pd.DataFrame, task: str, metric: str, panel: str) -> None:
    subset = df.loc[df["task"] == task]
    if subset.empty:
        ax.set_visible(False)
        return

    plms = [p for p in PLM_ORDER if p in set(subset["plm"])]
    plms += [p for p in sorted(set(subset["plm"])) if p not in PLM_ORDER]

    for idx, plm in enumerate(plms):
        arm = subset.loc[subset["plm"] == plm].sort_values("layer")
        color = PLM_COLORS.get(plm, MUTED_INK)
        ax.plot(
            arm["relative_depth"],
            arm[metric],
            linewidth=2.0,
            color=color,
            zorder=3,
            label=f"{PLM_LABELS.get(plm, plm)} ({arm['layer'].max() + 1} layers)",
        )

        peak = arm.loc[arm[metric].idxmax()]
        ax.plot(
            peak["relative_depth"],
            peak[metric],
            marker="o",
            markersize=8,
            color=color,
            markeredgecolor="white",
            markeredgewidth=1.6,
            linestyle="none",
            zorder=4,
        )
        # Peaks from different models often land close together, so callouts are
        # stacked by model index rather than left to overlap. Peaks near either
        # end also need the label pulled inward or it runs off the axes.
        peak_x = float(peak["relative_depth"])
        if peak_x > 0.85:
            ha, x_offset = "right", 4.0
        elif peak_x < 0.15:
            ha, x_offset = "left", -4.0
        else:
            ha, x_offset = "center", 0.0
        ax.annotate(
            f"layer {int(peak['layer'])}  {peak[metric]:.3f}",
            xy=(peak_x, peak[metric]),
            xytext=(x_offset, 11 + 15 * idx),
            textcoords="offset points",
            ha=ha,
            va="bottom",
            fontsize=8,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.6},
        )

    # The number the metric has to beat to mean anything. For AUPR that is class
    # prevalence; for MCC it is 0 at every prevalence, which is the whole reason
    # MCC is carried alongside.
    baseline: float | None = None
    if "mcc" in metric:
        baseline = 0.0
        baseline_label = "no-skill MCC (0.000)"
        ax.axhline(baseline, color=BASELINE_INK, linestyle=":", linewidth=1.6, zorder=2)
        ax.annotate(
            baseline_label,
            xy=(0.01, baseline),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=8,
            color=BASELINE_INK,
        )
    else:
        baseline_col = f"{metric}_baseline"
        is_fallback = baseline_col not in subset.columns
        if is_fallback:
            baseline_col = "macro_aupr_baseline"
        if baseline_col in subset.columns and subset[baseline_col].notna().any():
            baseline = float(subset[baseline_col].dropna().median())
            ax.axhline(
                baseline, color=BASELINE_INK, linestyle=":", linewidth=1.6, zorder=2
            )
            # A derived column with no baseline of its own borrows macro AUPR's
            # -- say so rather than implying a matched baseline.
            baseline_note = " for macro AUPR" if is_fallback else ""
            ax.annotate(
                f"class-prevalence baseline{baseline_note} ({baseline:.3f})",
                xy=(0.01, baseline),
                xytext=(0, 4),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=8,
                color=BASELINE_INK,
            )

    n_nodes = int(subset["n_nodes"].max())
    ax.set_title(
        f"{panel}  {TASK_TITLES.get(task, task)} ({n_nodes} labels)",
        loc="left",
        fontsize=11,
        pad=8,
    )
    ax.set_xlabel("Relative transformer depth (embedding layer / final layer)")
    ax.set_ylabel(
        metric.replace("_", " ")
        .replace("macro aupr", "Macro AUPR")
        .replace("micro aupr", "Micro AUPR")
        .replace("macro mcc", "Macro MCC @0.5")
        .replace("micro mcc", "Micro MCC @0.5")
    )
    ax.set_xlim(0.0, 1.0)

    # Headroom for the peak callout, floor low enough to keep the baseline visible.
    top = float(subset[metric].max())
    floor = float(subset[metric].min())
    if baseline is not None:
        floor = min(floor, baseline)
    span = max(top - floor, 1e-6)
    ax.set_ylim(floor - 0.10 * span, top + (0.18 + 0.10 * (len(plms) - 1)) * span)

    legend = ax.legend(loc="lower right", frameon=True, fontsize=8.5)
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
    sweeps = args.sweeps or [
        Path("data/ml/results/sweeps/esmc_600m_depth.tsv"),
        Path("data/ml/results/sweeps/esmc_6b_depth.tsv"),
    ]
    df = load_sweeps(sweeps, args.metric)

    tasks = [t for t in TASKS if t in set(df["task"])]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4.3))
    axes = np.atleast_1d(axes)
    for ax, task, panel in zip(axes, tasks, "ABCDEF"):
        plot_task(ax, df, task, args.metric, panel)
        style_axes(ax)

    fig.tight_layout()
    for path in save_figure(fig, args.output, args.dpi):
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
