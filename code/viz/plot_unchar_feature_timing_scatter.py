#!/usr/bin/env python3
"""
Plot per-sequence feature generation time versus sequence length for uncharacterized BAHD runs.

This script compares:
    - ESM3:FL-SE   = esm3_struc_embed + esm3_func_logit_struc_step10
    - ESMC:SeqEmbed = esmc_seq_embed

Example:
    python code/viz/plot_unchar_feature_timing_scatter.py \
        --timing-tsv data/ml/prediction/unchar_BAHD_feature_timing.tsv \
        --output results/figures/ml/06_results_webtool_and_proteomes/unchar_BAHD_feature_timing_scatter.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator


FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
TARGET_MODES = ["esmc_seq_embed", "esm3_struc_embed", "esm3_func_logit", "esm3_concat"]
MODE_LABELS = {
    "esmc_seq_embed": "ESMC:SeqEmbed",
    "esm3_concat": "ESM3:FL-SE",
}

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timing-tsv",
        default="data/ml/prediction/unchar_BAHD_feature_timing.tsv",
        type=Path,
        help="Per-feature timing TSV produced by 01_generate_features.py.",
    )
    parser.add_argument(
        "--output",
        default="results/figures/ml/06_results_webtool_and_proteomes/unchar_BAHD_feature_timing_scatter.pdf",
        type=Path,
        help="Output PDF path.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Raster DPI used for the saved figure.",
    )
    return parser.parse_args()


def _plasma_middle_colors() -> list[str]:
    cmap = plt.colormaps["plasma"]
    rgba = [cmap(x) for x in np.linspace(0.0, 1.0, 6)]
    return [
        "#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        for c in rgba
    ][1:-1]


def _mode_color_map(modes: list[str]) -> dict[str, str]:
    # Mirror code/ml/aggregate_summary.py so model colors stay aligned across figures.
    palette = list(reversed(_plasma_middle_colors()))
    base_map = {mode: palette[i % len(palette)] for i, mode in enumerate(TARGET_MODES)}
    unseen_modes = [mode for mode in modes if mode not in base_map]
    for i, mode in enumerate(unseen_modes):
        base_map[mode] = palette[(len(TARGET_MODES) + i) % len(palette)]
    return {mode: base_map[mode] for mode in modes}


def load_plot_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")

    esmc = df.loc[
        (df["variant"] == "esmc_seq_embed")
        & (df["status"] == "generated")
        & df["sequence_length"].notna()
        & df["total_seconds"].notna(),
        ["fasta_id", "sequence_length", "total_seconds"],
    ].copy()
    esmc["mode"] = "esmc_seq_embed"
    esmc["plot_seconds"] = pd.to_numeric(esmc["total_seconds"], errors="coerce")

    struc = df.loc[
        df["variant"] == "esm3_struc_embed",
        ["fasta_id", "sequence_length", "status", "total_seconds"],
    ].rename(columns={"status": "struc_status", "total_seconds": "struc_seconds"})
    func = df.loc[
        df["variant"] == "esm3_func_logit_struc_step10",
        ["fasta_id", "sequence_length", "status", "total_seconds"],
    ].rename(columns={"status": "func_status", "total_seconds": "func_seconds"})

    esm3 = struc.merge(func, on=["fasta_id", "sequence_length"], how="inner")
    esm3 = esm3.loc[
        (esm3["struc_status"] == "generated")
        & (esm3["func_status"] == "generated")
        & esm3["struc_seconds"].notna()
        & esm3["func_seconds"].notna()
    ].copy()
    esm3["mode"] = "esm3_concat"
    esm3["plot_seconds"] = (
        pd.to_numeric(esm3["struc_seconds"], errors="coerce")
        + pd.to_numeric(esm3["func_seconds"], errors="coerce")
    )
    esm3 = esm3[["fasta_id", "sequence_length", "mode", "plot_seconds"]]

    esmc = esmc[["fasta_id", "sequence_length", "mode", "plot_seconds"]]

    # Restrict comparison to the shared sequences where both models have timings.
    shared_ids = set(esm3["fasta_id"]).intersection(set(esmc["fasta_id"]))
    esm3 = esm3.loc[esm3["fasta_id"].isin(shared_ids)].copy()
    esmc = esmc.loc[esmc["fasta_id"].isin(shared_ids)].copy()

    plot_df = pd.concat([esm3, esmc], ignore_index=True)
    plot_df["sequence_length"] = pd.to_numeric(plot_df["sequence_length"], errors="coerce")
    plot_df["plot_seconds"] = pd.to_numeric(plot_df["plot_seconds"], errors="coerce")
    plot_df = plot_df.dropna(subset=["sequence_length", "plot_seconds"]).copy()
    plot_df["sequence_length"] = plot_df["sequence_length"].astype(int)
    plot_df = plot_df.loc[plot_df["sequence_length"] <= 600].copy()
    return plot_df


def plot_timing_scatter(df: pd.DataFrame, output_path: Path, dpi: int) -> None:
    mode_order = ["esm3_concat", "esmc_seq_embed"]
    mode_colors = _mode_color_map(mode_order)
    mean_seq_length = float(df["sequence_length"].mean())

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fit_text_lines: list[tuple[str, str]] = []
    mean_eval_annotations: list[tuple[str, float, str]] = []
    for mode in mode_order:
        subset = df.loc[df["mode"] == mode].sort_values("sequence_length")
        if subset.empty:
            continue
        ax.scatter(
            subset["sequence_length"],
            subset["plot_seconds"],
            s=28,
            alpha=0.5,
            color=mode_colors[mode],
            edgecolors="none",
            linewidths=0.0,
            label=f"{MODE_LABELS[mode]} (n={len(subset)})",
        )
        if len(subset) >= 2:
            x_vals = subset["sequence_length"].to_numpy(dtype=float)
            y_vals = subset["plot_seconds"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            y_hat = slope * x_vals + intercept
            ss_res = float(np.sum((y_vals - y_hat) ** 2))
            ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
            r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
            fit_x = np.array([100.0, 600.0], dtype=float)
            fit_y = slope * fit_x + intercept
            ax.plot(
                fit_x,
                fit_y,
                linestyle="--",
                linewidth=2.0,
                color=mode_colors[mode],
                alpha=0.95,
            )
            mean_eval_y = slope * mean_seq_length + intercept
            fit_text_lines.append(
                (mode, f"{MODE_LABELS[mode]}: y = {slope:.3f}x + {intercept:.2f}; R^2 = {r_squared:.3f}")
            )
            mean_eval_annotations.append(
                (mode, mean_eval_y, f"{MODE_LABELS[mode]} @ {mean_seq_length:.0f} aa: {mean_eval_y:.1f} s")
            )

    ax.set_xlabel("Sequence Length (aa)")
    ax.set_ylabel("Total Seconds")
    ax.set_ylim(0, 300)
    ax.set_xlim(100, 600)
    ax.set_xticks(np.arange(100, 601, 100))
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.grid(True, which="major", color="#BDBDBD", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.axvline(mean_seq_length, color="#bdbdbd", linestyle="--", linewidth=1.5, zorder=1)

    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.0)

    legend = ax.legend(loc="upper left", frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_alpha(1.0)

    if fit_text_lines:
        y_pos = 0.97
        for mode, text in fit_text_lines:
            ax.text(
                0.98,
                y_pos,
                text,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                color=mode_colors[mode],
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5},
            )
            y_pos -= 0.055

    for mode, mean_eval_y, text in mean_eval_annotations:
        if mode == "esm3_concat":
            y_offset = -14.0
            va = "top"
        else:
            y_offset = 14.0
            va = "bottom"
        ax.annotate(
            text,
            xy=(mean_seq_length, mean_eval_y),
            xytext=(mean_seq_length + 12.0, mean_eval_y + y_offset),
            textcoords="data",
            ha="left",
            va=va,
            fontsize=9.5,
            color=mode_colors[mode],
            arrowprops={"arrowstyle": "-", "color": mode_colors[mode], "lw": 1.0},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.2},
        )

    ax.annotate(
        f"mean sequence length = {mean_seq_length:.0f}",
        xy=(mean_seq_length, ax.get_ylim()[1]),
        xytext=(mean_seq_length + 10.0, ax.get_ylim()[1] - 18.0),
        textcoords="data",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#4d4d4d",
        arrowprops={"arrowstyle": "-", "color": "#bdbdbd", "lw": 1.0},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.2},
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", format=output_path.suffix.lstrip("."))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    plot_df = load_plot_df(args.timing_tsv)
    if plot_df.empty:
        raise ValueError(f"No plottable timing rows found in {args.timing_tsv}")
    plot_timing_scatter(plot_df, args.output, args.dpi)


if __name__ == "__main__":
    main()
