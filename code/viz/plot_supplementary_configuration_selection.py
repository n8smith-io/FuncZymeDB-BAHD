#!/usr/bin/env python3
"""Plot fixed ESMC-600M union-group CV using the shared manuscript bootstrap.

python code/viz/plot_supplementary_configuration_selection.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import manuscript_style as MS
import palette as P

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/ml"))
from manuscript_bootstrap import N_BOOT, draw_path
from summary_figure_stats import REFERENCE, RES

DATA = ROOT / "data/ml/eval/late_layer_bootstrap_current"
FIGURE_NUMBER = 9
DISPLAY_ENDPOINTS = (("donor", "Donor-type"), ("superclass", "Acceptor superclass"))
COLORS = dict(zip((0.01, 0.1, 1.0), P.plasma_middle_colors(3)))
STYLES = {0.01: ":", 0.1: "-", 1.0: "--"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=MS.OUT / f"supplementary_figure{FIGURE_NUMBER}.pdf")
    args = parser.parse_args()
    manifest_path = args.data_dir / "manifest.json"
    metadata = json.loads(manifest_path.read_text())
    df = pd.read_csv(args.data_dir / "values.tsv", sep="\t")
    expected = {(endpoint, layer, c) for endpoint, _ in DISPLAY_ENDPOINTS
                for layer in range(31, 36) for c in STYLES}
    if len(df) != len(expected) or set(zip(df.endpoint, df.layer, df.C)) != expected:
        raise ValueError("Incomplete or duplicated fixed-configuration grid")
    if (metadata["n_boot"] != N_BOOT or metadata["evaluation"] != "LOUGO@70"
            or ROOT / metadata["reference_run"] != RES / REFERENCE
            or metadata["source_sha256"].get(str(draw_path().relative_to(ROOT)))
            != hashlib.sha256(draw_path().read_bytes()).hexdigest()):
        raise ValueError("Run code/ml/late_layer_bootstrap.py for the current benchmark and draw matrix")
    if not np.isfinite(df[["macro_aupr", "lower", "upper"]].to_numpy()).all():
        raise ValueError("Missing estimates or confidence limits")
    sources = [manifest_path, args.data_dir / "values.tsv", args.data_dir / "paired_comparisons.tsv",
               args.data_dir / "validation.tsv", args.data_dir / "bootstrap_draws.tsv.gz",
               Path(__file__), ROOT / "code/viz/manuscript_style.py", ROOT / "code/viz/palette.py"]
    MS.configure()
    fig = plt.figure(figsize=MS.PAGE)
    for panel, (endpoint, title) in enumerate(DISPLAY_ENDPOINTS):
        x, y = .10 + panel * .46, .65
        fig.text(x - .065, .95, "AB"[panel], fontweight="bold", fontstyle="italic", gid=f"panel-{panel}")
        ax = fig.add_axes([x, y, .34, .28])
        endpoint_df = df[df.endpoint == endpoint]
        table = endpoint_df.pivot(index="layer", columns="C", values="macro_aupr").sort_index()
        values = table.to_numpy()
        vmin, vmax = endpoint_df.macro_aupr.min(), endpoint_df.macro_aupr.max()
        im = ax.imshow(values, cmap=P.plasma_cmap().reversed(), vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(3), ["0.01", "0.1", "1"])
        ax.set_yticks(range(5), table.index)
        ax.set_xlabel("C", labelpad=1)
        ax.set_ylabel("Layer")
        for i in range(5):
            for j in range(3):
                val = values[i, j]
                color = "white" if im.norm(val) > .45 else "#111111"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color)
        i = list(table.index).index(33)
        j = list(table.columns).index(.1)
        for edge, width in (("white", 3.5), ("#111111", 1.5)):
            ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, fill=False,
                                   edgecolor=edge, linewidth=width))
        cax = fig.add_axes([x + .20, y - .048, .14, .009])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks([vmin, vmax], labels=[f"{vmin:.3f}", f"{vmax:.3f}"])

    for col, (endpoint, title) in enumerate(DISPLAY_ENDPOINTS):
        ax = fig.add_axes([.10 + col * .46, .29, .34, .23])
        fig.text(.035 + col * .46, .54, "CD"[col], fontweight="bold", fontstyle="italic", gid=f"panel-{col+2}")
        for c, style in STYLES.items():
            sub = df[(df.endpoint == endpoint) & np.isclose(df.C, c)].sort_values("layer")
            ax.fill_between(sub.layer, sub.lower, sub.upper, color=COLORS[c], alpha=.12, linewidth=0)
            ax.plot(sub.layer, sub.macro_aupr, color=COLORS[c],
                    ls=style, marker="o", ms=3, lw=1.2)
        highlight = df[(df.endpoint == endpoint) & (df.layer == 33) & np.isclose(df.C, .1)].iloc[0]
        ax.scatter(33, highlight.macro_aupr, marker="*",
                   s=130, color="#111111", edgecolor="white", linewidth=.7, zorder=5)
        ax.set_xticks([31, 32, 33, 34, 35])
        ax.set_xlabel("ESMC-600M layer")
        ax.set_ylabel("Macro AP")
        MS.style_axes(ax, "y")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[c], ls=s, label=f"C = {c:g}") for c, s in STYLES.items()]
    handles += [Line2D([], [], marker="*", color="#111111", ls="none", ms=8, label="Deployment configuration")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.51, .21), ncol=4,
               frameon=False, handlelength=1.6, columnspacing=1.5)

    body = (
        "(A, B) Donor-type and acceptor-superclass prediction performance using ESMC-600M embeddings "
        "from layers 31–35 and L2-regularized logistic regression with C = 0.01, 0.1, or 1 "
        "(smaller C indicates stronger regularization). Each enzyme was predicted by a model trained "
        "without its union group, defined by orthogroup membership and sequence clusters at 70% identity. "
        "Macro average precision (AP) was calculated from pooled held-out "
        f"predictions for {metadata['n_enzymes']} enzymes across two donor types or 21 acceptor superclasses. "
        "Heatmap values are rounded to three decimals; darker colors indicate higher performance, "
        "with a separate scale for each endpoint. (C, D) The same estimates across embedding layers, "
        "with colors and line styles denoting C. Shading indicates 95% percentile confidence intervals "
        f"from {metadata['n_boot']:,} bootstrap samples of the {metadata['n_groups']} union groups; "
        "the same sampled groups were used for "
        "every configuration. Outlined cells and stars identify the model used to score uncharacterized BAHDs "
        "(layer 33, C = 0.1)."
    )
    caption = MS.caption(fig, f"S{FIGURE_NUMBER}",
                         "Effect of embedding layer and regularization on donor-type and acceptor-superclass prediction",
                         body, top=1.65)
    metadata.update(displayed_model="ESMC-600M", displayed_n_configurations=15, colormap="plasma_r",
                    displayed_endpoints=[e for e, _ in DISPLAY_ENDPOINTS])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    for filename, suffix in (("values.tsv", "_values.tsv"), ("paired_comparisons.tsv", "_paired_comparisons.tsv"),
                             ("validation.tsv", "_validation.tsv"), ("bootstrap_draws.tsv.gz", "_bootstrap_draws.tsv.gz")):
        shutil.copyfile(args.data_dir / filename, args.output.with_name(args.output.stem + suffix))
    comparisons = pd.read_csv(args.data_dir / "paired_comparisons.tsv", sep="\t")
    comparisons[(comparisons.layer_a == 33) & (comparisons.layer_b == 35)
                & np.isclose(comparisons.C_a, comparisons.C_b)].to_csv(
        args.output.with_name(args.output.stem + "_layer33_vs35.tsv"), sep="\t", index=False)
    # Remove the obsolete figure sidecar from the previous selection-score rendering.
    args.output.with_name(args.output.stem + "_outer_selections.tsv").unlink(missing_ok=True)
    MS.save(fig, args.output, metadata, caption, sources=sources)


if __name__ == "__main__":
    main()
