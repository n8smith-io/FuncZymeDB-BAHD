#!/usr/bin/env python3
"""
Logistic-regression depth profile: one fixed layer per config, each trained on
the full model across all 52 LOUGO@70 folds.

This is the linear-probe half of a matched pair. It and
``plot_knn_depth_k.py`` sit at the same evaluation stage and read the same
folds, differing only in the classifier laid over the embedding: L2 logistic
regression at the declared C=0.1 here, distance-weighted kNN there, both on
StandardScaler-ed features. Neither is selection-eligible -- a layer, a C or a
k read off these folds is a sensitivity result under charter section 7. The
estimator is named in the suptitle of both figures for that reason: side by
side they are a statement about the *representation*, and that only holds if a
reader can see that the evaluation did not change underneath them.

This is the artifact that answers "which layer". The nested all-layer arm does
not: the harness tunes per (node, fold), so that arm selects a layer separately
for each of ~1,768 node-fold cells from an inner CV resting on as few as two
positives, and it measures a selection rule rather than a representation. Here
the layer is a property of the config, every point rests on all 52 folds and
every node, and the spread across layers is the result.

Reading. A flat profile means depth does not matter for this task, and the
pinned final layer is as good a choice as any. A structured profile with an
interior peak is positive evidence that the classifier uses learned
representational features rather than reproducing sequence similarity, which is
the reviewer question this sweep was built for -- see
`code/ml/layer_sweep.py` for the charter position on *selecting* from it.

Colour: two model families as identity steps from plasma (validated at
adjacent dE 40.0 protan / 43.1 normal on a light surface); the light step falls
below 3:1 on white, so both series carry direct labels.

    python code/viz/plot_layer_depth_profile.py \
        --sweep data/ml/eval/layer_sweep_esmc_600m.tsv \
        --sweep data/ml/eval/layer_sweep_esmc_6b.tsv \
        --output results/figures/ml/04_results_deployment_and_close_homologs/layer_depth_profile.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

# Lightness follows model size: 600M is the lighter model and takes the lighter
# step. Matched to plot_knn_depth_k.py, which draws the same two series.
MODEL_COLORS = {"esmc_600m": P.plasma_middle_colors(3)[2],
                "esmc_6b": P.plasma_middle_colors(3)[0]}
MODEL_LABELS = {"esmc_600m": "ESMC-600M (36 layers)",
                "esmc_6b": "ESMC-6B (80 layers)"}
PINNED = {"esmc_600m": 35, "esmc_6b": 79}
LEVELS = [("donor", "Donor type"), ("class", "Acceptor class"),
          ("superclass", "Acceptor superclass"), ("pathway", "Acceptor pathway")]
# Fixed y-limits, so no panel is scaled to its own observed spread. Donor is a
# two-class problem whose prevalence baseline sits near 0.53: on autoscale the
# profile fills the panel and a 0.02 wobble between adjacent layers reads as
# structure. Pinned to 0.5-1.0, the panel shows the profile against the whole
# distance from chance to perfect, which is the comparison a reader is actually
# making.
#
# The three acceptor levels share one scale, because the difference between them
# is the point: they are the same enzymes rolled up at three granularities, and
# per-panel autoscaling made the class profile look as strong as the pathway
# profile when it is roughly half as accurate. The top is set by the highest
# bootstrap upper bound across the acceptor levels (pathway, ~0.43) rather than
# by the highest mean, so no interval is clipped -- a ribbon that runs off the
# panel would overstate precision exactly where it is weakest. Lower the top to
# 0.25 here to zoom in on class/superclass, but note that this puts the whole
# pathway curve off-panel.
ACCEPTOR_YLIM = (0.0, 0.45)
LEVEL_YLIM = {"donor": (0.5, 1.0), "class": ACCEPTOR_YLIM,
              "superclass": ACCEPTOR_YLIM, "pathway": ACCEPTOR_YLIM}
LEVEL_YTICK = {"donor": 0.1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, action="append", default=[])
    parser.add_argument("--metric", default="macro_aupr")
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "results/figures/ml/04_results_deployment_and_close_homologs/layer_depth_profile.pdf")
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = args.sweep or [
        REPO_ROOT / "data/ml/eval/layer_sweep_esmc_600m.tsv",
        REPO_ROOT / "data/ml/eval/layer_sweep_esmc_6b.tsv",
    ]
    frames = [pd.read_csv(p, sep="\t") for p in paths if p.exists()]
    if not frames:
        raise SystemExit("no sweep TSVs found; run code/ml/layer_sweep.py first")
    df = pd.concat(frames, ignore_index=True)
    metric = args.metric
    df = df.dropna(subset=[metric])

    levels = [(k, t) for k, t in LEVELS if k in set(df["level"])]
    per_panel = 4.6 if len(levels) < 4 else 3.7
    fig, axes = plt.subplots(1, len(levels), figsize=(per_panel * len(levels), 3.9))
    axes = np.atleast_1d(axes)

    for idx, (ax, (level, title)) in enumerate(zip(axes, levels)):
        sub = df[df["level"] == level]
        for model in sorted(set(sub["model"])):
            arm = sub[sub["model"] == model].sort_values("layer")
            if arm.empty:
                continue
            colour = MODEL_COLORS.get(model, P.NEUTRAL_GREY)
            # Relative depth, because the two models differ in layer count and a
            # shared absolute x-axis would compress the 600M profile into the
            # left third of the panel.
            x = arm["layer"] / arm["layer"].max()
            lo, hi = f"{metric}_lower", f"{metric}_upper"
            if lo in arm and arm[lo].notna().any():
                ax.fill_between(x, arm[lo], arm[hi], color=colour, alpha=0.18,
                                linewidth=0, zorder=2)
            ax.plot(x, arm[metric], color=colour, lw=2.0, zorder=3,
                    label=MODEL_LABELS.get(model, model))

            peak = arm.loc[arm[metric].idxmax()]
            ax.plot([peak["layer"] / arm["layer"].max()], [peak[metric]],
                    marker="o", markersize=7, color=colour,
                    markeredgecolor="white", markeredgewidth=1.1, zorder=5)
            ax.annotate(f"L{int(peak['layer'])}",
                        xy=(peak["layer"] / arm["layer"].max(), peak[metric]),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.5, color=colour, zorder=6)

            pin = arm[arm["layer"] == PINNED.get(model, -1)]
            if not pin.empty:
                ax.plot([pin["layer"].iloc[0] / arm["layer"].max()],
                        [pin[metric].iloc[0]], marker="D", markersize=5.5,
                        color="white", markeredgecolor=colour,
                        markeredgewidth=1.6, zorder=5)

        base = sub[f"{metric}_baseline"].dropna()
        if len(base):
            ax.axhline(float(base.iloc[0]), color=P.UNCLASSIFIED_GREY, lw=1.0,
                       ls=(0, (3, 2)), zorder=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("relative depth (layer / final layer)", fontsize=8.5)
        # Label the axis only where the scale changes, so the run of acceptor
        # panels reads as one shared axis rather than three separate ones.
        first_of_scale = (idx == 0
                          or LEVEL_YLIM.get(level) != LEVEL_YLIM.get(levels[idx - 1][0]))
        if first_of_scale:
            ax.set_ylabel("macro AUPR" if metric == "macro_aupr" else metric,
                          fontsize=8.5)
        ax.set_xlim(-0.02, 1.02)
        if level in LEVEL_YLIM:
            ax.set_ylim(*LEVEL_YLIM[level])
        ax.xaxis.set_major_locator(MultipleLocator(0.25))
        ax.yaxis.set_major_locator(MultipleLocator(LEVEL_YTICK.get(level, 0.05)))
        ax.grid(True, color="#ECECEC", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="D", linestyle="none",
                              markersize=5.5, color="white",
                              markeredgecolor=P.UNCLASSIFIED_GREY,
                              markeredgewidth=1.6, label="pinned final layer"))
    handles.append(plt.Line2D([], [], color=P.UNCLASSIFIED_GREY, lw=1.0,
                              ls=(0, (3, 2)), label="prevalence baseline"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "L2 logistic regression (C=0.1, lbfgs) on StandardScaler-ed embeddings, "
        "one fixed layer per config, out-of-fold on 52 LOUGO@70 groups; the "
        "declared arms pin the final layer (relative depth 1.0).\nA layer read "
        "off these folds is a sensitivity result and is not selection-eligible. "
        "Shaded: 95% group-bootstrap interval.",
        fontsize=9.5, y=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".svg")):
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight",
                    format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
