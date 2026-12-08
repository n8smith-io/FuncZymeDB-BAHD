#!/usr/bin/env python3
"""Plot the kNN layer-depth and neighborhood-size sensitivity results.

Read the saved grid scan, compare depth profiles and neighborhood sizes, and
export the plotted values. This is a descriptive analysis rather than an
estimator selection procedure; the supplementary kNN renderer also uses its
data-loading helpers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

MODELS = [
    ("esmc_600m", "ESMC-600M (36 layers)", "data/ml/eval/knn_grid_esmc_600m.tsv", 35),
    ("esmc_6b", "ESMC-6B (80 layers)", "data/ml/eval/knn_grid_esmc_6b.tsv", 79),
]
# Every k in the screen up to the published protocol's 100.
KS = [1, 3, 5, 10, 15, 20, 30, 50, 75, 100]
K_MAX = 100
# Ramp span for the k colourbar, assigned dark-for-large: a bigger
# neighbourhood is a heavier line, which is the direction a reader assumes of a
# lightness ramp without being told. The top of plasma sits below 3:1 on white
# and the bottom reads as an axis rule, so both ends are pulled in; ten lines
# have to be separable from each other *and* from the panel furniture.
K_RAMP = (0.04, 0.75)
DONOR_YLIM = (0.60, 0.95)
# Line style is the level, heaviest for the level the paper leads with.
LEVEL_STYLE = {
    "class": ("Acceptor class", "-", 1.8),
    "superclass": ("Acceptor superclass", (0, (5, 2)), 1.4),
    "pathway": ("Acceptor pathway", (0, (4, 1.5, 1, 1.5)), 1.3),
    "donor": ("Donor-type", (0, (1, 1.8)), 1.2),
}
RESPONSE_LEVELS = ["class", "superclass", "pathway", "donor"]
ESMC_CLAIMED_DEPTH = 0.75
# k values that are claims rather than measurements: what our declared arm runs,
# and what the ESMC report runs.
K_NOTES = {5: "declared", 100: "ESMC report"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path,
                   default=REPO_ROOT / "results/figures/ml/04_results_deployment_and_close_homologs/knn_depth_k.pdf")
    p.add_argument("--dpi", type=int, default=400)
    return p.parse_args()


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / path, sep="\t")
    df = df[(df.metric == "cosine") & (df.scaling == "standard")]
    return df[df.k <= K_MAX]


def level_response(df: pd.DataFrame, level: str) -> pd.Series:
    """Mean macro AP against k, over that level's three best layers.

    Three layers rather than one because the screen's argmax layer is
    upward-biased; a k response read off a single cell inherits that bias.
    """
    sub = df[df.level == level]
    if sub.empty:
        return pd.Series(dtype=float)
    top = sub.groupby("layer").macro_aupr.mean().nlargest(3).index
    return sub[sub.layer.isin(top)].groupby("k").macro_aupr.mean()


def screen_optimum(frames: dict) -> int:
    """The k that costs the four levels least, pooled over models.

    Each level is scaled to its own best k before pooling, so the mean is a mean
    of relative losses and donor's much larger absolute AP does not decide it.
    """
    rel = []
    for df in frames.values():
        for level in RESPONSE_LEVELS:
            resp = level_response(df, level)
            if not resp.empty:
                rel.append(resp / resp.max())
    return int(pd.concat(rel, axis=1).mean(axis=1).idxmax())


def draw_donor(ax, df, k_colour, label: str) -> None:
    """Donor depth profile, one line per neighbourhood size."""
    n_last = df.layer.max()
    for k in KS:
        sub = (df[(df.level == "donor") & (df.k == k)]
               .groupby("layer").macro_aupr.mean().sort_index())
        if sub.empty:
            continue
        ax.plot(sub.index / n_last, sub.values, color=k_colour[k], lw=1.35,
                zorder=3, solid_capstyle="round")
        # Each k's own peak, from a three-layer rolling mean. Ten small marks
        # rather than one: where the optimum sits as k grows is the second thing
        # this panel is for, and it cannot be shown by marking a single curve.
        smooth = sub.rolling(3, center=True, min_periods=2).mean()
        pk = smooth.idxmax()
        ax.plot([pk / n_last], [sub.loc[pk]], marker="o", ms=3.6,
                color="white", markeredgecolor=k_colour[k], markeredgewidth=1.2,
                zorder=6)

    ax.axvline(ESMC_CLAIMED_DEPTH, color=P.UNCLASSIFIED_GREY, lw=0.9,
               ls=(0, (5, 3)), zorder=1)
    ax.set_ylim(*DONOR_YLIM)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xlabel("relative depth (layer / final layer)", fontsize=8.5)
    ax.set_title(f"{label}\ndonor type, one profile per k", fontsize=9)


def draw_response(bx, df, colour, label: str, best_k: int) -> None:
    """k response at the three best layers, each level scaled to its own best k.

    On the raw scale donor sits near 0.9 and the acceptor levels near 0.15, so
    the shape this panel is about -- where the optimum falls and what k=100
    costs -- is invisible. Scaling makes the vertical distance a percentage
    loss, which is the quantity the comparison to the published protocol turns
    on. x is categorical: see the module docstring.
    """
    pos = {k: i for i, k in enumerate(KS)}
    for level in RESPONSE_LEVELS:
        resp = level_response(df, level)
        if resp.empty:
            continue
        rel = resp / resp.max()
        name, style, lw = LEVEL_STYLE[level]
        bx.plot([pos[k] for k in rel.index], rel.values * 100, color=colour,
                lw=lw, ls=style, marker="o", ms=2.6, zorder=3,
                label=f"{name} — {resp.max():.3f} at k={resp.idxmax()}")
    bx.axhline(100, color=P.RULE, lw=0.9, zorder=1)

    for k, note in K_NOTES.items():
        bx.axvline(pos[k], color=P.UNCLASSIFIED_GREY, lw=1.0, ls=(0, (4, 3)),
                   zorder=1)
        # All three notes share the top band -- nothing reaches past 100 and the
        # legend needs the bottom -- so they label outward, away from the screen
        # optimum's rule between them: k=5 to its left, k=100 to its right.
        # The value is already on the tick under the rule, so the note carries
        # only what the tick cannot say.
        bx.annotate(note, xy=(pos[k], 107), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="top",
                    fontsize=7.0, color=P.MUTED_INK, zorder=6)
    bx.axvline(pos[best_k], color=P.INK, lw=1.1, zorder=2)
    bx.annotate(f"screen optimum  k = {best_k}", xy=(pos[best_k], 107),
                xytext=(4, 0), textcoords="offset points", ha="left", va="top",
                fontsize=7.0, color=P.INK, zorder=6)

    bx.set_title(f"{label}\nk response at its three best layers", fontsize=9)
    bx.set_xlabel("k (neighbourhood size; evenly spaced, not to scale)",
                  fontsize=8.5)
    bx.set_ylabel("% of that level's own best macro AP", fontsize=8.5)
    bx.set_xticks(range(len(KS)))
    bx.set_xticklabels([str(k) for k in KS])
    bx.set_xlim(-0.4, len(KS) - 0.6)
    bx.set_ylim(0, 108)
    # A legend, not end-of-line labels: four curves that all converge toward the
    # right edge cannot carry direct labels without colliding.
    bx.legend(frameon=False, fontsize=6.9, loc="lower center",
              bbox_to_anchor=(0.5, 0.03), ncol=1, handlelength=2.4,
              borderaxespad=0.0)


def main() -> None:
    args = parse_args()
    P.apply_print_rcparams()
    steps = P.plasma_middle_colors(3)
    # Lightness follows model size, so the encoding agrees with what the reader
    # already knows about the two series: 600M is the lighter model and gets the
    # lighter step. Same assignment in plot_layer_depth_profile.py -- the two
    # figures sit near each other and a swapped pair between them would be read
    # as a difference in the data.
    model_colours = {"esmc_600m": steps[2], "esmc_6b": steps[0]}

    frames = {}
    for key, _, path, _ in MODELS:
        if (REPO_ROOT / path).exists():
            frames[key] = load(path)
    if not frames:
        raise SystemExit("no knn grid TSV found; run code/ml/knn_grid_scan.py")
    models = [m for m in MODELS if m[0] in frames]
    best_k = screen_optimum(frames)

    ramp = P.plasma_colors(len(KS), lo=K_RAMP[0], hi=K_RAMP[1])[::-1]
    k_colour = dict(zip(KS, ramp))

    fig = plt.figure(figsize=(10.4, 7.6))
    # The narrow third column is the k colourbar; row 1 leaves it empty, which
    # costs 5% of the width and keeps the two panel columns aligned between
    # rows -- a colourbar stolen out of the row-0 axes would not.
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05],
                          wspace=0.26, hspace=0.42)

    donor_axes = []
    for i, (key, label, _, _) in enumerate(models[:2]):
        ax = fig.add_subplot(gs[0, i])
        draw_donor(ax, frames[key], k_colour, label)
        if i:
            ax.tick_params(labelleft=False)
            ax.set_ylabel("")
        else:
            ax.set_ylabel("macro AP", fontsize=8.5)
        donor_axes.append(ax)

    donor_axes[0].annotate("ESMC: ~3/4 depth", xy=(ESMC_CLAIMED_DEPTH, 0.02),
                           xycoords=("data", "axes fraction"), xytext=(-4, 0),
                           textcoords="offset points", ha="right", va="bottom",
                           fontsize=6.6, color=P.MUTED_INK, zorder=6)
    donor_axes[0].annotate("A", xy=(0, 1), xycoords="axes fraction",
                           xytext=(-40, 16), textcoords="offset points",
                           fontsize=12, fontweight="bold", color=P.INK)

    # Discrete colourbar over the categorical k index, so every sampled k gets
    # an equal band and a tick: the ramp encodes the *order* of k, and the
    # labels carry its value.
    cax = fig.add_subplot(gs[0, 2])
    norm = BoundaryNorm(np.arange(len(KS) + 1) - 0.5, len(KS))
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=ListedColormap(ramp)), cax=cax,
        ticks=range(len(KS)))
    cbar.ax.set_yticklabels([str(k) for k in KS], fontsize=6.8)
    cbar.ax.tick_params(length=0)
    cbar.outline.set_visible(False)
    cbar.set_label("k", fontsize=8.5)

    for i, (key, label, _, _) in enumerate(models[:2]):
        bx = fig.add_subplot(gs[1, i])
        draw_response(bx, frames[key], model_colours[key], label, best_k)
        if i:
            bx.set_ylabel("")
        bx.annotate("BC"[i], xy=(0, 1), xycoords="axes fraction",
                    xytext=(-40, 16), textcoords="offset points",
                    fontsize=12, fontweight="bold", color=P.INK)
        bx.grid(True, color="#ECECEC", lw=0.6)
        bx.set_axisbelow(True)
        bx.tick_params(labelsize=7.5)
        for side in ("top", "right"):
            bx.spines[side].set_visible(False)

    for a in donor_axes:
        a.grid(True, color="#ECECEC", lw=0.6, which="major")
        a.set_axisbelow(True)
        a.tick_params(labelsize=7.5)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)

    fig.suptitle(
        "Distance-weighted kNN, cosine on StandardScaler-ed embeddings, "
        "out-of-fold on 52 LOUGO@70 groups; the declared arms pin the final "
        "layer (relative depth 1.0).\nA layer or k read off these folds is a "
        "sensitivity result and is not selection-eligible.",
        fontsize=9.5, y=0.98)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".svg")):
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight",
                    format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
