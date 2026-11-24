#!/usr/bin/env python3
"""Compose manuscript Figure 5 from persisted measurements, on US Letter.

Run from the repository root:
conda run -n fz python code/viz/plot_main_figure5.py

Requires installed Arial regular and bold italic fonts, or --font-dir pointing
to Microsoft's Arial TTF files. The PDF embeds the fonts; SVG retains text.
No models, folds, or calibrators are refitted. LOOCV intervals are aggregated
from saved predictions with the existing group-bootstrap implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr, theilslopes

import palette as P
import manuscript_style as MS

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded"
DEPLOY = ROOT / "results/figures/ml/04_results_deployment_and_close_homologs"
EVAL = ROOT / "data/ml/eval"
FONT_SIZE = MS.FONT_SIZE
PURPLE, PINK, ORANGE = P.plasma_middle_colors(3)
YELLOW = P.plasma_colors(1, lo=0.90, hi=0.90)[0]
HEATMAP_RECT = (4.85, 0.40, 2.70, 2.65)
DEPTH_DIR = EVAL / "late_layer_bootstrap_current"
DEPTH_VALUES = DEPTH_DIR / "depth_profile.tsv"
DEPTH_MANIFEST = DEPTH_DIR / "manifest.json"
sys.path.insert(0, str(ROOT / "code/ml"))
from figure5_endpoint_stats import METHOD_KEYS, METHOD_LABELS, REGIMES
from manuscript_bootstrap import N_BOOT
from summary_figure_stats import REFERENCE, RES, SEQUENCE_NN_CAPTION


def configure_fonts(font_dir):
    return MS.configure(font_dir)


def axes(fig, x, y, width, height):
    return fig.add_axes([x / 8.5, y / 11, width / 8.5, height / 11])


def letter(fig, label, x, y):
    fig.text(x / 8.5, y / 11, label, fontsize=16, fontweight="bold",
             fontstyle="italic", ha="left", va="top", gid=f"panel-{label}")


def union_example(fig, stats):
    ax = axes(fig, 0.35, 7.99, 1.38, 2.59)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1, 12), 98, 80, boxstyle="round,pad=0,rounding_size=5",
                               fill=False, edgecolor=P.INK, lw=0.9, ls=(0, (4, 3))))
    groups = sorted({m["orthogroup"] for m in stats["example"]["members"]})
    positions = {}
    for group, color, (bottom, top), node_xs in zip(
        groups, (PURPLE, ORANGE), ((51, 88), (16, 46)),
        ((14, 24, 34), (29, 19)),
    ):
        ax.add_patch(FancyBboxPatch((8, bottom), 84, top - bottom,
                                   boxstyle="round,pad=0,rounding_size=4",
                                   facecolor=matplotlib.colors.to_rgba(color, .10),
                                   edgecolor=color, lw=.9))
        group_number = int(group.removeprefix("OG"))
        ax.text(86, top - 6, f"OG {group_number}", ha="right", va="center", fontweight="bold")
        members = sorted(m["enzyme_id"] for m in stats["example"]["members"]
                         if m["orthogroup"] == group)
        for row, (name, x) in enumerate(zip(members, node_xs, strict=True)):
            y = top - 12 - 10 * row
            positions[name] = (x, y)
            species, bat, _ = name.split("_", 2)
            ax.plot(x, y, "o", ms=5.5, color=color, mec="white", mew=0.7, zorder=4)
            ax.text(x + 9, y, f"{species[:2]}{bat}", ha="left", va="center")
    seen = set()
    cross, within = [], []
    og_of = {m["enzyme_id"]: m["orthogroup"] for m in stats["example"]["members"]}
    for row in stats["example"]["pairs"]:
        a, b = row["query"], row["target"]
        key = frozenset((a, b))
        if a == b or key in seen or row["fident"] < stats["min_seq_id"]:
            continue
        seen.add(key)
        crossing = og_of[a] != og_of[b]
        (cross if crossing else within).append(row["fident"])
        start, end = positions[a], positions[b]
        midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        width = 1.1 if crossing else 0.65
        if midpoint in positions.values():
            # Route the direct edge around the marker between its endpoints.
            bend = -0.27 if start[1] > end[1] else 0.27
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-", connectionstyle=f"arc3,rad={bend}",
                                         shrinkA=0, shrinkB=0, color=PINK, lw=width, zorder=2))
        else:
            ax.plot([start[0], end[0]], [start[1], end[1]], color=PINK, lw=width, zorder=2)
    ax.text(50, 98, "Union Groups (UGs)", ha="center", va="center", fontweight="bold")
    ax.legend(handles=[Line2D([], [], color=PINK, lw=1.1, label="≥ 70% identity")],
              loc="lower center", bbox_to_anchor=(0.5, -0.015), frameon=False,
              handlelength=1.8)
    return {"cross_pairs": len(cross), "cross_identity_range": [min(cross), max(cross)],
            "within_identity_range": [min(within), max(within)]}


def retrieval(fig, payload, metric, x):
    ax = axes(fig, x, 8.78, 1.40 if metric == "lddt" else 1.45, 1.65)
    vals = {k: np.asarray(v) for k, v in payload[metric].items()}
    if metric == "identity":
        # Cache stores retrieval distance; display identity itself, low to high.
        vals = {k: 1.0 - v for k, v in vals.items()}
    deploy = vals["deploy"]
    regime = np.asarray(payload["deployment_regime"][metric])
    bins = (np.arange(0, np.ceil(max(np.max(v) for v in vals.values()) / 5) * 5 + 1, 5)
            if metric == "euclidean" else np.arange(41) * 0.025)
    line_bins = np.arange(bins[0], bins[-1] + 1, 2.5) if metric == "euclidean" else bins
    pieces = [deploy[regime == name] for name in ("shares_og", "no_char_og")]
    # Match source histograms: deployment weights sum to one over ALIGNABLE
    # sequences for identity. Missing alignment counts are explicitly reported.
    ax.hist(pieces, bins=bins, stacked=True,
            weights=[np.ones(len(v)) / len(deploy) for v in pieces],
            color=[ORANGE, P.NEUTRAL_GREY], ec="white", lw=0.25)
    for name, color in (("random", PINK), ("lougo", PURPLE)):
        ax.hist(vals[name], bins=line_bins, weights=np.ones(len(vals[name])) / len(vals[name]),
                histtype="step", color=color, lw=1.15, zorder=4)
    names = ("shares_og", "no_char_og", "random", "lougo")
    medians = [float(np.median(v)) for v in (*pieces, vals["random"], vals["lougo"])]
    transform = ax.get_xaxis_transform()
    bracket_y = 1.14
    ax.plot([min(medians), max(medians)], [bracket_y] * 2, transform=transform,
            color=P.INK, lw=.7, clip_on=False)
    ax.text((min(medians) + max(medians)) / 2, bracket_y + .02, "Median value",
            transform=transform, ha="center", va="bottom")
    offsets = [0, 0, 0, .075] if metric == "euclidean" else [0] * 4
    for median, color, offset in zip(medians, (ORANGE, P.NEUTRAL_GREY, PINK, PURPLE), offsets):
        y = 1 + offset
        ax.plot([median, median], [y, bracket_y], transform=transform, color=P.INK,
                lw=.7, clip_on=False, zorder=5)
        ax.plot(median, y, "o", transform=transform, ms=6.5, color=color,
                mec="white", mew=.65, clip_on=False, zorder=6)
    ax.set_xlim((0.4, 1.0) if metric == "lddt" else (0, 1))
    ax.set_ylim(0, 0.33 if metric == "lddt" else 0.25)
    # Label alternate ticks horizontally on all three retrieval panels.
    ticks = (np.arange(0, 81, 10) if metric == "euclidean"
             else np.arange(4 if metric == "lddt" else 0, 11) / 10)
    tick_format = ".0f" if metric == "euclidean" else ".1f"
    ax.set_xticks(ticks, [format(v, tick_format) if i % 2 == 0 else ""
                         for i, v in enumerate(ticks)])
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_ylabel("Fraction of sequences")
    ax.set_xlabel("Foldseek lDDT similarity to\nnearest characterized enzyme" if metric == "lddt"
                  else "ESMC-600M Euclidean distance\nto nearest characterized enzyme" if metric == "euclidean"
                  else "Sequence identity to\nnearest characterized enzyme")
    if metric == "lddt":
        missing = payload["n_deployment"] - payload["n_aligned_deployment"]
        if missing:
            ax.text(0.03, 0.97, f"No structure/alignment:\n{missing:,} / {payload['n_deployment']:,}",
                    transform=ax.transAxes, ha="left", va="top")
    if metric == "identity":
        ax.axvline(0.70, color=PURPLE, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.text(0.97, 0.97, "No alignment:\n2,095 / 8,897", transform=ax.transAxes,
                ha="right", va="top")
    if metric == "euclidean":
        ax.set_xlim(80, 0)
        ax.set_ylim(0, max(.25, max(np.histogram(v, edges)[0].max() / len(v)
                                  for v, edges in [(deploy, bins), (vals["random"], line_bins),
                                                   (vals["lougo"], line_bins)]) * 1.10))
    MS.style_axes(ax)
    return dict(zip(names, medians))


def evaluation_flow(fig, n_groups):
    widths = [1.70, 1.65, 1.70, 1.58]
    titles = ["FuncZymeDB-BAHD", "LOUGO@70 cross-validation",
              f"{N_BOOT:,} paired bootstrap draws\nwith replacement", "Macro and micro AP"]
    starts = [0.02]
    for width in widths[:-1]:
        starts.append(starts[-1] + width + .20)
    flow_width = starts[-1] + widths[-1] + .02
    ax = axes(fig, (fig.get_figwidth() - flow_width) / 2, 5.83, flow_width, 1.78)
    ax.set(xlim=(0, flow_width), ylim=(0, 1.78))
    ax.axis("off")
    for i, (x, width, title) in enumerate(zip(starts, widths, titles)):
        ax.add_patch(plt.Rectangle((x - .02, .10), width + .04, 1.56,
                                   facecolor="white", edgecolor="black", lw=.65,
                                   joinstyle="miter", clip_on=False, gid=f"workflow-frame-{i + 1}"))
        ax.text(x + width / 2, 1.42, title, ha="center", va="center", fontweight="bold")
        if i > 0:
            ax.add_patch(FancyArrowPatch((x - .19, .88), (x - .02, .88),
                                         arrowstyle="-|>", mutation_scale=8,
                                         color=P.MUTED_INK, lw=.8))

    cx = starts[0] + widths[0] / 2
    ax.text(cx, 1.05, "337 characterized BAHDs", ha="center", va="center")
    ax.text(cx, .73, "2 donor-type &\n21 acceptor-superclass labels",
            ha="center", va="center", linespacing=1.2)
    ax.text(cx, .39, f"{n_groups} union groups", ha="center", va="center")

    ug_colors = P.plasma_colors(5, lo=.07, hi=.92)

    def ug_circle(cx, cy, group, held_out=False):
        if held_out:
            ax.plot(cx, cy, "o", ms=15.2, mfc="white", mec="black", mew=1)
        ax.plot(cx, cy, "o", ms=11.3, color=ug_colors[group - 1], mew=0)
        ax.text(cx, cy, str(group), ha="center", va="center",
                color="white" if group <= 3 else "black")

    x = starts[1]
    ax.text(x + .53, 1.22, "Train", ha="center")
    ax.text(x + 1.38, 1.22, "Test", ha="center")
    ax.plot([x + 1.10] * 2, [.26, 1.31], color=P.RULE, lw=.7)
    folds = ((1.00, (1, 2, 3, 4), 5),
             (.68, (1, 2, 3, 5), 4),
             (.36, (1, 2, 4, 5), 3))
    for y, training, test in folds:
        for j, group in enumerate(training):
            ug_circle(x + .17 + .24 * j, y, group)
        ug_circle(x + 1.38, y, test, held_out=True)

    x = starts[2]
    # Each repeated circle represents another selection of that UG in the draw.
    examples = ((1.00, (1, 1, None, 3, 4, 5)),
                (.68, (1, 2, 2, 3, None, 5)),
                (.36, (None, 2, 3, 4, 5, 5)))
    for y, draw in examples:
        for j, group in enumerate(draw):
            dot_x = x + .275 + .23 * j
            if group is None:
                ax.scatter(dot_x, y, s=11.3**2, facecolor="white", edgecolor=P.MUTED_INK,
                           linewidth=.8, linestyle=(0, (2, 1.6)))
            else:
                ug_circle(dot_x, y, group)

    x = starts[3]
    for i, (label, y, low, point, high, color) in enumerate((
        ("Evaluated models", 1.03, 1.02, 1.27, 1.50, PURPLE),
        ("Baselines", .68, 1.01, 1.22, 1.43, YELLOW),
    ), 1):
        ax.text(x + .08, y, label, ha="left", va="center")
        MS.draw_interval(ax, x + low, x + point, x + high, y, color, f"comparison-schematic-CI-{i}")
    ax.text(x + widths[3] / 2, .30, "Evaluate 95% CIs of\nper-draw differences",
            ha="center", va="center")


def endpoint(fig, level, metric, report, regime, rect, panel, *, show_labels):
    """Compare LR with four baselines in two CV regimes."""
    methods, labels = METHOD_KEYS, METHOD_LABELS
    if regime == REGIMES[1]:
        labels = ["Logistic regression\nESMC-600M layer 35", "Sequence NN", "Structure NN",
                  "Cosine kNN (k=5)\nESMC-600M layer 35", "Euclidean kNN (k=5)\nESMC-600M layer 35"]
    ax = axes(fig, *rect)
    rows = [r for r in report["point_estimates"]
            if r["endpoint"] == level and r["metric"] == metric and r["evaluation"] == regime]
    rows.sort(key=lambda row: methods.index(row["model"]))
    if [r["model"] for r in rows] != list(methods) or any(r["metric"] != metric for r in rows):
        raise ValueError(f"Incomplete {level} results for {regime}")
    ax.set_ylim(4.5, -.5)
    for y, row in enumerate(rows):
        method = row["model"]
        color = PURPLE if method == "lr" else YELLOW
        low, point, high = [row[k] for k in ("lower", "point", "upper")]
        if not (0 <= low <= point <= high <= 1):
            raise ValueError(f"Invalid interval: {row}")
        MS.draw_interval(ax, low, point, high, y, color, f"{level}-{method}-{panel}")
    ax.set_yticks(range(len(methods)), labels)
    ax.tick_params(axis="y", labelleft=show_labels, length=0, pad=5)
    guarded = regime == REGIMES[0]
    xmax = max(.4 if guarded else .8, min(1., np.ceil(max(r["upper"] for r in rows) * 10) / 10))
    ax.set_xlim((.5, 1.) if level == "donor" else (0, xmax))
    ax.set_xticks([.5, .6, .7, .8, .9, 1.] if level == "donor" else np.arange(0, xmax + .001, .1 if guarded else .2))
    if level == "donor":
        ax.set_xlabel("Donor-type macro AP")
    else:
        separator = " " if guarded else "\n"
        ax.set_xlabel(f"Acceptor-superclass{separator}{metric.removesuffix('_aupr')} AP")
    ax.axvline(report["endpoints"][level]["prevalence"], color="black", lw=.9, ls=(0, (3, 2)))
    MS.style_axes(ax, "x")
    comparisons = [r for r in report["contrasts"]
                   if (r["endpoint"], r["metric"], r["evaluation"]) == (level, metric, regime)]
    if any(row["n_boot"] != N_BOOT for row in rows + comparisons):
        raise ValueError(f"{level} results must use the shared {N_BOOT:,} draws")
    comparisons.sort(key=lambda r: methods.index(r["model_b"]))
    transform = ax.get_yaxis_transform()
    for comparison in comparisons:
        for model_key, point_key in (("model_a", "point_a"), ("model_b", "point_b")):
            row = next(r for r in rows if r["model"] == comparison[model_key]
                       and r["evaluation"] == comparison["evaluation"])
            if not np.isclose(row["point"], comparison[point_key], rtol=0, atol=1e-12):
                raise ValueError("Paired contrast differs from plotted estimand")
    visible = [(index, row) for index, row in enumerate(comparisons) if row["ci_excludes_zero"]]
    for lane, (index, comparison) in enumerate(visible):
        y0, y1 = sorted(methods.index(comparison[k]) for k in ("model_a", "model_b"))
        # Keep shorter brackets farther right so each interval label can sit
        # beside its baseline cap without crossing another bracket.
        bx = 1.035 + (len(visible) - 1 - lane) * .038
        ax.plot([bx-.018, bx, bx, bx-.018], [y0, y0, y1, y1], color=P.INK,
                lw=.65, transform=transform, clip_on=False, zorder=5, gid=f"{panel}-paired-{index}")
        ax.annotate(MS.paired_ci_label(comparison["lower"], comparison["upper"]),
                    xy=(bx, y1), xycoords=transform, xytext=(2, 0) if guarded else (4, 2),
                    textcoords="offset points", va="center", ha="left",
                    rotation=0 if guarded else 45, rotation_mode="anchor",
                    annotation_clip=False, gid=f"{panel}-paired-{index}-label")
    return dict(endpoint=level, metric=metric, evaluation=regime, values=rows, paired=comparisons,
                bootstrap_provenance=report["endpoints"][level]["bootstrap_provenance"],
                x_limits=list(ax.get_xlim()))


def depth_profile(fig, report):
    manifest = json.loads(DEPTH_MANIFEST.read_text())
    if (ROOT / manifest["reference_run"] != RES / REFERENCE
            or hashlib.sha256(DEPTH_VALUES.read_bytes()).hexdigest() != manifest["depth_profile_sha256"]
            or manifest["bootstrap_provenance"] != report["endpoints"]["superclass"]["bootstrap_provenance"]
            or manifest["n_boot"] != N_BOOT):
        raise ValueError("Run code/ml/late_layer_bootstrap.py for the current benchmark and draw matrix")
    df = pd.read_csv(DEPTH_VALUES, sep="\t")
    ax = axes(fig, .86, .78, 1.77, 1.99)
    layers = np.arange(36)
    plotted = []
    trends = {}
    for level, label, color in (("donor", "Donor type", YELLOW),
                                 ("superclass", "Acceptor superclass", PURPLE)):
        sub = df[df.endpoint == level].sort_values("layer")
        if (not np.array_equal(sub.layer, layers) or not sub.C.eq(0.1).all()
                or not np.isfinite(sub.macro_aupr).all()):
            raise ValueError(f"Incomplete 600M {level} sweep")
        row, = [r for r in report["point_estimates"]
                if (r["endpoint"], r["metric"], r["model"], r["evaluation"])
                == (level, "macro_aupr", "lr", REGIMES[0])]
        if not np.allclose(sub.iloc[-1][["macro_aupr", "lower", "upper"]].to_numpy(dtype=float),
                           [row["point"], row["lower"], row["upper"]], rtol=0, atol=1e-12):
            raise ValueError(f"Layer-35 {level} results differ from the comparison")
        ax.fill_between(sub.layer, sub.lower, sub.upper,
                        color=color, alpha=0.18, lw=0)
        fit = theilslopes(sub.macro_aupr, layers, alpha=0.95)
        rho, p = spearmanr(layers, sub.macro_aupr, alternative="two-sided")
        trends[level] = dict(slope=fit.slope, intercept=fit.intercept,
                             slope_low_95=fit.low_slope, slope_high_95=fit.high_slope,
                             spearman_rho=rho, p_value=p)
        ax.plot(layers, sub.macro_aupr, color=color, lw=1.5,
                label=f"{label}\nρ = {rho:.2f}")
        ax.plot(layers, fit.intercept + fit.slope * layers, color=P.INK, lw=.9,
                ls=(0, (3, 2)), gid=f"theil-sen-{level}")
        peak = sub.loc[sub.macro_aupr.idxmax()]
        layer, aupr = int(peak.layer), peak.macro_aupr
        ax.plot(layer, aupr, "D", ms=5.5, mfc=color, mec="white", mew=.65,
                clip_on=False, zorder=5, gid=f"layer-peak-{level}")
        above = level == "donor"
        ax.annotate(f"Layer {layer}", (layer, aupr), xytext=(-6, 3 if above else -6),
                    textcoords="offset points", ha="right", va="bottom" if above else "top",
                    zorder=6, gid=f"layer-peak-label-{level}")
        plotted.extend(sub.to_dict(orient="records"))
    ax.set(xlim=(layers[0], layers[-1]), ylim=(0, 1.02),
           xlabel="ESMC-600M layer", ylabel="Macro AP")
    ax.set_xticks([0, 8, 17, 26, 35])
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    MS.style_axes(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(-.02, 0.52),
              handlelength=1.6, labelspacing=0.5)
    return plotted, trends


SCORE_TICKS = np.linspace(0, 1, 6)
SCORE_TICK_LABELS = [f"{score:.1f}" for score in SCORE_TICKS]
SIGMOID_SCORE_LABEL = "Sigmoid of the out-of-fold LR decision score"


def calibration(fig, rect=(4.73, 0.92, 2.73, 1.82), colorbar_x=7.67,
                legend_position=(4.49, 0.29), *, data=None, decision_scores=False,
                display_probabilities=False, label_positions=None, label_anchors=None):
    path = DEPLOY / "esmc600m_l35_lr_platt_calibration_map_nodes.tsv"
    df = pd.read_csv(path, sep="\t") if data is None else data
    # Preserve the SOURCE normalization, calculated across all acceptor levels.
    norm = P.sequential_norm(df.n_positives)
    sub = df[(df.task == "donor") | ((df.task == "acceptor") & (df.level == "superclass"))]
    assert len(sub) == 23
    ax = axes(fig, *rect)
    to_display = expit if decision_scores and display_probabilities else np.asarray
    if not decision_scores or display_probabilities:
        reference_color = "#9e9e9e" if display_probabilities else P.RULE
        ax.plot([0, 1], [0, 1], color=reference_color, lw=0.8, zorder=1, gid="platt-identity")
    for row in sub.sort_values("n_positives").itertuples():
        x = np.linspace(row.raw_score_min, max(row.raw_score_min + 1e-6, row.raw_score_max), 300)
        y = expit(row.platt_slope * x + row.platt_intercept) if row.fitted else to_display(x)
        negative = bool(row.fitted and row.platt_slope < 0)
        ax.plot(to_display(x), y, color=P.plasma_cmap()(norm(row.n_positives)), lw=1.05,
                ls=(0, (0.65, 2.0)) if negative else "-", alpha=0.95,
                dash_capstyle="round", zorder=3 if negative else 2)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
           xlabel="Direct out-of-fold score", ylabel="Calibrated probability")
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    if decision_scores and display_probabilities:
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=SIGMOID_SCORE_LABEL,
               ylabel="Platt calibrated score")
        ax.set_xticks(SCORE_TICKS, SCORE_TICK_LABELS)
        ax.set_yticks(SCORE_TICKS, SCORE_TICK_LABELS)
    elif decision_scores:
        span = sub.raw_score_max.max() - sub.raw_score_min.min()
        ax.set(xlim=(sub.raw_score_min.min() - .02 * span, sub.raw_score_max.max() + .02 * span),
               xlabel="Out-of-fold LR decision score")
    else:
        ax.xaxis.set_major_locator(MultipleLocator(0.25))
    # Default to the three acceptor curves with the highest observed calibrated
    # scores. Explicit label positions can also add other acceptor curves.
    acceptors = sub[sub.task == "acceptor"].copy()
    acceptors["curve_max"] = np.maximum(
        1 / (1 + np.exp(-(acceptors.platt_slope * acceptors.raw_score_min + acceptors.platt_intercept))),
        1 / (1 + np.exp(-(acceptors.platt_slope * acceptors.raw_score_max + acceptors.platt_intercept))))
    top_acceptors = acceptors.nlargest(3, "curve_max")
    label_specs = [
        (sub[sub.node == "donor::aromatic"].iloc[0], "Aromatic\ndonor", 0.28, (0.19, 0.68)),
        (sub[sub.node == "donor::aliphatic"].iloc[0], "Aliphatic\ndonor", 0.77, (0.66, 0.96)),
    ]
    positions = [(0.61, 0.77), (0.77, 0.52), (0.77, 0.36)]
    acceptor_positions = dict(zip(top_acceptors.node, positions))
    acceptors_by_node = acceptors.set_index("node", drop=False)
    acceptor_positions.update(
        (node, position) for node, position in (label_positions or {}).items()
        if node in acceptors_by_node.index
    )
    for node, position in acceptor_positions.items():
        row = acceptors_by_node.loc[node]
        name = row.node.split("::", 1)[1].replace("Phenolic acids (C6-C1)", "Phenolic acids\n(C6–C1)")
        label_specs.append((row, name, .8 if decision_scores else min(0.92, row.raw_score_max), position))
    for row, label, anchor, position in label_specs:
        position = (label_positions or {}).get(row.node, position)
        if decision_scores:
            anchor = row.raw_score_min + anchor * (row.raw_score_max - row.raw_score_min)
        if label_anchors and row.node in label_anchors:
            anchor = label_anchors[row.node]
            if decision_scores and display_probabilities:
                anchor = logit(anchor)
            anchor = np.clip(anchor, row.raw_score_min, row.raw_score_max)
        score = expit(row.platt_slope * anchor + row.platt_intercept)
        ax.annotate(label, xy=(to_display(anchor), score), xytext=position,
                    textcoords="axes fraction" if decision_scores else "data",
                    ha="center", va="center", linespacing=1.1,
                    multialignment="left" if row.task == "donor" else "center",
                    arrowprops=dict(arrowstyle="-", color=P.MUTED_INK, lw=0.55,
                                    shrinkA=3, shrinkB=2),
                    bbox=dict(facecolor="none" if row.task == "donor" else "white",
                              edgecolor="none", pad=0.7), zorder=6)
    MS.style_axes(ax, None)
    cbax = axes(fig, colorbar_x, rect[1], 0.11, rect[3])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=P.plasma_cmap()), cax=cbax)
    cb.set_label("Positives per label", labelpad=7)
    cb.set_ticks([0, 50, 100, 150, 188])
    cb.outline.set_visible(True)
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(0.65)
    cb.ax.tick_params(length=2, pad=3)
    handles = [Line2D([], [], color=P.MUTED_INK, lw=1.05, label="Positive slope"),
               Line2D([], [], color=P.MUTED_INK, lw=1.05, ls=(0, (0.65, 2)),
                      dash_capstyle="round", label="Negative slope"),
               Line2D([], [], color=P.RULE, lw=0.8, label="Identity")]
    if decision_scores:
        handles = handles[:2]
    legend_options = dict(frameon=False, columnspacing=0.9, handlelength=1.5, handletextpad=0.4)
    if legend_position is None:
        ax.legend(handles=handles, loc="upper left", **legend_options)
    else:
        fig.legend(handles=handles, loc="lower left",
                   bbox_to_anchor=(legend_position[0] / 8.5, legend_position[1] / 11),
                   ncols=1 if display_probabilities else 3, **legend_options)
    return sub.to_dict(orient="records")


def write_panel_tables(output, panels):
    for key, suffix in (("values", "_endpoint_values.tsv"), ("paired", "_paired_differences.tsv")):
        rows = [row for panel in panels.values() for row in panel[key]]
        pd.DataFrame(rows).to_csv(output.with_name(output.stem + suffix), sep="\t", index=False)


def add_heatmap(fig, output, report, rect, colorbar_x, *, guarded):
    from plot_loocv_heatmap import superclass_heatmap, draw_superclass_heatmap

    frame, cells, metadata, source = superclass_heatmap(report, guarded=guarded)
    ax = draw_superclass_heatmap(fig, frame, rect, colorbar_x, metadata["evaluation"])
    if guarded:
        for tick in ax.get_xticklabels():
            tick.set_gid(f"embedded-superclass-{tick.get_text()}")
            tick.set_fontsize(6.2)
    stem = output.stem + ("_lougo_heatmap" if guarded else "_loocv_heatmap")
    table = output.with_name(stem + ".tsv")
    frame.to_csv(table, sep="\t", index_label="true_acceptor_superclass")
    cells.to_csv(output.with_name(stem + "_cells.tsv"), sep="\t", index=False)
    metadata["table"] = MS.source_name(table)
    return metadata, [source]


def supplementary_loocv(output, report, sources, dpi):
    fig = plt.figure(figsize=MS.PAGE)
    panels = {}
    for panel, level, metric, x, letter_x in (
        ("A", "donor", "macro_aupr", 1.57, .44),
        ("B", "superclass", "macro_aupr", 3.89, 3.75),
        ("C", "superclass", "micro_aupr", 6.00, 5.86),
    ):
        letter(fig, panel, letter_x, 10.25)
        panels[panel] = endpoint(fig, level, metric, report, REGIMES[1],
                                 (x, 7.62, 1.38, 2.26), panel, show_labels=panel == "A")
    letter(fig, "D", .44, 6.85)
    output.parent.mkdir(parents=True, exist_ok=True)
    heatmap, heatmap_sources = add_heatmap(fig, output, report, (2.55, 2.18, 4.78, 4.4), 7.55,
                                          guarded=False)
    sequence_note = (
        f"{SEQUENCE_NN_CAPTION} "
        if report.get("sequence_nn_pid_params", {}).get("coverage") == 0 else ""
    )
    caption = MS.caption(fig, "S6", "BAHD function prediction under leave-one-enzyme-out evaluation",
                         "(A-C) Donor-type macro average precision (AP), acceptor-superclass macro AP, and acceptor-superclass "
                         "micro AP for ESMC-600M logistic regression "
                         "and four baselines. LR and both embedding kNN methods use ESMC-600M layer 35. Each of 337 enzymes was held out individually without homology exclusions. Points and bands show observed "
                         "performance and marginal 95% CIs. Dashed lines mark prevalence. Brackets give paired 95% percentile intervals for "
                         "LR minus baseline AP when the interval excludes zero (unadjusted for multiple comparisons). "
                         f"All differences use the same {N_BOOT:,} resamples of the "
                         f"{report['endpoints']['superclass']['n_groups']} union groups. "
                         f"{sequence_note}(D) Mean "
                         "held-out layer-35 logistic regression scores for each column superclass among "
                         "enzymes positive for each row label. Bold indices link row and column classes. "
                         "Circles mark row maxima and are filled on the diagonal.", top=1.47)
    MS.save(fig, output, {**panels, "D": heatmap}, caption,
            sources=[*sources, *heatmap_sources], dpi=dpi)
    write_panel_tables(output, panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, default=None)
    parser.add_argument("--endpoint-stats", type=Path,
                        default=EVAL / "figure5_current_endpoints/statistics.json")
    parser.add_argument("--output", type=Path, default=MS.OUT / "figure5.pdf")
    parser.add_argument("--supplementary-output", type=Path, help="Defaults to supplementary_figure6.pdf beside --output.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--bootstrap-jobs", type=int, default=1, help="Retained for CLI compatibility; endpoint statistics are cached.")
    args = parser.parse_args()
    if args.font_dir is None:
        cached = ROOT / "scratch/figure5_review/arial"
        if cached.exists():
            args.font_dir = cached
    fonts = configure_fonts(args.font_dir)
    supplement = args.supplementary_output or args.output.with_name("supplementary_figure6.pdf")
    if supplement.with_suffix("").resolve() == args.output.with_suffix("").resolve():
        parser.error("Figure 5 and Supplementary Figure 6 need different output prefixes.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    union_path = SOURCE / "union_group_stats.json"
    app_path = ROOT / "data/ml/applicability_stats.json"
    structure_path = ROOT / "data/ml/applicability_foldseek.json"
    if not structure_path.exists():
        raise SystemExit("Run code/ml/applicability_foldseek.py to cache Figure 5B similarities first.")
    structure = json.loads(structure_path.read_text())
    euclidean_path = ROOT / "data/ml/applicability_euclidean.json"
    euclidean = json.loads(euclidean_path.read_text())
    stats = json.loads(union_path.read_text())
    payload = json.loads(app_path.read_text())
    fig = plt.figure(figsize=(8.5, 11))
    panel_g_x = 4.08
    for name, x, y in (("A", 0.32, 10.82), ("B", 2.43, 10.82), ("C", 4.38, 10.82),
                       ("D", 6.32, 10.82), ("E", .08, 7.70), ("F", .32, 5.78),
                       ("G", panel_g_x - .03, 5.78), ("H", 5.88, 5.78),
                       ("I", .32, 3.26), ("J", 3.00, 3.26)):
        letter(fig, name, x, y)
    a_data = union_example(fig, stats)
    identity_medians = retrieval(fig, payload, "identity", 2.83)
    lddt_medians = retrieval(fig, structure, "lddt", 4.78)
    euclidean_medians = retrieval(fig, euclidean, "euclidean", 6.70)
    top_handles = [Line2D([], [], color=PURPLE, lw=1.15, label="LOUGO@70"),
                   Line2D([], [], color=PINK, lw=1.15, label="All characterized (ungrouped)"),
                   Patch(fc=ORANGE, label="Uncharacterized BAHD, in characterized OG"),
                   Patch(fc=P.NEUTRAL_GREY, label="Uncharacterized BAHD, in uncharacterized OG")]
    fig.legend(handles=top_handles, loc="center", bbox_to_anchor=(5.49 / 8.5, 7.94 / 11),
               ncol=2, frameon=True, fancybox=False, edgecolor=P.RULE,
               handlelength=1.25, handletextpad=0.55, borderpad=0.65)
    endpoint_stats_path = args.endpoint_stats.resolve()
    endpoint_report = json.loads(endpoint_stats_path.read_text())
    evaluation_flow(fig, endpoint_report["endpoints"]["donor"]["n_groups"])
    panel_data = {}
    for panel, level, metric, x in (
        ("F", "donor", "macro_aupr", 1.50),
        ("G", "superclass", "macro_aupr", panel_g_x),
        ("H", "superclass", "micro_aupr", 5.91),
    ):
        panel_data[panel] = endpoint(fig, level, metric, endpoint_report, REGIMES[0],
                                     (x, 3.76, 1.43, 1.65), panel, show_labels=panel == "F")
    depth, trends = depth_profile(fig, endpoint_report)
    heatmap_metadata, heatmap_sources = add_heatmap(fig, args.output, endpoint_report, HEATMAP_RECT, 7.65,
                                                    guarded=True)
    # Reserve the bottom of the Letter page for the manuscript-style caption.
    # Transform axes and figure-level labels together; keep type at 8 pt.
    for ax in fig.axes:
        pos = ax.get_position()
        ax.set_position([pos.x0, (1.45 + 0.86 * pos.y0 * 11) / 11,
                         pos.width, pos.height * 0.86])
    for artist in list(fig.texts) + list(fig.legends):
        if isinstance(artist, Text):
            x, y = artist.get_position()
            artist.set_position((x, (1.45 + 0.86 * y * 11) / 11))
        else:
            anchor = artist.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            artist.set_bbox_to_anchor((anchor.x0, (1.45 + 0.86 * anchor.y0 * 11) / 11))
    caption_title = "Figure 5: Homology-guarded evaluation of BAHD function prediction."
    missing_structure = structure["n_deployment"] - structure["n_aligned_deployment"]
    caption = (
        "(A) Union groups link orthogroups through sequence clusters at ≥70% identity and ≥80% bidirectional coverage. "
        "Similarity to the nearest characterized enzyme by (B) sequence identity, (C) Foldseek lDDT and (D) layer-35 Euclidean distance. "
        "Dots mark medians for leave-one-union-group-out (LOUGO@70), unrestricted and uncharacterized queries. "
        f"Identity and lDDT exclude 2,095 and {missing_structure} uncharacterized queries without alignments, respectively. "
        "Smaller Euclidean distances indicate greater similarity after feature standardization. "
        "(E) Each union group is held out in turn. (F-H) Donor-type macro, acceptor-superclass macro and acceptor-superclass micro average precision (AP) for 337 enzymes. "
        "Yellow marks nearest-neighbor baselines. Dashed lines mark prevalence. Bands in F–I give marginal 95% intervals "
        f"from {N_BOOT:,} resamples of 52 union groups. Brackets show unadjusted paired 95% intervals for logistic regression (LR) minus baseline AP when they exclude zero. "
        "(I) Across ESMC-600M layers 0–35 (C = 0.1), "
        f"dashed Theil–Sen fits rise by {trends['donor']['slope']:.4f} macro AP per layer for donor type "
        f"and {trends['superclass']['slope']:.4f} for acceptor superclass. "
        f"Two-sided Spearman tests give nominal p = {trends['donor']['p_value']:.2g} and "
        f"{trends['superclass']['p_value']:.2g}, respectively. All layers share the same held-out enzymes. "
        "(J) Mean held-out layer-35 LR score for each column superclass among enzymes annotated with the row superclass. Circles mark row maxima and are filled on the diagonal."
    )
    print_caption = MS.caption(fig, 5, "Homology-guarded evaluation of BAHD function prediction",
                               caption, top=1.48)
    MS.normalize(fig)
    # Catch accidental titles, fallback fonts, and inconsistent label sizing.
    for ax in fig.axes:
        assert not ax.get_title()
    texts = [t for t in fig.findobj(Text) if t.get_text()]
    for text in texts:
        assert text.get_fontfamily() == ["Arial"], text.get_text()
        if not (text.get_gid() or "").startswith("embedded-"):
            assert text.get_fontsize() in (FONT_SIZE, 16), (text.get_text(), text.get_fontsize())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    for text in texts:
        bounds = text.get_window_extent(renderer)
        if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > page.x1 or bounds.y1 > page.y1:
            raise RuntimeError(f"Text falls outside the letter page: {text.get_text()}")
    for suffix in (".pdf", ".svg", ".png"):
        path = args.output.with_suffix(suffix)
        fig.savefig(path, dpi=args.dpi)
        print(f"Wrote {MS.source_name(path)}")
    plt.close(fig)
    shared_sources = [endpoint_stats_path, ROOT / "code/viz/plot_loocv_heatmap.py",
                      Path(__file__), Path(MS.__file__)]
    shared_sources += [ROOT / path for path in endpoint_report["source_sha256"]]
    sources = [*shared_sources, *heatmap_sources, union_path, app_path, structure_path,
               euclidean_path, DEPTH_VALUES, DEPTH_MANIFEST]
    manifest = {
        "page_inches": [8.5, 11], "layout": ["A-D", "E", "F-H", "I-J"],
        "font_family": "Arial", "font_size_pt": FONT_SIZE, "panel_letter_size_pt": 16,
        "font_files": fonts,
        "caption": caption_title + " " + caption,
        "print_caption": print_caption,
        "external_font_size_pt": MS.FONT_SIZE,
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sources},
        "A": a_data,
        "B": {"medians": identity_medians, "metric": "sequence identity", "source": str(app_path.relative_to(ROOT)), "x_limits": [0, 1]},
        "C": {"medians": lddt_medians, "metric": structure["metric"], "source": str(structure_path.relative_to(ROOT)),
              "n_deployment": structure["n_deployment"],
              "n_aligned_deployment": structure["n_aligned_deployment"]},
        "D": {"medians": euclidean_medians, "metric": "Euclidean distance", "source": str(euclidean_path.relative_to(ROOT)),
              "transform": euclidean["transform"], "layer": 35, "x_limits": [80, 0], "bin_width": 5, "line_bin_width": 2.5,
              "tick_spacing": 10, "tick_label_spacing": 20},
        **panel_data, "I": depth, "I_trends": trends, "J": heatmap_metadata,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    args.output.with_suffix(".caption.txt").write_text(caption_title + " " + caption + "\n")
    write_panel_tables(args.output, panel_data)
    supplementary_loocv(supplement, endpoint_report, shared_sources, args.dpi)


if __name__ == "__main__":
    main()
