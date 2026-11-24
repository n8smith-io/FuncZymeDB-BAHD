#!/usr/bin/env python3
"""
The per-node Platt scaling map of a persisted LOUGO@70 evaluation run.

What the figure is for. `code/ml/calibration.py` fits one sigmoid per label node,
so "the calibration" is not a single curve but one map per label node. Quoting
one ECE hides the fact that the maps can disagree about direction: a negative
slope reverses that node's raw ranking rather than merely rescaling it. That is
the reason the
charter's 2026-08-08 amendment moved rank metrics off the calibrated branch, and
it is only visible if the maps are drawn.

Panels.

A-D  One deployment-map panel per label set: acceptor pathways, acceptor
     superclasses, acceptor classes, and donor types. Each curve is drawn only
     over the raw-score interval that node actually produced out of fold;
     extending it further would show untested extrapolation.
E    The maps as parameters -- slope against intercept. The slope<0 half-plane
     is shaded; a point in it is a node whose out-of-fold scores are
     anti-correlated with truth.
F    Pooled acceptor reliability at each stage, which is what the ECE numbers
     summarise.
G    Every ECE in the run, for both tasks, in stage order.

Colour. Support (positives per node) is the continuous quantity that explains
the shape of this figure -- the negative slopes are concentrated in thinly
supported nodes -- so it carries the plasma ramp in A, B and C. Direction is not
a magnitude and is encoded by line style and marker, never by hue alone.

Caveats that travel with these numbers. Negatives are incomplete (untested is
not inactive), so a calibrated value is P(reported active), deflated in a
class-dependent way, not P(active). The deployment ECE in panel E is measured on
the rows its maps were fit on and is therefore optimistic; the cross-fitted
value is the honest estimate for a new candidate.

    python code/viz/plot_platt_calibration.py \
        --run data/ml/results/<fixed-model-run> \
        --output results/figures/ml/04_results_deployment_and_close_homologs/<model>_l<layer>_lr_platt_calibration_map.pdf
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

import calibration as calib  # noqa: E402
import palette as P  # noqa: E402
from calibration_source import (  # noqa: E402
    CalibrationStage,
    load_stage,
    verify_against_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

STAGE_LABELS = [
    ("raw", "Direct out-of-fold score\n(uncalibrated)"),
    ("cross_fitted_platt", "Cross-fitted Platt\n(honest)"),
    ("deployment_on_fitting_rows", "Deployment map on its\nown fitting rows"),
]
TASK_COLORS = {"acceptor": P.plasma_middle_colors(3)[0], "donor": P.plasma_middle_colors(3)[2]}
#: Upper bound of the low-probability inset used to separate compressed maps.
ZOOM_YMAX = 0.12
RELIABILITY_STAGES = [
    ("raw", "Uncalibrated"),
    ("cross_fitted_platt", "Cross-fitted Platt"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help=(
            "Run directory holding predictions_*.npz and folds.json; required so "
            "the embedding layer/procedure is never chosen implicitly."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Explicit model/layer-specific output filename.",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="JSON sidecar (defaults to --output with a .json suffix).",
    )
    parser.add_argument(
        "--node-tsv",
        type=Path,
        default=None,
        help="Per-label map table (defaults to <output stem>_nodes.tsv).",
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def _support_norm(stages: List[CalibrationStage]):
    values = [m.n_positives for stage in stages for m in stage.maps.values()]
    return P.sequential_norm(values)


def _draw_maps(
    ax,
    stage: CalibrationStage,
    norm,
    *,
    node_names: Optional[Sequence[str]] = None,
    ymax: float = 1.0,
    label_nodes: bool = False,
) -> None:
    """Each node's sigmoid over the raw-score interval it was actually fit on."""
    cmap = P.plasma_cmap()
    ax.plot([0, 1], [0, 1], color=P.RULE, lw=0.9, ls=(0, (1, 2)), zorder=1)

    names = list(node_names) if node_names is not None else list(stage.maps)
    ordered = sorted((stage.maps[name] for name in names), key=lambda m: m.n_positives)
    for node in ordered:
        lo, hi = node.raw_min, node.raw_max
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        x = np.linspace(lo, hi, 200)
        ax.plot(
            x,
            node.transform(x),
            color=cmap(norm(node.n_positives)),
            lw=1.6 if node.decreasing else 1.3,
            ls=(0, (3.5, 1.6)) if node.decreasing else "-",
            alpha=0.9,
            solid_capstyle="round",
            zorder=3 if node.decreasing else 2,
        )

    if label_nodes:
        # Two curves only, and they cross near the top of the range. Labels are
        # anchored where the curves are widest apart and offset by which one is
        # actually on top *there*, not by slope -- offsetting by slope puts the
        # labels in the wrong order on the near side of the crossing.
        anchor = 0.30
        ordered_here = sorted(
            stage.maps.values(),
            key=lambda m: -float(m.transform(np.array([anchor]))[0]),
        )
        for node, dy in zip(ordered_here, (9, -10)):
            ax.annotate(
                node.name.split("::", 1)[1],
                xy=(anchor, float(node.transform(np.array([anchor]))[0])),
                xytext=(0, dy),
                textcoords="offset points",
                fontsize=8,
                color=P.INK,
                va="bottom" if dy > 0 else "top",
                ha="center",
            )

    ax.set_xlabel("Direct out-of-fold score")
    ax.set_ylabel("Calibrated probability")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02 * ymax, 1.02 * ymax)


def _draw_parameters(ax, stages: List[CalibrationStage], norm) -> None:
    cmap = P.plasma_cmap()
    ax.axvspan(-10, 0, color=P.RULE, alpha=0.35, lw=0, zorder=0)
    ax.axvline(0.0, color=P.FAINT_INK, lw=0.9, zorder=1)

    for stage in stages:
        marker = "o" if stage.task == "acceptor" else "D"
        for node in stage.maps.values():
            ax.scatter(
                node.coef,
                node.intercept,
                s=46 if node.decreasing else 34,
                marker="X" if node.decreasing else marker,
                facecolor=cmap(norm(node.n_positives)),
                edgecolor=P.INK,
                linewidth=0.45,
                zorder=3 if node.decreasing else 2,
            )

    acceptor = next(s for s in stages if s.task == "acceptor")
    slopes = [m.coef for m in acceptor.maps.values()]
    ax.set_xlim(min(slopes) - 0.55, max(slopes) + 0.55)
    ax.set_xlabel("Platt slope")
    ax.set_ylabel("Platt intercept")
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", markerfacecolor=P.NEUTRAL_GREY,
                   markeredgecolor=P.INK, markeredgewidth=0.45, markersize=5.5,
                   label="acceptor node"),
            Line2D([], [], ls="", marker="D", markerfacecolor=P.NEUTRAL_GREY,
                   markeredgecolor=P.INK, markeredgewidth=0.45, markersize=5,
                   label="donor-type node"),
            Line2D([], [], ls="", marker="X", markerfacecolor=P.NEUTRAL_GREY,
                   markeredgecolor=P.INK, markeredgewidth=0.45, markersize=6.5,
                   label="negative slope"),
        ],
        frameon=False, fontsize=7, loc="upper left", handletextpad=0.3,
        borderpad=0.2, labelspacing=0.35,
    )
    ax.annotate(
        f"{len(acceptor.decreasing_nodes)} of {len(acceptor.node_names)} acceptor maps\n"
        "have a negative slope:\nrank-reversing, not rank-preserving",
        xy=(0.03, 0.06),
        xycoords="axes fraction",
        fontsize=7,
        color=P.INK,
        ha="left",
        va="bottom",
    )


def _add_low_probability_inset(
    ax,
    stage: CalibrationStage,
    norm,
    node_names: Sequence[str],
) -> None:
    """Expose sparse-node maps without mixing label sets in the parent panel."""
    inset = ax.inset_axes([0.055, 0.43, 0.37, 0.49])
    _draw_maps(inset, stage, norm, node_names=node_names, ymax=ZOOM_YMAX)
    inset.set_xlabel("")
    inset.set_ylabel("")
    inset.tick_params(labelsize=6.25)
    inset.set_title(
        f"low-probability band, y ≤ {ZOOM_YMAX:g}",
        loc="left",
        fontsize=6.6,
        color=P.MUTED_INK,
        pad=3,
    )
    ax.indicate_inset_zoom(inset, edgecolor=P.FAINT_INK, lw=0.7, alpha=0.9)


def _draw_reliability(ax, stage: CalibrationStage) -> None:
    colors = P.plasma_middle_colors(2)
    ax.plot([0, 1], [0, 1], color=P.RULE, lw=0.9, ls=(0, (1, 2)), zorder=1)
    matrices = {
        "raw": stage.Y_raw,
        "cross_fitted_platt": stage.Y_platt,
    }
    for (key, label), color in zip(RELIABILITY_STAGES, colors):
        bins = calib.expected_calibration_error(stage.Y_true, matrices[key])["bins"]
        pred = [b["mean_predicted"] for b in bins if b["count"]]
        obs = [b["observed_frequency"] for b in bins if b["count"]]
        counts = np.array([b["count"] for b in bins if b["count"]], dtype=float)
        ax.plot(pred, obs, color=color, lw=1.8, zorder=2, label=label)
        ax.scatter(pred, obs, s=8 + 30 * np.sqrt(counts / counts.max()),
                   facecolor=color, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.annotate("marker area = cells in bin", xy=(0.97, 0.03), xycoords="axes fraction",
                fontsize=6.5, color=P.FAINT_INK, ha="right", va="bottom")


def _draw_ece(ax, stages: List[CalibrationStage]) -> None:
    ys = np.arange(len(STAGE_LABELS))[::-1]
    for stage in stages:
        color = TASK_COLORS[stage.task]
        offset = 0.15 if stage.task == "acceptor" else -0.15
        xs = [stage.ece[key] for key, _ in STAGE_LABELS]
        for y, x in zip(ys, xs):
            ax.plot([0, x], [y + offset, y + offset], color=color, lw=1.1, alpha=0.55,
                    zorder=1, solid_capstyle="butt")
        ax.scatter(xs, ys + offset, s=44, facecolor=color, edgecolor="white",
                   linewidth=0.7, zorder=3,
                   label=f"Acceptor ({len(stage.node_names)} nodes)"
                   if stage.task == "acceptor" else
                   f"Donor-type ({len(stage.node_names)} nodes)")
        for y, x in zip(ys, xs):
            ax.annotate(f"{x:.4f}", xy=(x, y + offset), xytext=(6, 0),
                        textcoords="offset points", fontsize=7, color=P.INK,
                        va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels([label for _, label in STAGE_LABELS], fontsize=7)
    ax.set_xlabel("Expected calibration error (10 bins, pooled)")
    ax.set_xlim(0, max(s.ece["raw"] for s in stages) * 1.32)
    ax.set_ylim(-0.6, len(STAGE_LABELS) - 0.4)
    ax.legend(frameon=False, fontsize=7, loc="lower right")

def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(P.FAINT_INK)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=P.MUTED_INK, labelsize=7.5, width=0.8)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(P.INK)
    ax.xaxis.label.set_color(P.INK)
    ax.yaxis.label.set_color(P.INK)
    ax.xaxis.label.set_fontsize(8)
    ax.yaxis.label.set_fontsize(8)


def _panel_title(ax, letter: str, text: str, subtitle: str = "") -> None:
    ax.set_title(f"{letter}   {text}", loc="left", fontsize=9, color=P.INK,
                 pad=17 if subtitle else 6)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1.012), xycoords="axes fraction", fontsize=7,
                    color=P.MUTED_INK, ha="left", va="bottom")


def main() -> None:
    args = parse_args()
    stats_json = args.stats_json or args.output.with_suffix(".json")
    node_tsv = args.node_tsv or args.output.with_name(f"{args.output.stem}_nodes.tsv")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": P.FONT_FAMILY})

    stages = [load_stage(args.run, task) for task in ("acceptor", "donor")]
    acceptor, donor = stages
    for stage in stages:
        check = verify_against_metrics(stage)
        print(f"{stage.task}: reconstruction vs metrics_{stage.task}.json -> {check}")
        if check.get("checked") and not check.get("ok"):
            raise SystemExit("Reconstruction disagrees with the run's published metrics.")

    norm = _support_norm(stages)

    nodes_by_level = {
        level: [name for name in acceptor.node_names if acceptor.maps[name].level == level]
        for level in ("pathway", "superclass", "class")
    }
    if set(nodes_by_level) != {"pathway", "superclass", "class"} or any(
        not names for names in nodes_by_level.values()
    ):
        raise SystemExit("Acceptor nodes could not be partitioned into label sets.")

    fig = plt.figure(figsize=(13.2, 11.1))
    grid = fig.add_gridspec(
        3,
        6,
        height_ratios=[1.0, 1.13, 1.0],
        hspace=0.52,
        wspace=0.38,
        left=0.055,
        right=0.915,
        top=0.91,
        bottom=0.13,
    )
    ax_pathway = fig.add_subplot(grid[0, 0:2])
    ax_superclass = fig.add_subplot(grid[0, 2:4])
    ax_donor = fig.add_subplot(grid[0, 4:6])
    ax_class = fig.add_subplot(grid[1, 0:4])
    ax_params = fig.add_subplot(grid[1, 4:6])
    ax_rel = fig.add_subplot(grid[2, 0:3])
    ax_ece = fig.add_subplot(grid[2, 3:6])

    _draw_maps(ax_pathway, acceptor, norm, node_names=nodes_by_level["pathway"])
    _draw_maps(ax_superclass, acceptor, norm, node_names=nodes_by_level["superclass"])
    _draw_maps(ax_class, acceptor, norm, node_names=nodes_by_level["class"])
    _draw_maps(ax_donor, donor, norm, label_nodes=True)
    _draw_parameters(ax_params, stages, norm)
    for axis, level in (
        (ax_pathway, "pathway"),
        (ax_superclass, "superclass"),
        (ax_class, "class"),
    ):
        _add_low_probability_inset(axis, acceptor, norm, nodes_by_level[level])
    _draw_reliability(ax_rel, acceptor)
    _draw_ece(ax_ece, stages)
    for ax in (
        ax_pathway,
        ax_superclass,
        ax_class,
        ax_donor,
        ax_params,
        ax_rel,
        ax_ece,
    ):
        _style(ax)

    _panel_title(
        ax_pathway,
        "A",
        f"Acceptor pathways ({len(nodes_by_level['pathway'])} nodes)",
        "each curve spans only the raw-score interval that node produced out of fold",
    )
    _panel_title(ax_superclass, "B", f"Acceptor superclasses ({len(nodes_by_level['superclass'])} nodes)")
    _panel_title(ax_donor, "C", f"Donor types ({len(donor.node_names)} nodes)", "both slopes positive")
    _panel_title(ax_class, "D", f"Acceptor classes ({len(nodes_by_level['class'])} nodes)")
    _panel_title(ax_params, "E", "The maps as parameters")
    _panel_title(ax_rel, "F", "Acceptor reliability by stage")
    _panel_title(ax_ece, "G", "Every ECE in the run")

    handles = [
        Line2D([], [], color=P.MUTED_INK, lw=1.4, ls="-", label="positive slope (rank-preserving)"),
        Line2D([], [], color=P.MUTED_INK, lw=1.6, ls=(0, (3.5, 1.6)),
               label="negative slope (reverses the raw ranking)"),
        Line2D([], [], color=P.RULE, lw=0.9, ls=(0, (1, 2)), label="identity (no rescaling)"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=7.5,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.47, 0.063),
        handlelength=2.6,
        columnspacing=2.0,
    )

    mappable = ScalarMappable(norm=norm, cmap=P.plasma_cmap())
    cbar_ax = fig.add_axes([0.935, 0.62, 0.011, 0.20])
    cbar = fig.colorbar(mappable, cax=cbar_ax)
    cbar.set_label("Positives per node (support)", fontsize=8, color=P.INK)
    cbar.ax.tick_params(labelsize=7, color=P.MUTED_INK, labelcolor=P.INK, width=0.8)
    cbar.outline.set_visible(False)

    fig.suptitle(
        f"Per-node Platt calibration, LOUGO@70 evaluation run "
        f"({args.run.name}, {acceptor.n_folds} folds, {len(acceptor.enzyme_ids)} enzymes)",
        x=0.055, ha="left", fontsize=11, color=P.INK, y=0.975,
    )
    fig.text(
        0.055, 0.008,
        "Negatives are incomplete (untested is not inactive), so a calibrated value is "
        "P(reported active), deflated in a class-dependent way -- not P(active).\n"
        "The deployment ECE is measured on the rows its own maps were fit on and is therefore "
        "optimistic; the cross-fitted value is what a new candidate receives.",
        fontsize=6.8, color=P.MUTED_INK, ha="left", va="bottom", linespacing=1.5,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".pdf", ".svg", ".png"):
        path = args.output.with_suffix(suffix)
        fig.savefig(path, dpi=args.dpi)
        written.append(path)
    plt.close(fig)

    def stage_stats(stage: CalibrationStage) -> Dict[str, object]:
        return {
            "task": stage.task,
            "run": stage.run_dir.name,
            "n_enzymes": len(stage.enzyme_ids),
            "n_nodes": len(stage.node_names),
            "n_folds": stage.n_folds,
            "n_decreasing": len(stage.decreasing_nodes),
            "ece": {
                key: stage.ece[key]
                for key, _ in STAGE_LABELS
            },
        }

    stats = {
        "run": str(args.run),
        "tasks": {stage.task: stage_stats(stage) for stage in stages},
        "acceptor_decreasing_nodes": acceptor.decreasing_nodes,
        "donor_maps": {
            name: {"coef": m.coef, "intercept": m.intercept, "n_positives": m.n_positives}
            for name, m in donor.maps.items()
        },
    }
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_json, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=1)

    node_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(node_tsv, "w", newline="", encoding="utf-8") as handle:
        fields = [
            "task",
            "level",
            "node",
            "platt_slope",
            "platt_intercept",
            "fitted",
            "positive_slope_rankable",
            "n_positives",
            "raw_score_min",
            "raw_score_max",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for stage in stages:
            for name in stage.node_names:
                node = stage.maps[name]
                writer.writerow(
                    {
                        "task": stage.task,
                        "level": node.level,
                        "node": name,
                        "platt_slope": f"{node.coef:.12g}",
                        "platt_intercept": f"{node.intercept:.12g}",
                        "fitted": int(node.fitted),
                        "positive_slope_rankable": int(node.fitted and node.coef > 0.0),
                        "n_positives": node.n_positives,
                        "raw_score_min": f"{node.raw_min:.12g}",
                        "raw_score_max": f"{node.raw_max:.12g}",
                    }
                )

    for path in written:
        print(f"wrote {path.resolve().relative_to(REPO_ROOT)}")
    print(f"wrote {stats_json.resolve().relative_to(REPO_ROOT)}")
    print(f"wrote {node_tsv.resolve().relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
