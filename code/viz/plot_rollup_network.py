#!/usr/bin/env python3
"""
LEGACY / COUNTERFACTUAL diagnostic: the hierarchy max-roll-up as a network,
with the edges a hypothetical score correction would have used drawn on top.

This is not a primary reporting or deployment figure. The active policy keeps
independent calibrated node scores, reports pre-enforcement score-order
violations, and may expose a separate conservative call-consistency flag.

What the roll-up is. One-vs-rest per node does not guarantee
P(ancestor) >= max P(descendant), so after calibration `enforce_rollup` raises
each ancestor to the max of itself and its descendants over unambiguous ontology
edges. On the reference run that fires on 855 of 28,308 ancestor/descendant
pairs (3.0%), raises 775 calibrated scores, and touches every one of the 337
enzymes at least once.

What this figure adds over that sentence. `enforce_rollup` takes a max, so for
each raised ancestor exactly one descendant is responsible on each enzyme -- the
argmax. Recovering it turns a global violation rate into a statement about
*which* ontology edges the per-node models disagreed across, and the answer is
concentrated: 16 edges out of 84 carry the whole effect, and three of them carry
most of it. That is a claim about specific chemistry (shikimic acids under
phenolic acids; acyclic monoterpenoids under monoterpenoids), not a diffuse
inconsistency, and it is only visible drawn.

Reading the figure.

- All 62 reportable nodes are drawn in ontology layers, class -> superclass ->
  pathway, left to right, which is the direction scores propagate.
- Grey edges are the ontology skeleton: every unambiguous parent edge inside the
  reportable set. They exist but never bound a score.
- Coloured edges are the ones that did. Colour is the mean size of the raise
  they carried, on a reversed plasma ramp so the biggest raises are the darkest
  marks; width is how many enzymes they raised. Grey-to-colour is therefore
  exactly the "changed the predictions" contrast the figure is for.
- Node fill is the mean raise that node received, on the same ramp and the same
  colorbar. A node the roll-up never touched is off-ramp grey, because "never
  raised" is a different statement from "raised by a very small amount".
- The relation the roll-up uses is transitive, so an edge may skip a level (a
  class raising a pathway directly, where the intervening superclass was not
  itself the maximum). Those are drawn curved and are not collapsed onto the
  superclass, which is not what raised the score.

Caveat: negatives are incomplete (untested is not inactive), so these are
P(reported active) values, deflated in a class-dependent way.

    python code/viz/plot_rollup_network.py \
        --run data/ml/results/<fixed-model-run> \
        --output results/figures/ml/04_results_deployment_and_close_homologs/<model>_l<layer>_lr_hierarchy_closure.pdf
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

import palette as P  # noqa: E402
from calibration_source import (  # noqa: E402
    CalibrationStage,
    RollupEdge,
    load_stage,
    positive_slope_stage,
    verify_against_metrics,
)
from hierarchy import NPClassifierHierarchy, split_node_key  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

LEVELS = ("class", "superclass", "pathway")
LEVEL_TITLES = {"class": "Class", "superclass": "Superclass", "pathway": "Pathway"}
#: Vertical gap between two nodes in the same column, in row units. One row is
#: one class slot, so the class column is exactly packed and the two sparser
#: columns are spread against the same scale.
MIN_GAP = 1.0
NODE_SIZE = 62.0
#: Gap between the end of a node's label and the start of its outgoing edges,
#: in x data units. Big enough that the line does not touch the last glyph,
#: small enough that it still reads as leaving that label.
LABEL_PAD = 0.045


#: Where the bright end of plasma is cut before the ramp is reversed. The last
#: few percent of plasma is a yellow that sits below 3:1 against white, and here
#: it would land on wide edges -- an edge's width is its enzyme count, not its
#: magnitude, so the widest edge in the figure can also be one of the palest.
RAMP_BRIGHT_CLIP = 0.88

def _colorbar_step(maximum: float) -> float:
    """Choose a readable probability tick interval for the observed range."""
    for step in (0.01, 0.02, 0.05, 0.10, 0.20):
        if math.ceil(maximum / step) <= 7:
            return step
    return 0.50


def ramp_cmap():
    """The project ramp, reversed, so magnitude reads as darkness.

    Drawn the usual way round the *largest* raises would be the faintest marks
    on the page and the near-zero ones the most assertive. Reversed, a big raise
    is deep purple and a small one fades toward the paper, which is the ranking
    the eye applies to a network anyway.
    """
    ramp = P.plasma_cmap()
    return LinearSegmentedColormap.from_list(
        "plasma_clipped_r", ramp(np.linspace(0.0, RAMP_BRIGHT_CLIP, 256))
    ).reversed()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Explicit OOF run; no embedding layer is selected by default.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Explicit model/layer-specific output filename.",
    )
    parser.add_argument(
        "--edge-tsv",
        type=Path,
        default=None,
        help="Edge table (defaults to <output stem>_edges.tsv).",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="JSON sidecar (defaults to --output with a .json suffix).",
    )
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument(
        "--positive-slopes-only",
        action="store_true",
        help="draw the induced ontology after disabling nonpositive Platt maps",
    )
    return parser.parse_args()


def _sort_key(node: str, hierarchy: NPClassifierHierarchy) -> Tuple[str, str, str]:
    """Order nodes by their place in the ontology, not alphabetically.

    Grouping classes under their superclass and pathway is what keeps the
    skeleton from becoming a hairball: sibling classes end up adjacent, so their
    shared parent edge is a short fan instead of a long crossing. Ancestors used
    for ordering are the node's *true* ontology ancestors even when those are
    outside the reportable set -- an unreported parent still says where the node
    belongs.
    """
    level, name = split_node_key(node)
    ancestors = hierarchy.ancestors(node, unambiguous_only=True)
    pathway = next((split_node_key(a)[1] for a in ancestors
                    if split_node_key(a)[0] == "pathway"), name if level == "pathway" else "~")
    superclass = next((split_node_key(a)[1] for a in ancestors
                       if split_node_key(a)[0] == "superclass"),
                      name if level == "superclass" else "~")
    return (pathway, superclass, name)


def _spread(positions: Dict[str, float], order: Sequence[str]) -> Dict[str, float]:
    """Push apart nodes closer than ``MIN_GAP`` while keeping their order.

    Barycentre placement puts a superclass at the mean height of its classes,
    which is right for reading the fan but routinely collides two superclasses
    whose classes interleave. A single forward pass that only ever moves a node
    down preserves the ordering the barycentres implied.
    """
    out = dict(positions)
    for previous, current in zip(order, order[1:]):
        if out[current] < out[previous] + MIN_GAP:
            out[current] = out[previous] + MIN_GAP
    return out


def layout(stage: CalibrationStage, hierarchy: NPClassifierHierarchy) -> Dict[str, Tuple[float, float]]:
    """Layered coordinates: x by ontology level, y by ontology grouping."""
    by_level: Dict[str, List[str]] = defaultdict(list)
    for node in stage.node_names:
        by_level[split_node_key(node)[0]].append(node)
    for level in by_level:
        by_level[level].sort(key=lambda n: _sort_key(n, hierarchy))

    y: Dict[str, float] = {}
    for row, node in enumerate(by_level["class"]):
        y[node] = float(row)

    # Superclasses, then pathways, each at the barycentre of whatever it already
    # has placed below it. A node with nothing placed below keeps its rank order
    # and is slotted proportionally, so childless nodes do not all pile at zero.
    for level in ("superclass", "pathway"):
        nodes = by_level[level]
        if not nodes:
            continue
        span = max(y.values()) if y else 0.0
        raw: Dict[str, float] = {}
        for rank, node in enumerate(nodes):
            placed = [y[d] for d in stage.descendants.get(node, set()) if d in y]
            raw[node] = (
                float(np.mean(placed)) if placed
                else span * (rank + 0.5) / len(nodes)
            )
        ordered = sorted(nodes, key=lambda n: (raw[n], _sort_key(n, hierarchy)))
        y.update(_spread(raw, ordered))

    x = {"class": 0.0, "superclass": 1.0, "pathway": 2.0}
    return {node: (x[split_node_key(node)[0]], y[node]) for node in stage.node_names}


def _label_right_edges(ax, labels: Dict[str, "plt.Annotation"]) -> Dict[str, float]:
    """Where each node label ends, in data coordinates.

    Matplotlib only knows a text's extent once it has been laid out against a
    renderer, so this forces one draw and reads the boxes back. The alternative
    -- estimating widths from character counts -- gets the long chemistry names
    wrong by enough to matter, and those are exactly the rows where an edge
    starting too early runs through its own label.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    return {
        node: float(to_data.transform((text.get_window_extent(renderer).x1, 0.0))[0])
        for node, text in labels.items()
    }


def _edge_path(ax, start, end, *, curved: bool, casing: bool = False, **kwargs) -> None:
    """One edge, optionally cased so a crossing reads as a crossing.

    A level-skipping edge has to traverse the superclass column, and without a
    casing it passes straight through unrelated superclass markers and reads as
    though it terminates there. The white outline is the standard bridge
    convention and is the difference between "Fatty alcohols raised Fatty acids"
    and an apparent edge into Naphthalenes.
    """
    effects = (
        [pe.Stroke(linewidth=kwargs.get("lw", 1.0) + 2.2, foreground="white"), pe.Normal()]
        if casing
        else None
    )
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            connectionstyle=f"arc3,rad={0.26 if curved else 0.0}",
            arrowstyle="-",
            shrinkA=0,
            shrinkB=0,
            path_effects=effects,
            **kwargs,
        )
    )


def draw(stage: CalibrationStage, hierarchy: NPClassifierHierarchy, ax) -> Normalize:
    pos = layout(stage, hierarchy)
    binding = {(e.child, e.parent): e for e in stage.binding_edges}
    cmap = ramp_cmap()

    magnitudes = [e.mean_raise for e in stage.binding_edges]
    magnitudes += [v["mean_raise"] for v in stage.node_rollup.values() if v["n_raised"]]
    # Round the top of the ramp up to a whole tick so the colorbar ends on a
    # labelled mark rather than on whichever edge happened to be the largest.
    cbar_step = _colorbar_step(max(magnitudes))
    norm = Normalize(
        vmin=0.0,
        vmax=math.ceil(max(magnitudes) / cbar_step - 1e-9) * cbar_step,
    )
    width_norm = Normalize(vmin=0.0, vmax=max(e.n_enzymes for e in stage.binding_edges))

    # Limits first: the label extents below are measured through ``transData``,
    # which is only meaningful once the axes know their range.
    heights = [p[1] for p in pos.values()]
    ax.set_xlim(-0.30, 2.92)
    ax.set_ylim(max(heights) + 1.6, min(heights) - 1.9)
    ax.axis("off")

    labels = {}
    for node in stage.node_names:
        x, y = pos[node]
        stats = stage.node_rollup[node]
        raised = stats["n_raised"] > 0
        ax.scatter(
            [x], [y],
            s=NODE_SIZE,
            facecolor=cmap(norm(stats["mean_raise"])) if raised else P.ZERO_COLOR,
            edgecolor=P.INK if raised else P.FAINT_INK,
            linewidth=0.8 if raised else 0.5,
            zorder=4,
        )
        label = split_node_key(node)[1]
        if raised:
            label = f"{label}  ({stats['n_raised']})"
        labels[node] = ax.annotate(
            label,
            xy=(x, y),
            xytext=(6.5, 0),
            textcoords="offset points",
            fontsize=6.4,
            color=P.INK if raised else P.MUTED_INK,
            fontweight="bold" if raised else "normal",
            va="center",
            ha="left",
            zorder=5,
            # Edges now start at the end of a label, so a passing edge that grazes
            # a different label is the one remaining way to misread where a line
            # begins. The halo keeps the two apart.
            path_effects=[pe.Stroke(linewidth=2.0, foreground="white"), pe.Normal()],
        )

    label_end = _label_right_edges(ax, labels)

    def anchor_out(child: str, parent: str) -> Tuple[float, float]:
        """Leave from the end of the child's own label, not from a fixed gap.

        A single gap per column has to clear the longest name in that column, so
        every other edge starts in blank space with no visible tie to the name it
        came from -- and the longest names it still runs through. Starting each
        edge just past its own label, bracketed count included, makes the tie
        explicit: the line touches the text that owns it.
        """
        return (min(label_end[child] + LABEL_PAD, pos[parent][0] - 0.055), pos[child][1])

    def anchor_in(node: str) -> Tuple[float, float]:
        x, y = pos[node]
        return (x - 0.035, y)

    skipping = 0
    for child, parent in stage.skeleton:
        if (child, parent) in binding:
            continue
        curved = abs(pos[parent][0] - pos[child][0]) > 1.5
        _edge_path(ax, anchor_out(child, parent), anchor_in(parent), curved=curved,
                   color=P.RULE, lw=0.55, alpha=0.85, zorder=1)

    for edge in sorted(stage.binding_edges, key=lambda e: e.n_enzymes):
        curved = abs(pos[edge.parent][0] - pos[edge.child][0]) > 1.5
        skipping += int(curved)
        _edge_path(
            ax,
            anchor_out(edge.child, edge.parent),
            anchor_in(edge.parent),
            curved=curved,
            casing=curved,
            color=cmap(norm(edge.mean_raise)),
            lw=0.9 + 3.6 * np.sqrt(width_norm(edge.n_enzymes)),
            alpha=0.95,
            zorder=3,
        )

    for x, level in zip((0.0, 1.0, 2.0), LEVELS):
        count = sum(1 for n in stage.node_names if split_node_key(n)[0] == level)
        ax.annotate(
            f"{LEVEL_TITLES[level]}  ({count})",
            xy=(x, min(heights) - 1.35),
            fontsize=9,
            color=P.INK,
            ha="left",
            va="center",
        )
    # Below the last row, where nothing is drawn -- above the first row it runs
    # straight through the Polyamines -> Ornithine alkaloids edge.
    ax.annotate(
        "", xy=(1.55, max(heights) + 1.0), xytext=(0.02, max(heights) + 1.0),
        arrowprops=dict(arrowstyle="-|>", color=P.FAINT_INK, lw=0.9),
    )
    ax.annotate(
        "scores roll up this way",
        xy=(0.02, max(heights) + 0.55),
        fontsize=7.5, color=P.MUTED_INK, va="center", ha="left",
    )
    return norm, skipping


def main() -> None:
    args = parse_args()
    edge_tsv = args.edge_tsv or args.output.with_name(
        f"{args.output.stem}_edges.tsv"
    )
    stats_json = args.stats_json or args.output.with_suffix(".json")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": P.FONT_FAMILY})

    full_stage = load_stage(args.run, "acceptor")
    check = verify_against_metrics(full_stage)
    print(f"acceptor: reconstruction vs metrics_acceptor.json -> {check}")
    if check.get("checked") and not check.get("ok"):
        raise SystemExit("Reconstruction disagrees with the run's published metrics.")

    stage = positive_slope_stage(full_stage) if args.positive_slopes_only else full_stage

    hierarchy = NPClassifierHierarchy.from_path()
    stage_set = set(stage.node_names)
    missing_parent_edges = [
        {"child": child, "disabled_parent": parent}
        for child in stage.node_names
        for parent in hierarchy.unambiguous_parents(child)
        if parent not in stage_set
    ]

    fig = plt.figure(figsize=(11.6, 13.4))
    ax = fig.add_axes([0.030, 0.040, 0.845, 0.885])
    norm, n_skipping = draw(stage, hierarchy, ax)

    violations = stage.violations
    subset_label = "positive-slope acceptor subset" if args.positive_slopes_only else "acceptor set"
    fig.suptitle(
        f"Where hierarchy closure changes the {subset_label}",
        x=0.030, ha="left", fontsize=13, color=P.INK, y=0.986,
    )
    fig.text(
        0.030, 0.962,
        f"LOUGO@70 evaluation run ({args.run.name}); "
        f"{len(stage.node_names)} reportable nodes, {len(stage.enzyme_ids)} enzymes, "
        f"{stage.n_folds} folds.\n"
        f"{violations['violations']:,} of {violations['pairs_checked']:,} ancestor/descendant "
        f"pairs were inconsistent ({violations['violation_rate']:.1%}), raising "
        f"{int((stage.Y_rollup - stage.Y_platt > 1e-12).sum()):,} calibrated scores across "
        f"{len(stage.binding_edges)} of the {len(stage.skeleton)} ontology edges. "
        "Bracketed counts are enzymes raised at that node.\n"
        f"Pooled ECE moves from {stage.ece['cross_fitted_platt']:.4f} before closure to "
        f"{stage.ece['after_rollup']:.4f} after closure. "
        f"{len(missing_parent_edges)} immediate parent edges are absent from this induced set.",
        fontsize=8.2, color=P.MUTED_INK, ha="left", va="top", linespacing=1.7,
    )

    mappable = ScalarMappable(norm=norm, cmap=ramp_cmap())
    cbar_ax = fig.add_axes([0.888, 0.60, 0.011, 0.24])
    cbar = fig.colorbar(mappable, cax=cbar_ax)
    cbar_step = _colorbar_step(norm.vmax)
    ticks = np.arange(0.0, norm.vmax + cbar_step / 2, cbar_step)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])
    cbar.set_label("Mean raise in calibrated probability\n(over the enzymes affected)",
                   fontsize=8, color=P.INK)
    cbar.ax.tick_params(labelsize=7, color=P.MUTED_INK, labelcolor=P.INK, width=0.8)
    cbar.outline.set_visible(False)

    max_binding = max(edge.n_enzymes for edge in stage.binding_edges)
    middle_binding = max(1, int(round(max_binding / 3)))
    handles = [
        Line2D([], [], color=P.RULE, lw=0.55,
               label="ontology edge, never bound a score"),
        Line2D([], [], color=P.MUTED_INK, lw=0.9 + 3.6 * np.sqrt(1 / max_binding),
               label="binding edge, 1 enzyme"),
        Line2D([], [], color=P.MUTED_INK,
               lw=0.9 + 3.6 * np.sqrt(middle_binding / max_binding),
               label=f"binding edge, {middle_binding} enzymes"),
        Line2D([], [], color=P.MUTED_INK, lw=4.5,
               label=f"binding edge, {max_binding} enzymes"),
        Line2D([], [], ls="", marker="o", markersize=6, markerfacecolor=P.ZERO_COLOR,
               markeredgecolor=P.FAINT_INK, markeredgewidth=0.5,
               label="node the roll-up never raised"),
    ]
    if n_skipping:
        handles.append(
            Line2D([], [], color=P.MUTED_INK, lw=1.4, ls="-",
                   label=f"curved = level-skipping edge ({n_skipping})")
        )
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower right",
              bbox_to_anchor=(1.0, -0.005), labelspacing=0.55, handlelength=2.6)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".pdf", ".svg", ".png"):
        path = args.output.with_suffix(suffix)
        fig.savefig(path, dpi=args.dpi)
        written.append(path)
    plt.close(fig)

    with open(edge_tsv, "w", encoding="utf-8") as handle:
        handle.write("child\tparent\tn_enzymes_raised\tmean_raise\tmax_raise\tlevel_skipping\n")
        for edge in stage.binding_edges:
            skipping = split_node_key(edge.child)[0] == "class" and \
                split_node_key(edge.parent)[0] == "pathway"
            handle.write(
                f"{edge.child}\t{edge.parent}\t{edge.n_enzymes}\t"
                f"{edge.mean_raise:.6f}\t{edge.max_raise:.6f}\t{int(skipping)}\n"
            )

    with open(stats_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "run": str(args.run),
                "summary": stage.summary(),
                "skeleton_edges": len(stage.skeleton),
                "positive_slopes_only": bool(args.positive_slopes_only),
                "missing_parent_edges": missing_parent_edges,
                "binding_edges": [
                    {
                        "child": e.child,
                        "parent": e.parent,
                        "n_enzymes": e.n_enzymes,
                        "mean_raise": e.mean_raise,
                        "max_raise": e.max_raise,
                    }
                    for e in stage.binding_edges
                ],
                "nodes_raised": {
                    n: v for n, v in sorted(stage.node_rollup.items()) if v["n_raised"]
                },
            },
            handle,
            indent=1,
        )

    for path in written + [edge_tsv, stats_json]:
        print(f"wrote {path.resolve().relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
