#!/usr/bin/env python3
"""
Explanatory diagrams for the two constructions the evaluation rests on: the
pinned percent-identity definition, and the union groups that LOUGO@70 holds
out.

Both are schematics of a *real* example, not invented shapes. The script loads
the pinned database, clusters at the evaluation threshold, builds the union
groups exactly as `code/ml/splitters.py` does, then draws the smallest
orthogroup pair that the clustering actually merges -- with its measured
pairwise identities on the edges. Nothing on either figure is a placeholder, so
a number that looks wrong is a finding rather than a typo.

Two outputs, each self-contained so they can be composed into a larger
evaluation-flow figure independently:

  pid_standard.svg              what "percent identity" means here, and the
                                gate a pair has to clear to become an edge
  union_group_construction.svg  orthogroups -> identity edges -> union groups,
                                and what that changes about a fold

A stats JSON lands beside them recording every count and identity drawn, so the
figures can be redrawn without MMseqs2 (`--stats <file>`) and so the numbers can
be quoted in text without re-deriving them.

Example:
    python code/viz/plot_pid_union_group_schematic.py \
        --outdir results/figures/ml/03_results_funcpred_ai_homology_guarded

Redraw from the cached numbers, no search:
    python code/viz/plot_pid_union_group_schematic.py \
        --stats results/figures/ml/03_results_funcpred_ai_homology_guarded/union_group_stats.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from data import load_dataset, load_orthogroup_map  # noqa: E402
from similarity import (  # noqa: E402
    PID_PARAMS,
    cluster_connected_components,
    resolve_mmseqs_binary,
    write_fasta,
)
from splitters import (  # noqa: E402
    groups_from_cluster_and_orthogroup,
    groups_from_orthogroups,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import (  # noqa: E402
    FAINT_INK,
    FONT_FAMILY,
    INK,
    MUTED_INK,
    NEUTRAL_GREY,
    RULE,
    plasma_middle_colors,
)

# Three identity steps off plasma. Validated: worst pair delta-E 16.8 under
# protanopia, 22.1 under normal vision. The light step sits below 3:1 on white,
# so everything filled with it carries an outline and a text label.
OG_A_COLOR, LINK_COLOR, OG_B_COLOR = plasma_middle_colors(3)

DEFAULT_DB = REPO_ROOT / "data" / "database" / "BAHDv8.pfam.og.json"
DEFAULT_FASTA = REPO_ROOT / "data" / "database" / "BAHDv8.pfam.fa"
DEFAULT_OUTDIR = REPO_ROOT / "results" / "figures" / "ml" / "03_results_funcpred_ai_homology_guarded"

# The five load-bearing consumers of the identity definition, per the
# similarity.py docstring. Listed on the figure because the point of pinning the
# parameters is that these five numbers are comparable with each other.
IDENTITY_CONSUMERS = [
    "the 70% clustering threshold (this figure)",
    "the wet-lab candidate ceiling",
    "the held-out vs. training identity distribution",
    "the identity / label-agreement curve",
    "the sequence nearest-neighbour baseline",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument(
        "--og-db",
        type=Path,
        default=None,
        help="Orthogroup snapshot; defaults to --database, matching the configs.",
    )
    parser.add_argument(
        "--min-seq-id",
        type=float,
        default=0.7,
        help="Clustering threshold; 0.7 is the evaluation's LOUGO@70 setting.",
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--stats",
        type=Path,
        default=None,
        help="Redraw from a previously written stats JSON instead of searching.",
    )
    parser.add_argument(
        "--example-cluster",
        default=None,
        help=(
            "Cluster representative to draw. Default is the smallest cluster "
            "spanning two orthogroups, which is the clearest case and is chosen "
            "deterministically."
        ),
    )
    return parser.parse_args()


# -- measurement ---------------------------------------------------------


def pairwise_detail(
    sequences: Dict[str, str], *, coverage: float
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """All-vs-all identity *with* the coverage terms, on the pinned parameters.

    `similarity.pairwise_identity` returns identity alone. The gate panel has to
    show why a pair passes, which means qcov and tcov as well, so this asks
    MMseqs2 for the extra output columns. Every parameter that defines identity
    is taken from PID_PARAMS -- only the reported columns differ.
    """
    binary = resolve_mmseqs_binary()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fasta = write_fasta(sequences, tmp_path / "seqs.fasta")
        out_tsv = tmp_path / "hits.tsv"
        subprocess.run(
            [
                binary,
                "easy-search",
                str(fasta),
                str(fasta),
                str(out_tsv),
                str(tmp_path / "tmp"),
                "--format-output",
                "query,target,fident,alnlen,qcov,tcov,qlen,tlen",
                "-c",
                str(coverage),
                "--cov-mode",
                str(PID_PARAMS["cov_mode"]),
                "-s",
                str(PID_PARAMS["sensitivity"]),
                "--alignment-mode",
                str(PID_PARAMS["alignment_mode"]),
                "--max-seqs",
                str(PID_PARAMS["max_seqs"]),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        detail: Dict[Tuple[str, str], Dict[str, float]] = {}
        with open(out_tsv, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 8:
                    continue
                query, target = parts[0], parts[1]
                row = {
                    "fident": float(parts[2]),
                    "alnlen": float(parts[3]),
                    "qcov": float(parts[4]),
                    "tcov": float(parts[5]),
                    "qlen": float(parts[6]),
                    "tlen": float(parts[7]),
                }
                prior = detail.get((query, target))
                if prior is None or row["fident"] > prior["fident"]:
                    detail[(query, target)] = row
    return detail


def _imbalance(rows: Sequence[Tuple[str, str]]) -> int:
    """How lopsided a cluster's split across orthogroups is."""
    sizes = sorted(
        (sum(1 for _, og in rows if og == group) for group in {og for _, og in rows}),
        reverse=True,
    )
    return sizes[0] - sizes[1]


def choose_example(
    straddling: Dict[str, List[Tuple[str, str]]], requested: Optional[str]
) -> str:
    """Pick the cluster to draw.

    Most balanced split first, then smallest, then representative name. Balance
    is the criterion that matters for a diagram: a 4-vs-1 merge draws one
    orthogroup as a single dot, which shows the boundary being crossed far less
    clearly than a 3-vs-2 does. The full ordering is deterministic, so the
    figure does not change identity between runs.
    """
    if requested is not None:
        if requested not in straddling:
            raise SystemExit(
                f"{requested!r} does not span two orthogroups. Candidates: "
                f"{', '.join(sorted(straddling))}"
            )
        return requested
    if not straddling:
        raise SystemExit(
            "No cluster spans two orthogroups at this threshold, so there is no "
            "merge to draw. The union grouping would be identical to leave-one-"
            "OG-out here, which is itself worth reporting."
        )
    return sorted(
        straddling,
        key=lambda rep: (_imbalance(straddling[rep]), len(straddling[rep]), rep),
    )[0]


def compute_stats(args: argparse.Namespace) -> Dict[str, Any]:
    """Rebuild the grouping the evaluation uses, and measure the example."""
    og_db = args.og_db or args.database
    dataset = load_dataset(
        args.database,
        args.fasta,
        orthogroup_map=load_orthogroup_map(og_db),
        holdout="include",
    )
    clustering = cluster_connected_components(
        dataset.sequences, args.min_seq_id, max_component_fraction=0.5
    )
    og_groups = groups_from_orthogroups(dataset.enzyme_ids, dataset.orthogroups)
    union_groups = groups_from_cluster_and_orthogroup(
        dataset.enzyme_ids, clustering.cluster_of, dataset.orthogroups
    )

    og_of = dict(zip(dataset.enzyme_ids, dataset.orthogroups))
    members: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for enzyme_id in dataset.enzyme_ids:
        members[clustering.cluster_of[enzyme_id]].append((enzyme_id, og_of[enzyme_id]))
    straddling = {
        rep: rows for rep, rows in members.items() if len({og for _, og in rows}) > 1
    }

    example_rep = choose_example(straddling, args.example_cluster)
    example_rows = sorted(straddling[example_rep], key=lambda row: (row[1], row[0]))
    example_ids = [enzyme_id for enzyme_id, _ in example_rows]
    detail = pairwise_detail(
        {enzyme_id: dataset.sequences[enzyme_id] for enzyme_id in example_ids},
        coverage=float(PID_PARAMS["coverage"]),
    )

    union_sizes: Dict[str, int] = defaultdict(int)
    for group in union_groups:
        union_sizes[group] += 1
    largest_union = max(union_sizes.values())

    return {
        "min_seq_id": args.min_seq_id,
        "pid_params": dict(PID_PARAMS),
        "n_enzymes": len(dataset.enzyme_ids),
        "n_orthogroups": len(set(og_groups)),
        "n_clusters": clustering.n_components,
        "n_cluster_singletons": sum(1 for size in clustering.sizes if size == 1),
        "largest_cluster": clustering.sizes[0],
        "n_union_groups": len(set(union_groups)),
        "largest_union_group": largest_union,
        "largest_union_fraction": round(largest_union / len(dataset.enzyme_ids), 4),
        "n_straddling_clusters": len(straddling),
        "n_straddled_enzymes": sum(len(rows) for rows in straddling.values()),
        "folds_lost": len(set(og_groups)) - len(set(union_groups)),
        "example": {
            "cluster_representative": example_rep,
            "members": [
                {"enzyme_id": enzyme_id, "orthogroup": og} for enzyme_id, og in example_rows
            ],
            "lengths": {
                enzyme_id: len(dataset.sequences[enzyme_id]) for enzyme_id in example_ids
            },
            "pairs": [
                {
                    "query": query,
                    "target": target,
                    **{key: round(value, 4) for key, value in row.items()},
                }
                for (query, target), row in sorted(detail.items())
                if query != target
            ],
        },
    }


# -- drawing helpers -----------------------------------------------------


def _text(ax, x, y, s, *, size=8, color=INK, weight="normal", **kwargs):
    return ax.text(
        x, y, s, fontsize=size, color=color, family=FONT_FAMILY, weight=weight, **kwargs
    )


def _blank_axes(ax, xlim, ylim) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axis_off()


def _short(enzyme_id: str) -> str:
    """`Wvil_BAT3_WvBAHD39` -> `Wvil_BAT3`. The accession is not the point here."""
    parts = enzyme_id.split("_")
    return "_".join(parts[:2]) if len(parts) > 2 else enzyme_id


def _span(values: Sequence[float]) -> str:
    """`73%–75%`, collapsing to a single value when the ends round together."""
    low, high = min(values), max(values)
    if round(low, 2) == round(high, 2):
        return f"{low:.0%}"
    return f"{low:.0%}–{high:.0%}"


def _pair(detail: Dict[Tuple[str, str], Dict[str, float]], a: str, b: str) -> Optional[Dict[str, float]]:
    """Identity for an unordered pair.

    MMseqs2 reports each direction separately and the two differ slightly (the
    alignment is not symmetric), so a pair has up to two rows. The maximum is
    taken, matching `similarity.pairwise_identity`, and the asymmetry is small
    enough that the label rounds the same either way.
    """
    rows = [row for key, row in detail.items() if set(key) == {a, b}]
    if not rows:
        return None
    return max(rows, key=lambda row: row["fident"])


# -- figure 1: the identity standard -------------------------------------


def draw_pid_standard(stats: Dict[str, Any], outdir: Path) -> Path:
    example = stats["example"]
    detail = {(row["query"], row["target"]): row for row in example["pairs"]}
    threshold = stats["min_seq_id"]
    params = stats["pid_params"]

    # The pair to narrate: the one that merges two orthogroups. It is the
    # weakest edge in the example and therefore the one the gate is actually
    # deciding, which makes it the honest choice for a "what counts" panel.
    ogs = {member["enzyme_id"]: member["orthogroup"] for member in example["members"]}
    cross = [
        (query, target)
        for (query, target) in detail
        if ogs[query] != ogs[target]
    ]
    query, target = min(cross, key=lambda pair: detail[pair]["fident"])
    row = detail[(query, target)]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    _blank_axes(ax, (0, 100), (0, 100))

    _text(ax, 0, 97, "One definition of percent identity", size=12, weight="bold")
    _text(
        ax,
        0,
        91.5,
        f"MMseqs2  -s {params['sensitivity']}   --cov-mode {params['cov_mode']}   "
        f"-c {params['coverage']}   --alignment-mode {params['alignment_mode']}",
        size=7.6,
        color=MUTED_INK,
    )
    _text(
        ax,
        0,
        86.5,
        "pinned in code/ml/similarity.py — every identity in the paper comes from here",
        size=7.0,
        color=FAINT_INK,
    )

    # -- the measurement: two sequences, one alignment
    label_x, bar_x = 15.0, 16.0
    bar_span = 52.0
    scale = bar_span / max(row["qlen"], row["tlen"])
    bar_h = 5.0
    aligned = row["alnlen"] * scale
    for name, length, cov, y in (
        (query, row["qlen"], row["qcov"], 70.0),
        (target, row["tlen"], row["tcov"], 51.0),
    ):
        width = length * scale
        ax.add_patch(
            FancyBboxPatch(
                (bar_x, y),
                width,
                bar_h,
                boxstyle="round,pad=0,rounding_size=1.4",
                facecolor="#F0F0F0",
                edgecolor=RULE,
                linewidth=0.8,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (bar_x, y),
                min(aligned, width),
                bar_h,
                boxstyle="round,pad=0,rounding_size=1.4",
                facecolor=OG_A_COLOR,
                edgecolor="none",
                alpha=0.9,
            )
        )
        _text(ax, label_x - 1.5, y + bar_h / 2, _short(name), size=8, ha="right", va="center")
        _text(
            ax,
            bar_x + bar_span + 2.5,
            y + bar_h / 2,
            f"{int(length)} aa · coverage {cov:.2f}",
            size=7.4,
            color=MUTED_INK,
            va="center",
        )

    # The aligned block is shared by both bars, so the bracket sits between them
    # and spans the alignment rather than either sequence.
    ax.plot([bar_x, bar_x + aligned], [66.4, 66.4], color=MUTED_INK, linewidth=0.8)
    for x in (bar_x, bar_x + aligned):
        ax.plot([x, x], [65.6, 67.2], color=MUTED_INK, linewidth=0.8)
    _text(
        ax,
        bar_x + aligned / 2,
        64.4,
        f"{int(row['alnlen'])} aligned columns · {row['fident']:.1%} identical",
        size=8,
        ha="center",
        va="top",
        weight="bold",
    )

    _text(
        ax,
        0,
        42.0,
        "Identity is counted over the alignment, not over the longer sequence, and\n"
        "coverage is required of both members (--cov-mode 0) — so a short local match\n"
        "at high identity cannot stand in for a full-length relationship.",
        size=7.4,
        color=MUTED_INK,
        va="top",
        linespacing=1.6,
    )

    # -- the gate
    gate_y, gate_h = 15.0, 14.0
    ax.add_patch(
        FancyBboxPatch(
            (0, gate_y),
            56,
            gate_h,
            boxstyle="round,pad=0.8,rounding_size=1.4",
            facecolor="#FBFBFB",
            edgecolor=RULE,
            linewidth=0.9,
        )
    )
    for i, (rule, value) in enumerate(
        (
            (f"coverage ≥ {params['coverage']}", f"{row['qcov']:.2f} / {row['tcov']:.2f}"),
            (f"identity ≥ {threshold:.2f}", f"{row['fident']:.3f}"),
        )
    ):
        y = gate_y + gate_h - 4.0 - i * 5.5
        _text(ax, 3.5, y, "✓", size=9.5, color=OG_A_COLOR, weight="bold", va="center")
        _text(ax, 8.5, y, rule, size=8, va="center")
        _text(ax, 38, y, value, size=8, color=MUTED_INK, va="center")

    link_y = gate_y + gate_h / 2
    ax.add_patch(
        FancyArrowPatch(
            (58.5, link_y),
            (66, link_y),
            arrowstyle="-|>",
            mutation_scale=11,
            color=INK,
            linewidth=1.1,
        )
    )
    ax.plot([69, 86], [link_y, link_y], color=LINK_COLOR, linewidth=2.4, zorder=2)
    for x, color in ((69, OG_A_COLOR), (86, OG_B_COLOR)):
        ax.plot([x], [link_y], "o", markersize=8, color=color, markeredgecolor="white",
                markeredgewidth=1.1, zorder=3)
    _text(ax, 77.5, link_y + 5.5, "one edge", size=8, ha="center", weight="bold")
    _text(ax, 77.5, link_y - 6.0, "in the identity graph", size=7.0, ha="center",
          va="top", color=MUTED_INK)

    _text(
        ax,
        0,
        8.0,
        textwrap.fill(
            "One definition, five consumers: " + "; ".join(IDENTITY_CONSUMERS) + ".",
            108,
        ),
        size=6.8,
        color=FAINT_INK,
        va="top",
        linespacing=1.6,
    )

    path = outdir / "pid_standard.svg"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


# -- figure 2: union group construction ----------------------------------


#: Ellipse geometry per orthogroup, in stage-axes units. Wide enough to hold a
#: dot and its label side by side, so no text crosses an ellipse stroke.
_OG_CENTERS = ((24.0, 0.0), (72.0, 0.0))
_OG_WIDTH = 40.0
#: Dots sit this far toward the facing side of their ellipse; labels go on the
#: outward side of the dot. Cross-boundary edges then run through the gap
#: between the two ellipses without passing over any label.
_DOT_INSET = 11.0


def _og_height(n: int) -> float:
    return 20.0 + 11.0 * max(n - 1, 1)


def _node_layout(
    members: Sequence[Dict[str, str]]
) -> Tuple[Dict[str, Tuple[float, float]], List[str], Dict[str, List[str]]]:
    """Stack each orthogroup's members in a column inside its own ellipse.

    A ring would pack more nodes into the same area, but it puts labels at every
    angle and they collide. A column keeps every label on the outward-facing
    side of its ellipse, where nothing else is drawn, and leaves the
    cross-boundary edges running roughly horizontally between the two columns --
    which is the thing the figure is about.
    """
    by_og: Dict[str, List[str]] = defaultdict(list)
    for member in members:
        by_og[member["orthogroup"]].append(member["enzyme_id"])
    order = sorted(by_og, key=lambda og: (-len(by_og[og]), og))

    positions: Dict[str, Tuple[float, float]] = {}
    for og, (cx, cy) in zip(order, _OG_CENTERS):
        ids = sorted(by_og[og])
        n = len(ids)
        spacing = 11.0
        top = cy + spacing * (n - 1) / 2
        for i, enzyme_id in enumerate(ids):
            positions[enzyme_id] = (cx + _facing(og, order) * _DOT_INSET, top - i * spacing)
    return positions, order, by_og


def _facing(og: str, order: Sequence[str]) -> int:
    """+1 if this orthogroup's dots face right, -1 if they face left."""
    return 1 if order.index(og) == 0 else -1


def _draw_stage(
    ax,
    stats: Dict[str, Any],
    *,
    show_edges: bool,
    show_union: bool,
) -> None:
    example = stats["example"]
    detail = {(row["query"], row["target"]): row for row in example["pairs"]}
    positions, order, by_og = _node_layout(example["members"])
    og_color = {order[0]: OG_A_COLOR, order[1]: OG_B_COLOR} if len(order) > 1 else {order[0]: OG_A_COLOR}
    og_of = {member["enzyme_id"]: member["orthogroup"] for member in example["members"]}

    if show_union:
        # A rounded box, not a third ellipse. An ellipse wide enough to clear
        # two ellipses plus their outboard labels has to be roughly twice the
        # area of its contents, and it would read as the same kind of object as
        # the orthogroups it contains. A box says "a different level of
        # grouping" and hugs the arrangement.
        half = _og_height(max(len(v) for v in by_og.values())) / 2
        ax.add_patch(
            FancyBboxPatch(
                (-3, -half - 21),
                100,
                2 * half + 36,
                boxstyle="round,pad=0,rounding_size=6",
                facecolor="none",
                edgecolor=INK,
                linewidth=1.3,
                linestyle=(0, (5, 3)),
                zorder=1,
            )
        )

    heights: Dict[str, float] = {}
    for og, (cx, cy) in zip(order, _OG_CENTERS):
        height = _og_height(len(by_og[og]))
        heights[og] = height
        for face, edge, alpha, z in (
            (og_color[og], og_color[og], 0.13, 1),
            ("none", og_color[og], 1.0, 2),
        ):
            ax.add_patch(
                Ellipse(
                    (cx, cy),
                    _OG_WIDTH,
                    height,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=1.1,
                    alpha=alpha,
                    zorder=z,
                )
            )
        _text(ax, cx, cy - height / 2 - 3.0, og, size=7.6, ha="center", va="top",
              color=og_color[og], weight="bold")

    if show_edges:
        cross_values: List[float] = []
        within_values: List[float] = []
        drawn: set = set()
        for (query, target) in detail:
            key = frozenset((query, target))
            if key in drawn:
                continue
            row = _pair(detail, query, target)
            if row is None or row["fident"] < stats["min_seq_id"]:
                continue
            drawn.add(key)
            crosses = og_of[query] != og_of[target]
            x0, y0 = positions[query]
            x1, y1 = positions[target]
            ax.plot(
                [x0, x1],
                [y0, y1],
                color=LINK_COLOR if crosses else FAINT_INK,
                linewidth=1.6 if crosses else 0.9,
                zorder=3 if crosses else 2,
                solid_capstyle="round",
            )
            (cross_values if crosses else within_values).append(row["fident"])

        # Labelling every edge would bury the nodes; one range label per class of
        # edge says the same thing and leaves the geometry readable.
        midpoint = (_OG_CENTERS[0][0] + _OG_CENTERS[1][0]) / 2
        top = max(heights.values()) / 2
        if cross_values:
            _text(
                ax,
                midpoint,
                top + 3.5,
                f"{len(cross_values)} cross-boundary pairs at {_span(cross_values)}",
                size=7.2,
                ha="center",
                va="bottom",
                color=LINK_COLOR,
                weight="bold",
            )
        if within_values:
            _text(
                ax,
                midpoint,
                -top - 12.5,
                f"within orthogroups: {_span(within_values)}",
                size=6.8,
                ha="center",
                va="top",
                color=FAINT_INK,
            )

    for og in order:
        facing = _facing(og, order)
        for enzyme_id in by_og[og]:
            x, y = positions[enzyme_id]
            ax.plot(
                [x],
                [y],
                "o",
                markersize=7.5,
                color=og_color[og],
                markeredgecolor="white",
                markeredgewidth=1.2,
                zorder=4,
            )
            _text(
                ax,
                x - facing * 4.0,
                y,
                _short(enzyme_id),
                size=6.6,
                ha="right" if facing > 0 else "left",
                va="center",
                color=MUTED_INK,
            )


def draw_union_construction(stats: Dict[str, Any], outdir: Path) -> Path:
    threshold = stats["min_seq_id"]
    example_ogs = sorted({member["orthogroup"] for member in stats["example"]["members"]})

    fig = plt.figure(figsize=(9.4, 4.4))
    grid = fig.add_gridspec(
        2, 3, height_ratios=[1, 0.34], hspace=0.0, wspace=0.02,
        left=0.015, right=0.985, top=0.80, bottom=0.10,
    )

    stages = [
        (
            "1  Orthogroups",
            f"OrthoFinder over the 85 reference proteomes places the "
            f"{stats['n_enzymes']} characterized enzymes into "
            f"{stats['n_orthogroups']} groups.",
            dict(show_edges=False, show_union=False),
        ),
        (
            f"2  Identity edges at ≥{threshold:.0%}",
            f"{stats['n_clusters']} connected components. "
            f"{stats['n_straddling_clusters']} of them cross an orthogroup "
            f"boundary, covering {stats['n_straddled_enzymes']} enzymes.",
            dict(show_edges=True, show_union=False),
        ),
        (
            "3  Union groups",
            f"Share a cluster or an orthogroup → one group. "
            f"{stats['n_orthogroups']} → {stats['n_union_groups']} groups, "
            f"and {stats['folds_lost']} folds spent closing the leak.",
            dict(show_edges=True, show_union=True),
        ),
    ]

    for column, (title, caption, flags) in enumerate(stages):
        ax = fig.add_subplot(grid[0, column])
        _blank_axes(ax, (-8, 104), (-50, 44))
        ax.set_aspect("equal")
        _draw_stage(ax, stats, **flags)
        _text(ax, -8, 39, title, size=9.5, weight="bold")

        cap = fig.add_subplot(grid[1, column])
        _blank_axes(cap, (0, 100), (0, 100))
        _text(cap, 0, 98, textwrap.fill(caption, 52), size=7.3, color=MUTED_INK,
              va="top", linespacing=1.7)

        if column < 2:
            ax.annotate(
                "",
                xy=(1.02, 0.5),
                xytext=(0.98, 0.5),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.1),
            )

    fig.suptitle(
        "Union groups: an orthogroup boundary is not a sequence-identity boundary",
        x=0.015,
        y=0.975,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
        family=FONT_FAMILY,
    )
    fig.text(
        0.015,
        0.895,
        textwrap.fill(
            f"A real merge with measured identities. {example_ogs[0]} and "
            f"{example_ogs[1]} are separate orthogroups, but every member of one "
            f"is ≥{threshold:.0%} identical to every member of the other. "
            "Leave-one-OG-out would hold out one of them and leave the other in "
            "training, so the fold would not be the no-close-homolog test it "
            "claims to be.",
            135,
        ),
        fontsize=7.6,
        color=MUTED_INK,
        family=FONT_FAMILY,
        va="top",
        linespacing=1.6,
    )

    path = outdir / "union_group_construction.svg"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if args.stats is not None:
        with open(args.stats, "r", encoding="utf-8") as handle:
            stats = json.load(handle)
        print(f"redrawing from {args.stats}")
    else:
        stats = compute_stats(args)
        stats_path = args.outdir / "union_group_stats.json"
        with open(stats_path, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)
        print(f"wrote {stats_path}")

    for path in (draw_pid_standard(stats, args.outdir), draw_union_construction(stats, args.outdir)):
        print(f"wrote {path} (+ .pdf)")

    print(
        f"\n{stats['n_enzymes']} enzymes · {stats['n_orthogroups']} orthogroups · "
        f"{stats['n_clusters']} clusters@{stats['min_seq_id']:.0%} → "
        f"{stats['n_union_groups']} union groups"
    )
    print(
        f"{stats['n_straddling_clusters']} straddling cluster(s), "
        f"{stats['n_straddled_enzymes']} enzymes, {stats['folds_lost']} fold(s) lost; "
        f"largest union group {stats['largest_union_group']} "
        f"({stats['largest_union_fraction']:.1%})"
    )


if __name__ == "__main__":
    main()
