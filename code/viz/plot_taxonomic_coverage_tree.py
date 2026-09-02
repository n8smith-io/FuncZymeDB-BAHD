#!/usr/bin/env python3
"""
Plot the taxonomic distribution of characterized BAHD entries on the constructed
taxonomy.

Answers R2/R3 minor comment #2: the species list spans land-plant diversity, but
the density of characterized entries across that span is strongly skewed. This
panel complements Fig. 1A by making the skew visible instead of asserting
breadth.

The tree is the project's own constructed taxonomy
(`data/orthology/BAHDv8_species_lineages.tsv`), not an inferred phylogeny. Each
species carries a nested lineage CLADE8 -> CLADE1 -> ORDER -> FAMILY, where the
trailing CLADE fields are NA for lineages that terminate above the eudicot
sub-clade ranks. Tips are therefore the *deepest non-NA clade* of each species
rather than a fixed rank: 25 tips, all labellable at print size, where the
family level (84) and order level (50) are not.

Two tracks are aligned to the tips:

  1. characterized enzymes assigned to that clade, and
  2. species sampled (>=1 characterized enzyme) out of species available in the
     dataset.

Track 2 carries the reviewer's point. A clade can look well covered in track 1
while resting on very few species -- Malvids draws 39 enzymes from 7 of its 15
available species, 31 of them from Arabidopsis alone -- and clades with zero
characterized entries are breadth the dataset claims but has no functional
evidence behind.

Example:
    python code/viz/plot_taxonomic_coverage_tree.py \
        --database data/database/BAHDv8.json \
        --lineages data/orthology/BAHDv8_species_lineages.tsv \
        --output results/figures/database/01_results_database_analysis/taxonomic_coverage_tree.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory


FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]

# Sequential ink on a single measure: enzyme count. The species-coverage track
# reuses the same hue at reduced weight so the two tracks read as one encoding.
BAR_COLOR = "#1668b0"
COVERED_COLOR = "#1668b0"
UNCOVERED_COLOR = "#d9d9d9"
ZERO_COLOR = "#c0392b"
TREE_COLOR = "#4d4d4d"
MUTED_INK = "#4d4d4d"
FAINT_INK = "#8c8c8c"

CLADE_COLUMNS = [f"CLADE{i}" for i in range(8, 0, -1)]

# Reading order for sibling clades: root-to-tip evolutionary order where the
# constructed taxonomy implies one, so the cladogram is not alphabetised.
# Names absent here sort alphabetically after those present.
CLADE_ORDER = [
    "Archaeplastida",
    "Viridiplantae",
    "Green algae",
    "Chlorophyta",
    "Clorophytic algae",
    "Charophyta",
    "Streptophytic algae",
    "Embryophytes",
    "Bryophytes",
    "Anthocerotophyta",
    "Marchantiophyta",
    "Bryophyta",
    "Tracheophytes",
    "Lycophytes",
    "Lycophyta",
    "Ferns",
    "Polypodiophyta",
    "Gymnosperms",
    "Pinophyta",
    "Angiosperms",
    "Basal Angiosperms",
    "NonMD Angiosperms",
    "Magnoliids",
    "Monocots",
    "Basal Monocots",
    "Lilioids",
    "Commelinids",
    "Dicots",
    "Basal Eudicots",
    "Sister Eudicots",
    "Sister CoreEudicots",
    "Superasterids",
    "Rosids",
    "Sister Eurosids",
    "Fabids",
    "Malvids",
    "Asterids",
    "Sister Asterids",
    "Campanulids",
    "Sister Euasterids",
    "Lamiids",
]
CLADE_RANK = {name: i for i, name in enumerate(CLADE_ORDER)}

# Print-readable forms of the internal taxonomy labels. Only presentation --
# the underlying lineage table is not rewritten.
DISPLAY_NAMES = {
    "Sister Eudicots": "Eudicots (sister)",
    "Sister CoreEudicots": "Core eudicots (sister)",
    "Sister Eurosids": "Eurosids (sister)",
    "Sister Asterids": "Asterids (sister)",
    "Sister Euasterids": "Euasterids (sister)",
    "Clorophytic algae": "Chlorophytic algae",
    "NonMD Angiosperms": "Angiosperms (non-monocot/dicot)",
}

# Families the reviewer named, called out on their parent tip rather than
# plotted as 84 separate tips.
CALLOUT_FAMILIES = ["Solanaceae", "Poaceae", "Brassicaceae", "Asteraceae"]

# Some lineages terminate at a clade name that is an internal node elsewhere in
# the taxonomy -- Iris hollandica stops at "Monocots" while Commelinids and
# Lilioids sit below that same node. Those species get an explicit remainder tip
# so their enzymes stay in the figure instead of vanishing into the internal
# node, which would silently drop them from every bar.
UNPLACED_SUFFIX = " (unplaced)"

# Species epithet qualifiers below the binomial. The lineage table is curated at
# the species level, so infraspecific entries resolve to their parent binomial.
INFRASPECIFIC_RE = re.compile(r"\s+(?:subsp\.|ssp\.|var\.|f\.|cv\.)\s+.*$")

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
        "--database",
        default="data/database/BAHDv8.json",
        type=Path,
        help="Enzyme database JSON; characterized entries are read from 'enzymes'.",
    )
    parser.add_argument(
        "--lineages",
        default="data/orthology/BAHDv8_species_lineages.tsv",
        type=Path,
        help="Constructed taxonomy table (BINOMIAL_NAME + ORDER/FAMILY/CLADE1-8).",
    )
    parser.add_argument(
        "--output",
        default="results/figures/database/01_results_database_analysis/taxonomic_coverage_tree.pdf",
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


def display(name: str) -> str:
    if name.endswith(UNPLACED_SUFFIX):
        base = name[: -len(UNPLACED_SUFFIX)]
        return f"{DISPLAY_NAMES.get(base, base)}, unplaced"
    return DISPLAY_NAMES.get(name, name)


def load_lineages(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"No rows in lineage table: {path}")
    return {row["BINOMIAL_NAME"]: row for row in rows}


def load_enzyme_counts(path: Path) -> Counter[str]:
    with path.open() as handle:
        enzymes = json.load(handle)["enzymes"]
    return Counter(record["organism"] for record in enzymes.values())


def resolve_species(name: str, lineages: dict[str, dict[str, str]]) -> str | None:
    """Map a database organism string onto a row of the lineage table."""
    if name in lineages:
        return name
    # Infraspecific names ("Cistus creticus subsp. creticus") are curated at the
    # parent binomial, which is the rank every tip in this figure sits above.
    stripped = INFRASPECIFIC_RE.sub("", name).strip()
    if stripped in lineages:
        return stripped
    return None


def lineage_path(row: dict[str, str]) -> list[str]:
    """Root-to-tip clade path, dropping NA levels and consecutive repeats.

    A clade name may be carried across two adjacent CLADE columns (Bryophytes
    occupies both CLADE5 and CLADE4), which would otherwise create a
    zero-information internal node.
    """
    path: list[str] = []
    for column in CLADE_COLUMNS:
        value = (row.get(column) or "").strip()
        if not value or value == "NA":
            continue
        if path and path[-1] == value:
            continue
        path.append(value)
    return path


def sibling_key(name: str) -> tuple[int, str]:
    base = name[: -len(UNPLACED_SUFFIX)] if name.endswith(UNPLACED_SUFFIX) else name
    # An unplaced remainder sorts first among its siblings, before the resolved
    # sub-clades it failed to be assigned to.
    return (CLADE_RANK.get(base, len(CLADE_RANK)), 0 if name != base else 1, name)


class Node:
    """A node of the constructed-taxonomy cladogram."""

    def __init__(self, name: str, depth: int) -> None:
        self.name = name
        self.depth = depth
        self.children: dict[str, "Node"] = {}
        self.y: float = 0.0

    @property
    def is_tip(self) -> bool:
        return not self.children

    def ordered_children(self) -> list["Node"]:
        return [self.children[k] for k in sorted(self.children, key=sibling_key)]


def build_tree(paths: list[list[str]]) -> Node:
    root = Node(paths[0][0], 0)
    for path in paths:
        node = root
        for depth, name in enumerate(path[1:], start=1):
            if name not in node.children:
                node.children[name] = Node(name, depth)
            node = node.children[name]
    return root


def assign_positions(root: Node) -> list[Node]:
    """Depth-first tip ordering; internal nodes centre on their children."""
    tips: list[Node] = []

    def walk(node: Node) -> float:
        if node.is_tip:
            node.y = float(len(tips))
            tips.append(node)
            return node.y
        ys = [walk(child) for child in node.ordered_children()]
        node.y = (min(ys) + max(ys)) / 2.0
        return node.y

    walk(root)
    return tips


def summarise(
    counts: Counter[str],
    lineages: dict[str, dict[str, str]],
) -> tuple[dict[str, dict], list[list[str]], list[str]]:
    """Aggregate enzymes and species onto each terminal clade of the taxonomy."""
    enzymes: Counter[str] = Counter()
    sampled: dict[str, set[str]] = defaultdict(set)
    available: dict[str, set[str]] = defaultdict(set)
    families: dict[str, Counter[str]] = defaultdict(Counter)
    unresolved: list[str] = []

    raw = {name: lineage_path(row) for name, row in lineages.items()}
    raw = {name: path for name, path in raw.items() if path}

    # A name used at a non-final position anywhere is an internal node, so any
    # lineage ending on it needs an explicit remainder tip beneath it.
    internal = {name for path in raw.values() for name in path[:-1]}

    def tip_path(path: list[str]) -> list[str]:
        if path[-1] in internal:
            return path + [path[-1] + UNPLACED_SUFFIX]
        return path

    paths: dict[str, list[str]] = {}

    # Every species in the table contributes to "available", whether or not it
    # has a characterized entry -- that contrast is the point of the panel.
    for name, path in raw.items():
        full = tip_path(path)
        paths.setdefault(full[-1], full)
        available[full[-1]].add(name)

    for organism, n in counts.items():
        resolved = resolve_species(organism, lineages)
        if resolved is None or resolved not in raw:
            unresolved.append(organism)
            continue
        tip = tip_path(raw[resolved])[-1]
        enzymes[tip] += n
        sampled[tip].add(resolved)
        families[tip][lineages[resolved]["FAMILY"]] += n

    stats = {
        tip: {
            "enzymes": enzymes.get(tip, 0),
            "sampled": len(sampled.get(tip, ())),
            "available": len(available[tip]),
            "families": families.get(tip, Counter()),
        }
        for tip in available
    }
    return stats, [paths[tip] for tip in sorted(paths)], unresolved


def draw_tree(
    ax: plt.Axes,
    root: Node,
    tips: list[Node],
    max_depth: int,
    stats: dict[str, dict],
) -> None:
    # Tip labels live in this panel, right-aligned against the bar axis, so the
    # tree is confined to the left fraction of the axis and the labels get the
    # remainder without colliding with it.
    tree_fraction = 0.42
    label_transform = blended_transform_factory(ax.transAxes, ax.transData)

    def walk(node: Node) -> None:
        if node.is_tip:
            # Extend every tip to a common depth so the labels align, which is
            # the standard reading of a cladogram with no branch lengths.
            if node.depth < max_depth:
                ax.plot(
                    [node.depth, max_depth],
                    [node.y, node.y],
                    color=TREE_COLOR,
                    linewidth=0.9,
                    linestyle=(0, (1, 2)),
                    zorder=2,
                )
            return
        children = node.ordered_children()
        ys = [child.y for child in children]
        ax.plot(
            [node.depth + 1, node.depth + 1],
            [min(ys), max(ys)],
            color=TREE_COLOR,
            linewidth=1.1,
            zorder=2,
        )
        for child in children:
            ax.plot(
                [node.depth + 1, child.depth],
                [child.y, child.y],
                color=TREE_COLOR,
                linewidth=1.1,
                zorder=2,
            )
            walk(child)
        # Internal labels run vertically alongside the connector: the clades
        # that need naming are the deep ones, and those are exactly the ones
        # with the vertical span to hold rotated text.
        span = max(ys) - min(ys)
        if len(children) > 1 and len(display(node.name)) * 0.30 <= span + 0.6:
            ax.text(
                node.depth + 0.80,
                node.y,
                display(node.name),
                ha="center",
                va="center",
                rotation=90,
                fontsize=6.4,
                color=FAINT_INK,
                zorder=4,
            )

    ax.plot([0, 1], [root.y, root.y], color=TREE_COLOR, linewidth=1.1, zorder=2)
    walk(root)

    for tip in tips:
        has_entries = stats[tip.name]["enzymes"] > 0
        ax.text(
            tree_fraction + 0.02,
            tip.y,
            display(tip.name),
            transform=label_transform,
            ha="left",
            va="center",
            fontsize=8.2,
            color="black" if has_entries else ZERO_COLOR,
            zorder=4,
        )

    ax.set_xlim(-0.15, (max_depth + 0.05) / tree_fraction)
    ax.set_ylim(len(tips) + 1.4, -1.4)
    ax.axis("off")
    ax.text(
        0,
        -1.15,
        "A  Constructed taxonomy",
        ha="left",
        va="center",
        fontsize=10,
        color="black",
    )


def draw_enzyme_track(ax: plt.Axes, tips: list[Node], stats: dict[str, dict]) -> None:
    total = sum(stats[t.name]["enzymes"] for t in tips)
    values = [stats[t.name]["enzymes"] for t in tips]
    ys = [t.y for t in tips]
    colors = [BAR_COLOR if v else UNCOVERED_COLOR for v in values]

    ax.barh(ys, values, height=0.62, color=colors, zorder=3)

    # Family callouts get their own right-hand column rather than sitting inside
    # the bar: the families that dominate a clade are not always in clades with
    # a bar long enough to hold the text.
    limit = max(values) * 1.85
    callout_transform = blended_transform_factory(ax.transAxes, ax.transData)

    for tip, y, value in zip(tips, ys, values):
        share = f"{value}  ({100 * value / total:.1f}%)" if value else "0"
        ax.text(
            value + limit * 0.015,
            y,
            share,
            ha="left",
            va="center",
            fontsize=7.4,
            color=MUTED_INK if value else ZERO_COLOR,
            zorder=4,
        )
        # Name the family that drives the clade's count where one dominates.
        top = [
            (fam, n)
            for fam, n in stats[tip.name]["families"].most_common(2)
            if fam in CALLOUT_FAMILIES and n >= 20
        ]
        if top:
            ax.text(
                0.765,
                y,
                "  ".join(f"{fam} {n}" for fam, n in top),
                transform=callout_transform,
                ha="left",
                va="center",
                fontsize=6.8,
                style="italic",
                color=MUTED_INK,
                zorder=5,
            )

    ax.set_xlim(0, limit)
    ax.set_ylim(len(tips) + 1.4, -1.4)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Characterized enzymes", fontsize=9)
    ax.text(
        0,
        -1.15,
        "B  Characterized entries",
        ha="left",
        va="center",
        fontsize=10,
        color="black",
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.grid(True, axis="x", color="#BDBDBD", linewidth=0.7, alpha=0.5)
    ax.set_axisbelow(True)


def draw_species_track(ax: plt.Axes, tips: list[Node], stats: dict[str, dict]) -> None:
    ys = [t.y for t in tips]
    available = [stats[t.name]["available"] for t in tips]
    sampled = [stats[t.name]["sampled"] for t in tips]

    ax.barh(ys, available, height=0.62, color=UNCOVERED_COLOR, zorder=3)
    ax.barh(ys, sampled, height=0.62, color=COVERED_COLOR, zorder=4)

    limit = max(available) * 1.42
    for y, have, total_sp in zip(ys, sampled, available):
        ax.text(
            total_sp + limit * 0.02,
            y,
            f"{have}/{total_sp}",
            ha="left",
            va="center",
            fontsize=7.4,
            color=MUTED_INK if have else ZERO_COLOR,
            zorder=5,
        )

    ax.set_xlim(0, limit)
    ax.set_ylim(len(tips) + 1.4, -1.4)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Species", fontsize=9)
    ax.text(
        0,
        -1.15,
        "C  Species coverage",
        ha="left",
        va="center",
        fontsize=10,
        color="black",
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.grid(True, axis="x", color="#BDBDBD", linewidth=0.7, alpha=0.5)
    ax.set_axisbelow(True)

    legend = ax.legend(
        handles=[
            Patch(facecolor=COVERED_COLOR, label="with >=1 characterized enzyme"),
            Patch(facecolor=UNCOVERED_COLOR, label="in dataset, none characterized"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=7.2,
        borderpad=0.6,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_alpha(1.0)


def main() -> None:
    args = parse_args()
    lineages = load_lineages(args.lineages)
    counts = load_enzyme_counts(args.database)
    stats, paths, unresolved = summarise(counts, lineages)

    if unresolved:
        # Loud rather than silent: an unmapped organism is a missing lineage row
        # and would otherwise vanish from the totals.
        print(f"WARNING: {len(unresolved)} organism(s) absent from the lineage table:")
        for name in sorted(unresolved):
            print(f"  {name} ({counts[name]} enzyme(s))")

    root = build_tree(paths)
    tips = assign_positions(root)
    max_depth = max(len(p) for p in paths) - 1

    n_tips = len(tips)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11.5, 0.34 * n_tips + 2.0),
        gridspec_kw={"width_ratios": [1.30, 1.75, 0.80], "wspace": 0.10},
    )
    draw_tree(axes[0], root, tips, max_depth, stats)
    draw_enzyme_track(axes[1], tips, stats)
    draw_species_track(axes[2], tips, stats)

    n_enzymes = sum(s["enzymes"] for s in stats.values())
    n_sampled = sum(s["sampled"] for s in stats.values())
    n_available = sum(s["available"] for s in stats.values())
    n_zero = sum(1 for t in tips if stats[t.name]["enzymes"] == 0)
    fig.text(
        0.5,
        0.012,
        f"{n_enzymes:,} characterized enzymes from {n_sampled} of {n_available} "
        f"species, on {n_tips} terminal clades of the constructed taxonomy "
        f"({n_zero} with no characterized entry, in red). Tips are the deepest "
        "resolved clade of each lineage and italics name the dominant family; "
        "the tree is a taxonomy, not an inferred phylogeny.",
        ha="center",
        va="bottom",
        fontsize=8,
        color=MUTED_INK,
    )

    fig.tight_layout(rect=(0, 0.035, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".svg")):
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
