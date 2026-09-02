#!/usr/bin/env python3
"""
Characterization coverage painted onto the taxonomy itself, branch by branch.

`plot_taxonomy_enzyme_distribution.py` makes the concentration argument as a
distribution: one row per clade, ranked. That flattening buys a readable bar
chart at the cost of the thing the reviewers actually asked about -- *where* on
the plant tree the evidence sits. A clade only appears there if it happens to be
the deepest resolved rank of some lineage, so Angiosperms is a row (two species
stop there) while the 193 species below it are scattered across six other rows,
and the nesting that makes "Angiosperms" a meaningful statement is gone.

This figure keeps the nesting. Every rank of the constructed taxonomy is drawn
as a node, so Angiosperms, Dicots, Monocots, Asterids and Rosids are branch
points with subtrees hanging off them, and each branch is coloured by a
continuous measure of how well characterized its subtree is.

Layout. The constructed taxonomy is rank-consistent -- every clade name occupies
exactly one CLADE column across all 219 species (the sole exception is
Bryophytes, padded across CLADE5 and CLADE4) -- so a taxon's horizontal position
is its *rank*, not its depth in the tree. Angiosperms therefore sits at one x
whichever lineage reached it, ranks read as columns, and a lineage that
terminates above the eudicot sub-clade ranks shows that as a visibly long
branch rather than as a silently promoted tip.

Tips. Orders by default (`--tip-rank`): 51 rows, which is a figure, where the
84 families are a table. Nothing else changes between the two -- the order tree
is the family tree with its last rank removed, every family rolls up into
exactly one order, and all 93 shared nodes carry identical totals -- so the
family version (`--tip-rank family`) is the same figure at more detail, not a
different claim. Where an order is one family (`Boraginales`/Boraginaceae,
`Fabales`/Fabaceae) the two are interchangeable anyway; where it is not, the
concentration inside it is what the bar hides, and the script prints the split.

Colour. `--value share` (default) is the fraction of all characterized entries
carried by that subtree. It begins at one at the root and dissipates as the tree
splits, so a one-entry clade receives one entry's visual weight rather than a
saturated colour merely because it is 1/1 characterized. `--value coverage` is
the fraction of that subtree's dataset species carrying at least one
characterized entry.
`--value density` is characterized entries per dataset species, which separates
"many species, one entry each" from "one species mined repeatedly"; its tail is
long (Brassicaceae is 31 entries from 2 species) so it is drawn on a square-root
norm. Subtree *entry count* is deliberately not offered as a colour: it is a
nested sum, so it can only decrease away from the root, and a tree coloured by
it says little more than "the root contains everything".

Branches with no characterized entry anywhere in their subtree are held off the
ramp in grey, per `palette.py` -- "none characterized" is a different statement
from "the smallest value measured", and here it is the statement the figure
exists to make.

Flows, not sectors. Every branch blends from its parent's support to its own,
and forks interpolate between child supports without borders. This removes the
hard taxonomic tiling while preserving the constructed tree. Flow thickness is
held in inches and converted per axis so it does not drift between the order and
family versions.

Bar track. Colour carries the fraction; the bars carry the count; the species
panel carries how many species stand behind it. Three quantities, no redundant
encoding, matching the distribution figure.

Example:
    python code/viz/plot_taxonomy_branch_coverage.py \
        --output results/figures/database/01_results_database_analysis/taxonomic_branch_coverage.svg

Restrict to the 337 entries that carry a sequence and are therefore evaluated:
    python code/viz/plot_taxonomy_branch_coverage.py \
        --fasta data/database/BAHDv8.pfam.fa

Expand to the family tips behind those orders:
    python code/viz/plot_taxonomy_branch_coverage.py \
        --tip-rank family
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize, PowerNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import (  # noqa: E402
    FAINT_INK,
    FONT_FAMILY,
    INK,
    MUTED_INK,
    NEUTRAL_GREY,
    RULE,
    ZERO_COLOR,
    plasma_cmap,
    plasma_middle_colors,
)

# The curated sibling order and the print forms of the internal labels are
# properties of this taxonomy, not of one figure. Imported rather than copied so
# the two tree figures can never drift into different orderings or spellings.
from plot_taxonomic_coverage_tree import (  # noqa: E402
    CLADE_ORDER,
    DISPLAY_NAMES,
    INFRASPECIFIC_RE,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data" / "database" / "BAHDv8.pfam.og.json"
DEFAULT_LINEAGES = REPO_ROOT / "data" / "orthology" / "BAHDv8_species_lineages.tsv"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "figures" / "database" / "01_results_database_analysis" / "taxonomic_branch_coverage.svg"

#: Root-to-tip clade columns. The index into this list *is* the x position of
#: anything read out of that column.
CLADE_COLUMNS = [f"CLADE{i}" for i in range(8, 0, -1)]
ORDER_RANK = len(CLADE_COLUMNS)          # 8
FAMILY_RANK = ORDER_RANK + 1             # 9
#: Ranks the tree may terminate at. Deliberately not the clade ranks: six
#: lineages stop at a clade that is an internal node elsewhere (*Iris hollandica*
#: at Monocots, *Schisandra chinensis* at Angiosperms), so a clade-tip tree
#: absorbs their entries into an internal node where no bar can carry them.
#: `plot_taxonomic_coverage_tree.py` is the clade-tip figure and pays for it with
#: explicit `, unplaced` remainder tips. Every species has an order and a family,
#: so neither of these two ranks can lose one.
TIP_RANKS = {"family": FAMILY_RANK, "order": ORDER_RANK}

CLADE_RANK = {name: i for i, name in enumerate(CLADE_ORDER)}

#: Ink for a taxon with no characterized entry. Text, not fill, so it is the
#: warning red the distribution figure already uses rather than palette.ZERO_COLOR.
ABSENT_INK = "#B03A2E"

#: An order is named only if it groups more than one family; below that the
#: family label already says everything the order label would.
MIN_FAMILIES_TO_NAME_AN_ORDER = 2

#: Shorter forms for the tree only. On a cladogram the parent node is drawn and
#: named right next to the child, so the qualifier is enough on its own and the
#: full `DISPLAY_NAMES` form would have to be dropped for want of room.
TREE_SHORT_NAMES = {
    "NonMD Angiosperms": "non-monocot/dicot",
    "Sister Eudicots": "eudicots (sister)",
    "Sister CoreEudicots": "core eudicots (sister)",
    "Sister Eurosids": "eurosids (sister)",
    "Sister Asterids": "asterids (sister)",
    "Sister Euasterids": "euasterids (sister)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--lineages", type=Path, default=DEFAULT_LINEAGES)
    parser.add_argument(
        "--fasta",
        type=Path,
        default=None,
        help=(
            "Optional. Restrict to entries with a sequence in this FASTA -- the "
            "evaluated population. Omitted, every curated entry is counted."
        ),
    )
    parser.add_argument(
        "--tip-rank",
        choices=sorted(TIP_RANKS),
        default="order",
        help="Rank the tree terminates at (default: order).",
    )
    parser.add_argument(
        "--value",
        choices=("share", "coverage", "density"),
        default="share",
        help=("Branch colour: share of all characterized entries (default), "
              "species coverage, or entries per species."),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


# -- data ----------------------------------------------------------------


def load_lineages(path: Path) -> Dict[str, Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"No rows in lineage table: {path}")
    return {row["BINOMIAL_NAME"]: row for row in rows}


def resolve_species(
    organism: str, lineages: Dict[str, Dict[str, str]]
) -> Optional[str]:
    """Map a database organism string onto a key of the lineage table."""
    if organism in lineages:
        return organism
    stripped = INFRASPECIFIC_RE.sub("", organism).strip()
    if stripped in lineages:
        return stripped
    parts = stripped.split()
    if len(parts) >= 2 and " ".join(parts[:2]) in lineages:
        return " ".join(parts[:2])
    return None


def load_entry_counts(
    database: Path, lineages: Dict[str, Dict[str, str]], fasta: Optional[Path]
) -> Tuple[Counter, List[str]]:
    """Characterized entries per species, and any organism with no lineage row."""
    with open(database, "r", encoding="utf-8") as handle:
        enzymes = json.load(handle)["enzymes"]

    if fasta is not None:
        with open(fasta, "r", encoding="utf-8") as handle:
            with_sequence = {
                line[1:].split()[0] for line in handle if line.startswith(">")
            }
        enzymes = {
            enzyme_id: record
            for enzyme_id, record in enzymes.items()
            if enzyme_id in with_sequence
        }

    counts: Counter = Counter()
    unresolved: List[str] = []
    for record in enzymes.values():
        organism = record.get("organism", "NA")
        resolved = resolve_species(organism, lineages)
        if resolved is None:
            unresolved.append(organism)
            continue
        counts[resolved] += 1
    return counts, unresolved


def lineage_steps(row: Dict[str, str], tip_rank: int) -> List[Tuple[str, int]]:
    """Root-to-tip ``(name, rank)`` steps, where rank is the source column.

    A clade carried across two adjacent CLADE columns (Bryophytes) contributes
    one node, held at the shallower of the two -- the repeat records padding,
    not a split.
    """
    steps: List[Tuple[str, int]] = []
    for rank, column in enumerate(CLADE_COLUMNS):
        value = (row.get(column) or "").strip()
        if not value or value == "NA":
            continue
        if steps and steps[-1][0] == value:
            continue
        if rank > tip_rank:
            break
        steps.append((value, rank))
    if tip_rank >= ORDER_RANK:
        steps.append((row["ORDER"], ORDER_RANK))
    if tip_rank >= FAMILY_RANK:
        steps.append((row["FAMILY"], FAMILY_RANK))
    return steps


class Node:
    """A taxon of the constructed taxonomy, positioned by rank."""

    def __init__(self, name: str, rank: int, parent: Optional["Node"]) -> None:
        self.name = name
        self.rank = rank
        self.parent = parent
        self.children: Dict[str, "Node"] = {}
        self.entries = 0
        self.sampled = 0
        self.available = 0
        self.species: Counter = Counter()
        self.dataset_entries = 0
        self.y = 0.0

    @property
    def is_tip(self) -> bool:
        return not self.children

    def sibling_key(self) -> Tuple[int, int, str]:
        # A child attaching more than one rank below its parent is a lineage
        # whose intermediate ranks were never resolved; it sorts first, ahead of
        # the sub-clades it failed to be placed in, matching the convention in
        # plot_taxonomic_coverage_tree.py.
        skipped = 0 if self.parent is not None and self.rank > self.parent.rank + 1 else 1
        return (skipped, CLADE_RANK.get(self.name, len(CLADE_RANK)), self.name)

    def ordered_children(self) -> List["Node"]:
        return sorted(self.children.values(), key=Node.sibling_key)


def classify_species(row: Dict[str, str], characterized: bool) -> str:
    """Which side of the transfer this species can stand on."""
    reference = (row.get("GENOME_DOWNLOAD") or "").strip().lower() == "yes"
    if characterized and reference:
        return BOTH
    if characterized:
        return CHARACTERIZED
    return REFERENCE if reference else NEITHER


def build_tree(
    lineages: Dict[str, Dict[str, str]], counts: Counter, tip_rank: int
) -> Node:
    """Grow the taxonomy and accumulate every subtree total on the way down.

    Every species in the table contributes to `available` whether or not it has
    a characterized entry: that contrast is what the figure is for.
    """
    root: Optional[Node] = None
    for binomial, row in lineages.items():
        steps = lineage_steps(row, tip_rank)
        if not steps:
            continue
        n = counts.get(binomial, 0)
        if root is None:
            root = Node(steps[0][0], steps[0][1], None)
        if steps[0][0] != root.name:
            # Two roots is a forest, and a forest silently rooted at whichever
            # row came first would hang one kingdom under another.
            raise ValueError(
                f"{binomial} is rooted at {steps[0][0]!r}, not {root.name!r}. "
                "The taxonomy has to be a single tree to be drawn as one."
            )
        role = classify_species(row, bool(n))
        node = root
        node.entries += n
        node.sampled += 1 if n else 0
        node.available += 1
        node.species[role] += 1
        for name, rank in steps[1:]:
            if name not in node.children:
                node.children[name] = Node(name, rank, node)
            node = node.children[name]
            node.entries += n
            node.sampled += 1 if n else 0
            node.available += 1
            node.species[role] += 1
    if root is None:
        raise ValueError("No usable lineages: every row was empty.")
    for node in walk(root):
        node.dataset_entries = root.entries
    return root


def walk(node: Node) -> List[Node]:
    """Every node, parents before children, in drawing order."""
    out = [node]
    for child in node.ordered_children():
        out.extend(walk(child))
    return out


def assign_positions(root: Node) -> List[Node]:
    """Tips take consecutive rows; an internal node centres on its children."""
    tips: List[Node] = []

    def place(node: Node) -> float:
        if node.is_tip:
            node.y = float(len(tips))
            tips.append(node)
            return node.y
        ys = [place(child) for child in node.ordered_children()]
        node.y = (min(ys) + max(ys)) / 2.0
        return node.y

    place(root)
    return tips


def family_split(
    lineages: Dict[str, Dict[str, str]], counts: Counter
) -> Dict[str, Counter]:
    """Entries per family within each order.

    At order tips the figure stops one rank above the unit the concentration
    claim is usually made in, and Solanales is not evenly Solanales: it is
    Solanaceae with a little Convolvulaceae. Reported rather than drawn, so the
    number behind a bar is available without putting 84 rows on the page.
    """
    split: Dict[str, Counter] = defaultdict(Counter)
    for binomial, row in lineages.items():
        split[row["ORDER"]][row["FAMILY"]] += counts.get(binomial, 0)
    return split


def repeated_names(nodes: Sequence[Node]) -> Dict[str, set]:
    """Names the lineage table hangs under more than one parent."""
    parents: Dict[str, set] = {}
    for node in nodes:
        if node.parent is None:
            continue
        parents.setdefault(node.name, set()).add(node.parent.name)
    return {name: seen for name, seen in parents.items() if len(seen) > 1}


def value_of(node: Node, kind: str) -> float:
    if kind == "share":
        return node.entries / node.dataset_entries if node.dataset_entries else 0.0
    if node.available == 0:
        return 0.0
    if kind == "coverage":
        return node.sampled / node.available
    return node.entries / node.available


def value_norm(kind: str, values: Sequence[float]) -> Normalize:
    if kind in ("share", "coverage"):
        # A fraction is already on its own scale; rescaling it to the observed
        # maximum would make a bright branch mean something different here than
        # in the next figure.
        return Normalize(vmin=0.0, vmax=1.0)
    # Entries per species is dominated by a two-species family holding 31
    # entries. On a linear ramp that pushes every other branch into the bottom
    # tenth, so the ramp is square-rooted -- still monotone, still anchored at
    # zero, and the colorbar carries the real numbers as ticks.
    return PowerNorm(gamma=0.5, vmin=0.0, vmax=max(values) if values else 1.0)


#: What a species is doing in the dataset, in decreasing order of evidence.
#: `GENOME_DOWNLOAD == "Yes"` is the reference-proteome set, the same test
#: `code/orthology/build_orthology_database.py` uses to decide which species can
#: contribute *uncharacterized* orthogroup members -- so this is not a property
#: of the table, it is which side of the transfer a species can stand on. A
#: clade of characterized-only species has nothing to transfer *to*; a clade of
#: reference-only species has nothing to transfer *from*.
BOTH, CHARACTERIZED, REFERENCE, NEITHER = "both", "characterized", "reference", "neither"
SPECIES_CLASSES = (BOTH, CHARACTERIZED, REFERENCE, NEITHER)
SPECIES_LABEL = {
    BOTH: "characterized + reference genome",
    CHARACTERIZED: "characterized only",
    REFERENCE: "reference genome only",
    NEITHER: "in the taxonomy only",
}

#: Two identity steps off plasma for the two characterized classes, and the
#: off-ramp neutrals for the two that carry no characterized entry -- a hollow
#: mark cannot be misread as a dim value the way a dark fill can.
_CHAR_STEPS = plasma_middle_colors(2)
SPECIES_STYLE = {
    BOTH: dict(facecolor=_CHAR_STEPS[0], edgecolor="white", linewidth=0.5),
    CHARACTERIZED: dict(facecolor=_CHAR_STEPS[1], edgecolor="white", linewidth=0.5),
    REFERENCE: dict(facecolor="white", edgecolor=MUTED_INK, linewidth=0.7),
    NEITHER: dict(facecolor=ZERO_COLOR, edgecolor=FAINT_INK, linewidth=0.5),
}

#: Above this many species a row of dots stops being countable and becomes a
#: texture, so it is drawn as one segmented box on the same axis instead. Five
#: of the 51 order tips are over it.
SPECIES_DOT_LIMIT = 12
SPECIES_DOT_SIZE = 20.0

#: Tip labels. The gap is in axes fractions, past the tip column; the floor is
#: where the name stops being readable in print and the figure needs a wider
#: page rather than a smaller font.
TIP_FONTSIZE = 6.4
MIN_TIP_FONTSIZE = 5.2
TIP_LABEL_GAP = 0.012

#: Internal names live in the gap a bold block leaves between rows, which is
#: what the row pitch below is set against.
INTERNAL_FONTSIZE = 5.3

#: Every branch and every fork is one flow of this thickness. Held in inches
#: rather than data units because the two axes are on
#: different scales -- ranks across, rows down -- so a constant thickness is only
#: constant if it is converted separately for each. It is also why the order and
#: family versions come out looking the same weight despite different row counts.
BRANCH_THICKNESS_IN = 0.098
BRANCH_EDGE_WIDTH = 0.55


def thickness_in_data(ax, inches: float) -> Tuple[float, float]:
    """``inches`` as (x, y) data-unit spans on this axis."""
    figure_width, figure_height = ax.get_figure().get_size_inches()
    position = ax.get_position()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return (
        inches * abs(x1 - x0) / (figure_width * position.width),
        inches * abs(y1 - y0) / (figure_height * position.height),
    )


VALUE_LABEL = {
    "share": "share of all characterized entries in this subtree",
    "coverage": "characterized fraction  (species with ≥1 characterized entry)",
    "density": "characterization density  (characterized entries per species)",
}


def share_cmap() -> ListedColormap:
    """Plasma support that fades into off-ramp grey near zero.

    A one-entry clade should register without looking as strongly supported as a
    large clade.  The hue remains plasma, while its opacity grows with the
    square root of global support; the colorbar uses this exact mapping.
    """
    zero = np.asarray(to_rgb(ZERO_COLOR))
    colours = []
    for value in np.linspace(0.0, 1.0, 256):
        plasma = np.asarray(plasma_cmap()(value)[:3])
        strength = np.sqrt(value)
        colours.append((*((1 - strength) * zero + strength * plasma), 1.0))
    return ListedColormap(colours, name="plasma_support_fade")


def display(name: str, *, short: bool = False) -> str:
    if short and name in TREE_SHORT_NAMES:
        return TREE_SHORT_NAMES[name]
    return DISPLAY_NAMES.get(name, name)


# -- drawing -------------------------------------------------------------


def draw_tree(
    ax,
    root: Node,
    tips: Sequence[Node],
    norm: Normalize,
    kind: str,
    cmap,
    *,
    tree_fraction: float,
    max_rank: int,
) -> List[Tuple[plt.Text, int]]:
    """Draw support as continuous, borderless flows through the taxonomy."""
    nodes = walk(root)

    # The limits have to exist before the geometry does: a rectangle's thickness
    # is in inches, and converting that to data units needs the axis span. The
    # right-hand limit is solved so the tip column lands exactly at
    # `tree_fraction` of the axis, and the labels start where the branches stop
    # however many ranks the tree happens to have.
    left = -1.0
    ax.set_xlim(left, left + (max_rank + 0.15 - left) / tree_fraction)
    ax.set_ylim(len(tips) - 0.4, -1.6)
    thick_x, thick_y = thickness_in_data(ax, BRANCH_THICKNESS_IN)

    def fill_for(value: float):
        # Zero is off the ramp: a branch with no characterized entry anywhere
        # below it is not a small measurement, it is an absence.
        return NEUTRAL_GREY if value <= 0 else cmap(norm(value))

    def horizontal_flow(x0, x1, y0, y1, value0, value1) -> None:
        # Narrow abutting strips create a vector gradient. With no borders they
        # read as one flow rather than a row of taxonomic tiles.
        steps = max(2, int(abs(x1 - x0) * 14))
        edges = np.linspace(x0, x1, steps + 1)
        values = np.linspace(value0, value1, steps)
        for left_, right_, value in zip(edges[:-1], edges[1:], values):
            ax.add_patch(Rectangle(
                (left_, y0), right_ - left_, y1 - y0,
                facecolor=fill_for(float(value)), edgecolor="none", zorder=3,
            ))

    def vertical_flow(x0, x1, children: Sequence[Node]) -> None:
        low, high = children[0].y, children[-1].y
        steps = max(2, int(abs(high - low) * 8))
        edges = np.linspace(low - thick_y / 2, high + thick_y / 2, steps + 1)
        child_y = np.asarray([child.y for child in children])
        child_value = np.asarray([value_of(child, kind) for child in children])
        centres = (edges[:-1] + edges[1:]) / 2
        values = np.interp(centres, child_y, child_value)
        for bottom, top, value in zip(edges[:-1], edges[1:], values):
            ax.add_patch(Rectangle(
                (x0, bottom), x1 - x0, top - bottom,
                facecolor=fill_for(float(value)), edgecolor="none", zorder=3,
            ))

    label_transform = blended_transform_factory(ax.transAxes, ax.transData)
    internal_labels: List[Tuple[plt.Text, float]] = []
    tip_labels: List[plt.Text] = []

    for node in nodes:
        children = node.ordered_children()
        forked = len(children) > 1
        start = node.parent.rank if node.parent is not None else -0.85
        if node.parent is not None and len(node.parent.children) > 1:
            # Start at the fork's right face rather than its centre, so the two
            # rectangles share one edge instead of overlapping by half a width.
            start += thick_x / 2
        # A node that forks stops at its fork's left face, for the same reason.
        end = node.rank - thick_x / 2 if forked else node.rank
        node_value = value_of(node, kind)
        parent_value = (value_of(node.parent, kind)
                        if node.parent is not None else node_value)
        horizontal_flow(start, end, node.y - thick_y / 2, node.y + thick_y / 2,
                        parent_value, node_value)
        if forked:
            vertical_flow(node.rank - thick_x / 2,
                          node.rank + thick_x / 2, children)

        if node.is_tip:
            tip_labels.append(
                ax.text(
                    tree_fraction + TIP_LABEL_GAP,
                    node.y,
                    display(node.name),
                    transform=label_transform,
                    ha="left",
                    va="center",
                    fontsize=TIP_FONTSIZE,
                    color=INK if node.entries else ABSENT_INK,
                    family=FONT_FAMILY,
                    zorder=5,
                )
            )
            continue
        if node.rank == ORDER_RANK and len(node.children) < MIN_FAMILIES_TO_NAME_AN_ORDER:
            continue
        # Internal names sit in the gap above the block they name, left-aligned
        # where the branch leaves its parent. Inside the block would be tidier
        # but is not available: a rank column is about half an inch, and half
        # the clade names in this taxonomy are wider than that at any size worth
        # printing. The row pitch is set so a bold block still leaves a gap the
        # name fits in; names longer than a rank overrun into the next column,
        # which is why they are collision-checked after layout.
        internal_labels.append(
            (
                ax.text(
                    start + 0.06,
                    node.y - thick_y / 2 - 0.05,
                    display(node.name, short=True),
                    ha="left",
                    va="bottom",
                    fontsize=INTERNAL_FONTSIZE,
                    color=MUTED_INK if node.entries else ABSENT_INK,
                    family=FONT_FAMILY,
                    zorder=5,
                    # A name wider than a rank column runs over the fork in the
                    # next one. Stroking the glyphs keeps it readable there
                    # without a white box breaking the bar it crosses -- the bar
                    # stays continuous, which is the whole point of drawing the
                    # tree as solid blocks.
                    path_effects=[withStroke(linewidth=1.7, foreground="white")],
                ),
                node.rank,
            )
        )

    ax.axis("off")
    return internal_labels, tip_labels


def fit_tip_labels(fig, ax, texts: Sequence[plt.Text], tree_fraction: float) -> float:
    """Shrink the tip labels until the longest one clears the bar track.

    The column left for them is a fixed share of the axis, but the longest name
    in it is not fixed: `Chlamydomonadales` at order tips, `Chlamydomonadaceae`
    at family tips. Measuring and scaling once beats a tip-rank-specific constant
    that has to be retuned whenever a name or a figure width changes.
    """
    if not texts:
        return TIP_FONTSIZE
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    available = ax.get_window_extent(renderer=renderer).width * (
        1.0 - tree_fraction - TIP_LABEL_GAP
    )
    widest = max(text.get_window_extent(renderer=renderer).width for text in texts)
    if widest <= available:
        return TIP_FONTSIZE
    size = max(MIN_TIP_FONTSIZE, TIP_FONTSIZE * available / widest)
    for text in texts:
        text.set_fontsize(size)
    return size


def drop_colliding_labels(fig, labels: Sequence[Tuple[plt.Text, int]]) -> List[str]:
    """Remove internal names that overlap one already placed.

    Whether two names collide is a rendered-text question -- it depends on the
    figure width, the string and the rank spacing -- so it is settled by
    measurement after layout. A shallower rank wins the contest: on a chain
    where a clade has a single child, the more inclusive name is the one worth
    keeping.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed: List = []
    dropped: List[str] = []
    for text, rank in sorted(labels, key=lambda item: item[1]):
        box = text.get_window_extent(renderer=renderer).expanded(1.06, 1.0)
        if any(box.overlaps(other) for other in placed):
            dropped.append(text.get_text())
            text.remove()
        else:
            placed.append(box)
    return dropped


def draw_entry_track(ax, tips: Sequence[Node]) -> None:
    values = [tip.entries for tip in tips]
    ys = [tip.y for tip in tips]

    ax.barh(
        ys,
        values,
        height=0.66,
        color=[MUTED_INK if v else RULE for v in values],
        edgecolor="none",
        zorder=3,
    )

    # Room for the longest count-and-species string past the longest bar, and no
    # more: the panel is the entry counts, not the whitespace after them.
    limit = max(values) * 1.22
    for y, value in zip(ys, values):
        # Just the count: the species panel beside this one carries how many
        # species it came from, and printing it twice would say it is two facts.
        ax.text(
            value + limit * 0.018,
            y,
            str(value) if value else "none",
            ha="left",
            va="center",
            fontsize=5.8,
            color=MUTED_INK if value else ABSENT_INK,
            family=FONT_FAMILY,
            zorder=4,
        )

    ax.set_xlim(0, limit)
    ax.set_ylim(len(tips) - 0.4, -1.6)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=6.4, colors=MUTED_INK, length=3)
    ax.set_xlabel("characterized entries", fontsize=7.0, color=MUTED_INK,
                  family=FONT_FAMILY)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color=RULE, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def draw_species_track(ax, tips: Sequence[Node]) -> int:
    """One mark per species, or one segmented box where dots stop being countable.

    A dot strip is the honest form for the counts this dataset actually has --
    most tips hold one to five species, and a reader can see "one species, and it
    is characterized" without decoding a bar. It fails on the five tips holding
    fourteen to twenty-eight, where the dots become a texture; those get a box on
    the same x scale, so a box of width 20 ends exactly where 20 dots would.
    """
    span = max(tip.available for tip in tips)
    boxed = 0
    for tip in tips:
        if tip.available <= SPECIES_DOT_LIMIT:
            offset = 0.5
            for role in SPECIES_CLASSES:
                for _ in range(tip.species[role]):
                    ax.scatter(
                        [offset], [tip.y],
                        s=SPECIES_DOT_SIZE, zorder=3,
                        color=SPECIES_STYLE[role]["facecolor"],
                        edgecolors=SPECIES_STYLE[role]["edgecolor"],
                        linewidths=SPECIES_STYLE[role]["linewidth"],
                    )
                    offset += 1.0
            continue

        boxed += 1
        left = 0.0
        for role in SPECIES_CLASSES:
            n = tip.species[role]
            if not n:
                continue
            ax.barh(
                tip.y, n, left=left, height=0.60, zorder=3,
                color=SPECIES_STYLE[role]["facecolor"],
                edgecolor=SPECIES_STYLE[role]["edgecolor"],
                linewidth=SPECIES_STYLE[role]["linewidth"],
            )
            left += n
        # Only the boxes get a number: a strip of dots is already countable, and
        # a count beside every row would bury the five that need one.
        ax.text(
            left + span * 0.03,
            tip.y,
            str(tip.available),
            ha="left", va="center", fontsize=5.8, color=MUTED_INK,
            family=FONT_FAMILY, zorder=4,
        )

    ax.set_xlim(-0.6, span * 1.16)
    ax.set_ylim(len(tips) - 0.4, -1.6)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=6.4, colors=MUTED_INK, length=3)
    ax.set_xlabel("species in the dataset", fontsize=7.0, color=MUTED_INK,
                  family=FONT_FAMILY)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color=RULE, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    legend = ax.legend(
        handles=[
            Line2D(
                [], [], linestyle="none", marker="o",
                markersize=np.sqrt(SPECIES_DOT_SIZE),
                markerfacecolor=SPECIES_STYLE[role]["facecolor"],
                markeredgecolor=SPECIES_STYLE[role]["edgecolor"],
                markeredgewidth=SPECIES_STYLE[role]["linewidth"],
                label=SPECIES_LABEL[role],
            )
            for role in SPECIES_CLASSES
        ],
        loc="upper right", frameon=False, fontsize=5.8,
        handletextpad=0.4, labelspacing=0.45, borderpad=0.0,
    )
    for text in legend.get_texts():
        text.set_color(MUTED_INK)
        text.set_family(FONT_FAMILY)
    return boxed


def main() -> None:
    args = parse_args()
    tip_rank = TIP_RANKS[args.tip_rank]

    lineages = load_lineages(args.lineages)
    counts, unresolved = load_entry_counts(args.database, lineages, args.fasta)
    if unresolved:
        # Loud rather than silent: an unmapped organism is a missing lineage row,
        # and dropping it quietly would understate a clade.
        print(f"WARNING: {len(unresolved)} organism(s) absent from the lineage table:")
        for organism in sorted(set(unresolved)):
            print(f"  {organism}")

    root = build_tree(lineages, counts, tip_rank)
    tips = assign_positions(root)
    nodes = walk(root)
    # The bar track only reaches tips, so an entry stranded on an internal node
    # would be counted in the tree's colour and nowhere in the bars -- the exact
    # failure the clade ranks are excluded for. Cheap to assert, invisible if it
    # ever happened.
    stranded = root.entries - sum(tip.entries for tip in tips)
    if stranded:
        raise ValueError(
            f"{stranded} characterized entr(y/ies) sit on internal nodes at "
            f"--tip-rank {args.tip_rank} and would be missing from the bar "
            "track. A lineage must reach a tip to be drawn."
        )
    max_rank = max(node.rank for node in nodes)
    norm = value_norm(args.value, [value_of(n, args.value) for n in nodes])
    cmap = share_cmap() if args.value == "share" else plasma_cmap()

    n_tips = len(tips)
    # The tip labels get the remaining sixth of the tree axis, which is enough
    # for the longest family name at 6.4pt and no more: any wider and a gutter
    # opens between the labels and the bars they belong to.
    tree_fraction = 0.845
    # Inches, then converted: a row has to be a fixed height whatever the tip
    # rank is, and the header has to be a fixed height whatever the row count
    # is, so the margins are computed rather than given as fractions.
    # Row pitch, not just density: a block is BRANCH_THICKNESS_IN of it and the
    # internal name has to fit in what is left, so the two are set together.
    row = 0.190
    header, footer = 1.52, 0.95
    height = row * n_tips + header + footer
    fig = plt.figure(figsize=(11.6, height))
    grid = fig.add_gridspec(
        2, 3,
        width_ratios=[2.45, 0.90, 1.05],
        height_ratios=[row * n_tips, 0.16],
        left=0.012, right=0.988,
        top=1 - header / height,
        bottom=footer / height,
        wspace=0.05, hspace=0.10,
    )
    ax_tree = fig.add_subplot(grid[0, 0])
    ax_bars = fig.add_subplot(grid[0, 1])
    ax_species = fig.add_subplot(grid[0, 2])
    # The colorbar gets its own cell. Handed `ax=ax_tree` it would take the room
    # out of the tree axis, and the tree would no longer share a row grid with
    # the bar track beside it -- every tip label would sit off its own bar.
    ax_ramp = fig.add_subplot(grid[1, 0])

    labels, tip_labels = draw_tree(
        ax_tree, root, tips, norm, args.value, cmap,
        tree_fraction=tree_fraction, max_rank=max_rank,
    )
    draw_entry_track(ax_bars, tips)
    boxed = draw_species_track(ax_species, tips)
    ax_ramp.set_position(
        [
            ax_ramp.get_position().x0,
            ax_ramp.get_position().y0,
            ax_ramp.get_position().width * tree_fraction * 0.62,
            ax_ramp.get_position().height,
        ]
    )

    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=ax_ramp,
        orientation="horizontal",
    )
    bar.set_label(VALUE_LABEL[args.value], fontsize=6.8, color=MUTED_INK,
                  family=FONT_FAMILY)
    bar.ax.tick_params(labelsize=6.2, colors=MUTED_INK, length=2)
    bar.outline.set_visible(False)
    # Matplotlib rasterizes colorbar solids by default. In an otherwise vector
    # figure that leaves one embedded bitmap, and it is the ramp -- the part a
    # reader zooms into to read a branch against.
    if bar.solids is not None:
        bar.solids.set_rasterized(False)

    n_zero_tips = sum(1 for tip in tips if tip.entries == 0)
    population = "entries with a sequence" if args.fasta else "curated entries"
    zero_branches = sum(1 for node in nodes if node.entries == 0)
    heaviest = max(tips, key=lambda tip: tip.entries)
    top_name = display(heaviest.name)
    top_share = heaviest.entries / root.entries if root.entries else 0.0
    roles = root.species
    fig.text(
        0.012, 1 - 0.36 / height,
        "Characterized BAHD entries sit on a few branches of the plant taxonomy",
        ha="left", va="top", fontsize=13, fontweight="bold",
        color=INK, family=FONT_FAMILY,
    )
    fig.text(
        0.012, 1 - 0.66 / height,
        f"{root.entries} {population} from {root.sampled} of {root.available} "
        f"species, on every rank of the constructed taxonomy rather than on its "
        f"deepest resolved one, so Angiosperms, Dicots, Monocots, Rosids and "
        f"Asterids are branch points and not rows.\n"
        f"Branches blend continuously from parent support into the {args.value} "
        f"of each subtree; borderless forks dissipate that support into their "
        f"children. "
        f"{zero_branches} of {len(nodes)} blocks are grey: no characterized "
        f"entry anywhere beneath them ({n_zero_tips} of the {n_tips} "
        f"{args.tip_rank} tips).\n"
        f"Bars carry the entry count at the tip: {top_share:.0%} of every entry "
        f"in the dataset sits on the {top_name} branch alone.\n"
        f"The right-hand panel is one mark per species, filled by which side of "
        f"a transfer that species can stand on -- {roles[BOTH]} of the "
        f"{root.available} carry both a characterized entry and a reference "
        f"genome, {roles[CHARACTERIZED]} an entry only, {roles[REFERENCE]} a "
        f"genome only. Tips of more than {SPECIES_DOT_LIMIT} species are boxed "
        f"on the same scale rather than dotted.",
        fontsize=7.4, color=MUTED_INK, family=FONT_FAMILY, va="top",
        linespacing=1.5,
    )
    fig.text(
        0.012, 0.26 / height,
        "The tree is the project's constructed taxonomy "
        "(data/orthology/BAHDv8_species_lineages.tsv), not an inferred phylogeny. "
        + (
            "Orders are named only where they carry more than one family, and an "
            if args.tip_rank == "family"
            else "An "
        )
        + "internal name is dropped where it would collide with a more inclusive "
        "one.",
        fontsize=6.4, color=FAINT_INK, family=FONT_FAMILY, va="bottom",
    )

    tip_size = fit_tip_labels(fig, ax_tree, tip_labels, tree_fraction)
    dropped = drop_colliding_labels(fig, labels)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {args.output} (+ .pdf)")
    if dropped:
        print(f"{len(dropped)} internal label(s) dropped for collision: "
              f"{', '.join(sorted(dropped))}")
    if tip_size < TIP_FONTSIZE:
        print(f"tip labels set to {tip_size:.1f}pt to clear the bar track"
              + (" -- at the readable floor, widen the figure instead"
                 if tip_size <= MIN_TIP_FONTSIZE else ""))
    repeated = repeated_names(nodes)
    if repeated:
        # Two nodes with one name is a fact about the lineage table, not about
        # the drawing: the reader sees the label twice and should be told why.
        print("NOTE: name(s) appearing under more than one parent in the table:")
        for name, parents in sorted(repeated.items()):
            print(f"  {name} under {', '.join(sorted(parents))}")
    print(
        f"{root.entries} entries · {len(nodes)} taxa · {n_tips} {args.tip_rank} tips "
        f"({n_zero_tips} with none characterized) · colour = {args.value} · "
        f"{boxed} tip(s) boxed rather than dotted"
    )
    print("species: " + " · ".join(
        f"{SPECIES_LABEL[role]} {root.species[role]}" for role in SPECIES_CLASSES
    ))
    if root.species[NEITHER]:
        # A row with no genome and no entry carries no evidence at all and still
        # inflates every "of N species" denominator. Over the full database
        # these are stale synonyms of species already in the table; under
        # --fasta the class also picks up species whose entries have no
        # sequence, which is a statement about the population, not the table.
        stranded = sorted(
            name for name, row in lineages.items()
            if classify_species(row, bool(counts.get(name))) == NEITHER
        )
        print(f"NOTE: {len(stranded)} species with neither a reference genome "
              f"nor a counted entry: {', '.join(stranded)}")
    for node in sorted(nodes, key=lambda n: (-n.entries, n.name))[:6]:
        print(
            f"  {display(node.name):<22} rank {node.rank}  {node.entries:>4} entries  "
            f"{node.sampled}/{node.available} species  "
            f"coverage {value_of(node, 'coverage'):.2f}  "
            f"density {value_of(node, 'density'):.2f}"
        )

    if args.tip_rank == "order":
        # The rank below the tips is where the concentration claim is usually
        # made, so a tip that is really one family says so here rather than
        # leaving the reader to assume the order is evenly characterized.
        split = family_split(lineages, counts)
        print("what the order tips hold, by family:")
        for tip in sorted(tips, key=lambda t: -t.entries)[:8]:
            families = split.get(tip.name, Counter())
            carried = [(f, n) for f, n in families.most_common() if n]
            share = carried[0][1] / tip.entries if tip.entries else 0.0
            print(
                f"  {display(tip.name):<16}{tip.entries:>4}  "
                + ", ".join(f"{f} {n}" for f, n in carried)
                + (f"   [{share:.0%} in one family]" if len(carried) > 1 else "")
            )


if __name__ == "__main__":
    main()
