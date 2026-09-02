#!/usr/bin/env python3
"""
Where the characterized BAHD entries actually sit on the taxonomy.

Answers the reviewers' point that the dataset's taxonomic *breadth* and its
characterization *density* are two different claims: the species list spans land
plants, but the entries pile up in a handful of families, Solanaceae above all.
`plot_taxonomic_coverage_tree.py` makes the same argument on the cladogram; this
figure makes it as a distribution, so the concentration can be quoted as a
number rather than eyeballed off a tree.

Panel A — one row per clade, ordered by characterized entries. Each row is
segmented by family, and the segment fill is the plasma ramp on that family's
entry count, so a bright segment is a family carrying the clade. Bar length is
the clade total and colour is the family total: two different quantities, no
redundant encoding. Clades whose families have no characterized entry have no
bar at all, and are listed with what they do contain -- that absence is the
part of the figure that answers the reviewer.

Panel B — the same distribution as a concentration curve over all families in
the dataset, against the diagonal a uniform distribution would follow.

Both panels count *entries*, not species: an enzyme is the unit the database
curates and the unit a model trains on.

Example:
    python code/viz/plot_taxonomy_enzyme_distribution.py \
        --output results/figures/database/01_results_database_analysis/taxonomic_enzyme_distribution.svg

Restrict to the 337 entries that carry a sequence and are therefore evaluated:
    python code/viz/plot_taxonomy_enzyme_distribution.py \
        --fasta data/database/BAHDv8.pfam.fa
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import (  # noqa: E402
    FAINT_INK,
    FONT_FAMILY,
    INK,
    MUTED_INK,
    RULE,
    plasma_cmap,
    readable_ink,
    sequential_fill,
    sequential_norm,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data" / "database" / "BAHDv8.pfam.og.json"
DEFAULT_LINEAGES = REPO_ROOT / "data" / "orthology" / "BAHDv8_species_lineages.tsv"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "figures" / "database" / "01_results_database_analysis" / "taxonomic_enzyme_distribution.svg"

CLADE_COLUMNS = [f"CLADE{i}" for i in range(8, 0, -1)]

#: Don't even build a text artist below this many entries -- it cannot fit at any
#: plausible figure width, and the real decision is made by measurement in
#: :func:`drop_overflowing_labels` once the axes are laid out.
MIN_LABEL_COUNT = 8

#: Fraction of its segment a label may occupy before it is dropped.
LABEL_FIT_MARGIN = 0.9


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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


# -- data ----------------------------------------------------------------


def load_lineages(path: Path) -> Dict[str, Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return {row["BINOMIAL_NAME"]: row for row in csv.DictReader(handle, delimiter="\t")}


def deepest_clade(row: Dict[str, str]) -> str:
    """The narrowest resolved clade of a lineage.

    The lineage table pads trailing CLADE fields with NA for lineages that
    terminate above the eudicot sub-clade ranks, so a fixed rank either drops
    those lineages or over-splits the eudicots. Taking the deepest resolved
    field instead gives 25 groups, all labellable at print size -- the same
    choice `plot_taxonomic_coverage_tree.py` makes for its tips, so the two
    figures group identically.
    """
    for column in reversed(CLADE_COLUMNS):
        value = row[column].strip()
        if value and value != "NA":
            return value
    return "unplaced"


def resolve_species(
    organism: str, lineages: Dict[str, Dict[str, str]]
) -> Optional[Dict[str, str]]:
    """Map a database organism string onto a lineage row.

    Strings below the binomial (`Cistus creticus subsp. creticus`) resolve to the
    parent binomial: the lineage table is curated at species level.
    """
    if organism in lineages:
        return lineages[organism]
    parts = organism.split()
    if len(parts) >= 2:
        return lineages.get(" ".join(parts[:2]))
    return None


def load_counts(
    database: Path, lineages: Dict[str, Dict[str, str]], fasta: Optional[Path]
) -> Tuple[Counter, Dict[str, set], List[str]]:
    """Entries per family, sampled species per family, and unresolved organisms."""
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

    per_family: Counter = Counter()
    species_sampled: Dict[str, set] = defaultdict(set)
    unresolved: List[str] = []
    for record in enzymes.values():
        organism = record.get("organism", "NA")
        row = resolve_species(organism, lineages)
        if row is None:
            unresolved.append(organism)
            continue
        per_family[row["FAMILY"]] += 1
        species_sampled[row["FAMILY"]].add(row["BINOMIAL_NAME"])
    return per_family, species_sampled, unresolved


def summarise(
    lineages: Dict[str, Dict[str, str]],
    per_family: Counter,
    species_sampled: Dict[str, set],
) -> List[Dict[str, object]]:
    """One record per clade, with its families ordered by entry count."""
    families_of: Dict[str, List[str]] = defaultdict(list)
    clade_of: Dict[str, Counter] = defaultdict(Counter)
    species_available: Counter = Counter()
    for row in lineages.values():
        clade_of[row["FAMILY"]][deepest_clade(row)] += 1
        species_available[row["FAMILY"]] += 1
    for family, clades in clade_of.items():
        # A family whose species resolve to different depths is filed under the
        # clade holding most of them; ties break by name so the figure is stable.
        families_of[min(clades.items(), key=lambda kv: (-kv[1], kv[0]))[0]].append(family)

    records: List[Dict[str, object]] = []
    for clade, families in families_of.items():
        ordered = sorted(families, key=lambda f: (-per_family[f], f))
        records.append(
            {
                "clade": clade,
                "families": ordered,
                "counts": [per_family[f] for f in ordered],
                "total": sum(per_family[f] for f in ordered),
                "n_families": len(ordered),
                "species_available": sum(species_available[f] for f in ordered),
                # `.get`, not `[]`: a family with no characterized entry is absent
                # from species_sampled, and requiring a defaultdict here would
                # make the function correct only for its one current caller.
                "species_sampled": sum(len(species_sampled.get(f, ())) for f in ordered),
            }
        )
    return sorted(records, key=lambda r: (-r["total"], r["clade"]))


# -- drawing -------------------------------------------------------------


def draw_clade_rows(ax, records: Sequence[Dict[str, object]], norm) -> List[Tuple]:
    gap = 0.55  # a surface gap between segments, so adjacent families read apart
    labels: List[Tuple] = []
    for index, record in enumerate(records):
        y = -index
        left = 0.0
        for family, count in zip(record["families"], record["counts"]):
            if count == 0:
                continue
            fill = sequential_fill(count, norm)
            ax.barh(
                y,
                count - gap,
                left=left,
                height=0.62,
                color=fill,
                edgecolor="none",
                zorder=3,
            )
            if count >= MIN_LABEL_COUNT:
                labels.append(
                    (
                        ax.text(
                            left + (count - gap) / 2,
                            y,
                            family,
                            ha="center",
                            va="center",
                            fontsize=6.0,
                            color=readable_ink(fill),
                            family=FONT_FAMILY,
                            zorder=4,
                        ),
                        count - gap,
                    )
                )
            left += count

        ax.text(
            -3,
            y,
            record["clade"],
            ha="right",
            va="center",
            fontsize=7.6,
            color=INK if record["total"] else "#B03A2E",
            family=FONT_FAMILY,
        )

        if record["total"]:
            ax.text(
                left + 3,
                y,
                f"{record['total']}   "
                f"{record['species_sampled']}/{record['species_available']} species",
                ha="left",
                va="center",
                fontsize=6.6,
                color=MUTED_INK,
                family=FONT_FAMILY,
            )
        else:
            # No bar to hang a number on. These clades are the reviewer's point:
            # breadth the dataset claims with no functional evidence behind it.
            ax.text(
                3,
                y,
                f"none characterized — {record['n_families']} "
                f"famil{'y' if record['n_families'] == 1 else 'ies'}, "
                f"{record['species_available']} species in the dataset",
                ha="left",
                va="center",
                fontsize=6.6,
                color=MUTED_INK,
                family=FONT_FAMILY,
            )

    ax.set_ylim(-len(records) + 0.4, 1.0)
    ax.set_xlim(0, max(r["total"] for r in records) * 1.34)
    ax.set_yticks([])
    ax.set_xlabel("characterized entries", fontsize=7.6, color=MUTED_INK,
                  family=FONT_FAMILY)
    ax.tick_params(axis="x", labelsize=7, colors=MUTED_INK, length=3)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color=RULE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    return labels


def drop_overflowing_labels(fig, ax, labels: Sequence[Tuple]) -> int:
    """Remove any in-segment label wider than the segment it names.

    Whether a family name fits is a rendered-text question -- it depends on the
    figure width, the axis span and the string -- so it is answered by measuring
    after layout rather than by a count threshold, which gets it wrong for long
    names in narrow segments and drops short names that would have fitted.
    """
    fig.canvas.draw()
    inverse = ax.transData.inverted()
    dropped = 0
    for text, segment_width in labels:
        box = text.get_window_extent(renderer=fig.canvas.get_renderer())
        (x0, _), (x1, _) = inverse.transform([(box.x0, box.y0), (box.x1, box.y1)])
        if (x1 - x0) > segment_width * LABEL_FIT_MARGIN:
            text.remove()
            dropped += 1
    return dropped


def draw_concentration(ax, per_family: Counter, all_families: Sequence[str]) -> Dict[str, float]:
    counts = sorted((per_family[f] for f in all_families), reverse=True)
    total = sum(counts)
    n = len(counts)
    cumulative = np.cumsum(counts) / total
    x = np.arange(1, n + 1) / n

    ax.plot([0, 1], [0, 1], color=RULE, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.plot(
        np.concatenate([[0], x]),
        np.concatenate([[0], cumulative]),
        color=plasma_cmap()(0.45),
        linewidth=2.0,
        zorder=3,
    )

    marks = {}
    for k in (1, 5, 10):
        share = float(cumulative[k - 1])
        marks[f"top{k}"] = share
        ax.plot([k / n], [share], "o", markersize=6,
                color=plasma_cmap()(0.45), markeredgecolor="white",
                markeredgewidth=1.2, zorder=4)
        ax.annotate(
            f"top {k} famil{'y' if k == 1 else 'ies'}: {share:.0%}",
            xy=(k / n, share),
            xytext=(k / n + 0.045, share),
            fontsize=6.8,
            color=MUTED_INK,
            family=FONT_FAMILY,
            va="center",
            ha="left",
        )

    n_zero = sum(1 for c in counts if c == 0)
    ax.axvline(1 - n_zero / n, color=RULE, linewidth=0.8, zorder=1)
    ax.text(
        1 - n_zero / n + 0.015,
        0.06,
        f"{n_zero} of {n} families\nwith no characterized entry",
        fontsize=6.6,
        color="#B03A2E",
        family=FONT_FAMILY,
        va="bottom",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("families, ranked by entry count", fontsize=7.6, color=MUTED_INK,
                  family=FONT_FAMILY)
    ax.set_ylabel("cumulative share of entries", fontsize=7.6, color=MUTED_INK,
                  family=FONT_FAMILY)
    ax.tick_params(labelsize=7, colors=MUTED_INK, length=3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(RULE)
    ax.grid(color=RULE, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    marks["n_zero"] = n_zero
    marks["n_families"] = n
    return marks


def main() -> None:
    args = parse_args()
    lineages = load_lineages(args.lineages)
    per_family, species_sampled, unresolved = load_counts(
        args.database, lineages, args.fasta
    )
    if unresolved:
        # Loud rather than silent: an unmapped organism is a missing lineage row,
        # and dropping it quietly would understate a clade.
        print(f"WARNING: {len(unresolved)} organism(s) absent from the lineage table:")
        for organism in sorted(set(unresolved)):
            print(f"  {organism}")

    records = summarise(lineages, per_family, species_sampled)
    all_families = sorted({row["FAMILY"] for row in lineages.values()})
    total = sum(per_family.values())
    norm = sequential_norm(per_family.values())

    fig = plt.figure(figsize=(11.2, 6.0))
    grid = fig.add_gridspec(
        2, 2,
        width_ratios=[1.62, 1.0],
        height_ratios=[1.0, 0.001],
        left=0.105, right=0.985, top=0.835, bottom=0.145, wspace=0.30,
    )
    ax_rows = fig.add_subplot(grid[0, 0])
    ax_curve = fig.add_subplot(grid[0, 1])

    labels = draw_clade_rows(ax_rows, records, norm)
    marks = draw_concentration(ax_curve, per_family, all_families)

    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=plasma_cmap()),
        ax=ax_rows,
        orientation="horizontal",
        fraction=0.035,
        pad=0.13,
        aspect=42,
    )
    bar.set_label("characterized entries in that family", fontsize=7,
                  color=MUTED_INK, family=FONT_FAMILY)
    bar.ax.tick_params(labelsize=6.5, colors=MUTED_INK, length=2)
    bar.outline.set_visible(False)
    # Matplotlib rasterizes colorbar solids by default. In an otherwise vector
    # figure that leaves one embedded bitmap, and it is the ramp -- the part a
    # reader zooms into to read a fill against.
    if bar.solids is not None:
        bar.solids.set_rasterized(False)

    population = "entries with a sequence" if args.fasta else "curated entries"
    fig.suptitle(
        "Characterized BAHD entries are concentrated in a few families",
        x=0.012, y=0.965, ha="left", fontsize=13, fontweight="bold",
        color=INK, family=FONT_FAMILY,
    )
    fig.text(
        0.012, 0.905,
        f"{total} {population} across {marks['n_families']} plant families and "
        f"{len(records)} clades. Solanaceae alone holds "
        f"{per_family['Solanaceae'] / total:.0%} of them; the top five families "
        f"hold {marks['top5']:.0%}, and {int(marks['n_zero'])} families in the "
        "dataset have no characterized entry at all.",
        fontsize=8, color=MUTED_INK, family=FONT_FAMILY, va="top",
    )
    fig.text(
        0.012, 0.855, "A   entries by clade, segmented by family",
        fontsize=9, fontweight="bold", color=INK, family=FONT_FAMILY,
    )
    fig.text(
        0.635, 0.855, "B   concentration across families",
        fontsize=9, fontweight="bold", color=INK, family=FONT_FAMILY,
    )
    fig.text(
        0.012, 0.035,
        "Clades are the deepest resolved rank of each lineage, matching the tips "
        "of plot_taxonomic_coverage_tree.py. Bar length is the clade total; "
        "segment colour is the family total.",
        fontsize=6.6, color=FAINT_INK, family=FONT_FAMILY,
    )

    dropped = drop_overflowing_labels(fig, ax_rows, labels)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {args.output} (+ .pdf)")
    if dropped:
        print(f"{dropped} family label(s) dropped -- segment too narrow to hold the name")
    print(f"{total} entries · {len(records)} clades · {marks['n_families']} families")
    for record in records[:5]:
        top = record["families"][0]
        print(
            f"  {record['clade']:<22}{record['total']:>4}  "
            f"largest family {top} ({per_family[top]})"
        )
    print(
        f"  top1 {marks['top1']:.1%} · top5 {marks['top5']:.1%} · "
        f"top10 {marks['top10']:.1%} · {int(marks['n_zero'])} families with none"
    )


if __name__ == "__main__":
    main()
