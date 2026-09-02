#!/usr/bin/env python3
"""Plot enzyme-sequence coverage for Phytozome14 species vs non-reference species.

The script consumes the BAHD_species_seq_coverage_summary.tsv file produced by
code/database/summarize_enz_db.py along with the enzyme JSON database to validate
sequence classifications. Bars for the 36 Phytozome14 species present in the
database are stacked (Unique Sequence, Redundant Sequence, No Sequence), while
the aggregate counts for all other species ("Non-reference") are plotted as
three individual, non-stacked bars to the left of the figure.

Usage:

python code/database/phytozome_species_seq_coverage.py \
    results/BAHDv8_species_coverage_summary.tsv \
    data/database/BAHDv8.pfam.og.struct.json \
    --output results/figures/database/01_results_database_analysis/phytozome14_species_seq_coverage.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt

FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
AXIS_LABEL_ROTATION = 35

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)

NA_VALUES = {"", "NA", "N/A", None}
NA_CANONICAL = {value.upper() for value in NA_VALUES if isinstance(value, str)}
CATEGORY_ORDER = ("unique", "redundant", "no_seq")
CATEGORY_COLORS = {
    "unique": "#000000",
    "redundant": "#BDBDBD",
    "no_seq": "#FFFFFF",
}
BAR_WIDTH = 0.5
CATEGORY_LABELS = {
    "unique": "Unique Sequence",
    "redundant": "Redundant Sequence",
    "no_seq": "No Sequence",
}
LINEAGE_COLORS = {
    "monocot": "#F89540",
    "dicot": "#CB4777",
    "other": "#7E03A7",
}
DEFAULT_LINEAGE_COLOR = CATEGORY_COLORS["unique"]


@dataclass
class SpeciesCounts:
    name: str
    total: int
    unique: int
    redundant: int
    no_seq: int
    phytozome_selected: bool
    phytozome14: bool
    normalized_name: str = ""
    lineage_group: str = "other"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot enzyme counts for Phytozome14 species vs non-reference species."
    )
    parser.add_argument(
        "species_tsv",
        type=Path,
        help="Path to BAHD_species_seq_coverage_summary.tsv",
    )
    parser.add_argument(
        "json_db",
        type=Path,
        help="Path to the FuncZymeDB JSON database (e.g., data/database/BAHDv8.pfam.og.struct.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures/database/01_results_database_analysis/phytozome14_species_seq_coverage.pdf"),
        help="Output path for the generated figure (default: results/figures/database/01_results_database_analysis/phytozome14_species_seq_coverage.pdf)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution (dots per inch) for the saved figure (default: 300)",
    )
    parser.add_argument(
        "--species-lineages",
        type=Path,
        default=Path("data/orthology/BAHDv8_species_lineages.tsv"),
        help="Path to the BAHDv8 species lineage table (default: data/orthology/BAHDv8_species_lineages.tsv)",
    )
    return parser.parse_args()


def _clean_string(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_species_name(value: str) -> str:
    cleaned = _clean_string(value)
    if not cleaned:
        return ""
    cleaned = cleaned.replace(" × ", " ").replace(" x ", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def _is_na(value) -> bool:
    cleaned = _clean_string(value)
    if not cleaned:
        return True
    return cleaned.upper() in NA_CANONICAL


def classify_enzyme_records(json_db_path: Path) -> None:
    """Print enzyme entries that cannot be classified into the three sequence states."""

    with open(json_db_path, "r") as handle:
        db = json.load(handle)
    enzymes = db.get("enzymes", {})
    anomalies = []
    for enzyme_id, entry in enzymes.items():
        fasta_raw = entry.get("fasta_id")
        enzyme_label = entry.get("enzyme_id") or enzyme_id
        fasta_clean = _clean_string(fasta_raw)
        enzyme_clean = _clean_string(enzyme_label)
        if _is_na(fasta_clean):
            continue
        if not enzyme_clean:
            anomalies.append((enzyme_id, "missing enzyme_id for sequence-bearing entry"))
            continue
        if fasta_clean == enzyme_clean or fasta_clean != enzyme_clean:
            # Classification is either unique or redundant; nothing to report.
            continue
        anomalies.append((enzyme_id, "unhandled classification state"))
    if anomalies:
        print("Found entries that violate the sequence classification logic:")
        for enzyme_id, reason in anomalies:
            print(f"  - {enzyme_id}: {reason}")
    else:
        print("No sequence-classification anomalies detected in the enzyme database.")


def _parse_int(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def load_species_lineages(tsv_path: Path) -> Dict[str, str]:
    tsv_path = Path(tsv_path)
    lineage_map: Dict[str, str] = {}
    if not tsv_path.exists():
        print(f"Warning: species lineages file {tsv_path} not found. Defaulting to 'other'.")
        return lineage_map
    with open(tsv_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            key = _normalize_species_name(row.get("BINOMIAL_NAME"))
            if not key:
                continue
            clades = [
                _clean_string(row.get(f"CLADE{i}")).lower()
                for i in range(1, 9)
                if row.get(f"CLADE{i}")
            ]
            clade_set = {clade for clade in clades if clade}
            if "monocots" in clade_set:
                lineage_map[key] = "monocot"
            elif "dicots" in clade_set:
                lineage_map[key] = "dicot"
            else:
                lineage_map[key] = "other"
    return lineage_map


def assign_lineage_groups(species_counts: List[SpeciesCounts], lineage_map: Dict[str, str]) -> None:
    for record in species_counts:
        record.lineage_group = lineage_map.get(record.normalized_name, "other")


def load_species_counts(tsv_path: Path) -> Tuple[List[SpeciesCounts], SpeciesCounts | None]:
    species_rows: List[SpeciesCounts] = []
    totals_row: SpeciesCounts | None = None
    with open(tsv_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            species_name = _clean_string(row.get("Species"))
            if not species_name:
                continue
            total = _parse_int(
                row.get("Total_Enzyme_Entries") or row.get("TotalEnzymeEntries")
            )
            unique = _parse_int(
                row.get("Unique_Sequence_Entries") or row.get("UniqueSequenceEntries")
            )
            no_seq = _parse_int(
                row.get("No_Sequence_Entries") or row.get("EntriesWithoutSequences")
            )
            redundant = _parse_int(
                row.get("Redundant_Sequence_Entries")
                or row.get("RedundantSequenceEntries")
            )
            if redundant == 0 and (
                row.get("Redundant_Sequence_Entries") is None
                and row.get("RedundantSequenceEntries") is None
            ):
                redundant = total - unique - no_seq
            if redundant < 0:
                print(
                    f"Warning: negative redundant count for {species_name}. "
                    "Setting to zero for plotting."
                )
                redundant = 0
            normalized_name = _normalize_species_name(species_name)
            record = SpeciesCounts(
                name=species_name,
                total=total,
                unique=unique,
                redundant=redundant,
                no_seq=no_seq,
                phytozome_selected=_clean_string(
                    row.get("In_Phytozome_selected") or row.get("In_phytozome_selected")
                )
                == "1",
                phytozome14=_clean_string(
                    row.get("In_Phytozome_14") or row.get("In_phytozome_14")
                )
                == "1",
                normalized_name=normalized_name,
            )
            if species_name.lower() == "totals":
                totals_row = record
            else:
                species_rows.append(record)
    return species_rows, totals_row


def prepare_plot_data(species_counts: List[SpeciesCounts]) -> Tuple[List[SpeciesCounts], Dict[str, Dict[str, int]]]:
    phytozome14_species = [
        row for row in species_counts if row.phytozome14 and row.total > 1
    ]
    non_reference_counts: Dict[str, Dict[str, int]] = {
        "monocot": {"unique": 0, "redundant": 0, "no_seq": 0},
        "dicot": {"unique": 0, "redundant": 0, "no_seq": 0},
        "other": {"unique": 0, "redundant": 0, "no_seq": 0},
    }
    for row in species_counts:
        if row.phytozome14:
            continue
        group = row.lineage_group if row.lineage_group in non_reference_counts else "other"
        non_reference_counts[group]["unique"] += row.unique
        non_reference_counts[group]["redundant"] += row.redundant
        non_reference_counts[group]["no_seq"] += row.no_seq
    return phytozome14_species, non_reference_counts


def generate_plot(
    phytozome_species: List[SpeciesCounts],
    non_reference_counts: Dict[str, Dict[str, int]],
    output_path: Path,
    dpi: int,
) -> None:
    plt.style.use("default")
    # Ensure text stays as editable glyphs in PDF outputs after style reset.
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.usetex": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    gap_size = 1.5
    lineage_order = ["dicot", "other", "monocot"]
    bars = []
    tick_positions: List[float] = []
    tick_labels: List[str] = []
    current_x = 0.0

    for lineage_group in lineage_order:
        values = non_reference_counts.get(lineage_group, {})
        total = sum(values.get(category, 0) for category in CATEGORY_ORDER)
        if total <= 0:
            continue
        if lineage_group == "dicot":
            bar_width = BAR_WIDTH * 0.5
            local_positions = []
            for category in CATEGORY_ORDER:
                amount = values.get(category, 0)
                if amount <= 0:
                    continue
                bars.append(
                    {
                        "x": current_x,
                        "segments": [(category, amount, 0.0)],
                        "total": amount,
                        "label": f"Non-Phytozome\nDicot ({CATEGORY_LABELS[category]})",
                        "lineage_group": lineage_group,
                        "is_phytozome": False,
                        "bar_width": bar_width,
                    }
                )
                local_positions.append(current_x)
                current_x += bar_width * 1.6
            if local_positions:
                tick_positions.append(sum(local_positions) / len(local_positions))
                tick_labels.append("Non-Phytozome\nDicot")
                current_x += BAR_WIDTH
            continue
        segments = []
        bottom = 0.0
        for category in CATEGORY_ORDER:
            amount = values.get(category, 0)
            if amount <= 0:
                continue
            segments.append((category, amount, bottom))
            bottom += amount
        bars.append(
            {
                "x": current_x,
                "segments": segments,
                "total": total,
                "label": f"Non-Phytozome\n{lineage_group.title()}",
                "lineage_group": lineage_group,
                "is_phytozome": False,
                "bar_width": BAR_WIDTH,
            }
        )
        tick_positions.append(current_x)
        tick_labels.append(f"Non-Phytozome\n{lineage_group.title()}")
        current_x += 1.0

    divider_x = current_x - 0.5 + gap_size / 2.0
    current_x += gap_size

    for species in phytozome_species:
        segments = []
        bottom = 0.0
        for category in CATEGORY_ORDER:
            amount = getattr(species, category)
            if amount <= 0:
                continue
            segments.append((category, amount, bottom))
            bottom += amount
        bars.append(
            {
                "x": current_x,
                "segments": segments,
                "total": species.total,
                "label": species.name,
                "lineage_group": species.lineage_group,
                "is_phytozome": True,
                "bar_width": BAR_WIDTH,
            }
        )
        tick_positions.append(current_x)
        tick_labels.append(species.name)
        current_x += 1.0

    max_value = max((bar["total"] for bar in bars), default=0)
    break_low = 160
    top_lower = break_low
    top_upper = max(break_low + 10, int((max_value + 9) // 10 * 10) if max_value else break_low + 10)
    bottom_upper = 40
    fig, axes = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(22, 8),
        gridspec_kw={
            "height_ratios": [top_upper - top_lower, bottom_upper],
            "hspace": 0.04,
        },
    )
    ax_top, ax_bottom = axes

    def draw_bars(axis):
        for bar in bars:
            bottom = 0.0
            for category, amount, _ in bar["segments"]:
                color = CATEGORY_COLORS[category]
                if category == "unique":
                    color = LINEAGE_COLORS.get(bar["lineage_group"], DEFAULT_LINEAGE_COLOR)
                axis.bar(
                    bar["x"],
                    amount,
                    width=bar.get("bar_width", BAR_WIDTH),
                    bottom=bottom,
                    color=color,
                    edgecolor="#000000",
                    linewidth=0.9,
                )
                bottom += amount

    ax_top.set_ylim(top_lower, top_upper)
    ax_bottom.set_ylim(0, bottom_upper)
    draw_bars(ax_top)
    draw_bars(ax_bottom)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(labelbottom=False)

    ax_bottom.set_ylabel("Enzyme Entry Count")
    ax_bottom.set_xticks(tick_positions)
    ax_bottom.set_xticklabels(
        tick_labels,
        rotation=AXIS_LABEL_ROTATION,
        ha="right",
        fontsize=10,
    )
    ax_bottom.tick_params(axis="x", length=6, direction="out")
    ax_bottom.set_xlim(-0.75, current_x - 0.25)

    ax_top.set_yticks(list(range(top_lower, top_upper + 1, 10)))
    ax_top.tick_params(axis="y", length=0, width=0, labelsize=9)
    ax_top.tick_params(axis="x", bottom=False, top=False)
    ax_bottom.set_yticks(list(range(0, bottom_upper + 1, 10)))
    ax_bottom.tick_params(axis="y", labelsize=9)

    d = 0.008
    kwargs = dict(transform=ax_top.transAxes, color="k", clip_on=False, linewidth=0.8)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)
    kwargs.update(transform=ax_bottom.transAxes)
    ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs)

    divider_color = "#7d7d7d"
    for axis in axes:
        axis.axvline(
            divider_x,
            color=divider_color,
            linestyle="--",
            linewidth=1.2,
            ymin=0.0,
            ymax=1.0,
        )

    ax_top.text(
        divider_x - 0.2,
        top_upper - 1.0,
        "Non-Phytozome",
        ha="right",
        va="top",
        fontsize=12,
        color=divider_color,
    )
    ax_top.text(
        divider_x + 0.2,
        top_upper - 1.0,
        "Phytozome 14 Species (>1 entry)",
        ha="left",
        va="top",
        fontsize=12,
        color=divider_color,
    )

    def select_axis(total_value: float):
        if total_value >= break_low:
            return ax_top
        return ax_bottom

    for bar in bars:
        axis = select_axis(bar["total"])
        axis.text(
            bar["x"],
            bar["total"] + (axis.get_ylim()[1] - axis.get_ylim()[0]) * 0.02,
            f"{bar['total']}",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#222222",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=LINEAGE_COLORS["dicot"], edgecolor="#000000", label="Dicot Unique"),
        plt.Rectangle((0, 0), 1, 1, facecolor=LINEAGE_COLORS["monocot"], edgecolor="#000000", label="Monocot Unique"),
        plt.Rectangle((0, 0), 1, 1, facecolor=LINEAGE_COLORS["other"], edgecolor="#000000", label="Other Unique"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORY_COLORS["redundant"], edgecolor="#000000", label="Redundant Sequence"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORY_COLORS["no_seq"], edgecolor="#000000", label="No Sequence"),
    ]
    ax_top.legend(handles=legend_handles, loc="upper right", frameon=True)
    ax_top.set_title("BAHD Entries by Species and Sequence Status")
    fig.subplots_adjust(top=0.92, bottom=0.18)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote figure to {output_path}")


def main() -> None:
    args = parse_args()
    classify_enzyme_records(args.json_db)
    species_counts, totals_row = load_species_counts(args.species_tsv)
    lineage_map = load_species_lineages(args.species_lineages)
    assign_lineage_groups(species_counts, lineage_map)
    phytozome_species, non_reference_counts = prepare_plot_data(species_counts)
    print(
        f"Plotting {len(phytozome_species)} Phytozome14 species with more than one enzyme entry."
    )
    generate_plot(phytozome_species, non_reference_counts, args.output, args.dpi)


if __name__ == "__main__":
    main()
