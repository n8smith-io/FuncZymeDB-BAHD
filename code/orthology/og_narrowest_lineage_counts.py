#!/usr/bin/env python3
"""Plot orthologous group metrics by narrowest lineage level.

Each orthologous group (OG) in the orthology database carries a
`narrowest_common_lineage` entry and lists of characterized (`char_enz`)
and uncharacterized (`unchar_enz`) enzymes. This script counts how many OGs
are constrained to each lineage level (species, genus, family, etc.) and
plots a stacked bar chart split by characterization status:

- Characterized OGs (>=1 characterized enzyme): gray (#BDBDBD)
- Uncharacterized OGs: white (#FFFFFF)

Example:
    python code/orthology/og_narrowest_lineage_counts.py \
        data/orthology/BAHDv8_OG.json \
        --og-pid-tsv data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
        --pid-output results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_pid.pdf \
        --copy-number-output results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_copy_number.pdf \
        --copy-number-swarm \
        --pid-size-scale sqrt \
        --pid-swarm \
        --swap-clade-to-tax-lv \
        --vert-resize-category-pid \
        --species-lineages data/orthology/BAHDv8_species_lineages.tsv \
        --output results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_counts.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Tuple

import math
import random

import matplotlib.pyplot as plt
from matplotlib import cm, colormaps, colors

FONT_FAMILY = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
FONT_FAMILY_PLOTLY = ", ".join(FONT_FAMILY)

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)

try:
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale, sequential
except ImportError:
    go = None
    sample_colorscale = None
    sequential = None

try:
    from scipy.stats import mannwhitneyu
except ImportError:
    mannwhitneyu = None

NA_VALUES = {"", "NA", "N/A", None}
BAR_COLORS = {"char": "#BDBDBD", "unchar": "#FFFFFF"}
EDGE_COLOR = "#000000"
BAR_WIDTH = 0.65
TOP_COLORS = ["#5C00A5", "#9B179E", "#CB4777", "#EC7853", "#FDB32E"]

LINEAGE_LEVELS = [
    "binomial_name",
    "genus",
    "family",
    "order",
    "clade1",
    "clade2",
    "clade3",
    "clade4",
    "clade5",
    "clade6",
    "clade7",
    "clade8",
]

LINEAGE_LABELS = {
    "binomial_name": "Species",
    "genus": "Genus",
    "family": "Family",
    "order": "Order",
    "clade1": "Clade 1",
    "clade2": "Clade 2",
    "clade3": "Clade 3",
    "clade4": "Clade 4",
    "clade5": "Clade 5",
    "clade6": "Clade 6",
    "clade7": "Clade 7",
    "clade8": "Clade 8",
    "unknown": "Unknown",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot orthologous group counts by narrowest lineage level."
    )
    parser.add_argument(
        "orthology_db",
        type=Path,
        help="Path to the orthology database JSON (e.g., data/orthology/BAHDv8_OG.json).",
    )
    parser.add_argument(
        "--species-lineages",
        type=Path,
        default=Path("data/orthology/BAHDv8_species_lineages.tsv"),
        help="Path to the BAHDv8 species lineage table (default: data/orthology/BAHDv8_species_lineages.tsv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_counts.pdf"),
        help="Path to save the output figure (default: results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_counts.pdf).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution (dots per inch) for the saved figure (default: 300).",
    )
    parser.add_argument(
        "--sunburst-output",
        type=Path,
        default=None,
        help="Optional path to save an interactive sunburst of lineages (plotly, e.g., results/figures/orthology/02_results_funcpred_og_and_transfer/og_lineage_sunburst.html).",
    )
    parser.add_argument(
        "--sunburst-clade-output",
        type=Path,
        default=None,
        help="Optional path to save an interactive clade-only sunburst (CLADE3-CLADE7).",
    )
    parser.add_argument(
        "--og-pid-tsv",
        type=Path,
        default=None,
        help="Optional TSV with OG pairwise identity metrics (columns: og, n_char, n_total, pair_count_char, mean_pid_char, pair_count_all, mean_pid_all).",
    )
    parser.add_argument(
        "--pid-output",
        type=Path,
        default=Path("results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_pid.pdf"),
        help="Output path for OG mean PID scatter by lineage level (default: results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_pid.pdf).",
    )
    parser.add_argument(
        "--pid-jitter",
        action="store_true",
        help="Add vertical jitter to OG points in the PID plot.",
    )
    parser.add_argument(
        "--pid-jitter-scale",
        type=float,
        default=0.25,
        help="Vertical jitter amplitude for PID points (default: 0.25).",
    )
    parser.add_argument(
        "--pid-swarm",
        action="store_true",
        help="Use beeswarm-style stacking within each lineage level (overrides jitter).",
    )
    parser.add_argument(
        "--pid-swarm-bin-width",
        type=float,
        default=0.02,
        help="Bin width for beeswarm stacking along the x-axis (default: 0.02).",
    )
    parser.add_argument(
        "--pid-swarm-step",
        type=float,
        default=0.08,
        help="Vertical step size for beeswarm stacking (default: 0.06).",
    )
    parser.add_argument(
        "--vert-resize-category-pid",
        action="store_true",
        help="Resize vertical spacing for PID categories (more space for species/family/clade3-5).",
    )
    parser.add_argument(
        "--swap-clade-to-tax-lv",
        action="store_true",
        help="Label clade levels as Taxonomy Level # in plots.",
    )
    parser.add_argument(
        "--pid-size-scale",
        choices=("linear", "sqrt", "log"),
        default="linear",
        help="Scaling for PID point size based on n_total (default: linear).",
    )
    parser.add_argument(
        "--copy-number-output",
        type=Path,
        default=Path("results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_copy_number.pdf"),
        help="Output path for OG uncharacterized copy number scatter by lineage level (default: results/figures/orthology/02_results_funcpred_og_and_transfer/og_narrowest_lineage_copy_number.pdf).",
    )
    parser.add_argument(
        "--copy-number-jitter",
        action="store_true",
        help="Add vertical jitter to OG points in the copy-number plot.",
    )
    parser.add_argument(
        "--copy-number-jitter-scale",
        type=float,
        default=0.25,
        help="Vertical jitter amplitude for copy-number points (default: 0.25).",
    )
    parser.add_argument(
        "--copy-number-swarm",
        action="store_true",
        help="Use beeswarm-style stacking within each lineage level for the copy-number plot.",
    )
    parser.add_argument(
        "--copy-number-swarm-bin-width",
        type=float,
        default=0.1,
        help="Bin width for beeswarm stacking along the x-axis in the copy-number plot (default: 0.1).",
    )
    parser.add_argument(
        "--copy-number-swarm-step",
        type=float,
        default=0.08,
        help="Vertical step size for beeswarm stacking in the copy-number plot (default: 0.08).",
    )
    parser.add_argument(
        "--copy-number-size-scale",
        choices=("linear", "sqrt", "log"),
        default="linear",
        help="Scaling for copy-number point size based on uncharacterized sequence count (default: linear).",
    )
    return parser.parse_args()


def _clean_string(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize(value: str) -> str:
    cleaned = _clean_string(value)
    return cleaned.lower()


def build_lineage_lookup(tsv_path: Path) -> Dict[str, str]:
    """Return a mapping of lineage name -> lineage level (narrowest-first)."""

    priority: Dict[str, int] = {level: idx for idx, level in enumerate(LINEAGE_LEVELS)}
    lookup: Dict[str, str] = {}

    if not tsv_path.exists():
        print(f"Warning: species lineages file {tsv_path} not found. All unmapped lineages will be labeled 'unknown'.")
        return lookup

    with open(tsv_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            for column in LINEAGE_LEVELS:
                value = row.get(column.upper())
                if value in NA_VALUES or not _clean_string(value):
                    continue
                key = _normalize(value)
                current_level = lookup.get(key)
                if current_level is None:
                    lookup[key] = column
                    continue
                if priority[column] < priority[current_level]:
                    lookup[key] = column
    return lookup


def load_orthogroups(db_path: Path) -> Mapping[str, Mapping]:
    with open(db_path, "r") as handle:
        payload = json.load(handle)
    orthogroups = payload.get("orthogroups") or {}
    if not isinstance(orthogroups, Mapping):
        raise ValueError(f"Invalid orthogroups section in {db_path}")
    return orthogroups


def load_og_pid_table(tsv_path: Path) -> Dict[str, Dict[str, float]]:
    """Load OG pairwise identity metrics keyed by OG id."""

    og_pid: Dict[str, Dict[str, float]] = {}
    if not tsv_path.exists():
        raise FileNotFoundError(f"OG PID table not found: {tsv_path}")
    with open(tsv_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            og_id = _clean_string(row.get("og"))
            if not og_id:
                continue
            try:
                n_char = float(row.get("n_char") or 0)
                n_total = float(row.get("n_total") or 0)
                mean_pid_all = float(row.get("mean_pid_all") or 0)
            except ValueError:
                continue
            og_pid[og_id] = {
                "n_char": n_char,
                "n_total": n_total,
                "mean_pid_all": mean_pid_all,
            }
    return og_pid


def _count_unchar_species(entry: Mapping[str, object]) -> int:
    """Return the number of unique species prefixes represented in unchar_enz."""

    species_prefixes = set()
    for enzyme_id in entry.get("unchar_enz", []) or []:
        match = re.match(r"^([A-Za-z]{4})_", str(enzyme_id))
        if match:
            species_prefixes.add(match.group(1).lower())
    return len(species_prefixes)


def count_ogs_by_lineage_level(
    orthogroups: Mapping[str, Mapping], lineage_lookup: Mapping[str, str]
) -> tuple[
    Dict[str, MutableMapping[str, int]],
    Dict[str, int],
    Dict[str, Dict[str, Dict[str, int]]],
]:
    """Count OGs by lineage level and narrowest lineage labels."""

    counts: Dict[str, MutableMapping[str, int]] = {
        level: {"char": 0, "unchar": 0} for level in LINEAGE_LEVELS
    }
    counts["unknown"] = {"char": 0, "unchar": 0}
    # Track narrowest lineage counts for sunburst coloring and highlighting.
    narrowest_counts_by_name: Dict[str, int] = {}
    lineage_counts_by_level: Dict[str, Dict[str, Dict[str, int]]] = {}

    for og_id, entry in orthogroups.items():
        raw_lineage = _clean_string(entry.get("narrowest_common_lineage", ""))
        lineage = _normalize(raw_lineage)
        level = lineage_lookup.get(lineage, "unknown")
        channel = "char" if entry.get("char_enz") else "unchar"
        counts.setdefault(level, {"char": 0, "unchar": 0})
        counts[level][channel] += 1
        if lineage:
            narrowest_counts_by_name[lineage] = narrowest_counts_by_name.get(lineage, 0) + 1
            lineage_counts_by_level.setdefault(level, {})
            lineage_counts_by_level[level].setdefault(raw_lineage, {"char": 0, "unchar": 0})
            lineage_counts_by_level[level][raw_lineage][channel] += 1
    return counts, narrowest_counts_by_name, lineage_counts_by_level


def resolve_clade3_with_fallback(row: Mapping[str, str]) -> str:
    """Return CLADE3 or a reasonable fallback, marked to stay distinct."""

    clade3 = _clean_string(row.get("CLADE3"))
    if clade3 and clade3.upper() not in NA_VALUES:
        return clade3
    fallback_order = ["CLADE4", "CLADE5", "CLADE6", "CLADE7", "CLADE8", "CLADE2", "CLADE1", "ORDER", "FAMILY"]
    # Skip extremely broad clades that blur relationships.
    forbidden = {"EMBRYOPHYTES", "TRACHEOPHYTES", "ANGIOSPERMS", "VIRIDIPLANTAE", "ARCHAEPLASTIDA"}
    for key in fallback_order:
        candidate = _clean_string(row.get(key))
        if not candidate or candidate.upper() in NA_VALUES:
            continue
        if candidate.upper() in forbidden:
            continue
        return f"{candidate} (fallback)"
    return "Unknown"


def build_species_paths(tsv_path: Path) -> list[Dict[str, str]]:
    """Collect species-to-clade paths for sunburst construction."""

    paths: list[Dict[str, str]] = []
    if not tsv_path.exists():
        print(f"Lineage file {tsv_path} not found; skipping sunburst lineage mapping.")
        return paths
    with open(tsv_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            species = _clean_string(row.get("BINOMIAL_NAME"))
            genus = _clean_string(row.get("GENUS"))
            family = _clean_string(row.get("FAMILY"))
            if not species or not genus:
                continue
            paths.append(
                {
                    "SPECIES": species,
                    "GENUS": genus,
                    "FAMILY": family or "Unknown family",
                    "CLADE3_RESOLVED": resolve_clade3_with_fallback(row),
                    "CLADE2": _clean_string(row.get("CLADE2")),
                    "CLADE1": _clean_string(row.get("CLADE1")),
                    "ORDER": _clean_string(row.get("ORDER")),
                    "CLADE4": _clean_string(row.get("CLADE4")),
                    "CLADE5": _clean_string(row.get("CLADE5")),
                    "CLADE6": _clean_string(row.get("CLADE6")),
                    "CLADE7": _clean_string(row.get("CLADE7")),
                    "CLADE8": _clean_string(row.get("CLADE8")),
                }
            )
    return paths


def build_sunburst(
    species_paths: list[Mapping[str, str]],
    narrowest_counts_by_name: Mapping[str, int],
    levels: list[str],
    label_levels: set[str],
) -> Dict[str, list]:
    """Construct plotly sunburst inputs for selected lineage levels."""

    nodes: Dict[str, Dict[str, object]] = {}
    order: list[str] = []
    indices: Dict[str, Dict[str, str]] = {lvl: {} for lvl in levels}

    def ensure_node(node_id: str, label: str, parent: str | None) -> None:
        if node_id not in nodes:
            nodes[node_id] = {
                "label": label if node_id != "root" else "",
                "parent": parent,
                "value": 0.0,
            }
            order.append(node_id)

    ensure_node("root", "", "")

    for path in species_paths:
        parent_id = "root"
        for level_key in levels:
            raw_label = _clean_string(path.get(level_key, ""))
            display_label = raw_label if level_key in label_levels else ""
            node_name = f"{level_key}:{display_label or 'unknown'}"
            ensure_node(node_name, display_label, parent_id)
            if raw_label:
                indices[level_key][_normalize(raw_label)] = node_name
            parent_id = node_name

    for lineage_name, count in narrowest_counts_by_name.items():
        key = _normalize(lineage_name)
        target_id = None
        for level in ["SPECIES", "GENUS", "FAMILY", "CLADE3", "CLADE4", "CLADE5", "CLADE6", "CLADE7"]:
            if level not in indices:
                continue
            if key in indices[level]:
                target_id = indices[level][key]
                break
        if not target_id:
            continue
        nodes[target_id]["value"] += count
        parent = nodes[target_id]["parent"]
        while parent:
            nodes[parent]["value"] += count
            parent = nodes[parent]["parent"]

    if len(order) <= 1:
        return {"ids": [], "labels": [], "parents": [], "values": [], "colors": []}

    max_value = max((nodes[node_id]["value"] for node_id in nodes if nodes[node_id]["value"] > 0), default=0.0)
    if max_value <= 0:
        max_value = 1.0

    ids: list[str] = []
    labels: list[str] = []
    parents: list[str] = []
    values: list[float] = []
    colors: list[str] = []

    for node_id in order:
        node = nodes[node_id]
        ids.append(node_id)
        labels.append(node["label"])
        parents.append(node["parent"])
        values.append(node["value"])
        if node_id == "root":
            colors.append("#bdbdbd")
        elif not node["label"]:
            colors.append("#f2f2f2")
        else:
            norm_val = node["value"] / max_value
            if sample_colorscale and sequential:
                colors.append(sample_colorscale(sequential.Plasma, norm_val)[0])
            else:
                colors.append("#cccccc")

    return {"ids": ids, "labels": labels, "parents": parents, "values": values, "colors": colors}


def save_sunburst(data: Mapping[str, list], output_path: Path) -> None:
    if go is None:
        print("plotly is not installed; skipping sunburst generation.")
        return
    if not data["ids"]:
        print("No data available for sunburst plot.")
        return
    fig = go.Figure(
        go.Sunburst(
            ids=data["ids"],
            labels=data["labels"],
            parents=data["parents"],
            values=data["values"],
            branchvalues="total",
            marker=dict(colors=data["colors"], line=dict(color="#000000", width=1.2)),
            hovertemplate="%{label}<br>OGs: %{value}<extra></extra>",
            maxdepth=None,
            textinfo="label",
            insidetextorientation="radial",
        )
    )
    fig.update_layout(
        margin=dict(t=30, l=0, r=0, b=0),
        title="Lineage Sunburst (Genus → Family → Clades)",
        font=dict(family=FONT_FAMILY_PLOTLY),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path))
    print(f"Wrote sunburst to {output_path}")


def _top_lineages_for_level(
    lineage_counts: Mapping[str, Mapping[str, int]], total: int
) -> list[tuple[str, Dict[str, int]]]:
    """Return top lineage buckets with thresholds."""

    if total > 200:
        top_n = 5
    elif total > 100:
        top_n = 3
    elif total >= 20:
        top_n = 2
    else:
        top_n = 2
    totals = {name: (counts.get("char", 0) + counts.get("unchar", 0)) for name, counts in lineage_counts.items()}
    ordered = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    return [(name, lineage_counts[name]) for name, _ in ordered[: top_n if top_n > 0 else None]]


def generate_plot(
    counts: Mapping[str, Mapping[str, int]],
    lineage_counts_by_level: Mapping[str, Mapping[str, Dict[str, int]]],
    output_path: Path,
    dpi: int,
    swap_clade_labels: bool,
) -> None:
    """Create a rotated horizontal stacked bar plot with highlighted clades."""

    plt.style.use("default")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
        }
    )

    totals_by_level = {
        level: (counts.get(level, {}).get("char", 0) + counts.get(level, {}).get("unchar", 0))
        for level in LINEAGE_LEVELS + ["unknown"]
    }
    levels_to_plot = [
        level for level in LINEAGE_LEVELS if totals_by_level.get(level, 0) > 0
    ]
    if totals_by_level.get("unknown", 0) > 0:
        levels_to_plot.append("unknown")

    if not levels_to_plot:
        print("No orthologous groups to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 10))
    max_total = max(totals_by_level[level] for level in levels_to_plot)
    bar_height = 0.55
    y_positions = [(len(levels_to_plot) - 1 - idx) * 1.4 for idx in range(len(levels_to_plot))]

    def plot_segment(
        y_pos: float,
        left: float,
        segment_counts: Mapping[str, int],
        color: str,
    ) -> float:
        """Plot a single segment with black edge."""

        segment_total = segment_counts.get("char", 0) + segment_counts.get("unchar", 0)
        if segment_total <= 0:
            return left
        ax.barh(
            y_pos,
            segment_total,
            height=bar_height,
            left=left,
            color=color,
            edgecolor=EDGE_COLOR,
            linewidth=1.0,
        )
        return left + segment_total

    for idx, level in enumerate(levels_to_plot):
        total = totals_by_level[level]
        y_pos = y_positions[idx]
        level_lineages = lineage_counts_by_level.get(level, {})
        top_lineages = _top_lineages_for_level(level_lineages, total) if level_lineages else []
        top_total = sum(counts.get("char", 0) + counts.get("unchar", 0) for _, counts in top_lineages)
        remainder_char = counts.get(level, {}).get("char", 0) - sum(c.get("char", 0) for _, c in top_lineages)
        remainder_unchar = counts.get(level, {}).get("unchar", 0) - sum(c.get("unchar", 0) for _, c in top_lineages)

        left = 0.0
        # Plot stacked segments for top clades.
        for color_idx, (lineage_name, lineage_counts) in enumerate(top_lineages):
            lineage_total = lineage_counts.get("char", 0) + lineage_counts.get("unchar", 0)
            color = TOP_COLORS[color_idx % len(TOP_COLORS)]
            left_before = left
            left = plot_segment(y_pos, left, lineage_counts, color)
            segment_center = left_before + lineage_total / 2.0
            text_y = y_pos - (bar_height + 0.1) - (0.15 * color_idx)
            ax.annotate(
                lineage_name,
                xy=(segment_center, y_pos),
                xytext=(segment_center, text_y),
                ha="center",
                va="center",
                fontsize=9,
                color="#000000",
                arrowprops=dict(arrowstyle="-", color="#000000", lw=1.2),
            )

        # Remainder bar section for all other clades.
        remainder_counts = {"char": max(remainder_char, 0), "unchar": max(remainder_unchar, 0)}
        remainder = remainder_counts["char"] + remainder_counts["unchar"]
        if remainder > 0:
            left = plot_segment(y_pos, left, remainder_counts, "#f0f0f0")

        percent_char = 0.0 if total == 0 else (counts.get(level, {}).get("char", 0) / total) * 100.0
        ax.text(
            left + max_total * 0.02,
            y_pos,
            f"{total} ({percent_char:.1f}%)",
            va="center",
            ha="left",
            fontsize=10,
            color="#222222",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        [
            (
                f"Taxonomy\nLevel {level.replace('clade', '')}"
                if swap_clade_labels and level.startswith("clade")
                else LINEAGE_LABELS.get(level, level.title())
            )
            for level in levels_to_plot
        ]
    )
    ax.set_xlabel("Orthologous Group Count")
    ax.set_title(
        "Orthologous Groups by Narrowest Lineage Level (top clades highlighted)",
        pad=20,
    )
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlim(0, max_total * 1.15)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(True)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote figure to {output_path}")


def _size_from_n_total(n_total: float, base_area: float, scale: str) -> float:
    """Return marker area using the requested scaling."""

    safe_total = max(n_total, 1.0)
    if scale == "sqrt":
        return base_area * math.sqrt(safe_total)
    if scale == "log":
        return base_area * (1.0 + math.log10(safe_total))
    return base_area * safe_total


def generate_pid_plot(
    orthogroups: Mapping[str, Mapping],
    lineage_lookup: Mapping[str, str],
    og_pid: Mapping[str, Mapping[str, float]],
    output_path: Path,
    dpi: int,
    jitter: bool,
    jitter_scale: float,
    swarm: bool,
    swarm_bin_width: float,
    swarm_step: float,
    vert_resize: bool,
    size_scale: str,
    swap_clade_labels: bool,
) -> None:
    """Plot OG mean PID values by lineage level."""

    plt.style.use("default")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
        }
    )

    points: list[dict] = []
    for og_id, metrics in og_pid.items():
        entry = orthogroups.get(og_id)
        if not entry:
            continue
        raw_lineage = _clean_string(entry.get("narrowest_common_lineage", ""))
        lineage = _normalize(raw_lineage)
        level = lineage_lookup.get(lineage, "unknown")
        channel = "char" if entry.get("char_enz") else "unchar"
        points.append(
            {
                "level": level,
                "channel": channel,
                "mean_pid_all": max(0.0, min(1.0, float(metrics.get("mean_pid_all", 0.0)))),
                "n_total": float(metrics.get("n_total", 0.0)),
                "char_frac": 0.0
                if float(metrics.get("n_total", 0.0)) <= 0
                else max(
                    0.0,
                    min(1.0, float(metrics.get("n_char", 0.0)) / float(metrics.get("n_total", 1.0))),
                ),
            }
        )

    if not points:
        print("No OG PID points to plot.")
        return

    levels_present = {point["level"] for point in points}
    levels_to_plot = [lvl for lvl in LINEAGE_LEVELS if lvl in levels_present]
    if "unknown" in levels_present:
        levels_to_plot.append("unknown")

    if vert_resize:
        expanded = {"binomial_name", "family", "clade3", "clade4", "clade5"}
        compressed = {"genus", "order", "clade1", "clade2", "clade6", "clade7"}
        weights = {
            level: 1.25
            if level in expanded
            else 0.75
            if level in compressed
            else 1.0
            for level in levels_to_plot
        }
    else:
        weights = {level: 1.0 for level in levels_to_plot}

    total_height = sum(weights.values())
    y_positions: Dict[str, float] = {}
    cumulative = 0.0
    for level in levels_to_plot:
        weight = weights[level]
        center = total_height - (cumulative + weight / 2.0)
        y_positions[level] = center
        cumulative += weight
    rng = random.Random(0)

    fig, ax = plt.subplots(figsize=(4.0, 4.75))
    base_area = 6.5
    plasma = colormaps.get_cmap("plasma_r")
    norm = colors.Normalize(vmin=0.0, vmax=1.0)

    x_char: list[float] = []
    y_char: list[float] = []
    s_char: list[float] = []
    c_char: list[tuple[float, float, float, float]] = []
    x_unchar: list[float] = []
    y_unchar: list[float] = []
    s_unchar: list[float] = []

    points_by_level: Dict[str, list[dict]] = {level: [] for level in levels_to_plot}
    for point in points:
        if point["level"] in points_by_level:
            points_by_level[point["level"]].append(point)

    for level, level_points in points_by_level.items():
        if not level_points:
            continue
        if swarm:
            bins: Dict[int, list[dict]] = {}
            bin_width = max(swarm_bin_width, 1e-6)
            for point in level_points:
                bin_id = int(point["mean_pid_all"] / bin_width)
                bins.setdefault(bin_id, []).append(point)
            for bin_points in bins.values():
                bin_points.sort(key=lambda p: p["mean_pid_all"])
                offsets = [0.0]
                for idx in range(1, len(bin_points)):
                    step = swarm_step * ((idx + 1) // 2)
                    offsets.append(step if idx % 2 else -step)
                for point, offset in zip(bin_points, offsets):
                    point["y_offset"] = offset
        else:
            for point in level_points:
                point["y_offset"] = 0.0

    for point in points:
        level = point["level"]
        if level not in y_positions:
            continue
        y_pos = float(y_positions[level])
        if swarm:
            y_pos += float(point.get("y_offset", 0.0))
        elif jitter:
            y_pos += rng.uniform(-jitter_scale, jitter_scale)
        size = _size_from_n_total(point["n_total"], base_area, size_scale)
        if point["channel"] == "char":
            x_char.append(point["mean_pid_all"])
            y_char.append(y_pos)
            s_char.append(size)
            c_char.append(plasma(norm(point["char_frac"])))
        else:
            x_unchar.append(point["mean_pid_all"])
            y_unchar.append(y_pos)
            s_unchar.append(size)

    legend_handles = []
    if x_unchar:
        ax.scatter(
            x_unchar,
            y_unchar,
            s=s_unchar,
            facecolors="#BDBDBD",
            edgecolors="#000000",
            linewidths=0.5,
            alpha=0.9,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#BDBDBD",
                markeredgecolor="#000000",
                markersize=8,
                label="Uncharacterized OG",
            )
        )
    if x_char:
        ax.scatter(
            x_char,
            y_char,
            s=s_char,
            c=c_char,
            edgecolors="#000000",
            linewidths=0.5,
            alpha=0.9,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=plasma(norm(1.0)),
                markeredgecolor="#000000",
                markeredgewidth=0.5,
                markersize=8,
                label="Characterized OG",
            )
        )

    cumulative = 0.0
    for level in levels_to_plot[:-1]:
        cumulative += weights[level]
        divider = total_height - cumulative
        ax.axhline(divider, color="#cccccc", lw=0.8, zorder=0)

    ax.set_yticks([y_positions[level] for level in levels_to_plot])
    ax.set_yticklabels(
        [
            (
                f"Level {level.replace('clade', '')}"
                if swap_clade_labels and level.startswith("clade")
                else LINEAGE_LABELS.get(level, level.title())
            )
            for level in levels_to_plot
        ]
    )
    ax.set_xlabel("Mean Pairwise Identity")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0.0, total_height)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower right", frameon=False)

    sm = cm.ScalarMappable(norm=norm, cmap=plasma)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label("% Characterized", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote PID scatter to {output_path}")


def generate_copy_number_plot(
    orthogroups: Mapping[str, Mapping],
    lineage_lookup: Mapping[str, str],
    output_path: Path,
    dpi: int,
    jitter: bool,
    jitter_scale: float,
    swarm: bool,
    swarm_bin_width: float,
    swarm_step: float,
    vert_resize: bool,
    size_scale: str,
    swap_clade_labels: bool,
) -> None:
    """Plot OG mean uncharacterized copies per represented species by lineage level."""

    plt.style.use("default")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
        }
    )

    points: list[dict] = []
    for og_id, entry in orthogroups.items():
        raw_lineage = _clean_string(entry.get("narrowest_common_lineage", ""))
        lineage = _normalize(raw_lineage)
        level = lineage_lookup.get(lineage, "unknown")
        char_enz = entry.get("char_enz") or []
        unchar_enz = entry.get("unchar_enz") or []
        n_unchar = len(set(str(enzyme_id) for enzyme_id in unchar_enz))
        n_species = _count_unchar_species(entry)
        if n_unchar <= 0 or n_species <= 0:
            continue
        channel = "char" if char_enz else "unchar"
        n_char = len(set(str(enzyme_id) for enzyme_id in char_enz))
        n_total = n_char + n_unchar
        points.append(
            {
                "og_id": og_id,
                "level": level,
                "channel": channel,
                "copy_number": n_unchar / n_species,
                "n_unchar": float(n_unchar),
                "char_frac": 0.0 if n_total <= 0 else max(0.0, min(1.0, n_char / n_total)),
            }
        )

    if not points:
        print("No OG copy-number points to plot.")
        return

    levels_present = {point["level"] for point in points}
    levels_to_plot = [lvl for lvl in LINEAGE_LEVELS if lvl in levels_present]
    if "unknown" in levels_present:
        levels_to_plot.append("unknown")

    if vert_resize:
        expanded = {"binomial_name", "family", "clade3", "clade4", "clade5"}
        compressed = {"genus", "order", "clade1", "clade2", "clade6", "clade7"}
        weights = {
            level: 1.6
            if level in expanded
            else 1.15
            if level in compressed
            else 1.35
            for level in levels_to_plot
        }
    else:
        weights = {level: 1.35 for level in levels_to_plot}

    total_height = sum(weights.values())
    y_positions: Dict[str, float] = {}
    cumulative = 0.0
    for level in levels_to_plot:
        weight = weights[level]
        center = total_height - (cumulative + weight / 2.0)
        y_positions[level] = center
        cumulative += weight
    rng = random.Random(0)

    fig, ax = plt.subplots(figsize=(11, 10))
    point_area = 42.0
    plasma = colormaps.get_cmap("plasma_r")
    norm = colors.Normalize(vmin=0.0, vmax=1.0)
    lane_offset = 0.22
    lane_jitter = min(jitter_scale, 0.08)

    x_char: list[float] = []
    y_char: list[float] = []
    x_unchar: list[float] = []
    y_unchar: list[float] = []
    tests_by_level: Dict[str, Dict[str, object]] = {}

    points_by_level: Dict[str, list[dict]] = {level: [] for level in levels_to_plot}
    for point in points:
        if point["level"] in points_by_level:
            points_by_level[point["level"]].append(point)

    def p_to_stars(p_value: float | None) -> str:
        if p_value is None:
            return "n/a"
        if p_value < 1e-4:
            return "****"
        if p_value < 1e-3:
            return "***"
        if p_value < 1e-2:
            return "**"
        if p_value < 0.05:
            return "*"
        return "ns"

    for level, level_points in points_by_level.items():
        if not level_points:
            continue
        char_vals = [float(point["copy_number"]) for point in level_points if point["channel"] == "char"]
        unchar_vals = [float(point["copy_number"]) for point in level_points if point["channel"] == "unchar"]
        p_value = None
        if mannwhitneyu is not None and char_vals and unchar_vals:
            try:
                _, p_value = mannwhitneyu(char_vals, unchar_vals, alternative="two-sided", method="asymptotic")
            except TypeError:
                _, p_value = mannwhitneyu(char_vals, unchar_vals, alternative="two-sided")
        tests_by_level[level] = {
            "n_char": len(char_vals),
            "n_unchar": len(unchar_vals),
            "p_value": p_value,
            "stars": p_to_stars(p_value),
        }
        if swarm:
            bins: Dict[int, list[dict]] = {}
            bin_width = max(swarm_bin_width, 1e-6)
            for point in level_points:
                bin_id = int(point["copy_number"] / bin_width)
                bins.setdefault(bin_id, []).append(point)
            for bin_points in bins.values():
                bin_points.sort(key=lambda p: p["copy_number"])
                offsets = [0.0]
                for idx in range(1, len(bin_points)):
                    step = swarm_step * ((idx + 1) // 2)
                    offsets.append(step if idx % 2 else -step)
                for point, offset in zip(bin_points, offsets):
                    point["y_offset"] = offset
        else:
            for point in level_points:
                point["y_offset"] = 0.0

    max_copy_number = 0.0
    for point in points:
        level = point["level"]
        if level not in y_positions:
            continue
        y_pos = float(y_positions[level]) + (lane_offset if point["channel"] == "char" else -lane_offset)
        if swarm:
            y_pos += float(point.get("y_offset", 0.0))
        elif jitter:
            y_pos += rng.uniform(-lane_jitter, lane_jitter)
        max_copy_number = max(max_copy_number, float(point["copy_number"]))
        if point["channel"] == "char":
            x_char.append(point["copy_number"])
            y_char.append(y_pos)
        else:
            x_unchar.append(point["copy_number"])
            y_unchar.append(y_pos)

    legend_handles = []
    if x_unchar:
        ax.scatter(
            x_unchar,
            y_unchar,
            s=point_area,
            facecolors="#BDBDBD",
            edgecolors="#000000",
            linewidths=0.5,
            alpha=0.9,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#BDBDBD",
                markeredgecolor="#000000",
                markersize=8,
                label="Uncharacterized OG",
            )
        )
    if x_char:
        ax.scatter(
            x_char,
            y_char,
            s=point_area,
            c="#111111",
            edgecolors="#000000",
            linewidths=0.6,
            alpha=0.9,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#111111",
                markeredgecolor="#000000",
                markersize=8,
                label="Characterized OG",
            )
        )

    cumulative = 0.0
    for level in levels_to_plot[:-1]:
        cumulative += weights[level]
        divider = total_height - cumulative
        ax.axhline(divider, color="#cccccc", lw=0.8, zorder=0)

    ax.set_yticks([y_positions[level] for level in levels_to_plot])
    ax.set_yticklabels(
        [
            (
                f"Taxonomy\nLevel {level.replace('clade', '')}"
                if swap_clade_labels and level.startswith("clade")
                else LINEAGE_LABELS.get(level, level.title())
            )
            for level in levels_to_plot
        ]
    )
    max_copy_tick = max(1, math.ceil(max_copy_number))
    bracket_x = max_copy_tick + 0.08
    star_x = max_copy_tick + 0.14
    ax.set_xlabel("Mean Uncharacterized Copies per Species")
    ax.set_title("OG Copy Number by Narrowest Lineage Level", pad=20)
    ax.set_xlim(-0.05, max_copy_tick + 0.55)
    ax.set_xticks(list(range(0, max_copy_tick + 1)))
    ax.set_ylim(0.0, total_height)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(True)
    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower right", frameon=False)

    for level in levels_to_plot:
        test = tests_by_level.get(level)
        if not test:
            continue
        y_center = y_positions[level]
        y_low = y_center - lane_offset
        y_high = y_center + lane_offset
        ax.plot(
            [bracket_x, bracket_x + 0.03, bracket_x + 0.03, bracket_x],
            [y_low, y_low, y_high, y_high],
            color="#000000",
            lw=1.0,
            clip_on=False,
        )
        ax.text(
            star_x,
            y_center,
            str(test["stars"]),
            va="center",
            ha="left",
            fontsize=10,
            color="#000000",
        )

    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote copy-number scatter to {output_path}")
    print("Copy-number stats by lineage level (Mann-Whitney U, two-sided):")
    for level in levels_to_plot:
        test = tests_by_level.get(level, {})
        print(
            f"  {LINEAGE_LABELS.get(level, level.title())}: "
            f"n_char={test.get('n_char', 0)} "
            f"n_unchar={test.get('n_unchar', 0)} "
            f"p={test.get('p_value', 'NA')} "
            f"sig={test.get('stars', 'n/a')}"
        )
    if mannwhitneyu is None:
        print("  SciPy not available; significance labels marked as n/a.")


def main() -> None:
    args = parse_args()
    lineage_lookup = build_lineage_lookup(args.species_lineages)
    orthogroups = load_orthogroups(args.orthology_db)
    counts, narrowest_counts_by_name, lineage_counts_by_level = count_ogs_by_lineage_level(orthogroups, lineage_lookup)

    total_ogs = sum(
        counts[level]["char"] + counts[level]["unchar"] for level in counts
    )
    print(f"Loaded {len(orthogroups)} orthologous groups; plotting {total_ogs} entries.")
    generate_plot(counts, lineage_counts_by_level, args.output, args.dpi, args.swap_clade_to_tax_lv)
    if args.og_pid_tsv:
        og_pid = load_og_pid_table(args.og_pid_tsv)
        generate_pid_plot(
            orthogroups,
            lineage_lookup,
            og_pid,
            args.pid_output,
            args.dpi,
            args.pid_jitter,
            args.pid_jitter_scale,
            args.pid_swarm,
            args.pid_swarm_bin_width,
            args.pid_swarm_step,
            args.vert_resize_category_pid,
            args.pid_size_scale,
            args.swap_clade_to_tax_lv,
        )
    generate_copy_number_plot(
        orthogroups,
        lineage_lookup,
        args.copy_number_output,
        args.dpi,
        args.copy_number_jitter,
        args.copy_number_jitter_scale,
        args.copy_number_swarm,
        args.copy_number_swarm_bin_width,
        args.copy_number_swarm_step,
        args.vert_resize_category_pid,
        args.copy_number_size_scale,
        args.swap_clade_to_tax_lv,
    )
    species_paths = build_species_paths(args.species_lineages) if (args.sunburst_output or args.sunburst_clade_output) else []
    if args.sunburst_output:
        levels = ["CLADE3", "FAMILY", "GENUS", "SPECIES"]
        label_levels = {"CLADE3", "FAMILY", "GENUS", "SPECIES"}
        sunburst_data = build_sunburst(species_paths, narrowest_counts_by_name, levels, label_levels)
        save_sunburst(sunburst_data, args.sunburst_output)
    if args.sunburst_clade_output:
        levels = ["CLADE7", "CLADE6", "CLADE5", "CLADE4", "CLADE3"]
        label_levels = set(levels)
        sunburst_data = build_sunburst(species_paths, narrowest_counts_by_name, levels, label_levels)
        save_sunburst(sunburst_data, args.sunburst_clade_output)


if __name__ == "__main__":
    main()
