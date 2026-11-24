#!/usr/bin/env python3
"""Visualize unique SMILES counts for sequence-associated vs non-sequenced compounds.

Each category shows one stacked bar: the base captures compounds linked to
enzymes with sequences (seq_assoc) and the hatched top captures compounds only
observed with non-sequenced enzymes (no_seq_assoc). Uniqueness is defined by
SMILES. Acceptors are grouped by NPClassifier superclass (or pathway fallback),
while donors are grouped by donor type.

Example:
    python code/database/substrate_classes_by_seq.py \
        data/database/BAHDv8.pfam.og.struct.json \
        --npclassifier-schema data/reference/npclassifier_schema.json \
        --color-choices data/reference/color/color_choices.json \
        --output results/figures/database/01_results_database_analysis/substrate_classes_by_seq.pdf
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NA_VALUES = {"", "NA", "N/A", None}
CHANNELS = ("seq_assoc", "no_seq_assoc")
DONOR_LABELS = {
    "aliphatic": "Aliphatic",
    "aromatic": "Aromatic",
}
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
AXIS_LABEL_ROTATION = 35
UNCLASSIFIED_SUPERCLASS = "Unclassified"
UNCLASSIFIED_FALLBACK_COLOR = "#ffffff"
SEQ_LEGEND_COLORS = ("#c62828", "#fbc02d", "#2e7d32", "#1565c0")
LEGEND_BOX_SCALE = 2.0


class MultiColorLegendPatch:
    """Lightweight handle to render a multi-color legend rectangle."""

    def __init__(self, colors: Sequence[str], edgecolor: str | None = None):
        self.colors = list(colors)
        self.edgecolor = edgecolor


class MultiColorLegendHandler(HandlerPatch):
    """Custom legend handler that draws adjacent rectangles for each color."""

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        colors = orig_handle.colors or ["#999999"]
        edgecolor = getattr(orig_handle, "edgecolor", "#000000")
        num = max(1, len(colors))
        square_size = min(width, height) * LEGEND_BOX_SCALE
        offset_x = xdescent + (width - square_size) / 2.0
        offset_y = ydescent + (height - square_size) / 2.0
        slice_width = square_size / num
        artists = []
        for idx, color in enumerate(colors):
            edgecolor = "none" if edgecolor in (None, "", "none") else edgecolor
            linewidth = 0.0 if edgecolor == "none" else 0.8
            rect = plt.Rectangle(
                (offset_x + idx * slice_width, offset_y),
                slice_width,
                square_size,
                facecolor=color,
                edgecolor=edgecolor,
                linewidth=linewidth,
                transform=trans,
            )
            artists.append(rect)
        return artists


class ClassBreakLegendPatch:
    """Handle representing the small vertical class-break indicator."""

    def __init__(
        self,
        facecolor: str = "#ffffff",
        edgecolor: str = "#000000",
        linecolor: str = "#000000",
    ):
        self.facecolor = facecolor
        self.edgecolor = edgecolor
        self.linecolor = linecolor


class ClassBreakLegendHandler(HandlerPatch):
    """Draw a square with a horizontal line through the center."""

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        square_size = min(width, height) * LEGEND_BOX_SCALE
        offset_x = xdescent + (width - square_size) / 2.0
        offset_y = ydescent + (height - square_size) / 2.0
        rect = plt.Rectangle(
            (offset_x, offset_y),
            square_size,
            square_size,
            facecolor=orig_handle.facecolor,
            edgecolor=orig_handle.edgecolor,
            linewidth=1.0,
            transform=trans,
        )
        line = Line2D(
            [offset_x, offset_x + square_size],
            [offset_y + square_size / 2.0, offset_y + square_size / 2.0],
            color=orig_handle.linecolor,
            linewidth=1.2,
            transform=trans,
        )
        return [rect, line]


class SquarePatchHandler(HandlerPatch):
    """Ensure legend patches render as squares regardless of layout."""

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        square_size = min(width, height) * LEGEND_BOX_SCALE
        offset_x = xdescent + (width - square_size) / 2.0
        offset_y = ydescent + (height - square_size) / 2.0
        rect = plt.Rectangle(
            (offset_x, offset_y),
            square_size,
            square_size,
            facecolor=orig_handle.get_facecolor(),
            edgecolor=orig_handle.get_edgecolor(),
            linewidth=orig_handle.get_linewidth(),
            hatch=orig_handle.get_hatch(),
            transform=trans,
        )
        return [rect]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a paired bar plot summarizing unique SMILES counts for "
            "sequenced vs non-sequenced enzymes."
        )
    )
    parser.add_argument(
        "json_db",
        type=Path,
        help="Path to the FuncZymeDB JSON database (e.g., data/database/BAHDv8.pfam.og.struct.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures/database/01_results_database_analysis/substrate_classes_by_seq.pdf"),
        help="Path to save the output figure (default: results/figures/database/01_results_database_analysis/substrate_classes_by_seq.pdf).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution (dots per inch) for the saved figure (default: 300).",
    )
    parser.add_argument(
        "--npclassifier-schema",
        type=Path,
        default=Path("data/reference/npclassifier_schema.json"),
        help=(
            "Path to the NPClassifier schema JSON file used to align classes and "
            "superclasses (default: data/reference/npclassifier_schema.json)."
        ),
    )
    parser.add_argument(
        "--color-choices",
        type=Path,
        help=(
            "Optional JSON file specifying preferred colors for NPClassifier superclasses "
            "and pathways (e.g., data/reference/color/color_choices.json)."
        ),
    )
    return parser.parse_args()


def load_database(path: Path) -> Dict:
    if not path.is_file():
        raise FileNotFoundError(f"Database file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_color_choices(path: Path | None) -> Dict[str, str]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Color choices file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse color choices JSON at {path}: {exc}") from exc

    color_lookup: Dict[str, str] = {}
    for block in ("superclasses", "pathways"):
        entries = payload.get(block) or {}
        if not isinstance(entries, dict):
            continue
        for name, info in entries.items():
            if not isinstance(info, dict):
                continue
            hex_color = info.get("hex")
            if isinstance(hex_color, str) and hex_color:
                color_lookup[str(name)] = hex_color
    return color_lookup


def has_sequence(enzyme_record: Mapping) -> bool:
    fasta_id = str(enzyme_record.get("fasta_id") or "").strip()
    if fasta_id.upper() in NA_VALUES:
        return False
    return bool(fasta_id)


def map_enzyme_sequence_status(enzymes: Mapping[str, Mapping]) -> Dict[str, bool]:
    status: Dict[str, bool] = {}
    for enzyme_id, record in enzymes.items():
        status[enzyme_id] = has_sequence(record or {})
    return status


def collect_compound_usage(
    reactions: Mapping[str, Mapping],
    compounds: Mapping[str, Mapping],
    enzyme_status: Mapping[str, bool],
) -> Tuple[
    Dict[str, Dict[str, Set[str]]],
    Dict[str, Dict[str, Set[str]]],
    Set[str],
    Set[str],
]:
    acceptor_usage: Dict[str, Dict[str, Set[str]]] = defaultdict(
        lambda: {"seq_assoc": set(), "no_seq_assoc": set()}
    )
    donor_usage: Dict[str, Dict[str, Set[str]]] = defaultdict(
        lambda: {"seq_assoc": set(), "no_seq_assoc": set()}
    )
    missing_acceptors: Set[str] = set()
    missing_donors: Set[str] = set()

    for reaction in reactions.values():
        enzyme_id = reaction.get("enzyme_id")
        if not enzyme_id:
            continue
        status = enzyme_status.get(enzyme_id, False)
        channel = "seq_assoc" if status else "no_seq_assoc"

        for acceptor in reaction.get("acceptors") or []:
            record = compounds.get(acceptor)
            if not record:
                missing_acceptors.add(str(acceptor))
                continue
            if not has_structure(record):
                continue
            acceptor_usage[acceptor][channel].add(enzyme_id)

        for donor in reaction.get("donors") or []:
            record = compounds.get(donor)
            if not record:
                missing_donors.add(str(donor))
                continue
            if not is_valid_donor_record(record):
                continue
            if not has_structure(record):
                continue
            donor_usage[donor][channel].add(enzyme_id)

    return acceptor_usage, donor_usage, missing_acceptors, missing_donors


def has_structure(record: Mapping) -> bool:
    smiles = str(record.get("smiles") or "").strip()
    if not smiles:
        return False
    return smiles.upper() not in NA_VALUES


def get_smiles_key(record: Mapping) -> str:
    smiles = str(record.get("smiles") or "").strip()
    if not smiles:
        return ""
    if smiles.upper() in NA_VALUES:
        return ""
    return smiles


def is_valid_donor_record(record: Mapping) -> bool:
    # Donor and product flags are independent roles across reactions.
    return bool(record) and record.get("is_donor") is True


def load_npclassifier_hierarchy(schema_path: Path) -> Dict[str, List[str]]:
    if not schema_path.is_file():
        raise FileNotFoundError(
            f"NPClassifier schema file not found: {schema_path}"
        )
    with schema_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    class_table = payload.get("Class") or {}
    superclass_table = payload.get("Superclass") or {}
    class_hierarchy = payload.get("Class_hierarchy") or {}
    inverse_super = {idx: name for name, idx in superclass_table.items()}

    class_to_super: Dict[str, List[str]] = {}
    for class_name, class_idx in class_table.items():
        node = class_hierarchy.get(str(class_idx)) or {}
        super_entries = node.get("Superclass") or []
        if not isinstance(super_entries, list):
            continue
        super_names = [
            inverse_super[super_idx]
            for super_idx in super_entries
            if super_idx in inverse_super
        ]
        if super_names:
            class_to_super[class_name] = super_names
    return class_to_super


def normalize_npclassifier_field(values: Iterable[str] | str | None) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values_iterable: Iterable[str] = [values]
    else:
        values_iterable = values
    cleaned: List[str] = []
    for raw in values_iterable:
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item or item.upper() in NA_VALUES:
            continue
        cleaned.append(item)
    return cleaned


def select_superclass_and_class(
    record: Mapping,
    class_to_super: Mapping[str, Sequence[str]],
) -> Tuple[str, str, str | None]:
    npclassifier = record.get("npclassifier") or {}
    super_candidates = normalize_npclassifier_field(npclassifier.get("superclass_results"))
    class_candidates = normalize_npclassifier_field(npclassifier.get("class_results"))
    pathway_candidates = normalize_npclassifier_field(npclassifier.get("pathway_results"))

    class_mappings: List[Tuple[str, Sequence[str]]] = [
        (cls_name, class_to_super.get(cls_name) or [])
        for cls_name in class_candidates
        if class_to_super.get(cls_name)
    ]

    for super_name in super_candidates:
        for cls_name, allowed_supers in class_mappings:
            if super_name in allowed_supers:
                return super_name, "primary", cls_name

    if not super_candidates and class_mappings:
        cls_name, allowed_supers = class_mappings[0]
        if allowed_supers:
            return allowed_supers[0], "primary", cls_name

    if super_candidates:
        return super_candidates[0], "primary", None

    if pathway_candidates:
        return pathway_candidates[0], "fallback", None

    return UNCLASSIFIED_SUPERCLASS, "default", None


def donor_type(record: Mapping) -> str:
    aromatic = bool(record.get("aromatic"))
    aliphatic = bool(record.get("aliphatic"))
    if aromatic and not aliphatic:
        return "aromatic"
    if aliphatic and not aromatic:
        return "aliphatic"
    if aromatic or aliphatic:
        # Compounds flagged as both aromatic and aliphatic are rare; treat them as unassigned.
        return "unassigned"
    return "unassigned"


def aggregate_compound_counts(
    compounds: Mapping[str, Mapping],
    acceptor_usage: Mapping[str, Mapping[str, Set[str]]],
    donor_usage: Mapping[str, Mapping[str, Set[str]]],
    class_to_super: Mapping[str, Sequence[str]],
) -> Tuple[
    List[str],
    Dict[str, Dict[str, int]],
    Dict[str, Dict[str, List[Tuple[str, int]]]],
    List[str],
    Dict[str, Dict[str, int]],
    Dict[str, str],
    Dict[str, Dict[str, int]],
    List[str],
]:
    superclass_counts: Dict[str, Dict[str, Set[str]]] = defaultdict(
        lambda: {"seq_assoc": set(), "no_seq_assoc": set()}
    )
    superclass_class_breaks: Dict[str, Dict[str, MutableMapping[str, Set[str]]]] = defaultdict(
        lambda: {"seq_assoc": defaultdict(set), "no_seq_assoc": defaultdict(set)}
    )
    donor_counts: Dict[str, Dict[str, Set[str]]] = defaultdict(
        lambda: {"seq_assoc": set(), "no_seq_assoc": set()}
    )
    superclass_label_sources: Dict[str, Set[str]] = defaultdict(set)

    acceptor_smiles_members: Dict[str, List[Tuple[str, Mapping]]] = defaultdict(list)
    acceptor_smiles_usage: Dict[str, Dict[str, bool]] = defaultdict(
        lambda: {"seq_assoc": False, "no_seq_assoc": False}
    )
    for compound_name, usage in acceptor_usage.items():
        record = compounds.get(compound_name)
        if not record or not record.get("is_acceptor"):
            continue
        smiles_key = get_smiles_key(record)
        if not smiles_key:
            continue
        acceptor_smiles_members[smiles_key].append((compound_name, record))
        if usage.get("seq_assoc"):
            acceptor_smiles_usage[smiles_key]["seq_assoc"] = True
        if usage.get("no_seq_assoc"):
            acceptor_smiles_usage[smiles_key]["no_seq_assoc"] = True

    for smiles_key, members in acceptor_smiles_members.items():
        members_sorted = sorted(members, key=lambda item: str(item[0]).lower())
        representative_record = members_sorted[0][1]
        superclass, superclass_source, primary_class = select_superclass_and_class(
            representative_record,
            class_to_super,
        )
        superclass_label_sources[superclass].add(superclass_source)
        has_seq_assoc = acceptor_smiles_usage[smiles_key]["seq_assoc"]
        has_no_seq = acceptor_smiles_usage[smiles_key]["no_seq_assoc"]

        if has_seq_assoc:
            superclass_counts[superclass]["seq_assoc"].add(smiles_key)
            if primary_class:
                superclass_class_breaks[superclass]["seq_assoc"][primary_class].add(smiles_key)
        if has_no_seq and not has_seq_assoc:
            superclass_counts[superclass]["no_seq_assoc"].add(smiles_key)
            if primary_class:
                superclass_class_breaks[superclass]["no_seq_assoc"][primary_class].add(smiles_key)

    donor_smiles_status: Dict[str, Dict[str, bool]] = defaultdict(
        lambda: {"seq_assoc": False, "no_seq_assoc": False}
    )
    donor_smiles_donor_type: Dict[str, Set[str]] = defaultdict(set)
    donor_smiles_names: Dict[str, Set[str]] = defaultdict(set)
    for compound_name, record in compounds.items():
        if not is_valid_donor_record(record):
            continue
        smiles_key = get_smiles_key(record)
        if not smiles_key:
            continue
        donor_smiles_donor_type[smiles_key].add(donor_type(record))
        donor_smiles_names[smiles_key].add(str(compound_name))
        usage = donor_usage.get(compound_name, {})
        if usage.get("seq_assoc"):
            donor_smiles_status[smiles_key]["seq_assoc"] = True
        if usage.get("no_seq_assoc"):
            donor_smiles_status[smiles_key]["no_seq_assoc"] = True

    unassigned_donor_names: Set[str] = set()
    for smiles_key, dtype_set in donor_smiles_donor_type.items():
        has_seq_assoc = donor_smiles_status[smiles_key]["seq_assoc"]
        has_no_seq = donor_smiles_status[smiles_key]["no_seq_assoc"]
        if len(dtype_set) == 1:
            dtype = next(iter(dtype_set))
        else:
            dtype = "unassigned"
        if dtype == "unassigned":
            unassigned_donor_names.update(donor_smiles_names.get(smiles_key, set()))
        if has_seq_assoc:
            donor_counts[dtype]["seq_assoc"].add(smiles_key)
        else:
            # Include donor compounds with no sequenced association, including those
            # that have no reaction evidence at all.
            if has_no_seq or not has_seq_assoc:
                donor_counts[dtype]["no_seq_assoc"].add(smiles_key)

    def _sort_superclass(name: str) -> Tuple[int, str]:
        seq_count = len(superclass_counts[name]["seq_assoc"])
        no_seq_count = len(superclass_counts[name]["no_seq_assoc"])
        total = seq_count + no_seq_count
        return (-total, name.lower())

    superclass_list = [
        name
        for name in sorted(superclass_counts.keys(), key=_sort_superclass)
        if any(superclass_counts[name][channel] for channel in CHANNELS)
    ]

    if UNCLASSIFIED_SUPERCLASS in superclass_list:
        superclass_list = [
            name for name in superclass_list if name != UNCLASSIFIED_SUPERCLASS
        ] + [UNCLASSIFIED_SUPERCLASS]

    superclass_totals: Dict[str, Dict[str, int]] = {}
    superclass_break_details: Dict[str, Dict[str, List[Tuple[str, int]]]] = {}
    for name in superclass_list:
        superclass_totals[name] = {
            channel: len(superclass_counts[name][channel]) for channel in CHANNELS
        }
        channel_breaks: Dict[str, List[Tuple[str, int]]] = {}
        for channel in CHANNELS:
            class_sets = superclass_class_breaks[name][channel]
            contributions = [
                (cls_name, len(compounds_set))
                for cls_name, compounds_set in class_sets.items()
                if compounds_set
            ]
            contributions.sort(key=lambda item: (-item[1], item[0].lower()))
            channel_breaks[channel] = contributions
        superclass_break_details[name] = channel_breaks

    donor_order_preferred = ["aliphatic", "aromatic", "unassigned"]
    donor_list = [
        dtype
        for dtype in donor_order_preferred
        if dtype in donor_counts
        and dtype != "unassigned"
        and any(donor_counts[dtype][channel] for channel in CHANNELS)
    ]
    for dtype in donor_counts:
        if (
            dtype not in donor_list
            and dtype != "unassigned"
            and any(donor_counts[dtype][channel] for channel in CHANNELS)
        ):
            donor_list.append(dtype)
    def _donor_sort_key(dtype: str) -> Tuple[int, int, str]:
        seq_count = len(donor_counts[dtype]["seq_assoc"])
        no_seq_count = len(donor_counts[dtype]["no_seq_assoc"])
        total = seq_count + no_seq_count
        try:
            pref_rank = donor_order_preferred.index(dtype)
        except ValueError:
            pref_rank = len(donor_order_preferred)
        return (-total, pref_rank, dtype.lower())

    donor_list.sort(key=_donor_sort_key)

    donor_totals: Dict[str, Dict[str, int]] = {
        dtype: {channel: len(donor_counts[dtype][channel]) for channel in CHANNELS}
        for dtype in donor_list
    }
    donor_breakdown_totals: Dict[str, Dict[str, int]] = {
        dtype: {channel: len(donor_counts[dtype][channel]) for channel in CHANNELS}
        for dtype in donor_order_preferred
        if dtype in donor_counts and any(donor_counts[dtype][channel] for channel in CHANNELS)
    }

    superclass_display_labels: Dict[str, str] = {}
    for name in superclass_list:
        sources = superclass_label_sources.get(name, set())
        if name == UNCLASSIFIED_SUPERCLASS:
            superclass_display_labels[name] = UNCLASSIFIED_SUPERCLASS
        elif sources and "primary" not in sources:
            superclass_display_labels[name] = f"{name} (p)"
        else:
            superclass_display_labels[name] = name

    return (
        superclass_list,
        superclass_totals,
        superclass_break_details,
        donor_list,
        donor_totals,
        superclass_display_labels,
        donor_breakdown_totals,
        sorted(unassigned_donor_names),
    )


def count_unique_compounds_with_smiles(compounds: Mapping[str, Mapping]) -> Tuple[int, int]:
    donor_smiles: Set[str] = set()
    acceptor_smiles: Set[str] = set()
    for _, record in compounds.items():
        if not record or not has_structure(record):
            continue
        smiles_key = get_smiles_key(record)
        if not smiles_key:
            continue
        if is_valid_donor_record(record):
            donor_smiles.add(smiles_key)
        if record.get("is_acceptor"):
            acceptor_smiles.add(smiles_key)
    return len(donor_smiles), len(acceptor_smiles)


def draw_class_breaks(
    ax: plt.Axes,
    center_x: float,
    width: float,
    breaks: Sequence[Tuple[str, int]],
    total_height: int,
    color: str,
    base: float = 0.0,
) -> None:
    if not breaks or total_height <= 0:
        return
    running = 0
    # Skip the final cumulative to avoid drawing on the top edge.
    for _, count in breaks[:-1]:
        running += count
        if running <= 0 or running >= total_height:
            continue
        ax.hlines(
            base + running,
            center_x - width / 2.0,
            center_x + width / 2.0,
            colors=color,
            linewidth=0.8,
            linestyles="-",
            zorder=6,
        )


def render_plot(
    output_path: Path,
    dpi: int,
    superclass_list: Sequence[str],
    superclass_totals: Mapping[str, Mapping[str, int]],
    superclass_breaks: Mapping[str, Mapping[str, Sequence[Tuple[str, int]]]],
    donor_list: Sequence[str],
    donor_totals: Mapping[str, Mapping[str, int]],
    superclass_display_labels: Mapping[str, str],
    color_lookup: Mapping[str, str] | None = None,
) -> None:
    if not superclass_list and not donor_list:
        raise ValueError("No compounds matched the requested criteria; nothing to plot.")

    plt.rcParams.update(
        {
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "font.size": 11,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "text.usetex": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_facecolor("#ffffff")

    bar_width = 0.7
    edge_color = "#000000"

    color_lookup = color_lookup or {}
    if superclass_list:
        cmap = plt.get_cmap("tab20", len(superclass_list))
        color_samples = cmap(range(len(superclass_list)))
    else:
        color_samples = []

    def _resolve_color(name: str, default_color):
        if color_lookup:
            candidates = [name]
            if name.endswith(" (pathway)"):
                candidates.append(name[: -len(" (pathway)")])
            for candidate in candidates:
                match = color_lookup.get(candidate)
                if match:
                    return match
        return default_color

    superclass_colors = (
        {
            name: _resolve_color(name, color_samples[idx])
            for idx, name in enumerate(superclass_list)
        }
        if superclass_list
        else {}
    )

    spacing = 1.3
    donor_positions = np.arange(len(donor_list), dtype=float) * spacing
    super_positions = (
        np.arange(len(superclass_list), dtype=float) * spacing
        + spacing * len(donor_list)
        + spacing
    )

    max_height = 0

    def _draw_stacked_bar(
        center_x: float,
        base_color: str,
        seq_height: int,
        no_seq_height: int,
        class_breaks_seq: Sequence[Tuple[str, int]] | None = None,
        class_breaks_no_seq: Sequence[Tuple[str, int]] | None = None,
        hatch_edge_color: str = "#000000",
        seq_hatch: str | None = None,
        no_seq_hatch: str | None = None,
    ) -> int:
        total = seq_height + no_seq_height
        if seq_height > 0:
            ax.bar(
                center_x,
                seq_height,
                width=bar_width,
                color=base_color,
                edgecolor=edge_color,
                linewidth=1.0,
                hatch=seq_hatch,
                zorder=4,
            )
            draw_class_breaks(
                ax,
                center_x,
                bar_width,
                class_breaks_seq or [],
                seq_height,
                "#000000",
                base=0.0,
            )
        if no_seq_height > 0:
            ax.bar(
                center_x,
                no_seq_height,
                width=bar_width,
                bottom=seq_height,
                color="#ffffff",
                edgecolor=edge_color,
                linewidth=1.0,
                hatch=no_seq_hatch,
                zorder=5,
            )
            draw_class_breaks(
                ax,
                center_x,
                bar_width,
                class_breaks_no_seq or [],
                no_seq_height,
                "#000000",
                base=seq_height,
            )
        if total > 0:
            ax.text(
                center_x,
                total + 0.3,
                str(total),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#111111",
                zorder=7,
            )
        return total

    for idx, dtype in enumerate(donor_list):
        center_x = donor_positions[idx]
        seq_height = donor_totals[dtype].get("seq_assoc", 0)
        no_seq_height = donor_totals[dtype].get("no_seq_assoc", 0)
        facecolor = "#000000"
        total = _draw_stacked_bar(
            center_x,
            facecolor,
            seq_height,
            no_seq_height,
            hatch_edge_color="#ffffff",
            seq_hatch=None,
            no_seq_hatch=None,
        )
        max_height = max(max_height, total)

    for idx, name in enumerate(superclass_list):
        center_x = super_positions[idx]
        seq_height = superclass_totals[name].get("seq_assoc", 0)
        no_seq_height = superclass_totals[name].get("no_seq_assoc", 0)
        hatch_pattern = None
        total = _draw_stacked_bar(
            center_x,
            superclass_colors[name],
            seq_height,
            no_seq_height,
            superclass_breaks[name].get("seq_assoc"),
            superclass_breaks[name].get("no_seq_assoc"),
            seq_hatch=hatch_pattern,
            no_seq_hatch=None,
        )
        max_height = max(max_height, total)

    if superclass_list and donor_list:
        separator = (donor_positions[-1] + super_positions[0]) / 2.0
        ax.axvline(separator, color="#000000", linewidth=1.0, linestyle=":", zorder=3)

    xpos = np.concatenate([donor_positions, super_positions])
    labels = [
        f"{DONOR_LABELS.get(dtype, dtype.title())} Donors" for dtype in donor_list
    ] + [superclass_display_labels.get(name, name) for name in superclass_list]
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=AXIS_LABEL_ROTATION, ha="right")

    ax.set_ylabel("Unique Compound Count")
    ax.set_title("BAHD Substrate Space by Biochemical Category")
    ax.set_ylim(0, max(max_height * 1.15, 1.0))

    multi_color_handle = MultiColorLegendPatch(SEQ_LEGEND_COLORS)
    no_seq_patch = Patch(
        facecolor="#ffffff",
        edgecolor="#000000",
        linewidth=1.0,
    )
    unclassified_patch = Patch(
        facecolor=superclass_colors.get(UNCLASSIFIED_SUPERCLASS, UNCLASSIFIED_FALLBACK_COLOR),
        edgecolor="#000000",
        linewidth=1.0,
    )
    class_break_patch = ClassBreakLegendPatch()
    legend_handles = [multi_color_handle, no_seq_patch, unclassified_patch, class_break_patch]
    legend_labels = [
        "Compounds associated with a sequenced BAHD (various colors)",
        "Compounds associated with no sequenced BAHD",
        "Unclassified compounds (NPClassifier)",
        "Denotes unique classes within a superclass",
    ]
    ax.legend(
        handles=legend_handles,
        labels=legend_labels,
        handler_map={
            MultiColorLegendPatch: MultiColorLegendHandler(),
            ClassBreakLegendPatch: ClassBreakLegendHandler(),
            Patch: SquarePatchHandler(),
        },
        loc="upper right",
        frameon=False,
        fontsize=10,
        labelspacing=1.2,
        handletextpad=1.2,
        borderpad=0.8,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if xpos.size:
        leftmost = min(xpos) - bar_width * 2.0
        rightmost = max(xpos) + bar_width * 2.0
        ax.set_xlim(leftmost, rightmost)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    payload = load_database(args.json_db)

    enzymes = payload.get("enzymes") or {}
    reactions = payload.get("reactions") or {}
    compounds = payload.get("compounds") or {}

    enzyme_status = map_enzyme_sequence_status(enzymes)
    (
        acceptor_usage,
        donor_usage,
        missing_acceptors,
        missing_donors,
    ) = collect_compound_usage(reactions, compounds, enzyme_status)

    if missing_acceptors:
        print(
            f"Warning: {len(missing_acceptors)} acceptor names were not found in the compound table."
        )
    if missing_donors:
        print(
            f"Warning: {len(missing_donors)} donor names were not found in the compound table."
        )

    class_super_map = load_npclassifier_hierarchy(args.npclassifier_schema)

    (
        superclass_list,
        superclass_totals,
        superclass_breaks,
        donor_list,
        donor_totals,
        superclass_display_labels,
        donor_breakdown_totals,
        unassigned_donor_names,
    ) = aggregate_compound_counts(
        compounds,
        acceptor_usage,
        donor_usage,
        class_super_map,
    )
    if superclass_list:
        print("Acceptor tallies by category (sequenced | no sequenced):")
        for name in superclass_list:
            seq_count = superclass_totals[name].get("seq_assoc", 0)
            no_seq_count = superclass_totals[name].get("no_seq_assoc", 0)
            label = superclass_display_labels.get(name, name)
            print(f"  {label}: {seq_count} seq, {no_seq_count} no seq")

    total_acceptors_no_seq = sum(
        channel_counts.get("no_seq_assoc", 0) for channel_counts in superclass_totals.values()
    )
    total_donors_no_seq = sum(
        channel_counts.get("no_seq_assoc", 0) for channel_counts in donor_breakdown_totals.values()
    )
    print(
        "Compounds in no-sequence bucket -> "
        f"acceptors: {total_acceptors_no_seq}, donors: {total_donors_no_seq}"
    )
    if donor_breakdown_totals:
        print("Donor SMILES breakdown by donor type (sequenced | no-sequence):")
        for dtype in ("aliphatic", "aromatic", "unassigned"):
            if dtype not in donor_breakdown_totals:
                continue
            seq_count = donor_breakdown_totals[dtype].get("seq_assoc", 0)
            no_seq_count = donor_breakdown_totals[dtype].get("no_seq_assoc", 0)
            print(f"  {dtype}: {seq_count} seq, {no_seq_count} no seq")
    if unassigned_donor_names:
        print("Unassigned donor compound names:")
        for name in unassigned_donor_names:
            print(f"  {name}")
    else:
        print("Unassigned donor compound names: none")
    total_donors_with_smiles, total_acceptors_with_smiles = count_unique_compounds_with_smiles(
        compounds
    )
    print(
        "Unique compounds with SMILES (all compounds table) -> "
        f"acceptors: {total_acceptors_with_smiles}, donors: {total_donors_with_smiles}"
    )

    render_plot(
        args.output,
        args.dpi,
        superclass_list,
        superclass_totals,
        superclass_breaks,
        donor_list,
        donor_totals,
        superclass_display_labels,
        load_color_choices(args.color_choices) if args.color_choices else {},
    )
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
