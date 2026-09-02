#!/usr/bin/env python3
"""
Plot per-species BAHD prediction coverage across the uncharacterized sequence set.

This mirrors the stage-3 species progression categories:
    - Characterized
    - OG & AI
    - OG-only
    - AI-only
    - Unknown

Unlike the earlier model-species figure, counts here are computed on deduplicated
amino-acid sequences within each species so repeated FASTA records do not inflate
coverage.

Example:
    python code/viz/plot_unchar_species_prediction_coverage.py \
        --og-tsv data/funcpred/og/work/outputs/uncharBAHD_FP_OG.annotated.tsv \
        --ai-sequence-summary data/ml/prediction/unchar_BAHD_predictions_all_species.sequence_summary.tsv \
        --output-prefix results/figures/ml/06_results_webtool_and_proteomes/unchar_species_prediction_coverage \
        --format pdf
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
CATEGORY_COLORS = {
    "Characterized": "#BDBDBD",
    "OG & AI": "#7E03A7",
    "OG-only": "#F89540",
    "AI-only": "#CB4777",
    "Unknown": "#FFFFFF",
}
STACK_SEQUENCE = ["Characterized", "OG & AI", "AI-only", "OG-only", "Unknown"]
LEGEND_SEQUENCE = ["Unknown", "OG-only", "AI-only", "OG & AI", "Characterized"]
CODE_COLUMNS = (
    "FOUR_LETTER_NAME",
    "FIVE_LETTER_NAME",
    "THREE_LETTER_NAME",
)
MISSING_TOKENS = {"", "NA", "N/A", "NONE", "NULL", "NAN"}
PORTRAIT_FIGSIZE = (8.5, 11.0)
LANDSCAPE_FIGSIZE = (14.0, 6.0)

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)


@dataclass(frozen=True)
class SpeciesCoverage:
    species: str
    species_code: str
    characterized: int
    novel_unique: int
    og_count: int
    ai_count: int
    overlap_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--og-tsv",
        default="data/funcpred/og/work/outputs/uncharBAHD_FP_OG.annotated.tsv",
        type=Path,
        help="Annotated FuncPred-OG TSV for the uncharacterized BAHD set.",
    )
    parser.add_argument(
        "--ai-sequence-summary",
        required=True,
        type=Path,
        help="AI per-sequence summary TSV covering the uncharacterized BAHD set.",
    )
    parser.add_argument(
        "--ai-mode",
        default="esm3_concat",
        help="mode_alias to use from the AI sequence summary TSV.",
    )
    parser.add_argument(
        "--characterized-db",
        default="data/database/BAHDv8.pfam.og.struct.json",
        type=Path,
        help="Characterized BAHD database JSON.",
    )
    parser.add_argument(
        "--characterized-fasta",
        default="data/database/BAHDv8.pfam.fa",
        type=Path,
        help="Characterized BAHD FASTA used for sequence-level deduplication.",
    )
    parser.add_argument(
        "--unchar-fasta",
        default="data/orthology/unchar_BAHD.fa",
        type=Path,
        help="Uncharacterized BAHD FASTA used for sequence-level deduplication.",
    )
    parser.add_argument(
        "--species-lineages",
        default="data/orthology/BAHDv8_species_lineages.tsv",
        type=Path,
        help="Species lineage TSV used to map species codes back to binomials.",
    )
    parser.add_argument(
        "--output-prefix",
        default="results/figures/ml/06_results_webtool_and_proteomes/unchar_species_prediction_coverage",
        type=Path,
        help="Output prefix for the figure and counts TSV.",
    )
    parser.add_argument(
        "--format",
        default="pdf",
        choices=("pdf", "png", "svg"),
        help="Figure format.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Raster DPI for png output.",
    )
    return parser.parse_args()


def normalize_sequence(sequence: str) -> str:
    return "".join(str(sequence).split()).upper()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.upper() in MISSING_TOKENS else text


def read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    records[current_id] = normalize_sequence("".join(chunks))
                current_id = line[1:].split()[0]
                chunks = []
                continue
            chunks.append(line)
    if current_id is not None:
        records[current_id] = normalize_sequence("".join(chunks))
    return records


def load_species_mappings(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    code_to_species: dict[str, str] = {}
    species_to_four: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            species = clean_text(row.get("BINOMIAL_NAME"))
            if not species:
                continue
            four_letter = clean_text(row.get("FOUR_LETTER_NAME"))
            if four_letter:
                species_to_four.setdefault(species, four_letter)
                code_to_species.setdefault(four_letter, species)
            for column in CODE_COLUMNS:
                code = clean_text(row.get(column))
                if not code:
                    continue
                code_to_species.setdefault(code, species)
                if len(code) > 4:
                    code_to_species.setdefault(code[:4], species)
    return code_to_species, species_to_four


def species_from_fasta_id(fasta_id: str, code_to_species: Mapping[str, str]) -> tuple[str | None, str]:
    if "_" not in fasta_id:
        return None, ""
    prefix = fasta_id.split("_", 1)[0]
    species = code_to_species.get(prefix)
    return species, prefix


def load_characterized_sequences(
    db_path: Path,
    fasta_path: Path,
    species_to_four: Mapping[str, str],
) -> dict[str, set[str]]:
    with db_path.open("r", encoding="utf-8") as handle:
        db = json.load(handle)
    fasta_sequences = read_fasta(fasta_path)
    sequences_by_species: dict[str, set[str]] = defaultdict(set)
    for enzyme in (db.get("enzymes") or {}).values():
        species = clean_text(enzyme.get("organism"))
        fasta_id = clean_text(enzyme.get("fasta_id"))
        if not species or not fasta_id or fasta_id == "NA":
            continue
        sequence = fasta_sequences.get(fasta_id)
        if not sequence:
            continue
        sequences_by_species[species].add(sequence)
    return sequences_by_species


def load_unchar_sequences(
    fasta_path: Path,
    code_to_species: Mapping[str, str],
) -> tuple[dict[str, set[str]], dict[str, str], dict[str, str]]:
    fasta_sequences = read_fasta(fasta_path)
    sequences_by_species: dict[str, set[str]] = defaultdict(set)
    query_to_sequence: dict[str, str] = {}
    species_to_code: dict[str, str] = {}
    for fasta_id, sequence in fasta_sequences.items():
        species, prefix = species_from_fasta_id(fasta_id, code_to_species)
        if not species:
            continue
        sequences_by_species[species].add(sequence)
        query_to_sequence[fasta_id] = sequence
        species_to_code.setdefault(species, prefix)
    return sequences_by_species, query_to_sequence, species_to_code


def load_og_hits(
    og_tsv: Path,
    query_to_sequence: Mapping[str, str],
    code_to_species: Mapping[str, str],
) -> dict[str, set[str]]:
    df = pd.read_csv(og_tsv, sep="\t", usecols=["Query", "Inference_Status"])
    og_hits: dict[str, set[str]] = defaultdict(set)
    for query_id, group in df.groupby("Query", sort=False):
        if not (group["Inference_Status"].astype(str) == "ok").any():
            continue
        species, _ = species_from_fasta_id(str(query_id), code_to_species)
        if not species:
            continue
        sequence = query_to_sequence.get(str(query_id))
        if not sequence:
            continue
        og_hits[species].add(sequence)
    return og_hits


def load_ai_hits(
    sequence_summary_tsv: Path,
    mode_alias: str,
    query_to_sequence: Mapping[str, str],
    code_to_species: Mapping[str, str],
) -> dict[str, set[str]]:
    df = pd.read_csv(sequence_summary_tsv, sep="\t")
    df = df[df["mode_alias"].astype(str) == str(mode_alias)].copy()
    if df.empty:
        raise ValueError(f"No rows found for --ai-mode {mode_alias!r} in {sequence_summary_tsv}")

    donor_positive = pd.to_numeric(df["n_donor_predicted_positive"], errors="coerce").fillna(0)
    acceptor_positive = pd.to_numeric(df["n_acceptor_class_predicted_positive"], errors="coerce").fillna(0)
    hit_df = df[(donor_positive > 0) | (acceptor_positive > 0)].copy()

    ai_hits: dict[str, set[str]] = defaultdict(set)
    for fasta_id in hit_df["fasta_id"].astype(str):
        species, _ = species_from_fasta_id(fasta_id, code_to_species)
        if not species:
            continue
        sequence = query_to_sequence.get(fasta_id)
        if not sequence:
            continue
        ai_hits[species].add(sequence)
    return ai_hits


def compute_coverages(
    characterized_by_species: Mapping[str, set[str]],
    unchar_by_species: Mapping[str, set[str]],
    og_hits_by_species: Mapping[str, set[str]],
    ai_hits_by_species: Mapping[str, set[str]],
    species_to_code: Mapping[str, str],
    species_to_four: Mapping[str, str],
) -> list[SpeciesCoverage]:
    species_names = set(unchar_by_species)
    coverages: list[SpeciesCoverage] = []
    for species in species_names:
        novel = unchar_by_species.get(species, set())
        og_hits = og_hits_by_species.get(species, set()) & novel
        ai_hits = ai_hits_by_species.get(species, set()) & novel
        preferred_code = species_to_four.get(species) or species_to_code.get(species, "")
        coverages.append(
            SpeciesCoverage(
                species=species,
                species_code=preferred_code,
                characterized=len(characterized_by_species.get(species, set())),
                novel_unique=len(novel),
                og_count=len(og_hits),
                ai_count=len(ai_hits),
                overlap_count=len(og_hits & ai_hits),
            )
        )
    coverages.sort(
        key=lambda row: (row.characterized + row.novel_unique, row.novel_unique, row.species),
        reverse=True,
    )
    return coverages


def stage3_counts(row: SpeciesCoverage) -> dict[str, int]:
    overlap = min(row.overlap_count, row.og_count, row.ai_count, row.novel_unique)
    og_only = max(row.og_count - overlap, 0)
    ai_only = max(row.ai_count - overlap, 0)
    unknown = max(row.novel_unique - (overlap + og_only + ai_only), 0)
    return {
        "Characterized": row.characterized,
        "OG & AI": overlap,
        "OG-only": og_only,
        "AI-only": ai_only,
        "Unknown": unknown,
    }


def build_counts_table(coverages: Iterable[SpeciesCoverage]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in coverages:
        counts = stage3_counts(row)
        rows.append(
            {
                "species": row.species,
                "species_code": row.species_code,
                "characterized_unique": row.characterized,
                "uncharacterized_unique": row.novel_unique,
                "og_unique": row.og_count,
                "ai_unique": row.ai_count,
                "og_ai_overlap_unique": row.overlap_count,
                "stage3_characterized": counts["Characterized"],
                "stage3_og_ai": counts["OG & AI"],
                "stage3_og_only": counts["OG-only"],
                "stage3_ai_only": counts["AI-only"],
                "stage3_unknown": counts["Unknown"],
                "stage3_total": sum(counts.values()),
            }
        )
    return pd.DataFrame(rows)


def plot_coverages(
    coverages: list[SpeciesCoverage],
    output_path: Path,
    *,
    dpi: int,
    figsize: tuple[float, float],
    orientation: str = "portrait",
) -> None:
    if not coverages:
        raise ValueError("No species coverage rows were available to plot.")
    if orientation not in {"portrait", "landscape"}:
        raise ValueError(f"Unsupported orientation: {orientation}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [row.species for row in coverages]
    bar_width = 0.72
    fig, ax = plt.subplots(figsize=figsize)
    indices = np.arange(len(labels))
    cumulative = np.zeros(len(labels), dtype=float)
    bars: dict[str, object] = {}
    for category in STACK_SEQUENCE:
        values = np.array([stage3_counts(row)[category] for row in coverages], dtype=float)
        if orientation == "portrait":
            bars[category] = ax.barh(
                indices,
                values,
                height=bar_width,
                left=cumulative,
                color=CATEGORY_COLORS[category],
                edgecolor="black",
                linewidth=0.8,
                label=category,
            )
        else:
            bars[category] = ax.bar(
                indices,
                values,
                width=bar_width,
                bottom=cumulative,
                color=CATEGORY_COLORS[category],
                edgecolor="black",
                linewidth=0.8,
                label=category,
            )
        cumulative += values

    max_total = int(max(cumulative)) if len(cumulative) else 0
    axis_limit = int(np.ceil(max(max_total, 1) / 50.0) * 50)

    if orientation == "portrait":
        ax.set_xlabel("Count of Unique BAHDs")
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", which="both", top=True, labeltop=True, bottom=False, labelbottom=False)
        ax.set_yticks(indices, labels)
        for tick in ax.get_yticklabels():
            tick.set_fontstyle("italic")
        ax.invert_yaxis()
        ax.set_xlim(0, axis_limit)
        ax.set_xticks(np.arange(0, axis_limit + 1, 100))
        ax.set_xticks(np.arange(0, axis_limit + 1, 50), minor=True)
        ax.grid(axis="x", which="major", color="#BDBDBD", linewidth=0.8)
        ax.grid(axis="x", which="minor", color="#BDBDBD", linewidth=0.8)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_color("black")
        ax.spines["left"].set_color("black")
        ax.spines["top"].set_linewidth(1.0)
        ax.spines["left"].set_linewidth(1.0)
        ax.margins(x=0.005, y=0.01)
        legend_loc = "lower right"
    else:
        ax.set_ylabel("Count of Unique BAHDs")
        ax.tick_params(axis="x", which="both", bottom=True, labelbottom=True, top=False, labeltop=False)
        ax.set_xticks(indices, labels)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        for tick in ax.get_xticklabels():
            tick.set_fontstyle("italic")
        ax.set_ylim(0, axis_limit)
        ax.set_yticks(np.arange(0, axis_limit + 1, 100))
        ax.set_yticks(np.arange(0, axis_limit + 1, 50), minor=True)
        ax.grid(axis="y", which="major", color="#BDBDBD", linewidth=0.8)
        ax.grid(axis="y", which="minor", color="#BDBDBD", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("black")
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_linewidth(1.0)
        ax.spines["left"].set_linewidth(1.0)
        ax.margins(x=0.01, y=0.005)
        legend_loc = "upper right"

    ax.set_axisbelow(True)

    handles = [bars[category][0] for category in LEGEND_SEQUENCE if category in bars]
    legend = ax.legend(
        handles,
        [category for category in LEGEND_SEQUENCE if category in bars],
        frameon=True,
        loc=legend_loc,
        borderaxespad=0.3,
        title="FuncPred Method",
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(1.0)

    fig.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=dpi, format=output_path.suffix.lstrip("."))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    code_to_species, species_to_four = load_species_mappings(args.species_lineages)
    characterized_by_species = load_characterized_sequences(
        args.characterized_db,
        args.characterized_fasta,
        species_to_four,
    )
    unchar_by_species, query_to_sequence, species_to_code = load_unchar_sequences(
        args.unchar_fasta,
        code_to_species,
    )
    og_hits_by_species = load_og_hits(args.og_tsv, query_to_sequence, code_to_species)
    ai_hits_by_species = load_ai_hits(
        args.ai_sequence_summary,
        args.ai_mode,
        query_to_sequence,
        code_to_species,
    )
    coverages = compute_coverages(
        characterized_by_species,
        unchar_by_species,
        og_hits_by_species,
        ai_hits_by_species,
        species_to_code,
        species_to_four,
    )

    output_prefix = args.output_prefix
    counts_path = output_prefix.with_name(f"{output_prefix.name}_counts.tsv")
    figure_path = output_prefix.with_name(f"{output_prefix.name}.{args.format}")
    landscape_figure_path = output_prefix.with_name(f"{output_prefix.name}_landscape.{args.format}")

    counts_df = build_counts_table(coverages)
    counts_df.to_csv(counts_path, sep="\t", index=False)
    plot_coverages(coverages, figure_path, dpi=args.dpi, figsize=PORTRAIT_FIGSIZE, orientation="portrait")
    plot_coverages(
        coverages,
        landscape_figure_path,
        dpi=args.dpi,
        figsize=LANDSCAPE_FIGSIZE,
        orientation="landscape",
    )

    print(f"Wrote counts TSV to {counts_path}")
    print(f"Wrote figure to {figure_path}")
    print(f"Wrote landscape figure to {landscape_figure_path}")


if __name__ == "__main__":
    main()
