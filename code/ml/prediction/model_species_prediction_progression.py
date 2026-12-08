#!/usr/bin/env python3
"""Render species-level coverage from the saved prediction tables.

Generate the selected-species stacked bar figure series showing how functional
coverage grows from characterized BAHDs to FuncPred-OG hits and then to
AI-supported hits derived from the step-3 prediction summaries.

The script also prints and writes OG hit-rate statistics that directly support
manuscript text such as:
  - total uncharacterized BAHD sequences processed
  - overall FuncPred-OG hit count / proportion
  - selected-species FuncPred-OG hit count / proportion
  - mean percent identity for hit-bearing OG assignments

Usage:
    python code/ml/prediction/model_species_prediction_progression.py \
        --orthology_db data/orthology/BAHDv8_OG.json \
        --species_lineages data/orthology/BAHDv8_species_lineages.tsv \
        --unchar_fasta data/orthology/unchar_BAHD.fa \
        --prediction_species_file data/ml/prediction_species.txt \
        --ai_sequence_summary_tsv data/ml/prediction/unchar_BAHD_predictions.sequence_summary.tsv \
        --output_prefix results/figures/ml/06_results_webtool_and_proteomes/model_species_prediction_progression \
        --format pdf \
        --person NS

"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CATEGORY_COLORS = {
    "Characterized": "#bdbdbd",
    "OG & AI": "#7E03A7",
    "OG-only": "#F89540",
    "AI-only": "#CB4777",
    "Unknown": "#FFFFFF",
}

STACK_SEQUENCE = ["Characterized", "OG & AI", "AI-only", "OG-only", "Unknown"]
LEGEND_SEQUENCE = ["Unknown", "OG-only", "AI-only", "OG & AI", "Characterized"]


@dataclass(frozen=True)
class SpeciesCounts:
    species: str
    species_code: str
    characterized: int
    novel_unique: int
    og_count: int
    ai_count: int
    overlap_count: int


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orthology_db", default="data/orthology/BAHDv8_OG.json", type=Path)
    parser.add_argument("--species_lineages", default="data/orthology/BAHDv8_species_lineages.tsv", type=Path)
    parser.add_argument("--unchar_fasta", default="data/orthology/unchar_BAHD.fa", type=Path)
    parser.add_argument(
        "--prediction_species_file",
        default="data/ml/prediction_species.txt",
        type=Path,
        help="File listing the model species to plot.",
    )
    parser.add_argument(
        "--ai_sequence_summary_tsv",
        default="data/ml/prediction/unchar_BAHD_predictions.sequence_summary.tsv",
        type=Path,
        help="Step-3 per-sequence summary TSV used to derive AI hit coverage.",
    )
    parser.add_argument(
        "--ai_mode",
        default="esm3_concat",
        help="mode_alias to use for AI hit coverage (default: esm3_concat).",
    )
    parser.add_argument(
        "--output_prefix",
        default="results/figures/ml/06_results_webtool_and_proteomes/model_species_prediction_progression",
        help="Prefix for figure and stats outputs.",
    )
    parser.add_argument("--format", default="svg", choices=["svg", "png", "pdf"])
    parser.add_argument("-p", "--person", default="", help="Optional initials for terminal provenance.")
    return parser.parse_args(argv)


def load_selected_species(path: Path) -> List[str]:
    species: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            cleaned = line.strip()
            if cleaned:
                species.append(cleaned)
    return species


def load_species_mappings(path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    code_to_name: Dict[str, str] = {}
    name_to_code: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            code = (row.get("FOUR_LETTER_NAME") or "").strip()
            name = (row.get("BINOMIAL_NAME") or "").strip()
            if code and name:
                code_to_name[code] = name
                name_to_code[name] = code
    return code_to_name, name_to_code


def load_fasta_ids(path: Path) -> List[str]:
    fasta_ids: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                fasta_ids.append(line[1:].split()[0])
    return fasta_ids


def parse_orthology_predictions(
    path: Path,
) -> Tuple[Dict[str, Set[str]], Dict[str, float], Dict[str, Set[str]]]:
    data = json.loads(path.read_text())
    orthogroups = data.get("orthogroups", {})

    og_predictions: Dict[str, Set[str]] = defaultdict(set)
    og_identity_by_fasta: Dict[str, float] = {}
    char_fasta_ids_by_species: Dict[str, Set[str]] = defaultdict(set)

    for _, entry in orthogroups.items():
        char_enz = entry.get("char_enz", []) or []
        unchar_enz = entry.get("unchar_enz", []) or []
        mean_pid = entry.get("mean_percent_identity")

        if char_enz:
            for fasta_id in char_enz:
                if "_" not in fasta_id:
                    continue
                species_code = fasta_id.split("_", 1)[0]
                char_fasta_ids_by_species[species_code].add(fasta_id)

        if not char_enz:
            continue

        for fasta_id in unchar_enz:
            if "_" not in fasta_id:
                continue
            species_code = fasta_id.split("_", 1)[0]
            og_predictions[species_code].add(fasta_id)
            try:
                if mean_pid is not None:
                    og_identity_by_fasta[fasta_id] = float(mean_pid)
            except (TypeError, ValueError):
                continue

    return og_predictions, og_identity_by_fasta, char_fasta_ids_by_species


def parse_ai_hits(path: Path, mode_alias: str) -> Dict[str, Set[str]]:
    df = pd.read_csv(path, sep="\t")
    df = df[df["mode_alias"].astype(str) == str(mode_alias)].copy()
    if df.empty:
        raise ValueError(f"No rows found for --ai_mode {mode_alias!r} in {path}")

    donor_positive = pd.to_numeric(df["n_donor_predicted_positive"], errors="coerce").fillna(0)
    acceptor_positive = pd.to_numeric(df["n_acceptor_class_predicted_positive"], errors="coerce").fillna(0)
    hit_df = df[(donor_positive > 0) | (acceptor_positive > 0)].copy()

    ai_hits: Dict[str, Set[str]] = defaultdict(set)
    for fasta_id in hit_df["fasta_id"].astype(str):
        if "_" not in fasta_id:
            continue
        species_code = fasta_id.split("_", 1)[0]
        ai_hits[species_code].add(fasta_id)
    return ai_hits


def compute_stage_counts(counts: SpeciesCounts) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    char_cnt = counts.characterized
    novel = counts.novel_unique
    og_cnt = min(counts.og_count, novel)
    ai_cnt = min(counts.ai_count, novel)
    overlap = min(counts.overlap_count, og_cnt, ai_cnt, novel)

    og_only = max(og_cnt - overlap, 0)
    ai_only = max(ai_cnt - overlap, 0)
    none_stage1 = max(novel, 0)
    none_stage2 = max(novel - og_cnt, 0)
    none_stage3 = max(novel - (overlap + og_only + ai_only), 0)

    stage1 = {"Characterized": char_cnt, "Unknown": none_stage1}
    stage2 = {"Characterized": char_cnt, "OG-only": og_only + overlap, "Unknown": none_stage2}
    stage3 = {
        "Characterized": char_cnt,
        "OG & AI": overlap,
        "OG-only": og_only,
        "AI-only": ai_only,
        "Unknown": none_stage3,
    }
    return stage1, stage2, stage3


def build_species_counts(
    *,
    selected_species: Sequence[str],
    name_to_code: Mapping[str, str],
    unchar_fasta_ids: Sequence[str],
    og_predictions: Mapping[str, Set[str]],
    char_ids_by_species: Mapping[str, Set[str]],
    ai_hits: Mapping[str, Set[str]],
) -> List[SpeciesCounts]:
    unchar_ids_by_species: Dict[str, Set[str]] = defaultdict(set)
    for fasta_id in unchar_fasta_ids:
        if "_" not in fasta_id:
            continue
        species_code = fasta_id.split("_", 1)[0]
        unchar_ids_by_species[species_code].add(fasta_id)

    counts: List[SpeciesCounts] = []
    for species in selected_species:
        species_code = name_to_code.get(species)
        if not species_code:
            raise KeyError(f"Species {species!r} missing from species_lineages mapping.")
        novel_ids = unchar_ids_by_species.get(species_code, set())
        og_set = og_predictions.get(species_code, set()) & novel_ids
        ai_set = ai_hits.get(species_code, set()) & novel_ids
        counts.append(
            SpeciesCounts(
                species=species,
                species_code=species_code,
                characterized=len(char_ids_by_species.get(species_code, set())),
                novel_unique=len(novel_ids),
                og_count=len(og_set),
                ai_count=len(ai_set),
                overlap_count=len(og_set & ai_set),
            )
        )
    return counts


def weighted_mean_identity(hit_ids: Iterable[str], og_identity_by_fasta: Mapping[str, float]) -> float:
    values = [float(og_identity_by_fasta[fasta_id]) for fasta_id in hit_ids if fasta_id in og_identity_by_fasta]
    if not values:
        return float("nan")
    return 100.0 * float(np.mean(values))


def write_stats_outputs(
    *,
    output_prefix: Path,
    counts: Sequence[SpeciesCounts],
    overall_total: int,
    overall_hits: int,
    overall_mean_identity: float,
    selected_total: int,
    selected_hits: int,
    selected_mean_identity: float,
    selected_species: Sequence[str],
) -> None:
    stage_rows: List[Dict[str, object]] = []
    for sc in counts:
        stage1, stage2, stage3 = compute_stage_counts(sc)
        stage_rows.append(
            {
                "species": sc.species,
                "species_code": sc.species_code,
                "characterized": sc.characterized,
                "novel_unique": sc.novel_unique,
                "og_hits": sc.og_count,
                "ai_hits": sc.ai_count,
                "og_ai_overlap": sc.overlap_count,
                "stage1_unknown": stage1.get("Unknown", 0),
                "stage2_og_or_overlap": stage2.get("OG-only", 0),
                "stage2_unknown": stage2.get("Unknown", 0),
                "stage3_og_ai": stage3.get("OG & AI", 0),
                "stage3_og_only": stage3.get("OG-only", 0),
                "stage3_ai_only": stage3.get("AI-only", 0),
                "stage3_unknown": stage3.get("Unknown", 0),
            }
        )

    stats_tsv = output_prefix.with_name(f"{output_prefix.name}_stats.tsv")
    pd.DataFrame(stage_rows).to_csv(stats_tsv, sep="\t", index=False)

    summary_txt = output_prefix.with_name(f"{output_prefix.name}_summary.txt")
    with summary_txt.open("w", encoding="utf-8") as handle:
        handle.write(
            "FuncPred-OG summary statistics\n"
            f"Overall sequences: {overall_total}\n"
            f"Overall hit sequences: {overall_hits}\n"
            f"Overall hit proportion: {100.0 * overall_hits / overall_total:.2f}%\n"
            f"Overall mean identity: {overall_mean_identity:.2f}%\n"
            f"Selected species: {', '.join(selected_species)}\n"
            f"Selected sequences: {selected_total}\n"
            f"Selected hit sequences: {selected_hits}\n"
            f"Selected hit proportion: {100.0 * selected_hits / selected_total:.2f}%\n"
            f"Selected mean identity: {selected_mean_identity:.2f}%\n"
        )


def plot_stage(
    species_counts: Sequence[SpeciesCounts],
    stage_getter,
    categories: Sequence[str],
    title: str,
    outfile: Path,
) -> None:
    outfile.parent.mkdir(parents=True, exist_ok=True)

    def _shorten(name: str) -> str:
        parts = name.split()
        if len(parts) >= 2:
            return f"{parts[0][0]}. {parts[1]}"
        return name

    raw_labels = [c.species for c in species_counts]
    labels = [_shorten(s) for s in raw_labels]
    used_categories = set(categories)
    stack_order = [c for c in STACK_SEQUENCE if c in used_categories]
    legend_order = [c for c in LEGEND_SEQUENCE if c in used_categories]

    series = {category: [] for category in stack_order}
    for sc in species_counts:
        stage_counts = stage_getter(sc)
        for category in stack_order:
            series[category].append(stage_counts.get(category, 0))

    x_positions = np.arange(len(labels)) * 0.3
    fig, ax = plt.subplots(figsize=(5, 4))
    bar_width = 0.15
    bottoms = np.zeros(len(labels))
    bars = {}
    for category in stack_order:
        values = np.array(series[category])
        bar = ax.bar(
            x_positions,
            values,
            width=bar_width,
            bottom=bottoms,
            label=category,
            color=CATEGORY_COLORS.get(category, "#CCCCCC"),
            edgecolor="black",
            linewidth=0.8,
        )
        bars[category] = bar
        bottoms += values

    ax.set_ylabel("Count of Unique BAHD Sequences")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="x", rotation=25)
    ax.set_xticks(x_positions, labels)
    for tick in ax.get_xticklabels():
        tick.set_fontstyle("italic")
        tick.set_ha("right")
        tick.set_rotation_mode("anchor")
    handles = [bars[c][0] for c in legend_order if c in bars]
    labels_ordered = [c for c in legend_order if c in bars]
    legend = ax.legend(
        handles,
        labels_ordered,
        frameon=True,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.6,
        title="FuncPred Method",
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(1)
    plt.tight_layout()
    fig.savefig(outfile, format=outfile.suffix.lstrip("."))
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    selected_species = load_selected_species(args.prediction_species_file)
    if not selected_species:
        raise SystemExit(f"No species found in {args.prediction_species_file}")

    code_to_name, name_to_code = load_species_mappings(args.species_lineages)
    unchar_fasta_ids = load_fasta_ids(args.unchar_fasta)
    og_predictions, og_identity_by_fasta, char_ids_by_species = parse_orthology_predictions(args.orthology_db)
    ai_hits = parse_ai_hits(args.ai_sequence_summary_tsv, args.ai_mode)

    counts = build_species_counts(
        selected_species=selected_species,
        name_to_code=name_to_code,
        unchar_fasta_ids=unchar_fasta_ids,
        og_predictions=og_predictions,
        char_ids_by_species=char_ids_by_species,
        ai_hits=ai_hits,
    )

    unchar_set = set(unchar_fasta_ids)
    overall_hit_ids = {fasta_id for species_hits in og_predictions.values() for fasta_id in species_hits if fasta_id in unchar_set}
    selected_codes = {name_to_code[species] for species in selected_species if species in name_to_code}
    selected_unchar_ids = {fasta_id for fasta_id in unchar_fasta_ids if fasta_id.split("_", 1)[0] in selected_codes}
    selected_hit_ids = {fasta_id for fasta_id in overall_hit_ids if fasta_id.split("_", 1)[0] in selected_codes}

    overall_total = len(unchar_fasta_ids)
    overall_hits = len(overall_hit_ids)
    overall_mean_identity = weighted_mean_identity(overall_hit_ids, og_identity_by_fasta)
    selected_total = len(selected_unchar_ids)
    selected_hits = len(selected_hit_ids)
    selected_mean_identity = weighted_mean_identity(selected_hit_ids, og_identity_by_fasta)

    print(f"FuncPred-OG overall hit rate: {100.0 * overall_hits / overall_total:.2f}% ({overall_hits}/{overall_total})")
    print(f"FuncPred-OG overall mean identity: {overall_mean_identity:.2f}%")
    print(
        f"FuncPred-OG selected-species hit rate: {100.0 * selected_hits / selected_total:.2f}% "
        f"({selected_hits}/{selected_total})"
    )
    print(f"FuncPred-OG selected-species mean identity: {selected_mean_identity:.2f}%")

    counts = sorted(counts, key=lambda sc: sc.characterized + sc.novel_unique, reverse=True)
    output_prefix = Path(args.output_prefix)
    suffix = args.format

    plot_stage(
        counts,
        stage_getter=lambda sc: compute_stage_counts(sc)[0],
        categories=["Characterized", "Unknown"],
        title="BAHD Characterization in Model Species",
        outfile=output_prefix.with_name(f"{output_prefix.name}_stage1_characterized_vs_unknown.{suffix}"),
    )
    plot_stage(
        counts,
        stage_getter=lambda sc: compute_stage_counts(sc)[1],
        categories=["Characterized", "OG-only", "Unknown"],
        title="FuncPred-OG BAHD Prediction Coverage",
        outfile=output_prefix.with_name(f"{output_prefix.name}_stage2_characterized_og_unknown.{suffix}"),
    )
    plot_stage(
        counts,
        stage_getter=lambda sc: compute_stage_counts(sc)[2],
        categories=["Characterized", "OG & AI", "OG-only", "AI-only", "Unknown"],
        title="BAHD Function Predictions by Method",
        outfile=output_prefix.with_name(f"{output_prefix.name}_stage3_characterized_og_ai_unknown.{suffix}"),
    )

    write_stats_outputs(
        output_prefix=output_prefix,
        counts=counts,
        overall_total=overall_total,
        overall_hits=overall_hits,
        overall_mean_identity=overall_mean_identity,
        selected_total=selected_total,
        selected_hits=selected_hits,
        selected_mean_identity=selected_mean_identity,
        selected_species=selected_species,
    )


if __name__ == "__main__":
    main()
