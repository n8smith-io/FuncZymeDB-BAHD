#!/usr/bin/env python3
"""
Render Supplementary Figure 10 on US Letter with its caption.

Run from the repository root in the fz environment.

python code/viz/plot_unchar_species_prediction_coverage.py

FuncPred-AI coverage uses the reference IDs scored by the corrected layer-33
deployment used for the prospective assays. The OG input is the annotated
all-species FuncPred-OG run used in the original figure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from manuscript_style import OUT, PAGE, configure, draw_caption_body, plt

OG_TSV = Path("data/funcpred/og/work/outputs/uncharBAHD_FP_OG.annotated.tsv")
DEPLOYMENT_DIR = Path(
    "data/ml/deployments/56f957c2c612_corrected_platt_42b4df69afe1"
)
AI_TASKS = ("donor", "acceptor")
FIGURE_NUMBER = 10
CAPTION_TITLE = (
    f"Supplementary Figure {FIGURE_NUMBER}: "
    "Coverage of uncharacterized BAHD predictions by species and FuncPred method."
)
CAPTION = (
    "Amino acid sequences were deduplicated across characterized and uncharacterized BAHDs within each species, with characterized "
    "sequences taking precedence. "
    "Bars are ordered by total BAHD count per species and include "
    "characterized sequences. FuncPred-AI scored every uncharacterized sequence using the ESMC-600M "
    "layer 33 logistic regression model (C = 0.1) used to select predictions for experimental "
    "validation. AI coverage counts all scored sequences regardless of score. Sequences with an "
    "additional FuncPred-OG prediction are shown as OG & AI. The others are shown as AI-only."
)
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
SPECIES_ALIASES = {
    "Physcomitrella patens": "Physcomitrium patens",
    "Disocorea dumentorum": "Dioscorea dumetorum",
}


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
        default=OG_TSV,
        type=Path,
        help="Annotated FuncPred-OG TSV for the uncharacterized BAHD set.",
    )
    parser.add_argument(
        "--characterized-db",
        default="data/database/BAHDv8.pfam.og.json",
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
        default=OUT / f"supplementary_figure{FIGURE_NUMBER}",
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
    parser.add_argument("--font-dir", type=Path, help="Directory containing Arial TTF files.")
    return parser.parse_args()


def normalize_sequence(sequence: str) -> str:
    return "".join(str(sequence).split()).upper()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.upper() in MISSING_TOKENS else text


def canonical_species(value: object) -> str:
    name = clean_text(value)
    return SPECIES_ALIASES.get(name, name)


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
            species = canonical_species(row.get("BINOMIAL_NAME"))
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
) -> dict[str, set[str]]:
    with db_path.open("r", encoding="utf-8") as handle:
        db = json.load(handle)
    fasta_sequences = read_fasta(fasta_path)
    sequences_by_species: dict[str, set[str]] = defaultdict(set)
    for enzyme in (db.get("enzymes") or {}).values():
        species = canonical_species(enzyme.get("organism"))
        fasta_id = clean_text(enzyme.get("fasta_id"))
        if not species or not fasta_id or fasta_id == "NA":
            continue
        sequence = fasta_sequences.get(fasta_id)
        if not sequence:
            continue
        sequences_by_species[species].add(sequence)
    return sequences_by_species


def load_unchar_sequences(
    fasta_sequences: Mapping[str, str],
    code_to_species: Mapping[str, str],
) -> tuple[dict[str, set[str]], dict[str, str], dict[str, str]]:
    sequences_by_species: dict[str, set[str]] = defaultdict(set)
    query_to_sequence: dict[str, str] = {}
    species_to_code: dict[str, str] = {}
    for fasta_id, sequence in fasta_sequences.items():
        species, prefix = species_from_fasta_id(fasta_id, code_to_species)
        if not species:
            raise ValueError(f"No species mapping for uncharacterized sequence {fasta_id}.")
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
    missing = query_to_sequence.keys() - set(df["Query"])
    if missing:
        raise ValueError(f"{og_tsv} is missing FuncPred-OG results for {len(missing)} plotted queries.")
    hit_ids = set(df.loc[df["Inference_Status"] == "ok", "Query"])
    return group_hit_sequences(hit_ids, query_to_sequence, code_to_species)


def group_hit_sequences(
    hit_ids: set[str],
    query_to_sequence: Mapping[str, str],
    code_to_species: Mapping[str, str],
) -> dict[str, set[str]]:
    hits_by_species: dict[str, set[str]] = defaultdict(set)
    for fasta_id in hit_ids & query_to_sequence.keys():
        species = code_to_species[fasta_id.split("_", 1)[0]]
        hits_by_species[species].add(query_to_sequence[fasta_id])
    return hits_by_species


def source_record(path: Path) -> dict[str, str]:
    with path.open("rb") as handle:
        return {"path": str(path), "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}


def load_deployment_hit_ids(
    fasta_sequences: Mapping[str, str],
    sources: dict[str, dict[str, str]],
) -> set[str]:
    manifest_path = DEPLOYMENT_DIR / "deployment_manifest.json"
    sources["deployment_manifest"] = source_record(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    calibration = manifest["calibration_run"]
    if (
        manifest["source_run"]["config_hash"] != "56f957c2c612"
        or calibration["config_hash"] != "42b4df69afe1"
        or calibration["model_fit_signature"]["clf__C"] != 0.1
        or manifest["features"]["name"] != "esmc_600m"
        or manifest["features"]["layer"] != 33
    ):
        raise ValueError(f"Unexpected model in {manifest_path}.")
    reference = manifest["reference_scoring"]
    expected_fasta = reference["cache_provenance"]["shared_shard_provenance"]["source_fasta_sha256"]
    if sources["uncharacterized_fasta"]["sha256"] != expected_fasta:
        raise ValueError("The uncharacterized FASTA differs from the scored deployment reference.")

    hit_ids: set[str] = set()
    for task in AI_TASKS:
        prediction = reference["predictions"][task]
        path = DEPLOYMENT_DIR / prediction["path"]
        record = source_record(path)
        sources[f"deployment_{task}_scores"] = record
        if record["sha256"] != prediction["sha256"]:
            raise ValueError(f"Deployment score checksum mismatch for {path}.")
        with np.load(path, allow_pickle=False) as data:
            ids = data["reference_ids"]
            if len(ids) != len(fasta_sequences) or set(ids) != fasta_sequences.keys():
                raise ValueError(f"Deployment score IDs do not match the reference FASTA in {path}.")
            hit_ids.update(ids)
    return hit_ids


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
        characterized = characterized_by_species.get(species, set())
        novel = unchar_by_species[species] - characterized
        og_hits = og_hits_by_species.get(species, set()) & novel
        ai_hits = ai_hits_by_species.get(species, set()) & novel
        preferred_code = species_to_four.get(species) or species_to_code.get(species, "")
        coverages.append(
            SpeciesCoverage(
                species=species,
                species_code=preferred_code,
                characterized=len(characterized),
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
) -> None:
    if not coverages:
        raise ValueError("No species coverage rows were available to plot.")

    fig, ax = plt.subplots(figsize=PAGE)
    fig.subplots_adjust(left=0.265, right=0.94, top=0.92, bottom=0.165)
    indices = np.arange(len(coverages))
    cumulative = np.zeros(len(coverages), dtype=int)
    counts = [stage3_counts(row) for row in coverages]
    bars = {}
    for category in STACK_SEQUENCE:
        values = np.array([row[category] for row in counts])
        if not values.any():
            continue
        bars[category] = ax.barh(
            indices,
            values,
            height=0.72,
            left=cumulative,
            color=CATEGORY_COLORS[category],
            edgecolor="black",
            linewidth=0.5,
            label=category,
        )
        cumulative += values

    axis_limit = int(np.ceil(max(cumulative.max(), 1) / 50.0) * 50)
    ax.set_xlabel("Count of Unique BAHDs")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_yticks(indices, [row.species for row in coverages], fontstyle="italic", fontsize=7)
    ax.tick_params(axis="y", length=2, pad=3)
    ax.set_ylim(len(coverages) - 0.5, -0.5)
    ax.set_xlim(0, axis_limit)
    ax.set_xticks(np.arange(0, axis_limit + 1, 100))
    ax.set_xticks(np.arange(0, axis_limit + 1, 50), minor=True)
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="both", color="#BDBDBD", linewidth=0.5)
    ax.spines["right"].set_visible(False)

    legend_categories = [category for category in LEGEND_SEQUENCE if category in bars]
    legend = ax.legend(
        [bars[category] for category in legend_categories],
        legend_categories,
        loc="lower right",
        title="FuncPred Method",
        framealpha=1,
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(0.65)

    fig.text(0.06, 0.136, CAPTION_TITLE, va="top", fontweight="bold")
    draw_caption_body(fig, CAPTION, 0.06, 0.118, 0.88 * PAGE[0], linespacing=1.2)
    fig.savefig(output_path, dpi=dpi)
    if output_path.suffix == ".pdf":
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    sources = {
        "generator": source_record(Path(__file__).resolve().relative_to(Path.cwd())),
        "uncharacterized_fasta": source_record(args.unchar_fasta),
        "characterized_fasta": source_record(args.characterized_fasta),
        "characterized_database": source_record(args.characterized_db),
        "species_lineages": source_record(args.species_lineages),
        "funcpred_og": source_record(args.og_tsv),
    }
    fasta_sequences = read_fasta(args.unchar_fasta)
    ai_hit_ids = load_deployment_hit_ids(fasta_sequences, sources)
    code_to_species, species_to_four = load_species_mappings(args.species_lineages)
    characterized_by_species = load_characterized_sequences(
        args.characterized_db, args.characterized_fasta
    )
    unchar_by_species, query_to_sequence, species_to_code = load_unchar_sequences(
        fasta_sequences, code_to_species
    )
    og_hits_by_species = load_og_hits(args.og_tsv, query_to_sequence, code_to_species)
    ai_hits_by_species = group_hit_sequences(ai_hit_ids, query_to_sequence, code_to_species)
    coverages = compute_coverages(
        characterized_by_species,
        unchar_by_species,
        og_hits_by_species,
        ai_hits_by_species,
        species_to_code,
        species_to_four,
    )

    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    counts_path = output_prefix.with_name(f"{output_prefix.name}_counts.tsv")
    figure_path = output_prefix.with_name(f"{output_prefix.name}.{args.format}")
    provenance_path = output_prefix.with_name(f"{output_prefix.name}.provenance.json")
    configure(args.font_dir)
    plot_coverages(coverages, figure_path, dpi=args.dpi)
    build_counts_table(coverages).to_csv(counts_path, sep="\t", index=False)
    provenance = {
        "sources": sources,
        "deployment": str(DEPLOYMENT_DIR),
        "population": "Species represented in the deployment reference FASTA",
        "deduplication": "Exact normalized amino acid sequence across characterized and uncharacterized BAHDs within each species; characterized sequences take precedence",
        "species_aliases": SPECIES_ALIASES,
        "og_hit": "Any annotation row with Inference_Status = ok",
        "ai_hit": "Presence in the persisted donor or acceptor deployment reference IDs",
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {figure_path}")
    print(f"Wrote {counts_path} and {provenance_path}")


if __name__ == "__main__":
    main()
