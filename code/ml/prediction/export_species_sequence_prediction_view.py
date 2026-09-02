#!/usr/bin/env python3
"""
Export a row-per-species sequence prediction view from the uncharacterized BAHD
FuncPred-OG and FuncPred-AI TSVs.

The output counts deduplicated amino-acid sequences within each species. Exact
sequence matches between characterized and uncharacterized FASTA records are
counted once in the all_unique_sequences column and reported separately in
unchar_matching_characterized_unique.

Example:
    python code/ml/prediction/export_species_sequence_prediction_view.py \
        --ai-sequence-summary data/ml/prediction/unchar_BAHD_predictions_all_species_esmc_seq_embed.sequence_summary.tsv \
        --output-tsv results/figures/ml/06_results_webtool_and_proteomes/unchar_species_sequence_prediction_view_esmc_seq_embed.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import pandas as pd


CODE_COLUMNS = (
    "FOUR_LETTER_NAME",
    "FIVE_LETTER_NAME",
    "THREE_LETTER_NAME",
)
MISSING_TOKENS = {"", "NA", "N/A", "NONE", "NULL", "NAN"}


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
        default="data/ml/prediction/unchar_BAHD_predictions_all_species_esmc_seq_embed.sequence_summary.tsv",
        type=Path,
        help="FuncPred-AI per-sequence summary TSV.",
    )
    parser.add_argument(
        "--ai-mode",
        default="esmc_seq_embed",
        help="mode_alias to use from the AI sequence summary TSV.",
    )
    parser.add_argument(
        "--probability-threshold",
        type=float,
        default=0.5,
        help="Probability threshold for donor and acceptor class positives.",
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
        "--orthogroups-tsv",
        default="data/orthology/BAHD_orthogroups.tsv",
        type=Path,
        help="Orthogroups TSV whose species/proteome columns define the included OG-construction species.",
    )
    parser.add_argument(
        "--output-tsv",
        default="results/figures/ml/06_results_webtool_and_proteomes/unchar_species_sequence_prediction_view_esmc_seq_embed.tsv",
        type=Path,
        help="Output row-per-species TSV.",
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


def load_orthogroup_species(
    orthogroups_tsv: Path,
    code_to_species: Mapping[str, str],
) -> set[str]:
    with orthogroups_tsv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)

    species: set[str] = set()
    missing_codes: list[str] = []
    for column in header:
        if column == "Orthogroup":
            continue
        code = column.split("_", 1)[0]
        species_name = code_to_species.get(code)
        if species_name:
            species.add(species_name)
        else:
            missing_codes.append(code)
    if missing_codes:
        missing = ", ".join(sorted(set(missing_codes)))
        raise ValueError(f"Orthogroup species codes missing from lineage table: {missing}")
    return species


def species_from_fasta_id(fasta_id: str, code_to_species: Mapping[str, str]) -> tuple[str | None, str]:
    if "_" not in fasta_id:
        return None, ""
    prefix = fasta_id.split("_", 1)[0]
    species = code_to_species.get(prefix)
    return species, prefix


def load_characterized_sequences(db_path: Path, fasta_path: Path) -> dict[str, set[str]]:
    with db_path.open("r", encoding="utf-8") as handle:
        db = json.load(handle)
    fasta_sequences = read_fasta(fasta_path)
    sequences_by_species: dict[str, set[str]] = defaultdict(set)
    for enzyme in (db.get("enzymes") or {}).values():
        species = clean_text(enzyme.get("organism"))
        fasta_id = clean_text(enzyme.get("fasta_id"))
        if not species or not fasta_id:
            continue
        sequence = fasta_sequences.get(fasta_id)
        if sequence:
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
    ok_queries = df.loc[df["Inference_Status"].astype(str) == "ok", "Query"].drop_duplicates()
    for query_id in ok_queries.astype(str):
        species, _ = species_from_fasta_id(query_id, code_to_species)
        sequence = query_to_sequence.get(query_id)
        if species and sequence:
            og_hits[species].add(sequence)
    return og_hits


def load_ai_hits(
    sequence_summary_tsv: Path,
    mode_alias: str,
    probability_threshold: float,
    query_to_sequence: Mapping[str, str],
    code_to_species: Mapping[str, str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    df = pd.read_csv(sequence_summary_tsv, sep="\t")
    df = df[df["mode_alias"].astype(str) == str(mode_alias)].copy()
    if df.empty:
        raise ValueError(f"No rows found for --ai-mode {mode_alias!r} in {sequence_summary_tsv}")

    donor_probability = pd.to_numeric(df["top1_donor_probability"], errors="coerce").fillna(0.0)
    acceptor_probability = pd.to_numeric(df["top1_acceptor_class_probability"], errors="coerce").fillna(0.0)
    donor_positive = donor_probability > probability_threshold
    acceptor_positive = acceptor_probability > probability_threshold

    donor_hits: dict[str, set[str]] = defaultdict(set)
    acceptor_hits: dict[str, set[str]] = defaultdict(set)
    for fasta_id, has_donor, has_acceptor in zip(
        df["fasta_id"].astype(str),
        donor_positive,
        acceptor_positive,
        strict=True,
    ):
        if not has_donor and not has_acceptor:
            continue
        species, _ = species_from_fasta_id(fasta_id, code_to_species)
        sequence = query_to_sequence.get(fasta_id)
        if not species or not sequence:
            continue
        if has_donor:
            donor_hits[species].add(sequence)
        if has_acceptor:
            acceptor_hits[species].add(sequence)
    return donor_hits, acceptor_hits


def build_species_view(
    characterized_by_species: Mapping[str, set[str]],
    unchar_by_species: Mapping[str, set[str]],
    og_hits_by_species: Mapping[str, set[str]],
    donor_hits_by_species: Mapping[str, set[str]],
    acceptor_hits_by_species: Mapping[str, set[str]],
    species_to_code: Mapping[str, str],
    species_to_four: Mapping[str, str],
    included_species: set[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    species_names = (set(characterized_by_species) | set(unchar_by_species)) & included_species
    for species in species_names:
        characterized = characterized_by_species.get(species, set())
        unchar = unchar_by_species.get(species, set())
        all_unique = characterized | unchar
        unchar_matches_characterized = unchar & characterized
        unchar_novel = unchar - characterized
        og_hits = og_hits_by_species.get(species, set()) & unchar
        donor_hits = donor_hits_by_species.get(species, set()) & unchar
        acceptor_hits = acceptor_hits_by_species.get(species, set()) & unchar
        ai_hits = donor_hits | acceptor_hits
        any_prediction = og_hits | ai_hits
        species_code = species_to_four.get(species) or species_to_code.get(species, "")

        rows.append(
            {
                "species": species,
                "species_code": species_code,
                "characterized_unique": len(characterized),
                "uncharacterized_unique": len(unchar),
                "unchar_matching_characterized_unique": len(unchar_matches_characterized),
                "unchar_novel_unique": len(unchar_novel),
                "all_unique_sequences": len(all_unique),
                "funcpred_og_unique": len(og_hits),
                "funcpred_ai_donor_unique": len(donor_hits),
                "funcpred_ai_acceptor_unique": len(acceptor_hits),
                "funcpred_ai_any_unique": len(ai_hits),
                "funcpred_any_unique": len(any_prediction),
                "unchar_without_any_prediction_unique": len(unchar - any_prediction),
                "og_donor_overlap_unique": len(og_hits & donor_hits),
                "og_acceptor_overlap_unique": len(og_hits & acceptor_hits),
                "donor_acceptor_overlap_unique": len(donor_hits & acceptor_hits),
                "og_donor_acceptor_overlap_unique": len(og_hits & donor_hits & acceptor_hits),
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(
        ["all_unique_sequences", "uncharacterized_unique", "species"],
        ascending=[False, False, True],
    )


def main() -> None:
    args = parse_args()
    code_to_species, species_to_four = load_species_mappings(args.species_lineages)
    included_species = load_orthogroup_species(args.orthogroups_tsv, code_to_species)
    characterized_by_species = load_characterized_sequences(
        args.characterized_db,
        args.characterized_fasta,
    )
    unchar_by_species, query_to_sequence, species_to_code = load_unchar_sequences(
        args.unchar_fasta,
        code_to_species,
    )
    og_hits_by_species = load_og_hits(args.og_tsv, query_to_sequence, code_to_species)
    donor_hits_by_species, acceptor_hits_by_species = load_ai_hits(
        args.ai_sequence_summary,
        args.ai_mode,
        args.probability_threshold,
        query_to_sequence,
        code_to_species,
    )
    species_view = build_species_view(
        characterized_by_species,
        unchar_by_species,
        og_hits_by_species,
        donor_hits_by_species,
        acceptor_hits_by_species,
        species_to_code,
        species_to_four,
        included_species,
    )

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    species_view.to_csv(args.output_tsv, sep="\t", index=False)
    print(f"Wrote species sequence prediction view to {args.output_tsv}")


if __name__ == "__main__":
    main()
