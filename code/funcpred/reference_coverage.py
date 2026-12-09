"""Read the reference proteomes, their species labels and website FuncPred-OG annotations."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import pandas as pd

OG_TSV = Path("data/funcpred/og/website/reference_predictions.tsv")
MISSING_TOKENS = {"", "NA", "N/A", "NONE", "NULL", "NAN"}
SPECIES_ALIASES = {
    "Oryza sativa japonica": "Oryza sativa",
    "Physcomitrella patens": "Physcomitrium patens",
    "Disocorea dumentorum": "Dioscorea dumetorum",
}


def normalize_sequence(sequence: str) -> str:
    return "".join(str(sequence).split()).upper().rstrip("*")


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
            if row["GENOME_DOWNLOAD"].strip().lower() != "yes":
                continue
            species = canonical_species(row["BINOMIAL_NAME"])
            code = clean_text(row["FOUR_LETTER_NAME"])
            if not species or not code or code in code_to_species or species in species_to_four:
                raise ValueError(f"Missing or duplicate reference species assignment in {path}: {code} {species}")
            code_to_species[code] = species
            species_to_four[species] = code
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
    fields = ["QueryID", "Search_Backend", "HitID", "HitAssociatedCompounds"]
    df = pd.read_csv(og_tsv, sep="\t", usecols=fields, dtype=str, keep_default_na=False)
    if set(df["QueryID"]) != query_to_sequence.keys():
        raise ValueError(f"Website query IDs in {og_tsv} differ from the reference FASTA.")
    if not df["Search_Backend"].str.lower().eq("mmseqs2").all():
        raise ValueError(f"Expected MMseqs2 website predictions in {og_tsv}.")
    annotated = df["HitID"].str.strip().ne("") & df["HitAssociatedCompounds"].str.strip().ne("")
    hit_ids = set(df.loc[annotated, "QueryID"])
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
