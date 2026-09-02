#!/usr/bin/env python3
"""
Identify FASTA sequences that lack available structure files.

The script inspects a FASTA file, a JSON enzyme database, and a directory that
stores structure predictions. Any sequence whose identifier does not have an
associated structure file on disk is written to a new FASTA file.

Usage:
python code/structure/get_fasta_no_struct_seqs.py \
  --fasta_file data/database/BAHDv8.pfam.fa \
  --db data/database/BAHDv8.pfam.og.struct.json \
  --structures_dir data/structure/structures \
  --output_fasta data/database/BAHDv8.pfam.no_struct.fasta

"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

STRUCTURE_EXTENSIONS: Tuple[str, ...] = (
    ".pdb",
    ".cif",
    ".mmcif",
    ".pdb.gz",
    ".cif.gz",
    ".mmcif.gz",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write sequences without structures to a new FASTA file by "
            "cross-referencing the FASTA file, enzyme database JSON, and "
            "structures directory."
        )
    )
    parser.add_argument(
        "--fasta_file",
        required=True,
        help="Input FASTA file containing sequence records.",
    )
    parser.add_argument(
        "--db",
        required=True,
        help="Enzyme database JSON file (e.g. data/database/BAHDv8.pfam.og.struct.json).",
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Directory that contains per-sequence structure results.",
    )
    parser.add_argument(
        "--output_fasta",
        required=True,
        help="Output FASTA file for sequences with no associated structures.",
    )
    parser.add_argument(
        "--extensions",
        nargs="*",
        default=list(STRUCTURE_EXTENSIONS),
        help=(
            "File extensions that count as valid structures (default: "
            ".pdb, .cif, .mmcif, and compressed variants)."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print identifiers lacking structures as they are discovered.",
    )
    return parser.parse_args()


def normalize_extensions(raw_exts: Sequence[str]) -> Tuple[str, ...]:
    normalized = []
    for ext in raw_exts:
        ext = ext.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        normalized.append(ext)
    if not normalized:
        normalized = list(STRUCTURE_EXTENSIONS)
    return tuple(sorted(set(normalized)))


def has_structure_extension(path: Path, allowed_suffixes: Tuple[str, ...]) -> bool:
    name = path.name.lower()
    return any(name.endswith(ext) for ext in allowed_suffixes)


def find_structure_files_for_id(
    structures_dir: Path, sequence_id: str, allowed_suffixes: Tuple[str, ...]
) -> List[Path]:
    disk_matches = set()
    candidate_dir = structures_dir / sequence_id
    if candidate_dir.is_dir():
        for child in candidate_dir.rglob("*"):
            if child.is_file() and has_structure_extension(child, allowed_suffixes):
                disk_matches.add(child)
    elif candidate_dir.is_file() and has_structure_extension(
        candidate_dir, allowed_suffixes
    ):
        disk_matches.add(candidate_dir)

    for ext in allowed_suffixes:
        candidate = structures_dir / f"{sequence_id}{ext}"
        if candidate.is_file():
            disk_matches.add(candidate)
    return sorted(disk_matches)


def load_structure_metadata(db_path: Path) -> Dict[str, Dict[str, Sequence[str]]]:
    with db_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    enzymes = data.get("enzymes", {})
    mapping: Dict[str, Dict[str, Sequence[str]]] = {}
    for enzyme in enzymes.values():
        seq_id = enzyme.get("fasta_id") or enzyme.get("enzyme_id")
        if not seq_id:
            continue
        struct_files = enzyme.get("structure_files") or []
        struct_failures = enzyme.get("structure_failures") or []
        if seq_id not in mapping:
            mapping[seq_id] = {
                "structure_files": list(struct_files),
                "structure_failures": list(struct_failures),
            }
            continue
        # Merge metadata if sequence appears multiple times.
        mapping[seq_id]["structure_files"] = sorted(
            set(mapping[seq_id]["structure_files"]) | set(struct_files)
        )
        mapping[seq_id]["structure_failures"] = sorted(
            set(mapping[seq_id]["structure_failures"]) | set(struct_failures)
        )
    return mapping


def existing_json_paths(
    json_paths: Sequence[str], base_dir: Path, allowed_suffixes: Tuple[str, ...]
) -> List[Path]:
    matches = []
    for path_str in json_paths:
        if not path_str:
            continue
        candidate = Path(path_str)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        if candidate.is_file() and has_structure_extension(candidate, allowed_suffixes):
            matches.append(candidate)
    return matches


def write_missing_sequences(
    missing_records: Iterable[SeqRecord], output_path: Path
) -> int:
    records = list(missing_records)
    if not records:
        output_path.write_text("", encoding="utf-8")
        return 0
    with output_path.open("w", encoding="utf-8") as handle:
        SeqIO.write(records, handle, "fasta")
    return len(records)


def main() -> None:
    args = parse_args()
    fasta_path = Path(args.fasta_file)
    db_path = Path(args.db)
    structures_dir = Path(args.structures_dir)
    output_path = Path(args.output_fasta)
    allowed_extensions = normalize_extensions(args.extensions)

    if output_path.parent and not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)

    for path, desc in (
        (fasta_path, "FASTA file"),
        (db_path, "JSON database"),
        (structures_dir, "structures directory"),
    ):
        if not path.exists():
            sys.exit(f"{desc} not found: {path}")

    metadata = load_structure_metadata(db_path)
    base_dir = db_path.parent

    total = 0
    missing_ids: List[str] = []
    missing_records: List[SeqRecord] = []
    found_with_json_only = 0

    for record in SeqIO.parse(str(fasta_path), "fasta"):
        total += 1
        seq_id = record.id
        disk_structures = find_structure_files_for_id(
            structures_dir, seq_id, allowed_extensions
        )
        record_meta = metadata.get(seq_id)
        json_structures: Sequence[str] = []
        if record_meta:
            json_structures = record_meta.get("structure_files", [])
        json_paths = existing_json_paths(json_structures, base_dir, allowed_extensions)

        has_structure = bool(disk_structures)
        if not has_structure and json_paths:
            has_structure = True
            found_with_json_only += 1

        if has_structure:
            continue

        missing_records.append(record)
        missing_ids.append(seq_id)
        if args.verbose:
            sys.stdout.write(f"{seq_id}\n")

    write_missing_sequences(missing_records, output_path)
    without_structures = len(missing_records)
    with_structures = total - without_structures

    summary_lines = [
        f"Total sequences processed: {total}",
        f"Sequences with structures on disk: {with_structures}",
        f"Sequences relying solely on JSON structure paths: {found_with_json_only}",
        f"Sequences without structures: {without_structures}",
        f"Output FASTA: {output_path}",
    ]
    sys.stdout.write("\n".join(summary_lines) + "\n")

    if missing_ids:
        db_only_failures = sum(
            1
            for seq_id in missing_ids
            if metadata.get(seq_id, {}).get("structure_failures")
        )
        sys.stdout.write(
            f"Sequences with recorded JSON failures: {db_only_failures}\n"
        )


if __name__ == "__main__":
    main()
