#!/usr/bin/env python3
"""
place_structures_in_directory.py

Integrate AlphaFold-predicted structures into the existing structures directory
and enzyme database. The script expects a directory containing split FASTA
files (named like `1.fa`, `2.fa`, ...), an `alphafold_out/` directory with
subdirectories matching those numeric indices, and a JSON enzyme database that
uses `fasta_id` as the key for each enzyme entry.

TODO: this is the ingest path that survives the move to folding everything with
ESMFold2, so it needs two changes -- accept whatever output layout ESMFold2
emits (the `alphafold_out/` shape is assumed throughout), and key the structures
directory on a hash of the sequence rather than on `fasta_id`, so a folded
structure survives renames and is shared between the characterized and
uncharacterized stages. See the TODO in `code/structure/methods.md`.

Usage:
python code/structure/place_structures_in_directory.py \
    --predicted_dir data/structure/BAHD_AF_generated_structures_all \
    --enzyme_db data/database/BAHDv8.pfam.og.struct.json \
    --structures_dir data/structure/BAHDv8_struct \
    --person NS

"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import filecmp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy relaxed AlphaFold structures into the structures "
                    "directory and update the enzyme database."
    )
    parser.add_argument(
        "--predicted_dir",
        required=True,
        help="Path to directory containing split FASTA files and alphafold_out/",
    )
    parser.add_argument(
        "--enzyme_db",
        required=True,
        help="Path to the enzyme JSON database to update.",
    )
    parser.add_argument(
        "--output_enz_db",
        help="Optional output path for the updated enzyme database. "
             "If omitted, the input enzyme_db is updated in place.",
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Destination root for structure files (e.g. data/structure/structures).",
    )
    parser.add_argument(
        "--alphafold_subdir",
        default="alphafold_out",
        help="Name of the AlphaFold results subdirectory (default: alphafold_out).",
    )
    parser.add_argument(
        "--person",
        default="NA",
        help="Identifier for the person running the script (used in log metadata).",
    )
    return parser.parse_args()


def load_enzyme_db(path: Path) -> Dict:
    with path.open("r") as handle:
        return json.load(handle)


def write_enzyme_db(path: Path, data: Dict) -> None:
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_fasta_header(fasta_path: Path) -> Optional[str]:
    with fasta_path.open("r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                header = line[1:].strip()
                # Take the first token to match existing fasta_id usage.
                return header.split()[0]
            break
    return None


def build_sequence_index_map(predicted_dir: Path) -> Tuple[Dict[str, str], List[str]]:
    mapping: Dict[str, str] = {}
    warnings: List[str] = []

    for fasta_file in sorted(predicted_dir.glob("*.fa")):
        index_label = fasta_file.stem
        if not index_label.isdigit():
            warnings.append(f"Skipping non-numeric FASTA file: {fasta_file.name}")
            continue
        seq_id = parse_fasta_header(fasta_file)
        if not seq_id:
            warnings.append(f"No FASTA header found in {fasta_file.name}")
            continue
        if seq_id in mapping:
            warnings.append(
                f"Duplicate sequence ID {seq_id} found in {fasta_file.name} "
                f"(previously from {mapping[seq_id]}.fa)"
            )
            continue
        mapping[seq_id] = index_label

    return mapping, warnings


def find_best_relaxed_structure(run_dir: Path) -> Optional[Path]:
    ranking_path = run_dir / "ranking_debug.json"
    if ranking_path.is_file():
        try:
            with ranking_path.open("r") as handle:
                ranking_data = json.load(handle)
            order = ranking_data.get("order", [])
            if order:
                top_model = order[0]
                candidate = run_dir / f"relaxed_{top_model}.pdb"
                if candidate.is_file():
                    return candidate
        except (json.JSONDecodeError, OSError):
            pass

    relaxed_candidates = sorted(run_dir.glob("relaxed_*.pdb"))
    for candidate in relaxed_candidates:
        if candidate.is_file():
            return candidate
    return None


def generate_unique_destination(dest_dir: Path, filename: str) -> Path:
    base = dest_dir / filename
    if not base.exists():
        return base
    stem = base.stem
    suffix = base.suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def ensure_recorded_path(
    structure_files: List[str],
    new_path: str,
) -> bool:
    """Add new_path to structure_files if it is not already present."""
    if new_path in structure_files:
        return False
    structure_files.append(new_path)
    return True


def copy_structure_file(source: Path, destination: Path) -> Path:
    ensure_directory(destination.parent)
    if destination.exists():
        try:
            if filecmp.cmp(source, destination, shallow=False):
                return destination
        except OSError:
            pass
        destination = generate_unique_destination(destination.parent, destination.name)
    shutil.copy2(source, destination)
    return destination


def main() -> None:
    args = parse_args()

    predicted_dir = Path(args.predicted_dir)
    if not predicted_dir.is_dir():
        raise SystemExit(f"Predicted directory not found: {predicted_dir}")

    alphafold_root = predicted_dir / args.alphafold_subdir
    if not alphafold_root.is_dir():
        raise SystemExit(f"AlphaFold output directory missing: {alphafold_root}")

    structures_root = Path(args.structures_dir)
    ensure_directory(structures_root)

    enzyme_db_path = Path(args.enzyme_db)
    if not enzyme_db_path.is_file():
        raise SystemExit(f"Enzyme database not found: {enzyme_db_path}")

    output_db_path = Path(args.output_enz_db) if args.output_enz_db else enzyme_db_path

    enzyme_db = load_enzyme_db(enzyme_db_path)
    enzymes = enzyme_db.get("enzymes")
    if not isinstance(enzymes, dict):
        raise SystemExit("Invalid enzyme database: 'enzymes' field missing or not a dict.")

    seq_index_map, fasta_warnings = build_sequence_index_map(predicted_dir)

    added_structures: List[Dict[str, str]] = []
    skipped_structures: List[Dict[str, str]] = []

    for fasta_id, index_label in sorted(seq_index_map.items()):
        enz_entry = enzymes.get(fasta_id)
        if enz_entry is None:
            skipped_structures.append({
                "fasta_id": fasta_id,
                "index": index_label,
                "reason": "fasta_id_not_in_database",
            })
            continue

        run_dir = alphafold_root / index_label
        if not run_dir.is_dir():
            skipped_structures.append({
                "fasta_id": fasta_id,
                "index": index_label,
                "reason": "alphafold_directory_missing",
            })
            continue

        relaxed_structure = find_best_relaxed_structure(run_dir)
        if not relaxed_structure:
            skipped_structures.append({
                "fasta_id": fasta_id,
                "index": index_label,
                "reason": "relaxed_structure_missing",
            })
            continue

        destination_dir = structures_root / fasta_id / "structure_file"
        ensure_directory(destination_dir)

        destination_path = copy_structure_file(relaxed_structure, destination_dir / relaxed_structure.name)
        record_path = (Path(args.structures_dir) / fasta_id / "structure_file" / destination_path.name).as_posix()

        structure_files = enz_entry.setdefault("structure_files", [])
        added = ensure_recorded_path(structure_files, record_path)
        if added or destination_path != destination_dir / relaxed_structure.name:
            added_structures.append({
                "fasta_id": fasta_id,
                "structure_file": record_path,
                "source_index": index_label,
            })
        else:
            skipped_structures.append({
                "fasta_id": fasta_id,
                "index": index_label,
                "reason": "structure_already_present",
                "structure_file": record_path,
            })

    log_entry = {
        "time": datetime.now().isoformat(),
        "person": args.person,
        "predicted_dir": args.predicted_dir,
        "alphafold_dir": str(alphafold_root),
        "structures_dir": args.structures_dir,
        "added_structures": added_structures,
        "skipped_structures": skipped_structures,
        "fasta_warnings": fasta_warnings,
    }
    log_section = enzyme_db.setdefault("log", {})
    prefix = "added_predicted_structures_"
    existing_indices: List[int] = []
    for key in log_section.keys():
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        if suffix.isdigit():
            existing_indices.append(int(suffix))
    next_index = (max(existing_indices) + 1) if existing_indices else 0
    log_section[f"{prefix}{next_index}"] = log_entry

    write_enzyme_db(output_db_path, enzyme_db)


if __name__ == "__main__":
    main()
