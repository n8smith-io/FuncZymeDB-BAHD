#!/usr/bin/env python3
"""
update_database_with_structures.py

Copy existing structure annotations from a previously structure-annotated
enzyme database into a newly rebuilt enzyme database. This is an offline bridge
for propagating OG/database updates while retaining already fetched structures.

Usage:
python code/structure/update_database_with_structures.py \
    --input_enz_db data/database/BAHDv8.1.pfam.og.json \
    --structure_source_db data/database/BAHDv8.pfam.og.struct.json \
    --output_enz_db data/database/BAHDv8.1.pfam.og.struct.json \
    --structures_dir data/structure/BAHDv8_structures \
    --person NS
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


NA = "NA"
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
            "Update an enzyme database with structure_files copied from an "
            "existing structure-annotated database without fetching structures."
        )
    )
    parser.add_argument(
        "--input_enz_db",
        required=True,
        help="Newly rebuilt enzyme JSON database to receive structure annotations.",
    )
    parser.add_argument(
        "--structure_source_db",
        required=True,
        help="Existing enzyme JSON database containing structure_files annotations.",
    )
    parser.add_argument(
        "--output_enz_db",
        required=True,
        help="Path to write the updated enzyme JSON database.",
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help=(
            "Current root directory containing per-fasta_id structure folders. "
            "Copied structure paths are rewritten under this root."
        ),
    )
    parser.add_argument(
        "--person",
        default="NA",
        help="Identifier for the person running the script (used in log metadata).",
    )
    parser.add_argument(
        "--allow_fasta_id_mismatch",
        action="store_true",
        help="Copy structures even when source and target fasta_id values differ.",
    )
    parser.add_argument(
        "--keep_missing_files",
        action="store_true",
        help="Keep copied structure paths even if the corresponding file is not found on disk.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Report planned changes without writing output_enz_db.",
    )
    parser.add_argument(
        "--no_preserve_source_log",
        action="store_true",
        help=(
            "Do not copy non-conflicting log entries from structure_source_db "
            "into the output database."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r") as handle:
        return json.load(handle)


def write_json(path: Path, data: Dict) -> None:
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)


def enzyme_records(db: Dict, path: Path) -> Dict:
    enzymes = db.get("enzymes")
    if not isinstance(enzymes, dict):
        raise SystemExit(f"Invalid enzyme database {path}: 'enzymes' missing or not a dict.")
    return enzymes


def has_structure_extension(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(ext) for ext in STRUCTURE_EXTENSIONS)


def find_structure_file(structures_dir: Path, fasta_id: str, filename: str) -> Optional[Path]:
    preferred = structures_dir / fasta_id / "structure_file" / filename
    if preferred.is_file():
        return preferred

    fasta_root = structures_dir / fasta_id
    if fasta_root.is_dir():
        for candidate in sorted(fasta_root.rglob(filename)):
            if candidate.is_file() and has_structure_extension(candidate):
                return candidate
    return None


def rewrite_structure_path(
    source_path: str,
    structures_dir: Path,
    fasta_id: str,
) -> Tuple[str, Optional[str]]:
    filename = Path(source_path).name
    if not filename:
        return source_path, None
    record_path = structures_dir / fasta_id / "structure_file" / filename
    existing_path = find_structure_file(structures_dir, fasta_id, filename)
    return record_path.as_posix(), existing_path.as_posix() if existing_path else None


def copy_missing_uniprot_metadata(target: Dict, source: Dict) -> List[str]:
    copied_fields: List[str] = []

    source_seq_ids = source.get("sequence_ids")
    if isinstance(source_seq_ids, dict):
        target_seq_ids = target.setdefault("sequence_ids", {})
        if isinstance(target_seq_ids, dict):
            for key in ("UNIPROT_ID", "SWISSPROT_ID"):
                source_value = source_seq_ids.get(key)
                target_value = target_seq_ids.get(key)
                if source_value and source_value != NA and (not target_value or target_value == NA):
                    target_seq_ids[key] = source_value
                    copied_fields.append(f"sequence_ids.{key}")

    source_additional = source.get("additional_metadata")
    if isinstance(source_additional, dict):
        source_value = source_additional.get("UNIPROT_ID_SOURCE")
        if source_value and source_value != NA:
            target_additional = target.setdefault("additional_metadata", {})
            if isinstance(target_additional, dict) and not target_additional.get("UNIPROT_ID_SOURCE"):
                target_additional["UNIPROT_ID_SOURCE"] = source_value
                copied_fields.append("additional_metadata.UNIPROT_ID_SOURCE")

    return copied_fields


def preserve_source_log_entries(
    target_db: Dict,
    source_db: Dict,
) -> Tuple[List[str], List[str]]:
    source_log = source_db.get("log")
    if not isinstance(source_log, dict):
        return [], []

    target_log = target_db.setdefault("log", {})
    if not isinstance(target_log, dict):
        target_log = {}
        target_db["log"] = target_log

    preserved_keys: List[str] = []
    skipped_keys: List[str] = []
    for key, value in source_log.items():
        if key in target_log:
            skipped_keys.append(key)
            continue
        target_log[key] = deepcopy(value)
        preserved_keys.append(key)
    return preserved_keys, skipped_keys


def main() -> None:
    args = parse_args()

    input_db_path = Path(args.input_enz_db)
    source_db_path = Path(args.structure_source_db)
    output_db_path = Path(args.output_enz_db)
    structures_dir = Path(args.structures_dir)

    if not input_db_path.is_file():
        raise SystemExit(f"Input enzyme database not found: {input_db_path}")
    if not source_db_path.is_file():
        raise SystemExit(f"Structure source database not found: {source_db_path}")
    if not structures_dir.is_dir():
        raise SystemExit(f"Structures directory not found: {structures_dir}")

    target_db = load_json(input_db_path)
    source_db = load_json(source_db_path)
    target_enzymes = enzyme_records(target_db, input_db_path)
    source_enzymes = enzyme_records(source_db, source_db_path)

    copied_structures: List[Dict[str, object]] = []
    skipped_entries: List[Dict[str, str]] = []
    missing_files: List[Dict[str, str]] = []
    metadata_updates: List[Dict[str, object]] = []

    for enz_id, target_entry in sorted(target_enzymes.items()):
        source_entry = source_enzymes.get(enz_id)
        if source_entry is None:
            skipped_entries.append({
                "enzyme_id": enz_id,
                "reason": "enzyme_missing_from_structure_source_db",
            })
            target_entry["structure_files"] = []
            continue

        target_fasta_id = target_entry.get("fasta_id") or enz_id
        source_fasta_id = source_entry.get("fasta_id") or enz_id
        if (
            target_fasta_id != source_fasta_id
            and not args.allow_fasta_id_mismatch
        ):
            skipped_entries.append({
                "enzyme_id": enz_id,
                "reason": "fasta_id_mismatch",
                "target_fasta_id": str(target_fasta_id),
                "source_fasta_id": str(source_fasta_id),
            })
            target_entry["structure_files"] = []
            continue

        source_structure_files = source_entry.get("structure_files") or []
        if not isinstance(source_structure_files, list) or not source_structure_files:
            skipped_entries.append({
                "enzyme_id": enz_id,
                "reason": "no_structure_files_in_source_db",
            })
            target_entry["structure_files"] = []
            copied_fields = copy_missing_uniprot_metadata(target_entry, source_entry)
            if copied_fields:
                metadata_updates.append({
                    "enzyme_id": enz_id,
                    "copied_fields": copied_fields,
                })
            continue

        updated_structure_files: List[str] = []
        copied_file_records: List[Dict[str, str]] = []
        for raw_path in source_structure_files:
            if not isinstance(raw_path, str) or not raw_path.strip():
                continue
            record_path, existing_path = rewrite_structure_path(
                raw_path,
                structures_dir,
                str(target_fasta_id),
            )
            if existing_path is None:
                missing_files.append({
                    "enzyme_id": enz_id,
                    "source_structure_file": raw_path,
                    "rewritten_structure_file": record_path,
                })
                if not args.keep_missing_files:
                    continue
            updated_structure_files.append(record_path)
            copied_file_records.append({
                "source_structure_file": raw_path,
                "structure_file": record_path,
                "verified_file": existing_path or "",
            })

        target_entry["structure_files"] = updated_structure_files
        copied_fields = copy_missing_uniprot_metadata(target_entry, source_entry)

        if copied_file_records:
            copied_structures.append({
                "enzyme_id": enz_id,
                "fasta_id": str(target_fasta_id),
                "structure_files": copied_file_records,
            })
        elif source_structure_files:
            skipped_entries.append({
                "enzyme_id": enz_id,
                "reason": "all_source_structure_files_missing_on_disk",
            })
        if copied_fields:
            metadata_updates.append({
                "enzyme_id": enz_id,
                "copied_fields": copied_fields,
            })

    target_only = set(target_enzymes)
    source_with_structures = {
        enz_id
        for enz_id, entry in source_enzymes.items()
        if entry.get("structure_files")
    }
    source_only_with_structures = sorted(source_with_structures - target_only)
    preserved_source_log_keys: List[str] = []
    skipped_source_log_keys: List[str] = []
    if not args.no_preserve_source_log:
        preserved_source_log_keys, skipped_source_log_keys = preserve_source_log_entries(
            target_db,
            source_db,
        )

    log_entry = {
        "time": datetime.now().isoformat(),
        "person": args.person,
        "input": {
            "input_enz_db": str(input_db_path),
            "structure_source_db": str(source_db_path),
            "structures_dir": str(structures_dir),
        },
        "output": {
            "output_enz_db": str(output_db_path),
        },
        "dry_run": bool(args.dry_run),
        "copied_structure_entry_count": len(copied_structures),
        "copied_structure_file_count": sum(
            len(entry["structure_files"]) for entry in copied_structures
        ),
        "missing_file_count": len(missing_files),
        "metadata_update_count": len(metadata_updates),
        "source_only_with_structures": source_only_with_structures,
        "preserved_source_log_keys": preserved_source_log_keys,
        "skipped_source_log_keys": skipped_source_log_keys,
        "copied_structures": copied_structures,
        "metadata_updates": metadata_updates,
        "missing_files": missing_files,
        "skipped_entries": skipped_entries,
    }

    if args.dry_run:
        print(json.dumps(log_entry, indent=2))
        return

    log_section = target_db.setdefault("log", {})
    prefix = "update_database_with_structures_"
    existing_indices: List[int] = []
    for key in log_section:
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        if suffix.isdigit():
            existing_indices.append(int(suffix))
    next_index = (max(existing_indices) + 1) if existing_indices else 0
    log_section[f"{prefix}{next_index}"] = deepcopy(log_entry)

    write_json(output_db_path, target_db)

    print(f"Updated enzyme database written to {output_db_path}")
    print(
        "Copied "
        f"{log_entry['copied_structure_file_count']} structure files across "
        f"{log_entry['copied_structure_entry_count']} enzyme entries."
    )
    if missing_files:
        print(
            f"Warning: {len(missing_files)} source structure files were not found on disk; "
            "see log missing_files for details."
        )
    if source_only_with_structures:
        print(
            f"Warning: {len(source_only_with_structures)} source entries with structures "
            "were absent from the target database."
        )


if __name__ == "__main__":
    main()
