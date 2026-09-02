#!/usr/bin/env python3
"""
pid_annotate_og_db.py

Update an OG JSON database with mean percent identity values from a TSV file.

Usage:
python code/orthology/pid_annotate_og_db.py \
    --og_pid_tsv data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
    --og_json data/orthology/BAHDv8_OG.json \
    --person NS
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Annotate orthogroup JSON with mean percent identity values."
    )
    parser.add_argument(
        "--og_pid_tsv",
        required=True,
        help="TSV file with OG ID and mean_pid_all columns.",
    )
    parser.add_argument(
        "--og_json",
        required=True,
        help="Input OG JSON database to update.",
    )
    parser.add_argument(
        "--output_og_json",
        help="Optional output path for updated OG JSON. If omitted, updates in place.",
    )
    parser.add_argument(
        "--person",
        default="NA",
        help="Identifier for the person running the script (used in log metadata).",
    )
    parser.add_argument(
        "--char_fasta",
        default="data/database/BAHDv8.pfam.fa",
        help=(
            "FASTA of characterized sequences used to check for identical same-species "
            "duplicates (default: data/database/BAHDv8.pfam.fa). If missing, the duplicate check is skipped."
        ),
    )
    parser.add_argument(
        "--unchar_fasta",
        default="data/orthology/unchar_BAHD.fa",
        help=(
            "FASTA of uncharacterized sequences used to check for identical same-species "
            "duplicates (default: data/orthology/unchar_BAHD.fa). If missing, the duplicate check is skipped."
        ),
    )
    parser.add_argument(
        "--duplicate_warning_limit",
        type=int,
        default=50,
        help="Maximum number of duplicate warning lines to print to the terminal (default: 50).",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r") as handle:
        return json.load(handle)


def write_json(path: Path, data: Dict) -> None:
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)


def resolve_input_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_file() or path.is_absolute():
        return path
    repo_relative = Path(__file__).resolve().parents[1] / path
    if repo_relative.is_file():
        return repo_relative
    return path


def parse_mean_pid(value: str) -> Optional[float]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.upper() == "NA":
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def read_pid_table(tsv_path: Path) -> Tuple[Dict[str, float], List[Dict[str, str]]]:
    og_to_pid: Dict[str, float] = {}
    skipped_rows: List[Dict[str, str]] = []
    with tsv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise SystemExit("PID TSV appears to be empty or missing headers.")
        for row in reader:
            og_id = (row.get("og") or row.get("OG") or "").strip()
            if not og_id:
                skipped_rows.append({
                    "reason": "missing_og_id",
                    "row": str(row),
                })
                continue
            mean_pid_raw = row.get("mean_pid_all")
            mean_pid = parse_mean_pid(mean_pid_raw)
            if mean_pid is None:
                skipped_rows.append({
                    "og": og_id,
                    "reason": "missing_or_non_numeric_mean_pid_all",
                    "value": "" if mean_pid_raw is None else str(mean_pid_raw),
                })
                continue
            og_to_pid[og_id] = mean_pid
    return og_to_pid, skipped_rows


def read_fasta(path: Path) -> Dict[str, str]:
    sequences: Dict[str, List[str]] = {}
    current_id: Optional[str] = None
    with path.open("r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                current_id = line[1:].split(None, 1)[0]
                sequences.setdefault(current_id, [])
                continue
            if current_id is not None:
                sequences[current_id].append(line)
    return {seq_id: "".join(parts) for seq_id, parts in sequences.items()}


def sequence_records_for_og(
    og_id: str,
    og_entry: Dict,
    og_map: Dict[str, Dict[str, str]],
    char_sequences: Dict[str, str],
    unchar_sequences: Dict[str, str],
) -> Iterable[Tuple[str, str, str, str]]:
    for seq_id in og_entry.get("char_enz") or []:
        sequence = char_sequences.get(seq_id)
        if sequence is None:
            continue
        species = (og_map.get(seq_id) or {}).get("species") or "NA"
        yield seq_id, species, sequence, "char"
    for seq_id in og_entry.get("unchar_enz") or []:
        sequence = unchar_sequences.get(seq_id)
        if sequence is None:
            continue
        species = (og_map.get(seq_id) or {}).get("species") or "NA"
        yield seq_id, species, sequence, "unchar"


def find_same_species_identical_sequences(
    orthogroups: Dict,
    og_map: Dict[str, Dict[str, str]],
    char_sequences: Dict[str, str],
    unchar_sequences: Dict[str, str],
) -> List[Dict[str, object]]:
    duplicate_warnings: List[Dict[str, object]] = []
    for og_id, og_entry in sorted(orthogroups.items()):
        sequence_groups: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        for seq_id, species, sequence, source in sequence_records_for_og(
            og_id,
            og_entry,
            og_map,
            char_sequences,
            unchar_sequences,
        ):
            if species == "NA":
                continue
            sequence_groups.setdefault((species, sequence), []).append((seq_id, source))

        for (species, sequence), matches in sorted(sequence_groups.items()):
            if len(matches) < 2:
                continue
            duplicate_warnings.append({
                "og": og_id,
                "species": species,
                "sequence_length": len(sequence),
                "sequence_ids": [seq_id for seq_id, _ in matches],
                "sources": [source for _, source in matches],
            })
    return duplicate_warnings


def warn_duplicate_sequences(warnings: List[Dict[str, object]], limit: int) -> None:
    if not warnings:
        return
    print(
        "Warning: found "
        f"{len(warnings)} same-species groups with 100% identical sequences in the OG database.",
        file=sys.stderr,
        flush=True,
    )
    if limit <= 0:
        return
    for warning in warnings[:limit]:
        sequence_ids = ", ".join(str(seq_id) for seq_id in warning["sequence_ids"])
        print(
            "Warning: same-species identical sequences "
            f"OG={warning['og']} species={warning['species']} ids={sequence_ids}",
            file=sys.stderr,
            flush=True,
        )
    remaining = len(warnings) - limit
    if remaining > 0:
        print(
            f"Warning: {remaining} additional same-species identical sequence groups "
            "were omitted from terminal output; see the OG JSON log entry for details.",
            file=sys.stderr,
            flush=True,
        )


def main() -> None:
    args = parse_args()

    og_json_path = Path(args.og_json)
    if not og_json_path.is_file():
        raise SystemExit(f"OG JSON not found: {og_json_path}")

    og_pid_path = Path(args.og_pid_tsv)
    if not og_pid_path.is_file():
        raise SystemExit(f"OG PID TSV not found: {og_pid_path}")

    output_path = Path(args.output_og_json) if args.output_og_json else og_json_path

    og_db = load_json(og_json_path)
    orthogroups = og_db.get("orthogroups")
    if not isinstance(orthogroups, dict):
        raise SystemExit("Invalid OG JSON: 'orthogroups' field missing or not a dict.")

    og_to_pid, skipped_rows = read_pid_table(og_pid_path)
    duplicate_sequence_warnings: List[Dict[str, object]] = []
    duplicate_check_status = "skipped"
    duplicate_check_inputs = {
        "char_fasta": args.char_fasta,
        "unchar_fasta": args.unchar_fasta,
    }
    char_fasta_path = resolve_input_path(args.char_fasta)
    unchar_fasta_path = resolve_input_path(args.unchar_fasta)
    og_map = og_db.get("og_map")
    if (
        isinstance(og_map, dict)
        and char_fasta_path.is_file()
        and unchar_fasta_path.is_file()
    ):
        char_sequences = read_fasta(char_fasta_path)
        unchar_sequences = read_fasta(unchar_fasta_path)
        duplicate_sequence_warnings = find_same_species_identical_sequences(
            orthogroups,
            og_map,
            char_sequences,
            unchar_sequences,
        )
        duplicate_check_status = "completed"
        warn_duplicate_sequences(duplicate_sequence_warnings, args.duplicate_warning_limit)
    else:
        reasons: List[str] = []
        if not isinstance(og_map, dict):
            reasons.append("og_map missing from OG JSON")
        if not char_fasta_path.is_file():
            reasons.append(f"char_fasta not found: {char_fasta_path}")
        if not unchar_fasta_path.is_file():
            reasons.append(f"unchar_fasta not found: {unchar_fasta_path}")
        duplicate_check_status = "skipped: " + "; ".join(reasons)
        print(
            "Warning: same-species identical sequence duplicate check skipped "
            f"({'; '.join(reasons)}).",
            file=sys.stderr,
            flush=True,
        )

    updated_ogs: List[str] = []
    overwritten_ogs: List[Dict[str, str]] = []
    missing_ogs: List[str] = []

    for og_id, mean_pid in sorted(og_to_pid.items()):
        og_entry = orthogroups.get(og_id)
        if og_entry is None:
            missing_ogs.append(og_id)
            continue
        existing = og_entry.get("mean_percent_identity")
        og_entry["mean_percent_identity"] = mean_pid
        updated_ogs.append(og_id)
        if existing is not None and existing != mean_pid:
            overwritten_ogs.append({
                "og": og_id,
                "previous": str(existing),
                "new": str(mean_pid),
            })

    log_entry = {
        "time": datetime.now().isoformat(),
        "person": args.person,
        "input": [
            ["og_pid_tsv", args.og_pid_tsv],
            ["og_json", args.og_json],
            ["char_fasta", args.char_fasta],
            ["unchar_fasta", args.unchar_fasta],
        ],
        "output": [
            ["output_og_json", str(output_path)],
        ],
        "updated_ogs": updated_ogs,
        "missing_ogs": missing_ogs,
        "skipped_rows": skipped_rows,
        "overwritten_ogs": overwritten_ogs,
        "same_species_identical_sequence_check": {
            "status": duplicate_check_status,
            "input": duplicate_check_inputs,
            "warning_count": len(duplicate_sequence_warnings),
            "warnings": duplicate_sequence_warnings,
        },
    }
    log_section = og_db.setdefault("log", {})
    prefix = "mean_percent_identity_update_"
    existing_indices: List[int] = []
    for key in log_section.keys():
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        if suffix.isdigit():
            existing_indices.append(int(suffix))
    next_index = (max(existing_indices) + 1) if existing_indices else 0
    log_section[f"{prefix}{next_index}"] = log_entry

    write_json(output_path, og_db)


if __name__ == "__main__":
    main()
