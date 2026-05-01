#!/usr/bin/env python3
"""
pid_annotate_og_db.py

Update an OG JSON database with mean percent identity values from a TSV file.

Usage:
python OG/pid_annotate_og_db.py \
    --og_pid_tsv phylogeny/iTOL_tree_annotation/BAHDv7_og_pid.tsv \
    --og_json OG/BAHDv7_OG.json \
    --person NS
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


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
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r") as handle:
        return json.load(handle)


def write_json(path: Path, data: Dict) -> None:
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)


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
        ],
        "output": [
            ["output_og_json", str(output_path)],
        ],
        "updated_ogs": updated_ogs,
        "missing_ogs": missing_ogs,
        "skipped_rows": skipped_rows,
        "overwritten_ogs": overwritten_ogs,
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
