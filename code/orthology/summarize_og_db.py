#!/usr/bin/env python3
"""
Summarize OG database with mean PID by lineage level.

Usage:
python code/orthology/summarize_og_db.py \
  --og_json data/orthology/BAHDv8_OG.json \
  --output_log data/orthology/BAHDv8_OG_summary.log
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LINEAGE_ORDER = [
    "species",
    "genus",
    "family",
    "order",
    "clade1",
    "clade2",
    "clade3",
    "clade4",
    "clade5",
    "clade6",
    "clade7",
    "clade8",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize OG DB with mean PID per lineage level."
    )
    parser.add_argument(
        "--og_json",
        required=True,
        help="Input OG JSON database.",
    )
    parser.add_argument(
        "--output_log",
        required=True,
        help="Output .log file path.",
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


def get_lineage_level(
    lineages: Dict[str, List[str]],
    narrowest_common_lineage: Optional[str],
) -> Optional[str]:
    if not narrowest_common_lineage or not isinstance(lineages, dict):
        return None
    for level in LINEAGE_ORDER:
        values = lineages.get(level)
        if isinstance(values, list) and narrowest_common_lineage in values:
            return level
    return None


def enzyme_count(og_entry: Dict) -> int:
    unchar = og_entry.get("unchar_enz")
    char = og_entry.get("char_enz")
    count = 0
    if isinstance(unchar, list):
        count += len(unchar)
    if isinstance(char, list):
        count += len(char)
    return count


def main() -> None:
    args = parse_args()

    og_json_path = Path(args.og_json)
    if not og_json_path.is_file():
        raise SystemExit(f"OG JSON not found: {og_json_path}")

    output_log_path = Path(args.output_log)

    og_db = load_json(og_json_path)
    orthogroups = og_db.get("orthogroups")
    if not isinstance(orthogroups, dict):
        raise SystemExit("Invalid OG JSON: 'orthogroups' field missing or not a dict.")

    per_og: Dict[str, Dict[str, Optional[object]]] = {}
    warnings: List[Dict[str, str]] = []

    level_totals: Dict[str, Dict[str, float]] = {}
    for level in LINEAGE_ORDER:
        level_totals[level] = {
            "weighted_pid_sum": 0.0,
            "enz_count": 0.0,
            "og_count": 0.0,
            "pid_count": 0.0,
        }
    level_totals["unknown"] = {
        "weighted_pid_sum": 0.0,
        "enz_count": 0.0,
        "og_count": 0.0,
        "pid_count": 0.0,
    }

    for og_id, og_entry in sorted(orthogroups.items()):
        lineages = og_entry.get("lineages", {})
        ncl = og_entry.get("narrowest_common_lineage")
        level = get_lineage_level(lineages, ncl)
        if level is None:
            level = "unknown"
            warnings.append({
                "og": og_id,
                "reason": "narrowest_common_lineage_not_found_in_lineages",
                "narrowest_common_lineage": "" if ncl is None else str(ncl),
            })

        mean_pid = og_entry.get("mean_percent_identity")
        if mean_pid is not None:
            try:
                mean_pid = float(mean_pid)
            except (TypeError, ValueError):
                warnings.append({
                    "og": og_id,
                    "reason": "non_numeric_mean_percent_identity",
                    "value": "" if mean_pid is None else str(mean_pid),
                })
                mean_pid = None

        enz_count = enzyme_count(og_entry)

        per_og[og_id] = {
            "narrowest_common_lineage": ncl,
            "narrowest_common_lineage_level": level,
            "mean_percent_identity": mean_pid,
            "enz_count": enz_count,
        }

        level_totals[level]["og_count"] += 1.0
        level_totals[level]["enz_count"] += float(enz_count)
        if mean_pid is not None:
            level_totals[level]["pid_count"] += 1.0
            level_totals[level]["weighted_pid_sum"] += mean_pid * float(enz_count)

    level_summary: Dict[str, Dict[str, Optional[float]]] = {}
    for level, totals in level_totals.items():
        enz_count = totals["enz_count"]
        weighted_pid_sum = totals["weighted_pid_sum"]
        weighted_mean_pid = None
        if enz_count > 0:
            weighted_mean_pid = weighted_pid_sum / enz_count
        level_summary[level] = {
            "weighted_mean_percent_identity": weighted_mean_pid,
            "og_count": int(totals["og_count"]),
            "enz_count": int(enz_count),
            "og_with_pid_count": int(totals["pid_count"]),
        }

    log_payload = {
        "time": datetime.now().isoformat(),
        "person": args.person,
        "input": {
            "og_json": str(og_json_path),
        },
        "output": {
            "output_log": str(output_log_path),
        },
        "per_og": per_og,
        "level_summary": level_summary,
        "warnings": warnings,
    }

    with output_log_path.open("w") as handle:
        json.dump(log_payload, handle, indent=2)


if __name__ == "__main__":
    main()
