#!/usr/bin/env python3
"""
Extend data/orthology/clade PID TSVs with Jaccard indices for acceptor categories
and donor types using iTOL binary annotation datasets.

Assumptions for iTOL binary files:
- "-1" means not present.
- "0" and "1" both indicate present (different symbol fill states).

Example:
python code/phylo/extend_pid_with_jaccard.py \
  --og-pid data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
  --clade-pid data/phylo/iTOL_tree_annotation/BAHDv8_clade_pid.tsv \
  --acceptor-itol data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_acceptor_categories.itol.txt \
  --donor-itol data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_donor_type.itol.txt \
  --og-json data/orthology/BAHDv8_OG.json \
  --og-to-clade data/phylo/iTOL_tree_annotation/BAHDv8_og_to_clade_labels.tsv \
  --og-out data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.jaccard.tsv \
  --clade-out data/phylo/iTOL_tree_annotation/BAHDv8_clade_pid.jaccard.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extend data/orthology/clade PID TSVs with Jaccard indices derived from iTOL "
            "binary annotation datasets."
        )
    )
    parser.add_argument("--og-pid", type=Path, required=True)
    parser.add_argument("--clade-pid", type=Path, required=True)
    parser.add_argument("--acceptor-itol", type=Path, required=True)
    parser.add_argument("--donor-itol", type=Path, required=True)
    parser.add_argument("--og-json", type=Path, required=True)
    parser.add_argument("--og-out", type=Path, required=True)
    parser.add_argument("--clade-out", type=Path, required=True)
    parser.add_argument(
        "--og-to-clade",
        type=Path,
        default=None,
        help="Optional TSV mapping OG to clade label (e.g., BAHDv8_og_to_clade_labels.tsv).",
    )
    return parser.parse_args()


def load_og_members(og_json_path: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    data = json.loads(og_json_path.read_text())
    orthogroups = data.get("orthogroups", {})
    members_all: Dict[str, List[str]] = {}
    members_char: Dict[str, List[str]] = {}
    for og, entry in orthogroups.items():
        char = list(entry.get("char_enz") or [])
        unchar = list(entry.get("unchar_enz") or [])
        members_all[og] = char + unchar
        members_char[og] = char
    return members_all, members_char


def parse_itol_binary(
    path: Path,
    ignore_labels: Optional[Set[str]] = None,
) -> Tuple[List[str], Dict[str, Set[str]]]:
    separator = ","
    labels: List[str] = []
    data: Dict[str, Set[str]] = {}
    ignore = ignore_labels or set()
    in_data = False
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not in_data:
            if line.startswith("SEPARATOR"):
                parts = line.split(None, 1)
                if len(parts) == 2:
                    sep_val = parts[1].strip().upper()
                    if sep_val == "TAB":
                        separator = "\t"
                    elif sep_val == "SPACE":
                        separator = " "
                    else:
                        separator = ","
            elif line.startswith("FIELD_LABELS"):
                _, label_blob = line.split(separator, 1)
                labels = [x.strip() for x in label_blob.split(separator)]
            elif line == "DATA":
                in_data = True
            continue

        parts = line.split(separator)
        if not parts:
            continue
        seq_id = parts[0].strip()
        if not seq_id:
            continue
        values = parts[1:]
        present: Set[str] = set()
        for label, value in zip(labels, values):
            v = value.strip()
            if v == "-1" or v == "":
                continue
            if label in ignore:
                continue
            present.add(label)
        data[seq_id] = present
    return labels, data


def jaccard_pair(a: Set[str], b: Set[str]) -> Optional[float]:
    union = a | b
    if not union:
        return None
    return len(a & b) / float(len(union))


def mean_pairwise_jaccard(sets: Sequence[Set[str]]) -> Optional[float]:
    n = len(sets)
    if n < 2:
        return None
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            value = jaccard_pair(sets[i], sets[j])
            if value is None:
                continue
            total += value
            count += 1
    if count == 0:
        return None
    return total / count


def collect_group_sets(
    leaf_ids: Iterable[str],
    annotations: Dict[str, Set[str]],
) -> Tuple[List[Set[str]], int]:
    sets: List[Set[str]] = []
    missing = 0
    for leaf_id in leaf_ids:
        if leaf_id in annotations:
            sets.append(annotations[leaf_id])
        else:
            missing += 1
    return sets, missing


def format_float(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{value:.6f}"


def parse_float(value: str) -> Optional[float]:
    if not value or value == "NA":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read_tsv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = [dict(row) for row in reader]
    return list(reader.fieldnames or []), rows


def write_tsv(path: Path, header: List[str], rows: List[Dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def extend_og_rows(
    rows: List[Dict[str, str]],
    og_members: Dict[str, List[str]],
    acceptor_map: Dict[str, Set[str]],
    donor_map: Dict[str, Set[str]],
) -> List[Dict[str, str]]:
    for row in rows:
        og_id = (row.get("og") or "").strip()
        members = og_members.get(og_id, [])
        acceptor_sets, acceptor_missing = collect_group_sets(members, acceptor_map)
        donor_sets, donor_missing = collect_group_sets(members, donor_map)

        row["acceptor_jaccard"] = format_float(mean_pairwise_jaccard(acceptor_sets))
        row["donor_jaccard"] = format_float(mean_pairwise_jaccard(donor_sets))
        row["acceptor_leaf_count"] = str(len(acceptor_sets))
        row["donor_leaf_count"] = str(len(donor_sets))
        row["acceptor_missing_leaf_count"] = str(acceptor_missing)
        row["donor_missing_leaf_count"] = str(donor_missing)
    return rows


def parse_og_list(value: str) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split("|") if item.strip()]


def load_og_to_clade(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    mapping: Dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        og = parts[0].strip()
        clade_label = parts[2].strip()
        if og:
            mapping[og] = clade_label
    return mapping


def clade_number_from_label(label: str) -> int:
    if not label:
        return 0
    digits = "".join(ch for ch in label if ch.isdigit())
    return int(digits) if digits else 0


def top_type_activities(
    char_leaf_ids: Sequence[str],
    acceptor_map: Dict[str, Set[str]],
    donor_map: Dict[str, Set[str]],
) -> List[str]:
    if not char_leaf_ids:
        return ["0.0000|NA|NA", "0.0000|NA|NA", "0.0000|NA|NA"]

    combo_counts: Counter[Tuple[str, str]] = Counter()
    eligible_leaves = 0
    for leaf_id in char_leaf_ids:
        acceptors = acceptor_map.get(leaf_id, set())
        donors = donor_map.get(leaf_id, set())
        if not acceptors or not donors:
            continue
        eligible_leaves += 1
        # Count each activity combination at most once per leaf.
        for acceptor in acceptors:
            for donor in donors:
                combo_counts[(acceptor, donor)] += 1

    if eligible_leaves == 0 or not combo_counts:
        return ["0.0000|NA|NA", "0.0000|NA|NA", "0.0000|NA|NA"]

    ranked = sorted(combo_counts.items(), key=lambda x: (-x[1], x[0][0], x[0][1]))
    outputs: List[str] = []
    for (acceptor, donor), count in ranked[:3]:
        outputs.append(f"{count / eligible_leaves:.4f}|{acceptor}|{donor}")
    while len(outputs) < 3:
        outputs.append("0.0000|NA|NA")
    return outputs


def extend_clade_rows(
    rows: List[Dict[str, str]],
    og_members: Dict[str, List[str]],
    og_char_members: Dict[str, List[str]],
    acceptor_map: Dict[str, Set[str]],
    donor_map: Dict[str, Set[str]],
    og_jaccard: Dict[str, Tuple[Optional[float], Optional[float]]],
    og_mean_pid_all: Dict[str, Optional[float]],
) -> List[Dict[str, str]]:
    for row in rows:
        ogs = parse_og_list((row.get("ogs") or "").strip())
        leaf_ids: List[str] = []
        for og in ogs:
            leaf_ids.extend(og_members.get(og, []))
        # de-duplicate while preserving order
        seen = set()
        unique_leaf_ids = []
        for leaf_id in leaf_ids:
            if leaf_id not in seen:
                seen.add(leaf_id)
                unique_leaf_ids.append(leaf_id)
        char_leaf_ids: List[str] = []
        for og in ogs:
            char_leaf_ids.extend(og_char_members.get(og, []))
        seen_char = set()
        unique_char_leaf_ids: List[str] = []
        for leaf_id in char_leaf_ids:
            if leaf_id not in seen_char:
                seen_char.add(leaf_id)
                unique_char_leaf_ids.append(leaf_id)
        top3 = top_type_activities(unique_char_leaf_ids, acceptor_map, donor_map)
        row["type_activity_1"] = top3[0]
        row["type_activity_2"] = top3[1]
        row["type_activity_3"] = top3[2]

        acceptor_sets, acceptor_missing = collect_group_sets(unique_leaf_ids, acceptor_map)
        donor_sets, donor_missing = collect_group_sets(unique_leaf_ids, donor_map)

        og_acceptor_vals: List[float] = []
        og_donor_vals: List[float] = []
        og_mean_pid_vals: List[float] = []
        for og in ogs:
            og_acc, og_don = og_jaccard.get(og, (None, None))
            if og_acc is not None:
                og_acceptor_vals.append(og_acc)
            if og_don is not None:
                og_donor_vals.append(og_don)
            og_mean = og_mean_pid_all.get(og)
            if og_mean is not None:
                og_mean_pid_vals.append(og_mean)

        row["clade_acceptor_jaccard"] = format_float(mean_pairwise_jaccard(acceptor_sets))
        row["clade_donor_jaccard"] = format_float(mean_pairwise_jaccard(donor_sets))
        row["unweighted_og_acceptor_jaccard"] = format_float(
            sum(og_acceptor_vals) / len(og_acceptor_vals) if og_acceptor_vals else None
        )
        row["unweighted_og_donor_jaccard"] = format_float(
            sum(og_donor_vals) / len(og_donor_vals) if og_donor_vals else None
        )
        row["unweighted_og_mean_pid_all"] = format_float(
            sum(og_mean_pid_vals) / len(og_mean_pid_vals) if og_mean_pid_vals else None
        )
        row["acceptor_leaf_count"] = str(len(acceptor_sets))
        row["donor_leaf_count"] = str(len(donor_sets))
        row["acceptor_missing_leaf_count"] = str(acceptor_missing)
        row["donor_missing_leaf_count"] = str(donor_missing)
    return rows


def main() -> None:
    args = parse_args()

    og_members, og_char_members = load_og_members(args.og_json)
    _, acceptor_map = parse_itol_binary(
        args.acceptor_itol,
        ignore_labels={"Other (single compound)", "Unclassified"},
    )
    _, donor_map = parse_itol_binary(args.donor_itol)
    og_to_clade = load_og_to_clade(args.og_to_clade)

    og_header, og_rows = read_tsv(args.og_pid)
    clade_header, clade_rows = read_tsv(args.clade_pid)

    extra_cols = [
        "acceptor_jaccard",
        "donor_jaccard",
        "acceptor_leaf_count",
        "donor_leaf_count",
        "acceptor_missing_leaf_count",
        "donor_missing_leaf_count",
    ]

    og_rows = extend_og_rows(og_rows, og_members, acceptor_map, donor_map)
    og_jaccard: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    og_mean_pid_all: Dict[str, Optional[float]] = {}
    for row in og_rows:
        og_id = (row.get("og") or "").strip()
        og_jaccard[og_id] = (
            parse_float(row.get("acceptor_jaccard", "")),
            parse_float(row.get("donor_jaccard", "")),
        )
        og_mean_pid_all[og_id] = parse_float(row.get("mean_pid_all", ""))
    if og_to_clade:
        for row in og_rows:
            og_id = (row.get("og") or "").strip()
            clade_label = og_to_clade.get(og_id, "")
            row["clade_number"] = str(clade_number_from_label(clade_label))
    else:
        for row in og_rows:
            row["clade_number"] = "0"
    clade_rows = extend_clade_rows(
        clade_rows,
        og_members,
        og_char_members,
        acceptor_map,
        donor_map,
        og_jaccard,
        og_mean_pid_all,
    )

    og_header = og_header + [c for c in extra_cols if c not in og_header]
    if "clade_number" not in og_header:
        og_header.append("clade_number")
    clade_header = clade_header + [
        c for c in extra_cols if c not in clade_header and c not in {"acceptor_jaccard", "donor_jaccard"}
    ]
    for col in (
        "clade_acceptor_jaccard",
        "clade_donor_jaccard",
        "unweighted_og_acceptor_jaccard",
        "unweighted_og_donor_jaccard",
        "unweighted_og_mean_pid_all",
        "type_activity_1",
        "type_activity_2",
        "type_activity_3",
    ):
        if col not in clade_header:
            clade_header.append(col)
    if "ogs" in clade_header:
        clade_header = [c for c in clade_header if c != "ogs"] + ["ogs"]

    write_tsv(args.og_out, og_header, og_rows)
    write_tsv(args.clade_out, clade_header, clade_rows)


if __name__ == "__main__":
    main()
