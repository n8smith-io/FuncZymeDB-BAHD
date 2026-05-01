#!/usr/bin/env python3
"""
og_clade_analysis.py

Compute mean pairwise % identity within orthologous groups (OGs) and clades
using the OG-to-clade sequence map plus OG membership and sequence FASTAs.

Usage:
python phylogeny/iTOL_tree_annotation/og_clade_analysis.py \
  --og-clade-map phylogeny/iTOL_tree_annotation/BAHDv7_og_clade_map.tsv \
  --og-json OG/BAHDv7_OG.json \
  --char-fasta BAHDv7.pfam.fa \
  --unchar-fasta BLAST_DB_all_BAHD/unchar_BAHD.fa \
  --og-out phylogeny/iTOL_tree_annotation/BAHDv7_og_pid.tsv \
  --clade-out phylogeny/iTOL_tree_annotation/BAHDv7_clade_pid.tsv \
  --threads 80 \
  --log-every 1000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from Bio import Align
from Bio import SeqIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute mean pairwise % identity by OG and by clade using FOGSAA."
        )
    )
    parser.add_argument(
        "--og-clade-map",
        type=Path,
        required=True,
        help="TSV with sequence_id<TAB>OG<TAB>clade label.",
    )
    parser.add_argument(
        "--og-json",
        type=Path,
        required=True,
        help="Orthogroup JSON (e.g., OG/BAHDv7_OG.json).",
    )
    parser.add_argument(
        "--char-fasta",
        type=Path,
        required=True,
        help="FASTA of characterized sequences (e.g., BAHDv7.pfam.fa).",
    )
    parser.add_argument(
        "--unchar-fasta",
        type=Path,
        required=True,
        help="FASTA of uncharacterized sequences (e.g., BLAST_DB_all_BAHD/unchar_BAHD.fa).",
    )
    parser.add_argument(
        "--og-out",
        type=Path,
        required=True,
        help="Output TSV for OG metrics.",
    )
    parser.add_argument(
        "--clade-out",
        type=Path,
        required=True,
        help="Output TSV for clade metrics.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, (os.cpu_count() or 1) - 1),
        help="Number of parallel worker processes (default: CPU count - 1).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
        help="Log progress every N groups (default: 25).",
    )
    return parser.parse_args()


def read_fasta_map(path: Path) -> Dict[str, str]:
    return {rec.id: str(rec.seq) for rec in SeqIO.parse(path, "fasta")}


def read_og_clade_map(path: Path) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, set]]:
    seq_to_og: Dict[str, str] = {}
    seq_to_clade: Dict[str, str] = {}
    og_to_clades: Dict[str, set] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        seq_id, og, clade = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not seq_id or not og:
            continue
        seq_to_og[seq_id] = og
        seq_to_clade[seq_id] = clade or "NA"
        if clade:
            og_to_clades.setdefault(og, set()).add(clade)
    return seq_to_og, seq_to_clade, og_to_clades


def load_og_members(og_json_path: Path) -> Dict[str, Dict[str, List[str]]]:
    data = json.loads(og_json_path.read_text())
    ogs = data.get("orthogroups", {})
    members: Dict[str, Dict[str, List[str]]] = {}
    for og, entry in ogs.items():
        char = list(entry.get("char_enz") or [])
        unchar = list(entry.get("unchar_enz") or [])
        members[og] = {"char": char, "unchar": unchar}
    return members


def species_prefix(seq_id: str) -> str:
    return seq_id[:4] if seq_id else ""


def compute_percent_identity(aligned_a: str, aligned_b: str) -> float:
    length = len(aligned_a)
    if length == 0:
        return 0.0
    matches = 0
    for a, b in zip(aligned_a, aligned_b):
        if a == b and a != "-" and b != "-":
            matches += 1
    return matches / length


def mean_pairwise_pid(
    records: Sequence[Tuple[str, str, bool]],
    aligner: Align.PairwiseAligner,
    skip_identical_char_unchar: bool = True,
) -> Tuple[Optional[float], int]:
    n = len(records)
    if n < 2:
        return None, 0
    total = 0.0
    count = 0
    for i in range(n):
        id1, seq1, is_char1 = records[i]
        for j in range(i + 1, n):
            id2, seq2, is_char2 = records[j]
            if skip_identical_char_unchar and (is_char1 != is_char2):
                if seq1 == seq2 and species_prefix(id1) == species_prefix(id2):
                    continue
            alignment = aligner.align(seq1, seq2)[0]
            pid = compute_percent_identity(alignment[0], alignment[1])
            total += pid
            count += 1
    if count == 0:
        return None, 0
    return total / count, count


def format_pid(value: Optional[float]) -> str:
    return "NA" if value is None else f"{value:.6f}"


def build_records(
    ids: Iterable[str],
    seq_map: Dict[str, str],
    is_char: bool,
) -> List[Tuple[str, str, bool]]:
    records = []
    for seq_id in ids:
        seq = seq_map.get(seq_id)
        if seq is None:
            continue
        records.append((seq_id, seq, is_char))
    return records


def write_tsv(path: Path, header: List[str], rows: List[List[str]]) -> None:
    lines = ["\t".join(header)]
    lines.extend("\t".join(row) for row in rows)
    path.write_text("\n".join(lines) + "\n")


_ALIGNER: Optional[Align.PairwiseAligner] = None


def _init_worker() -> None:
    global _ALIGNER
    aligner = Align.PairwiseAligner()
    try:
        aligner.mode = "fogsaa"
    except ValueError:
        print(
            "Warning: Biopython PairwiseAligner does not support 'fogsaa' in this version; "
            "falling back to global alignment.",
            file=sys.stderr,
            flush=True,
        )
        aligner.mode = "global"
    _ALIGNER = aligner


def _compute_group_stats(
    args: Tuple[str, List[Tuple[str, str, bool]], Optional[List[str]]]
) -> Tuple[str, List[str]]:
    group_id, records, og_list = args
    assert _ALIGNER is not None
    char_records = [rec for rec in records if rec[2]]

    mean_char, pairs_char = mean_pairwise_pid(char_records, _ALIGNER)
    mean_all, pairs_all = mean_pairwise_pid(records, _ALIGNER)

    row = [
        group_id,
        str(len(char_records)),
        str(len(records)),
        str(pairs_char),
        format_pid(mean_char),
        str(pairs_all),
        format_pid(mean_all),
    ]
    if og_list is not None:
        row.extend([str(len(og_list)), "|".join(og_list)])
    return group_id, row


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)

def _format_eta(start_time: float, completed: int, total: int) -> str:
    if completed <= 0:
        return "ETA: --:--:--"
    elapsed = time.time() - start_time
    rate = elapsed / completed
    remaining = max(0.0, (total - completed) * rate)
    hours = int(remaining // 3600)
    minutes = int((remaining % 3600) // 60)
    seconds = int(remaining % 60)
    return f"ETA: {hours:02d}:{minutes:02d}:{seconds:02d}"


def main() -> None:
    args = parse_args()

    seq_to_og, _, og_to_clades = read_og_clade_map(args.og_clade_map)
    og_members = load_og_members(args.og_json)

    char_seqs = read_fasta_map(args.char_fasta)
    unchar_seqs = read_fasta_map(args.unchar_fasta)

    og_rows: List[List[str]] = []
    og_records_by_og: Dict[str, List[Tuple[str, str, bool]]] = {}

    for og, members in sorted(og_members.items()):
        char_ids = members.get("char", [])
        unchar_ids = members.get("unchar", [])
        char_records = build_records(char_ids, char_seqs, True)
        unchar_records = build_records(unchar_ids, unchar_seqs, False)
        all_records = char_records + unchar_records

        og_records_by_og[og] = all_records
    og_items: List[Tuple[str, List[Tuple[str, str, bool]], Optional[List[str]]]] = []
    for og, records in og_records_by_og.items():
        og_items.append((og, records, None))

    _log(f"Computing OG stats with {args.threads} workers for {len(og_items)} OGs...")
    og_rows_map: Dict[str, List[str]] = {}
    og_start = time.time()
    with mp.Pool(processes=args.threads, initializer=_init_worker) as pool:
        for idx, (og, row) in enumerate(
            pool.imap_unordered(_compute_group_stats, og_items), start=1
        ):
            og_rows_map[og] = row
            if args.log_every and idx % args.log_every == 0:
                eta = _format_eta(og_start, idx, len(og_items))
                _log(f"OG progress: {idx}/{len(og_items)} ({eta})")
    _log(f"OG progress: {len(og_items)}/{len(og_items)} (ETA: 00:00:00)")

    for og in sorted(og_rows_map.keys()):
        og_rows.append(og_rows_map[og])

    og_header = [
        "og",
        "n_char",
        "n_total",
        "pair_count_char",
        "mean_pid_char",
        "pair_count_all",
        "mean_pid_all",
    ]
    write_tsv(args.og_out, og_header, og_rows)

    clade_records: Dict[str, Dict[str, Tuple[str, str, bool]]] = {}
    clade_ogs: Dict[str, set] = {}

    for og, records in og_records_by_og.items():
        clades = og_to_clades.get(og)
        if not clades:
            continue
        for clade in clades:
            clade_ogs.setdefault(clade, set()).add(og)
            bucket = clade_records.setdefault(clade, {})
            for seq_id, seq, is_char in records:
                bucket[seq_id] = (seq_id, seq, is_char)

    clade_items: List[Tuple[str, List[Tuple[str, str, bool]], Optional[List[str]]]] = []
    for clade in sorted(clade_records.keys()):
        records = list(clade_records[clade].values())
        ogs = sorted(clade_ogs.get(clade, set()))
        clade_items.append((clade, records, ogs))

    _log(f"Computing clade stats with {args.threads} workers for {len(clade_items)} clades...")
    clade_rows_map: Dict[str, List[str]] = {}
    clade_start = time.time()
    with mp.Pool(processes=args.threads, initializer=_init_worker) as pool:
        for idx, (clade, row) in enumerate(
            pool.imap_unordered(_compute_group_stats, clade_items), start=1
        ):
            clade_rows_map[clade] = row
            if args.log_every and idx % args.log_every == 0:
                eta = _format_eta(clade_start, idx, len(clade_items))
                _log(f"Clade progress: {idx}/{len(clade_items)} ({eta})")
    _log(f"Clade progress: {len(clade_items)}/{len(clade_items)} (ETA: 00:00:00)")

    clade_rows: List[List[str]] = []
    for clade in sorted(clade_rows_map.keys()):
        clade_rows.append(clade_rows_map[clade])

    clade_header = [
        "clade",
        "n_char",
        "n_total",
        "pair_count_char",
        "mean_pid_char",
        "pair_count_all",
        "mean_pid_all",
        "og_count",
        "ogs",
    ]
    write_tsv(args.clade_out, clade_header, clade_rows)


if __name__ == "__main__":
    main()
