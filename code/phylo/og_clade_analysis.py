#!/usr/bin/env python3
"""
og_clade_analysis.py

Compute mean pairwise % identity within orthologous groups (OGs) and clades
using the OG-to-clade sequence map plus OG membership and sequence FASTAs.

Identity comes from `code/ml/similarity.py` -- the single pinned definition for
the project (plan 0.6). This script previously aligned every pair with a
Biopython `PairwiseAligner` and divided matches by total alignment columns,
gaps included. That was a third definition of percent identity alongside BLAST
`pident` and MMseqs2 `fident`, and it was the one surfaced to users in
FuncPred-OG's `Mean_Percent_Identity` column, so the number the tool displayed
was not comparable to any other identity in the paper.

**This statistic relaxes the coverage floor to 0 by default** (`--coverage`).
The project pins `-c 0.8` because a short local match at high identity can
otherwise masquerade as a close homolog, but that floor is there to protect the
five load-bearing identity numbers -- the clustering threshold, the wet-lab
identity ceiling, the held-out-vs-training distribution, the identity/agreement
curve and the sequence NN baseline. None of them come through this path.
`mean_percent_identity` is a descriptive per-group summary, and for a summary an
absent pair is more damaging than a short alignment: at `-c 0.8` a divergent
orthogroup loses most of its pairs and its mean is computed over the
best-aligning minority, which biases it upward exactly where it should read low.
Reviewers did not raise this field.

`-c 0` still does not guarantee a value for every pair -- it drops the coverage
*threshold*, but a pair must still survive the prefilter and the E-value cutoff.
So every row carries `possible_pairs_*` beside `pair_count_*` and the residual
omission stays visible; the coverage actually used is written to
`--provenance-out`.

Searching is done **per group**, not once globally. A single all-vs-all over all
9,234 sequences computes 42.6M pairs to use the 0.95M that lie within an
orthogroup -- 45x the work, and roughly 7 GB of resident dictionary. Orthogroups
partition the sequences, so per-group searches cost the sum of C(n_g, 2) instead
and peak memory is set by the largest single group. Both are still far cheaper
than the O(n^2) Biopython alignment pool this replaced.

Usage:
python code/phylo/og_clade_analysis.py \
  --og-clade-map data/phylo/iTOL_tree_annotation/BAHDv8_og_clade_map.tsv \
  --og-json data/orthology/BAHDv8_OG.json \
  --char-fasta data/database/BAHDv8.pfam.fa \
  --unchar-fasta data/orthology/unchar_BAHD.fa \
  --og-out data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
  --clade-out data/phylo/iTOL_tree_annotation/BAHDv8_clade_pid.tsv \
  --provenance-out data/phylo/iTOL_tree_annotation/BAHDv8_pid_provenance.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import similarity  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute mean pairwise percent identity by OG and by clade using the "
            "project's pinned MMseqs2 identity definition."
        )
    )
    parser.add_argument(
        "--og-clade-map",
        type=Path,
        default=None,
        help=(
            "TSV with sequence_id<TAB>OG<TAB>clade label. Optional: the clade "
            "table is derived from the phylogeny and lags a database rebuild, "
            "so omitting it emits the OG table alone rather than blocking it."
        ),
    )
    parser.add_argument(
        "--og-json",
        type=Path,
        required=True,
        help="Orthogroup JSON (e.g., data/orthology/BAHDv8_OG.json).",
    )
    parser.add_argument(
        "--char-fasta",
        type=Path,
        required=True,
        help="FASTA of characterized sequences (e.g., data/database/BAHDv8.pfam.fa).",
    )
    parser.add_argument(
        "--unchar-fasta",
        type=Path,
        required=True,
        help="FASTA of uncharacterized sequences (e.g., data/orthology/unchar_BAHD.fa).",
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
        default=None,
        help="Output TSV for clade metrics. Requires --og-clade-map.",
    )
    parser.add_argument(
        "--coverage",
        type=float,
        default=0.0,
        help=(
            "MMseqs2 coverage floor (-c) for this statistic. Default 0.0: a "
            "descriptive per-group mean wants a value for as many pairs as "
            "possible, and an absent pair damages the summary more than a short "
            "local alignment does. Pass 0.8 to use the project's pinned floor. "
            "Whatever is used is recorded in --provenance-out."
        ),
    )
    parser.add_argument(
        "--provenance-out",
        type=Path,
        default=None,
        help=(
            "Optional JSON path recording the resolved MMseqs2 binary, version "
            "and identity parameters. Percent identity is load-bearing in five "
            "places; write this whenever the outputs feed a reported figure."
        ),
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


PairKey = Tuple[str, str]


def symmetric_identities(
    identities: Dict[PairKey, float]
) -> Dict[PairKey, float]:
    """Collapse the directed hit table into unordered pairs.

    MMseqs2 may report (a,b), (b,a), or only one of them, and the two directions
    can differ slightly. The maximum is taken, matching
    `similarity.max_identity_to_set`, so a pair's identity does not depend on
    which sequence happened to be the query.
    """
    pairs: Dict[PairKey, float] = {}
    for (query, target), value in identities.items():
        if query == target:
            continue
        key = (query, target) if query < target else (target, query)
        if value > pairs.get(key, -1.0):
            pairs[key] = value
    return pairs


def mean_pairwise_pid(
    records: Sequence[Tuple[str, str, bool]],
    pairs: Dict[PairKey, float],
    skip_identical_char_unchar: bool = True,
) -> Tuple[Optional[float], int, int]:
    """Mean identity over the measurable pairs in one group.

    Returns (mean, n_measured, n_possible). A pair absent from ``pairs`` fell
    below the pinned coverage floor and is excluded rather than scored as zero
    -- treating it as zero would invent a measurement the aligner declined to
    make, and would drag every large divergent group's mean toward nothing.
    Reporting both counts is what keeps the exclusion visible.
    """
    n = len(records)
    if n < 2:
        return None, 0, 0

    total = 0.0
    measured = 0
    possible = 0
    for (id1, seq1, is_char1), (id2, seq2, is_char2) in combinations(records, 2):
        # The same protein can appear in both the characterized and reference
        # sets; comparing it with itself would be a guaranteed 100% that says
        # nothing about the group.
        if skip_identical_char_unchar and (is_char1 != is_char2):
            if seq1 == seq2 and species_prefix(id1) == species_prefix(id2):
                continue
        possible += 1
        key = (id1, id2) if id1 < id2 else (id2, id1)
        value = pairs.get(key)
        if value is not None:
            total += value
            measured += 1

    if measured == 0:
        return None, 0, possible
    return total / measured, measured, possible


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


def group_pairs(
    records: Sequence[Tuple[str, str, bool]], coverage: float
) -> Dict[PairKey, float]:
    """Measured identities among one group's members.

    Scoped to the group because that is all any group statistic needs, and
    because a global all-vs-all over this dataset spends 45x the work on pairs
    that no output row reads.
    """
    sequences = {seq_id: seq for seq_id, seq, _ in records}
    if len(sequences) < 2:
        return {}
    identities = similarity.pairwise_identity(
        sequences,
        sequences,
        max_seqs=len(sequences),
        coverage=coverage,
    )
    return symmetric_identities(identities)


def _compute_group_stats(
    group_id: str,
    records: List[Tuple[str, str, bool]],
    pairs: Dict[PairKey, float],
    og_list: Optional[List[str]] = None,
) -> List[str]:
    char_records = [rec for rec in records if rec[2]]

    mean_char, measured_char, possible_char = mean_pairwise_pid(char_records, pairs)
    mean_all, measured_all, possible_all = mean_pairwise_pid(records, pairs)

    row = [
        group_id,
        str(len(char_records)),
        str(len(records)),
        str(measured_char),
        str(possible_char),
        format_pid(mean_char),
        str(measured_all),
        str(possible_all),
        format_pid(mean_all),
    ]
    if og_list is not None:
        row.extend([str(len(og_list)), "|".join(og_list)])
    return row


def write_provenance(
    args: argparse.Namespace,
    all_sequences: Dict[str, str],
) -> None:
    if not args.provenance_out:
        return
    provenance = {
        "analysis": "og_clade_pairwise_identity",
        "identity": similarity.provenance(),
        # The pinned floor is 0.8; this statistic deliberately relaxes it, so
        # the value used is recorded rather than inferred from PID_PARAMS.
        "coverage_override": args.coverage,
        "pinned_coverage": similarity.PID_PARAMS["coverage"],
        "search_scope": "per_group",
        "n_sequences": len(all_sequences),
        "inputs": {
            "og_json": str(args.og_json),
            "og_clade_map": str(args.og_clade_map) if args.og_clade_map else None,
            "char_fasta": str(args.char_fasta),
            "unchar_fasta": str(args.unchar_fasta),
        },
    }
    args.provenance_out.parent.mkdir(parents=True, exist_ok=True)
    args.provenance_out.write_text(json.dumps(provenance, indent=1) + "\n")
    _log(f"Wrote identity provenance to {args.provenance_out}")


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)

def main() -> None:
    args = parse_args()

    if args.clade_out and not args.og_clade_map:
        sys.exit("--clade-out requires --og-clade-map.")

    og_to_clades: Dict[str, set] = {}
    if args.og_clade_map:
        _, _, og_to_clades = read_og_clade_map(args.og_clade_map)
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
    all_sequences: Dict[str, str] = {}
    for records in og_records_by_og.values():
        for seq_id, seq, _ in records:
            all_sequences[seq_id] = seq

    _log(
        f"Computing OG stats for {len(og_records_by_og)} OGs over "
        f"{len(all_sequences)} sequences (MMseqs2, -c {args.coverage})..."
    )
    search_start = time.time()
    total_measured = 0
    for idx, og in enumerate(sorted(og_records_by_og), start=1):
        records = og_records_by_og[og]
        pairs = group_pairs(records, args.coverage)
        total_measured += len(pairs)
        og_rows.append(_compute_group_stats(og, records, pairs))
        if idx % 50 == 0:
            _log(f"  {idx}/{len(og_records_by_og)} OGs "
                 f"({time.time() - search_start:.0f}s elapsed)")
    _log(f"Measured {total_measured} within-OG pairs in "
         f"{time.time() - search_start:.1f}s")

    og_header = [
        "og",
        "n_char",
        "n_total",
        "pair_count_char",
        "possible_pairs_char",
        "mean_pid_char",
        "pair_count_all",
        "possible_pairs_all",
        "mean_pid_all",
    ]
    write_tsv(args.og_out, og_header, og_rows)

    clade_records: Dict[str, Dict[str, Tuple[str, str, bool]]] = {}
    clade_ogs: Dict[str, set] = {}

    if not args.clade_out:
        _log("No --clade-out given; skipping clade table.")
        write_provenance(args, all_sequences)
        return

    for og, records in og_records_by_og.items():
        clades = og_to_clades.get(og)
        if not clades:
            continue
        for clade in clades:
            clade_ogs.setdefault(clade, set()).add(og)
            bucket = clade_records.setdefault(clade, {})
            for seq_id, seq, is_char in records:
                bucket[seq_id] = (seq_id, seq, is_char)

    _log(f"Computing clade stats for {len(clade_records)} clades...")
    clade_rows: List[List[str]] = []
    for clade in sorted(clade_records):
        records = list(clade_records[clade].values())
        clade_rows.append(
            _compute_group_stats(
                clade,
                records,
                group_pairs(records, args.coverage),
                sorted(clade_ogs.get(clade, set())),
            )
        )

    clade_header = [
        "clade",
        "n_char",
        "n_total",
        "pair_count_char",
        "possible_pairs_char",
        "mean_pid_char",
        "pair_count_all",
        "possible_pairs_all",
        "mean_pid_all",
        "og_count",
        "ogs",
    ]
    write_tsv(args.clade_out, clade_header, clade_rows)

    write_provenance(args, all_sequences)


if __name__ == "__main__":
    main()
