#!/usr/bin/env python3
"""Verify an out-of-family control panel against the BAHD profile.

Confirm by HMM that an out-of-family panel contains no BAHDs, and drop anything
that does.

fetch_out_of_family_seqs.py excludes PF02458 via UniProt cross-references, which
is an annotation lookup, not a search: an unannotated or newly deposited BAHD
would pass it. Since the whole claim of the analysis is that these inputs are
out-of-family, membership is settled here with the same test used to define the
family in the first place -- hmmsearch against PF02458 at the Pfam gathering
threshold, identical to the pipeline's Pfam stage.

Sequences hitting PF02458 are removed rather than reported, so the scored panel
cannot contain a BAHD. Near-misses (hits above the reporting threshold but below
GA) are listed separately: they are legitimate panel members, but they are the
most informative members, since they sit closest to the family boundary.

Usage:
    python code/ml/eval/verify_out_of_family.py \
      --input_fasta data/ml/eval/out_of_family_panel.fa \
      --provenance_tsv data/ml/eval/out_of_family_panel.provenance.tsv \
      --hmm data/prot_fam_membership/PF02458.20.hmm \
      --output_fasta data/ml/eval/out_of_family_panel.verified.fa \
      --report_tsv data/ml/eval/out_of_family_panel.verification.tsv
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPORT_FIELDS = ("seq_id", "tier", "pfam", "verdict", "best_evalue", "best_score")


def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip()
                chunks = []
            elif line.strip():
                chunks.append(line.strip())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def run_hmmsearch(hmm: str, fasta: Path, cut_ga: bool, cpu: int) -> Dict[str, Tuple[float, float]]:
    """Return {target_id: (evalue, score)} from an hmmsearch --tblout run."""
    if not shutil.which("hmmsearch"):
        sys.exit("Error: hmmsearch not found on PATH. Activate the fz environment.")
    with tempfile.NamedTemporaryFile(suffix=".tbl", delete=False) as tmp:
        tbl_path = Path(tmp.name)
    cmd = ["hmmsearch", "--tblout", str(tbl_path)]
    if cut_ga:
        cmd.append("--cut_ga")
    cmd += ["--cpu", str(cpu), hmm, str(fasta)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tbl_path.unlink(missing_ok=True)
        sys.exit(f"Error: hmmsearch failed ({result.returncode}): {result.stderr.strip()}")
    hits: Dict[str, Tuple[float, float]] = {}
    with open(tbl_path, "r") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 6:
                continue
            target = fields[0]
            try:
                evalue, score = float(fields[4]), float(fields[5])
            except ValueError:
                continue
            if target not in hits or score > hits[target][1]:
                hits[target] = (evalue, score)
    tbl_path.unlink(missing_ok=True)
    return hits


def load_tiers(provenance_tsv: Optional[str]) -> Dict[str, Dict[str, str]]:
    if not provenance_tsv or not Path(provenance_tsv).exists():
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    with open(provenance_tsv, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            seq_id = (row.get("seq_id") or "").strip()
            if seq_id:
                rows[seq_id] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drop any PF02458-hitting sequence from an out-of-family panel."
    )
    parser.add_argument("--input_fasta", required=True, help="Candidate panel FASTA.")
    parser.add_argument("--output_fasta", required=True, help="Verified panel FASTA to write.")
    parser.add_argument("--hmm", default=Path(__file__).resolve().parents[3] / "data/prot_fam_membership/PF02458.20.hmm",
                        help="PF02458 profile HMM.")
    parser.add_argument("--provenance_tsv", default=None,
                        help="Provenance TSV from fetch_out_of_family_seqs.py, for tier labels.")
    parser.add_argument("--report_tsv", default=None, help="Per-sequence verification report.")
    parser.add_argument("--filtered_provenance_tsv", default=None,
                        help="Provenance TSV rewritten to the verified sequences only.")
    parser.add_argument("--cpu", type=int, default=8, help="hmmsearch --cpu. Default: 8.")
    args = parser.parse_args()

    fasta_path = Path(args.input_fasta)
    if not fasta_path.exists():
        sys.exit(f"Error: {fasta_path} not found.")
    records = parse_fasta(fasta_path)
    if not records:
        sys.exit(f"Error: no sequences in {fasta_path}.")

    provenance = load_tiers(args.provenance_tsv)

    # GA-passing hits are BAHDs and must go. The unthresholded run is only used
    # to describe how close the survivors sit to the family boundary.
    ga_hits = run_hmmsearch(args.hmm, fasta_path, cut_ga=True, cpu=args.cpu)
    all_hits = run_hmmsearch(args.hmm, fasta_path, cut_ga=False, cpu=args.cpu)

    kept: List[Tuple[str, str]] = []
    report: List[Dict[str, str]] = []
    dropped: List[str] = []
    near_miss: List[str] = []

    for header, sequence in records:
        seq_id = header.split()[0]
        meta = provenance.get(seq_id, {})
        evalue, score = all_hits.get(seq_id, (float("nan"), float("nan")))
        if seq_id in ga_hits:
            verdict = "DROPPED_pf02458_hit"
            dropped.append(seq_id)
        elif seq_id in all_hits:
            verdict = "kept_near_miss"
            near_miss.append(seq_id)
            kept.append((header, sequence))
        else:
            verdict = "kept_no_hit"
            kept.append((header, sequence))
        report.append({
            "seq_id": seq_id,
            "tier": meta.get("tier", "NA"),
            "pfam": meta.get("pfam", "NA"),
            "verdict": verdict,
            "best_evalue": "NA" if evalue != evalue else f"{evalue:.3g}",
            "best_score": "NA" if score != score else f"{score:.1f}",
        })

    out_path = Path(args.output_fasta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out:
        for header, sequence in kept:
            out.write(f">{header}\n")
            for i in range(0, len(sequence), 60):
                out.write(sequence[i:i + 60] + "\n")

    if args.report_tsv:
        report_path = Path(args.report_tsv)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(report)
        print(f"Wrote verification report to {args.report_tsv}")

    if args.filtered_provenance_tsv and provenance:
        kept_ids = {header.split()[0] for header, _ in kept}
        rows = [provenance[i] for i in provenance if i in kept_ids]
        if rows:
            filtered_path = Path(args.filtered_provenance_tsv)
            filtered_path.parent.mkdir(parents=True, exist_ok=True)
            with open(filtered_path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            print(f"Wrote filtered provenance to {args.filtered_provenance_tsv}")

    print(f"\nVerified {len(records)} candidate sequences against PF02458:")
    print(f"  kept    : {len(kept)}")
    print(f"  dropped : {len(dropped)} (hit PF02458 at the gathering threshold)")
    if dropped:
        for seq_id in dropped[:10]:
            print(f"      - {seq_id}")
    print(f"  near-miss survivors: {len(near_miss)} (sub-GA hit; closest to the family boundary)")
    print(f"Wrote {len(kept)} verified sequences to {args.output_fasta}")


if __name__ == "__main__":
    main()
