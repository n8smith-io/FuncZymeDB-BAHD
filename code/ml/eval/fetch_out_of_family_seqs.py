#!/usr/bin/env python3
"""
fetch_out_of_family_seqs.py

Assemble an out-of-family (OOF) evaluation panel for FuncPred-AI from UniProt,
plus a composition-matched shuffled null.

FuncPred-AI is trained and tested only on BAHDs, so its behavior on non-BAHD
input is unmeasured: reviewers asked whether confident but spurious predictions
are returned (MOLECULAR-PLANT-D-26-00732, R2/R3 comment 11; revision plan 6.2).
Answering that needs sequences that are definitely not BAHDs, graded by how
close they are to the family, because "related acyltransferase" and "unrelated
protein" are different questions:

  catlike       CAT-like fold relatives -- the hardest case. BAHDs adopt the
                chloramphenicol acetyltransferase fold, so these share
                architecture without being BAHDs.
  acyltransfer  Other acyltransferase families that perform comparable
                chemistry (SCPL, GNAT, LPLAT) but are unrelated in sequence.
  unrelated     Proteins with no acyltransferase activity at all -- the floor
                for what a confident prediction should look like.
  shuffled      Residue-shuffled BAHDs. Amino-acid composition is preserved and
                all sequence order is destroyed, isolating whether scores are
                driven by composition alone.

Selection is deliberately conservative: reviewed (SwissProt) entries only, a
length window matching the BAHD range, and an explicit UniProt-side exclusion of
anything cross-referenced to PF02458. That exclusion is by annotation only --
run verify_out_of_family.py afterwards to confirm by HMM that nothing in the
panel hits PF02458.

The panel is data, not code: --panel takes a TSV so families can be added or
swapped without touching this script.

Usage:
    python code/ml/eval/fetch_out_of_family_seqs.py \
      --output_fasta data/ml/eval/out_of_family_panel.fa \
      --provenance_tsv data/ml/eval/out_of_family_panel.provenance.tsv \
      --shuffle_source data/database/BAHDv8.pfam.fa \
      --person NS
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter, Retry

API_URL = "https://rest.uniprot.org/uniprotkb/search"

# BAHD family HMM. Anything cross-referenced to it is excluded by definition.
BAHD_PFAM = "PF02458"

# Default panel. Columns match the --panel TSV schema: tier, pfam, label.
DEFAULT_PANEL: Tuple[Tuple[str, str, str], ...] = (
    ("catlike", "PF00302", "Chloramphenicol acetyltransferase (CAT-like fold)"),
    ("acyltransfer", "PF00450", "Serine carboxypeptidase-like (SCPL)"),
    ("acyltransfer", "PF00583", "GNAT acetyltransferase (Acetyltransf_1)"),
    ("acyltransfer", "PF13508", "GNAT acetyltransferase (Acetyltransf_7)"),
    ("acyltransfer", "PF01553", "Lysophospholipid acyltransferase (LPLAT)"),
    ("unrelated", "PF00069", "Protein kinase domain"),
    ("unrelated", "PF00042", "Globin"),
)

PANEL_FIELDS = ("tier", "pfam", "label")
PROVENANCE_FIELDS = (
    "seq_id",
    "tier",
    "pfam",
    "pfam_label",
    "accession",
    "entry_name",
    "organism",
    "length",
    "source",
)


@dataclass
class PanelEntry:
    tier: str
    pfam: str
    label: str


def build_session(retries: int, backoff: float) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def load_panel(panel_path: Optional[str]) -> List[PanelEntry]:
    if not panel_path:
        return [PanelEntry(*row) for row in DEFAULT_PANEL]
    entries: List[PanelEntry] = []
    with open(panel_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = [f for f in PANEL_FIELDS if f not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"Error: --panel {panel_path} is missing column(s): {', '.join(missing)}")
        for row in reader:
            tier = (row.get("tier") or "").strip()
            pfam = (row.get("pfam") or "").strip().upper()
            if not tier or not pfam:
                continue
            if pfam == BAHD_PFAM:
                sys.exit(f"Error: --panel lists {BAHD_PFAM}, which is the BAHD family itself.")
            entries.append(PanelEntry(tier, pfam, (row.get("label") or pfam).strip()))
    if not entries:
        sys.exit(f"Error: no usable rows in --panel {panel_path}.")
    return entries


def parse_fasta(text: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    chunks: List[str] = []
    for line in text.splitlines():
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


def parse_uniprot_header(header: str) -> Dict[str, str]:
    """Pull accession, entry name and organism out of a UniProt FASTA header."""
    fields = {"accession": "", "entry_name": "", "organism": ""}
    parts = header.split("|")
    if len(parts) >= 3:
        fields["accession"] = parts[1]
        fields["entry_name"] = parts[2].split()[0]
    match = re.search(r"OS=(.*?)(?:\s+[A-Z]{2}=|$)", header)
    if match:
        fields["organism"] = match.group(1).strip()
    return fields


def fetch_family(session: requests.Session,
                 entry: PanelEntry,
                 per_family: int,
                 min_len: int,
                 max_len: int,
                 timeout: int) -> List[Tuple[str, str]]:
    """Fetch reviewed sequences for one Pfam family, excluding any BAHD overlap."""
    query = (
        f"(xref:pfam-{entry.pfam}) AND (reviewed:true) "
        f"AND (length:[{min_len} TO {max_len}]) "
        f"NOT (xref:pfam-{BAHD_PFAM})"
    )
    params = {"query": query, "format": "fasta", "size": min(per_family, 500)}
    try:
        response = session.get(API_URL, params=params, timeout=timeout)
    except requests.RequestException as exc:
        print(f"Warning: UniProt request for {entry.pfam} failed: {exc}")
        return []
    if response.status_code != 200:
        print(f"Warning: UniProt returned {response.status_code} for {entry.pfam}; skipping.")
        return []
    return parse_fasta(response.text)


def shuffled_controls(source_fasta: str, count: int, seed: int) -> List[Tuple[str, str]]:
    """Residue-shuffle real BAHDs, preserving each sequence's composition."""
    records = parse_fasta(Path(source_fasta).read_text())
    if not records:
        print(f"Warning: no sequences in {source_fasta}; skipping shuffled controls.")
        return []
    rng = random.Random(seed)
    chosen = records if count >= len(records) else rng.sample(records, count)
    shuffled: List[Tuple[str, str]] = []
    for header, sequence in chosen:
        residues = list(re.sub(r"\s+", "", sequence).upper())
        if not residues:
            continue
        rng.shuffle(residues)
        source_id = header.split()[0]
        shuffled.append((source_id, "".join(residues)))
    return shuffled


def write_fasta(path: Path, records: Iterable[Tuple[str, str]], wrap: int = 60) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(path, "w") as out:
        for seq_id, sequence in records:
            out.write(f">{seq_id}\n")
            for i in range(0, len(sequence), wrap):
                out.write(sequence[i:i + wrap] + "\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble an out-of-family evaluation panel for FuncPred-AI from UniProt."
    )
    parser.add_argument("--output_fasta", required=True, help="Panel FASTA to write.")
    parser.add_argument("--provenance_tsv", required=True,
                        help="Per-sequence provenance table (tier, Pfam, accession, organism).")
    parser.add_argument("--panel", default=None,
                        help="TSV with columns tier/pfam/label. Default: built-in panel.")
    parser.add_argument("--shuffle_source", default="data/database/BAHDv8.pfam.fa",
                        help="In-family FASTA to draw composition-matched shuffled controls from.")
    parser.add_argument("--n_shuffled", type=int, default=100,
                        help="Number of shuffled controls (0 disables). Default: 100.")
    parser.add_argument("--per_family", type=int, default=100,
                        help="Maximum sequences per Pfam family. Default: 100.")
    parser.add_argument("--min_len", type=int, default=200,
                        help="Minimum sequence length; keeps the panel in the BAHD size range.")
    parser.add_argument("--max_len", type=int, default=700, help="Maximum sequence length.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for shuffled controls.")
    parser.add_argument("--request_timeout", type=int, default=60, help="Per-request timeout (s).")
    parser.add_argument("--request_delay", type=float, default=0.5,
                        help="Delay between UniProt requests (s).")
    parser.add_argument("--retries", type=int, default=3, help="HTTP retry attempts.")
    parser.add_argument("--backoff", type=float, default=0.5, help="HTTP retry backoff factor.")
    parser.add_argument("--person", required=True, help="Initials or name for provenance.")
    args = parser.parse_args()

    panel = load_panel(args.panel)
    session = build_session(args.retries, args.backoff)

    records: List[Tuple[str, str]] = []
    provenance: List[Dict[str, str]] = []
    seen_sequences: Dict[str, str] = {}

    for entry in panel:
        fetched = fetch_family(session, entry, args.per_family,
                               args.min_len, args.max_len, args.request_timeout)
        kept = 0
        for header, sequence in fetched:
            sequence = re.sub(r"\s+", "", sequence).upper()
            if not sequence:
                continue
            if sequence in seen_sequences:
                continue
            fields = parse_uniprot_header(header)
            accession = fields["accession"] or f"seq{len(records)}"
            seq_id = f"OOF-{entry.tier}-{entry.pfam}-{accession}"
            seen_sequences[sequence] = seq_id
            records.append((seq_id, sequence))
            provenance.append({
                "seq_id": seq_id,
                "tier": entry.tier,
                "pfam": entry.pfam,
                "pfam_label": entry.label,
                "accession": accession,
                "entry_name": fields["entry_name"],
                "organism": fields["organism"],
                "length": str(len(sequence)),
                "source": "uniprot_reviewed",
            })
            kept += 1
        print(f"{entry.tier}/{entry.pfam} ({entry.label}): {kept} sequences")
        time.sleep(args.request_delay)

    if args.n_shuffled > 0:
        for source_id, sequence in shuffled_controls(args.shuffle_source, args.n_shuffled, args.seed):
            if sequence in seen_sequences:
                continue
            seq_id = f"SHUF-{source_id}"
            seen_sequences[sequence] = seq_id
            records.append((seq_id, sequence))
            provenance.append({
                "seq_id": seq_id,
                "tier": "shuffled",
                "pfam": "NA",
                "pfam_label": "Residue-shuffled BAHD (composition-matched null)",
                "accession": "NA",
                "entry_name": source_id,
                "organism": "NA",
                "length": str(len(sequence)),
                "source": f"shuffled:{args.shuffle_source}",
            })
        print(f"shuffled: {sum(1 for r in provenance if r['tier'] == 'shuffled')} sequences")

    if not records:
        sys.exit("Error: no sequences retrieved; nothing written.")

    written = write_fasta(Path(args.output_fasta), records)
    provenance_path = Path(args.provenance_tsv)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    with open(provenance_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROVENANCE_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(provenance)

    tiers: Dict[str, int] = {}
    for row in provenance:
        tiers[row["tier"]] = tiers.get(row["tier"], 0) + 1
    print(f"\nWrote {written} sequences to {args.output_fasta}")
    print(f"Wrote provenance for {len(provenance)} sequences to {args.provenance_tsv}")
    print("Panel composition: " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())))
    print(f"Assembled by {args.person}. Confirm with verify_out_of_family.py before scoring.")


if __name__ == "__main__":
    main()
