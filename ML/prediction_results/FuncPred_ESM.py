#!/usr/bin/env python3
"""
FuncPred_ESM.py

Workflow to:
  1. Read sequences from a FASTA file.
  2. For each fasta_id:
     a. Query UniProt (by accession or exact‐sequence search) following your set of rules.
     b. Apply any post‐processing rules to select the “best” UniProt entry.
     c. Fetch available PDB IDs (and/or AlphaFold models) for that UniProt entry.
     d. Download each structure into a folder named for the original fasta_id.

Usage:
    python FuncPred_ESM.py \
      --fasta input_sequences.fasta \
      --out_dir structures/ \
      [--rules rules.yaml] \
      [--email you@domain.com]
"""

import os
import argparse
from Bio import SeqIO
import requests
from urllib import request as urlrequest, error as urlerror

# -----------------------------------------------------------------------------
# Constants & defaults
# -----------------------------------------------------------------------------
API_BASE = "https://rest.uniprot.org"
PDB_DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
NA = "NA"

# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Fetch and save structures for each sequence in a FASTA file."
    )
    parser.add_argument(
        "-f", "--fasta", required=True,
        help="Input FASTA file (headers = fasta_id)."
    )
    parser.add_argument(
        "-o", "--out_dir", required=True,
        help="Base output directory for per-fasta_id subfolders."
    )
    parser.add_argument(
        "-r", "--rules", default=None,
        help="(Optional) Path to a YAML/JSON file defining selection rules."
    )
    parser.add_argument(
        "-e", "--email", default=None,
        help="(Optional) Email address for API identification."
    )
    return parser.parse_args()

# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------
def load_fasta(fasta_path):
    """Return a dict fasta_id -> sequence."""
    return {rec.id: str(rec.seq) for rec in SeqIO.parse(fasta_path, "fasta")}

def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)

def parse_fasta_id(fasta_id, rules_path=None):
    """
    Parse the raw fasta_id into a searchable UniProt identifier.
    Default: if an underscore is present, split on first underscore.
    """
    if rules_path:
        # TODO: load custom parsing rules from rules_path
        pass
    # Default behavior: split on first underscore
    if "_" in fasta_id:
        return fasta_id.split("_", 1)[1]
    return fasta_id

# -----------------------------------------------------------------------------
# UniProt querying and rule application
# -----------------------------------------------------------------------------
def query_uniprot_by_id(up_acc, email=None):
    """Fetch UniProt entry JSON by accession."""
    headers = {"Accept": "application/json"}
    if email:
        headers["User-Agent"] = email
    resp = requests.get(f"{API_BASE}/uniprotkb/{up_acc}", headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()

def search_uniprot_by_sequence(seq, email=None):
    """
    (Placeholder) search for exact-sequence matches in UniProt.
    Return list of accessions.
    """
    # TODO: implement via UniProt sequence-search endpoint
    return []

def apply_selection_rules(entries, rules_path=None):
    """
    Given a list of UniProt JSON entries, apply your custom rules
    (e.g. prefer reviewed over unreviewed, length thresholds, etc.)
    """
    # TODO: load & apply rules from rules_path
    return entries

# -----------------------------------------------------------------------------
# Structure fetching
# -----------------------------------------------------------------------------
def get_pdb_ids_from_uniprot(up_acc):
    """Return list of PDB IDs for a UniProt accession (fields=xref_pdb)."""
    url = (
        f"{API_BASE}/uniprotkb/search?"
        f"query=accession:{up_acc}&fields=xref_pdb&format=tsv"
    )
    try:
        with urlrequest.urlopen(url, timeout=10) as resp:
            text = resp.read().decode()
    except Exception:
        return []
    lines = text.strip().splitlines()
    if len(lines) < 2:
        return []
    parts = lines[1].split("\t")
    return [p.strip() for p in parts[1].split(";") if p.strip()]

def download_pdb(pdb_id, dest_dir):
    """Download a single PDB file into dest_dir."""
    url = PDB_DOWNLOAD_URL.format(pdb_id=pdb_id)
    out_path = os.path.join(dest_dir, f"{pdb_id}.pdb")
    try:
        with urlrequest.urlopen(url, timeout=10) as resp:
            data = resp.read()
        with open(out_path, "wb") as fh:
            fh.write(data)
    except urlerror.HTTPError as e:
        print(f"[WARN] Could not fetch {pdb_id}: {e}")

# -----------------------------------------------------------------------------
# Main workflow
# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    seqs = load_fasta(args.fasta)

    for fasta_id, seq in seqs.items():
        print(f"→ Processing {fasta_id}")
        # parse fasta_id into UniProt query ID
        search_id = parse_fasta_id(fasta_id, args.rules)
        print(f"   using search ID: {search_id}")
        work_dir = os.path.join(args.out_dir, fasta_id)
        ensure_dir(work_dir)

        # 1) Attempt to treat search_id as a UniProt accession
        up_candidates = []
        try:
            entry = query_uniprot_by_id(search_id, args.email)
            up_candidates.append(entry)
        except Exception:
            # 2) Fallback: search by sequence
            accs = search_uniprot_by_sequence(seq, args.email)
            if len(accs) != 1:
                print(f"  [WARN] expected 1 UniProt match for sequence of {fasta_id}, but got {len(accs)}; skipping")
                continue
            for acc in accs:
                try:
                    up_candidates.append(query_uniprot_by_id(acc, args.email))
                except Exception:
                    continue

        if not up_candidates:
            print(f"  [INFO] No UniProt matches for {fasta_id}")
            continue

        # 3) Apply your custom selection rules
        selected = apply_selection_rules(up_candidates, args.rules)
        # if multiple remain, you could pick the first, or iterate them all
        for up_entry in selected:
            up_acc = up_entry.get("primaryAccession")
            pdb_ids = get_pdb_ids_from_uniprot(up_acc)
            if not pdb_ids:
                print(f"  [INFO] No PDB IDs for {up_acc}")
                continue
            # 4) Download each PDB
            for pdb_id in pdb_ids:
                download_pdb(pdb_id, work_dir)

    print("Done.")

if __name__ == "__main__":
    main()
