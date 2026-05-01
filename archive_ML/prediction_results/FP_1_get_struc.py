#!/usr/bin/env python3
"""
FP_1_get_struc.py

Workflow to:
  1. Read sequences from a FASTA file.
  2. For each fasta_id:
     a. Query UniProt (by accession or exact‐sequence search) following your set of rules.
     b. Apply any post‐processing rules to select the “best” UniProt entry.
     c. Fetch available PDB IDs (and/or AlphaFold models) for that UniProt entry.
     d. Download each structure into a folder named for the original fasta_id.

Usage:
    python ML/prediction_results/FP_1_get_struc.py \
      --fasta ML/prediction_results/Slyc_BAHD.fasta \
      --out_dir ML/prediction_results/Slyc_structures/ \
      --person NS \
      --prediction_log ML/prediction_results/Slyc_BAHD_don_pred.log \
      [--rules rules.yaml] \
      [--email you@domain.com]
"""

import os
import argparse
from Bio import SeqIO
import requests
from urllib import request as urlrequest, error as urlerror
import json
from datetime import datetime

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
        help="(Optional) Path to a YAML/JSON file defining FASTA header parsing."
    )
    parser.add_argument(
        "-e", "--email", default=None,
        help="(Optional) Email address for API identification."
    )
    parser.add_argument(
        "-p", "--person", required=True,
        help="Initials or name of the person running the script."
    )
    parser.add_argument(
        "--prediction_log", default=None,
        help="Path to write a prediction log (one line per entry). Defaults to 'prediction.log' in the current working directory."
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

def search_uniprot(query_str, email=None, size=5, fields=None):
    """
    Search UniProtKB with a query string.
    Returns a list of result entries (JSON).
    """
    url = f"{API_BASE}/uniprotkb/search"
    headers = {"Accept": "application/json"}
    if email:
        headers["User-Agent"] = email
    params = {"query": query_str, "size": size}
    if fields:
        params["fields"] = fields
    resp = requests.get(url, headers=headers, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])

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

    # Determine prediction log file
    if args.prediction_log:
        pred_log = args.prediction_log
    else:
        pred_log = os.path.join(os.getcwd(), "prediction.log")
    # Write header if new file
    # (Removed per instructions)

    # Track successes and failures
    successes = []
    failures = []

    for fasta_id, seq in seqs.items():
        print(f"→ Processing {fasta_id}")
        # parse fasta_id into UniProt query ID
        search_id = parse_fasta_id(fasta_id, args.rules)
        print(f"   using search ID: {search_id}")

        # Create per-sequence directories
        subfolder = os.path.join(args.out_dir, fasta_id)
        ensure_dir(subfolder)
        struct_folder = os.path.join(subfolder, "structure_file")
        ensure_dir(struct_folder)

        # 1) Use UniProt search endpoint to find entries for search_id
        up_candidates = []
        results = search_uniprot(search_id, args.email, size=5, fields="accession")
        if not results:
            print(f"  [INFO] No UniProt matches for {fasta_id} (query='{search_id}')")
            continue
        if len(results) != 1:
            print(f"  [WARN] expected 1 UniProt match for {fasta_id}, but got {len(results)}; skipping")
            continue
        acc = results[0].get("primaryAccession") or results[0].get("uniProtkbId")
        try:
            entry = query_uniprot_by_id(acc, args.email)
            up_candidates.append(entry)
        except Exception as e:
            print(f"  [WARN] failed to fetch UniProt entry for {acc}: {e}")
            continue

        if not up_candidates:
            print(f"  [INFO] No UniProt matches for {fasta_id}")
            continue

        # confirmed UniProt accession
        confirmed_uniprot = up_candidates[0].get("primaryAccession")
        structure_files = []
        failed_downloads = []

        if confirmed_uniprot:
            # Download PDB files
            pdb_ids = get_pdb_ids_from_uniprot(confirmed_uniprot)
            for pdb_id in pdb_ids:
                pdb_url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
                out_path = os.path.join(struct_folder, f"{pdb_id}.pdb")
                try:
                    with urlrequest.urlopen(pdb_url, timeout=10) as resp_pdb:
                        data = resp_pdb.read()
                    with open(out_path, "wb") as fh:
                        fh.write(data)
                    structure_files.append(out_path)
                except urlerror.HTTPError:
                    failed_downloads.append({
                        "fasta_id": fasta_id,
                        "method": "DownloadPDB",
                        "error": f"Could not fetch {pdb_id}.pdb"
                    })

            # Attempt to download AlphaFold model
            try:
                af_api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{confirmed_uniprot}"
                print(f"[DEBUG] Querying AlphaFold API: {af_api_url}")
                with urlrequest.urlopen(af_api_url, timeout=10) as resp_json:
                    af_json = json.loads(resp_json.read().decode())
                if isinstance(af_json, list) and af_json:
                    entry = af_json[0]
                    pdb_url = entry.get("pdbUrl")
                    if pdb_url:
                        print(f"[DEBUG] Downloading PDB from: {pdb_url}")
                        with urlrequest.urlopen(pdb_url, timeout=10) as resp_pdb:
                            pdb_data = resp_pdb.read()
                        pdb_filename = os.path.basename(pdb_url)
                        af_path = os.path.join(struct_folder, pdb_filename)
                        with open(af_path, "wb") as fh2:
                            fh2.write(pdb_data)
                        structure_files.append(af_path)
                    else:
                        print(f"[DEBUG]   → No 'pdbUrl' found in API response for {confirmed_uniprot}")
                else:
                    print(f"[DEBUG]   → Empty or invalid API response for {confirmed_uniprot}: {af_json}")
            except urlerror.HTTPError as e:
                print(f"[DEBUG]   → HTTPError when querying AF API for {confirmed_uniprot}: {e.code} {e.reason}")
        else:
            failed_downloads.append({
                "fasta_id": fasta_id,
                "method": "No_confirmed_UniProt",
                "error": "No matching UniProt ID found"
            })

    print("Done.")

    db = {}
    db.setdefault('log', {})['FP_1_get_structures'] = {
        'time': datetime.utcnow().isoformat(),
        'person': args.person,
        'args': {
            'fasta': args.fasta,
            'out_dir': args.out_dir,
            'rules': args.rules,
            'email': args.email
        },
        'successes': successes,
        'failures': failures
    }
    try:
        with open(pred_log, 'w') as jf:
            json.dump(db, jf, indent=2)
    except Exception as e:
        print(f"Warning: failed to write process metadata: {e}")
    else:
        print(f"[INFO] Updated prediction log → {pred_log}")

if __name__ == "__main__":
    main()
