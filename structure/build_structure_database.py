#!/usr/bin/env python3
"""
build_structure_database.py

Script for downloading structure files (PDB or AlphaFold) for each enzyme
in a given JSON database that has a `fasta_id`.  It creates a `structures/`
directory, then a subfolder per `fasta_id`, and writes downloaded .pdb files
inside.  Finally, it annotates each enzyme entry with a new "structure_files"
list and writes out a separate JSON.

Usage example:
    python structure/build_structure_database.py \
      --enz_db BAHDv5.pfam.og.json \
      --output_enz_db BAHDv5.pfam.og.structure.json \
      --fasta BAHDv5.fasta \
      --structures_dir structure/structures \
      --person NS
"""

import os
import json
import argparse
from datetime import datetime
from Bio import SeqIO
from urllib import request as urlrequest, error as urlerror

# Additional imports for ID mapping
import re
import time
import re
import time
import requests
from requests.adapters import HTTPAdapter, Retry

NA = "NA"

def load_enzyme_db(path):
    """Load enzyme JSON database from disk."""
    with open(path, 'r') as f:
        return json.load(f)

def ensure_dir(path):
    """Create directory if it does not exist."""
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


# Helper: Get PDB IDs from UniProt accession
def get_pdb_ids_from_uniprot(up_acc):
    """
    Returns a list of PDB IDs for a given UniProt accession using fields=xref_pdb.
    """
    url = (
        "https://rest.uniprot.org/uniprotkb/search?"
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
    if len(parts) < 2 or not parts[1].strip():
        return []
    return [p.strip() for p in parts[1].split(";") if p.strip()]

# Placeholder: BLAST search against UniProt for exact sequence match
def blast_search_uniprot(seq):
    """
    Placeholder: perform programmatic BLAST against UniProt
    to find a UniProt accession whose sequence is identical to `seq`.
    Returns a UniProt accession string on perfect match, else None.
    """
    # TODO: implement UniProt BLAST API call or EBI service.
    return None


# Setup for batch ID mapping
POLLING_INTERVAL = 3
API_URL = "https://rest.uniprot.org"
retries = Retry(total=5, backoff_factor=0.25, status_forcelist=[500, 502, 503, 504])
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=retries))

def check_response(response):
    try:
        response.raise_for_status()
    except requests.HTTPError:
        print(response.json())
        raise

def submit_id_mapping(from_db, to_db, ids):
    request = session.post(
        f"{API_URL}/idmapping/run",
        data={"from": from_db, "to": to_db, "ids": ",".join(ids)},
    )
    check_response(request)
    return request.json()["jobId"]

def get_next_link(headers):
    re_next_link = re.compile(r'<(.+)>; rel="next"')
    if "Link" in headers:
        match = re_next_link.match(headers["Link"])
        if match:
            return match.group(1)

def check_id_mapping_results_ready(job_id):
    while True:
        request = session.get(f"{API_URL}/idmapping/status/{job_id}")
        check_response(request)
        j = request.json()
        if "jobStatus" in j:
            if j["jobStatus"] in ("NEW", "RUNNING"):
                print(f"Retrying in {POLLING_INTERVAL}s")
                time.sleep(POLLING_INTERVAL)
            else:
                raise Exception(j["jobStatus"])
        else:
            return bool(j.get("results") or j.get("failedIds"))


def get_id_mapping_results_link(job_id):
    url = f"{API_URL}/idmapping/details/{job_id}"
    request = session.get(url)
    check_response(request)
    return request.json()["redirectURL"]


def main():
    parser = argparse.ArgumentParser(
        description="Build a directory of structure files (PDB/AlphaFold) for each enzyme."
    )
    parser.add_argument(
        "-e", "--enz_db", required=True,
        help="Path to input enzyme JSON database."
    )
    parser.add_argument(
        "-o", "--output_enz_db", required=True,
        help="Path to write updated enzyme JSON (with structure annotations)."
    )
    parser.add_argument(
        "-s", "--structures_dir", default="structures",
        help="Directory under which to create per-fasta_id subfolders."
    )
    parser.add_argument(
        "-f", "--fasta_file", required=True,
        help="Path to FASTA file containing all sequences (headers = fasta_id)."
    )
    parser.add_argument(
        "-p", "--person", required=True,
        help="Initials or name of the person running the script (for logging)."
    )
    args = parser.parse_args()

    # Load local FASTA sequences keyed by fasta_id
    local_seqs = {}
    for record in SeqIO.parse(args.fasta_file, "fasta"):
        local_seqs[record.id] = str(record.seq)

    # Load enzyme database
    enzyme_db = load_enzyme_db(args.enz_db)

    # Collect genbank IDs for batch mapping (entries with no UNIPROT_ID)
    genbank_to_fasta = {}
    for enz_id, enz_entry in enzyme_db.get("enzymes", {}).items():
        fasta_id = enz_entry.get("fasta_id", NA)
        if fasta_id == NA:
            continue
        up_id = enz_entry.get("sequence_ids", {}).get("UNIPROT_ID", NA)
        if not up_id or up_id == NA:
            gb = enz_entry.get("sequence_ids", {}).get("GENBANK_PROT", NA)
            if gb and gb != NA:
                genbank_to_fasta[gb] = fasta_id
    # Perform ID mapping if there are genbank IDs
    mapped_up = {}
    if genbank_to_fasta:
        # Submit mapping GenBank protein accessions -> UniProtKB
        job_id = submit_id_mapping("EMBL-GenBank-DDBJ_CDS", "UniProtKB", list(genbank_to_fasta.keys()))
        if check_id_mapping_results_ready(job_id):
            link = get_id_mapping_results_link(job_id)
            response = session.get(link)
            check_response(response)
            json_results = response.json()
            for entry in json_results.get("results", []):
                # "to" is a full JSON object; extract the UniProt accession
                mapped_up[entry["from"]] = entry["to"]["primaryAccession"]

    # Ensure top-level structures directory exists
    ensure_dir(args.structures_dir)

    # Keep track of failures
    failed_downloads = []

    # Iterate through each enzyme entry
    for enz_id, enz_entry in enzyme_db.get("enzymes", {}).items():
        fasta_id = enz_entry.get("fasta_id", NA)
        if fasta_id == NA or not fasta_id:
            continue

        # Create a subfolder named by this fasta_id
        subfolder = os.path.join(args.structures_dir, fasta_id)
        ensure_dir(subfolder)
        # Create a dedicated folder for structure files
        struct_folder = os.path.join(subfolder, "structure_file")
        ensure_dir(struct_folder)

        # Retrieve local sequence for this fasta_id
        local_seq = local_seqs.get(fasta_id)
        confirmed_uniprot = None

        # 1) If a UniProt ID is already stored, trust it directly
        existing_up = enz_entry.get("sequence_ids", {}).get("UNIPROT_ID", NA)
        if existing_up and existing_up != NA:
            confirmed_uniprot = existing_up
        else:
            # 2) Attempt to use batch-mapped result based on GenBank accession
            gb = enz_entry.get("sequence_ids", {}).get("GENBANK_PROT", NA)
            if gb and gb in mapped_up:
                confirmed_up = mapped_up[gb]
                enz_entry["sequence_ids"]["UNIPROT_ID"] = confirmed_up
                confirmed_uniprot = confirmed_up

        # 3) If still no confirmed UniProt, attempt BLAST fallback
        if not confirmed_uniprot and local_seq:
            new_up = blast_search_uniprot(local_seq)
            if new_up:
                confirmed_uniprot = new_up
                enz_entry["sequence_ids"]["UNIPROT_ID"] = new_up

        # If we have a confirmed UniProt, fetch PDB IDs and download each
        structure_files = []
        if confirmed_uniprot:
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
            # Attempt to download AlphaFold model via AFDB public API
            try:
                af_api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{confirmed_uniprot}"
                print(f"[DEBUG] Querying AlphaFold API: {af_api_url}")
                with urlrequest.urlopen(af_api_url, timeout=10) as resp_json:
                    af_json = json.loads(resp_json.read().decode())
                if isinstance(af_json, list) and af_json:
                    # Choose the latest entry (first object)
                    entry = af_json[0]
                    cif_url = entry.get("cifUrl") or entry.get("bcifUrl")
                    if cif_url:
                        print(f"[DEBUG] Downloading CIF from: {cif_url}")
                        with urlrequest.urlopen(cif_url, timeout=10) as resp_cif:
                            cif_data = resp_cif.read()
                        cif_filename = os.path.basename(cif_url)
                        af_path = os.path.join(struct_folder, cif_filename)
                        with open(af_path, "wb") as fh2:
                            fh2.write(cif_data)
                        structure_files.append(af_path)
                    else:
                        print(f"[DEBUG]   → No 'cifUrl' or 'bcifUrl' found in API response for {confirmed_uniprot}")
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

        # Annotate enzyme entry with downloaded structure file paths
        enz_entry["structure_files"] = structure_files

    # Write out updated enzyme DB to a new file
    with open(args.output_enz_db, "w") as out_f:
        json.dump(enzyme_db, out_f, indent=2)

    # Append a basic log entry inside the JSON (reopening it)
    try:
        with open(args.output_enz_db, "r+") as out_f:
            data = json.load(out_f)
            data.setdefault("log", {})["build_structures_database"] = {
                "time": datetime.now().isoformat(),
                "person": args.person,
                "input_db": args.enz_db,
                "structures_dir": args.structures_dir,
                "failed_downloads": failed_downloads
            }
            out_f.seek(0)
            json.dump(data, out_f, indent=2)
            out_f.truncate()
    except Exception as e:
        print(f"Warning: could not append log metadata: {e}")

    print(f"Done. Updated enzyme DB written to {args.output_enz_db}")
    if failed_downloads:
        print(f"Some downloads failed ({len(failed_downloads)}); see 'failed_downloads' in log.")

if __name__ == "__main__":
    main()
