#!/usr/bin/env python3
"""
annotate_database_pfam.py

Given a tabular output of hmmsearch (--hmm_out), a JSON enzyme database (--json_db)
and an optional FASTA file (--fasta), update each enzyme's additional_metadata
["PFAM_DOMAIN"] based on whether its sequence passed the gethering (GA) cutoff,
filter the FASTA accordingly, and record process metadata.

Usage example:
python PFAM/annotate_database_pfam.py \
  --hmm PFAM/BAHDv5_PFAM02458_hits.cut_ga.tbl \
  --enz_db BAHDv6.json \
  --output_db BAHDv6.pfam.json \
  --output_fasta BAHDv6.pfam.fasta \
  --person NS

"""

import argparse
import json
import os
from datetime import datetime
from Bio import SeqIO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate PFAM_DOMAIN in JSON enzyme DB and filter FASTA"
    )
    parser.add_argument(
        "-m", "--hmm", required=True,
        help="HMMER tabular output file (run with cut_ga parameter)."
    )
    parser.add_argument(
        "-e", "--enz_db", required=True,
        dest="enz_db",
        help="Input JSON database file containing enzyme entries."
    )
    parser.add_argument(
        "-f", "--fasta",
        help="(Optional) Input FASTA file of query sequences."
    )
    parser.add_argument(
        "--output_db", dest="output_db", default=None,
        help="Updated JSON database file defaults to input basename + '.pfam' + input extension. Never overwrites unless manually set."
    )
    parser.add_argument(
        "--output_fasta", dest="output_fasta", default=None,
        help="Updated FASTA file defaults to input basename + '.pfam' + input extension. Never overwrites unless manually set."
    )
    parser.add_argument(
        "--person", required=True,
        help="The person who is running this code. Initials or name."
    )
    return parser.parse_args()


def read_tblout(tbl_path):
    passed = set()
    pfam_id = None
    with open(tbl_path) as tbl:
        for line in tbl:
            if line.startswith("#"):  # skip headers
                continue
            cols = line.split()
            seq_id = cols[0]
            model_acc = cols[3]            # e.g. "PF02458"
            if pfam_id is None:
                pfam_id = model_acc.split(".")[0]
            passed.add(seq_id)
    if pfam_id is None:
        raise ValueError(f"No hits found in {tbl_path}")
    return passed, pfam_id


def default_out_path(input_path, suffix):
    base, ext = os.path.splitext(input_path)
    return f"{base}.{suffix}{ext}"


def main():
    args = parse_args()

    # Determine output paths
    output_db = args.output_db or default_out_path(args.enz_db, "pfam")
    output_fasta = None
    if args.fasta:
        output_fasta = args.output_fasta or default_out_path(args.fasta, "pfam")

    # Parse tblout
    passed_ids, domain = read_tblout(args.hmm)

    # Load JSON database
    with open(args.enz_db) as jf:
        data = json.load(jf)

    # Update PFAM_DOMAIN and fasta_id based on whether fasta_id passed the GA cutoff, recording enzyme_ids updated
    updated_entries = set()
    for enzyme_id, enz in data.get("enzymes", {}).items():
        fasta_id = enz.get("fasta_id")

        # Determine if this sequence should be kept
        if fasta_id and fasta_id in passed_ids:
            # passed cutoff: retain fasta_id and assign PFAM domain
            new_val = domain
        else:
            # did not pass or missing: remove from fasta and set PFAM domain to NA
            new_val = "NA"
            enz["fasta_id"] = "NA"

        # Write the PFAM_DOMAIN unconditionally
        enz.setdefault("additional_metadata", {})["PFAM_DOMAIN"] = new_val

        # Record the enzyme_id for metadata
        updated_entries.add(enzyme_id)

    # Add process metadata
    proc = data.setdefault("log", {})
    proc["pfam_annotation"] = {
        "time": datetime.now().isoformat(),
        "person": args.person,
        "input": [
            ("hmm_out", args.hmm),
            ("enz_db", args.enz_db),
        ] + ([ ("fasta", args.fasta) ] if args.fasta else []),
        "output": [
            ("output_db", output_db),
        ] + ([ ("fasta_out", output_fasta) ] if output_fasta else []),
        "updated_entries": list(updated_entries)
    }

    # Write updated JSON
    with open(output_db, "w") as of:
        json.dump(data, of, indent=2)

    print(f"Wrote updated JSON to {output_db}  (updated {len(updated_entries)} entries)")

    # If FASTA provided, filter and write
    if args.fasta:
        records = (
            rec for rec in SeqIO.parse(args.fasta, "fasta")
            if rec.id in passed_ids
        )
        count = SeqIO.write(records, output_fasta, "fasta")
        print(f"Wrote {count} filtered sequences to {output_fasta}")

if __name__ == "__main__":
    main()
