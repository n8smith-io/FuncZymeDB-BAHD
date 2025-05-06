#!/usr/bin/env python3
"""
find_failed_hmmer.py

Given an HMMER --tblout and a FASTA of query sequences,
list all sequence IDs that did *not* pass the GA cutoff.
"""

import argparse
from Bio import SeqIO

def parse_args():
    parser = argparse.ArgumentParser(
        description="Identify sequences that failed to meet HMMER GA cutoff"
    )
    parser.add_argument(
        "-t", "--tblout", required=True,
        help="Path to HMMER --tblout output file"
    )
    parser.add_argument(
        "-f", "--fasta", required=True,
        help="Path to input FASTA file of query sequences"
    )
    parser.add_argument(
        "-o", "--output", default="failed.ids",
        help="Output file to write IDs of sequences that failed (default: failed.ids)"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    # 1) Read all passed IDs from tblout (skip header lines starting with '#')
    passed = set()
    with open(args.tblout) as tbl:
        for line in tbl:
            if line.startswith("#"):
                continue
            seq_id = line.split()[0]
            passed.add(seq_id)

    # 2) Check each FASTA record; collect those not in passed
    failed = [
        rec.id
        for rec in SeqIO.parse(args.fasta, "fasta")
        if rec.id not in passed
    ]

    # 3) Write failed IDs to output file
    with open(args.output, "w") as out:
        for seq_id in failed:
            out.write(seq_id + "\n")

    print(f"Wrote {len(failed)} failed IDs to '{args.output}'")

if __name__ == "__main__":
    main()
