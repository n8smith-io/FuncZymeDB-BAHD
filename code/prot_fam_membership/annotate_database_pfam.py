#!/usr/bin/env python3
"""
annotate_database_pfam.py

BAHD/Pfam reference implementation for the protein-family-membership stage.
Given a tabular output of hmmsearch (--hmm), a JSON enzyme database (--enz_db),
and an optional FASTA file (--fasta), update each enzyme's additional_metadata
["PFAM_DOMAIN"] based on whether its sequence passed the gathering (GA) cutoff,
filter the FASTA accordingly, and record process metadata. Other FuncZymeDB
families may replace this adapter with a documented family-boundary method that
produces the same filtered database and FASTA interface.

Usage example:
python code/prot_fam_membership/annotate_database_pfam.py \
  --hmm data/prot_fam_membership/BAHDv8_PF02458_hits.cut_ga.tbl \
  --enz_db data/database/BAHDv8.json \
  --output_db data/database/BAHDv8.pfam.json \
  --fasta data/database/BAHDv8.fa \
  --output_fasta data/database/BAHDv8.pfam.fa \
  --person NS

"""

import argparse
import json
import os
import sys
from datetime import datetime
from Bio import SeqIO


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Apply an HMMER/Pfam family-membership call to a JSON enzyme DB "
            "and optional FASTA"
        )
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


def build_alias_map(data):
    """Map any known identifiers to the canonical FASTA identifier."""

    alias_map = {}
    enzymes = data.get("enzymes", {})

    for enzyme_id, entry in enzymes.items():
        primary = entry.get("fasta_id")
        if not primary or primary == "NA":
            primary = enzyme_id
        if not primary or primary == "NA":
            continue

        candidate_ids = {primary, enzyme_id}

        alt_entry_id = entry.get("alt_enzyme_id")
        if alt_entry_id and alt_entry_id != "NA":
            candidate_ids.add(alt_entry_id)

        sequence_ids = entry.get("sequence_ids", {}) or {}
        for seq_alias in sequence_ids.values():
            if seq_alias and seq_alias != "NA":
                candidate_ids.add(seq_alias)

        for alias in candidate_ids:
            if not alias or alias == "NA":
                continue
            existing = alias_map.get(alias)
            if existing and existing != primary:
                print(
                    f"Warning: alias {alias} already mapped to {existing}; ignoring new mapping to {primary}",
                    file=sys.stderr,
                )
                continue
            alias_map[alias] = primary

    return alias_map


def normalize_id(seq_id, alias_map):
    if not seq_id or seq_id == "NA":
        return None
    return alias_map.get(seq_id, seq_id)


def main():
    args = parse_args()

    # Determine output paths
    output_db = args.output_db or default_out_path(args.enz_db, "pfam")
    output_fasta = None
    if args.fasta:
        output_fasta = args.output_fasta or default_out_path(args.fasta, "pfam")

    # Parse tblout
    passed_ids_raw, domain = read_tblout(args.hmm)

    # Load JSON database
    with open(args.enz_db) as jf:
        data = json.load(jf)

    alias_map = build_alias_map(data)
    passed_ids_canonical = set()
    for seq_id in passed_ids_raw:
        normalized = normalize_id(seq_id, alias_map)
        if normalized:
            passed_ids_canonical.add(normalized)

    # Update PFAM_DOMAIN and fasta_id based on whether the entry passed the GA cutoff
    updated_entries = set()
    for enzyme_id, enz in data.get("enzymes", {}).items():
        candidate_ids = set()
        for value in (enz.get("fasta_id"), enzyme_id, enz.get("alt_enzyme_id")):
            if value and value != "NA":
                candidate_ids.add(value)

        sequence_ids = enz.get("sequence_ids", {}) or {}
        for seq_alias in sequence_ids.values():
            if seq_alias and seq_alias != "NA":
                candidate_ids.add(seq_alias)

        canonical_candidates = set()
        for candidate in candidate_ids:
            normalized = normalize_id(candidate, alias_map)
            if normalized:
                canonical_candidates.add(normalized)

        passed = any(candidate in passed_ids_canonical for candidate in canonical_candidates)

        if passed:
            new_val = domain
            canonical_id = next(
                (candidate for candidate in canonical_candidates if candidate in passed_ids_canonical),
                None,
            )
            if canonical_id and (not enz.get("fasta_id") or enz.get("fasta_id") == "NA"):
                enz["fasta_id"] = canonical_id
        else:
            new_val = "NA"
            enz["fasta_id"] = "NA"

        enz.setdefault("additional_metadata", {})["PFAM_DOMAIN"] = new_val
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
        def record_passes(rec):
            normalized = normalize_id(rec.id, alias_map)
            return normalized in passed_ids_canonical if normalized else False

        records = (
            rec for rec in SeqIO.parse(args.fasta, "fasta")
            if record_passes(rec)
        )
        count = SeqIO.write(records, output_fasta, "fasta")
        print(f"Wrote {count} filtered sequences to {output_fasta}")


if __name__ == "__main__":
    main()
