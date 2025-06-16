#!/usr/bin/env python3
import json
import os
import argparse

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute summary statistics on an enzyme/compound JSON database"
    )
    p.add_argument("db_file", help="Path to the JSON database file")
    return p.parse_args()

def main():
    args = parse_args()
    in_path = args.db_file
    # build output path: same directory, prefix + basename (no ext) + .log
    base = os.path.basename(in_path)
    name, _ = os.path.splitext(base)
    out_name = f"summary_stats_{name}.log"
    out_path = os.path.join(os.path.dirname(in_path), out_name)

    # load JSON
    with open(in_path, 'r') as f:
        db = json.load(f)

    # enzymes stats
    enzymes = db.get("enzymes", {})
    num_enzymes = len(enzymes)

    unique_seqs = {
        e.get("fasta_id")
        for e in enzymes.values()
        if e.get("fasta_id") not in (None, "")
    }
    num_unique_seqs = len(unique_seqs)

    dois = set()
    pmids = set()
    for e in enzymes.values():
        for cit in e.get("citations", []):
            doi = cit.get("DOI")
            if doi and doi != "NA":
                dois.add(doi)
            pmid = cit.get("PMID")
            if pmid and pmid != "NA":
                pmids.add(pmid)
    num_doi = len(dois)
    num_pmid = len(pmids)

    # compounds stats
    compounds = db.get("compounds", {})
    num_donors = sum(1 for c in compounds.values() if c.get("is_donor") is True)
    num_acceptors = sum(1 for c in compounds.values() if c.get("is_acceptor") is True)

    # write out
    stats = [
        ("number of enzymes",              num_enzymes),
        ("number of enzymes with unique sequences", num_unique_seqs),
        ("number of papers (DOI)",         num_doi),
        ("number of papers (PMID)",        num_pmid),
        ("number of donors",               num_donors),
        ("number of acceptors",            num_acceptors),
    ]

    with open(out_path, 'w') as out:
        for label, value in stats:
            out.write(f"{label}: {value}\n")

    print(f"Wrote summary to {out_path}")

if __name__ == "__main__":
    main()
