#!/usr/bin/env python3
import json
import os
import argparse


def _is_valid_string(value):
    if not isinstance(value, str):
        return bool(value)
    cleaned = value.strip()
    return bool(cleaned) and cleaned.upper() not in {"NA", "N/A", "NONE", "NULL"}


def _has_uniprot_id(enzyme_entry):
    seq_ids = enzyme_entry.get("sequence_ids") or {}
    candidates = (
        enzyme_entry.get("uniprot_id"),
        enzyme_entry.get("UniProt_ID"),
        seq_ids.get("UNIPROT_ID"),
        seq_ids.get("uniprot_id"),
    )
    return any(_is_valid_string(val) for val in candidates)


def _has_structure_files(enzyme_entry):
    structure_files = enzyme_entry.get("structure_files") or []
    return any(_is_valid_string(path) for path in structure_files)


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
    num_enzymes = sum(
        1 for e in enzymes.values()
        if _is_valid_string(e.get("fasta_id"))
    )

    unique_seqs = {
        e.get("fasta_id")
        for e in enzymes.values()
        if _is_valid_string(e.get("fasta_id"))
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

    # build compound lookup by name
    cmp_by_name = {
        c.get("canonical_name"): c
        for c in compounds.values()
        if "canonical_name" in c
    }

    enzymes_with_uniprot = sum(
        1 for e in enzymes.values()
        if _has_uniprot_id(e)
    )

    enzymes_with_structures = sum(
        1 for e in enzymes.values()
        if _has_structure_files(e)
    )

    # categorize enzymes by associated donor types
    enzymes_with_donors = 0
    enzymes_aliphatic_only = 0
    enzymes_with_aromatic = 0
    enzymes_with_both = 0

    for enz_id, e in enzymes.items():
        fasta = e.get("fasta_id")
        # only keep enzymes where the fasta_id exactly matches the enzyme key
        if fasta != enz_id:
            continue
        # collect donor compounds for this enzyme
        donors = [
            cmp_by_name[name]
            for name in e.get("associated_compounds", [])
            if name in cmp_by_name and cmp_by_name[name].get("is_donor")
        ]
        if not donors:
            continue
        enzymes_with_donors += 1
        has_aliph = any(d.get("aliphatic") for d in donors)
        has_arom  = any(d.get("aromatic") for d in donors)
        if has_aliph and not has_arom:
            enzymes_aliphatic_only += 1
        if has_arom:
            enzymes_with_aromatic += 1
        if has_aliph and has_arom:
            enzymes_with_both += 1

    # write out
    stats = [
        ("number of enzymes with sequences",              num_enzymes),
        ("number of enzymes with unique sequences", num_unique_seqs),
        ("number of papers (DOI)",         num_doi),
        ("number of papers (PMID)",        num_pmid),
        ("number of donors",               num_donors),
        ("number of acceptors",            num_acceptors),
        ("enzymes with UniProt ID",        enzymes_with_uniprot),
        ("enzymes with structure files",   enzymes_with_structures),
        ("enzymes with any donors",        enzymes_with_donors),
        ("enzymes with aliphatic-only donors", enzymes_aliphatic_only),
        ("enzymes with aromatic-only donors",   enzymes_with_aromatic),
        ("enzymes with both donor types",  enzymes_with_both),
    ]

    with open(out_path, 'w') as out:
        for label, value in stats:
            out.write(f"{label}: {value}\n")

    print(f"Wrote summary to {out_path}")


if __name__ == "__main__":
    main()
