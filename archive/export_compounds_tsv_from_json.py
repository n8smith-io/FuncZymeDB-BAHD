#!/usr/bin/env python3
import json
import sys
import csv
import argparse

NA = "NA"

def get_compound_field(compound, field):
    """
    Given a compound dictionary and a field name ("inchikey", "smiles", "chebi", or "cid"),
    return the corresponding value. For "smiles", use verified_smiles if available (not "NA"), else smiles.
    """
    field = field.lower()
    if field == "inchikey":
        return compound.get("inchi_key", NA)
    elif field == "smiles":
        vs = compound.get("verified_smiles", NA)
        if vs != NA and vs.strip() != "":
            return vs
        else:
            return compound.get("smiles", NA)
    elif field == "chebi":
        return compound.get("chebi_id", NA)
    elif field == "cid":
        return compound.get("pubchem_id", NA)
    else:
        return NA

def main():
    parser = argparse.ArgumentParser(
        description="Export compounds from a JSON database to TSV. "
                    "Column 1 is the canonical compound name; column 2 is the specified field."
    )
    parser.add_argument("json_file", help="Path to JSON database file.")
    parser.add_argument("output_tsv", help="Path to output TSV file.")
    parser.add_argument("--field", type=str, required=True,
                        choices=["inchikey", "smiles", "chebi", "cid"],
                        help="Field to export: 'inchikey', 'smiles', 'chebi', or 'cid'.")
    args = parser.parse_args()
    
    with open(args.json_file, "r") as f:
        data = json.load(f)
    
    compounds = data.get("compounds", {})
    
    # Build list of (canonical_name, value) pairs
    rows = []
    for compound in compounds.values():
        canonical_name = compound.get("canonical_name", "")
        value = get_compound_field(compound, args.field)
        rows.append((canonical_name, value))
    
    # Sort rows so that non-"NA" values appear first (sorted lexicographically),
    # and "NA" values are at the end.
    rows.sort(key=lambda row: (1 if row[1] == NA else 0, row[1]))
    
    with open(args.output_tsv, "w", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["canonical_name", args.field])
        for row in rows:
            writer.writerow(row)
    
    print(f"TSV file generated: {args.output_tsv}")

if __name__ == "__main__":
    main()
