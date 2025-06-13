#!/usr/bin/env python3
"""
group_by_donor_type.py

Scan “structures_dir” for subfolders named by fasta_id that actually have embeddings,
then, for each such fasta_id, look up all associated compounds in the enzyme‐DB JSON,
check which of those compounds are marked “donor” in the compound‐DB JSON, and count
how many of them are aromatic vs. aliphatic. Finally, print three buckets:

  • Aromatic‐only donors
  • Aliphatic‐only donors
  • Mixed (both aromatic and aliphatic donors)
  • No donors (zero donor compounds found)

Each line in the output looks like:
    <fasta_id>  aromatic_donors=<n_aromatic>,  aliphatic_donors=<n_aliphatic>
"""

import os
import json
import argparse
from collections import defaultdict

def load_combined_db(db_path):
    """
    Load a single JSON file containing "enzymes" and "compounds" keys.
    Returns two dictionaries:
      - fasta_to_compounds: fasta_id -> set of associated compound names
      - compound_flags: compound_name -> dict of boolean flags (is_donor, aromatic, aliphatic)
    """
    with open(db_path, 'r') as f:
        data = json.load(f)

    # Build fasta_to_compounds
    fasta_to_compounds = defaultdict(set)
    for enz_obj in data.get("enzymes", {}).values():
        fasta_id = enz_obj.get("fasta_id")
        if not fasta_id:
            continue
        for c in enz_obj.get("associated_compounds", []):
            fasta_to_compounds[fasta_id].add(c)

    # Build compound_flags
    compound_flags = {}
    for cname, cobj in data.get("compounds", {}).items():
        compound_flags[cname] = {
            "donor": cobj.get("is_donor", False),
            "aromatic": cobj.get("aromatic", False),
            "aliphatic": cobj.get("aliphatic", False),
        }

    # Build fasta_to_og mapping: fasta_id -> orthologous_group
    fasta_to_og = {}
    for enz_obj in data.get("enzymes", {}).values():
        fasta_id = enz_obj.get("fasta_id")
        og = enz_obj.get("orthology_data", {}).get("orthologous_group", "NA")
        if fasta_id:
            fasta_to_og[fasta_id] = og

    return fasta_to_compounds, compound_flags, fasta_to_og

def parse_args():
    p = argparse.ArgumentParser(
        description="Group enzymes (by fasta_id) into aromatic / aliphatic / mixed donor buckets."
    )
    p.add_argument(
        "--db",
        required=True,
        help="Path to JSON file containing both 'enzymes' and 'compounds' sections.",
    )
    p.add_argument(
        "--structures_dir",
        required=True,
        help="Top‐level 'structure/structures' folder. Each subfolder is a fasta_id; we only keep those that have embeddings.",
    )
    return p.parse_args()

def find_fasta_ids_with_embeddings(structures_dir):
    """
    Scan each subdirectory of structures_dir. If it contains an 'embeddings/' subfolder
    with at least one file ending in '_function_logits.pt', consider that fasta_id “has embeddings.”
    Return a set of all such fasta_ids.
    """
    fasta_ids = set()
    for entry in os.listdir(structures_dir):
        full_subpath = os.path.join(structures_dir, entry)
        if not os.path.isdir(full_subpath):
            continue
        emb_folder = os.path.join(full_subpath, "embeddings")
        if not os.path.isdir(emb_folder):
            continue
        # Check if there's at least one file matching “*_function_logits.pt”
        has_logits = any(
            fname.endswith("_function_logits.pt") for fname in os.listdir(emb_folder)
        )
        if has_logits:
            fasta_ids.add(entry)
    return fasta_ids

def main():
    args = parse_args()

    # 1) find which fasta_id subfolders in structures_dir actually have “function_logits.pt”
    fasta_with_emb = find_fasta_ids_with_embeddings(args.structures_dir)
    if not fasta_with_emb:
        print("[WARNING] No embeddings found under", args.structures_dir)
        return

    # 2) load combined DB, mapping each fasta_id -> set(associated_compounds) and compounds -> flags
    fasta_to_compounds, compound_flags, fasta_to_og = load_combined_db(args.db)

    # 4) For each fasta_id that has embeddings, collect all "donor" compounds:
    #    count how many are aromatic vs. aliphatic.
    #
    #    We'll store: fasta_id -> (n_aromatic_donors, n_aliphatic_donors)
    results = {}

    for fasta_id in sorted(fasta_with_emb):
        all_compounds = fasta_to_compounds.get(fasta_id, set())
        aromatic_count = 0
        aliphatic_count = 0

        for comp_name in all_compounds:
            comp_info = compound_flags.get(comp_name)
            if comp_info is None:
                # missing from compound DB; skip
                continue
            if not comp_info.get("donor", False):
                # only interested in donors for this grouping
                continue
            # Now check aromatic vs. aliphatic
            if comp_info.get("aromatic", False):
                aromatic_count += 1
            if comp_info.get("aliphatic", False):
                aliphatic_count += 1

        results[fasta_id] = (aromatic_count, aliphatic_count)

    # 5) Bucket each fasta_id into one of:
    #    - aromatic_only   (aromatic>0, aliphatic==0)
    #    - aliphatic_only  (aliphatic>0, aromatic==0)
    #    - mixed           (aromatic>0 and aliphatic>0)
    #    - no_donors       (aromatic==0 and aliphatic==0)
    buckets = {
        "aromatic_only": [],
        "aliphatic_only": [],
        "mixed": [],
        "no_donors": []
    }

    for fasta_id, (narom, nalip) in results.items():
        if narom > 0 and nalip == 0:
            buckets["aromatic_only"].append((fasta_id, narom, nalip))
        elif nalip > 0 and narom == 0:
            buckets["aliphatic_only"].append((fasta_id, narom, nalip))
        elif narom > 0 and nalip > 0:
            buckets["mixed"].append((fasta_id, narom, nalip))
        else:  # narom == 0 and nalip == 0
            buckets["no_donors"].append((fasta_id, narom, nalip))

    # 6) Print a summary to console
    def print_bucket(title, items):
        print(f"\n--- {title} (count = {len(items)}) ---")
        for fasta_id, narom, nalip in sorted(items, key=lambda x: x[0]):
            print(f"{fasta_id}\t aromatic_donors={narom},  aliphatic_donors={nalip}")

    print_bucket("Aromatic-only donors", buckets["aromatic_only"])
    print_bucket("Aliphatic-only donors", buckets["aliphatic_only"])
    print_bucket("Mixed donors (both aromatic & aliphatic)", buckets["mixed"])
    print_bucket("No donor-type compounds found", buckets["no_donors"])

    # 7) Aggregate donor counts by orthologous group
    from collections import defaultdict
    og_counts = defaultdict(lambda: [0, 0])
    for fasta_id, (narom, nalip) in results.items():
        og = fasta_to_og.get(fasta_id, "NA")
        og_counts[og][0] += narom
        og_counts[og][1] += nalip

    # 8) Print summary by orthologous group
    print("\n=== Donor counts by Orthologous Group ===")
    for og in sorted(og_counts):
        narom, nalip = og_counts[og]
        print(f"{og}: aromatic_donors={narom}, aliphatic_donors={nalip}")


if __name__ == "__main__":
    main()
