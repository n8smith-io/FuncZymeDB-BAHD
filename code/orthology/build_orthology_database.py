#!/usr/bin/env python3
"""
build_orthology_database.py

Builds the orthology database: maps characterized enzymes onto OrthoFinder
orthogroups, enriches each orthogroup with species and lineage information, and
propagates orthogroup membership onto the enzyme database.

The mapping search now runs inside this script rather than being fed in as a
precomputed BLAST table. That was the arrangement that let the submitted
manuscript's orthogroup assignments come from a file whose generating command
was not recorded anywhere in the repo. The search parameters are now pinned in
`og_assignment.py`, and every run writes them into the output's log block.

The default backend is MMseqs2 (plan 0.5/0.6, R2/R3 comment 2), so orthogroup
assignment uses the same tool and the same parameters as every other percent
identity in the paper. `--backend blast` reproduces the previous behaviour and
exists for the concordance check in `concordance.py`.

Usage example:
python code/orthology/build_orthology_database.py \
  --unchar_fasta data/orthology/unchar_BAHD.fa \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --lineages data/orthology/BAHDv8_species_lineages.tsv \
  --enz_db data/database/BAHDv8.pfam.json \
  --char_fasta data/database/BAHDv8.pfam.fa \
  --output_orthology_db data/orthology/BAHDv8_OG.json \
  --output_enz_db data/database/BAHDv8.pfam.og.json \
  --person NS
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import og_assignment as oa  # noqa: E402

NA = "NA"

LINEAGE_KEYS = [
    "species", "genus", "family", "order",
    "clade1", "clade2", "clade3", "clade4",
    "clade5", "clade6", "clade7", "clade8",
]


def default_out_path(input_path, suffix):
    base, ext = os.path.splitext(input_path)
    return f"{base}.{suffix}{ext}"


def load_enzyme_db(enzyme_json_path):
    """Load enzyme database JSON for characterized enzyme lookup."""
    with open(enzyme_json_path, "r") as ef:
        return json.load(ef)


def load_lineages(lineages_tsv_path):
    """Load lineages TSV and return prefix_map and organism_lineages."""
    prefix_map = {}
    organism_lineages = {}
    with open(lineages_tsv_path, "r") as lf:
        reader = csv.DictReader(lf, delimiter="\t")
        for row in reader:
            binomial = row["BINOMIAL_NAME"].strip()
            genus = binomial.split(" ", 1)[0]
            lineage = {"species": binomial, "genus": genus}
            for key in LINEAGE_KEYS[2:]:
                lineage[key] = row[key.upper()].strip()
            organism_lineages[binomial] = lineage
            if row["GENOME_DOWNLOAD"].strip().lower() == "yes":
                prefix = row["FOUR_LETTER_NAME"].strip()
                prefix_map[prefix] = {"binomial": binomial, "lineage": lineage}
    return prefix_map, organism_lineages


def populate_species_and_lineages(
    orthogroups, enzyme_db, prefix_map, organism_lineages, lineage_keys
):
    """Populate each orthogroup with species and lineage clades."""
    for og_id, og_data in orthogroups.items():
        species_set = set()
        for char_id in og_data["char_enz"]:
            enzyme_entry = enzyme_db["enzymes"].get(char_id)
            if enzyme_entry:
                species_name = enzyme_entry.get("organism")
                if species_name:
                    species_set.add(species_name)
        for prot in og_data["unchar_enz"]:
            prefix = prot.split("_", 1)[0]
            entry = prefix_map.get(prefix)
            if entry:
                species_set.add(entry["binomial"])
        og_data["species"] = sorted(species_set)

        for key in lineage_keys:
            clade_values = set()
            for species in species_set:
                lineage = organism_lineages.get(species)
                if lineage and key in lineage:
                    clade_values.add(lineage[key])
            og_data["lineages"][key] = sorted(clade_values)

        # Narrowest rank at which every member species agrees.
        og_data["narrowest_common_lineage"] = NA
        for key in lineage_keys:
            clade_values = set(og_data["lineages"][key])
            if len(clade_values) == 1:
                value = next(iter(clade_values))
                if value != NA:
                    og_data["narrowest_common_lineage"] = value
                    break


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Map characterized BAHD enzymes onto OrthoFinder orthogroups by "
            "best-hit search, enrich with lineage information, and annotate the "
            "enzyme database."
        )
    )
    parser.add_argument("-g", "--orthogroups", required=True,
                        help="OrthoFinder orthogroup TSV.")
    parser.add_argument("-u", "--unchar_fasta", required=True,
                        help="Reference proteome FASTA carrying orthogroup membership.")
    parser.add_argument("-c", "--char_fasta", required=True,
                        help="Characterized enzyme FASTA, keyed on enzyme_id.")
    parser.add_argument("-l", "--lineages", required=True,
                        help="TSV file with species lineages.")
    parser.add_argument("-e", "--enz_db", required=True,
                        help="Input enzyme database JSON.")
    parser.add_argument("-o", "--output_orthology_db", default="orthology_db.json",
                        help="Output JSON orthology database file.")
    parser.add_argument("--output_enz_db", default=None,
                        help=("Updated enzyme database. Defaults to the input basename "
                              "+ '.og'; never overwrites the input unless set."))
    parser.add_argument("--backend", choices=["mmseqs", "blast"], default="mmseqs",
                        help="Search backend for orthogroup assignment. Default: mmseqs.")
    parser.add_argument("--no_coverage_floor", action="store_true",
                        help=("Drop the pinned coverage floor from the assignment "
                              "search. Reproduces BLAST-like recall; see concordance.py."))
    parser.add_argument("--assignment_tsv", default=None,
                        help="Optional path to also write the per-enzyme assignment table.")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("-p", "--person", required=True,
                        help="The person who is running this code. Initials or name.")
    args = parser.parse_args()

    enzyme_db = load_enzyme_db(args.enz_db)
    prefix_map, organism_lineages = load_lineages(args.lineages)

    table = oa.load_orthogroup_table(args.orthogroups)
    targets = oa.read_fasta(args.unchar_fasta)
    queries = oa.read_fasta(args.char_fasta)

    # OrthoFinder leaves proteins it could not place out of the table entirely.
    # They stay in the search target set -- a characterized enzyme whose best hit
    # is one of them is recorded as unassigned rather than pushed onto a weaker
    # hit that happens to carry an orthogroup.
    unassigned_targets = sorted(set(targets) - set(table.og_of))
    print(f"orthogroup table: {table.summary()}")
    print(f"reference proteins: {len(targets)} "
          f"({len(unassigned_targets)} carry no OrthoFinder orthogroup)")

    params = oa.SearchParams(backend=args.backend, threads=args.threads)
    if args.no_coverage_floor:
        params = params.without_coverage_floor()
    print(f"assigning {len(queries)} characterized enzymes via {args.backend} "
          f"({params.to_dict()})")

    assignments = oa.assign_orthogroups(queries, targets, table.og_of, params)
    assignment_stats = oa.assignment_summary(assignments)
    print(f"assignment: {assignment_stats}")

    if args.assignment_tsv:
        from provenance import write_rows_tsv  # noqa: E402
        write_rows_tsv(
            [assignments[q].to_row() for q in sorted(assignments)],
            args.assignment_tsv,
        )
        print(f"Wrote assignment table to {args.assignment_tsv}")

    # Build the orthogroup records from the OrthoFinder table, then attach the
    # characterized enzymes that mapped into each.
    orthogroups = {
        og_id: {
            "unchar_enz": sorted(members),
            "char_enz": [],
            "species": [],
            "lineages": {key: [] for key in LINEAGE_KEYS},
            "narrowest_common_lineage": NA,
        }
        for og_id, members in table.members.items()
    }
    for enzyme_id, assignment in assignments.items():
        if assignment.status == "ok":
            orthogroups[assignment.orthogroup]["char_enz"].append(enzyme_id)
    for og_data in orthogroups.values():
        og_data["char_enz"].sort()

    populate_species_and_lineages(
        orthogroups, enzyme_db, prefix_map, organism_lineages, LINEAGE_KEYS
    )

    og_map = {}
    for og_id, og_data in orthogroups.items():
        for prot in og_data["unchar_enz"]:
            prefix = prot.split("_", 1)[0]
            species = prefix_map.get(prefix, {}).get("binomial", NA)
            og_map[prot] = {"OG": og_id, "species": species}
        for char_id in og_data["char_enz"]:
            enzyme_entry = enzyme_db.get("enzymes", {}).get(char_id, {})
            og_map[char_id] = {
                "OG": og_id,
                "species": enzyme_entry.get("organism", NA),
            }

    n_char_ogs = sum(1 for d in orthogroups.values() if d["char_enz"])
    print(f"orthogroups with >=1 characterized member: {n_char_ogs}/{len(orthogroups)}")

    output_db = {
        "orthogroups": orthogroups,
        "og_map": og_map,
        "log": {
            "build_database": {
                "time": datetime.now().isoformat(),
                "person": args.person,
                "input": [
                    ["orthogroups", args.orthogroups],
                    ["unchar_fasta", args.unchar_fasta],
                    ["char_fasta", args.char_fasta],
                    ["lineages", args.lineages],
                    ["enz_db", args.enz_db],
                ],
                "output": [["output_orthology_db", args.output_orthology_db]],
                "assignment": {
                    **assignment_stats,
                    "provenance": oa.provenance(params),
                    "n_reference_proteins": len(targets),
                    "n_reference_proteins_unassigned_by_orthofinder":
                        len(unassigned_targets),
                    "orthogroup_table": table.summary(),
                },
            }
        },
    }

    with open(args.output_orthology_db, "w") as jf:
        json.dump(output_db, jf, indent=2)
    print(f"Wrote orthology database to {args.output_orthology_db}")

    # Annotate the enzyme database with orthogroup membership.
    output_enz_db = args.output_enz_db or default_out_path(args.enz_db, "og")
    updated_entries = set()
    for enz_id, enz_entry in enzyme_db.get("enzymes", {}).items():
        og_entry = og_map.get(enz_id)
        orthodata = enz_entry.setdefault("orthology_data", {})
        if og_entry:
            orthodata["orthologous_group"] = og_entry["OG"]
            updated_entries.add(enz_id)
        else:
            orthodata["orthologous_group"] = NA

    enzyme_db.setdefault("log", {})["orthology_annotation"] = {
        "time": datetime.now().isoformat(),
        "person": args.person,
        "input": [
            ["enz_db", args.enz_db],
            ["orthology_db", args.output_orthology_db],
        ],
        "output": [["output_db", output_enz_db]],
        "backend": args.backend,
        "search_params": params.to_dict(),
        "n_updated_entries": len(updated_entries),
        "updated_entries": sorted(updated_entries),
    }
    with open(output_enz_db, "w") as ef:
        json.dump(enzyme_db, ef, indent=2)
    print(f"Wrote updated enzyme database to {output_enz_db} "
          f"(annotated {len(updated_entries)} entries)")


if __name__ == "__main__":
    main()
