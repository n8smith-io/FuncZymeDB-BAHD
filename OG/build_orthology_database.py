#!/usr/bin/env python3
"""
build_orthology_database.py

Script to build an orthology database from BLAST results and orthogroups,
enrich it with species and lineage information, then annotate and update
an enzyme JSON database with orthologous group assignments.

Usage example:
python OG/build_orthology_database.py \
  --blast OG/BAHDv7_blast_against_unchar_BAHD.out \
  --orthogroups OG/BAHD_orthogroups.tsv \
  --lineages OG/BAHDv7_species_lineages.tsv \
  --enz_db BAHDv7.pfam.json \
  --output_orthology_db OG/BAHDv7_OG.json \
  --output_enz_db BAHDv7.1.pfam.og.json \
  --person NS

"""
import csv
import argparse
import json
import os
from datetime import datetime
NA = "NA"

def default_out_path(input_path, suffix):
    base, ext = os.path.splitext(input_path)
    return f"{base}.{suffix}{ext}"

# Utility functions
def load_enzyme_db(enzyme_json_path):
    """Load enzyme database JSON for characterized enzyme lookup."""
    with open(enzyme_json_path, 'r') as ef:
        return json.load(ef)

def load_lineages(lineages_tsv_path):
    """Load lineages TSV and return prefix_map and organism_lineages."""
    prefix_map = {}
    organism_lineages = {}
    with open(lineages_tsv_path, 'r') as lf:
        reader = csv.DictReader(lf, delimiter='\t')
        for row in reader:
            binomial = row["BINOMIAL_NAME"].strip()
            genus = binomial.split(" ", 1)[0]
            lineage = {
                "species": binomial,
                "genus": genus,
                "family": row["FAMILY"].strip(),
                "order": row["ORDER"].strip(),
                "clade1": row["CLADE1"].strip(),
                "clade2": row["CLADE2"].strip(),
                "clade3": row["CLADE3"].strip(),
                "clade4": row["CLADE4"].strip(),
                "clade5": row["CLADE5"].strip(),
                "clade6": row["CLADE6"].strip(),
                "clade7": row["CLADE7"].strip(),
                "clade8": row["CLADE8"].strip()
            }
            organism_lineages[binomial] = lineage
            if row["GENOME_DOWNLOAD"].strip().lower() == "yes":
                prefix = row["FOUR_LETTER_NAME"].strip()
                prefix_map[prefix] = {"binomial": binomial, "lineage": lineage}
    return prefix_map, organism_lineages

def populate_species_and_lineages(orthogroups, enzyme_db, prefix_map, organism_lineages, lineage_keys):
    """Populate each orthogroup with species and lineage clades."""
    for og_id, og_data in orthogroups.items():
        species_set = set()
        # Characterized enzymes
        for char_id in og_data["char_enz"]:
            enzyme_entry = enzyme_db["enzymes"].get(char_id)
            if enzyme_entry:
                species_name = enzyme_entry.get("organism")
                if species_name:
                    species_set.add(species_name)
        # Uncharacterized enzymes
        for prot in og_data["unchar_enz"]:
            prefix = prot.split("_", 1)[0]
            entry = prefix_map.get(prefix)
            if entry:
                species_set.add(entry["binomial"])
        # Assign species list
        og_data["species"] = list(species_set)
        # Populate lineage clades
        for key in lineage_keys:
            clade_values = set()
            for species in species_set:
                lineage = organism_lineages.get(species)
                if lineage and key in lineage:
                    clade_values.add(lineage[key])
            og_data["lineages"][key] = list(clade_values)
        # Determine narrowest common lineage for this orthogroup
        og_data["narrowest_common_lineage"] = NA
        for key in lineage_keys:
            clade_values = set(og_data["lineages"][key])
            if len(clade_values) == 1:
                value = next(iter(clade_values))
                if value != NA:
                    og_data["narrowest_common_lineage"] = value
                    break

def build_og_mapping(orthogroups_file):
    """
    Build a mapping from protein id to orthogroup id.
    Each row in the orthogroups file has an orthogroup in the first column,
    followed by multiple columns that contain protein ids (possibly comma-separated).
    """
    mapping = {}
    with open(orthogroups_file, 'r') as infile:
        reader = csv.reader(infile, delimiter='\t')
        header = next(reader)  # Skip header line
        for row in reader:
            if not row:
                continue
            og_id = row[0].strip()
            for col in row[1:]:
                if col.strip():
                    # Some cells may list multiple protein IDs separated by commas.
                    proteins = [prot.strip() for prot in col.split(',') if prot.strip()]
                    for prot in proteins:
                        mapping[prot] = og_id
    return mapping

def parse_blast_output(blast_file):
    """
    Parse BLAST tabular output.
    Assumes outfmt 6 with columns:
    qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore
    """
    best_hits = {}
    with open(blast_file, 'r') as infile:
        for line in infile:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.strip().split("\t")
            qseqid = fields[0]
            sseqid = fields[1]
            evalue = float(fields[10])
            bitscore = float(fields[11])
            # Since we used -max_target_seqs 1, each query should have a single best hit.
            # However, if there are multiple lines per query, we choose the one with the lowest evalue
            if qseqid not in best_hits:
                best_hits[qseqid] = (sseqid, evalue, bitscore)
            else:
                _, best_evalue, best_bitscore = best_hits[qseqid]
                if (evalue < best_evalue) or (evalue == best_evalue and bitscore > best_bitscore):
                    best_hits[qseqid] = (sseqid, evalue, bitscore)
    return best_hits

def main():
    parser = argparse.ArgumentParser(
        description="Map characterized BAHD enzymes to orthologous groups based on BLAST results."
    )
    parser.add_argument("-b", "--blast", required=True,
                        help="BLAST tabular output file.")
    parser.add_argument("-g", "--orthogroups", required=True,
                        help="Orthogroups TSV file.")
    parser.add_argument("-o", "--output_orthology_db", default="orthology_db.json",
                        help="Output JSON orthology database file (default: orthology_db.json).")
    parser.add_argument("-l", "--lineages", required=True,
                        help="TSV file with species lineages.")
    parser.add_argument("-e", "--enz_db", required=True,
                        help="Input JSON file containing enzyme database for species lookup and update.")
    parser.add_argument("--output_enz_db", default=None,
                        help="Updated JSON enzyme database file defaults to input basename + '.og' + input extension. Never overwrites unless manually set.")
    parser.add_argument("-p", "--person", required=True,
                        help="The person who is running this code. Initials or name.")
    args = parser.parse_args()

    # Define lineage keys for later use
    lineage_keys = ["species", "genus", "family", "order", "clade1", "clade2", "clade3", "clade4", "clade5", "clade6", "clade7", "clade8"]

    # Load data
    enzyme_db = load_enzyme_db(args.enz_db)
    prefix_map, organism_lineages = load_lineages(args.lineages)

    # Build mapping from protein id to orthogroup id.
    og_mapping = build_og_mapping(args.orthogroups)
    # Parse BLAST results to get the best hit for each characterized enzyme.
    best_hits = parse_blast_output(args.blast)

    # Initialize orthogroups dict
    orthogroups = {}
    for og_id in set(og_mapping.values()):
        orthogroups[og_id] = {
            "unchar_enz": [prot for prot, og in og_mapping.items() if og == og_id],
            "char_enz": [],
            "species": [],
            "lineages": {key: [] for key in lineage_keys},
            "narrowest_common_lineage": NA,
        }

    # Populate characterized enzymes per orthogroup
    for char_id, (best_hit, _, _) in best_hits.items():
        og_id = og_mapping.get(best_hit)
        if og_id:
            orthogroups[og_id]["char_enz"].append(char_id)

    # Populate species and lineages after orthogroup setup
    populate_species_and_lineages(orthogroups, enzyme_db, prefix_map, organism_lineages, lineage_keys)

    # Build og_map
    og_map = {}
    for og_id, og_data in orthogroups.items():
        # Uncharacterized enzymes: map prefix to species
        for prot in og_data["unchar_enz"]:
            prefix = prot.split("_", 1)[0]
            species = prefix_map.get(prefix, {}).get("binomial", NA)
            og_map[prot] = {"OG": og_id, "species": species}

        # Characterized enzymes: lookup full species from enzyme_db
        for char_id in og_data["char_enz"]:
            enzyme_entry = enzyme_db.get("enzymes", {}).get(char_id, {})
            species = enzyme_entry.get("organism", NA)
            og_map[char_id] = {"OG": og_id, "species": species}

    # Write orthology database to JSON
    output_orthology_db = args.output_orthology_db
    with open(output_orthology_db, "w") as jf:
        json.dump({"orthogroups": orthogroups, "og_map": og_map}, jf, indent=2)
    print(f"Wrote orthology database to {output_orthology_db}")

    # Log orthology DB build
    try:
        with open(output_orthology_db, 'r') as jf:
            db = json.load(jf)
        db.setdefault('log', {})['build_database'] = {
            'time': datetime.now().isoformat(),
            'person': args.person,
            'input': [
                ['blast', args.blast],
                ['orthogroups', args.orthogroups],
                ['lineages', args.lineages],
                ['enz_db', args.enz_db]
            ],
            'output': [
                ['output_orthology_db', output_orthology_db]
            ]
        }
        with open(output_orthology_db, 'w') as jf:
            json.dump(db, jf, indent=2)
    except Exception as e:
        print(f"Warning: failed to write orthology build metadata: {e}")

    # Annotate enzyme database with orthologous groups
    output_enz_db = args.output_enz_db or default_out_path(args.enz_db, "og")
    updated_entries = set()
    for enz_id, enz_entry in enzyme_db.get("enzymes", {}).items():
        og_entry = og_map.get(enz_id)
        # Ensure orthology_data exists
        orthodata = enz_entry.setdefault("orthology_data", {})
        if og_entry:
            orthodata["orthologous_group"] = og_entry["OG"]
            updated_entries.add(enz_id)
        else:
            orthodata["orthologous_group"] = NA
    with open(output_enz_db, "w") as ef:
        json.dump(enzyme_db, ef, indent=2)
    print(f"Wrote updated enzyme database to {output_enz_db}  (annotated {len(updated_entries)} entries)")

    # Log orthology annotation in enzyme DB
    try:
        with open(output_enz_db, 'r') as ef:
            edb = json.load(ef)
        edb.setdefault('log', {})['orthology_annotation'] = {
            'time': datetime.now().isoformat(),
            'person': args.person,
            'input': [
                ['enz_db', args.enz_db],
                ['orthology_db', args.output_orthology_db]
            ],
            'output': [
                ['output_db', output_enz_db]
            ],
            'updated_entries': list(updated_entries)
        }
        with open(output_enz_db, 'w') as ef:
            json.dump(edb, ef, indent=2)
    except Exception as e:
        print(f"Warning: failed to write orthology annotation metadata: {e}")

if __name__ == '__main__':
    main()
