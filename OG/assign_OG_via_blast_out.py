#!/usr/bin/env python3
import csv
import argparse
import json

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
                        help="BLAST tabular output file (e.g., BAHDv4_blast.out)")
    parser.add_argument("-g", "--orthogroups", required=True,
                        help="Orthogroups TSV file (e.g., Orthogroups.tsv)")
    parser.add_argument("-o", "--output", default="BAHD_charEnzymes_ogmap.tab",
                        help="Output TSV file (default: BAHD_charEnzymes_ogmap.tab)")
    parser.add_argument(
        "-j", "--json-out", dest="json_out",
        default="orthology_database.json",
        help="Output JSON database file (default: orthology_database.json)"
    )
    args = parser.parse_args()

    # Build mapping from protein id to orthogroup id.
    og_mapping = build_og_mapping(args.orthogroups)
    # Parse BLAST results to get the best hit for each characterized enzyme.
    best_hits = parse_blast_output(args.blast)

    # Build JSON database structure
    lineage_keys = ["family", "order", "clade1", "clade2", "clade3", "clade4", "clade5", "clade6"]

    # Initialize orthogroups dict
    orthogroups = {}
    for og_id in set(og_mapping.values()):
        orthogroups[og_id] = {
            "unchar_enz": [prot for prot, og in og_mapping.items() if og == og_id],
            "char_enz": [],
            "species": [],
            "lineages": {key: [] for key in lineage_keys}
        }

    # Populate characterized enzymes per orthogroup
    for char_id, (best_hit, _, _) in best_hits.items():
        og_id = og_mapping.get(best_hit)
        if og_id:
            orthogroups[og_id]["char_enz"].append(char_id)

    # Determine species prefixes for each orthogroup
    for og_id, og_data in orthogroups.items():
        species_set = set()
        for prot in og_data["unchar_enz"] + og_data["char_enz"]:
            species_set.add(prot.split("_")[0])
        og_data["species"] = list(species_set)

    # Build the overall og_map
    og_map = {}
    for og_id, og_data in orthogroups.items():
        for prot in og_data["unchar_enz"]:
            og_map[prot] = {"OG": og_id, "species": prot.split("_")[0]}
        for char_id in og_data["char_enz"]:
            og_map[char_id] = {"OG": og_id, "species": char_id.split("_")[0]}

    # Write to JSON output
    output_db = {
        "orthogroups": orthogroups,
        "og_map": og_map
    }
    with open(args.json_out, "w") as jf:
        json.dump(output_db, jf, indent=2)

    print(f"Wrote JSON database to {args.json_out}")

if __name__ == '__main__':
    main()
