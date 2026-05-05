#!/usr/bin/env python3
"""
Annotate a phylogenetic tree with orthologous group (OG) labels at their most recent common ancestor (MRCA).

Inputs:
  - tree: Newick file of the phylogeny
  - og_json: JSON file with orthogroup definitions (fields "char_enz" and "unchar_enz")
  - output: Newick file to write the annotated tree

Behavior:
  - For each OG, finds the MRCA of its member sequences present in the tree,
    sets the node name to the OG ID.
  - For each descendant leaf under that node that is *not* a member of the OG,
    appends a '*' to the leaf name.

Usage:
  python OG/OG_representative_seqs_approach/annotate_tree_by_OG.py \
      --tree OG/BAHD_represOG_rooted.msa.fasta.contree \
      --og_json OG/BAHDv5_orthology_db.json \
      --output OG/BAHD_annotated_represOG_rooted.msa.fasta.contree
"""
import argparse
import json
import logging
from Bio import Phylo

def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate tree nodes with OG labels and mark non-members.")
    parser.add_argument('--tree', required=True,
                        help='Input tree in Newick format')
    parser.add_argument('--og_json', required=True,
                        help='JSON file with orthogroup data')
    parser.add_argument('--output', required=True,
                        help='Output Newick with annotations')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
        filename="annotationscript.log",
        filemode="w"
    )

    # Load tree and orthogroup data
    tree = Phylo.read(args.tree, 'newick')
    og_data = json.load(open(args.og_json)).get('orthogroups', {})
    logging.info(f"Loaded tree with {len(tree.get_terminals())} leaves")
    logging.info(f"Processing {len(og_data)} orthogroups")

    # Iterate over each OG
    for og_id, info in og_data.items():
        members = set(info.get('char_enz', []) + info.get('unchar_enz', []))
        # Gather terminals present in the tree
        present_terms = [t for t in tree.get_terminals() if t.name in members]
        if not present_terms:
            continue
        # Find MRCA node
        try:
            mrca = tree.common_ancestor(present_terms)
        except Exception as e:
            logging.warning(f"Could not find MRCA for {og_id}: {e}")
            continue
        # Assess monophyly and log any outlier leaves
        clade_leaves = {leaf.name for leaf in mrca.get_terminals()}
        outliers = clade_leaves - members
        if outliers:
            logging.info(f"Group '{og_id}' is not monophyletic. Outlier leaves: {', '.join(sorted(outliers))}")
        else:
            logging.info(f"Group '{og_id}' is monophyletic.")
        # Label the node, preserving bootstrap values if present
        if mrca.name and mrca.name.isdigit():
            mrca.name = f"{og_id}_{mrca.name}"
        elif not mrca.name:
            mrca.name = og_id
    # Write the annotated tree
    Phylo.write(tree, args.output, 'newick')
    logging.info(f"Annotated tree written to {args.output}")

if __name__ == '__main__':
    main()
