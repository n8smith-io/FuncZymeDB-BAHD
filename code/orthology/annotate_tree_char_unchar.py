

#!/usr/bin/env python3
"""
Annotate OG leaf labels in a Newick tree with characterization status,
shortening the OG IDs and appending _C (characterized) or _U (uncharacterized).

Example:
  OG0000137 -> OG_137_C
  OG0000042 -> OG_42_U

Usage:
  python code/orthology/annotate_tree_char_unchar.py \
    --tree data/orthology/BAHD_OG_consambig_broad_lin.msa.fasta.contree \
    --og_json data/orthology/BAHDv5_orthology_db.json \
    --output data/orthology/BAHD_OG_tidy.tree
"""
import argparse
import json
from Bio import Phylo

def parse_args():
    parser = argparse.ArgumentParser(
        description="Shorten OG IDs and annotate leaves as C (characterized) or U (uncharacterized)"
    )
    parser.add_argument('--tree',   required=True, help='Input Newick tree file')
    parser.add_argument('--og_json',required=True, help='Orthogroup JSON file')
    parser.add_argument('--output', required=True, help='Output Newick tree file')
    return parser.parse_args()

def main():
    args = parse_args()

    # Load orthogroup data
    with open(args.og_json) as f:
        og_data = json.load(f).get('orthogroups', {})

    # Read tree
    tree = Phylo.read(args.tree, 'newick')

    for leaf in tree.get_terminals():
        orig = leaf.name
        if not orig.startswith('OG'):
            continue

        # Extract numeric part and drop leading zeros
        num_part = orig[2:]
        try:
            num_str = str(int(num_part))
        except ValueError:
            # Fallback if non-numeric
            num_str = num_part.lstrip('0') or '0'

        # Determine characterization status
        info = og_data.get(orig, {})
        status = 'C' if info.get('char_enz') else 'U'

        # Construct new leaf name
        leaf.name = f"OG_{num_str}_{status}"

    # Write out the annotated tree
    Phylo.write(tree, args.output, 'newick')
    print(f"Annotated tree written to {args.output}")

if __name__ == '__main__':
    main()
