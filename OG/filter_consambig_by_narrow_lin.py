#!/usr/bin/env python3
"""
Filter ambiguous-consensus FASTA to include only target orthogroups.

Inputs:
  --input_fasta       FASTA of ambiguous-consensus sequences (one per OG)
  --og_json           JSON file with orthogroup assignments
  --narrowest_cutoff  Taxonomic level cutoff for "very narrow" OGs
                      (e.g. species, genus, family)
  --output_fasta      Path to write the filtered FASTA

Example usage:
  python OG/filter_consambig_by_narrow_lin.py \
    --input_fasta OG/BAHD_OG_consambig.fasta \
    --og_json OG/BAHDv5_orthology_db.json \
    --narrowest_cutoff clade4 \
    --output_fasta OG/BAHD_OG_consambig_broad_lin.fasta
"""
import argparse
import json
import logging
from Bio import SeqIO

def parse_args():
    p = argparse.ArgumentParser(
        description="Select OGs with char enzymes or broad-lineage OGs, and dump their consensus sequences"
    )
    p.add_argument('--input_fasta',      required=True, help='FASTA of ambiguous-consensus sequences (one per OG)')
    p.add_argument('--og_json',          required=True, help='JSON file with orthogroup data')
    p.add_argument('--narrowest_cutoff', default='genus',
                   help='Taxonomic level at or narrower than which OGs are "narrow" (species, genus, etc.)')
    p.add_argument('--output_fasta',     required=True, help='Output FASTA of filtered consensus sequences')
    return p.parse_args()

def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    cons_seqs = {rec.id: rec for rec in SeqIO.parse(args.input_fasta, 'fasta')}
    logging.info(f"Loaded {len(cons_seqs)} consensus sequences from {args.input_fasta}")

    # Define the full hierarchy of lineage levels
    lineage_levels = [
        'species', 'genus', 'family', 'order',
        'clade1', 'clade2', 'clade3', 'clade4',
        'clade5', 'clade6', 'clade7', 'clade8'
    ]
    cutoff = args.narrowest_cutoff.lower()
    if cutoff not in lineage_levels:
        logging.error(f"cutoff '{args.narrowest_cutoff}' not in known levels {lineage_levels}")
        return
    # OGs whose narrowest_lineage level is *narrower or equal* than cutoff are "narrow"
    cutoff_idx = lineage_levels.index(cutoff)
    narrow_levels = set(lineage_levels[:cutoff_idx + 1])

    # Load orthogroups
    with open(args.og_json) as jf:
        og_data = json.load(jf).get('orthogroups', {})
    logging.info(f"Loaded {len(og_data)} OG entries from JSON")

    selected_ogs = set()
    for og_id, info in og_data.items():
        chars   = info.get('char_enz', [])
        unchars = info.get('unchar_enz', [])
        narrow  = info.get('narrowest_lineage', '')

        # Determine actual level of narrowest_lineage
        lvl = None
        for L, names in info.get('lineages', {}).items():
            if narrow in names:
                lvl = L.lower()
                break

        # Decide inclusion: characterized OR broad lineage
        is_char  = bool(chars)
        is_broad = (not is_char and lvl not in narrow_levels)
        if is_char or is_broad:
            selected_ogs.add(og_id)
            logging.info(f"Including OG {og_id} (chars={len(chars)}, broad={is_broad})")
        else:
            logging.debug(f"Skipping OG {og_id} (chars={len(chars)}, narrow lvl={lvl})")

    logging.info(f"Total OGs selected: {len(selected_ogs)}")

    # Write out the filtered consensus FASTA
    with open(args.output_fasta, 'w') as outfh:
        for og_id in selected_ogs:
            rec = cons_seqs.get(og_id)
            if rec is None:
                logging.warning(f"OG ID {og_id} not found in consensus FASTA!")
                continue
            SeqIO.write(rec, outfh, 'fasta')

    logging.info(f"Wrote filtered consensus sequences to {args.output_fasta}")
    logging.info("Next: run MAFFT on this FASTA to produce a single MSA, then feed to IQ-TREE2.")

if __name__ == '__main__':
    main()
