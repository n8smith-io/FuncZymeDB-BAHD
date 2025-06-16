#!/usr/bin/env python3
"""
Generate consensus sequences per orthologous group using MAFFT alignments and EMBOSS cons.

Inputs:
  - char_fasta: FASTA of functionally characterized enzyme sequences
  - unchar_fasta: FASTA of uncharacterized enzyme sequences
  - og_json: JSON file with orthogroup definitions
  - output_fasta: FASTA file for OG consensus sequences

Usage:
  python OG/make_OG_consensus_seqs.py \
    --char_fasta BAHDv5.pfam.fasta \
    --unchar_fasta /local/storage/nate/0_BAHD_data/0_BAHD_2025/OG_analysis/BLAST_DB_all_unchar_BAHD/all_unchar_BAHD.fasta \
    --og_json OG/BAHDv5_orthology_db.json \
    --msa_dir OG/OG_MSAs

"""
import argparse
import json
import logging
import os
import subprocess
import tempfile
import shutil
from Bio import SeqIO

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate consensus sequences per OG using MAFFT + EMBOSS cons"
    )
    p.add_argument('--char_fasta', required=True,
                   help='FASTA of characterized enzyme sequences')
    p.add_argument('--unchar_fasta', required=True,
                   help='FASTA of uncharacterized enzyme sequences')
    p.add_argument('--og_json', required=True,
                   help='JSON file with orthogroup assignments')
    p.add_argument('--output_fasta', required=True,
                   help='Output FASTA of OG consensus sequences')
    p.add_argument('--emboss_sif', default='/programs/EMBOSS/emboss.sif',
                   help='Path to EMBOSS Singularity image')
    p.add_argument('--mafft_cmd', default='/programs/mafft/bin/mafft',
                   help='MAFFT binary (must be in $PATH)')
    p.add_argument('--cons_datafile', default=None,
                   help='EMBOSS cons scoring matrix (e.g., EBLOSUM62 or EDNAFULL)')
    p.add_argument('--cons_plurality', type=float, default=None,
                   help='Plurality cutoff for EMBOSS cons (default: half total weight)')
    p.add_argument('--cons_identity', type=int, default=None,
                   help='Identity threshold for EMBOSS cons (default: 0)')
    p.add_argument('--cons_setcase', type=float, default=None,
                   help='Setcase threshold for EMBOSS cons')
    p.add_argument('--msa_dir', required=True,
                   help='Directory to write OG multiple sequence alignments')
    return p.parse_args()

def load_fasta_dict(path):
    seqs = {rec.id: rec for rec in SeqIO.parse(path, 'fasta')}
    logging.info(f"Loaded {len(seqs)} sequences from {path}")
    return seqs

def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format='%(levelname)s: %(message)s')

    os.makedirs(args.msa_dir, exist_ok=True)

    # Load sequences and orthogroups
    char_seqs   = load_fasta_dict(args.char_fasta)
    unchar_seqs = load_fasta_dict(args.unchar_fasta)
    with open(args.og_json) as jf:
        og_data = json.load(jf).get('orthogroups', {})
    logging.info(f"Loaded {len(og_data)} orthogroups from JSON")

    for og_id, info in og_data.items():
        # Gather all SeqRecord objects for this OG
        member_ids = info.get('char_enz', []) + info.get('unchar_enz', [])
        records = []
        for seq_id in member_ids:
            if seq_id in char_seqs:
                records.append(char_seqs[seq_id])
            elif seq_id in unchar_seqs:
                records.append(unchar_seqs[seq_id])
        if not records:
            logging.warning(f"No sequences found for {og_id}, skipping")
            continue

        # Align sequences to create MSA
        with tempfile.TemporaryDirectory() as td:
            fasta_in = os.path.join(td, f"{og_id}.fa")
            align_fa = os.path.join(td, f"{og_id}.aln.fa")

            # Write OG sequences to temporary FASTA
            SeqIO.write(records, fasta_in, 'fasta')

            if len(records) > 1:
                # Run MAFFT for alignment
                logging.info(f"Aligning OG {og_id} with MAFFT")
                with open(align_fa, 'w') as afh:
                    subprocess.run([args.mafft_cmd, '--auto', fasta_in],
                                   stdout=afh, check=True)
            else:
                # Single sequence: copy unaligned FASTA as MSA
                shutil.copy(fasta_in, align_fa)

            # Copy MSA to output directory
            dest = os.path.join(args.msa_dir, f"{og_id}.aln.fa")
            shutil.copy(align_fa, dest)
            logging.info(f"Wrote MSA for {og_id} to {dest}")

if __name__ == '__main__':
    main()
