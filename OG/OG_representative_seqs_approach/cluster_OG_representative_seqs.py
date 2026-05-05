#!/usr/bin/env python3
"""
Select representative sequences per orthogroup by clustering within groups.

Inputs:
  - char_fasta: FASTA of functionally characterized enzyme sequences
  - unchar_fasta: FASTA of uncharacterized enzyme sequences
  - og_json: JSON file with orthogroup assignments
  - identity: clustering identity threshold (default 0.95)
  - narrow_tsv: output TSV for "very narrow" orthogroups (species/genus)
  - broad_tsv: output TSV for OGs with narrowest lineage broader than cutoff (passing cutoff)
  - max_reps: maximum number of representative sequences per orthogroup (default 5)
  - output_fasta: FASTA of representative sequences for all selected OGs

Usage:
  python OG/OG_representative_seqs_approach/cluster_OG_representative_seqs.py \
      --char_fasta BAHDv5.pfam.fasta \
      --unchar_fasta /local/storage/nate/0_BAHD_data/0_BAHD_2025/OG_analysis/BLAST_DB_all_unchar_BAHD/all_unchar_BAHD.fasta \
      --og_json OG/BAHDv5_orthology_db.json \
      --identity 0.80 \
      --narrowest_cutoff clade4 \
      --narrow_tsv OG/narrow_BAHD_OGs.tsv \
      --broad_tsv OG/broad_BAHD_OGs.tsv \
      --max_reps 5 \
      --output_fasta OG/BAHD_represent_OG_seqs.fasta
"""
import argparse
import json
import os
import subprocess
tempfile = __import__('tempfile')
from Bio import SeqIO
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def kmer_set(seq, k=5):
    """Return set of k-mer strings for a Biopython Seq object."""
    return {str(seq[i:i+k]) for i in range(len(seq) - k + 1)}

def jaccard_dist(set1, set2):
    """Compute Jaccard distance between two sets."""
    if not set1 or not set2:
        return 1.0
    return 1 - (len(set1 & set2) / len(set1 | set2))

def pick_diverse(records, max_r, k=5):
    """
    Greedy selection of max_r records to maximize diversity based on k-mer Jaccard distance.
    """
    # Precompute k-mer sets
    ksets = [kmer_set(rec.seq, k) for rec in records]
    selected = [records[0]]
    selected_idx = {0}
    # Iteratively add the record farthest from current selection
    while len(selected) < max_r and len(selected_idx) < len(records):
        best_idx = None
        best_score = -1.0
        for idx, ks in enumerate(ksets):
            if idx in selected_idx:
                continue
            # compute minimum distance to any already selected
            min_dist = min(jaccard_dist(ks, ksets[i]) for i in selected_idx)
            if min_dist > best_score:
                best_score = min_dist
                best_idx = idx
        selected.append(records[best_idx])
        selected_idx.add(best_idx)
    return selected

def parse_args():
    p = argparse.ArgumentParser(description="Cluster sequences per orthogroup and select representatives.")
    p.add_argument('--char_fasta', required=True, help='FASTA of characterized enzymes')
    p.add_argument('--unchar_fasta', required=True, help='FASTA of uncharacterized enzymes')
    p.add_argument('--og_json', required=True, help='JSON file with orthogroup data')
    p.add_argument('--identity', type=float, default=0.95, help='Clustering identity threshold')
    p.add_argument('--narrowest_cutoff', default='genus', help='Taxonomic level cutoff for very narrow OGs (e.g. species, genus, family)')
    p.add_argument('--max_reps', type=int, default=5, help='Maximum number of representative sequences per OG')
    p.add_argument('--narrow_tsv', required=True, help='Output TSV for very narrow OGs')
    p.add_argument('--broad_tsv', required=True, help='Output TSV for broad OGs passing cutoff')
    p.add_argument('--output_fasta', required=True, help='FASTA of representative sequences')
    return p.parse_args()


def load_fasta_dict(fasta_path):
    """Load FASTA into dict of SeqRecord by ID."""
    seqs = {rec.id: rec for rec in SeqIO.parse(fasta_path, 'fasta')}
    logging.info(f"Loaded {len(seqs)} sequences from {fasta_path}")
    return seqs


def cluster_fasta(input_fasta, output_fasta, identity):
    """Run CD-HIT on input_fasta to produce output_fasta with representatives."""
    cmd = [
        'cd-hit',
        '-i', input_fasta,
        '-o', output_fasta,
        '-c', str(identity),
        '-d', '0'
    ]
    logging.info(f"Clustering {input_fasta} -> {output_fasta} at identity {identity}")
    subprocess.run(cmd, check=True)
    reps = list(SeqIO.parse(output_fasta, 'fasta'))
    logging.info(f"  -> {len(reps)} representative(s) after clustering")
    return reps


def cluster_records(records, identity):
    """Cluster a list of SeqRecord objects by identity, return representatives."""
    if len(records) <= 1:
        return records
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_in = os.path.join(tmpdir, 'input.fa')
        temp_out = os.path.join(tmpdir, 'output.fa')
        SeqIO.write(records, temp_in, 'fasta')
        reps = cluster_fasta(temp_in, temp_out, identity)
    return reps


def main():
    args = parse_args()

    # Define hierarchy of lineage levels and compute narrow cutoff levels
    lineage_levels = ['species', 'genus', 'family', 'order',
                      'clade1', 'clade2', 'clade3', 'clade4',
                      'clade5', 'clade6', 'clade7', 'clade8']
    cutoff = args.narrowest_cutoff.lower()
    if cutoff not in lineage_levels:
        logging.error(f"narrowest_cutoff '{args.narrowest_cutoff}' not recognized; must be one of {lineage_levels}")
        exit(1)
    cutoff_index = lineage_levels.index(cutoff)
    narrow_levels = lineage_levels[:cutoff_index + 1]

    # Prepare summary tracking for representative counts
    rep_counts = {}
    char_ogs = []
    unchar_ogs = []

    # Load data
    char_seqs = load_fasta_dict(args.char_fasta)
    unchar_seqs = load_fasta_dict(args.unchar_fasta)
    with open(args.og_json) as f:
        og_data = json.load(f).get('orthogroups', {})
    logging.info(f"Loaded {len(og_data)} orthogroups from JSON")

    # Prepare outputs
    representative_records = []
    narrow_out = open(args.narrow_tsv, 'w')
    narrow_out.write('OG\tnarrowest_lineage\tsequences\n')
    broad_out = open(args.broad_tsv, 'w')
    broad_out.write('OG\tnarrowest_lineage\tsequences\n')

    # Iterate orthogroups
    for og, info in og_data.items():
        chars = info.get('char_enz', [])
        unchars = info.get('unchar_enz', [])
        narrow = info.get('narrowest_lineage', '')

        # Determine the taxonomic level for the narrowest lineage
        lineages = info.get('lineages', {})
        narrow_level = None
        for lvl, names in lineages.items():
            if narrow in names:
                narrow_level = lvl.lower()
                break

        # Case 1: OG has characterized enzymes
        if chars:
            # fetch SeqRecord objects
            recs = [char_seqs[s] for s in chars if s in char_seqs]
            if not recs:
                logging.warning(f"No characterized sequences found in FASTA for {og}")
                continue
            reps = cluster_records(recs, args.identity)
            # Enforce max representatives per OG with diverse sampling
            max_r = args.max_reps
            if max_r and len(reps) > max_r:
                total = len(reps)
                reps = pick_diverse(reps, max_r)
                logging.info(f"Selected {max_r} diverse representatives for {og} (from {total})")
            representative_records.extend(reps)
            rep_counts[og] = len(reps)
            char_ogs.append(og)

        # Case 2: no characterized, narrow lineage is species/genus/family etc.
        elif narrow_level in narrow_levels:
            seq_list = ';'.join(unchars)
            narrow_out.write(f"{og}\t{narrow}\t{seq_list}\n")

        # Case 3: uncharacterized with broader lineage
        else:
            # Log broad OGs passing cutoff
            recs = [unchar_seqs[s] for s in unchars if s in unchar_seqs]
            if not recs:
                logging.warning(f"No uncharacterized sequences found in FASTA for {og}")
                continue
            reps = cluster_records(recs, args.identity)
            # Enforce max representatives per OG with diverse sampling
            max_r = args.max_reps
            if max_r and len(reps) > max_r:
                total = len(reps)
                reps = pick_diverse(reps, max_r)
                logging.info(f"Selected {max_r} diverse representatives for {og} (from {total})")
            # Output broad representatives to TSV
            rep_ids = ';'.join(r.id for r in reps)
            broad_out.write(f"{og}\t{narrow}\t{rep_ids}\n")
            representative_records.extend(reps)
            rep_counts[og] = len(reps)
            unchar_ogs.append(og)

    narrow_out.close()
    logging.info(f"Wrote narrow-lineage OGs to {args.narrow_tsv}")
    broad_out.close()
    logging.info(f"Wrote broad-lineage OGs to {args.broad_tsv}")

    # Write final representatives FASTA
    SeqIO.write(representative_records, args.output_fasta, 'fasta')

    # Summary statistics
    num_char = len(char_ogs)
    total_char = sum(rep_counts[og] for og in char_ogs)
    avg_char = total_char / num_char if num_char else 0.0

    num_unchar = len(unchar_ogs)
    total_unchar = sum(rep_counts[og] for og in unchar_ogs)
    avg_unchar = total_unchar / num_unchar if num_unchar else 0.0

    logging.info(f"Characterized OGs: {num_char} OGs, {total_char} sequences total, average {avg_char:.2f} reps/OG")
    logging.info(f"Uncharacterized OGs: {num_unchar} OGs, {total_unchar} sequences total, average {avg_unchar:.2f} reps/OG")

    logging.info(f"Wrote {len(representative_records)} representative sequences to {args.output_fasta}")

if __name__ == '__main__':
    main()
