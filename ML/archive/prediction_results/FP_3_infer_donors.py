#!/usr/bin/env python3
"""
FP_3_infer_donors.py

Given a directory of enzyme embeddings (structure/structures/<fasta_id>/embeddings/*.pt)
and two pretrained logistic regression pickles (aliphatic & aromatic),
predict donor status for each enzyme and save to a TSV.

Usage:
    python ML/prediction_results/FP_3_infer_donors.py \
      --structures_dir ML/prediction_results/Slyc_structures \
      --model_aliphatic ML/training_results/mp_logistic_l2_model_aliphatic.pkl \
      --model_aromatic  ML/training_results/mp_logistic_l2_model_aromatic.pkl \
      --person "NS" \
      --log_file ML/prediction_results/Slyc_don_pred.log \
      --results_dir ML/prediction_results
"""

import os
import argparse
import datetime
import pickle
import torch
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(description="Infer aromatic & aliphatic donors")
    p.add_argument("--structures_dir", required=True,
                   help="Top-level folder: <structures_dir>/<fasta_id>/embeddings/*.pt")
    p.add_argument("--model_aliphatic", required=True,
                   help="Pickle file for aliphatic donor logistic model")
    p.add_argument("--model_aromatic", required=True,
                   help="Pickle file for aromatic donor logistic model")
    p.add_argument("--person", required=True,
                   help="Name of person running this inference")
    p.add_argument("--log_file", required=True,
                   help="Path to append a human-readable run log")
    p.add_argument("--results_dir", required=True,
                   help="Directory to write predictions.tsv")
    return p.parse_args()

def find_fasta_with_logits(structures_dir):
    """Return sorted list of fasta_ids under `structures_dir` that have a _function_logits.pt."""
    fasta_ids = []
    for entry in os.listdir(structures_dir):
        sub = os.path.join(structures_dir, entry)
        embd = os.path.join(sub, "embeddings")
        if os.path.isdir(embd) and f"{entry}_function_logits.pt" in os.listdir(embd):
            fasta_ids.append(entry)
    return sorted(fasta_ids)

def load_mean_pooled(structures_dir, fasta_id):
    """Load mean-pooled [1×seq×depth×hidden] → [hidden] vector for fasta_id."""
    path = os.path.join(structures_dir, fasta_id, "embeddings", f"{fasta_id}_function_logits.pt")
    raw = torch.load(path, map_location="cpu")   # [1, seq_len, 8, 260]
    mean_feat = raw.mean(dim=(1,2)).squeeze(0)   # [260]
    return mean_feat.numpy()

def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    # 1) Load models
    with open(args.model_aliphatic, "rb") as f:
        model_al = pickle.load(f)
    with open(args.model_aromatic,  "rb") as f:
        model_ar = pickle.load(f)

    # 2) Find all fasta_ids
    fasta_list = find_fasta_with_logits(args.structures_dir)
    if not fasta_list:
        raise RuntimeError(f"No embeddings found under {args.structures_dir}")

    # 3) Predict for each
    out_tsv = os.path.join(args.results_dir, "predictions.tsv")
    with open(out_tsv, "w") as out:
        out.write("fasta_id\taliphatic\tali_prob\taromatic\taro_prob\n")
        for fid in fasta_list:
            feat = load_mean_pooled(args.structures_dir, fid).reshape(1, -1)
            ali_prob = model_al.predict_proba(feat)[0, 1]
            pred_al = int(ali_prob >= 0.5)
            aro_prob = model_ar.predict_proba(feat)[0, 1]
            pred_ar = int(aro_prob >= 0.5)
            out.write(f"{fid}\t{pred_al}\t{ali_prob:.5f}\t{pred_ar}\t{aro_prob:.5f}\n")

    # 4) Append a run‐summary to log
    now = datetime.datetime.now().isoformat(sep=" ", timespec="seconds")
    with open(args.log_file, "a") as lg:
        lg.write(f"{now}\t{args.person}\tinferred {len(fasta_list)} enzymes"
                 f"\n  → predictions written to: {out_tsv}\n")

    print(f"[INFO] Done: wrote {len(fasta_list)} predictions to {out_tsv}")

if __name__ == "__main__":
    main()
