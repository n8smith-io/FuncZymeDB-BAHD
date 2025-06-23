#!/usr/bin/env python3
"""
count_donor_label_counts.py

Count the number of enzymes labelled as:
  - aromatic only
  - aliphatic only
  - both
  - neither

Based on the cached embeddings and labels.

Usage:
    python ML/count_donor_label_counts.py --cache_file ML/cache.pt
"""

import argparse
import torch
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(
        description="Count enzyme labels (aromatic only, aliphatic only, both) from cache."
    )
    p.add_argument(
        "--cache_file",
        required=True,
        help="Path to cached tensors (should contain 'y_arom' and 'y_alip')."
    )
    return p.parse_args()

def load_labels(cache_file):
    data = torch.load(cache_file, map_location="cpu")
    if "y_arom" not in data or "y_alip" not in data:
        missing = {"y_arom", "y_alip"} - set(data.keys())
        raise KeyError(f"Cache missing required label keys: {missing}")
    y_ar = data["y_arom"].cpu().numpy().astype(int)
    y_al = data["y_alip"].cpu().numpy().astype(int)
    return y_ar, y_al

def main():
    args = parse_args()
    y_ar, y_al = load_labels(args.cache_file)

    # compute counts
    aromatic_only  = int(np.sum((y_ar == 1) & (y_al == 0)))
    aliphatic_only = int(np.sum((y_al == 1) & (y_ar == 0)))
    both           = int(np.sum((y_ar == 1) & (y_al == 1)))
    neither        = int(np.sum((y_ar == 0) & (y_al == 0)))
    total          = len(y_ar)

    print(f"Label counts (out of {total} enzymes):")
    print(f"  Aromatic only:   {aromatic_only}")
    print(f"  Aliphatic only:  {aliphatic_only}")
    print(f"  Both:            {both}")
    print(f"  Neither:         {neither}")

if __name__ == "__main__":
    main()
