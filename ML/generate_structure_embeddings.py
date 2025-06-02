#!/usr/bin/env python3
import os
import sys
import json
import argparse
import torch
import numpy as np

from esm.models.esm3 import ESM3
from esm.sdk.api import ESM3InferenceClient, ESMProtein
from esm.utils.structure.protein_chain import ProteinChain

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--structures_dir", required=True,
                   help="Root folder that contains one subdirectory per FASTA ID, each holding structure files.")
    p.add_argument("--embeddings_dir", required=True,
                   help="Where to write out .pt (or .npy) files; will create if necessary.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # You could add flags like --per_residue vs. --pooled, etc.
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.embeddings_dir, exist_ok=True)

    # 1) Load the ESM model once
    print("Loading ESM model...")
    client: ESM3InferenceClient = ESM3InferenceClient.from_pretrained("esm3-open").to(args.device)
    client.eval()

    # 2) Walk through each subfolder under structures_dir/
    for fasta_id in sorted(os.listdir(args.structures_dir)):
        subfolder = os.path.join(args.structures_dir, fasta_id)
        if not os.path.isdir(subfolder):
            continue

        # Assume exactly one structure file per FASTA ID; or pick the first .pdb/.cif
        struct_file = None
        for fname in os.listdir(subfolder):
            if fname.endswith(".pdb") or fname.endswith(".cif"):
                struct_file = os.path.join(subfolder, fname)
                break
        if struct_file is None:
            print(f"[WARNING] no PDB/CIF found in {subfolder}, skipping.")
            continue

        # 3) Extract sequence from structure
        try:
            chain = ProteinChain.from_pdb(struct_file)
            protein = ESMProtein.from_protein_chain(chain)
        except Exception as e:
            print(f"[ERROR] Could not parse structure {struct_file}: {e}")
            continue

        # 4) Compute embedding
        with torch.no_grad():
            # Example: per-residue
            result = client.embed_protein(protein, return_per_residue=True)
            # If your notebook used client.generate_protein_sequence() or similar, replicate that here.
            # Assume `result["representations"]["final_layer"]` holds a [L, D] tensor on CPU or GPU.
            rep_tensor = result["representations"]["final_layer"].cpu()

        # 5) Save out embedding
        out_path = os.path.join(args.embeddings_dir, f"{fasta_id}.pt")
        torch.save({
            "fasta_id": fasta_id,
            "uniprot_id": protein.metadata.get("uniprotId", None),
            "structure_file": os.path.basename(struct_file),
            "timestamp": time.time(),
            "representations": rep_tensor,   # shape [L, D]
        }, out_path)
        print(f"  → Saved embedding to {out_path}")

    print("All done.")

if __name__ == "__main__":
    main()
