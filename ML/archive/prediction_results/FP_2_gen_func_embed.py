#!/usr/bin/env python3
"""
FP_2_gen_func_embed.py

Generate function embeddings for each structure in a directory tree:

  1. Walk through subfolders of a structures root (one folder per FASTA ID).
  2. Load the first PDB file found in each folder.
  3. Build an ESMProtein, clear any existing annotations.
  4. Run `model.generate(..., track="function")` to get function tokens.
  5. Encode and extract raw function logits (per residue or pooled).
  6. Pool per‐residue logits by mean across sequence positions if needed.
  7. Save tokens, pooled logits tensor, and summary metrics.
  8. Record both a prediction log and a run‐level JSON log.

Usage:
    python ML/prediction_results/FP_2_gen_func_embed.py \
      --structures_dir ML/prediction_results/structures \
      --person NS \
      --prediction_log ML/prediction_results/Slyc_don_pred.log \
      --device cuda

"""

import os
import Bio
import json
import argparse
import torch
import huggingface_hub
import numpy as np

from dotenv import load_dotenv
load_dotenv()

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig, LogitsConfig, ESM3InferenceClient
from esm.utils.structure.protein_chain import ProteinChain
from datetime import datetime

# Configuration for extracting function logits
EMBEDDING_CONFIG = LogitsConfig(
    sequence=True,
    function=True,            # Request raw function logits
    return_embeddings=True,   # Include embeddings in output
    return_hidden_states=True # Include hidden states for pooling
)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--structures_dir", required=True,
        help="Root folder that contains one subdirectory per FASTA ID, each holding PDB files."
    )
    p.add_argument(
        "-p", "--person", required=True,
        help="Initials or name of the person running the script"
    )
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device for model inference"
    )
    p.add_argument(
        "--prediction_log", default=None,
        help="Path to write a prediction log (one line per entry). Defaults to 'prediction.log' in the current working directory."
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Determine prediction log file
    if args.prediction_log:
        pred_log = args.prediction_log
    else:
        pred_log = os.path.join(os.getcwd(), "prediction.log")

    person = args.person
    generated_ids = []

    HF_TOKEN = os.getenv("HF_TOKEN")
    if HF_TOKEN is None:
        raise RuntimeError("HF_TOKEN not found; make sure .env exists")

    # 1) Load the ESM model (fallback to download if not cached)
    try:
        model = ESM3.from_pretrained("esm3-open").to(args.device)
        print("ESM3-open model initialized locally.")
    except FileNotFoundError:
        print("Model not found locally—downloading now.")
        huggingface_hub.login(token=HF_TOKEN, add_to_git_credential=False)
        model: ESM3InferenceClient = ESM3.from_pretrained("esm3-open").to(args.device)
        print("ESM3-open model initialized successfully!")

    model.eval()

    # 2) Iterate over each FASTA ID folder
    for fasta_id in sorted(os.listdir(args.structures_dir)):
        subfolder = os.path.join(args.structures_dir, fasta_id)
        if not os.path.isdir(subfolder):
            continue

        # Look for a PDB in the structure_file subdir
        struct_folder = os.path.join(subfolder, "structure_file")
        if not os.path.isdir(struct_folder):
            print(f"[WARNING] no structure_file folder in {subfolder}, skipping.")
            continue

        struct_file = next(
            (os.path.join(struct_folder, f) for f in os.listdir(struct_folder) if f.endswith(".pdb")),
            None
        )
        if struct_file is None:
            print(f"[WARNING] no PDB file found in {struct_folder}, skipping.")
            continue

        # 3) Load chain and convert to ESMProtein
        try:
            chain = ProteinChain.from_pdb(struct_file)
            protein = ESMProtein.from_protein_chain(chain)
            protein.function_annotations = None
            print(f"[INFO] Loaded structure for {fasta_id}.")
        except Exception as e:
            print(f"[ERROR] Could not parse structure {struct_file}: {e}")
            continue

        # 4) Generate function tokens and logits
        with torch.no_grad():
            seq_len = len(protein.sequence)
            num_steps = 1  # fixed number of steps
            print(f"[INFO] Generating function tokens for {fasta_id} ({num_steps} step)...")

            gen_cfg = GenerationConfig(
                track="function", schedule="cosine", strategy="entropy", num_steps=num_steps
            )
            pwf = model.generate(protein, gen_cfg)

            # Save raw tokens
            emb_dir = os.path.join(subfolder, "embeddings")
            os.makedirs(emb_dir, exist_ok=True)
            tok_path = os.path.join(emb_dir, f"{fasta_id}_function_tokens.txt")
            with open(tok_path, "w") as tf:
                if pwf.function_annotations:
                    for ann in pwf.function_annotations:
                        tf.write(f"{ann.label}\t{ann.start}\t{ann.end}\n")
                else:
                    tf.write("No function annotations predicted.\n")
            print(f"[INFO] Saved function tokens → {tok_path}")

            # Encode and extract logits
            prot_tensor = model.encode(pwf)
            logits_out = model.logits(prot_tensor, EMBEDDING_CONFIG)
            func_logits = logits_out.logits.function

            if func_logits is None:
                print(f"[WARNING] No function logits for {fasta_id}")
            else:
                # Pool per-residue logits by mean across positions
                if func_logits.ndim == 2:
                    func_logits = func_logits.mean(dim=0)

                # Prepare metrics
                arr = func_logits.cpu().numpy()
                mean_val  = float(arr.mean())
                std_val   = float(arr.std())
                min_val   = float(arr.min())
                max_val   = float(arr.max())
                nan_count = int(np.isnan(arr).sum())
                shape     = arr.shape

                print(f"[METRICS] {fasta_id}: shape={shape}, mean={mean_val:.4f}, std={std_val:.4f}, min={min_val:.4f}, max={max_val:.4f}, NaNs={nan_count}")

                # Append to embeddings summary log
                sum_log = os.path.join(emb_dir, "embeddings_summary.log")
                with open(sum_log, "a") as lf:
                    lf.write(f"{fasta_id}\tshape={shape}\tmean={mean_val:.4f}\tstd={std_val:.4f}\tmin={min_val:.4f}\tmax={max_val:.4f}\tNaNs={nan_count}\n")


                # Save the pooled logits tensor
                logits_path = os.path.join(emb_dir, f"{fasta_id}_function_logits.pt")
                torch.save(func_logits.cpu(), logits_path)
                print(f"[INFO] Saved function logits → {logits_path}")
                generated_ids.append(fasta_id)

                # Write or update METHODS.txt
                methods_path = os.path.join(emb_dir, "METHODS.txt")
                if not os.path.exists(methods_path):
                    with open(methods_path, "w") as mf:
                        mf.write("This directory contains:\n")
                        mf.write(f" - {fasta_id}_function_tokens.txt: raw function annotation tokens per residue.\n")
                        mf.write(f" - {fasta_id}_function_logits.pt: pooled function logits tensor.\n")
                        mf.write("\nGeneration details:\n")
                        mf.write("1. Generated function tokens via `model.generate(...)` with track=\"function\".\n")
                        mf.write("2. Encoded the resulting ESMProtein via `model.encode(...)`.\n")
                        mf.write("3. Extracted logits with `model.logits(..., EMBEDDING_CONFIG)`.\n")
                        mf.write("4. If logits were per-residue (2D), pooled by mean across residues to produce a single vector.\n")
                        mf.write("5. Saved pooled logits as a .pt file.\n")
                        mf.write("6. Recorded summary metrics (shape, mean, std, min, max, NaNs) in embeddings_summary.log.\n")
                    print(f"[INFO] Created METHODS.txt → {methods_path}")

    # Update prediction log using pipeline-style metadata merge
    try:
        with open(pred_log, 'r') as jf:
            db = json.load(jf)
    except Exception:
        db = {}
    db.setdefault('log', {})['FP_2_generate_funcion_embeddings'] = {
        'time': datetime.utcnow().isoformat(),
        'person': person,
        'args': {'structures_dir': args.structures_dir},
        'processed_ids': generated_ids
    }
    try:
        with open(pred_log, 'w') as jf:
            json.dump(db, jf, indent=2)
    except Exception as e:
        print(f"Warning: failed to write process metadata: {e}")
    else:
        print(f"[INFO] Updated prediction log → {pred_log}")

if __name__ == "__main__":
    main()
