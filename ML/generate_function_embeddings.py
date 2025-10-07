#!/usr/bin/env python3
"""
generate_function_embeddings.py

Generate function annotations and pooled logits for every structure present in
a structured dataset directory. Expects each FASTA ID subdirectory to contain a
`structure_file/` folder with one PDB file and writes function tokens, logits,
and summary statistics into an `embeddings/` folder alongside a run log.

Usage example:
    python ML/generate_function_embeddings.py \
      --structures_dir structure/structures \
      --person NS \
      --device cuda
"""
import os
import sys
import json
import time
import argparse
import torch
import huggingface_hub
import numpy as np

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig, LogitsConfig, ESM3InferenceClient
from esm.utils.structure.protein_chain import ProteinChain
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise RuntimeError("HF_TOKEN not found; make sure .env exists")

# Configuration for extracting function logits
EMBEDDING_CONFIG = LogitsConfig(
    sequence=True,
    function=True,            # Request raw function logits
    return_embeddings=True,   # Include embeddings in output
    return_hidden_states=True # Include hidden states for pooling
)

try:
    # Attempt to load the model to determine if it exists locally
    model = None
    model = ESM3.from_pretrained("esm3-open").to("cpu")
    print("ESM3InferenceClient initialized locally.")
except FileNotFoundError:
    # If the model is not cached locally, prompt for download
    print("Model is not found locally. Downloading now!")
    # Authenticate with Hugging Face
    huggingface_hub.login(token=HF_TOKEN, add_to_git_credential=False)
    # Initialize the esm3-open model
    model: ESM3InferenceClient = ESM3.from_pretrained("esm3-open").to("mps")  # Use 'cuda' or 'cpu' if applicable
    print("ESM3-open model initialized successfully!")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--structures_dir", required=True,
                   help="Root folder that contains one subdirectory per FASTA ID, each holding structure files.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("-p", "--person", required=True,
                   help="Initials or name of the person running the script")
    # You could add flags like --per_residue vs. --pooled, etc.
    return p.parse_args()

def main():
    args = parse_args()
    
    person = args.person
    generated_ids = []

    #load_dotenv()
    HF_TOKEN = os.getenv("HF_TOKEN")
    if HF_TOKEN is None:
        raise RuntimeError("HF_TOKEN not found; make sure .env exists")

    # 1) Load the ESM model
    try:
        # Attempt to load the model to determine if it exists locally
        model = ESM3.from_pretrained("esm3-open").to("cpu")
        print("ESM3-open model initialized locally!")
    except FileNotFoundError:
        # If the model is not cached locally, prompt for download
        print("Model is not found locally. Downloading now...")
        # Authenticate with Hugging Face
        huggingface_hub.login(token=HF_TOKEN, add_to_git_credential=False)
        # Initialize the esm3-open model
        model: ESM3InferenceClient = ESM3.from_pretrained("esm3-open").to("cpu")  # Use 'cuda' 'mps' or 'cpu' if applicable
        print("ESM3-open model initialized successfully!")

    #print("Loading ESM model...")
    #client: ESM3InferenceClient = ESM3InferenceClient.from_pretrained("esm3-open").to(args.device)
    model.eval()

    # 2) Walk through each subfolder under structures_dir/

    for fasta_id in sorted(os.listdir(args.structures_dir)):
        # Only process the first 5 subfolders
        #all_ids = sorted([d for d in os.listdir(args.structures_dir) if os.path.isdir(os.path.join(args.structures_dir, d))])
        #for fasta_id in all_ids[:7]:

        subfolder = os.path.join(args.structures_dir, fasta_id)
        if not os.path.isdir(subfolder):
            continue

        # Within each enzyme folder, look inside the "structure_file" subdirectory
        struct_folder = os.path.join(subfolder, "structure_file")
        if not os.path.isdir(struct_folder):
            print(f"[WARNING] no structure_file folder in {subfolder}, skipping.")
            continue

        # Assume exactly one structure file (PDB or CIF) in structure_file
        struct_file = None
        for fname in os.listdir(struct_folder):
            if fname.endswith(".pdb"):
                struct_file = os.path.join(struct_folder, fname)
                break
        if struct_file is None:
            print(f"[WARNING] no PDB file found in {struct_folder}, skipping.")
            continue

        # 3) Load protein from structure
        try:
            chain = None
            chain = ProteinChain.from_pdb(struct_file)
            if chain:
                protein = ESMProtein.from_protein_chain(chain)
                protein.function_annotations = None  # Clear function annotations if present
                print("Protein loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Could not parse structure {struct_file}: {e}")
            continue

        # 4) Compute embedding
        with torch.no_grad():
            sequence_length = len(protein.sequence)  # Length of the protein sequence
            num_steps = 1 # max(1, int(sequence_length / 64))  # Dynamically determine num_steps
            print(f"Function prediction will use {num_steps} steps based on sequence length.")

            generation_config = GenerationConfig(
                track="function", schedule="cosine", strategy="entropy", num_steps=num_steps
            )

            protein_with_function = model.generate(protein, generation_config)
            # Emit raw function tokens to a text file for later reference
            tokens_folder = os.path.join(subfolder, "embeddings")
            os.makedirs(tokens_folder, exist_ok=True)
            tokens_path = os.path.join(tokens_folder, f"{fasta_id}_function_tokens.txt")
            with open(tokens_path, "w") as tf:
                if protein_with_function.function_annotations:
                    for annotation in protein_with_function.function_annotations:
                        tf.write(f"{annotation.label}\t{annotation.start}\t{annotation.end}\n")
                else:
                    tf.write("No function annotations predicted.\n")
            print(f"[INFO] Saved raw function tokens to {tokens_path}")
            # First encode the ESMProtein into a tensor and get function logits
            protein_tensor = model.encode(protein_with_function)
            logits_output = model.logits(protein_tensor, EMBEDDING_CONFIG)
            func_logits = logits_output.logits.function
            if func_logits is None:
                print(f"[WARNING] No function logits returned for {fasta_id}")
            else:
                # If logits are per-residue (2D), average over residues to get a single vector
                if func_logits.ndim == 2:
                    func_logits = func_logits.mean(dim=0)
                # Create an embeddings folder alongside "structure_file"
                embedding_folder = os.path.join(subfolder, "embeddings")
                os.makedirs(embedding_folder, exist_ok=True)

                # Compute some basic metrics on the logits before saving
                logits_array = func_logits.cpu().numpy()
                mean_val = float(logits_array.mean())
                std_val = float(logits_array.std())
                min_val = float(logits_array.min())
                max_val = float(logits_array.max())
                nan_count = int(np.isnan(logits_array).sum())
                shape = logits_array.shape

                # Print metrics to console
                print(f"[METRICS] {fasta_id}: shape={shape}, mean={mean_val:.4f}, std={std_val:.4f}, min={min_val:.4f}, max={max_val:.4f}, NaNs={nan_count}")
                # Append summary metrics to a log file
                log_path = os.path.join(embedding_folder, "embeddings_summary.log")
                with open(log_path, "a") as lf:
                    lf.write(f"{fasta_id}\tshape={shape}\tmean={mean_val:.4f}\tstd={std_val:.4f}\tmin={min_val:.4f}\tmax={max_val:.4f}\tNaNs={nan_count}\n")

                # Save the raw function logits tensor into embeddings folder
                out_path = os.path.join(embedding_folder, f"{fasta_id}_function_logits.pt")
                torch.save(func_logits.cpu(), out_path)
                print(f"[INFO] Saved function logits to {out_path}")
                generated_ids.append(fasta_id)
                # Write a brief methods description
                methods_path = os.path.join(embedding_folder, "METHODS.txt")
                if not os.path.exists(methods_path):
                    with open(methods_path, "w") as mf:
                        mf.write("This directory contains:\n")
                        mf.write(f" - {fasta_id}_function_tokens.txt: raw function annotation tokens per residue.\n")
                        mf.write(f" - {fasta_id}_function_logits.pt: raw function logits tensor (pooled if 2D).\n")
                        mf.write("\nGeneration details:\n")
                        mf.write("1. Generated function tokens by running `model.generate(...)` with a function track.\n")
                        mf.write("2. Converted the generated ESMProtein to a tensor via `model.encode(...)`.\n")
                        mf.write("3. Extracted raw logits using `model.logits(..., EMBEDDING_CONFIG)`.\n")
                        mf.write("4. If logits were 2D, averaged over residues to get a 1D vector.\n")
                        mf.write("5. Saved raw logits as a .pt file.\n")
                        mf.write("6. Recorded summary metrics (shape, mean, std, min, max, NaNs) in embeddings_summary.log.\n")
                    print(f"[INFO] Created methods file at {methods_path}")

        # 5) Save out embedding
        #embedding_folder = os.path.join(subfolder, "embedding")
        #os.makedirs(embedding_folder, exist_ok=True)
        #out_path = os.path.join(embedding_folder, f"{fasta_id}.pt")
        #print(f"  → Saved embedding to {out_path}")
        
    # Write JSON log of this run
    log_entry = {
        "generate_function_embeddings": {
            "time": datetime.utcnow().isoformat(),
            "person": person,
            "args": {
                "structures_dir": args.structures_dir
            },
            "generated_ids": generated_ids
        }
    }
    log_path = os.path.join(args.structures_dir, "generate_function_embeddings_log.json")
    with open(log_path, "w") as log_f:
        json.dump(log_entry, log_f, indent=2)
    print(f"[INFO] Wrote log to {log_path}")

    print("All done.")

if __name__ == "__main__":
    main()
