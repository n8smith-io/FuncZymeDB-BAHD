#!/usr/bin/env python3
"""
generate_function_and_residue_logits.py

Generate function and residue logits for all structures in a directory. Expects each FASTA ID subdirectory to contain a
`structure_file/` folder with one PDB file and writes function tokens, logits,
and summary statistics into an `esm_out/` folder alongside a run log.

Usage example:
    python ML/generate_function_and_residue_logits.py \
      --structures_dir structure/BAHDv7_struct \
      --fasta BAHDv7.pfam.fa \
      --person NS \
      --device cuda
"""
import os
import json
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
    function=True,                 # Request raw function logits
    residue_annotations=True,      # Request residue annotation logits
    return_embeddings=True,        # Include embeddings in output
    return_hidden_states=True      # Include hidden states for pooling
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
    p.add_argument("--fasta", required=True,
                   help="FASTA file containing sequences for the FASTA IDs in structures_dir.")
    p.add_argument("-p", "--person", required=True,
                   help="Initials or name of the person running the script")
    # You could add flags like --per_residue vs. --pooled, etc.
    return p.parse_args()

def load_fasta_sequences(fasta_path: str) -> dict:
    sequences = {}
    current_id = None
    chunks = []
    with open(fasta_path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(chunks)
                current_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if current_id is not None:
            sequences[current_id] = "".join(chunks)
    return sequences


def main():
    args = parse_args()
    
    person = args.person
    generated_ids = []
    sequences_by_id = load_fasta_sequences(args.fasta)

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

        if fasta_id not in sequences_by_id:
            print(f"[WARNING] no sequence found for {fasta_id} in {args.fasta}, skipping.")
            continue

        # 3) Load protein from structure
        try:
            chain = None
            chain = ProteinChain.from_pdb(struct_file)
            if chain:
                structure_protein = ESMProtein.from_protein_chain(chain)
                structure_protein.function_annotations = None  # Clear function annotations if present
                print("Protein loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Could not parse structure {struct_file}: {e}")
            continue

        # 4) Compute logits for structure and sequence inputs, each with two step counts
        with torch.no_grad():
            sequence_protein = ESMProtein(sequence=sequences_by_id[fasta_id])
            sequence_protein.function_annotations = None

            input_variants = [
                ("structure", structure_protein),
                ("sequence", sequence_protein),
            ]
            step_variants = [1, 10]

            for input_type, protein in input_variants:
                for num_steps in step_variants:
                    print(f"Function prediction will use {num_steps} steps for {fasta_id} ({input_type}).")

                    generation_config = GenerationConfig(
                        track="function", schedule="cosine", strategy="entropy", num_steps=num_steps
                    )

                    generation_start = datetime.utcnow()
                    protein_with_function = model.generate(protein, generation_config)
                    generation_end = datetime.utcnow()
                    generation_seconds = (generation_end - generation_start).total_seconds()

                    # Emit raw function tokens to a text file for later reference
                    embedding_folder = os.path.join(subfolder, "esm_out")
                    os.makedirs(embedding_folder, exist_ok=True)
                    tokens_path = os.path.join(
                        embedding_folder,
                        f"{fasta_id}_function_tokens_{input_type}_steps{num_steps}.txt"
                    )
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
                    func_logits = logits_output.logits.function if logits_output.logits else None
                    residue_logits = logits_output.residue_annotation_logits

                    log_path = os.path.join(embedding_folder, "esm_out.log")
                    with open(log_path, "a") as lf:
                        lf.write(
                            f"{fasta_id}\ttrack=function_generation_time"
                            f"\tinput={input_type}\tsteps={num_steps}\tseconds={generation_seconds:.4f}\n"
                        )

                    if func_logits is None:
                        print(f"[WARNING] No function logits returned for {fasta_id}")
                        continue

                    # Compute some basic metrics on the logits before saving
                    def summarise_tensor(name: str, tensor: torch.Tensor) -> str:
                        tensor_cpu = tensor.detach().cpu()
                        flat = tensor_cpu.numpy().reshape(-1)
                        mean_val = float(flat.mean())
                        std_val = float(flat.std())
                        min_val = float(flat.min())
                        max_val = float(flat.max())
                        nan_count = int(np.isnan(flat).sum())
                        shape = tuple(tensor_cpu.shape)
                        print(
                            f"[METRICS] {fasta_id} ({name}): shape={shape}, "
                            f"mean={mean_val:.4f}, std={std_val:.4f}, "
                            f"min={min_val:.4f}, max={max_val:.4f}, NaNs={nan_count}"
                        )
                        return (
                            f"{fasta_id}\ttrack={name}\tshape={shape}\tmean={mean_val:.4f}"
                            f"\tstd={std_val:.4f}\tmin={min_val:.4f}\tmax={max_val:.4f}"
                            f"\tNaNs={nan_count}\tinput={input_type}\tsteps={num_steps}"
                        )

                    summary_entries = [summarise_tensor("function", func_logits)]
                    if residue_logits is not None:
                        summary_entries.append(summarise_tensor("residue_annotations", residue_logits))

                    # Append summary metrics to a log file
                    with open(log_path, "a") as lf:
                        for entry in summary_entries:
                            lf.write(f"{entry}\n")

                    # Save the raw function logits tensor into esm_out folder
                    out_path = os.path.join(
                        embedding_folder,
                        f"{fasta_id}_function_logits_{input_type}_steps{num_steps}.pt"
                    )
                    torch.save(func_logits.detach().cpu(), out_path)
                    print(f"[INFO] Saved function logits to {out_path}")

                    if residue_logits is not None:
                        residue_path = os.path.join(
                            embedding_folder,
                            f"{fasta_id}_residue_annotation_logits_{input_type}_steps{num_steps}.pt"
                        )
                        torch.save(residue_logits.detach().cpu(), residue_path)
                        print(f"[INFO] Saved residue annotation logits to {residue_path}")

        generated_ids.append(fasta_id)

        # 5) Save out embedding
        #embedding_folder = os.path.join(subfolder, "embedding")
        #os.makedirs(embedding_folder, exist_ok=True)
        #out_path = os.path.join(embedding_folder, f"{fasta_id}.pt")
        #print(f"  → Saved embedding to {out_path}")
        
    # Write JSON log of this run
    log_entry = {
        "generate_function_and_residue_logits": {
            "time": datetime.utcnow().isoformat(),
            "person": person,
            "args": {
                "structures_dir": args.structures_dir,
                "fasta": args.fasta
            },
            "generated_ids": generated_ids
        }
    }
    log_path = os.path.join(args.structures_dir, "generate_function_and_residue_logits_log.json")
    with open(log_path, "w") as log_f:
        json.dump(log_entry, log_f, indent=2)
    print(f"[INFO] Wrote log to {log_path}")

    print("All done.")

if __name__ == "__main__":
    main()
