#!/usr/bin/env python3
"""
generate_structure_embeddings.py

Generate ESM feature objects from structure files.
For each FASTA ID folder under --structures_dir, this script reads one PDB from
`structure_file/` and saves per-residue embedding features under
`esm_out_embeddings/`.

Models:
- ESM3 (`esm3-open`): structure-aware input via `ESMProtein.from_protein_chain(...)`
- ESMC (`esmc_600m`): sequence input derived from the parsed structure sequence

Artifacts:
- <fasta_id>_esm3_embedding_structure_steps1.pt
- <fasta_id>_esmc_embedding_sequence_steps1.pt
- esm_out_embeddings.log

Usage example:
    python ML/generate_structure_embeddings.py \
      --structures_dir structure/BAHDv7_struct \
      --person NS \
      --device cuda \
      --models esm3 esmc
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import huggingface_hub
import numpy as np
import torch
from dotenv import load_dotenv
from esm.models.esm3 import ESM3
from esm.models.esmc import ESMC
from esm.sdk.api import ESM3InferenceClient, ESMCInferenceClient, ESMProtein, LogitsConfig
from esm.utils.structure.protein_chain import ProteinChain

load_dotenv()

ESM3_FEATURE_CONFIG = LogitsConfig(sequence=True, return_embeddings=True)
ESMC_FEATURE_CONFIG = LogitsConfig(sequence=True, return_embeddings=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate structure-derived ESM embeddings and save under "
            "<fasta_id>/esm_out_embeddings/."
        )
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Root directory containing one subdirectory per FASTA ID.",
    )
    parser.add_argument(
        "-p",
        "--person",
        required=True,
        help="Initials or name of the person running the script.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for inference (cuda/cpu/mps).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["esm3", "esmc"],
        default=["esm3", "esmc"],
        help="Embedding models to run (default: esm3 esmc).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip per-model outputs that already exist.",
    )
    return parser.parse_args()


def resolve_device(requested_device: str) -> str:
    device = requested_device.strip().lower()
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARNING] CUDA requested but not available; falling back to CPU.")
        return "cpu"
    if device == "mps":
        mps_ok = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
        if not mps_ok:
            print("[WARNING] MPS requested but not available; falling back to CPU.")
            return "cpu"
    return device


def initialize_esm3(device: str) -> ESM3InferenceClient:
    hf_token = os.getenv("HF_TOKEN")
    if hf_token is None:
        raise RuntimeError("HF_TOKEN not found; make sure .env exists")

    try:
        model = ESM3.from_pretrained("esm3-open").to(device)
        print(f"[INFO] ESM3-open initialized on {device}.")
        return model
    except FileNotFoundError:
        print("[INFO] ESM3-open not found locally. Downloading...")
        huggingface_hub.login(token=hf_token, add_to_git_credential=False)
        model = ESM3.from_pretrained("esm3-open").to(device)
        print(f"[INFO] ESM3-open downloaded and initialized on {device}.")
        return model


def initialize_esmc(device: str) -> ESMCInferenceClient:
    hf_token = os.getenv("HF_TOKEN")
    if hf_token is None:
        raise RuntimeError("HF_TOKEN not found; make sure .env exists")

    try:
        model = ESMC.from_pretrained("esmc_600m").to(device)
        print(f"[INFO] ESMC (esmc_600m) initialized on {device}.")
        return model
    except FileNotFoundError:
        print("[INFO] ESMC (esmc_600m) not found locally. Downloading...")
        huggingface_hub.login(token=hf_token, add_to_git_credential=False)
        model = ESMC.from_pretrained("esmc_600m").to(device)
        print(f"[INFO] ESMC (esmc_600m) downloaded and initialized on {device}.")
        return model


def select_structure_file(struct_folder: str) -> Optional[str]:
    if not os.path.isdir(struct_folder):
        return None

    pdb_files = [
        fname for fname in os.listdir(struct_folder) if fname.lower().endswith(".pdb")
    ]
    if not pdb_files:
        return None

    def priority(name: str) -> tuple:
        lower = name.lower()
        if lower.startswith("af-"):
            return (0, name)
        if lower.startswith("swissmodel"):
            return (1, name)
        return (2, name)

    best = min(pdb_files, key=priority)
    return os.path.join(struct_folder, best)


def summarize_tensor(tensor: torch.Tensor) -> Dict[str, object]:
    tensor_cpu = tensor.detach().cpu()
    flat = tensor_cpu.numpy().reshape(-1)
    return {
        "shape": list(tensor_cpu.shape),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "nan_count": int(np.isnan(flat).sum()),
    }


def save_feature(feature_path: str, node_feature: torch.Tensor) -> None:
    torch.save(node_feature.detach().cpu(), feature_path)


def extract_esm3_feature(model: ESM3InferenceClient, protein_from_structure: ESMProtein) -> torch.Tensor:
    with torch.no_grad():
        protein_tensor = model.encode(protein_from_structure)
        logits_output = model.logits(protein_tensor, ESM3_FEATURE_CONFIG)
    if logits_output.embeddings is None:
        raise RuntimeError("ESM3 returned no embeddings")
    return logits_output.embeddings[0].detach().cpu()


def extract_esmc_feature(model: ESMCInferenceClient, sequence: str) -> torch.Tensor:
    with torch.no_grad():
        protein = ESMProtein(sequence=sequence)
        protein_tensor = model.encode(protein)
        logits_output = model.logits(protein_tensor, ESMC_FEATURE_CONFIG)
    if logits_output.embeddings is None:
        raise RuntimeError("ESMC returned no embeddings")
    return logits_output.embeddings[0].detach().cpu()


def main() -> None:
    args = parse_args()
    args.device = resolve_device(args.device)
    requested_models = list(dict.fromkeys(args.models))

    models: Dict[str, object] = {}
    if "esm3" in requested_models:
        models["esm3"] = initialize_esm3(args.device)
        models["esm3"].eval()
    if "esmc" in requested_models:
        models["esmc"] = initialize_esmc(args.device)
        models["esmc"].eval()

    generated_ids: List[str] = []
    skipped_ids: List[str] = []
    failures: List[Dict[str, str]] = []

    for fasta_id in sorted(os.listdir(args.structures_dir)):
        subfolder = os.path.join(args.structures_dir, fasta_id)
        if not os.path.isdir(subfolder):
            continue

        struct_folder = os.path.join(subfolder, "structure_file")
        struct_file = select_structure_file(struct_folder)
        if struct_file is None:
            msg = f"No PDB file found in {struct_folder}"
            print(f"[WARNING] {msg}, skipping {fasta_id}.")
            failures.append({"fasta_id": fasta_id, "model": "all", "error": msg})
            continue

        output_dir = os.path.join(subfolder, "esm_out_embeddings")
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, "esm_out_embeddings.log")

        try:
            chain = ProteinChain.from_pdb(struct_file)
            protein_from_structure = ESMProtein.from_protein_chain(chain)
            protein_from_structure.function_annotations = None
            sequence = protein_from_structure.sequence
            if not sequence:
                raise ValueError("Empty sequence after parsing structure")
        except Exception as exc:
            msg = f"Could not parse structure {struct_file}: {exc}"
            print(f"[ERROR] {msg}")
            failures.append({"fasta_id": fasta_id, "model": "all", "error": msg})
            continue

        processed_any = False

        if "esm3" in models:
            feature_path = os.path.join(output_dir, f"{fasta_id}_esm3_embedding_structure_steps1.pt")
            if args.skip_existing and os.path.exists(feature_path):
                print(f"[INFO] Skipping {fasta_id} esm3; file exists.")
                skipped_ids.append(f"{fasta_id}:esm3")
            else:
                try:
                    node_feature = extract_esm3_feature(models["esm3"], protein_from_structure)
                    save_feature(feature_path, node_feature)
                    stats = summarize_tensor(node_feature)
                    print(
                        f"[METRICS] {fasta_id} (esm3): shape={tuple(stats['shape'])}, "
                        f"mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
                        f"min={stats['min']:.4f}, max={stats['max']:.4f}, NaNs={stats['nan_count']}"
                    )
                    with open(log_path, "a", encoding="utf-8") as handle:
                        handle.write(
                            f"{fasta_id}\tmodel=esm3\ttrack=structure_esm_feature"
                            f"\tshape={tuple(stats['shape'])}"
                            f"\tmean={stats['mean']:.4f}\tstd={stats['std']:.4f}"
                            f"\tmin={stats['min']:.4f}\tmax={stats['max']:.4f}"
                            f"\tNaNs={stats['nan_count']}"
                            f"\tstructure_file={os.path.basename(struct_file)}\n"
                        )
                    processed_any = True
                except Exception as exc:
                    msg = f"ESM3 extraction failed: {exc}"
                    print(f"[ERROR] {fasta_id}: {msg}")
                    failures.append({"fasta_id": fasta_id, "model": "esm3", "error": msg})

        if "esmc" in models:
            feature_path = os.path.join(output_dir, f"{fasta_id}_esmc_embedding_sequence_steps1.pt")
            if args.skip_existing and os.path.exists(feature_path):
                print(f"[INFO] Skipping {fasta_id} esmc; file exists.")
                skipped_ids.append(f"{fasta_id}:esmc")
            else:
                try:
                    node_feature = extract_esmc_feature(models["esmc"], sequence)
                    save_feature(feature_path, node_feature)
                    stats = summarize_tensor(node_feature)
                    print(
                        f"[METRICS] {fasta_id} (esmc): shape={tuple(stats['shape'])}, "
                        f"mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
                        f"min={stats['min']:.4f}, max={stats['max']:.4f}, NaNs={stats['nan_count']}"
                    )
                    with open(log_path, "a", encoding="utf-8") as handle:
                        handle.write(
                            f"{fasta_id}\tmodel=esmc\ttrack=structure_sequence_esm_feature"
                            f"\tshape={tuple(stats['shape'])}"
                            f"\tmean={stats['mean']:.4f}\tstd={stats['std']:.4f}"
                            f"\tmin={stats['min']:.4f}\tmax={stats['max']:.4f}"
                            f"\tNaNs={stats['nan_count']}"
                            f"\tstructure_file={os.path.basename(struct_file)}\n"
                        )
                    processed_any = True
                except Exception as exc:
                    msg = f"ESMC extraction failed: {exc}"
                    print(f"[ERROR] {fasta_id}: {msg}")
                    failures.append({"fasta_id": fasta_id, "model": "esmc", "error": msg})

        if processed_any:
            generated_ids.append(fasta_id)

    log_entry = {
        "generate_structure_embeddings": {
            "time": datetime.utcnow().isoformat(),
            "person": args.person,
            "args": {
                "structures_dir": args.structures_dir,
                "device": args.device,
                "models": requested_models,
                "skip_existing": args.skip_existing,
            },
            "generated_ids": sorted(set(generated_ids)),
            "skipped_ids": skipped_ids,
            "failures": failures,
        }
    }

    run_log_path = os.path.join(args.structures_dir, "generate_structure_embeddings_log.json")
    with open(run_log_path, "w", encoding="utf-8") as log_f:
        json.dump(log_entry, log_f, indent=2)

    print(f"[INFO] Wrote run log to {run_log_path}")
    print("All done.")


if __name__ == "__main__":
    main()
