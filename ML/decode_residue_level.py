#!/usr/bin/env python3
"""
decode_residue_level.py

For each enzyme under <structures_dir>/<FASTA_ID>/embeddings, this script:
 1. Loads <FASTA_ID>_function_logits.pt  (shape: [1, L, 8, 260]) → squeezes to [L, 8, 260]
 2. Loads <FASTA_ID>_function_tokens.txt (a text file of shape [L, 8])
 3. Reads a JSON of L2‐penalty feature‐importance coefficients, which contains:
      "l2_coef_aromatic": { "0": 0.0, "1": 0.12, … },
      "l2_coef_aliphatic": { "0": 0.05, "1": 0.0, … }
    and extracts “nonzero dims” for each head (i.e. channels j where |coef| > 1e-6).
 4. For each “top dim j” in {aromatic, aliphatic}:
      • Computes per‐residue activation_j[i] = mean over 8 layers of logits[i, ℓ, j].
      • Sorts residues by activation_j descending and picks the top K indices.
      • For each of these top‐K residues, runs the ESM3 FunctionTokenDecoder on that residue’s 8 tokens → returns a list of function‐keyword labels.
 5. Emits a single JSON object mapping each enzyme_id → {
       "category":  "aromatic"  or  "aliphatic",
       "top_dims":  [j0, j1, …],
       "per_dim": {
         "j0": [
           { "residue_index": i0, "activation": a0, "keywords": [ … ] },
           { "residue_index": i1, … },
           …
         ],
         "j1": [ … ],
         …
       }
     }

Usage:
    python ML/decode_residue_level.py \
        --structures_dir   structure/structures \
        --feature_importance_json  ML/interpret_results/feature_importance_summary.json \
        --results_dir      ML/interpret_results \
        --device           cpu \
        --num_workers      8 \
        --top_dims         260 \
        (--top_k) \
        (--decode)

The output JSON is written to:
    <results_dir>/decode_summary.json

Requirements:
•  esm ≥3.0.0   (which provides:
     from esm.models.esm3 import FunctionTokenDecoder
     from esm.tokenization.function_tokenizer import InterProQuantizedTokenizer
  )
•  torch, numpy
"""

import os
import json
import torch
import argparse
import numpy as np
from pathlib import Path
import concurrent.futures
from threading import Lock

HF_TOKEN = os.getenv("HF_TOKEN")

# -----------------------------------------------------------------------------
#  A. IMPORTS
# -----------------------------------------------------------------------------

try:
    from esm.models.esm3 import ESM3, FunctionTokenDecoder
    from esm.tokenization.function_tokenizer import InterProQuantizedTokenizer
except ImportError as e:
    raise ImportError(
        "Could not import ESM3’s FunctionTokenDecoder or the InterProQuantizedTokenizer.\n"
        "Make sure you have installed the `esm` package (e.g. `pip install fair-esm`).\n"
        f"Original import error: {e}"
    )

# Add imports for huggingface_hub and ESM3InferenceClient at the top
from huggingface_hub import login
from esm.sdk.api import ESM3InferenceClient
from esm.pretrained import ESM3_function_decoder_v0
from esm.tokenization import get_esm3_model_tokenizers

# -----------------------------------------------------------------------------
#  B. HELPERS: FEATURE‐IMPORTANCE → “NONZERO” DIMENSIONS
# -----------------------------------------------------------------------------

def nonzero_dims(l1_dict: dict[str, float], tol: float = 1e-6) -> list[int]:
    """
    Given a mapping { "0": 0.0, "1": 0.12, "2": -0.05, … },
    return a sorted list of integer indices {1, 2, …} for which |coef| > tol.
    """
    out = []
    for k_str, coef in l1_dict.items():
        idx = int(k_str)
        if abs(coef) > tol:
            out.append(idx)
    return sorted(out)

# -----------------------------------------------------------------------------
#  C. CORE DECODING LOGIC FOR ONE ENZYME
# -----------------------------------------------------------------------------

def decode_one_enzyme(
    enzyme_id: str,
    top_dims: list[int],
    category: str,
    structures_dir: Path,
    device: torch.device,
    top_k: int,
    decode: bool,
    decoder,
    tokenizer: InterProQuantizedTokenizer,
    out_dict: dict,
):
    """
    For a single enzyme (enzyme_id), whose embeddings live in:
        <structures_dir>/<enzyme_id>/embeddings/

    1) Load <enzyme_id>_function_logits.pt → Tensor of shape [1, L, 8, 260], squeeze → [L, 8, 260]
    2) From that, infer predicted token IDs via argmax over dim=-1 → Tensor[L, 8]
    3) For each channel j in top_dims:
         • Compute per-residue activation_j[i] = mean over 8 layers of logits[i, :, j].
         • Take the top_k residues by activation.
         • Decode each residue’s 8‐token row via decoder.decode( … ) to get keywords.
    4) Fill out_dict[enzyme_id] with “category”, “top_dims”, and per‐dim decoding results.
    """

    emb_folder = structures_dir / enzyme_id / "embeddings"
    logits_path = emb_folder / f"{enzyme_id}_function_logits.pt"
    # (We no longer try to load or parse the *_function_tokens.txt file.)

    if not logits_path.is_file():
        return  # If there’s no logits file, skip.

    # 1) LOAD FUNCTION LOGITS
    data = torch.load(str(logits_path), map_location="cpu")
    if isinstance(data, dict) and "logits" in data:
        func_logits: torch.Tensor = data["logits"].squeeze(0).to(device)  # [L, 8, 260]
    else:
        func_logits = data.squeeze(0).to(device)  # [L, 8, 260]

    L = func_logits.shape[0]
    assert func_logits.ndim == 3 and func_logits.shape[1:] == (8, 260), (
        f"Unexpected shape for logits of {enzyme_id}: {func_logits.shape}"
    )

    # Clamp top_k to sequence length
    top_k = min(top_k, L)

    # 2) INFER FUNCTION TOKENS VIA ARGMAX (no need to read token txt)
    func_tokens: torch.Tensor = func_logits.argmax(dim=-1).long()  # [L, 8]

    # 3) INITIALIZE OUTPUT SLOT
    out_dict[enzyme_id] = {
        "category": category,
        "top_dims": top_dims,
        "per_dim": {},
    }

    # 4) FOR EACH “TOP DIM” j
    for j in top_dims:
        # 4.a) Gather this channel’s logits across layers → [L, 8]
        channel_logits: torch.Tensor = func_logits[:, :, j]  # [L, 8]

        # 4.b) Mean‐pool over the 8 layers to get a per‐residue score → [L]
        per_res_activations: torch.Tensor = channel_logits.mean(dim=1)  # [L]

        # 4.c) Move to NumPy and pick top_k residues
        activ_np = per_res_activations.detach().cpu().numpy()  # [L]
        top_indices = np.argsort(activ_np)[::-1][:top_k]      # indices of top_k residues
        top_scores  = activ_np[top_indices]

        decoded_list = []
        for residue_idx, score in zip(top_indices.tolist(), top_scores.tolist()):
            # 4.d) Get that residue’s 8-token IDs → shape [1, 8]
            single_tokens = func_tokens[residue_idx:residue_idx+1, :]  # [1, 8]

            # 4.e) Decode to keywords via FunctionTokenDecoder :
            if decode:
                with torch.no_grad():
                    decoded = decoder.decode(
                        single_tokens,           # [1, 8]
                        tokenizer,
                        decode_annotations=False,
                        decode_keywords=True,
                        keywords_threshold=0.5,
                    )
                # “decoded” is a dict, and “decoded['function_keywords']” is a list of objects with .label
                kw_labels = [entry.label for entry in decoded["function_keywords"]]
            else:
                kw_labels = []

            decoded_list.append({
                "residue_index": int(residue_idx),
                "activation": float(score),
                "keywords": kw_labels,
            })

        out_dict[enzyme_id]["per_dim"][str(j)] = decoded_list

    return


# -----------------------------------------------------------------------------
#  D. MAIN()
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Decode top‐activated residues for L₁‐selected channels "
                    "using ESM3’s FunctionTokenDecoder."
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        type=Path,
        help="Root folder containing enzyme subfolders, e.g. structure/structures",
    )
    parser.add_argument(
        "--feature_importance_json",
        required=True,
        type=Path,
        help="JSON file containing L₁ coefficients: l1_coef_aromatic, l1_coef_aliphatic",
    )
    parser.add_argument(
        "--results_dir",
        required=True,
        type=Path,
        help="Directory where decode_summary.json will be written",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10000,
        help="Number of top residues per channel to decode (default: 10000)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device string (e.g. 'cpu', 'cuda', or 'mps')",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of threads for parallel decoding (default: 1)",
    )
    parser.add_argument(
        "--top_dims",
        type=int,
        default=10,
        help="Number of top dimensions (by |coef|) to decode per head (default: 10)"
    )
    parser.add_argument(
        "--decode",
        action="store_true",
        help="If set, runs the decoding process; otherwise skips decoding."
    )

    args = parser.parse_args()

    structures_dir: Path = args.structures_dir
    fi_json: Path = args.feature_importance_json
    results_dir: Path = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    top_k: int = args.top_k
    num_workers: int = args.num_workers
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "mps" else "cpu")

    # 1) Verify inputs
    if not structures_dir.is_dir():
        parser.error(f"--structures_dir must be a directory; got {structures_dir!r}")
    if not fi_json.is_file():
        parser.error(f"--feature_importance_json must be a file; got {fi_json!r}")

    # 2) Load the feature‐importance JSON and compute top_dims (always, not just if decode)
    fi_data = json.loads(fi_json.read_text())
    if "l2_coef_aromatic" not in fi_data or "l2_coef_aliphatic" not in fi_data:
        parser.error(
            f"feature_importance_json must contain keys 'l2_coef_aromatic' and 'l2_coef_aliphatic'.\n"
            f"Found keys: {list(fi_data.keys())}"
        )

    # Load L2 coefficients
    l2_ar = fi_data["l2_coef_aromatic"]       # dict[str, float]
    l2_al = fi_data["l2_coef_aliphatic"]

    # Helper to pick top N dims by absolute coefficient
    def top_n_dims(l1_dict: dict[str, float], n: int) -> list[int]:
        sorted_dims = sorted(
            ((int(k), abs(v)) for k, v in l1_dict.items()),
            key=lambda tup: tup[1],
            reverse=True,
        )
        return [dim for dim, _ in sorted_dims[:n]]

    top_dims_aromatic = top_n_dims(l2_ar, args.top_dims)
    top_dims_aliphatic = top_n_dims(l2_al, args.top_dims)

    print(f"→ Top {args.top_dims} dims for aromatic head (by |coef|): {top_dims_aromatic}")
    print(f"→ Top {args.top_dims} dims for aliphatic head (by |coef|): {top_dims_aliphatic}")
    print(f"→ Final dims for aromatic decoding: {top_dims_aromatic}")
    print(f"→ Final dims for aliphatic decoding: {top_dims_aliphatic}")

    # Prepare list of enzyme decoding jobs
    jobs = []
    for category, dims in [("aromatic", top_dims_aromatic), ("aliphatic", top_dims_aliphatic)]:
        for subdir in sorted(structures_dir.iterdir()):
            if not subdir.is_dir():
                continue
            enzyme_id = subdir.name
            emb_dir = subdir / "embeddings"
            logits_file = emb_dir / f"{enzyme_id}_function_logits.pt"
            if not logits_file.is_file():
                continue
            jobs.append((enzyme_id, category, dims))
    # Thread-safe container for results (enzyme_id → {category: ...})
    summary = {}  # value is a dict mapping category (e.g. "aromatic", "aliphatic") to sub-blocks
    summary_lock = Lock()

    # Instantiate model/tokenizer/decoder only if decoding
    if args.decode:
        tokenizer = InterProQuantizedTokenizer()
        if HF_TOKEN is None:
            raise RuntimeError("HF_TOKEN not found; ensure .env has your Hugging Face token")
        try:
            model: ESM3InferenceClient = ESM3.from_pretrained("esm3-open").to(device)
        except FileNotFoundError:
            print("Model not found locally; logging in and downloading...")
            login(token=HF_TOKEN, add_to_git_credential=False)
            model = ESM3.from_pretrained("esm3-open").to(device)
        print("Loaded ESM3InferenceClient and function decoder.")
        decoder = ESM3_function_decoder_v0("cpu").to(device).eval()
    else:
        tokenizer = None
        decoder = None

    # Helper function to process a single job
    def process_job(job):
        enzyme_id, category, dims = job
        print(f"[INFO] Decoding... {enzyme_id} ({category})")
        out = {}
        decode_one_enzyme(
            enzyme_id=enzyme_id,
            top_dims=dims,
            category=category,
            structures_dir=structures_dir,
            device=device,
            top_k=top_k,
            decode=args.decode,
            decoder=decoder,
            tokenizer=tokenizer,
            out_dict=out,
        )
        print(f"[INFO] Decoded... {enzyme_id}")
        # out will have a single key enzyme_id if decoding succeeded
        if enzyme_id in out:
            with summary_lock:
                # Ensure enzyme_id exists and then set only this category sub-dict
                if enzyme_id not in summary:
                    summary[enzyme_id] = {}
                summary[enzyme_id][category] = {
                    "top_dims": out[enzyme_id]["top_dims"],
                    "per_dim": out[enzyme_id]["per_dim"]
                }
        else:
            print(f"[WARN] Skipped enzyme {enzyme_id}: no logits file or decode failed")

    # Parallel decoding
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        executor.map(process_job, jobs)

    # 5) Write out one JSON per dimension to help memory efficiency
    dims_set = set(top_dims_aromatic) | set(top_dims_aliphatic)
    for dim in sorted(dims_set):
        dim_summary = {"aromatic": {}, "aliphatic": {}}
        for enzyme_id, cat_info in summary.items():
            for category in ("aromatic", "aliphatic"):
                if category in cat_info:
                    per_dim = cat_info[category]["per_dim"]
                    if str(dim) in per_dim:
                        dim_summary[category][enzyme_id] = per_dim[str(dim)]
        out_path = results_dir / f"dim_{dim:03d}.json"
        with open(out_path, "w") as f:
            json.dump(dim_summary, f, indent=2)

    print(f"✅ Completed decoding {len(summary)} enzymes into {len(dims_set)} files (one per dimension).")
    print(f"   Saved under directory → {results_dir}")

if __name__ == "__main__":
    main()
