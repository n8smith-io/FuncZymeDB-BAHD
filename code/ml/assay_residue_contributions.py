#!/usr/bin/env python3
"""Decompose frozen linear predictions over contextual ESMC residue embeddings.

This is an exact decomposition of the calibrated logit at the mean-pooling
layer, relative to the classifier's training-mean embedding. It is NOT a
mutation effect, input-sequence attribution, or catalytic-site assignment.
All residue embeddings are contextual and depend on the entire sequence.

python code/ml/assay_residue_contributions.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/utils"))
from env import load_project_env


TARGETS = {
    1: ["Ornithine alkaloids"],
    2: ["Flavonoids"],
    4: ["Ornithine alkaloids"],
    5: ["Ornithine alkaloids"],
    6: ["Isoflavonoids", "Flavonoids"],
    7: ["Steroids", "Isoflavonoids"],
    8: ["Ornithine alkaloids"],
}
DEPLOY = ROOT / "data/ml/deployments/56f957c2c612_corrected_platt_42b4df69afe1"
REF = ROOT / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
PANEL = ROOT / "results/candidate_sets/characterized_og_donor_superclass_expansion/frozen_8_candidate_assay_design.tsv"
STORE = ROOT / "data/structure/returned_esmfold2_20260806/folded_esmfold2"
DEFAULT_OUT = ROOT / "results/assay/residue_contributions"


def decompose(hidden, mean, scale, coef, intercept, slope, offset):
    """Return signed per-position contributions and calibrated-logit baseline."""
    effective = np.asarray(coef, dtype=float) / scale
    contributions = slope * ((hidden.astype(float) - mean) @ effective) / len(hidden)
    baseline = slope * intercept + offset
    return contributions, float(baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    load_project_env()
    import torch
    from embed_esmc import NativeESMC

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL, sep="\t").set_index("global_order")
    sequences = {r.id: str(r.seq) for r in SeqIO.parse(ROOT / "data/orthology/unchar_BAHD.fa", "fasta")}
    w = np.load(DEPLOY / "weights_acceptor.npz")
    ref = np.load(REF / "predictions_acceptor.npz")
    cache = np.load(ROOT / "data/ml/embeddings/esmc_600m_layer33_reference.npz", allow_pickle=True)
    cache_ids = list(cache["ids"].astype(str))
    cache_array = cache["array"]
    backend = None
    checks, tables = [], []
    for enzyme, labels in TARGETS.items():
        fasta_id = panel.loc[enzyme, "fasta_id"]
        model_sequence = sequences[fasta_id]
        sequence = model_sequence.rstrip("*")
        digest = hashlib.sha256(sequence.encode()).hexdigest()
        input_digest = hashlib.sha256(model_sequence.encode()).hexdigest()
        structure = STORE / digest[:2] / digest / "structure.pdb"
        confidence = json.loads(structure.with_name("confidence.json").read_text())
        model = PDBParser(QUIET=True).get_structure("enzyme", structure)[0]
        residues = [r for r in model.get_residues() if r.id[0] == " "]
        if "".join(seq1(r.resname) for r in residues) != sequence:
            raise ValueError(f"G{enzyme}: PDB sequence differs from assay sequence")
        hidden_path = args.output_dir / f"G{enzyme}_layer33_bfloat16_residues.npz"
        started = time.monotonic()
        if hidden_path.exists():
            saved = np.load(hidden_path)
            if str(saved["input_sha256"]) != input_digest:
                raise ValueError("Stale per-residue embedding cache")
            hidden = saved["hidden"]
        else:
            if backend is None:
                print("Loading ESMC-600M on CPU", flush=True)
                backend = NativeESMC("esmc_600m", device="cpu")
                # Match the native CUDA loader used for the frozen inventory.
                backend.model.to(torch.bfloat16)
            tokens = backend.encode(model_sequence).unsqueeze(0)
            if tokens.shape[1] != len(model_sequence) + 2:
                raise ValueError("Tokenizer did not preserve one position per input character")
            with torch.inference_mode():
                all_hidden = backend.hidden_states(tokens)
            hidden = all_hidden[33, 0, 1:len(model_sequence) + 1].copy()
            del all_hidden
            np.savez_compressed(
                hidden_path, hidden=hidden, sequence_sha256=digest,
                input_sha256=input_digest,
                model_revision=backend.model_revision, layer=33,
            )
        pooled = hidden.mean(axis=0)
        cached = cache_array[cache_ids.index(fasta_id), 0]
        feature_error = float(np.max(np.abs(pooled - cached)))
        relative_rmse = float(np.linalg.norm(pooled - cached) / np.linalg.norm(cached))
        # Native ESMC converts CUDA models to bfloat16 despite the archived
        # command's dtype=float32 metadata. Match that precision on CPU, then
        # report remaining backend drift rather than claiming bitwise parity.
        if relative_rmse > .01:
            raise ValueError(f"G{enzyme}: reconstructed embedding relative RMSE {relative_rmse}")
        for label in labels:
            node = "superclass::" + label
            j = list(w["node_names"]).index(node)
            assert w["platt_uses_decision"][j] == 1 and w["platt_fitted"][j] == 1
            contrib, baseline = decompose(
                hidden, w["scaler_mean"][j], w["scaler_scale"][j],
                w["coef"][j], w["intercept"][j], w["platt_coef"][j],
                w["platt_intercept"][j],
            )
            decision = float(pooled.astype(float) @ w["weights"][j] + w["bias"][j])
            prediction = float(expit(w["platt_coef"][j] * decision + w["platt_intercept"][j]))
            decomposed = float(expit(baseline + contrib.sum()))
            ri = list(ref["reference_ids"]).index(fasta_id)
            rj = list(ref["node_names"]).index(node)
            frozen = float(ref["calibrated_probability"][ri, rj])
            if abs(prediction - frozen) > .005 or abs(decomposed - prediction) > 1e-5:
                raise ValueError(f"G{enzyme}/{label}: prediction parity failed: {prediction}, {decomposed}, {frozen}")
            residue_contrib = contrib[:len(sequence)]
            nonresidue_contribution = float(contrib[len(sequence):].sum())
            ranks = rankdata(residue_contrib, method="average")
            pct = 100 * (ranks - 1) / (len(ranks) - 1)
            table = pd.DataFrame({
                "enzyme": f"G{enzyme}", "fasta_id": fasta_id, "superclass": label,
                "sequence_position": np.arange(1, len(sequence) + 1),
                "amino_acid": list(sequence),
                "chain": [r.parent.id for r in residues],
                "pdb_residue": [r.id[1] for r in residues],
                "signed_calibrated_logit_contribution": residue_contrib,
                "contribution_rank_percentile": pct,
                "plddt": confidence["plddt_per_residue"],
            })
            slug = label.lower().replace(" ", "_")
            table.to_csv(args.output_dir / f"G{enzyme}_{slug}.tsv", sep="\t", index=False)
            tables.append(table)
            checks.append({
                "enzyme": f"G{enzyme}", "fasta_id": fasta_id, "superclass": label,
                "length": len(sequence), "structure": str(structure.relative_to(ROOT)),
                "structure_sha256": hashlib.sha256(structure.read_bytes()).hexdigest(),
                "sequence_sha256": digest, "plddt_mean": confidence["plddt_mean"],
                "platt_probability": prediction, "frozen_probability": frozen,
                "probability_absolute_error": abs(prediction - frozen),
                "reconstructed_probability": decomposed,
                "baseline_calibrated_logit": baseline,
                "contribution_sum": float(contrib.sum()),
                "terminal_nonresidue_contribution": nonresidue_contribution,
                "model_input_positions": len(model_sequence),
                "positive_positions": int((residue_contrib > 0).sum()),
                "feature_max_absolute_error": feature_error,
                "feature_relative_rmse": relative_rmse,
            })
            print(f"G{enzyme} {label}: p={prediction:.6f}; frozen={frozen:.6f}; "
                  f"n={len(sequence)}; elapsed={time.monotonic()-started:.1f}s", flush=True)
        pd.DataFrame(checks).to_csv(args.output_dir / "prediction_parity.tsv", sep="\t", index=False)
    pd.concat(tables).to_csv(args.output_dir / "all_residue_contributions.tsv", sep="\t", index=False)
    metadata = {
        "method": "Exact linear-head decomposition over contextual layer-33 residue embeddings",
        "formula": "c_i = platt_slope * dot((h_i - scaler_mean), coef/scaler_scale) / L",
        "baseline": "platt_slope * classifier_intercept + platt_intercept",
        "identity": "sigmoid(baseline + sum(c_i)) = Platt probability",
        "color": "Within-enzyme, within-superclass percentile rank of signed c_i (not absolute magnitude)",
        "limitations": "Contextual embedding positions are not independent amino-acid effects; no mutational, causal, active-site, compound-specific or donor attribution.",
        "terminal_stop_policy": "Frozen reference embeddings include trailing '*' input positions. Preserve them to reproduce predictions, but exclude them from structural colors and residue ranks; report their logit contribution separately.",
        "numerical_precision": "Attributions use recomputed bfloat16 CPU hidden states converted to float32 before pooling, matching native ESMC CUDA loader precision for the frozen reference. Require relative embedding RMSE <= 0.01, probability drift <= 0.005, and exact decomposition of recomputed score within 1e-5. Report backend drift explicitly.",
        "model_weights_sha256": hashlib.sha256((DEPLOY / "weights_acceptor.npz").read_bytes()).hexdigest(),
        "reference_predictions_sha256": hashlib.sha256((REF / "predictions_acceptor.npz").read_bytes()).hexdigest(),
        "checks": checks,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
