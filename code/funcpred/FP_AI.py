"""Score BAHD query sequences using a compatible pickled FuncPred-AI bundle.

Read a protein FASTA, generate or reuse pooled ESMC sequence features, apply
the bundle's donor and acceptor classifiers, and write sequence-summary,
long-form and ranked TSVs. Default outputs and caches live under
`data/funcpred/ai/work/`.

Use only model bundles from trusted sources. This interface is for the
pickle-based model format; the manuscript's numeric logistic deployment is
implemented separately in `code/ml/deploy_logistic.py`. See the FuncPred guide
for usage and run this script with `--help` for its options.
"""

import argparse
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = REPO_ROOT / "data" / "funcpred" / "ai" / "work"

PREDICTION_DIR = REPO_ROOT / "code" / "ml" / "prediction"
if str(PREDICTION_DIR) not in sys.path:
    sys.path.insert(0, str(PREDICTION_DIR))

UTILS_DIR = REPO_ROOT / "code" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from env import load_project_env  # noqa: E402

load_project_env()

from common import (  # noqa: E402
    append_prediction_log,
    load_model_bundle,
    pool_feature_tensor,
    tensor_matrix_to_numpy,
)


FAMILY_CONFIG = {
    "bahd": {
        "model_bundle": REPO_ROOT
        / "data"
        / "ml"
        / "results"
        / "v12"
        / "20260318_174804"
        / "pickled_models"
        / "battery_esmc_seq_embed_trained_models.pkl",
    }
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict BAHD donor and acceptor-class specificity with FuncPred-AI."
    )
    parser.add_argument(
        "--family",
        default="bahd",
        help="Enzyme family to predict. Default: bahd",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Protein FASTA file path.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Sequence-summary TSV path. Default: data/funcpred/ai/work/outputs/<input>.funcpred_ai.sequence_summary.tsv",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for ESMC inference. Default: cuda when available, otherwise cpu",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse cached per-sequence ESMC embeddings when available.",
    )
    parser.add_argument(
        "--model-bundle",
        default=None,
        help="Optional FuncPred-AI model bundle path. Must be the ESMC bundle.",
    )
    return parser.parse_args()


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


def safe_name(raw_name):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name)
    return cleaned.strip("._") or uuid.uuid4().hex


def parse_fasta_records(fasta_path):
    """Read query IDs and concatenated sequence lines in FASTA order."""
    records = []
    header = None
    seq_lines = []
    with open(fasta_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_lines)))
                header = line[1:].split()[0]
                seq_lines = []
            else:
                seq_lines.append(line)
        if header is not None:
            records.append((header, "".join(seq_lines)))
    return records


def resolve_device(requested_device):
    """Resolve the requested Torch device, falling back to CPU if unavailable."""
    device = str(requested_device).strip().lower()
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARNING] CUDA requested but not available; falling back to cpu.")
        return "cpu"
    if device == "mps":
        mps_ok = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
        if not mps_ok:
            print("[WARNING] MPS requested but not available; falling back to cpu.")
            return "cpu"
    return device


def hf_login_if_needed():
    """No-op: the ESMC weights are public and need no token."""
    return None


def initialize_esmc(device):
    from esm.models.esmc import ESMC

    try:
        model = ESMC.from_pretrained("esmc_600m").to(device)
        return model
    except FileNotFoundError:
        hf_login_if_needed()
        model = ESMC.from_pretrained("esmc_600m").to(device)
        return model


def load_existing_tensor(path):
    """Read a cached tensor on CPU, or return None if unavailable or incompatible."""
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, torch.Tensor):
        return None
    return payload.detach().cpu().float()


def infer_esmc_embedding(fasta_id, sequence, model, device, skip_existing):
    from esm.sdk.api import ESMProtein, LogitsConfig

    output_dir = WORK_DIR / "cache" / "esmc_embeddings"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"{safe_name(fasta_id)}_esmc_embedding_sequence_steps1.pt"

    existing = load_existing_tensor(raw_path) if skip_existing else None
    if existing is not None:
        pooled = pool_feature_tensor(existing)
        return pooled, raw_path, "reused_existing", 0.0

    feature_config = LogitsConfig(sequence=True, return_embeddings=True)
    start_time = time.perf_counter()
    with torch.no_grad():
        protein = ESMProtein(sequence=sequence)
        protein_tensor = model.encode(protein)
        logits_output = model.logits(protein_tensor, feature_config)
    embeddings = logits_output.embeddings
    if embeddings is None:
        raise RuntimeError(f"ESMC returned no sequence embeddings for {fasta_id}.")
    raw_tensor = embeddings[0].detach().cpu()
    torch.save(raw_tensor, raw_path)
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    pooled = pool_feature_tensor(raw_tensor)
    return pooled, raw_path, "generated", time.perf_counter() - start_time


def validate_model_bundle(bundle_path):
    """Load a trusted bundle and check that its representation is ESMC sequence embeddings."""
    payload = load_model_bundle(str(bundle_path))
    bundle_name = str(payload.get("mode_alias") or payload.get("mode") or "")
    if bundle_name != "esmc_seq_embed":
        raise ValueError(
            f"Expected the FuncPred-AI ESMC model bundle, found bundle type '{bundle_name}'."
        )
    return payload


def build_feature_matrix(records, model, device, skip_existing):
    """Return aligned IDs, feature rows and explicit per-record failures."""
    fasta_ids = []
    vectors = []
    failures = []

    for fasta_id, sequence in records:
        if not sequence:
            failures.append({"fasta_id": fasta_id, "error": "empty_sequence"})
            continue
        try:
            pooled, raw_path, status, seconds = infer_esmc_embedding(
                fasta_id,
                sequence,
                model,
                device,
                skip_existing,
            )
            fasta_ids.append(fasta_id)
            vectors.append(pooled)
            print(f"[INFO] {fasta_id}: {status} ESMC embedding")
        except Exception as exc:
            failures.append({"fasta_id": fasta_id, "error": str(exc)})
            print(f"[WARNING] {fasta_id}: failed ESMC embedding: {exc}")

    if not vectors:
        raise RuntimeError("No ESMC embeddings were generated.")

    return fasta_ids, torch.stack(vectors, dim=0).float(), failures


def score_models(feature_matrix, fasta_ids, payload):
    """Produce one prediction record per query, task and model label."""
    X = tensor_matrix_to_numpy(feature_matrix)
    rows = []

    for task_name, family_key in (("donor", "donor_models"), ("acceptor_class", "acceptor_class_models")):
        family_models = payload.get(family_key) or {}
        if not isinstance(family_models, dict):
            continue
        for label, info in family_models.items():
            scaler = info.get("scaler")
            model = info.get("model")
            if scaler is None or model is None:
                continue
            X_scaled = scaler.transform(X)
            raw_scores = model.decision_function(X_scaled)
            probabilities = model.predict_proba(X_scaled)[:, 1]
            below_threshold = bool(info.get("below_min_acceptor_class_size", False))

            for idx, fasta_id in enumerate(fasta_ids):
                probability = float(probabilities[idx])
                rows.append(
                    {
                        "Query": fasta_id,
                        "Task": task_name,
                        "Label": str(label),
                        "Predicted_Positive": int(probability >= 0.5),
                        "Raw_Score": float(raw_scores[idx]),
                        "Probability": probability,
                        "Below_Min_Acceptor_Class_Size": int(below_threshold),
                    }
                )
    return rows


def build_ranked_predictions(df):
    """Rank each query's labels within its task and compute adjacent-score gaps."""
    group_cols = ["Task", "Query"]
    ranked = df.sort_values(
        by=group_cols + ["Probability", "Raw_Score", "Label"],
        ascending=[True, True, False, False, True],
        kind="stable",
    ).copy()
    ranked["Labels_In_Task"] = ranked.groupby(group_cols)["Label"].transform("size").astype(int)
    ranked["Rank_Within_Task"] = ranked.groupby(group_cols).cumcount() + 1
    ranked["Rank_Pct"] = (100.0 * ranked["Rank_Within_Task"] / ranked["Labels_In_Task"]).astype(float)
    ranked["Top1_Flag"] = (ranked["Rank_Within_Task"] == 1).astype(int)
    ranked["Top3_Flag"] = (ranked["Rank_Within_Task"] <= 3).astype(int)
    ranked["Score_Gap_To_Next"] = ranked["Raw_Score"] - ranked.groupby(group_cols)["Raw_Score"].shift(-1)
    ranked["Prob_Gap_To_Next"] = ranked["Probability"] - ranked.groupby(group_cols)["Probability"].shift(-1)
    return ranked.sort_values(
        by=["Query", "Task", "Rank_Within_Task", "Label"],
        kind="stable",
    )


def round_sigfig(value, sigfigs=4):
    if pd.isna(value):
        return np.nan
    return float(f"{float(value):.{sigfigs}g}")


def build_sequence_summary(ranked_df):
    """Summarize ranked labels and positive-call counts as one row per query."""
    summary_rows = []
    for query_id, group in ranked_df.groupby("Query", dropna=False, sort=False):
        row = {"Query": query_id}

        donor_df = group[group["Task"] == "donor"].sort_values(
            by=["Rank_Within_Task", "Label"],
            kind="stable",
        )
        for rank in range(1, 3):
            if len(donor_df) >= rank:
                top_hit = donor_df.iloc[rank - 1]
                row[f"Top{rank}_Donor"] = str(top_hit["Label"])
                row[f"Top{rank}_Donor_Probability"] = round_sigfig(top_hit["Probability"])
            else:
                row[f"Top{rank}_Donor"] = ""
                row[f"Top{rank}_Donor_Probability"] = np.nan
        row["N_Donor_Predicted_Positive"] = int(donor_df["Predicted_Positive"].sum())

        acceptor_df = group[group["Task"] == "acceptor_class"].sort_values(
            by=["Rank_Within_Task", "Label"],
            kind="stable",
        )
        for rank in range(1, 11):
            if len(acceptor_df) >= rank:
                top_hit = acceptor_df.iloc[rank - 1]
                row[f"Top{rank}_Acceptor"] = str(top_hit["Label"])
                row[f"Top{rank}_Acceptor_Probability"] = round_sigfig(top_hit["Probability"])
            else:
                row[f"Top{rank}_Acceptor"] = ""
                row[f"Top{rank}_Acceptor_Probability"] = np.nan
        row["N_Acceptor_Predicted_Positive"] = int(acceptor_df["Predicted_Positive"].sum())
        summary_rows.append(row)

    return pd.DataFrame(summary_rows).sort_values(by=["Query"], kind="stable")


def write_failures_json(failures, output_path):
    """Persist failed query records when feature generation is incomplete."""
    if not failures:
        return
    ensure_parent(output_path)
    with open(output_path, "w") as handle:
        json.dump(failures, handle, indent=2)


def resolve_output_paths(output_arg, input_path):
    """Derive the companion prediction, feature and failure paths from the summary path."""
    if output_arg:
        summary_path = Path(output_arg)
    else:
        summary_path = WORK_DIR / "outputs" / f"{safe_name(input_path.stem)}.funcpred_ai.sequence_summary.tsv"
    if str(summary_path).endswith(".sequence_summary.tsv"):
        base = Path(str(summary_path).removesuffix(".sequence_summary.tsv"))
    elif summary_path.suffix == ".tsv":
        base = summary_path.with_suffix("")
    else:
        base = summary_path
    return {
        "sequence_summary": summary_path,
        "long": Path(f"{base}.tsv"),
        "ranked": Path(f"{base}.ranked.tsv"),
        "features": Path(f"{base}.features.pt"),
        "failures": Path(f"{base}.failures.json"),
        "log": WORK_DIR / "prediction_log.json",
    }


def main():
    args = parse_args()

    family_name = args.family.lower()
    if family_name not in FAMILY_CONFIG:
        print(f"Error: Unknown enzyme family '{family_name}'.", file=sys.stderr)
        sys.exit(1)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    config = FAMILY_CONFIG[family_name]
    bundle_path = Path(args.model_bundle) if args.model_bundle else config["model_bundle"]
    if not bundle_path.exists():
        print(f"Error: FuncPred-AI model bundle not found: {bundle_path}", file=sys.stderr)
        sys.exit(1)

    output_paths = resolve_output_paths(args.output, input_path)
    for output_path in output_paths.values():
        ensure_parent(output_path)

    try:
        records = parse_fasta_records(input_path)
        if not records:
            raise RuntimeError("No FASTA records were found in the input file.")

        payload = validate_model_bundle(bundle_path)
        device = resolve_device(args.device)
        model = initialize_esmc(device)
        model.eval()

        fasta_ids, feature_matrix, failures = build_feature_matrix(
            records,
            model,
            device,
            args.skip_existing,
        )
        torch.save(
            {
                "cache_version": 1,
                "source_fasta": str(input_path),
                "fasta_ids": fasta_ids,
                "structure_embedding_vectors_by_variant": {"esmc_seq_embed": feature_matrix},
                "structure_embedding_fasta_ids_by_variant": {"esmc_seq_embed": fasta_ids},
                "function_logit_vectors_by_variant": {},
                "function_logit_fasta_ids_by_variant": {},
            },
            output_paths["features"],
        )
        write_failures_json(failures, output_paths["failures"])

        rows = score_models(feature_matrix, fasta_ids, payload)
        if not rows:
            raise RuntimeError("No prediction rows were generated.")

        df = pd.DataFrame(rows).sort_values(
            by=["Task", "Label", "Query"],
            kind="stable",
        )
        ranked_df = build_ranked_predictions(df)
        sequence_summary = build_sequence_summary(ranked_df)
        sequence_summary.to_csv(output_paths["sequence_summary"], sep="\t", index=False)

        long_output_df = df.copy()
        long_output_df["Probability"] = long_output_df["Probability"].map(round_sigfig)
        long_output_df.to_csv(output_paths["long"], sep="\t", index=False)

        ranked_output_df = ranked_df.copy()
        ranked_output_df["Probability"] = ranked_output_df["Probability"].map(round_sigfig)
        ranked_output_df["Prob_Gap_To_Next"] = ranked_output_df["Prob_Gap_To_Next"].map(round_sigfig)
        ranked_output_df.to_csv(output_paths["ranked"], sep="\t", index=False)

        append_prediction_log(
            str(output_paths["log"]),
            "funcpred_ai",
            {
                "time": datetime.utcnow().isoformat(),
                "family": family_name,
                "input": str(input_path),
                "device": device,
                "model_bundle": str(bundle_path),
                "outputs": {key: str(value) for key, value in output_paths.items()},
                "sequences_read": len(records),
                "sequences_scored": len(fasta_ids),
                "rows_written": int(len(df)),
                "failures": failures,
            },
        )

        print(f"Wrote sequence summary: {output_paths['sequence_summary'].resolve()}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
