#!/usr/bin/env python3
"""
FuncPred-AI_step3_run_pickled_models.py

Apply selected battery-stage pickle bundles to a pooled uncharacterized-feature
cache and emit long-form prediction TSVs plus a species summary TSV.

Usage:
    python ML/prediction/FuncPred-AI_step3_run_pickled_models.py \
        --feature_cache ML/prediction/unchar_BAHD_features.pt \
        --pickled_models_dir ML/results/v12/20260318_174804/pickled_models \
        --output_tsv ML/prediction/unchar_BAHD_predictions.tsv \
        --species_summary_tsv ML/prediction/unchar_BAHD_predictions.species_summary.tsv \
        --species_file ML/prediction/prediction_species.txt \
        --person NS
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ML.prediction.common import (
    append_prediction_log,
    discover_model_bundle_paths,
    feature_matrix_from_variant_vectors,
    load_model_bundle,
    load_selected_species,
    load_species_code_to_name,
    resolve_mode_alias,
    tensor_matrix_to_numpy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pickled battery-stage models against a pooled prediction feature cache."
    )
    parser.add_argument("--feature_cache", required=True, help="Path to unchar_BAHD_features.pt.")
    parser.add_argument(
        "--pickled_models",
        nargs="*",
        default=[],
        help="Pickled battery-model bundle file(s) and/or directories.",
    )
    parser.add_argument(
        "--pickled_models_dir",
        default=None,
        help="Convenience directory containing pickled battery-model bundles.",
    )
    parser.add_argument(
        "--output_tsv",
        required=True,
        help="Long-form prediction TSV written for all selected bundles.",
    )
    parser.add_argument(
        "--species_summary_tsv",
        default=None,
        help="Optional species-level summary TSV. Default: <output_tsv stem>.species_summary.tsv",
    )
    parser.add_argument(
        "--ranked_tsv",
        default=None,
        help="Optional per-sequence ranked prediction TSV. Default: <output_tsv stem>.ranked.tsv",
    )
    parser.add_argument(
        "--sequence_summary_tsv",
        default=None,
        help="Optional per-sequence summary TSV. Default: <output_tsv stem>.sequence_summary.tsv",
    )
    parser.add_argument(
        "--species_lineages",
        default="OG/BAHDv7_species_lineages.tsv",
        help="Species lineage TSV used to map four-letter species codes back to binomial names.",
    )
    parser.add_argument(
        "--species_file",
        default=None,
        help="Optional file listing model species to retain in the outputs.",
    )
    parser.add_argument(
        "--prediction_log",
        default=None,
        help="Optional JSON log path. Default: alongside the output TSV.",
    )
    parser.add_argument("-p", "--person", required=True, help="Initials or name for the run log.")
    return parser.parse_args()


def _species_name_for_fasta(
    fasta_id: str,
    code_to_name: Mapping[str, str],
) -> Optional[str]:
    if "_" not in fasta_id:
        return None
    return code_to_name.get(fasta_id.split("_", 1)[0])


def load_feature_cache(path: str) -> Dict[str, object]:
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {path}, found {type(payload)}")
    required = {
        "fasta_ids",
        "function_logit_vectors_by_variant",
        "structure_embedding_vectors_by_variant",
    }
    missing = required.difference(payload.keys())
    if missing:
        raise KeyError(f"Feature cache missing required keys: {sorted(missing)}")
    master_fasta_ids = list(payload["fasta_ids"])
    if "function_logit_fasta_ids_by_variant" not in payload:
        payload["function_logit_fasta_ids_by_variant"] = {
            variant: list(master_fasta_ids)
            for variant in (payload.get("function_logit_vectors_by_variant") or {})
        }
    if "structure_embedding_fasta_ids_by_variant" not in payload:
        payload["structure_embedding_fasta_ids_by_variant"] = {
            variant: list(master_fasta_ids)
            for variant in (payload.get("structure_embedding_vectors_by_variant") or {})
        }
    return payload


def _resolve_default_output_path(output_tsv: str, suffix: str) -> str:
    base, _ = os.path.splitext(output_tsv)
    return f"{base}{suffix}"


def build_ranked_predictions(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["bundle_path", "mode_alias", "primary_variant", "task", "fasta_id"]
    ranked = df.sort_values(
        by=group_cols + ["probability", "raw_score", "label"],
        ascending=[True, True, True, True, True, False, False, True],
        kind="stable",
    ).copy()
    ranked["labels_in_task"] = ranked.groupby(group_cols)["label"].transform("size").astype(int)
    ranked["rank_within_task"] = ranked.groupby(group_cols).cumcount() + 1
    ranked["rank_pct"] = (100.0 * ranked["rank_within_task"] / ranked["labels_in_task"]).astype(float)
    ranked["top1_flag"] = (ranked["rank_within_task"] == 1).astype(int)
    ranked["top3_flag"] = (ranked["rank_within_task"] <= 3).astype(int)
    ranked["score_gap_to_next"] = (
        ranked["raw_score"] - ranked.groupby(group_cols)["raw_score"].shift(-1)
    )
    ranked["prob_gap_to_next"] = (
        ranked["probability"] - ranked.groupby(group_cols)["probability"].shift(-1)
    )
    ranked["score_gap_to_next"] = ranked["score_gap_to_next"].astype(float)
    ranked["prob_gap_to_next"] = ranked["prob_gap_to_next"].astype(float)
    return ranked.sort_values(
        by=["bundle_path", "task", "species", "fasta_id", "rank_within_task", "label"],
        kind="stable",
    )


def build_sequence_summary(ranked_df: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["bundle_path", "mode_alias", "primary_variant", "fasta_id", "species", "species_code"]
    summary_rows: List[Dict[str, object]] = []
    for keys, group in ranked_df.groupby(base_cols, dropna=False, sort=False):
        row = dict(zip(base_cols, keys))
        for task_name in ("donor", "acceptor_class"):
            task_df = group[group["task"] == task_name].sort_values(
                by=["rank_within_task", "label"],
                kind="stable",
            )
            prefix = "donor" if task_name == "donor" else "acceptor_class"
            top3_labels_col = "top3_donor_labels" if task_name == "donor" else "top3_acceptor_classes"
            top3_probs_col = (
                "top3_donor_probabilities"
                if task_name == "donor"
                else "top3_acceptor_class_probabilities"
            )
            if task_df.empty:
                row[f"top1_{prefix}"] = ""
                row[f"top1_{prefix}_probability"] = np.nan
                row[f"top1_{prefix}_raw_score"] = np.nan
                row[f"top1_{prefix}_score_gap_to_next"] = np.nan
                row[f"top1_{prefix}_prob_gap_to_next"] = np.nan
                row[top3_labels_col] = ""
                row[top3_probs_col] = ""
                row[f"n_{prefix}_predicted_positive"] = 0
                continue

            top1 = task_df.iloc[0]
            top3 = task_df.head(3)
            row[f"top1_{prefix}"] = str(top1["label"])
            row[f"top1_{prefix}_probability"] = float(top1["probability"])
            row[f"top1_{prefix}_raw_score"] = float(top1["raw_score"])
            row[f"top1_{prefix}_score_gap_to_next"] = (
                float(top1["score_gap_to_next"]) if pd.notna(top1["score_gap_to_next"]) else np.nan
            )
            row[f"top1_{prefix}_prob_gap_to_next"] = (
                float(top1["prob_gap_to_next"]) if pd.notna(top1["prob_gap_to_next"]) else np.nan
            )
            row[top3_labels_col] = " | ".join(top3["label"].astype(str).tolist())
            row[top3_probs_col] = " | ".join(
                f"{float(value):.6f}" for value in top3["probability"].tolist()
            )
            row[f"n_{prefix}_predicted_positive"] = int(task_df["predicted_positive"].sum())
        summary_rows.append(row)

    return pd.DataFrame(summary_rows).sort_values(
        by=["bundle_path", "species", "fasta_id"],
        kind="stable",
    )


def main() -> None:
    args = parse_args()

    bundle_inputs = list(args.pickled_models or [])
    if args.pickled_models_dir:
        bundle_inputs.append(args.pickled_models_dir)
    bundle_paths = discover_model_bundle_paths(bundle_inputs)
    if not bundle_paths:
        raise SystemExit("No pickled model bundles were found.")

    feature_cache = load_feature_cache(args.feature_cache)
    fasta_ids = list(feature_cache["fasta_ids"])
    function_vectors_by_variant = feature_cache["function_logit_vectors_by_variant"]
    function_fasta_ids_by_variant = feature_cache["function_logit_fasta_ids_by_variant"]
    structure_vectors_by_variant = feature_cache["structure_embedding_vectors_by_variant"]
    structure_fasta_ids_by_variant = feature_cache["structure_embedding_fasta_ids_by_variant"]

    code_to_name = load_species_code_to_name(args.species_lineages)
    selected_species: Set[str] = set(load_selected_species(args.species_file))

    prediction_rows: List[Dict[str, object]] = []
    used_bundle_rows: List[Dict[str, str]] = []
    skipped_bundle_rows: List[Dict[str, str]] = []

    for bundle_path in bundle_paths:
        payload = load_model_bundle(bundle_path)
        mode_alias = resolve_mode_alias(str(payload.get("mode_alias") or payload.get("mode") or ""))
        primary_variant = str(payload.get("primary_variant") or "")
        if mode_alias in {"esm3_func_logit", "esm3_concat"} and not primary_variant:
            raise KeyError(f"Bundle {bundle_path} is missing primary_variant.")

        try:
            active_fasta_ids, feature_matrix = feature_matrix_from_variant_vectors(
                mode_alias=mode_alias,
                primary_variant=primary_variant,
                master_fasta_ids=fasta_ids,
                function_vectors_by_variant=function_vectors_by_variant,
                function_fasta_ids_by_variant=function_fasta_ids_by_variant,
                structure_vectors_by_variant=structure_vectors_by_variant,
                structure_fasta_ids_by_variant=structure_fasta_ids_by_variant,
            )
        except KeyError as exc:
            warning = str(exc)
            print(f"[WARNING] Skipping bundle {bundle_path}: {warning}")
            skipped_bundle_rows.append(
                {
                    "bundle_path": bundle_path,
                    "mode_alias": mode_alias,
                    "primary_variant": primary_variant,
                    "reason": warning,
                }
            )
            continue
        X = tensor_matrix_to_numpy(feature_matrix)
        used_bundle_rows.append(
            {
                "bundle_path": bundle_path,
                "mode_alias": mode_alias,
                "primary_variant": primary_variant,
            }
        )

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
                probs = model.predict_proba(X_scaled)[:, 1]
                below_threshold = bool(info.get("below_min_acceptor_class_size", False))

                for idx, fasta_id in enumerate(active_fasta_ids):
                    species_name = _species_name_for_fasta(fasta_id, code_to_name)
                    if selected_species and species_name not in selected_species:
                        continue
                    prob = float(probs[idx])
                    prediction_rows.append(
                        {
                            "bundle_path": bundle_path,
                            "mode_alias": mode_alias,
                            "primary_variant": primary_variant,
                            "task": task_name,
                            "label": str(label),
                            "fasta_id": fasta_id,
                            "species": species_name or "",
                            "species_code": fasta_id.split("_", 1)[0] if "_" in fasta_id else "",
                            "predicted_positive": int(prob >= 0.5),
                            "raw_score": float(raw_scores[idx]),
                            "probability": prob,
                            "below_min_acceptor_class_size": int(below_threshold),
                        }
                    )

    if not prediction_rows:
        if skipped_bundle_rows:
            raise SystemExit(
                "No prediction rows were generated. All selected bundles were incompatible with the feature cache."
            )
        raise SystemExit("No prediction rows were generated.")

    df = pd.DataFrame(prediction_rows)
    df = df.sort_values(
        by=["bundle_path", "task", "label", "species", "fasta_id"],
        kind="stable",
    )
    os.makedirs(os.path.dirname(args.output_tsv) or ".", exist_ok=True)
    df.to_csv(args.output_tsv, sep="\t", index=False)

    ranked_tsv = args.ranked_tsv or _resolve_default_output_path(args.output_tsv, ".ranked.tsv")
    ranked_df = build_ranked_predictions(df)
    ranked_df.to_csv(ranked_tsv, sep="\t", index=False)

    sequence_summary_tsv = (
        args.sequence_summary_tsv
        or _resolve_default_output_path(args.output_tsv, ".sequence_summary.tsv")
    )
    sequence_summary = build_sequence_summary(ranked_df)
    sequence_summary.to_csv(sequence_summary_tsv, sep="\t", index=False)

    species_summary_tsv = args.species_summary_tsv
    if not species_summary_tsv:
        species_summary_tsv = _resolve_default_output_path(args.output_tsv, ".species_summary.tsv")
    summary = (
        df.groupby(["bundle_path", "mode_alias", "primary_variant", "task", "label", "species", "species_code"], dropna=False)
        .agg(
            sequences=("fasta_id", "nunique"),
            predicted_positive=("predicted_positive", "sum"),
            mean_raw_score=("raw_score", "mean"),
            mean_probability=("probability", "mean"),
        )
        .reset_index()
        .sort_values(by=["bundle_path", "task", "label", "species"], kind="stable")
    )
    summary.to_csv(species_summary_tsv, sep="\t", index=False)

    prediction_log = args.prediction_log
    if prediction_log is None:
        prediction_log = os.path.join(os.path.dirname(args.output_tsv) or ".", "prediction_log.json")
    append_prediction_log(
        prediction_log,
        "predict_step3_run_pickled_models",
        {
            "time": datetime.utcnow().isoformat(),
            "person": args.person,
            "args": {
                "feature_cache": args.feature_cache,
                "output_tsv": args.output_tsv,
                "ranked_tsv": ranked_tsv,
                "sequence_summary_tsv": sequence_summary_tsv,
                "species_summary_tsv": species_summary_tsv,
            "species_file": args.species_file,
            },
            "bundles": used_bundle_rows,
            "skipped_bundles": skipped_bundle_rows,
            "rows_written": int(len(df)),
        },
    )
    print(f"[INFO] Wrote {len(df)} prediction rows to {args.output_tsv}")
    print(f"[INFO] Wrote ranked predictions to {ranked_tsv}")
    print(f"[INFO] Wrote sequence summary to {sequence_summary_tsv}")
    print(f"[INFO] Wrote species summary to {species_summary_tsv}")
    if skipped_bundle_rows:
        print(f"[INFO] Skipped {len(skipped_bundle_rows)} incompatible bundle(s).")


if __name__ == "__main__":
    main()
