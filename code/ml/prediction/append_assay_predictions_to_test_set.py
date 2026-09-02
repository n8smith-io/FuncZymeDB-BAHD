#!/usr/bin/env python3
"""
Append assay-set predictions to a v12 test-set predictions TSV.

The v12 training run writes predictions for the 27 published held-out test
enzymes. This helper scores the two supplementary assayed enzymes with the
saved v12 battery model bundles and appends rows with the same schema, so
downstream figure/metric code can use a 29-enzyme test-set prediction table.

Example:
    python code/ml/prediction/append_assay_predictions_to_test_set.py \
        --predictions-tsv data/ml/results/v12/20260318_174804/results/run_0/predictions_v12_0.tsv \
        --pickled-models-dir data/ml/results/v12/20260318_174804/pickled_models \
        --assay-tsv data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.tsv \
        --assay-feature-cache data/phylo/BAHDv8_XYchar/assay_features.pt
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import (  # noqa: E402
    feature_matrix_from_variant_vectors,
    load_model_bundle,
    resolve_mode_alias,
    tensor_matrix_to_numpy,
)
from compare_og_vs_ai_test_set import (  # noqa: E402
    ACCEPTOR_TASKS,
    build_acceptor_level_maps,
    canonical_feature_tag,
    derive_higher_acceptor_level_predictions,
    load_assay_truth,
    load_database,
    load_prediction_feature_cache,
)

MODEL_TASK_FAMILIES = {
    "donor": "donor_models",
    "acceptor_class": "acceptor_class_models",
}
DEFAULT_TASKS = "donor,acceptor_class"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score supplementary assayed test-set enzymes and append them to a v12 predictions TSV."
    )
    parser.add_argument(
        "--predictions-tsv",
        required=True,
        help="Existing v12 predictions TSV for the 27-enzyme test set.",
    )
    parser.add_argument(
        "--pickled-models-dir",
        required=True,
        help="Directory containing battery_<feature-tag>_trained_models.pkl files.",
    )
    parser.add_argument(
        "--assay-tsv",
        default="data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.tsv",
        help="Assay TSV with id_in_tree, donor_compounds, and acceptor_compounds columns.",
    )
    parser.add_argument(
        "--assay-feature-cache",
        default="data/phylo/BAHDv8_XYchar/assay_features.pt",
        help="Pooled feature cache for the assay sequences.",
    )
    parser.add_argument(
        "--db",
        default="data/database/BAHDv8.pfam.og.struct.json",
        help="BAHD database JSON used to map assay compounds to donor/acceptor labels.",
    )
    parser.add_argument(
        "--output-tsv",
        default=None,
        help="Output TSV path. Default: <predictions stem>.with_assay.tsv next to input.",
    )
    parser.add_argument(
        "--feature-sets",
        default=None,
        help="Comma-separated feature_set values to append. Default: all feature sets in the test predictions.",
    )
    parser.add_argument(
        "--test-variants",
        default="esm3_func_logit_struc_step10",
        help=(
            "Comma-separated test_variant values to append. "
            "Default: esm3_func_logit_struc_step10."
        ),
    )
    parser.add_argument(
        "--tasks",
        default=DEFAULT_TASKS,
        help=f"Comma-separated tasks to score from model bundles. Default: {DEFAULT_TASKS}",
    )
    parser.add_argument(
        "--include-derived-acceptor-levels",
        action="store_true",
        help=(
            "Also append acceptor_superclass and acceptor_pathway rows by max-pooling "
            "acceptor_class scores through the compound label hierarchy."
        ),
    )
    parser.add_argument(
        "--replace-existing-assay-rows",
        action="store_true",
        help="Drop existing rows for assay IDs before appending newly scored rows.",
    )
    parser.add_argument(
        "--strict-missing-variants",
        action="store_true",
        help="Raise an error instead of skipping feature/test-variant combinations missing from the assay cache.",
    )
    return parser.parse_args()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _parse_csv(text: str | None) -> list[str]:
    if text is None:
        return []
    return [item.strip() for item in str(text).split(",") if item.strip()]


def _default_output_path(predictions_tsv: Path) -> Path:
    return predictions_tsv.with_name(f"{predictions_tsv.stem}.with_assay.tsv")


def _positive_margin(model: object, x_scaled: np.ndarray, probs: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x_scaled), dtype=np.float64)
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    return np.log(clipped / (1.0 - clipped))


def _score_bundle_for_variant(
    *,
    bundle_path: Path,
    feature_cache: dict[str, object],
    target_ids: list[str],
    test_variant: str,
    allowed_labels_by_task: dict[str, set[str]],
) -> dict[str, dict[str, list[tuple[str, float, float]]]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        payload = load_model_bundle(str(bundle_path))

    mode_alias = resolve_mode_alias(str(payload.get("mode_alias") or payload.get("mode") or ""))
    variant_for_features = str(test_variant or payload.get("primary_variant") or "")
    active_ids, feature_matrix = feature_matrix_from_variant_vectors(
        mode_alias=mode_alias,
        primary_variant=variant_for_features,
        master_fasta_ids=feature_cache["master_fasta_ids"],
        function_vectors_by_variant=feature_cache["function_vectors_by_variant"],
        function_fasta_ids_by_variant=feature_cache["function_fasta_ids_by_variant"],
        structure_vectors_by_variant=feature_cache["structure_vectors_by_variant"],
        structure_fasta_ids_by_variant=feature_cache["structure_fasta_ids_by_variant"],
    )
    active_index = {fasta_id: idx for idx, fasta_id in enumerate(active_ids)}
    scored_ids = [fasta_id for fasta_id in target_ids if fasta_id in active_index]
    if not scored_ids:
        return {}

    row_indices = [active_index[fasta_id] for fasta_id in scored_ids]
    x = tensor_matrix_to_numpy(feature_matrix[row_indices])
    scored: dict[str, dict[str, list[tuple[str, float, float]]]] = {
        fasta_id: {} for fasta_id in scored_ids
    }

    for task, family_key in MODEL_TASK_FAMILIES.items():
        allowed_labels = allowed_labels_by_task.get(task, set())
        if not allowed_labels:
            continue
        family = payload.get(family_key) or {}
        for label in sorted(allowed_labels):
            model_payload = family.get(label)
            if not model_payload:
                continue
            scaler = model_payload.get("scaler")
            model = model_payload.get("model")
            if scaler is None or model is None:
                continue
            x_scaled = scaler.transform(x)
            probs = np.asarray(model.predict_proba(x_scaled)[:, 1], dtype=np.float64)
            margins = _positive_margin(model, x_scaled, probs)
            for fasta_id, score, margin in zip(scored_ids, probs, margins):
                scored[fasta_id].setdefault(task, []).append((str(label), float(score), float(margin)))

    for task_map in scored.values():
        for task, rows in task_map.items():
            task_map[task] = sorted(rows, key=lambda item: (-item[1], item[0]))
    return scored


def _derive_acceptor_rows(
    scored: dict[str, dict[str, list[tuple[str, float, float]]]],
    *,
    class_to_superclasses: dict[str, set[str]],
    class_to_pathways: dict[str, set[str]],
) -> dict[str, dict[str, list[tuple[str, float, float]]]]:
    score_only = {
        fasta_id: {
            task: [(label, score) for label, score, _margin in rows]
            for task, rows in task_map.items()
        }
        for fasta_id, task_map in scored.items()
    }
    derived = derive_higher_acceptor_level_predictions(
        score_only,
        class_to_superclasses=class_to_superclasses,
        class_to_pathways=class_to_pathways,
    )
    out = {fasta_id: {task: list(rows) for task, rows in task_map.items()} for fasta_id, task_map in scored.items()}
    margin_by_class = {
        fasta_id: {label: margin for label, _score, margin in task_map.get("acceptor_class", [])}
        for fasta_id, task_map in scored.items()
    }
    for fasta_id, task_map in derived.items():
        for task in ("acceptor_superclass", "acceptor_pathway"):
            rows = []
            for label, score in task_map.get(task, []):
                candidate_margins = []
                source_map = class_to_superclasses if task == "acceptor_superclass" else class_to_pathways
                for class_label, higher_labels in source_map.items():
                    if label in higher_labels and class_label in margin_by_class.get(fasta_id, {}):
                        candidate_margins.append(margin_by_class[fasta_id][class_label])
                margin = max(candidate_margins) if candidate_margins else math.nan
                rows.append((label, score, margin))
            out.setdefault(fasta_id, {})[task] = sorted(rows, key=lambda item: (-item[1], item[0]))
    return out


def _prediction_combos(
    df: pd.DataFrame,
    feature_sets: Iterable[str],
    test_variants: Iterable[str],
) -> pd.DataFrame:
    test_df = df.loc[(df["split"].astype(str) == "test") & (df["threshold"].astype(str) == "test_set")].copy()
    if feature_sets:
        test_df = test_df.loc[test_df["feature_set"].astype(str).isin(set(feature_sets))].copy()
    if test_variants:
        test_df = test_df.loc[test_df["test_variant"].astype(str).isin(set(test_variants))].copy()
    combo_cols = ["run_id", "feature_set", "train_variant", "test_variant", "acceptor_label_type"]
    return test_df[combo_cols].drop_duplicates().sort_values(combo_cols).reset_index(drop=True)


def _labels_for_combo(df: pd.DataFrame, combo: pd.Series, tasks: set[str]) -> dict[str, set[str]]:
    mask = (
        (df["split"].astype(str) == "test")
        & (df["threshold"].astype(str) == "test_set")
        & (df["feature_set"].astype(str) == str(combo["feature_set"]))
        & (df["train_variant"].astype(str) == str(combo["train_variant"]))
        & (df["test_variant"].astype(str) == str(combo["test_variant"]))
        & (df["acceptor_label_type"].astype(str) == str(combo["acceptor_label_type"]))
        & (df["task"].astype(str).isin(tasks))
    )
    out: dict[str, set[str]] = {}
    for task, group in df.loc[mask].groupby("task", sort=False):
        out[str(task)] = set(group["label"].astype(str))
    return out


def main() -> None:
    args = parse_args()
    predictions_tsv = _resolve(args.predictions_tsv)
    pickled_models_dir = _resolve(args.pickled_models_dir)
    assay_tsv = _resolve(args.assay_tsv)
    assay_feature_cache = _resolve(args.assay_feature_cache)
    db_path = _resolve(args.db)
    output_tsv = _resolve(args.output_tsv) if args.output_tsv else _default_output_path(predictions_tsv)

    for path in (predictions_tsv, assay_tsv, assay_feature_cache, db_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not pickled_models_dir.is_dir():
        raise FileNotFoundError(pickled_models_dir)

    predictions_df = pd.read_csv(predictions_tsv, sep="\t")
    required_cols = {
        "run_id",
        "feature_set",
        "train_variant",
        "test_variant",
        "acceptor_label_type",
        "split",
        "threshold",
        "task",
        "label",
        "fasta_id",
        "y_true",
        "y_score",
        "y_margin",
    }
    missing_cols = sorted(required_cols.difference(predictions_df.columns))
    if missing_cols:
        raise ValueError(f"Predictions TSV is missing required columns: {missing_cols}")
    input_test_ids = set(
        predictions_df.loc[
            (predictions_df["split"].astype(str) == "test")
            & (predictions_df["threshold"].astype(str) == "test_set"),
            "fasta_id",
        ].astype(str)
    )

    db = load_database(db_path)
    assay_truth = load_assay_truth(assay_tsv, db)
    assay_ids = sorted(assay_truth)
    if not assay_ids:
        raise ValueError(f"No assay IDs found in {assay_tsv}")
    feature_cache = load_prediction_feature_cache(assay_feature_cache)

    tasks = set(_parse_csv(args.tasks))
    unsupported_tasks = sorted(tasks.difference(MODEL_TASK_FAMILIES))
    if unsupported_tasks:
        raise ValueError(
            "Only tasks with saved bundle models can be scored directly: "
            f"{sorted(MODEL_TASK_FAMILIES)}; requested {unsupported_tasks}"
        )
    feature_sets = _parse_csv(args.feature_sets)
    if not feature_sets:
        feature_sets = sorted(
            predictions_df.loc[
                (predictions_df["split"].astype(str) == "test")
                & (predictions_df["threshold"].astype(str) == "test_set"),
                "feature_set",
            ].astype(str).unique()
        )
    test_variants = _parse_csv(args.test_variants)

    combos = _prediction_combos(predictions_df, feature_sets, test_variants)
    if combos.empty:
        raise ValueError("No test/test_set prediction combinations matched the requested feature sets/variants.")

    derived_tasks: set[str] = set()
    class_to_superclasses: dict[str, set[str]] = {}
    class_to_pathways: dict[str, set[str]] = {}
    if args.include_derived_acceptor_levels:
        if "acceptor_class" not in tasks:
            raise ValueError("--include-derived-acceptor-levels requires acceptor_class in --tasks")
        derived_tasks = set(ACCEPTOR_TASKS).difference({"acceptor_class"})
        class_to_superclasses, class_to_pathways = build_acceptor_level_maps(db)

    appended_rows = []
    skipped_combos = []
    for _, combo in combos.iterrows():
        feature_set = str(combo["feature_set"])
        feature_tag = canonical_feature_tag(feature_set)
        bundle_path = pickled_models_dir / f"battery_{feature_tag}_trained_models.pkl"
        if not bundle_path.is_file():
            raise FileNotFoundError(f"Missing model bundle for feature_set={feature_set}: {bundle_path}")

        label_tasks = tasks | derived_tasks
        labels_by_task = _labels_for_combo(predictions_df, combo, label_tasks)
        direct_labels = {task: labels_by_task.get(task, set()) for task in tasks}
        try:
            scored = _score_bundle_for_variant(
                bundle_path=bundle_path,
                feature_cache=feature_cache,
                target_ids=assay_ids,
                test_variant=str(combo["test_variant"]),
                allowed_labels_by_task=direct_labels,
            )
        except KeyError as exc:
            if args.strict_missing_variants:
                raise
            skipped_combos.append(
                {
                    "feature_set": feature_set,
                    "test_variant": str(combo["test_variant"]),
                    "reason": str(exc),
                }
            )
            continue
        if derived_tasks:
            scored = _derive_acceptor_rows(
                scored,
                class_to_superclasses=class_to_superclasses,
                class_to_pathways=class_to_pathways,
            )

        for fasta_id in assay_ids:
            for task in sorted(label_tasks):
                allowed_labels = labels_by_task.get(task, set())
                for label, score, margin in scored.get(fasta_id, {}).get(task, []):
                    if label not in allowed_labels:
                        continue
                    appended_rows.append(
                        {
                            "run_id": combo["run_id"],
                            "feature_set": feature_set,
                            "train_variant": combo["train_variant"],
                            "test_variant": combo["test_variant"],
                            "acceptor_label_type": combo["acceptor_label_type"],
                            "split": "test",
                            "threshold": "test_set",
                            "task": task,
                            "label": label,
                            "fasta_id": fasta_id,
                            "y_true": int(label in assay_truth[fasta_id].get(task, set())),
                            "y_score": float(score),
                            "y_margin": float(margin),
                        }
                    )

    append_df = pd.DataFrame(appended_rows, columns=list(predictions_df.columns))
    if append_df.empty:
        raise ValueError("Scoring completed but produced no appendable rows.")

    out_df = predictions_df
    if args.replace_existing_assay_rows:
        out_df = out_df.loc[~out_df["fasta_id"].astype(str).isin(set(assay_ids))].copy()
    out_df = pd.concat([out_df, append_df], ignore_index=True)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_tsv, sep="\t", index=False)

    print(f"Wrote {output_tsv}")
    print(f"Input test IDs: {len(input_test_ids)}")
    print(f"Assay IDs appended: {len(assay_ids)} ({', '.join(assay_ids)})")
    print(f"Output test IDs: {len(input_test_ids | set(assay_ids))}")
    print(f"Rows appended: {len(append_df)}")
    if skipped_combos:
        print(f"Skipped unavailable feature/test variants: {len(skipped_combos)}")
        for item in skipped_combos:
            print(f"  {item['feature_set']} / {item['test_variant']}: {item['reason']}")


if __name__ == "__main__":
    main()
