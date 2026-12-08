#!/usr/bin/env python3
"""Train and export classifiers using the earlier pickle-based workflow.

Streamlined v12 classifier training script.

What changed from v11:
- one streamlined concat-focused entrypoint (function + structure features)
- consolidated outputs per invocation:
  - <results_dir>/v12/<run_name>/results/run_<index>/metrics_v12_<index>.json
  - <results_dir>/v12/<run_name>/results/run_<index>/summary_v12_<index>.tsv
  - optional <results_dir>/v12/<run_name>/results/run_<index>/predictions_v12_<index>.tsv
  - <results_dir>/v12/<run_name>/results/run_<index>/run_config_v12_<index>.json
  - frozen params under <results_dir>/v12/<run_name>/params by default
- reduced scope to core metrics: AUPR, AUROC, mean_margin
- simplified evaluation: LOOCV + optional held-out test

Usage examples:

1) Fresh full workflow (recommended; starts a new timestamped run and writes
   architecture, battery, params, and superclass outputs together):
python code/ml/train_function_classifier.py \
    --stage all \
    --func_logit_cache data/ml/cache_func_logits.pt \
    --struc_embed_cache data/ml/cache_struc_embeddings.pt \
    --fasta_file data/database/BAHDv8.pfam.fa \
    --results_dir data/ml/results \
    --primary_variant esm3_func_logit_struc_step10 \
    --variant_options primary \
    --test_variant_options esm3_func_logit_struc_step10,esm3_func_logit_struc_step1,esm3_func_logit_seq_step10,esm3_func_logit_seq_step1 \
    --battery_modes concat,esm3_struc_embed,func_logit,esmc_seq_embed \
    --acceptor_label_types class,superclass,pathway \
    --identity_thresholds 100,95,90,80,70 \
    --params_key primary_concat

2) Architecture stage only (fresh start; writes frozen params artifact and
   architecture metrics for donor + requested acceptor label types):
python code/ml/train_function_classifier.py \
    --stage architecture \
    --func_logit_cache data/ml/cache_func_logits.pt \
    --struc_embed_cache data/ml/cache_struc_embeddings.pt \
    --fasta_file data/database/BAHDv8.pfam.fa \
    --results_dir data/ml/results \
    --primary_variant esm3_func_logit_struc_step10 \
    --variant_options primary \
    --acceptor_label_types class,superclass,pathway \
    --identity_thresholds 100 \
    --params_key primary_concat

3) Battery stage only (reuse params from the same run folder after architecture
   has already been run):
python code/ml/train_function_classifier.py \
    --stage battery \
    --func_logit_cache data/ml/cache_func_logits.pt \
    --struc_embed_cache data/ml/cache_struc_embeddings.pt \
    --fasta_file data/database/BAHDv8.pfam.fa \
    --results_dir data/ml/results \
    --run_name <existing_run_name> \
    --primary_variant esm3_func_logit_struc_step10 \
    --test_variant_options esm3_func_logit_struc_step10,esm3_func_logit_struc_step1,esm3_func_logit_seq_step10,esm3_func_logit_seq_step1 \
    --battery_modes concat,esm3_struc_embed,func_logit,esmc_seq_embed \
    --acceptor_label_types class,superclass,pathway \
    --identity_thresholds 100,95,90,80,70 \
    --params_key primary_concat \
    --reuse_frozen_params

4) After training, summarize the run and generate the comparison figures:
python code/ml/aggregate_summary.py \
    --run_name <run_name_from_training>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pickle
import random
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from experiment_matrix import build_run_id, parse_variant_options, resolve_test_variants
from reporting import make_summary_row, write_json, write_predictions_tsv, write_summary_tsv
from utils import (
    build_acceptor_targets,
    build_base_dataset,
    build_donor_targets,
    build_threshold_index_map,
    compute_binary_metrics,
    ensure_cdhit_clusters,
    fit_and_predict_binary,
    identity_metadata,
    load_cache,
    load_sequences_for_ids,
    micro_metrics_from_predictions,
    normalize_identity_thresholds,
    prepare_embeddings,
    resolve_label_index,
    run_loocv_binary,
    subset_dataset,
    to_poolable_tensor,
    weighted_metrics,
    write_subset_fasta,
)


TUNING_PARAM_GRID = [
    {
        "clf__estimator__solver": ["liblinear"],
        "clf__estimator__penalty": ["l1", "l2"],
        "clf__estimator__C": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
        "clf__estimator__tol": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e-0],
    },
    {
        "clf__estimator__solver": ["lbfgs"],
        "clf__estimator__penalty": ["l2"],
        "clf__estimator__C": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
        "clf__estimator__tol": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e-0],
    },
]
BASE_C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
BASE_TOL_VALUES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]

FUNC_VARIANT_ALIAS_MAP = {
    "structure_steps10": "esm3_func_logit_struc_step10",
    "structure_steps1": "esm3_func_logit_struc_step1",
    "sequence_steps10": "esm3_func_logit_seq_step10",
    "sequence_steps1": "esm3_func_logit_seq_step1",
}
STRUCT_EMBED_ALIAS_MAP = {
    "esm3_embedding_structure_steps1": "esm3_struc_embed",
    "esmc_embedding_sequence_steps1": "esmc_seq_embed",
}
MODE_EXPORT_ALIAS_MAP = {
    "concat": "esm3_concat",
    "func_logit": "esm3_func_logit",
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}
PRIMARY_STRUCTURE_EMBED_ALIAS = "esm3_struc_embed"
PRIMARY_ARCHITECTURE_MODE = "concat"
ALLOWED_TUNING_SPLITS = (3, 4, 5)


def mode_export_alias(mode_name: str) -> str:
    return MODE_EXPORT_ALIAS_MAP.get(str(mode_name), str(mode_name))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streamlined BAHD function classifier trainer (v12).")
    parser.add_argument("--func_logit_cache", default="data/ml/cache_func_logits.pt")
    parser.add_argument("--struc_embed_cache", default="data/ml/cache_struc_embeddings.pt")
    parser.add_argument("--fasta_file", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument(
        "--run_name",
        default=None,
        help="Output run folder name under <results_dir>/v12 (default: timestamp).",
    )

    parser.add_argument(
        "--variant_options",
        default="primary",
        help="Comma-separated function variants or 'all' or 'primary'.",
    )
    parser.add_argument(
        "--primary_variant",
        default="structure_steps10",
        help=(
            "Primary function variant used for scheduling and primary-anchored comparisons "
            "(default: structure_steps10)."
        ),
    )
    parser.add_argument(
        "--test_variant_options",
        default=None,
        help="Optional comma-separated test variants. If omitted, uses --variant_options.",
    )
    parser.add_argument(
        "--battery_modes",
        default="concat",
        help="Comma-separated battery feature modes: concat,func_logit,esm3_struc_embed,esmc_seq_embed.",
    )
    parser.add_argument(
        "--eval_test_set",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train on training split and score test split.",
    )
    parser.add_argument(
        "--stage",
        choices=("architecture", "battery", "all"),
        default="all",
        help=(
            "architecture=input/architecture selection; "
            "battery=primary concat practical evaluations; "
            "all=runs architecture then battery."
        ),
    )
    parser.add_argument(
        "--params_dir",
        default=None,
        help=(
            "Directory used to save/load frozen tuned params artifacts. "
            "Default: <results_dir>/v12/<run_name>/params."
        ),
    )
    parser.add_argument(
        "--params_key",
        default="primary_concat",
        help="Stable artifact key under --params_dir.",
    )
    parser.add_argument(
        "--reuse_frozen_params",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load frozen params artifact for battery stage when available.",
    )

    parser.add_argument(
        "--acceptor_label_types",
        default="class,superclass,pathway",
        help="Comma-separated label types to run: class,superclass,pathway.",
    )
    parser.add_argument("--min_acceptor_class_size", type=int, default=5)
    parser.add_argument("--identity_thresholds", default="100")
    parser.add_argument("--cdhit_bin", default="cd-hit")
    parser.add_argument(
        "--cdhit_dir",
        default="data/ml/cdhit",
        help="Shared directory for CD-HIT subset/clusters (reused across runs).",
    )
    parser.add_argument(
        "--pickled_models_dir",
        default=None,
        help=(
            "Optional directory for pickled per-mode donor + acceptor binary model bundles. "
            "Default: <results_dir>/v12/<run_name>/pickled_models."
        ),
    )
    parser.add_argument(
        "--pickle_below_threshold_models",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Train+pickle per-mode donor + acceptor-class model bundles, including "
            "acceptor classes below --min_acceptor_class_size (not used in evaluation metrics)."
        ),
    )
    parser.add_argument("--logistic_c", type=float, default=1.0)
    parser.add_argument("--logistic_max_iter", type=int, default=5000)
    parser.add_argument(
        "--tuning_n_splits",
        default="5",
        help="Comma-separated CV split options for iterative tuning (allowed: 3,4,5).",
    )
    parser.add_argument(
        "--tune_logistic_grid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune logistic params once and reuse across all runs.",
    )
    parser.add_argument(
        "--share_refinement_across_modes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use a shared, mutually comparable tuning grid across architecture modes based on "
            "current-run prior optima (default: true)."
        ),
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-1,
        help="LOOCV worker count. Use -1 to use all available CPU cores (default).",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show progress bars for architecture mode and LOOCV labels/folds.",
    )
    parser.add_argument("--random_seed", type=int, default=1)
    parser.add_argument(
        "--write_predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write per-example predictions to predictions_v12.tsv.",
    )
    parser.add_argument(
        "--aggregate_mode",
        choices=("weighted", "both"),
        default="weighted",
        help=(
            "Aggregate rows to emit for each task: "
            "weighted=only weighted_by_class_size, "
            "both=weighted_by_class_size + unweighted_by_class_size."
        ),
    )
    args = parser.parse_args()

    if args.min_acceptor_class_size < 1:
        parser.error("--min_acceptor_class_size must be >= 1.")
    if args.n_jobs == 0 or args.n_jobs < -1:
        parser.error("--n_jobs must be >= 1 or -1 (all cores).")
    if args.logistic_max_iter < 1:
        parser.error("--logistic_max_iter must be >= 1.")
    valid_acceptor = {"class", "superclass", "pathway"}
    parsed_acceptor_types: List[str] = []
    for part in [p.strip().lower() for p in str(args.acceptor_label_types).split(",") if p.strip()]:
        if part not in valid_acceptor:
            parser.error(
                f"Invalid acceptor label type '{part}'. Choices: class,superclass,pathway."
            )
        if part not in parsed_acceptor_types:
            parsed_acceptor_types.append(part)
    if not parsed_acceptor_types:
        parser.error("No acceptor label types were parsed from --acceptor_label_types.")
    args.acceptor_label_types = parsed_acceptor_types

    try:
        args.identity_thresholds = normalize_identity_thresholds(args.identity_thresholds)
    except ValueError as exc:
        parser.error(str(exc))
    split_parts = [part.strip() for part in str(args.tuning_n_splits).split(",") if part.strip()]
    split_values: List[int] = []
    for part in split_parts:
        try:
            value = int(part)
        except ValueError:
            parser.error(f"Invalid split value in --tuning_n_splits: '{part}'")
        if value not in ALLOWED_TUNING_SPLITS:
            parser.error(
                f"--tuning_n_splits only supports {ALLOWED_TUNING_SPLITS}; received '{value}'."
            )
        if value not in split_values:
            split_values.append(value)
    if not split_values:
        parser.error("--tuning_n_splits must contain at least one value.")
    args.tuning_n_splits = sorted(split_values)

    if not args.struc_embed_cache:
        parser.error("--struc_embed_cache must be provided.")
    valid_battery_modes = {"concat", "func_logit", "esm3_struc_embed", "esmc_seq_embed"}
    parsed_modes: List[str] = []
    for part in [p.strip().lower() for p in str(args.battery_modes).split(",") if p.strip()]:
        if part not in valid_battery_modes:
            parser.error(
                f"Invalid --battery_modes entry '{part}'. "
                "Choices: concat,func_logit,esm3_struc_embed,esmc_seq_embed."
            )
        if part not in parsed_modes:
            parsed_modes.append(part)
    if not parsed_modes:
        parser.error("--battery_modes must include at least one mode.")
    args.battery_modes = parsed_modes

    return args


def default_logistic_params(logistic_c: float, max_iter: int) -> Dict[str, Any]:
    return {
        "C": float(logistic_c),
        "penalty": "l2",
        "solver": "liblinear",
        "tol": 1e-4,
        "class_weight": "balanced",
        "max_iter": int(max_iter),
        "fit_intercept": True,
    }


def _micro_aupr_scorer(estimator, X, y) -> float:
    try:
        if hasattr(estimator, "decision_function"):
            scores = estimator.decision_function(X)
        else:
            scores = estimator.predict_proba(X)
    except Exception:
        return 0.0
    y_arr = np.asarray(y)
    score_arr = np.asarray(scores)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if score_arr.ndim == 1:
        score_arr = score_arr.reshape(-1, 1)
    if y_arr.size == 0 or int(y_arr.sum()) == 0:
        return 0.0
    try:
        score = float(average_precision_score(y_arr, score_arr, average="micro"))
    except Exception:
        return 0.0
    return score if np.isfinite(score) else 0.0


def _micro_auroc_scorer(estimator, X, y) -> float:
    try:
        if hasattr(estimator, "decision_function"):
            scores = estimator.decision_function(X)
        else:
            scores = estimator.predict_proba(X)
    except Exception:
        return 0.0
    y_arr = np.asarray(y)
    score_arr = np.asarray(scores)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if score_arr.ndim == 1:
        score_arr = score_arr.reshape(-1, 1)
    if y_arr.size == 0 or int(y_arr.sum()) == 0:
        return 0.0
    try:
        score = float(roc_auc_score(y_arr, score_arr, average="micro"))
    except Exception:
        return 0.0
    return score if np.isfinite(score) else 0.0


def _expand_around(center: float, factors: Iterable[float], low: float, high: float) -> List[float]:
    values: List[float] = []
    for factor in factors:
        value = float(center) * float(factor)
        value = max(low, min(high, value))
        values.append(value)
    return values


def build_param_grid_for_family(local_ref: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    c_values = set(float(x) for x in BASE_C_VALUES)
    tol_values = set(float(x) for x in BASE_TOL_VALUES)
    if local_ref:
        ref_c = local_ref.get("C")
        ref_tol = local_ref.get("tol")
        if isinstance(ref_c, (int, float)):
            # Keep refinement steps at exact orders of magnitude only.
            for value in _expand_around(float(ref_c), [0.1, 1.0, 10.0], 1e-12, 1e12):
                c_values.add(round(float(value), 10))
        if isinstance(ref_tol, (int, float)):
            # Keep refinement steps at exact orders of magnitude only.
            for value in _expand_around(float(ref_tol), [0.1, 1.0, 10.0], 1e-12, 1e12):
                tol_values.add(round(float(value), 12))
    c_sorted = sorted(c_values)
    tol_sorted = sorted(tol_values)
    return [
        {
            "clf__estimator__solver": ["liblinear"],
            "clf__estimator__penalty": ["l1", "l2"],
            "clf__estimator__C": c_sorted,
            "clf__estimator__tol": tol_sorted,
        },
        {
            "clf__estimator__solver": ["lbfgs"],
            "clf__estimator__penalty": ["l2"],
            "clf__estimator__C": c_sorted,
            "clf__estimator__tol": tol_sorted,
        },
    ]


def build_param_grid_for_family_refs(refs: Sequence[Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    c_values = set(float(x) for x in BASE_C_VALUES)
    tol_values = set(float(x) for x in BASE_TOL_VALUES)
    for local_ref in refs:
        if not isinstance(local_ref, dict):
            continue
        ref_c = local_ref.get("C")
        ref_tol = local_ref.get("tol")
        if isinstance(ref_c, (int, float)):
            for value in _expand_around(float(ref_c), [0.1, 1.0, 10.0], 1e-12, 1e12):
                c_values.add(round(float(value), 10))
        if isinstance(ref_tol, (int, float)):
            for value in _expand_around(float(ref_tol), [0.1, 1.0, 10.0], 1e-12, 1e12):
                tol_values.add(round(float(value), 12))
    c_sorted = sorted(c_values)
    tol_sorted = sorted(tol_values)
    return [
        {
            "clf__estimator__solver": ["liblinear"],
            "clf__estimator__penalty": ["l1", "l2"],
            "clf__estimator__C": c_sorted,
            "clf__estimator__tol": tol_sorted,
        },
        {
            "clf__estimator__solver": ["lbfgs"],
            "clf__estimator__penalty": ["l2"],
            "clf__estimator__C": c_sorted,
            "clf__estimator__tol": tol_sorted,
        },
    ]


def _extract_grid_bounds(param_grid: Optional[List[Dict[str, Any]]]) -> Dict[str, Optional[float]]:
    if not param_grid:
        return {"c_min": None, "c_max": None, "tol_min": None, "tol_max": None}
    c_values: List[float] = []
    tol_values: List[float] = []
    for item in param_grid:
        if not isinstance(item, dict):
            continue
        for val in item.get("clf__estimator__C") or []:
            try:
                c_values.append(float(val))
            except Exception:
                continue
        for val in item.get("clf__estimator__tol") or []:
            try:
                tol_values.append(float(val))
            except Exception:
                continue
    return {
        "c_min": min(c_values) if c_values else None,
        "c_max": max(c_values) if c_values else None,
        "tol_min": min(tol_values) if tol_values else None,
        "tol_max": max(tol_values) if tol_values else None,
    }


def _is_close_value(a: Optional[float], b: Optional[float], rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= max(abs_tol, rel_tol * max(abs(float(a)), abs(float(b))))


def _order_magnitude_step(value: Optional[float], direction: str) -> Optional[float]:
    if value is None:
        return None
    if float(value) <= 0.0:
        return None
    if direction == "lower":
        return float(value) / 10.0
    if direction == "upper":
        return float(value) * 10.0
    return None


def build_boundary_recommendation(
    *,
    mode_name: str,
    family_name: str,
    tuned_best: Optional[Dict[str, Any]],
    param_grid: Optional[List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(tuned_best, dict):
        return None
    bounds = _extract_grid_bounds(param_grid)
    best_c = tuned_best.get("C")
    best_tol = tuned_best.get("tol")
    try:
        best_c_f = float(best_c) if best_c is not None else None
    except Exception:
        best_c_f = None
    try:
        best_tol_f = float(best_tol) if best_tol is not None else None
    except Exception:
        best_tol_f = None

    c_direction = None
    if _is_close_value(best_c_f, bounds["c_min"]):
        c_direction = "lower"
    elif _is_close_value(best_c_f, bounds["c_max"]):
        c_direction = "upper"
    tol_direction = None
    if _is_close_value(best_tol_f, bounds["tol_min"]):
        tol_direction = "lower"
    elif _is_close_value(best_tol_f, bounds["tol_max"]):
        tol_direction = "upper"

    if c_direction is None and tol_direction is None:
        return None

    return {
        "mode": str(mode_name),
        "task": str(family_name),
        "best_params": {"C": best_c_f, "tol": best_tol_f},
        "grid_bounds": bounds,
        "boundary_hit": {
            "C": c_direction,
            "tol": tol_direction,
        },
        "suggested_next_order_magnitude": {
            "C": _order_magnitude_step(best_c_f, c_direction) if c_direction else None,
            "tol": _order_magnitude_step(best_tol_f, tol_direction) if tol_direction else None,
        },
    }


def _trial_metric(row: Dict[str, Any], key_primary: str, key_fallback: str) -> Optional[float]:
    value = row.get(key_primary)
    if value is None:
        value = row.get(key_fallback)
    try:
        return float(value) if value is not None else None
    except Exception:
        return None


def _trial_signature(
    *,
    n_splits: Any,
    C: Any,
    penalty: Any,
    solver: Any,
    tol: Any,
) -> Optional[Tuple[int, str, str, str, str]]:
    try:
        split_i = int(n_splits)
        c_s = f"{float(C):.12g}"
        tol_s = f"{float(tol):.12g}"
    except Exception:
        return None
    return (split_i, c_s, str(penalty), str(solver), tol_s)


def _dedupe_trials_best(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_sig: Dict[Tuple[int, str, str, str, str], Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sig = _trial_signature(
            n_splits=row.get("n_splits"),
            C=row.get("C"),
            penalty=row.get("penalty"),
            solver=row.get("solver"),
            tol=row.get("tol"),
        )
        if sig is None:
            continue
        current = by_sig.get(sig)
        row_aupr = _trial_metric(row, "micro_aupr_cv", "mean_micro_aupr_cv")
        cur_aupr = _trial_metric(current, "micro_aupr_cv", "mean_micro_aupr_cv") if current else None
        if current is None:
            by_sig[sig] = dict(row)
            continue
        if row_aupr is None:
            continue
        if cur_aupr is None or row_aupr > cur_aupr:
            by_sig[sig] = dict(row)
            continue
        if row_aupr == cur_aupr:
            row_auroc = _trial_metric(row, "micro_auroc_cv", "mean_micro_auroc_cv")
            cur_auroc = _trial_metric(current, "micro_auroc_cv", "mean_micro_auroc_cv")
            if row_auroc is not None and (cur_auroc is None or row_auroc > cur_auroc):
                by_sig[sig] = dict(row)
    return list(by_sig.values())


def _best_trial_row(rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    ranked: List[Tuple[float, float, Dict[str, Any]]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        aupr = _trial_metric(row, "micro_aupr_cv", "mean_micro_aupr_cv")
        if aupr is None:
            continue
        auroc = _trial_metric(row, "micro_auroc_cv", "mean_micro_auroc_cv")
        ranked.append((float(aupr), float(auroc) if auroc is not None else float("-inf"), row))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return dict(ranked[0][2])


def _singleton_param_grid_unseen(
    param_grid: Optional[List[Dict[str, Any]]],
    *,
    n_splits: int,
    seen_signatures: Sequence[Tuple[int, str, str, str, str]],
) -> List[Dict[str, Any]]:
    if not param_grid:
        return []
    seen = set(seen_signatures)
    out: List[Dict[str, Any]] = []
    for block in param_grid:
        if not isinstance(block, dict):
            continue
        solvers = list(block.get("clf__estimator__solver") or [])
        penalties = list(block.get("clf__estimator__penalty") or [])
        c_values = list(block.get("clf__estimator__C") or [])
        tol_values = list(block.get("clf__estimator__tol") or [])
        for solver in solvers:
            for penalty in penalties:
                for c_val in c_values:
                    for tol_val in tol_values:
                        sig = _trial_signature(
                            n_splits=n_splits,
                            C=c_val,
                            penalty=penalty,
                            solver=solver,
                            tol=tol_val,
                        )
                        if sig is None or sig in seen:
                            continue
                        out.append(
                            {
                                "clf__estimator__solver": [str(solver)],
                                "clf__estimator__penalty": [str(penalty)],
                                "clf__estimator__C": [float(c_val)],
                                "clf__estimator__tol": [float(tol_val)],
                            }
                        )
    return out


def collect_prior_architecture_tuning_trials(
    *,
    run_results_dir: Path,
) -> Tuple[Dict[Tuple[str, str], List[Dict[str, Any]]], List[Path]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    source_files: List[Path] = []
    if not run_results_dir.is_dir():
        return grouped, source_files
    metrics_paths = sorted(run_results_dir.glob("run_*/metrics_v12_*.json"))
    for metrics_path in metrics_paths:
        try:
            with metrics_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            continue
        trials = payload.get("architecture_tuning_trials") or []
        if not isinstance(trials, list):
            continue
        source_files.append(metrics_path)
        for item in trials:
            if not isinstance(item, dict):
                continue
            mode = item.get("mode")
            task = item.get("task")
            if not mode or not task:
                continue
            row = {
                "mode": str(mode),
                "task": str(task),
                "n_splits": item.get("n_splits"),
                "C": item.get("C"),
                "penalty": item.get("penalty"),
                "solver": item.get("solver"),
                "tol": item.get("tol"),
                "mean_micro_aupr_cv": item.get("micro_aupr_cv"),
                "mean_micro_auroc_cv": item.get("micro_auroc_cv"),
                "rank_micro_aupr_cv": item.get("rank_micro_aupr_cv"),
                "rank_micro_auroc_cv": item.get("rank_micro_auroc_cv"),
            }
            key = (str(mode), str(task))
            grouped.setdefault(key, []).append(row)
    for key, rows in list(grouped.items()):
        grouped[key] = _dedupe_trials_best(rows)
    return grouped, source_files


def find_prior_mode_params_in_run(
    *,
    run_results_dir: Path,
    primary_variant: str,
    structure_variant: str,
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], List[Path]]:
    prior: Dict[str, Dict[str, Dict[str, Any]]] = {}
    matched_files: List[Path] = []
    if not run_results_dir.is_dir():
        return prior, matched_files
    for metrics_path in sorted(run_results_dir.glob("run_*/metrics_v12_*.json")):
        try:
            with metrics_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            continue
        config = payload.get("config", {})
        if str(config.get("primary_variant")) != str(primary_variant):
            continue
        if str(config.get("primary_structure_embed")) != str(structure_variant):
            continue
        runs = payload.get("architecture_runs") or []
        if not isinstance(runs, list) or not runs:
            continue
        matched_files.append(metrics_path)
        for run in runs:
            mode_name = run.get("mode")
            params = run.get("params")
            if not mode_name or not isinstance(params, dict):
                continue
            donor = params.get("donor")
            acceptor = params.get("acceptor_class")
            if not isinstance(donor, dict) or not isinstance(acceptor, dict):
                continue
            prior[str(mode_name)] = {
                "donor": dict(donor),
                "acceptor_class": dict(acceptor),
            }
    return prior, matched_files


def tune_logistic_family_params(
    X: np.ndarray,
    y_matrix: np.ndarray,
    *,
    family_name: str,
    n_splits: int,
    logistic_max_iter: int,
    param_grid: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    y = np.asarray(y_matrix, dtype=int)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.shape[0] != X.shape[0] or y.shape[1] == 0:
        return None
    if int(y.sum()) == 0:
        return None

    label_positive_counts = y.sum(axis=0)
    informative_cols = [idx for idx, count in enumerate(label_positive_counts) if 0 < int(count) < y.shape[0]]
    if not informative_cols:
        return None
    n_samples = int(y.shape[0])
    stable_cols = [
        idx
        for idx in informative_cols
        if int(label_positive_counts[idx]) >= n_splits
        and int(n_samples - label_positive_counts[idx]) >= n_splits
    ]
    y_fit = y[:, stable_cols] if stable_cols else y[:, informative_cols]
    if y_fit.shape[1] == 0:
        return None

    if family_name == "donor":
        strat_labels = y_fit[:, 0]
        if y_fit.shape[1] > 1:
            strat_labels = y_fit.dot(1 << np.arange(y_fit.shape[1], dtype=int))
        unique, counts = np.unique(strat_labels, return_counts=True)
        if unique.size > 1 and counts.min() >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
            cv_iter = cv.split(X, strat_labels)
        else:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=1)
            cv_iter = cv.split(X)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=1)
        cv_iter = cv.split(X)

    base_estimator = LogisticRegression(
        class_weight="balanced",
        max_iter=int(logistic_max_iter),
        fit_intercept=True,
    )
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", OneVsRestClassifier(base_estimator, n_jobs=1)),
        ]
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=(param_grid or TUNING_PARAM_GRID),
        scoring={
            "micro_aupr": _micro_aupr_scorer,
            "micro_auroc": _micro_auroc_scorer,
        },
        cv=cv_iter,
        n_jobs=-1,
        refit="micro_aupr",
        verbose=0,
    )
    with np.errstate(all="ignore"):
        with torch.no_grad():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    search.fit(X, y_fit)
            except Exception:
                return None

    best = search.best_params_
    cv_results = search.cv_results_
    trial_rows: List[Dict[str, Any]] = []
    params_rows = list(cv_results.get("params") or [])
    for idx, raw_params in enumerate(params_rows):
        if not isinstance(raw_params, dict):
            continue
        trial_rows.append(
            {
                "family": str(family_name),
                "n_splits": int(n_splits),
                "C": float(raw_params.get("clf__estimator__C")),
                "penalty": str(raw_params.get("clf__estimator__penalty")),
                "solver": str(raw_params.get("clf__estimator__solver")),
                "tol": float(raw_params.get("clf__estimator__tol")),
                "mean_micro_aupr_cv": float(cv_results["mean_test_micro_aupr"][idx]),
                "std_micro_aupr_cv": float(cv_results["std_test_micro_aupr"][idx]),
                "rank_micro_aupr_cv": int(cv_results["rank_test_micro_aupr"][idx]),
                "mean_micro_auroc_cv": float(cv_results["mean_test_micro_auroc"][idx]),
                "std_micro_auroc_cv": float(cv_results["std_test_micro_auroc"][idx]),
                "rank_micro_auroc_cv": int(cv_results["rank_test_micro_auroc"][idx]),
            }
        )
    best_idx = int(search.best_index_) if search.best_index_ is not None else None
    best_micro_auroc_cv = (
        float(cv_results["mean_test_micro_auroc"][best_idx]) if best_idx is not None else None
    )
    return {
        "C": float(best["clf__estimator__C"]),
        "penalty": str(best["clf__estimator__penalty"]),
        "solver": str(best["clf__estimator__solver"]),
        "tol": float(best["clf__estimator__tol"]),
        "class_weight": "balanced",
        "max_iter": int(logistic_max_iter),
        "fit_intercept": True,
        "micro_aupr_cv": float(search.best_score_),
        "micro_auroc_cv": best_micro_auroc_cv,
        "n_labels_used": int(y_fit.shape[1]),
        "n_labels_informative": int(len(informative_cols)),
        "n_splits": int(n_splits),
        "grid_trials": trial_rows,
    }


def tune_logistic_family_params_across_splits(
    X: np.ndarray,
    y_matrix: np.ndarray,
    *,
    family_name: str,
    split_options: Sequence[int],
    logistic_max_iter: int,
    param_grid: Optional[List[Dict[str, Any]]] = None,
    prior_trials: Optional[Sequence[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    unique_splits = sorted({int(value) for value in split_options})
    if not unique_splits:
        return None
    candidates: List[Dict[str, Any]] = []
    all_grid_trials_map: Dict[Tuple[int, str, str, str, str], Dict[str, Any]] = {}
    prior_rows_all = _dedupe_trials_best(list(prior_trials or []))
    prior_count_total = 0
    new_count_total = 0
    for n_splits in unique_splits:
        prior_rows_split = [
            row
            for row in prior_rows_all
            if int(row.get("n_splits", -1)) == int(n_splits)
        ]
        seen_split = []
        for row in prior_rows_split:
            sig = _trial_signature(
                n_splits=row.get("n_splits"),
                C=row.get("C"),
                penalty=row.get("penalty"),
                solver=row.get("solver"),
                tol=row.get("tol"),
            )
            if sig is not None:
                seen_split.append(sig)
        split_param_grid = _singleton_param_grid_unseen(
            param_grid,
            n_splits=int(n_splits),
            seen_signatures=seen_split,
        )
        tuned = None
        if split_param_grid:
            tuned = tune_logistic_family_params(
                X,
                y_matrix,
                family_name=family_name,
                n_splits=n_splits,
                logistic_max_iter=logistic_max_iter,
                param_grid=split_param_grid,
            )
        new_rows_split = list((tuned or {}).get("grid_trials") or [])
        prior_count_total += int(len(prior_rows_split))
        new_count_total += int(len(new_rows_split))
        merged_rows_split = _dedupe_trials_best([*prior_rows_split, *new_rows_split])
        best_row = _best_trial_row(merged_rows_split)
        if best_row is None:
            continue
        best_micro_aupr = _trial_metric(best_row, "micro_aupr_cv", "mean_micro_aupr_cv")
        best_micro_auroc = _trial_metric(best_row, "micro_auroc_cv", "mean_micro_auroc_cv")
        if best_micro_aupr is None:
            continue
        n_labels_used = int((tuned or {}).get("n_labels_used") or 0)
        n_labels_informative = int((tuned or {}).get("n_labels_informative") or 0)
        candidate = {
            "C": float(best_row.get("C")),
            "penalty": str(best_row.get("penalty")),
            "solver": str(best_row.get("solver")),
            "tol": float(best_row.get("tol")),
            "class_weight": "balanced",
            "max_iter": int(logistic_max_iter),
            "fit_intercept": True,
            "micro_aupr_cv": float(best_micro_aupr),
            "micro_auroc_cv": float(best_micro_auroc) if best_micro_auroc is not None else None,
            "n_labels_used": int(n_labels_used),
            "n_labels_informative": int(n_labels_informative),
            "n_splits": int(n_splits),
            "grid_trials": merged_rows_split,
        }
        candidates.append(candidate)
        for row in merged_rows_split:
            sig = _trial_signature(
                n_splits=row.get("n_splits"),
                C=row.get("C"),
                penalty=row.get("penalty"),
                solver=row.get("solver"),
                tol=row.get("tol"),
            )
            if sig is None:
                continue
            prev = all_grid_trials_map.get(sig)
            row_aupr = _trial_metric(row, "micro_aupr_cv", "mean_micro_aupr_cv")
            prev_aupr = _trial_metric(prev, "micro_aupr_cv", "mean_micro_aupr_cv") if prev else None
            if prev is None or (
                row_aupr is not None and (prev_aupr is None or row_aupr > prev_aupr)
            ):
                all_grid_trials_map[sig] = dict(row)

    if not candidates:
        return None
    all_grid_trials = list(all_grid_trials_map.values())

    baseline_split = min(unique_splits)
    baseline_labels = None
    for item in candidates:
        if int(item.get("n_splits", -1)) == baseline_split:
            used = int(item.get("n_labels_used", 0))
            if used > 0:
                baseline_labels = used
                break
    if baseline_labels is None:
        baseline_labels = max(max(1, int(item.get("n_labels_used", 0))) for item in candidates)
    baseline_labels = max(1, int(baseline_labels))

    for item in candidates:
        item["coverage_vs_baseline"] = float(item.get("n_labels_used", 0)) / float(baseline_labels)

    best = max(
        candidates,
        key=lambda item: (
            float(item.get("micro_aupr_cv", float("-inf"))),
            float(item.get("coverage_vs_baseline", 0.0)),
            -int(item.get("n_splits", 999)),
        ),
    )
    return {
        "best": dict(best),
        "all_candidates": [dict(item) for item in candidates],
        "all_grid_trials": [dict(item) for item in all_grid_trials],
        "baseline_split": int(baseline_split),
        "baseline_labels": int(baseline_labels),
        "num_prior_trials_used": int(prior_count_total),
        "num_new_trials_run": int(new_count_total),
    }


def choose_run_name(user_value: Optional[str]) -> str:
    if user_value:
        return user_value
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def select_function_variants(cache_data: Dict[str, Any]) -> Tuple[Dict[str, Sequence[torch.Tensor]], List[str], Dict[str, str]]:
    by_variant = cache_data.get("function_logits_by_variant")
    if not by_variant:
        logits = cache_data.get("function_logits")
        if logits is None:
            raise SystemExit("Cache is missing function logits.")
        by_variant = {"default": logits}
    raw_variants = list(cache_data.get("function_logit_variants") or [])
    raw_variants = [variant for variant in raw_variants if variant in by_variant] or list(by_variant.keys())
    canonical_to_cache: Dict[str, str] = {}
    for raw in raw_variants:
        canonical = _canonical_func_variant(str(raw))
        if canonical in canonical_to_cache and canonical_to_cache[canonical] != raw:
            raise SystemExit(
                f"Function variant alias collision after canonicalization: '{canonical}'"
            )
        canonical_to_cache[canonical] = raw
    variants = sorted(canonical_to_cache.keys())
    return by_variant, variants, canonical_to_cache


def _params_artifact_pattern(params_key: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(params_key)}_(\d+)\.json$")


def next_params_artifact_path(params_dir: str, params_key: str) -> Tuple[Path, int]:
    base_dir = Path(params_dir)
    pattern = _params_artifact_pattern(params_key)
    max_index = -1
    if base_dir.is_dir():
        for path in base_dir.glob(f"{params_key}_*.json"):
            match = pattern.match(path.name)
            if not match:
                continue
            max_index = max(max_index, int(match.group(1)))
    next_index = max_index + 1
    return base_dir / f"{params_key}_{next_index}.json", next_index


def latest_params_artifact_path(params_dir: str, params_key: str) -> Optional[Path]:
    base_dir = Path(params_dir)
    pattern = _params_artifact_pattern(params_key)
    best: Optional[Tuple[int, Path]] = None
    if base_dir.is_dir():
        for path in base_dir.glob(f"{params_key}_*.json"):
            match = pattern.match(path.name)
            if not match:
                continue
            idx = int(match.group(1))
            if best is None or idx > best[0]:
                best = (idx, path)
    if best is not None:
        return best[1]
    legacy = base_dir / f"{params_key}.json"
    if legacy.is_file():
        return legacy
    return None


def _collect_metrics_files(results_dir: str) -> List[Path]:
    base = Path(results_dir) / "v12"
    if not base.is_dir():
        return []
    out: List[Path] = []
    # Include both current nested layout and legacy flat layout.
    out.extend(sorted(base.rglob("metrics_v12_*.json")))
    out.extend(sorted(base.rglob("metrics_v12.json")))
    return sorted(out)


def find_prior_mode_params(
    *,
    results_dir: str,
    primary_variant: str,
    structure_variant: str,
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], List[Path]]:
    prior: Dict[str, Dict[str, Dict[str, Any]]] = {}
    matched_files: List[Path] = []
    for metrics_path in _collect_metrics_files(results_dir):
        try:
            with metrics_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            continue
        config = payload.get("config", {})
        if str(config.get("primary_variant")) != str(primary_variant):
            continue
        if str(config.get("primary_structure_embed")) != str(structure_variant):
            continue
        runs = payload.get("architecture_runs") or []
        if not isinstance(runs, list) or not runs:
            continue
        matched_files.append(metrics_path)
        for run in runs:
            mode_name = run.get("mode")
            params = run.get("params")
            if not mode_name or not isinstance(params, dict):
                continue
            donor = params.get("donor")
            acceptor = params.get("acceptor_class")
            if not isinstance(donor, dict) or not isinstance(acceptor, dict):
                continue
            prior[str(mode_name)] = {
                "donor": dict(donor),
                "acceptor_class": dict(acceptor),
            }
    return prior, matched_files


def next_run_output_index(output_dir: Path) -> int:
    run_results_dir = output_dir / "results"
    pattern = re.compile(r"^run_(\d+)$")
    max_index = -1
    if run_results_dir.is_dir():
        for path in run_results_dir.iterdir():
            if not path.is_dir():
                continue
            match = pattern.match(path.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
    # Legacy fallback: infer from old flat-file naming in output_dir.
    legacy_pattern = re.compile(r"^(metrics_v12|summary_v12|predictions_v12|run_config_v12)_(\d+)\.(json|tsv)$")
    if output_dir.is_dir():
        for path in output_dir.iterdir():
            if not path.is_file():
                continue
            match = legacy_pattern.match(path.name)
            if match:
                max_index = max(max_index, int(match.group(2)))
    return max_index + 1


def write_params_artifact(
    *,
    params_dir: str,
    params_key: str,
    payload: Dict[str, Any],
) -> Path:
    out_path, artifact_index = next_params_artifact_path(params_dir, params_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["artifact_key"] = str(params_key)
    payload["artifact_index"] = int(artifact_index)
    payload["artifact_filename"] = out_path.name
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return out_path


def _compact_family_params(payload: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("C", "penalty", "solver", "tol", "class_weight", "max_iter", "fit_intercept")
    return {key: payload[key] for key in keys if key in payload}


def _family_signature(params_by_family: Dict[str, Dict[str, Any]]) -> Tuple[Tuple[str, Any], ...]:
    donor = params_by_family.get("donor", {})
    acceptor = params_by_family.get("acceptor_class", {})
    signature = (
        ("donor_C", donor.get("C")),
        ("donor_penalty", donor.get("penalty")),
        ("donor_solver", donor.get("solver")),
        ("donor_tol", donor.get("tol")),
        ("acceptor_C", acceptor.get("C")),
        ("acceptor_penalty", acceptor.get("penalty")),
        ("acceptor_solver", acceptor.get("solver")),
        ("acceptor_tol", acceptor.get("tol")),
    )
    return signature


def _split_specific_params(
    mode_tuning_details: Dict[str, Any],
    mode_name: str,
    split_value: int,
) -> Optional[Dict[str, Dict[str, Any]]]:
    mode_payload = mode_tuning_details.get(mode_name)
    if not isinstance(mode_payload, dict):
        return None
    out: Dict[str, Dict[str, Any]] = {}
    for family in ("donor", "acceptor_class"):
        family_payload = mode_payload.get(family)
        if not isinstance(family_payload, dict):
            return None
        selected = None
        for item in family_payload.get("all_candidates") or []:
            if int(item.get("n_splits", -1)) == int(split_value):
                selected = item
                break
        if not isinstance(selected, dict):
            return None
        out[family] = _compact_family_params(selected)
    return out


def write_params_variants(
    *,
    base_params_path: Path,
    payload: Dict[str, Any],
    mode_name: str,
) -> List[Path]:
    if not base_params_path.is_file():
        return []
    artifact_index = payload.get("artifact_index")
    if artifact_index is None:
        return []
    split_values = [int(v) for v in (payload.get("tuning_n_splits") or [])]
    if not split_values:
        return []
    mode_tuning_details = payload.get("mode_tuning_details") or {}
    if not isinstance(mode_tuning_details, dict):
        return []

    written_paths: List[Path] = []
    base_params = payload.get("params_by_family") or {}
    if not isinstance(base_params, dict):
        return []

    variant_payload = dict(payload)
    variant_payload["variant_index"] = 0
    variant_payload["variant_kind"] = "primary_best_overall"
    variant_payload["variant_for_split"] = int(payload.get("tuning_selected_n_splits", split_values[0]))
    variant_path = base_params_path.with_name(
        f"{base_params_path.stem}_{0}.json"
    )
    with variant_path.open("w", encoding="utf-8") as handle:
        json.dump(variant_payload, handle, indent=2)
    written_paths.append(variant_path)

    seen = {_family_signature(base_params)}
    variant_idx = 1
    for split_value in split_values:
        split_params = _split_specific_params(mode_tuning_details, mode_name, split_value)
        if split_params is None:
            continue
        signature = _family_signature(split_params)
        if signature in seen:
            continue
        seen.add(signature)
        payload_i = dict(payload)
        payload_i["params_by_family"] = split_params
        payload_i["tuning_selected_n_splits"] = int(split_value)
        payload_i["variant_index"] = int(variant_idx)
        payload_i["variant_kind"] = "split_specific_best"
        payload_i["variant_for_split"] = int(split_value)
        path_i = base_params_path.with_name(f"{base_params_path.stem}_{variant_idx}.json")
        with path_i.open("w", encoding="utf-8") as handle:
            json.dump(payload_i, handle, indent=2)
        written_paths.append(path_i)
        variant_idx += 1
    return written_paths


def build_mode_matrices(
    *,
    primary_variant: str,
    function_train_embeddings: Dict[str, np.ndarray],
    function_test_embeddings: Dict[str, np.ndarray],
    esm3_structure_train: np.ndarray,
    esm3_structure_test: Optional[np.ndarray],
    structure_embeddings_full: Dict[str, np.ndarray],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    test_dataset_present: bool,
    test_variant: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Optional[np.ndarray]]]:
    train_modes: Dict[str, np.ndarray] = {
        "concat": np.concatenate([function_train_embeddings[primary_variant], esm3_structure_train], axis=1),
        "func_logit": function_train_embeddings[primary_variant],
        "esm3_struc_embed": esm3_structure_train,
    }
    if "esmc_seq_embed" in structure_embeddings_full:
        train_modes["esmc_seq_embed"] = structure_embeddings_full["esmc_seq_embed"][train_indices]

    test_modes: Dict[str, Optional[np.ndarray]] = {
        "concat": None,
        "func_logit": None,
        "esm3_struc_embed": None,
        "esmc_seq_embed": None,
    }
    if test_dataset_present and esm3_structure_test is not None:
        test_modes["concat"] = np.concatenate([function_test_embeddings[test_variant], esm3_structure_test], axis=1)
        test_modes["func_logit"] = function_test_embeddings[test_variant]
        test_modes["esm3_struc_embed"] = esm3_structure_test
        if "esmc_seq_embed" in structure_embeddings_full:
            test_modes["esmc_seq_embed"] = structure_embeddings_full["esmc_seq_embed"][test_indices]
    return train_modes, test_modes


def load_params_artifact(params_dir: str, params_key: str) -> Optional[Dict[str, Any]]:
    path = latest_params_artifact_path(params_dir, params_key)
    if path is None:
        return None
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _canonical_func_variant(name: str) -> str:
    return FUNC_VARIANT_ALIAS_MAP.get(name, name)


def _canonical_struct_variant(name: str) -> str:
    return STRUCT_EMBED_ALIAS_MAP.get(name, name)


def _safe_name(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")
    return value or "unknown"


def prepare_structure_matrices(
    *,
    struc_embed_cache: str,
    base_fasta_ids: Sequence[str],
) -> Dict[str, np.ndarray]:
    structure_cache = load_cache(struc_embed_cache)
    structure_variants = (
        structure_cache.get("structure_embeddings_by_variant")
        or structure_cache.get("function_logits_by_variant")
    )
    if not structure_variants:
        raise SystemExit(
            "Structure cache missing structure variants. Expected structure_embeddings_by_variant."
        )
    structure_fasta_ids = list(structure_cache.get("fasta_ids") or [])
    if not structure_fasta_ids:
        raise SystemExit("Structure cache has no FASTA IDs.")
    if set(base_fasta_ids) != set(structure_fasta_ids):
        missing_struct = sorted(set(base_fasta_ids) - set(structure_fasta_ids))
        missing_main = sorted(set(structure_fasta_ids) - set(base_fasta_ids))
        raise SystemExit(
            "FASTA IDs differ between main and structure caches. "
            f"Missing in structure cache: {missing_struct[:10]}; "
            f"missing in main cache: {missing_main[:10]}"
        )
    index_map = {fid: idx for idx, fid in enumerate(structure_fasta_ids)}
    canonical_to_matrix: Dict[str, np.ndarray] = {}
    for raw_variant, source_list in structure_variants.items():
        canonical = _canonical_struct_variant(str(raw_variant))
        if canonical in canonical_to_matrix:
            raise SystemExit(
                f"Structure embed alias collision after canonicalization: '{canonical}'"
            )
        aligned: List[torch.Tensor] = []
        for fid in base_fasta_ids:
            aligned.append(to_poolable_tensor(source_list[index_map[fid]]))
        canonical_to_matrix[canonical] = prepare_embeddings(aligned)
    return canonical_to_matrix


def build_acceptor_target_matrix_for_tuning(
    targets: Dict[str, np.ndarray],
) -> np.ndarray:
    if not targets:
        return np.zeros((0, 0), dtype=int)
    cols = [np.asarray(vec, dtype=int) for _, vec in sorted(targets.items())]
    if not cols:
        return np.zeros((0, 0), dtype=int)
    return np.stack(cols, axis=1)


def train_and_pickle_mode_models(
    *,
    X_train: np.ndarray,
    train_dataset: Dict[str, Any],
    donor_logistic_params: Dict[str, Any],
    acceptor_logistic_params: Dict[str, Any],
    min_acceptor_class_size: int,
    output_dir: Path,
    primary_variant: str,
    mode_name: str,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_alias = mode_export_alias(mode_name)
    label_names = train_dataset["label_names"]
    label_matrix = np.asarray(train_dataset["label_matrix"])
    members = train_dataset["acceptor_classes_per_seq"]
    label_to_indices: Dict[str, List[int]] = {}
    for idx, labels in enumerate(members):
        for label in labels:
            key = str(label)
            label_to_indices.setdefault(key, []).append(idx)

    n_rows = int(label_matrix.shape[0])
    X_arr = np.asarray(X_train, dtype=np.float32)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arr)

    donor_targets = build_donor_targets(train_dataset)
    donor_payloads: Dict[str, Dict[str, Any]] = {}
    donor_skipped: List[Dict[str, Any]] = []
    donor_fitted = 0
    for donor_name in ("aromatic", "aliphatic"):
        y = np.asarray(donor_targets.get(donor_name), dtype=np.int64)
        if y.shape[0] != n_rows:
            donor_skipped.append(
                {
                    "label": donor_name,
                    "reason": "target_length_mismatch",
                    "class_size_train": int(y.sum()) if y.size else 0,
                }
            )
            continue
        positives = int(y.sum())
        if positives <= 0 or positives >= n_rows:
            donor_skipped.append(
                {"label": donor_name, "reason": "degenerate_target", "class_size_train": positives}
            )
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = LogisticRegression(**dict(donor_logistic_params))
                model.fit(X_scaled, y)
        except Exception as exc:
            donor_skipped.append(
                {
                    "label": donor_name,
                    "reason": f"fit_error:{type(exc).__name__}",
                    "class_size_train": positives,
                }
            )
            continue
        donor_payloads[donor_name] = {
            "label": str(donor_name),
            "label_type": "donor",
            "primary_variant": str(primary_variant),
            "feature_set": str(mode_alias),
            "mode": str(mode_name),
            "mode_alias": str(mode_alias),
            "class_size_train": int(positives),
            "n_train": int(n_rows),
            "logistic_params": dict(donor_logistic_params),
            "scaler": scaler,
            "model": model,
        }
        donor_fitted += 1

    acceptor_payloads: Dict[str, Dict[str, Any]] = {}
    acceptor_skipped: List[Dict[str, Any]] = []
    acceptor_fitted = 0
    acceptor_fitted_below_threshold = 0
    total_candidates = 0
    for label, indices in sorted(label_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        col_idx = resolve_label_index(label_names, "acceptor_class", label)
        if col_idx is None:
            continue
        y = label_matrix[:, col_idx].astype(np.int64, copy=False)
        positives = int(y.sum())
        if positives <= 0 or positives >= n_rows:
            acceptor_skipped.append(
                {"label": label, "reason": "degenerate_target", "class_size_train": positives}
            )
            continue
        total_candidates += 1
        below_threshold = positives < int(min_acceptor_class_size)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = LogisticRegression(**dict(acceptor_logistic_params))
                model.fit(X_scaled, y)
        except Exception as exc:
            acceptor_skipped.append(
                {
                    "label": label,
                    "reason": f"fit_error:{type(exc).__name__}",
                    "class_size_train": positives,
                    "below_threshold": bool(below_threshold),
                }
            )
            continue

        acceptor_payloads[str(label)] = {
            "label": str(label),
            "label_type": "acceptor_class",
            "primary_variant": str(primary_variant),
            "feature_set": str(mode_alias),
            "mode": str(mode_name),
            "mode_alias": str(mode_alias),
            "class_size_train": int(positives),
            "below_min_acceptor_class_size": bool(below_threshold),
            "min_acceptor_class_size": int(min_acceptor_class_size),
            "n_train": int(n_rows),
            "logistic_params": dict(acceptor_logistic_params),
            "scaler": scaler,
            "model": model,
        }
        acceptor_fitted += 1
        if below_threshold:
            acceptor_fitted_below_threshold += 1

    bundle_payload = {
        "payload_type": "battery_mode_model_bundle",
        "mode": str(mode_name),
        "mode_alias": str(mode_alias),
        "primary_variant": str(primary_variant),
        "feature_set": str(mode_alias),
        "min_acceptor_class_size": int(min_acceptor_class_size),
        "n_train": int(n_rows),
        "donor_models": donor_payloads,
        "acceptor_class_models": acceptor_payloads,
        "skipped": {
            "donor": donor_skipped,
            "acceptor_class": acceptor_skipped,
        },
    }
    out_path = output_dir / f"battery_{_safe_name(mode_alias)}_trained_models.pkl"
    with out_path.open("wb") as handle:
        pickle.dump(bundle_payload, handle)

    return {
        "directory": str(output_dir),
        "mode": str(mode_name),
        "mode_alias": str(mode_alias),
        "written_file": str(out_path),
        "donor_fitted_models": int(donor_fitted),
        "donor_candidate_labels": int(len(donor_targets)),
        "acceptor_fitted_models": int(acceptor_fitted),
        "acceptor_fitted_models_below_threshold": int(acceptor_fitted_below_threshold),
        "acceptor_candidate_labels": int(total_candidates),
        "skipped": bundle_payload["skipped"],
    }


def add_prediction_row(
    pred_rows: List[Dict[str, Any]],
    *,
    run_meta: Dict[str, Any],
    split: str,
    threshold: str,
    task: str,
    label: str,
    fasta_id: Optional[str],
    y_true: int,
    y_score: float,
    y_margin: float,
) -> None:
    pred_rows.append(
        {
            "run_id": run_meta["run_id"],
            "feature_set": run_meta["feature_set"],
            "train_variant": run_meta["train_variant"],
            "test_variant": run_meta["test_variant"],
            "acceptor_label_type": run_meta["acceptor_label_type"],
            "split": split,
            "threshold": threshold,
            "task": task,
            "label": label,
            "fasta_id": fasta_id,
            "y_true": int(y_true),
            "y_score": float(y_score),
            "y_margin": float(y_margin),
        }
    )


def evaluate_loocv_split(
    *,
    run_meta: Dict[str, Any],
    task: str,
    X_train: np.ndarray,
    targets: Dict[str, np.ndarray],
    class_sizes: Dict[str, int],
    threshold_map: Dict[str, Dict[str, Any]],
    train_fasta_ids: Sequence[str],
    logistic_params: Dict[str, Any],
    n_jobs: int,
    summary_rows: List[Dict[str, Any]],
    prediction_rows: List[Dict[str, Any]],
    write_predictions: bool,
    include_micro_aggregate: bool,
    show_progress: bool,
) -> Dict[str, Any]:
    per_threshold: Dict[str, Any] = {}
    threshold_items = list(threshold_map.items())
    for threshold_label, threshold_info in threshold_items:
        candidate_indices = list(threshold_info.get("indices") or [])
        thr_meta = identity_metadata(threshold_info.get("identity"))
        label_metrics: Dict[str, Dict[str, Any]] = {}
        micro_pred_rows: List[Dict[str, Any]] = []

        labels_sorted = sorted(targets.items())
        label_bar = None
        if show_progress and tqdm is not None:
            label_bar = tqdm(
                total=len(labels_sorted),
                desc=f"LOOCV labels [{run_meta['feature_set']}|{task}|{threshold_label}]",
                leave=False,
            )

        for label, y_vec in labels_sorted:
            fold_bar = None
            fold_progress_cb = None
            if show_progress and tqdm is not None:
                fold_bar = tqdm(
                    total=len(candidate_indices),
                    desc=f"  folds [{task}:{label}]",
                    leave=False,
                )
                fold_progress_cb = lambda n, bar=fold_bar: bar.update(n)
            used_idx, y_true, y_score, y_margin, skipped = run_loocv_binary(
                X_train,
                y_vec,
                candidate_indices,
                logistic_params,
                n_jobs=n_jobs,
                progress_callback=fold_progress_cb,
            )
            if fold_bar is not None:
                fold_bar.close()
            metrics = compute_binary_metrics(y_true, y_score, y_margins=y_margin)
            metrics.update(thr_meta)
            metrics["num_candidates"] = int(len(candidate_indices))
            metrics["skipped_folds"] = int(len(skipped))
            metrics["class_size"] = int(class_sizes.get(label, int(np.asarray(y_vec).sum())))
            label_metrics[label] = metrics

            summary_rows.append(
                make_summary_row(
                    run_meta=run_meta,
                    split="loocv",
                    threshold=threshold_label,
                    task=task,
                    aggregation="label",
                    label=label,
                    class_size=metrics["class_size"],
                    metrics=metrics,
                )
            )

            for idx, truth, score, margin in zip(used_idx, y_true, y_score, y_margin):
                row = {
                    "y_true": int(truth),
                    "y_score": float(score),
                    "y_margin": float(margin),
                }
                micro_pred_rows.append(row)
                if write_predictions:
                    fasta_id = train_fasta_ids[idx] if 0 <= idx < len(train_fasta_ids) else None
                    add_prediction_row(
                        prediction_rows,
                        run_meta=run_meta,
                        split="loocv",
                        threshold=threshold_label,
                        task=task,
                        label=label,
                        fasta_id=fasta_id,
                        y_true=int(truth),
                        y_score=float(score),
                        y_margin=float(margin),
                    )

            if label_bar is not None:
                label_bar.update(1)

        if label_bar is not None:
            label_bar.close()

        weighted = weighted_metrics(label_metrics, class_sizes)
        weighted.update(thr_meta)
        weighted["num_candidates"] = int(len(candidate_indices))
        weighted["class_size"] = int(sum(class_sizes.values()))

        micro = micro_metrics_from_predictions(micro_pred_rows)
        micro.update(thr_meta)
        micro["num_candidates"] = int(len(candidate_indices))

        summary_rows.append(
            make_summary_row(
                run_meta=run_meta,
                split="loocv",
                threshold=threshold_label,
                task=task,
                aggregation="weighted_by_class_size",
                label="__aggregate__",
                class_size=weighted.get("class_weight_total"),
                metrics=weighted,
            )
        )
        if include_micro_aggregate:
            summary_rows.append(
                make_summary_row(
                    run_meta=run_meta,
                    split="loocv",
                    threshold=threshold_label,
                    task=task,
                    aggregation="unweighted_by_class_size",
                    label="__aggregate__",
                    class_size=None,
                    metrics=micro,
                )
            )

        per_threshold[threshold_label] = {
            "labels": label_metrics,
            "aggregates": {
                "weighted_by_class_size": weighted,
                **({"unweighted_by_class_size": micro} if include_micro_aggregate else {}),
            },
        }
    return per_threshold


def build_test_targets(
    *,
    test_dataset: Dict[str, Any],
    label_type: str,
    selected_labels: Sequence[str],
) -> Dict[str, np.ndarray]:
    if label_type == "class":
        prefix = "acceptor_class"
    elif label_type == "superclass":
        prefix = "acceptor_superclass"
    elif label_type == "pathway":
        prefix = "acceptor_pathway"
    else:
        raise ValueError(f"Unsupported acceptor label type: {label_type}")
    out: Dict[str, np.ndarray] = {}
    names = test_dataset["label_names"]
    matrix = np.asarray(test_dataset["label_matrix"])
    for label in selected_labels:
        idx = resolve_label_index(names, prefix, label)
        if idx is None:
            continue
        out[label] = matrix[:, idx].astype(np.int64, copy=False)
    return out


def build_test_donor_targets(test_dataset: Dict[str, Any]) -> Dict[str, np.ndarray]:
    names = test_dataset["label_names"]
    matrix = np.asarray(test_dataset["label_matrix"])
    out: Dict[str, np.ndarray] = {}
    for donor_name, label_key in (("aromatic", "donor_aromatic"), ("aliphatic", "donor_aliphatic")):
        if label_key not in names:
            continue
        idx = names.index(label_key)
        out[donor_name] = matrix[:, idx].astype(np.int64, copy=False)
    return out


def evaluate_test_split(
    *,
    run_meta: Dict[str, Any],
    task: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    train_targets: Dict[str, np.ndarray],
    test_targets: Dict[str, np.ndarray],
    class_sizes: Dict[str, int],
    test_fasta_ids: Sequence[str],
    logistic_params: Dict[str, Any],
    summary_rows: List[Dict[str, Any]],
    prediction_rows: List[Dict[str, Any]],
    write_predictions: bool,
    include_micro_aggregate: bool,
) -> Dict[str, Any]:
    label_metrics: Dict[str, Dict[str, Any]] = {}
    micro_pred_rows: List[Dict[str, Any]] = []
    threshold = "test_set"
    for label, y_train in sorted(train_targets.items()):
        y_test = test_targets.get(label)
        if y_test is None:
            continue
        y_score, y_margin, reason = fit_and_predict_binary(X_train, y_train, X_test, logistic_params)
        if reason:
            metrics = compute_binary_metrics(np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float))
            metrics["reason"] = reason
            metrics["class_size"] = int(class_sizes.get(label, int(np.asarray(y_train).sum())))
            label_metrics[label] = metrics
            summary_rows.append(
                make_summary_row(
                    run_meta=run_meta,
                    split="test",
                    threshold=threshold,
                    task=task,
                    aggregation="label",
                    label=label,
                    class_size=metrics["class_size"],
                    metrics=metrics,
                )
            )
            continue

        metrics = compute_binary_metrics(y_test, y_score, y_margins=y_margin)
        metrics["class_size"] = int(class_sizes.get(label, int(np.asarray(y_train).sum())))
        label_metrics[label] = metrics
        summary_rows.append(
            make_summary_row(
                run_meta=run_meta,
                split="test",
                threshold=threshold,
                task=task,
                aggregation="label",
                label=label,
                class_size=metrics["class_size"],
                metrics=metrics,
            )
        )

        for pos, (truth, score, margin) in enumerate(zip(y_test, y_score, y_margin)):
            row = {
                "y_true": int(truth),
                "y_score": float(score),
                "y_margin": float(margin),
            }
            micro_pred_rows.append(row)
            if write_predictions:
                fasta_id = test_fasta_ids[pos] if 0 <= pos < len(test_fasta_ids) else None
                add_prediction_row(
                    prediction_rows,
                    run_meta=run_meta,
                    split="test",
                    threshold=threshold,
                    task=task,
                    label=label,
                    fasta_id=fasta_id,
                    y_true=int(truth),
                    y_score=float(score),
                    y_margin=float(margin),
                )

    weighted = weighted_metrics(label_metrics, class_sizes)
    micro = micro_metrics_from_predictions(micro_pred_rows)

    summary_rows.append(
        make_summary_row(
            run_meta=run_meta,
            split="test",
            threshold=threshold,
            task=task,
            aggregation="weighted_by_class_size",
            label="__aggregate__",
            class_size=weighted.get("class_weight_total"),
            metrics=weighted,
        )
    )
    if include_micro_aggregate:
        summary_rows.append(
            make_summary_row(
                run_meta=run_meta,
                split="test",
                threshold=threshold,
                task=task,
                aggregation="unweighted_by_class_size",
                label="__aggregate__",
                class_size=None,
                metrics=micro,
            )
        )

    return {
        "labels": label_metrics,
        "aggregates": {
            "weighted_by_class_size": weighted,
            **({"unweighted_by_class_size": micro} if include_micro_aggregate else {}),
        },
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    random.seed(args.random_seed)

    run_name = choose_run_name(args.run_name)
    output_dir = Path(args.results_dir) / "v12" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    run_results_dir = output_dir / "results"
    run_results_dir.mkdir(parents=True, exist_ok=True)
    params_dir_effective = Path(args.params_dir) if args.params_dir else (output_dir / "params")
    params_dir_effective.mkdir(parents=True, exist_ok=True)
    pickled_models_dir_effective = (
        Path(args.pickled_models_dir) if args.pickled_models_dir else (output_dir / "pickled_models")
    )
    args.params_dir = str(params_dir_effective)
    args.pickled_models_dir = str(pickled_models_dir_effective)
    print(f"[INFO] Writing v12 outputs to: {output_dir}")
    print(f"[INFO] Run results directory: {run_results_dir}")
    print(f"[INFO] Params artifact directory: {params_dir_effective}")
    effective_loocv_jobs = (os.cpu_count() or 1) if args.n_jobs == -1 else args.n_jobs
    print(f"[INFO] LOOCV workers: {effective_loocv_jobs} (requested --n_jobs={args.n_jobs})")
    print(f"[INFO] Iterative tuning splits: {args.tuning_n_splits}")
    prior_mode_params, prior_metric_files = find_prior_mode_params_in_run(
        run_results_dir=run_results_dir,
        primary_variant=str(args.primary_variant).strip(),
        structure_variant=PRIMARY_STRUCTURE_EMBED_ALIAS,
    )
    if prior_metric_files:
        print(
            f"[INFO] Found {len(prior_metric_files)} prior architecture metrics files for "
            f"current run refinement ({run_results_dir})."
        )
        for path in prior_metric_files[-5:]:
            print(f"[INFO]   prior: {path}")
        for mode_name in sorted(prior_mode_params):
            mode_payload = prior_mode_params[mode_name]
            donor = mode_payload.get("donor", {})
            acceptor = mode_payload.get("acceptor_class", {})
            print(
                f"[INFO]   prior_optima[{mode_name}] donor(C={donor.get('C')},tol={donor.get('tol')}) "
                f"acceptor(C={acceptor.get('C')},tol={acceptor.get('tol')})"
            )
    else:
        print("[INFO] Found no prior architecture metrics files in current run; using base grid only.")
    prior_run_trials_by_mode_task, prior_run_trial_files = collect_prior_architecture_tuning_trials(
        run_results_dir=run_results_dir
    )
    if prior_run_trial_files:
        print(
            f"[INFO] Found {len(prior_run_trial_files)} prior run_* metrics files "
            f"under {run_results_dir} for incremental tuning reuse."
        )

    cache_data = load_cache(args.func_logit_cache)
    base_dataset_full = build_base_dataset(cache_data)
    total_sequences = len(base_dataset_full["fasta_ids"])

    train_indices = list(cache_data.get("train_indices") or list(range(total_sequences)))
    test_indices_raw = cache_data.get("test_indices")
    if test_indices_raw is None:
        train_set = set(train_indices)
        test_indices = [idx for idx in range(total_sequences) if idx not in train_set]
    else:
        test_indices = list(test_indices_raw)

    train_dataset = subset_dataset(base_dataset_full, train_indices)
    test_dataset = subset_dataset(base_dataset_full, test_indices) if (args.eval_test_set and test_indices) else None

    function_by_variant, available_variants, canonical_to_cache = select_function_variants(cache_data)
    primary_variant = str(args.primary_variant).strip()
    if not primary_variant:
        raise SystemExit("--primary_variant must be a non-empty variant name.")
    if primary_variant not in available_variants:
        raise SystemExit(
            f"--primary_variant '{primary_variant}' not found. Available: {', '.join(available_variants)}"
        )
    include_micro_aggregate = args.aggregate_mode == "both"

    try:
        selected_variant_pool = parse_variant_options(
            args.variant_options,
            available_variants,
            primary_variant,
        )
        selected_test_variants = resolve_test_variants(
            args.test_variant_options,
            available_variants,
            primary_variant,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not selected_test_variants:
        selected_test_variants = list(selected_variant_pool)

    needed_variants = sorted(set([primary_variant] + selected_test_variants))
    function_embeddings_full: Dict[str, np.ndarray] = {}
    for canonical in needed_variants:
        cache_key = canonical_to_cache.get(canonical)
        if cache_key is None:
            raise SystemExit(f"Function variant not found after alias resolution: {canonical}")
        function_embeddings_full[canonical] = prepare_embeddings(function_by_variant[cache_key])
    function_train_embeddings = {k: v[train_indices] for k, v in function_embeddings_full.items()}
    function_test_embeddings = (
        {k: v[test_indices] for k, v in function_embeddings_full.items()} if test_dataset is not None else {}
    )

    structure_embeddings_full = prepare_structure_matrices(
        struc_embed_cache=args.struc_embed_cache,
        base_fasta_ids=base_dataset_full["fasta_ids"],
    )
    if PRIMARY_STRUCTURE_EMBED_ALIAS not in structure_embeddings_full:
        raise SystemExit(
            f"Required structure embedding '{PRIMARY_STRUCTURE_EMBED_ALIAS}' not found. "
            f"Available: {', '.join(sorted(structure_embeddings_full.keys()))}"
        )
    esm3_structure_full = structure_embeddings_full[PRIMARY_STRUCTURE_EMBED_ALIAS]
    esm3_structure_train = esm3_structure_full[train_indices]
    esm3_structure_test = esm3_structure_full[test_indices] if test_dataset is not None else None

    donor_targets_train = build_donor_targets(train_dataset)
    donor_class_sizes = {k: int(v.sum()) for k, v in donor_targets_train.items()}
    acceptor_targets_train_by_type: Dict[str, Dict[str, np.ndarray]] = {}
    acceptor_class_sizes_by_type: Dict[str, Dict[str, int]] = {}
    for label_type in args.acceptor_label_types:
        targets_i, class_sizes_i = build_acceptor_targets(
            train_dataset,
            label_type=label_type,
            min_size=args.min_acceptor_class_size,
        )
        acceptor_targets_train_by_type[label_type] = targets_i
        acceptor_class_sizes_by_type[label_type] = class_sizes_i
    acceptor_class_targets_train = acceptor_targets_train_by_type.get("class", {})
    acceptor_class_sizes = acceptor_class_sizes_by_type.get("class", {})
    if "class" in args.acceptor_label_types and not acceptor_class_targets_train:
        print("[WARN] No acceptor class targets passed size filtering for training/evaluation.")
    donor_target_matrix = np.stack(
        [donor_targets_train["aromatic"], donor_targets_train["aliphatic"]],
        axis=1,
    )
    acceptor_class_target_matrix = build_acceptor_target_matrix_for_tuning(acceptor_class_targets_train)
    acceptor_target_matrices_by_type = {
        label_type: build_acceptor_target_matrix_for_tuning(targets)
        for label_type, targets in acceptor_targets_train_by_type.items()
    }

    all_summary_rows: List[Dict[str, Any]] = []
    all_prediction_rows: List[Dict[str, Any]] = []
    architecture_results: List[Dict[str, Any]] = []
    architecture_tuning_trials: List[Dict[str, Any]] = []
    boundary_recommendations: List[Dict[str, Any]] = []
    battery_results: List[Dict[str, Any]] = []
    tuning_rows: List[Dict[str, Any]] = []
    params_artifact_used: Optional[str] = None
    frozen_params_for_battery: Optional[Dict[str, Dict[str, Any]]] = None
    frozen_params_for_battery_by_mode: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None
    pickled_models_info: Optional[Dict[str, Any]] = None

    if args.stage in {"architecture", "all"}:
        threshold_map_arch, threshold_summary_arch = build_threshold_index_map(
            train_dataset["fasta_ids"], [None], {}
        )
        mode_matrices_train: Dict[str, np.ndarray] = {
            "concat": np.concatenate([function_train_embeddings[primary_variant], esm3_structure_train], axis=1),
            "func_logit": function_train_embeddings[primary_variant],
            "esm3_struc_embed": esm3_structure_train,
        }
        if "esmc_seq_embed" in structure_embeddings_full:
            mode_matrices_train["esmc_seq_embed"] = structure_embeddings_full["esmc_seq_embed"][train_indices]

        mode_params: Dict[str, Dict[str, Dict[str, Any]]] = {}
        mode_tuning_details: Dict[str, Dict[str, Any]] = {}
        shared_donor_grid = None
        shared_acceptor_grid = None
        if args.share_refinement_across_modes:
            donor_refs = [payload.get("donor") for payload in prior_mode_params.values() if isinstance(payload, dict)]
            acceptor_refs = [
                payload.get("acceptor_class")
                for payload in prior_mode_params.values()
                if isinstance(payload, dict)
            ]
            shared_donor_grid = build_param_grid_for_family_refs(donor_refs)
            shared_acceptor_grid = build_param_grid_for_family_refs(acceptor_refs)
        mode_iter = list(mode_matrices_train.items())
        if args.progress and tqdm is not None:
            mode_iter = tqdm(mode_iter, desc="Architecture modes", leave=True)
        for mode_name, X_mode in mode_iter:
            params = {
                "donor": default_logistic_params(args.logistic_c, args.logistic_max_iter),
                "acceptor_class": default_logistic_params(args.logistic_c, args.logistic_max_iter),
            }
            local_ref = prior_mode_params.get(mode_name) or {}
            if isinstance(local_ref.get("donor"), dict):
                for key in ("C", "penalty", "solver", "tol"):
                    if key in local_ref["donor"]:
                        params["donor"][key] = local_ref["donor"][key]
            if isinstance(local_ref.get("acceptor_class"), dict):
                for key in ("C", "penalty", "solver", "tol"):
                    if key in local_ref["acceptor_class"]:
                        params["acceptor_class"][key] = local_ref["acceptor_class"][key]
            donor_grid = (
                shared_donor_grid
                if shared_donor_grid is not None
                else build_param_grid_for_family(local_ref.get("donor"))
            )
            acceptor_grid = (
                shared_acceptor_grid
                if shared_acceptor_grid is not None
                else build_param_grid_for_family(local_ref.get("acceptor_class"))
            )
            if args.tune_logistic_grid:
                print(
                    f"[INFO] Tuning grid for mode={mode_name}: "
                    f"donor Cx{len(donor_grid[0]['clf__estimator__C'])}/tolx{len(donor_grid[0]['clf__estimator__tol'])}, "
                    f"acceptor Cx{len(acceptor_grid[0]['clf__estimator__C'])}/tolx{len(acceptor_grid[0]['clf__estimator__tol'])}"
                )
            tuned_donor_record = None
            tuned_acceptor_record = None
            tuned_acceptor_extra_records: Dict[str, Optional[Dict[str, Any]]] = {}
            tuned_donor = None
            tuned_acceptor = None
            if args.tune_logistic_grid:
                donor_prior_trials = prior_run_trials_by_mode_task.get((mode_name, "donor")) or []
                acceptor_prior_trials = prior_run_trials_by_mode_task.get((mode_name, "acceptor_class")) or []
                tuned_donor_record = tune_logistic_family_params_across_splits(
                    X_mode,
                    donor_target_matrix,
                    family_name="donor",
                    split_options=args.tuning_n_splits,
                    logistic_max_iter=args.logistic_max_iter,
                    param_grid=donor_grid,
                    prior_trials=donor_prior_trials,
                )
                tuned_acceptor_record = tune_logistic_family_params_across_splits(
                    X_mode,
                    acceptor_class_target_matrix,
                    family_name="acceptor_class",
                    split_options=args.tuning_n_splits,
                    logistic_max_iter=args.logistic_max_iter,
                    param_grid=acceptor_grid,
                    prior_trials=acceptor_prior_trials,
                )
                if isinstance(tuned_donor_record, dict):
                    print(
                        f"[INFO] mode={mode_name} donor incremental trials: "
                        f"prior={tuned_donor_record.get('num_prior_trials_used', 0)} "
                        f"new={tuned_donor_record.get('num_new_trials_run', 0)}"
                    )
                if isinstance(tuned_acceptor_record, dict):
                    print(
                        f"[INFO] mode={mode_name} acceptor_class incremental trials: "
                        f"prior={tuned_acceptor_record.get('num_prior_trials_used', 0)} "
                        f"new={tuned_acceptor_record.get('num_new_trials_run', 0)}"
                    )
                for label_type in args.acceptor_label_types:
                    if label_type == "class":
                        continue
                    task_name = f"acceptor_{label_type}"
                    targets_matrix = acceptor_target_matrices_by_type.get(label_type)
                    if targets_matrix is None or targets_matrix.shape[1] == 0:
                        continue
                    prior_trials = prior_run_trials_by_mode_task.get((mode_name, task_name)) or []
                    tuned_record = tune_logistic_family_params_across_splits(
                        X_mode,
                        targets_matrix,
                        family_name=task_name,
                        split_options=args.tuning_n_splits,
                        logistic_max_iter=args.logistic_max_iter,
                        param_grid=acceptor_grid,
                        prior_trials=prior_trials,
                    )
                    tuned_acceptor_extra_records[label_type] = tuned_record
                    if isinstance(tuned_record, dict):
                        print(
                            f"[INFO] mode={mode_name} {task_name} incremental trials: "
                            f"prior={tuned_record.get('num_prior_trials_used', 0)} "
                            f"new={tuned_record.get('num_new_trials_run', 0)}"
                        )
                if tuned_donor_record is not None:
                    tuned_donor = tuned_donor_record.get("best")
                if tuned_acceptor_record is not None:
                    tuned_acceptor = tuned_acceptor_record.get("best")
                if tuned_donor is not None:
                    params["donor"] = {k: tuned_donor[k] for k in ("C", "penalty", "solver", "tol", "class_weight", "max_iter", "fit_intercept")}
                if tuned_acceptor is not None:
                    params["acceptor_class"] = {k: tuned_acceptor[k] for k in ("C", "penalty", "solver", "tol", "class_weight", "max_iter", "fit_intercept")}

            donor_boundary = build_boundary_recommendation(
                mode_name=mode_name,
                family_name="donor",
                tuned_best=tuned_donor,
                param_grid=donor_grid,
            )
            acceptor_boundary = build_boundary_recommendation(
                mode_name=mode_name,
                family_name="acceptor_class",
                tuned_best=tuned_acceptor,
                param_grid=acceptor_grid,
            )
            if donor_boundary is not None:
                boundary_recommendations.append(donor_boundary)
                print(
                    f"[INFO] Boundary hit mode={mode_name} task=donor: "
                    f"C={donor_boundary['boundary_hit']['C']} tol={donor_boundary['boundary_hit']['tol']} "
                    f"suggest_next(C={donor_boundary['suggested_next_order_magnitude']['C']},"
                    f"tol={donor_boundary['suggested_next_order_magnitude']['tol']})"
                )
            if acceptor_boundary is not None:
                boundary_recommendations.append(acceptor_boundary)
                print(
                    f"[INFO] Boundary hit mode={mode_name} task=acceptor_class: "
                    f"C={acceptor_boundary['boundary_hit']['C']} tol={acceptor_boundary['boundary_hit']['tol']} "
                    f"suggest_next(C={acceptor_boundary['suggested_next_order_magnitude']['C']},"
                    f"tol={acceptor_boundary['suggested_next_order_magnitude']['tol']})"
                )
            mode_params[mode_name] = params
            mode_tuning_details[mode_name] = {
                "donor": tuned_donor_record,
                "acceptor_class": tuned_acceptor_record,
            }
            for label_type, tuned_record in tuned_acceptor_extra_records.items():
                mode_tuning_details[mode_name][f"acceptor_{label_type}"] = tuned_record
            tuning_records = [("donor", tuned_donor_record), ("acceptor_class", tuned_acceptor_record)]
            tuning_records.extend(
                (f"acceptor_{label_type}", tuned_acceptor_extra_records.get(label_type))
                for label_type in args.acceptor_label_types
                if label_type != "class"
            )
            for task_name, tuned_record in tuning_records:
                if not isinstance(tuned_record, dict):
                    continue
                for trial in tuned_record.get("all_grid_trials") or []:
                    if not isinstance(trial, dict):
                        continue
                    architecture_tuning_trials.append(
                        {
                            "mode": mode_name,
                            "feature_dim": int(X_mode.shape[1]),
                            "task": task_name,
                            "n_splits": trial.get("n_splits"),
                            "C": trial.get("C"),
                            "penalty": trial.get("penalty"),
                            "solver": trial.get("solver"),
                            "tol": trial.get("tol"),
                            "micro_aupr_cv": trial.get("mean_micro_aupr_cv"),
                            "micro_auroc_cv": trial.get("mean_micro_auroc_cv"),
                            "rank_micro_aupr_cv": trial.get("rank_micro_aupr_cv"),
                            "rank_micro_auroc_cv": trial.get("rank_micro_auroc_cv"),
                        }
                    )
            tuning_rows.append(
                {
                    "stage": "architecture",
                    "mode": mode_name,
                    "donor_tuned": bool(tuned_donor is not None),
                    "acceptor_class_tuned": bool(tuned_acceptor is not None),
                    "donor_selected_n_splits": (
                        int(tuned_donor.get("n_splits")) if tuned_donor is not None and tuned_donor.get("n_splits") is not None else None
                    ),
                    "acceptor_selected_n_splits": (
                        int(tuned_acceptor.get("n_splits")) if tuned_acceptor is not None and tuned_acceptor.get("n_splits") is not None else None
                    ),
                    "donor_selected_micro_aupr_cv": (
                        float(tuned_donor.get("micro_aupr_cv")) if tuned_donor is not None and tuned_donor.get("micro_aupr_cv") is not None else None
                    ),
                    "acceptor_selected_micro_aupr_cv": (
                        float(tuned_acceptor.get("micro_aupr_cv")) if tuned_acceptor is not None and tuned_acceptor.get("micro_aupr_cv") is not None else None
                    ),
                    "donor_boundary_recommendation": donor_boundary,
                    "acceptor_boundary_recommendation": acceptor_boundary,
                    "feature_dim": int(X_mode.shape[1]),
                }
            )

            run_meta_donor = {
                "run_id": build_run_id(
                    feature_set=f"architecture-{mode_name}",
                    train_variant=primary_variant,
                    test_variant=primary_variant,
                    acceptor_label_type="class",
                    structure_variant=PRIMARY_STRUCTURE_EMBED_ALIAS,
                ),
                "feature_set": mode_name,
                "structure_variant": PRIMARY_STRUCTURE_EMBED_ALIAS,
                "train_variant": primary_variant,
                "test_variant": primary_variant,
                "acceptor_label_type": "class",
            }
            donor_loocv = evaluate_loocv_split(
                run_meta=run_meta_donor,
                task="donor",
                X_train=X_mode,
                targets=donor_targets_train,
                class_sizes=donor_class_sizes,
                threshold_map=threshold_map_arch,
                train_fasta_ids=train_dataset["fasta_ids"],
                logistic_params=params["donor"],
                n_jobs=args.n_jobs,
                summary_rows=all_summary_rows,
                prediction_rows=all_prediction_rows,
                write_predictions=args.write_predictions,
                include_micro_aggregate=include_micro_aggregate,
                show_progress=args.progress,
            )
            architecture_result = {
                "mode": mode_name,
                "feature_dim": int(X_mode.shape[1]),
                "params": params,
                "donor_loocv": donor_loocv,
                "thresholds": threshold_summary_arch,
            }
            if acceptor_class_targets_train:
                architecture_result["acceptor_class_loocv"] = evaluate_loocv_split(
                    run_meta=run_meta_donor,
                    task="acceptor_class",
                    X_train=X_mode,
                    targets=acceptor_class_targets_train,
                    class_sizes=acceptor_class_sizes,
                    threshold_map=threshold_map_arch,
                    train_fasta_ids=train_dataset["fasta_ids"],
                    logistic_params=params["acceptor_class"],
                    n_jobs=args.n_jobs,
                    summary_rows=all_summary_rows,
                    prediction_rows=all_prediction_rows,
                    write_predictions=args.write_predictions,
                    include_micro_aggregate=include_micro_aggregate,
                    show_progress=args.progress,
                )
            for label_type in args.acceptor_label_types:
                if label_type == "class":
                    continue
                targets_i = acceptor_targets_train_by_type.get(label_type) or {}
                class_sizes_i = acceptor_class_sizes_by_type.get(label_type) or {}
                if not targets_i:
                    continue
                run_meta_acceptor = {
                    **run_meta_donor,
                    "run_id": build_run_id(
                        feature_set=f"architecture-{mode_name}",
                        train_variant=primary_variant,
                        test_variant=primary_variant,
                        acceptor_label_type=label_type,
                        structure_variant=PRIMARY_STRUCTURE_EMBED_ALIAS,
                    ),
                    "acceptor_label_type": label_type,
                }
                architecture_result[f"acceptor_{label_type}_loocv"] = evaluate_loocv_split(
                    run_meta=run_meta_acceptor,
                    task=f"acceptor_{label_type}",
                    X_train=X_mode,
                    targets=targets_i,
                    class_sizes=class_sizes_i,
                    threshold_map=threshold_map_arch,
                    train_fasta_ids=train_dataset["fasta_ids"],
                    logistic_params=params["acceptor_class"],
                    n_jobs=args.n_jobs,
                    summary_rows=all_summary_rows,
                    prediction_rows=all_prediction_rows,
                    write_predictions=args.write_predictions,
                    include_micro_aggregate=include_micro_aggregate,
                    show_progress=args.progress,
                )
            architecture_results.append(architecture_result)

        if PRIMARY_ARCHITECTURE_MODE not in mode_params:
            raise SystemExit(f"Architecture mode '{PRIMARY_ARCHITECTURE_MODE}' was not run.")
        frozen_params_for_battery = mode_params[PRIMARY_ARCHITECTURE_MODE]
        frozen_params_for_battery_by_mode = mode_params
        params_payload = {
            "stage_origin": "architecture",
            "primary_variant": primary_variant,
            "primary_structure_embed": PRIMARY_STRUCTURE_EMBED_ALIAS,
            "params_by_family": frozen_params_for_battery,
            "mode_params_by_family": mode_params,
            "mode_tuning_details": mode_tuning_details,
            "tuning_n_splits": list(args.tuning_n_splits),
            "tuning_selected_n_splits": int(min(args.tuning_n_splits)),
            "logistic_max_iter": int(args.logistic_max_iter),
            "func_logit_cache": args.func_logit_cache,
            "struc_embed_cache": args.struc_embed_cache,
        }
        primary_tuning = mode_tuning_details.get(PRIMARY_ARCHITECTURE_MODE, {})
        primary_donor_tuning = primary_tuning.get("donor") if isinstance(primary_tuning, dict) else None
        if isinstance(primary_donor_tuning, dict):
            selected_split = primary_donor_tuning.get("best", {}).get("n_splits")
            if selected_split is not None:
                params_payload["tuning_selected_n_splits"] = int(selected_split)
        params_path = write_params_artifact(
            params_dir=str(params_dir_effective), params_key=args.params_key, payload=params_payload
        )
        with params_path.open("r", encoding="utf-8") as handle:
            written_payload = json.load(handle)
        variant_paths = write_params_variants(
            base_params_path=params_path,
            payload=written_payload,
            mode_name=PRIMARY_ARCHITECTURE_MODE,
        )
        params_artifact_used = str(params_path)
        print(f"[INFO] Saved frozen params artifact: {params_artifact_used}")
        for variant_path in variant_paths:
            print(f"[INFO] Saved params variant artifact: {variant_path}")

    if args.stage in {"battery", "all"}:
        if frozen_params_for_battery is None and args.reuse_frozen_params:
            loaded = load_params_artifact(str(params_dir_effective), args.params_key)
            if loaded is not None:
                frozen_params_for_battery = loaded.get("params_by_family")
                loaded_mode_params = loaded.get("mode_params_by_family")
                if isinstance(loaded_mode_params, dict):
                    frozen_params_for_battery_by_mode = loaded_mode_params
                latest_path = latest_params_artifact_path(str(params_dir_effective), args.params_key)
                params_artifact_used = str(latest_path) if latest_path is not None else None
        if frozen_params_for_battery is None:
            # fallback local tuning on primary concat if no reusable artifact exists
            concat_primary_train = np.concatenate([function_train_embeddings[primary_variant], esm3_structure_train], axis=1)
            donor_params = default_logistic_params(args.logistic_c, args.logistic_max_iter)
            acceptor_params = default_logistic_params(args.logistic_c, args.logistic_max_iter)
            tuned_donor_record = None
            tuned_acceptor_record = None
            if args.tune_logistic_grid:
                local_ref = prior_mode_params.get(PRIMARY_ARCHITECTURE_MODE) or {}
                donor_grid = build_param_grid_for_family(local_ref.get("donor"))
                acceptor_grid = build_param_grid_for_family(local_ref.get("acceptor_class"))
                print(
                    f"[INFO] Fallback battery grid ({PRIMARY_ARCHITECTURE_MODE}): "
                    f"donor Cx{len(donor_grid[0]['clf__estimator__C'])}/tolx{len(donor_grid[0]['clf__estimator__tol'])}, "
                    f"acceptor Cx{len(acceptor_grid[0]['clf__estimator__C'])}/tolx{len(acceptor_grid[0]['clf__estimator__tol'])}"
                )
                tuned_donor_record = tune_logistic_family_params_across_splits(
                    concat_primary_train,
                    donor_target_matrix,
                    family_name="donor",
                    split_options=args.tuning_n_splits,
                    logistic_max_iter=args.logistic_max_iter,
                    param_grid=donor_grid,
                )
                tuned_acceptor_record = tune_logistic_family_params_across_splits(
                    concat_primary_train,
                    acceptor_class_target_matrix,
                    family_name="acceptor_class",
                    split_options=args.tuning_n_splits,
                    logistic_max_iter=args.logistic_max_iter,
                    param_grid=acceptor_grid,
                )
                tuned_donor = tuned_donor_record.get("best") if tuned_donor_record is not None else None
                tuned_acceptor = tuned_acceptor_record.get("best") if tuned_acceptor_record is not None else None
                if tuned_donor is not None:
                    donor_params = {k: tuned_donor[k] for k in ("C", "penalty", "solver", "tol", "class_weight", "max_iter", "fit_intercept")}
                if tuned_acceptor is not None:
                    acceptor_params = {k: tuned_acceptor[k] for k in ("C", "penalty", "solver", "tol", "class_weight", "max_iter", "fit_intercept")}
                donor_boundary = build_boundary_recommendation(
                    mode_name=PRIMARY_ARCHITECTURE_MODE,
                    family_name="donor",
                    tuned_best=tuned_donor,
                    param_grid=donor_grid,
                )
                acceptor_boundary = build_boundary_recommendation(
                    mode_name=PRIMARY_ARCHITECTURE_MODE,
                    family_name="acceptor_class",
                    tuned_best=tuned_acceptor,
                    param_grid=acceptor_grid,
                )
                if donor_boundary is not None:
                    boundary_recommendations.append(donor_boundary)
                    print(
                        f"[INFO] Boundary hit mode={PRIMARY_ARCHITECTURE_MODE} task=donor: "
                        f"C={donor_boundary['boundary_hit']['C']} tol={donor_boundary['boundary_hit']['tol']} "
                        f"suggest_next(C={donor_boundary['suggested_next_order_magnitude']['C']},"
                        f"tol={donor_boundary['suggested_next_order_magnitude']['tol']})"
                    )
                if acceptor_boundary is not None:
                    boundary_recommendations.append(acceptor_boundary)
                    print(
                        f"[INFO] Boundary hit mode={PRIMARY_ARCHITECTURE_MODE} task=acceptor_class: "
                        f"C={acceptor_boundary['boundary_hit']['C']} tol={acceptor_boundary['boundary_hit']['tol']} "
                        f"suggest_next(C={acceptor_boundary['suggested_next_order_magnitude']['C']},"
                        f"tol={acceptor_boundary['suggested_next_order_magnitude']['tol']})"
                    )
            frozen_params_for_battery = {"donor": donor_params, "acceptor_class": acceptor_params}
            frozen_params_for_battery_by_mode = {PRIMARY_ARCHITECTURE_MODE: frozen_params_for_battery}
            params_payload = {
                "stage_origin": "battery_fallback_tune",
                "primary_variant": primary_variant,
                "primary_structure_embed": PRIMARY_STRUCTURE_EMBED_ALIAS,
                "params_by_family": frozen_params_for_battery,
                "mode_tuning_details": {
                    PRIMARY_ARCHITECTURE_MODE: {
                        "donor": tuned_donor_record,
                        "acceptor_class": tuned_acceptor_record,
                    }
                },
                "tuning_n_splits": list(args.tuning_n_splits),
                "tuning_selected_n_splits": int(
                    tuned_donor_record.get("best", {}).get("n_splits", min(args.tuning_n_splits))
                    if tuned_donor_record is not None
                    else min(args.tuning_n_splits)
                ),
                "logistic_max_iter": int(args.logistic_max_iter),
                "func_logit_cache": args.func_logit_cache,
                "struc_embed_cache": args.struc_embed_cache,
            }
            params_path = write_params_artifact(
                params_dir=str(params_dir_effective), params_key=args.params_key, payload=params_payload
            )
            with params_path.open("r", encoding="utf-8") as handle:
                written_payload = json.load(handle)
            variant_paths = write_params_variants(
                base_params_path=params_path,
                payload=written_payload,
                mode_name=PRIMARY_ARCHITECTURE_MODE,
            )
            params_artifact_used = str(params_path)
            print(f"[INFO] Saved frozen params artifact (fallback): {params_artifact_used}")
            for variant_path in variant_paths:
                print(f"[INFO] Saved params variant artifact: {variant_path}")

        cdhit_dir = Path(args.cdhit_dir)
        cdhit_dir.mkdir(parents=True, exist_ok=True)
        train_fasta_ids = train_dataset["fasta_ids"]
        seq_map = load_sequences_for_ids(args.fasta_file, train_fasta_ids)
        subset_fasta_path = str(cdhit_dir / "subset_sequences.fasta")
        write_subset_fasta(train_fasta_ids, seq_map, subset_fasta_path)
        identity_values = [thr for thr in args.identity_thresholds if thr is not None]
        cluster_paths: Dict[float, str] = {}
        if identity_values:
            cluster_paths = ensure_cdhit_clusters(
                args.cdhit_bin,
                subset_fasta_path,
                identity_values,
                str(cdhit_dir),
            )
        threshold_map_battery, threshold_summary_battery = build_threshold_index_map(
            train_fasta_ids,
            args.identity_thresholds,
            cluster_paths,
        )

        if args.pickle_below_threshold_models and frozen_params_for_battery is not None:
            mode_train_for_pickling, _ = build_mode_matrices(
                primary_variant=primary_variant,
                function_train_embeddings=function_train_embeddings,
                function_test_embeddings=function_test_embeddings,
                esm3_structure_train=esm3_structure_train,
                esm3_structure_test=esm3_structure_test,
                structure_embeddings_full=structure_embeddings_full,
                train_indices=train_indices,
                test_indices=test_indices,
                test_dataset_present=(args.eval_test_set and test_dataset is not None),
                test_variant=primary_variant,
            )
            pickled_modes: List[Dict[str, Any]] = []
            for mode_name in args.battery_modes:
                X_train_mode = mode_train_for_pickling.get(mode_name)
                if X_train_mode is None:
                    continue
                mode_params = (
                    frozen_params_for_battery_by_mode.get(mode_name)
                    if frozen_params_for_battery_by_mode is not None
                    else None
                )
                if not isinstance(mode_params, dict):
                    mode_params = frozen_params_for_battery
                if not isinstance(mode_params, dict):
                    raise SystemExit(
                        f"No frozen logistic params available for pickling battery mode '{mode_name}'."
                    )
                if "donor" not in mode_params or "acceptor_class" not in mode_params:
                    raise SystemExit(
                        f"Incomplete frozen logistic params for pickling battery mode '{mode_name}'. "
                        "Expected keys: donor, acceptor_class."
                    )
                mode_pickle_info = train_and_pickle_mode_models(
                    X_train=X_train_mode,
                    train_dataset=train_dataset,
                    donor_logistic_params=mode_params["donor"],
                    acceptor_logistic_params=mode_params["acceptor_class"],
                    min_acceptor_class_size=int(args.min_acceptor_class_size),
                    output_dir=pickled_models_dir_effective,
                    primary_variant=primary_variant,
                    mode_name=mode_name,
                )
                pickled_modes.append(mode_pickle_info)
                print(
                    "[INFO] Pickled battery mode bundle "
                    f"{mode_name}: donor={mode_pickle_info.get('donor_fitted_models', 0)}, "
                    f"acceptor={mode_pickle_info.get('acceptor_fitted_models', 0)} "
                    f"({mode_pickle_info.get('acceptor_fitted_models_below_threshold', 0)} below threshold)."
                )
            pickled_models_info = {
                "directory": str(pickled_models_dir_effective),
                "mode_bundles": pickled_modes,
            }

        modes_dependent_on_test_variant = {"concat", "func_logit"}
        static_modes_completed: set[str] = set()
        for test_variant in selected_test_variants:
            mode_train, mode_test = build_mode_matrices(
                primary_variant=primary_variant,
                function_train_embeddings=function_train_embeddings,
                function_test_embeddings=function_test_embeddings,
                esm3_structure_train=esm3_structure_train,
                esm3_structure_test=esm3_structure_test,
                structure_embeddings_full=structure_embeddings_full,
                train_indices=train_indices,
                test_indices=test_indices,
                test_dataset_present=(args.eval_test_set and test_dataset is not None),
                test_variant=test_variant,
            )
            for mode_name in args.battery_modes:
                X_train_mode = mode_train.get(mode_name)
                X_test_mode = mode_test.get(mode_name)
                if X_train_mode is None:
                    continue
                if mode_name == "esmc_seq_embed" and mode_name not in mode_train:
                    continue
                if mode_name not in modes_dependent_on_test_variant and mode_name in static_modes_completed:
                    continue
                mode_params = (
                    frozen_params_for_battery_by_mode.get(mode_name)
                    if frozen_params_for_battery_by_mode is not None
                    else None
                )
                if not isinstance(mode_params, dict):
                    mode_params = frozen_params_for_battery
                if not isinstance(mode_params, dict):
                    raise SystemExit(
                        f"No frozen logistic params available for battery mode '{mode_name}'."
                    )
                if "donor" not in mode_params or "acceptor_class" not in mode_params:
                    raise SystemExit(
                        f"Incomplete frozen logistic params for battery mode '{mode_name}'. "
                        "Expected keys: donor, acceptor_class."
                    )
                effective_test_variant = (
                    test_variant if mode_name in modes_dependent_on_test_variant else primary_variant
                )
                run_meta = {
                    "run_id": build_run_id(
                        feature_set=f"battery-{mode_name}",
                        train_variant=primary_variant,
                        test_variant=(effective_test_variant if args.eval_test_set else primary_variant),
                        acceptor_label_type="class",
                        structure_variant=PRIMARY_STRUCTURE_EMBED_ALIAS,
                    ),
                    "feature_set": mode_name,
                    "structure_variant": PRIMARY_STRUCTURE_EMBED_ALIAS,
                    "train_variant": primary_variant,
                    "test_variant": (effective_test_variant if args.eval_test_set else primary_variant),
                    "acceptor_label_type": "class",
                }
                donor_loocv = evaluate_loocv_split(
                    run_meta=run_meta,
                    task="donor",
                    X_train=X_train_mode,
                    targets=donor_targets_train,
                    class_sizes=donor_class_sizes,
                    threshold_map=threshold_map_battery,
                    train_fasta_ids=train_dataset["fasta_ids"],
                    logistic_params=mode_params["donor"],
                    n_jobs=args.n_jobs,
                    summary_rows=all_summary_rows,
                    prediction_rows=all_prediction_rows,
                    write_predictions=args.write_predictions,
                    include_micro_aggregate=include_micro_aggregate,
                    show_progress=args.progress,
                )
                battery_result = {
                    **run_meta,
                    "feature_dim": int(X_train_mode.shape[1]),
                    "n_train": int(X_train_mode.shape[0]),
                    "n_test": int(X_test_mode.shape[0]) if X_test_mode is not None else 0,
                    "thresholds": threshold_summary_battery,
                    "donor_loocv": donor_loocv,
                }
                for label_type in args.acceptor_label_types:
                    targets_i = acceptor_targets_train_by_type.get(label_type) or {}
                    class_sizes_i = acceptor_class_sizes_by_type.get(label_type) or {}
                    if not targets_i:
                        continue
                    run_meta_acceptor = {
                        **run_meta,
                        "run_id": build_run_id(
                            feature_set=f"battery-{mode_name}",
                            train_variant=primary_variant,
                            test_variant=(effective_test_variant if args.eval_test_set else primary_variant),
                            acceptor_label_type=label_type,
                            structure_variant=PRIMARY_STRUCTURE_EMBED_ALIAS,
                        ),
                        "acceptor_label_type": label_type,
                    }
                    battery_result[f"acceptor_{label_type}_loocv"] = evaluate_loocv_split(
                        run_meta=run_meta_acceptor,
                        task=f"acceptor_{label_type}",
                        X_train=X_train_mode,
                        targets=targets_i,
                        class_sizes=class_sizes_i,
                        threshold_map=threshold_map_battery,
                        train_fasta_ids=train_dataset["fasta_ids"],
                        logistic_params=mode_params["acceptor_class"],
                        n_jobs=args.n_jobs,
                        summary_rows=all_summary_rows,
                        prediction_rows=all_prediction_rows,
                        write_predictions=args.write_predictions,
                        include_micro_aggregate=include_micro_aggregate,
                        show_progress=args.progress,
                    )
                donor_test = None
                if args.eval_test_set and test_dataset is not None and X_test_mode is not None:
                    donor_targets_test = build_test_donor_targets(test_dataset)
                    donor_test = evaluate_test_split(
                        run_meta=run_meta,
                        task="donor",
                        X_train=X_train_mode,
                        X_test=X_test_mode,
                        train_targets=donor_targets_train,
                        test_targets=donor_targets_test,
                        class_sizes=donor_class_sizes,
                        test_fasta_ids=test_dataset["fasta_ids"],
                        logistic_params=mode_params["donor"],
                        summary_rows=all_summary_rows,
                        prediction_rows=all_prediction_rows,
                        write_predictions=args.write_predictions,
                        include_micro_aggregate=include_micro_aggregate,
                    )
                    for label_type in args.acceptor_label_types:
                        train_targets_i = acceptor_targets_train_by_type.get(label_type) or {}
                        class_sizes_i = acceptor_class_sizes_by_type.get(label_type) or {}
                        if not train_targets_i:
                            continue
                        acceptor_targets_test = build_test_targets(
                            test_dataset=test_dataset,
                            label_type=label_type,
                            selected_labels=list(train_targets_i.keys()),
                        )
                        run_meta_acceptor = {
                            **run_meta,
                            "run_id": build_run_id(
                                feature_set=f"battery-{mode_name}",
                                train_variant=primary_variant,
                                test_variant=(effective_test_variant if args.eval_test_set else primary_variant),
                                acceptor_label_type=label_type,
                                structure_variant=PRIMARY_STRUCTURE_EMBED_ALIAS,
                            ),
                            "acceptor_label_type": label_type,
                        }
                        battery_result[f"acceptor_{label_type}_test"] = evaluate_test_split(
                            run_meta=run_meta_acceptor,
                            task=f"acceptor_{label_type}",
                            X_train=X_train_mode,
                            X_test=X_test_mode,
                            train_targets=train_targets_i,
                            test_targets=acceptor_targets_test,
                            class_sizes=class_sizes_i,
                            test_fasta_ids=test_dataset["fasta_ids"],
                            logistic_params=mode_params["acceptor_class"],
                            summary_rows=all_summary_rows,
                            prediction_rows=all_prediction_rows,
                            write_predictions=args.write_predictions,
                            include_micro_aggregate=include_micro_aggregate,
                        )
                battery_result["donor_test"] = donor_test
                battery_results.append(battery_result)
                if mode_name not in modes_dependent_on_test_variant:
                    static_modes_completed.add(mode_name)

    metrics_payload = {
        "version": "v12",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "paths": {
            "func_logit_cache": args.func_logit_cache,
            "struc_embed_cache": args.struc_embed_cache,
            "fasta_file": args.fasta_file,
            "cdhit_dir": args.cdhit_dir,
            "output_dir": str(output_dir),
            "params_artifact": params_artifact_used,
            "pickled_models_dir": str(pickled_models_dir_effective),
        },
        "config": {
            "run_name": run_name,
            "stage": args.stage,
            "feature_set": "concat",
            "primary_structure_embed": PRIMARY_STRUCTURE_EMBED_ALIAS,
            "primary_variant": primary_variant,
            "aggregate_mode": args.aggregate_mode,
            "acceptor_label_types": args.acceptor_label_types,
            "min_acceptor_class_size": int(args.min_acceptor_class_size),
            "identity_thresholds": args.identity_thresholds,
            "cdhit_bin": args.cdhit_bin,
            "cdhit_dir": args.cdhit_dir,
            "pickled_models_dir": str(pickled_models_dir_effective),
            "pickle_below_threshold_models": bool(args.pickle_below_threshold_models),
            "eval_test_set": bool(args.eval_test_set),
            "n_jobs": int(args.n_jobs),
            "logistic_max_iter": int(args.logistic_max_iter),
            "tuning_n_splits": list(args.tuning_n_splits),
            "share_refinement_across_modes": bool(args.share_refinement_across_modes),
            "random_seed": int(args.random_seed),
            "write_predictions": bool(args.write_predictions),
            "variant_options": args.variant_options,
            "test_variant_options": args.test_variant_options,
            "battery_modes": args.battery_modes,
            "params_dir": args.params_dir,
            "params_key": args.params_key,
            "reuse_frozen_params": bool(args.reuse_frozen_params),
        },
        "split": {
            "num_total": int(total_sequences),
            "num_train": int(len(train_indices)),
            "num_test": int(len(test_indices)),
            "train_indices": train_indices,
            "test_indices": test_indices,
        },
        "variants": {
            "available": available_variants,
            "primary": primary_variant,
            "selected_test": selected_test_variants,
            "func_variant_alias_map": FUNC_VARIANT_ALIAS_MAP,
            "structure_embed_alias_map": STRUCT_EMBED_ALIAS_MAP,
            "structure_embeds_available": sorted(structure_embeddings_full.keys()),
        },
        "tuning_rows": tuning_rows,
        "boundary_recommendations": boundary_recommendations,
        "architecture_runs": architecture_results,
        "architecture_tuning_trials": architecture_tuning_trials,
        "battery_runs": battery_results,
        "pickled_models": pickled_models_info,
    }

    output_index = next_run_output_index(output_dir)
    run_output_dir = run_results_dir / f"run_{output_index}"
    run_output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path = run_output_dir / f"metrics_v12_{output_index}.json"
    summary_tsv_path = run_output_dir / f"summary_v12_{output_index}.tsv"
    write_json(metrics_payload, metrics_json_path)
    write_summary_tsv(all_summary_rows, summary_tsv_path)
    print(f"[INFO] Saved consolidated metrics JSON: {metrics_json_path}")
    print(f"[INFO] Saved consolidated summary TSV: {summary_tsv_path}")

    if args.write_predictions:
        pred_tsv_path = run_output_dir / f"predictions_v12_{output_index}.tsv"
        write_predictions_tsv(all_prediction_rows, pred_tsv_path)
        print(f"[INFO] Saved predictions TSV: {pred_tsv_path}")

    with (run_output_dir / f"run_config_v12_{output_index}.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)


if __name__ == "__main__":
    main()
