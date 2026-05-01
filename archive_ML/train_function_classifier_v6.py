#!/usr/bin/env python3
"""
train_function_classifier_v6.py

Updated training pipeline for BAHD donor and acceptor classifiers.

This revision:
  * loads mean-pooled ESM function embeddings for enzymes with structures
  * builds donor binary heads (aromatic vs aliphatic) and acceptor NP class labels
  * evaluates logistic regression classifiers with Leave-One-Out CV
  * optionally filters LOOCV folds by cd-hit identity (singleton clusters)
  * adds leave-one-orthologous-group CV for donor heads
  * supports both mean-pooled and layer-concatenated embeddings
  * computes embedding covariance diagnostics for each feature set

Usage example:
    python ML/train_function_classifier_v7.py \
        --fasta_file BAHDv6.pfam.fasta \
        --results_dir ML/results \
        --cache_file ML/cache_func_logits.pt
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    precision_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import NearestNeighbors

from embedding_diagnostics import (
    compute_metrics as diag_compute_metrics,
    deduplicate_rows,
    drop_constant_columns,
    filter_pad_rows,
    safe_corrcoef,
)

CACHE_VERSION = 6
DEFAULT_THRESHOLDS = "all,0.95,0.90,0.80,0.70"


def normalize_identity_thresholds(raw: str) -> List[Optional[float]]:
    if not raw:
        return [None]
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        return [None]
    thresholds: List[Optional[float]] = []
    seen_floats: set = set()
    seen_all = False
    for part in parts:
        lower = part.lower()
        if lower == "all":
            if not seen_all:
                thresholds.append(None)
                seen_all = True
            continue
        try:
            value = float(part)
        except ValueError as exc:
            raise ValueError(f"Invalid identity threshold '{part}'") from exc
        if value > 1.0:
            value /= 100.0
        if not (0 < value <= 1.0):
            raise ValueError(
                f"Identity thresholds must be in (0, 1] or expressed as percentages; received '{part}'."
            )
        rounded = round(value, 4)
        if rounded in seen_floats:
            continue
        seen_floats.add(rounded)
        thresholds.append(value)
    if not thresholds:
        return [None]
    if None in thresholds and thresholds[0] is not None:
        thresholds = [None] + [thr for thr in thresholds if thr is not None]
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leave-one-out donor/acceptor classifier training with optional identity filtering."
    )
    parser.add_argument("--db", required=True, help="Path to combined BAHD JSON (enzymes + compounds).")
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Directory containing per-enzyme folders with '_function_logits.pt' embeddings.",
    )
    parser.add_argument(
        "--fasta_file",
        required=True,
        help="FASTA file with sequences; IDs must match the structure/embedding folders.",
    )
    parser.add_argument(
        "--results_dir",
        required=True,
        help="Directory where metrics, predictions, and cd-hit intermediates will be written.",
    )
    parser.add_argument(
        "--cache_file",
        default=None,
        help="Optional path to cache tensors and metadata (torch.save).",
    )
    parser.add_argument(
        "--identity_thresholds",
        default=DEFAULT_THRESHOLDS,
        help="Comma-separated identity thresholds (values in 0-1 or percents) and/or 'all'.",
    )
    parser.add_argument(
        "--min_acceptor_class_size",
        type=int,
        default=10,
        help="Minimum number of unique enzymes required to train an acceptor OvR head.",
    )
    parser.add_argument(
        "--cdhit_bin",
        default="cd-hit",
        help="cd-hit binary to use for identity clustering (default: assumes it is on PATH).",
    )
    parser.add_argument(
        "--logistic_c",
        type=float,
        default=1.0,
        help="Inverse regularisation strength for logistic regression (liblinear solver).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Retained for compatibility; embeddings are loaded on CPU.",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Number of parallel workers for LOOCV folds (1 disables parallelism).",
    )
    args = parser.parse_args()
    try:
        args.identity_thresholds = normalize_identity_thresholds(args.identity_thresholds)
    except ValueError as exc:
        parser.error(str(exc))
    if args.min_acceptor_class_size < 1:
        parser.error("--min_acceptor_class_size must be >= 1.")
    if args.n_jobs < 1:
        parser.error("--n_jobs must be >= 1.")
    return args


def find_fasta_with_function_logits(structures_dir: str) -> List[str]:
    fasta_ids = []
    for entry in os.listdir(structures_dir):
        entry_path = os.path.join(structures_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        emb_dir = os.path.join(entry_path, "embeddings")
        logits_path = os.path.join(emb_dir, f"{entry}_function_logits.pt")
        if os.path.isfile(logits_path):
            fasta_ids.append(entry)
    return sorted(fasta_ids)


def load_embeddings_for_fasta(structures_dir: str, fasta_id: str) -> Tuple[torch.Tensor, torch.Tensor]:
    emb_dir = os.path.join(structures_dir, fasta_id, "embeddings")
    logits_path = os.path.join(emb_dir, f"{fasta_id}_function_logits.pt")
    if not os.path.isfile(logits_path):
        raise FileNotFoundError(f"Missing logits tensor for {fasta_id} at {logits_path}")
    raw = torch.load(logits_path, map_location="cpu")
    mean_vec = raw.mean(dim=(1, 2)).squeeze(0).float()
    per_layer = raw.mean(dim=1).squeeze(0).float()  # [depth, hidden]
    layer_vec = per_layer.reshape(-1)
    return mean_vec, layer_vec


def build_dataset(db_path: str, structures_dir: str, cache_file: Optional[str] = None) -> Dict:
    if cache_file and os.path.exists(cache_file):
        try:
            cached = torch.load(cache_file)
            required_keys = {
                "cache_version",
                "X_mean",
                "X_layer",
                "fasta_ids",
                "donor_aromatic",
                "donor_aliphatic",
                "acceptor_classes_per_seq",
                "orthogroup_labels",
            }
            if cached.get("cache_version") == CACHE_VERSION and required_keys.issubset(cached.keys()):
                print(f"[INFO] Loaded dataset cache from {cache_file}")
                return cached
            else:
                print(f"[WARN] Cache at {cache_file} missing expected keys or version; rebuilding.")
        except Exception as exc:
            print(f"[WARN] Failed to load cache {cache_file}: {exc}. Recomputing.")
    with open(db_path, "r") as handle:
        db_data = json.load(handle)
    enzymes = db_data.get("enzymes", {})
    compounds = db_data.get("compounds", {})
    fasta_to_compounds: Dict[str, set] = defaultdict(set)
    fasta_to_orthogroup: Dict[str, str] = {}
    for enz in enzymes.values():
        fasta_id = enz.get("fasta_id")
        if not fasta_id:
            continue
        for cname in enz.get("associated_compounds", []):
            fasta_to_compounds[fasta_id].add(cname)
        og_label = (enz.get("orthology_data") or {}).get("orthologous_group")
        if not og_label:
            og_label = "NA"
        else:
            og_label = str(og_label)
        fasta_to_orthogroup[fasta_id] = og_label
    fasta_ids = find_fasta_with_function_logits(structures_dir)
    if not fasta_ids:
        raise RuntimeError(f"No embeddings found under {structures_dir}")
    embedding_mean_list: List[torch.Tensor] = []
    embedding_layer_list: List[torch.Tensor] = []
    donor_ar: List[int] = []
    donor_al: List[int] = []
    acceptor_classes_per_seq: List[List[str]] = []
    orthogroup_labels: List[str] = []
    missing_compounds = set()
    for fasta_id in fasta_ids:
        mean_vec, layer_vec = load_embeddings_for_fasta(structures_dir, fasta_id)
        embedding_mean_list.append(mean_vec)
        embedding_layer_list.append(layer_vec)
        donor_ar_flag = False
        donor_al_flag = False
        acceptor_classes: set = set()
        for cname in fasta_to_compounds.get(fasta_id, []):
            comp = compounds.get(cname)
            if comp is None:
                missing_compounds.add(cname)
                continue
            if comp.get("is_donor"):
                if comp.get("aromatic"):
                    donor_ar_flag = True
                if comp.get("aliphatic"):
                    donor_al_flag = True
            if comp.get("is_acceptor"):
                np_info = comp.get("npclassifier") or {}
                for cls in np_info.get("class_results") or []:
                    if cls:
                        acceptor_classes.add(cls)
        donor_ar.append(int(donor_ar_flag))
        donor_al.append(int(donor_al_flag))
        acceptor_classes_per_seq.append(sorted(acceptor_classes))
        orthogroup_labels.append(fasta_to_orthogroup.get(fasta_id, "NA"))
    if missing_compounds:
        print(f"[WARN] {len(missing_compounds)} compounds referenced by enzymes were not found in the DB.")
    X_mean = torch.stack(embedding_mean_list, dim=0).float()
    X_layer = torch.stack(embedding_layer_list, dim=0).float()
    dataset = {
        "cache_version": CACHE_VERSION,
        "X_mean": X_mean,
        "X_layer": X_layer,
        "fasta_ids": fasta_ids,
        "donor_aromatic": torch.tensor(donor_ar, dtype=torch.int64),
        "donor_aliphatic": torch.tensor(donor_al, dtype=torch.int64),
        "acceptor_classes_per_seq": acceptor_classes_per_seq,
        "orthogroup_labels": orthogroup_labels,
    }
    if cache_file:
        try:
            torch.save(dataset, cache_file)
            print(f"[INFO] Saved dataset cache to {cache_file}")
        except Exception as exc:
            print(f"[WARN] Failed to save cache to {cache_file}: {exc}")
    return dataset


def load_sequences_for_ids(fasta_file: str, fasta_ids: Sequence[str]) -> Dict[str, str]:
    seq_map: Dict[str, str] = {}
    alt_map: Dict[str, str] = {}
    for record in SeqIO.parse(fasta_file, "fasta"):
        seq_str = str(record.seq).upper()
        seq_map[record.id] = seq_str
        header_token = record.description.split()[0]
        alt_map[header_token] = seq_str
    result: Dict[str, str] = {}
    missing: List[str] = []
    for fid in fasta_ids:
        seq = seq_map.get(fid) or alt_map.get(fid)
        if seq is None:
            missing.append(fid)
        else:
            result[fid] = seq
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Found {len(missing)} fasta_ids without sequences in {fasta_file}. Examples: {preview}"
        )
    return result


def write_subset_fasta(fasta_ids: Sequence[str], seq_map: Dict[str, str], out_path: str) -> None:
    records = []
    for fid in fasta_ids:
        seq = seq_map.get(fid)
        if seq is None:
            continue
        records.append(SeqRecord(Seq(seq), id=fid, description=""))
    if not records:
        raise ValueError("No sequences available to write for cd-hit.")
    SeqIO.write(records, out_path, "fasta")


def identity_to_label(identity: Optional[float]) -> str:
    if identity is None:
        return "all_sequences"
    return f"max_identity_{int(round(identity * 100))}"


def identity_metadata(identity: Optional[float]) -> Dict[str, Optional[float]]:
    if identity is None:
        return {"identity_threshold": None, "min_dissimilarity": None}
    return {
        "identity_threshold": round(identity, 4),
        "min_dissimilarity": round(1.0 - identity, 4),
    }


def word_size_for_identity(identity: float) -> int:
    if identity >= 0.7:
        return 5
    if identity >= 0.6:
        return 4
    if identity >= 0.5:
        return 3
    return 2


def ensure_cdhit_clusters(
    cdhit_bin: str,
    fasta_path: str,
    identities: Sequence[float],
    output_dir: str,
) -> Dict[float, str]:
    os.makedirs(output_dir, exist_ok=True)
    cluster_paths: Dict[float, str] = {}
    for identity in identities:
        label = identity_to_label(identity)
        prefix = os.path.join(output_dir, label)
        clstr_path = prefix + ".clstr"
        if os.path.exists(clstr_path):
            print(f"[INFO] Reusing cd-hit clusters for identity {identity:.2f} at {clstr_path}")
            cluster_paths[identity] = clstr_path
            continue
        cmd = [
            cdhit_bin,
            "-i",
            fasta_path,
            "-o",
            prefix,
            "-c",
            f"{identity:.2f}",
            "-n",
            str(word_size_for_identity(identity)),
            "-T",
            "0",
            "-M",
            "0",
            "-d",
            "0",
        ]
        print(f"[INFO] Running cd-hit for identity {identity:.2f}")
        subprocess.run(cmd, check=True)
        cluster_paths[identity] = clstr_path
    return cluster_paths


ID_PATTERN = re.compile(r">(.+?)\.\.\.")


def load_cluster_membership(clstr_path: str) -> Tuple[Dict[str, int], Dict[str, int]]:
    cluster_sizes: Dict[str, int] = {}
    cluster_ids: Dict[str, int] = {}
    cluster_index = -1
    current_members: List[str] = []
    with open(clstr_path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">Cluster"):
                if current_members:
                    size = len(current_members)
                    for member in current_members:
                        cluster_sizes[member] = size
                        cluster_ids[member] = cluster_index
                cluster_index += 1
                current_members = []
                continue
            match = ID_PATTERN.search(line)
            if match:
                member = match.group(1)
                current_members.append(member)
    if current_members:
        size = len(current_members)
        for member in current_members:
            cluster_sizes[member] = size
            cluster_ids[member] = cluster_index
    return cluster_sizes, cluster_ids


def build_threshold_index_map(
    fasta_ids: Sequence[str],
    thresholds: Sequence[Optional[float]],
    cluster_paths: Dict[float, str],
) -> Tuple[Dict[str, Dict[str, Optional[float]]], Dict[str, Dict]]:
    threshold_map: Dict[str, Dict[str, Optional[float]]] = {}
    summary: Dict[str, Dict] = {}
    total = len(fasta_ids)
    for identity in thresholds:
        label = identity_to_label(identity)
        if identity is None:
            indices = list(range(total))
            summary[label] = {
                "identity_threshold": None,
                "min_dissimilarity": None,
                "candidate_count": total,
                "unique_fraction": 1.0 if total else 0.0,
            }
            threshold_map[label] = {"indices": indices, "identity": None}
            continue
        clstr_path = cluster_paths.get(identity)
        if not clstr_path or not os.path.exists(clstr_path):
            raise FileNotFoundError(f"Missing cd-hit clusters for identity {identity}: expected {clstr_path}")
        cluster_sizes, _ = load_cluster_membership(clstr_path)
        missing = [fid for fid in fasta_ids if fid not in cluster_sizes]
        if missing:
            preview = ", ".join(missing[:10])
            raise RuntimeError(f"cd-hit output missing {len(missing)} ids (examples: {preview})")
        indices = [idx for idx, fid in enumerate(fasta_ids) if cluster_sizes.get(fid, 0) <= 1]
        size_counter: Dict[int, int] = defaultdict(int)
        for size in cluster_sizes.values():
            size_counter[size] += 1
        summary[label] = {
            "identity_threshold": round(identity, 4),
            "min_dissimilarity": round(1.0 - identity, 4),
            "candidate_count": len(indices),
            "unique_fraction": round(len(indices) / total, 4) if total else 0.0,
            "cluster_size_distribution": dict(sorted(size_counter.items())),
        }
        threshold_map[label] = {"indices": indices, "identity": identity}
    return threshold_map, summary


def compute_metrics(y_true: np.ndarray, y_scores: np.ndarray) -> Dict[str, Optional[float]]:
    metrics: Dict[str, Optional[float]] = {
        "num_folds": int(y_true.size),
        "num_positive": int(y_true.sum()) if y_true.size else 0,
        "num_negative": int(y_true.size - y_true.sum()) if y_true.size else 0,
    }
    if y_true.size == 0:
        metrics.update(
            {
                "roc_auc": None,
                "average_precision": None,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
            }
        )
        return metrics
    has_pos = np.any(y_true == 1)
    has_neg = np.any(y_true == 0)
    if has_pos and has_neg:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
        metrics["average_precision"] = float(average_precision_score(y_true, y_scores))
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None
    y_pred = (y_scores >= 0.5).astype(int)
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics["precision"] = float(precision)
    metrics["recall"] = float(recall)
    metrics["f1"] = float(f1)
    return metrics


def summarize_weighted_metrics(metrics_per_group: Dict[str, Dict]) -> Dict[str, Optional[float]]:
    keys = ["roc_auc", "average_precision", "accuracy", "precision", "recall", "f1"]
    totals: Dict[str, float] = {k: 0.0 for k in keys}
    counts: Dict[str, int] = {k: 0 for k in keys}
    total_weight = 0
    for metrics in metrics_per_group.values():
        weight = int(metrics.get("group_size", 0))
        if weight <= 0:
            continue
        total_weight += weight
        for key in keys:
            value = metrics.get(key)
            if value is None:
                continue
            totals[key] += value * weight
            counts[key] += weight
    weighted: Dict[str, Optional[float]] = {}
    for key in keys:
        if counts[key] > 0:
            weighted[key] = totals[key] / counts[key]
        else:
            weighted[key] = None
    weighted["total_weight"] = total_weight
    return weighted

def compute_micro_metrics_from_predictions(preds: List[Dict]) -> Dict[str, Optional[float]]:
    if not preds:
        return {"roc_auc": None, "precision": None, "num_instances": 0}
    y_true = np.array([int(p.get("y_true", 0)) for p in preds])
    y_scores = np.array([float(p.get("y_score", 0.0)) for p in preds])
    metrics: Dict[str, Optional[float]] = {"num_instances": int(len(y_true))}
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
    except ValueError:
        metrics["roc_auc"] = None
    y_pred = (y_scores >= 0.5).astype(int)
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0)) if y_pred.size else None
    return metrics




def _ensure_2d_col(x: np.ndarray) -> np.ndarray:
    """Ensure column vector shape for 1D arrays."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return x


def _nan_guard(
    X: np.ndarray,
    label_vectors: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], int]:
    """Drop rows with NaNs/infs and align optional label vectors."""
    mask = np.isfinite(X).all(axis=1)
    Xc = X[mask]
    dropped = int((~mask).sum())
    cleaned_labels: Dict[str, np.ndarray] = {}
    if label_vectors:
        for name, y in label_vectors.items():
            y_arr = np.asarray(y)
            if y_arr.shape[0] != X.shape[0]:
                raise ValueError(
                    f"Label '{name}' has {y_arr.shape[0]} samples; expected {X.shape[0]} to match X."
                )
            cleaned_labels[name] = y_arr[mask]
    return Xc, cleaned_labels, dropped


def _zscore(X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Z-score features and return fitted stats."""
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)
    stats = {"mean": scaler.mean_, "scale": scaler.scale_}
    return Xs, stats


def differential_entropy_knn_1d(x: np.ndarray, k: int = 5, metric: str = 'chebyshev') -> float:
    """Estimate 1D differential entropy via Kozachenko–Leonenko estimator."""
    x = _ensure_2d_col(x)
    n = x.shape[0]
    if n <= k:
        raise ValueError(f"Need n_samples > k; got n={n}, k={k}")
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    nn.fit(x)
    dists, _ = nn.kneighbors(x, n_neighbors=k + 1, return_distance=True)
    rk = dists[:, -1]
    rk = np.clip(rk, 1e-12, None)
    c1 = 2.0
    value = np.mean(np.log(rk)) + np.log(c1) + np.log(n - 1) - np.log(k)
    return float(value)


def differential_entropy_knn_per_feature(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Vectorised per-feature entropy using the 1D estimator."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    entropies = np.empty(X.shape[1], dtype=float)
    for idx in range(X.shape[1]):
        entropies[idx] = differential_entropy_knn_1d(X[:, idx], k=k)
    return entropies


def mutual_info_per_feature(
    X: np.ndarray,
    y: np.ndarray,
    n_neighbors: int = 3,
    random_state: int = 0,
) -> np.ndarray:
    """Per-feature mutual information I(X_j; Y)."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples")
    if X.shape[0] <= 1:
        return np.zeros(X.shape[1], dtype=float)
    k = min(n_neighbors, max(1, X.shape[0] - 1))
    return mutual_info_classif(
        X,
        y,
        discrete_features=False,
        n_neighbors=k,
        random_state=random_state,
    )


def total_correlation_gaussian(X: np.ndarray, add_jitter: float = 1e-8) -> float:
    """Gaussian approximation of total correlation."""
    X = np.asarray(X)
    cov = np.cov(X, rowvar=False)
    cov = cov + np.eye(cov.shape[0]) * add_jitter
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        warnings.warn("Non-positive-definite covariance encountered; TC may be unstable.")
    d = cov.shape[0]
    h_joint = 0.5 * (d * np.log(2 * np.pi * np.e) + logdet)
    variances = np.clip(np.diag(cov), 1e-12, None)
    h_marg = 0.5 * np.sum(np.log(2 * np.pi * np.e * variances))
    return float(h_marg - h_joint)


def compute_information_diagnostics(
    X: np.ndarray,
    label_vectors: Optional[Dict[str, np.ndarray]] = None,
    *,
    standardize: bool = True,
    entropy_k: int = 5,
    mi_neighbors: int = 3,
    feature_names: Optional[Sequence[str]] = None,
    out_dir: Optional[Path] = None,
    embed_name: Optional[str] = None,
    top_k: int = 20,
    max_label_plots: int = 6,
) -> Dict[str, Any]:
    """Compute entropy, mutual information, and total correlation diagnostics."""
    label_vectors = label_vectors or {}
    Xc, cleaned_labels, dropped = _nan_guard(X, label_vectors if label_vectors else None)
    n_rows, n_cols = Xc.shape
    result: Dict[str, Any] = {
        "rows_input": int(X.shape[0]),
        "columns_input": int(X.shape[1]) if X.ndim == 2 else int(Xc.shape[1] if Xc.ndim == 2 else 0),
        "rows_used": int(n_rows),
        "dropped_rows": int(dropped),
        "standardized": bool(standardize),
        "entropy_k": int(entropy_k),
        "mi_neighbors": int(mi_neighbors),
        "summary_table_path": None,
        "plots": {},
        "entropy_top_features": [],
        "mi_top_features": {},
        "mi_summary_stats": {},
        "mi_skipped_labels": {},
        "total_correlation_nats": None,
        "scaler_stats": None,
    }
    if n_rows == 0 or n_cols == 0:
        return result
    if feature_names is None:
        feature_names = [f"dim{idx}" for idx in range(n_cols)]
    elif len(feature_names) != n_cols:
        raise ValueError("feature_names length must match number of columns in X")
    X_proc = Xc
    scaler_stats: Optional[Dict[str, np.ndarray]] = None
    if standardize and n_rows > 1:
        X_proc, scaler_stats = _zscore(Xc)
        result["scaler_stats"] = {k: np.asarray(v).tolist() for k, v in scaler_stats.items()}
    elif standardize:
        result["scaler_stats"] = {"mean": Xc.mean(axis=0).tolist(), "scale": np.ones(n_cols).tolist()}
    n_samples = X_proc.shape[0]
    if n_samples <= 1:
        entropies = np.full(n_cols, np.nan, dtype=float)
        tc_value = None
    else:
        effective_k = min(entropy_k, max(1, n_samples - 1))
        entropies = differential_entropy_knn_per_feature(X_proc, k=effective_k)
        tc_value = total_correlation_gaussian(X_proc)
    result["total_correlation_nats"] = tc_value
    summary_data: Dict[str, Any] = {
        "feature": feature_names,
        "entropy_nats": entropies,
    }
    mi_top: Dict[str, List[Dict[str, float]]] = {}
    mi_summary: Dict[str, Dict[str, float]] = {}
    mi_skipped: Dict[str, str] = {}
    for label_name, y_vec in cleaned_labels.items():
        unique_classes = np.unique(y_vec)
        if unique_classes.size < 2 or n_samples <= 1:
            mi_skipped[label_name] = "insufficient_class_variation"
            continue
        mi_values = mutual_info_per_feature(X_proc, y_vec, n_neighbors=mi_neighbors)
        safe_label = re.sub(r"[^A-Za-z0-9_]+", "_", label_name).strip("_") or "label"
        col_name = f"mi_{safe_label}_nats"
        summary_data[col_name] = mi_values
        order = np.argsort(mi_values)[::-1]
        top_indices = order[: min(top_k, len(order))]
        mi_top[label_name] = [
            {
                "feature": feature_names[idx],
                "mi_nats": float(mi_values[idx]),
            }
            for idx in top_indices
        ]
        mi_summary[label_name] = {
            "mean": float(np.mean(mi_values)),
            "max": float(np.max(mi_values)),
            "min": float(np.min(mi_values)),
        }
    summary_df = pd.DataFrame(summary_data)
    plots: Dict[str, str] = {}
    out_path: Optional[Path] = None
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        filename = f"info_metrics_{embed_name}.csv" if embed_name else "info_metrics.csv"
        summary_file = out_path / filename
        summary_df.to_csv(summary_file, index=False)
        result["summary_table_path"] = str(summary_file)
    if summary_df.shape[0] > 0:
        top_entropy = summary_df.nlargest(min(top_k, summary_df.shape[0]), "entropy_nats")
        result["entropy_top_features"] = [
            {
                "feature": row.feature,
                "entropy_nats": float(row.entropy_nats),
            }
            for row in top_entropy.itertuples()
        ]
        if out_path is not None:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(top_entropy["feature"], top_entropy["entropy_nats"], color="tab:blue", edgecolor="black", linewidth=0.6)
            ax.set_xticklabels(top_entropy["feature"], rotation=45, ha="right")
            ax.set_ylabel("Entropy (nats)")
            ax.set_title("Top features by entropy")
            fig.tight_layout()
            entropy_plot = out_path / (f"info_entropy_top_{embed_name}.png" if embed_name else "info_entropy_top.png")
            fig.savefig(entropy_plot, dpi=150)
            plt.close(fig)
            plots["entropy_top"] = str(entropy_plot)
    if out_path is not None and mi_top:
        for idx, (label_name, entries) in enumerate(mi_top.items()):
            if idx >= max_label_plots:
                break
            safe_label = re.sub(r"[^A-Za-z0-9_]+", "_", label_name).strip("_") or "label"
            fig, ax = plt.subplots(figsize=(8, 4.5))
            labels = [item["feature"] for item in entries]
            values = [item["mi_nats"] for item in entries]
            ax.bar(labels, values, color="tab:orange", edgecolor="black", linewidth=0.6)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_ylabel("Mutual information (nats)")
            ax.set_title(f"Top MI features: {label_name}")
            fig.tight_layout()
            plot_path = out_path / (
                f"info_mi_top_{safe_label}_{embed_name}.png" if embed_name else f"info_mi_top_{safe_label}.png"
            )
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            plots.setdefault("mi_top", {})[label_name] = str(plot_path)
    result["plots"].update(plots)
    result["mi_top_features"] = mi_top
    result["mi_summary_stats"] = mi_summary
    result["mi_skipped_labels"] = mi_skipped
    return result
def plot_two_metric_bars(
    category_keys: List[str],
    category_labels: List[str],
    metric_values: Dict[str, List[Optional[float]]],
    scatter_values: Optional[Dict[str, Dict[str, List[float]]]],
    title: str,
    out_path: Path,
) -> None:
    metric_order = ["roc_auc", "precision"]
    display_names = {"roc_auc": "ROC AUC", "precision": "Precision"}
    x = np.arange(len(category_keys))
    width = 0.28
    fig, ax = plt.subplots(figsize=(max(6, len(category_keys) * 1.6), 4.5))
    colors = ["tab:blue", "tab:orange"]
    offset_factor = 1.2

    for idx, metric_key in enumerate(metric_order):
        raw_series = metric_values.get(metric_key, [np.nan] * len(category_keys))
        values = []
        for val in raw_series:
            if val is None:
                values.append(np.nan)
            else:
                values.append(float(val))
        pos = x + (idx - 0.5) * width * offset_factor
        ax.bar(
            pos,
            values,
            width=width,
            label=display_names[metric_key],
            color=colors[idx],
            alpha=0.8,
            edgecolor="black",
            linewidth=0.6,
        )
        if scatter_values and metric_key in scatter_values:
            metric_scatter = scatter_values[metric_key]
            for j, cat_key in enumerate(category_keys):
                points = metric_scatter.get(cat_key, [])
                if not points:
                    continue
                points = [float(p) for p in points]
                if len(points) == 1:
                    offsets = [0.0]
                else:
                    offsets = np.linspace(-width * 0.25, width * 0.25, len(points))
                ax.scatter(
                    np.full(len(points), pos[j]) + offsets,
                    points,
                    color="black",
                    s=24,
                    alpha=0.7,
                    edgecolors="none",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(category_labels, rotation=30, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved plot to {out_path}")


def compute_embedding_diagnostics(
    X: np.ndarray,
    results_dir: str,
    embed_name: str,
    label_vectors: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    X = np.asarray(X)
    diagnostics: Dict[str, Any] = {}

    baseline = diag_compute_metrics(X)
    diagnostics["baseline"] = baseline

    X_no_const, keep_mask = drop_constant_columns(X, atol=0.0)
    kept_cols = int(np.sum(keep_mask))
    diagnostics["constant_columns"] = {
        "total_columns": int(len(keep_mask)),
        "kept_columns": kept_cols,
        "dropped_columns": int(len(keep_mask) - kept_cols),
    }
    diagnostics["after_drop_constant"] = diag_compute_metrics(X_no_const)

    unique_rows, counts, _ = deduplicate_rows(X_no_const)
    total_rows = X_no_const.shape[0]
    unique_rows_count = unique_rows.shape[0]
    duplicate_ratio = 1.0 - (unique_rows_count / total_rows) if total_rows else 0.0
    diagnostics["duplicate_summary"] = {
        "total_rows": int(total_rows),
        "unique_rows": int(unique_rows_count),
        "duplicate_ratio": float(duplicate_ratio),
        "max_count": int(counts.max()) if counts.size else 0,
        "num_groups_gt1": int(np.sum(counts > 1)),
    }
    diagnostics["after_deduplicate"] = diag_compute_metrics(unique_rows)

    X_no_pad, keep_rows = filter_pad_rows(X_no_const, pad_values=(0,), require_all=True)
    diagnostics["pad_rows_removed"] = {
        "dropped_rows": int(total_rows - X_no_pad.shape[0]),
        "total_rows": int(total_rows),
    }
    diagnostics["after_pad_filter"] = diag_compute_metrics(X_no_pad)

    X_centered = X - X.mean(axis=0, keepdims=True)
    cov = np.cov(X_centered, rowvar=False, bias=False)
    cov_path = Path(results_dir) / f"covariance_{embed_name}.npy"
    np.save(cov_path, cov)
    diagnostics["covariance_matrix_file"] = str(cov_path)
    diagnostics["baseline"]["covariance_matrix_file"] = str(cov_path)

    corr, corr_keep = safe_corrcoef(X)
    diagnostics["correlation_columns_kept"] = int(np.sum(corr_keep))
    diagnostics["correlation_columns_dropped"] = int(len(corr_keep) - np.sum(corr_keep))
    if corr.size:
        corr_path = Path(results_dir) / f"correlation_{embed_name}.npy"
        np.save(corr_path, corr)
        diagnostics["correlation_matrix_file"] = str(corr_path)
    else:
        diagnostics["correlation_matrix_file"] = None


    feature_names = [f"dim{idx}" for idx in range(X.shape[1])] if X.ndim == 2 else None
    info_dir = Path(results_dir) / "info_metrics"
    diagnostics["information_metrics"] = compute_information_diagnostics(
        X,
        label_vectors=label_vectors,
        feature_names=feature_names,
        out_dir=info_dir,
        embed_name=embed_name,
    )

    return diagnostics



def run_loocv(
    X: np.ndarray,
    y: np.ndarray,
    holdout_indices: Sequence[int],
    logistic_c: float,
    n_jobs: int = 1,
) -> Tuple[List[int], np.ndarray, np.ndarray, Dict[str, Optional[float]], List[Dict]]:
    if not holdout_indices:
        empty_true = np.array([], dtype=int)
        empty_scores = np.array([], dtype=float)
        metrics = compute_metrics(empty_true, empty_scores)
        metrics.update({"num_candidates": 0, "num_evaluated": 0, "skipped_folds": 0})
        return [], empty_true, empty_scores, metrics, []

    used_indices: List[int] = []
    y_true_list: List[int] = []
    y_score_list: List[float] = []
    skipped: List[Dict] = []
    model_params = dict(
        C=logistic_c,
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        fit_intercept=True,
    )
    n = len(y)

    def evaluate_index(idx: int) -> Dict:
        if idx < 0 or idx >= n:
            return {"status": "skip", "index": idx, "reason": "invalid_index"}
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        y_train = y[mask]
        if np.unique(y_train).size < 2:
            return {"status": "skip", "index": idx, "reason": "train_single_class"}
        X_train = X[mask]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X[idx].reshape(1, -1))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = LogisticRegression(**model_params)
                model.fit(X_train_scaled, y_train)
            prob = float(model.predict_proba(X_test_scaled)[0, 1])
        except Exception as exc:  # pragma: no cover - defensive pathway
            return {"status": "skip", "index": idx, "reason": f"fit_error:{type(exc).__name__}"}
        return {"status": "ok", "index": idx, "truth": int(y[idx]), "score": prob}

    worker_indices = list(holdout_indices)
    max_workers = max(1, n_jobs)
    if max_workers == 1 or len(worker_indices) <= 1:
        results_iter = list(map(evaluate_index, worker_indices))
    else:
        actual_workers = min(max_workers, len(worker_indices)) or 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=actual_workers) as executor:
            results_iter = list(executor.map(evaluate_index, worker_indices))

    for outcome in results_iter:
        if outcome["status"] == "ok":
            used_indices.append(outcome["index"])
            y_true_list.append(outcome["truth"])
            y_score_list.append(outcome["score"])
        else:
            skipped.append({"index": outcome.get("index"), "reason": outcome.get("reason", "unknown")})

    y_true_arr = np.array(y_true_list, dtype=int)
    y_scores_arr = np.array(y_score_list, dtype=float)
    metrics = compute_metrics(y_true_arr, y_scores_arr)
    metrics.update(
        {
            "num_candidates": len(holdout_indices),
            "num_evaluated": len(used_indices),
            "skipped_folds": len(skipped),
        }
    )
    return used_indices, y_true_arr, y_scores_arr, metrics, skipped


def cross_validate_by_group(
    X: np.ndarray,
    y: np.ndarray,
    group_labels: Sequence[str],
    logistic_c: float,
) -> Tuple[Dict[str, Dict], Dict[str, Dict], List[Dict], List[Dict]]:
    group_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, raw_label in enumerate(group_labels):
        label = raw_label if raw_label not in (None, "") else "NA"
        group_to_indices[str(label)].append(idx)

    metrics_per_group: Dict[str, Dict] = {}
    all_true: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    prediction_records: List[Dict] = []
    skipped_groups: List[Dict] = []
    n = len(y)
    for group_label, indices in sorted(group_to_indices.items()):
        if not indices:
            continue
        holdout = np.array(indices, dtype=int)
        train_mask = np.ones(n, dtype=bool)
        train_mask[holdout] = False
        if not train_mask.any():
            skipped_groups.append({"group": group_label, "reason": "no_training_data", "group_size": int(len(indices))})
            continue
        y_train = y[train_mask]
        if np.unique(y_train).size < 2:
            skipped_groups.append({"group": group_label, "reason": "train_single_class", "group_size": int(len(indices))})
            continue
        X_train = X[train_mask]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X[holdout])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = LogisticRegression(
                    C=logistic_c,
                    penalty="l2",
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=1000,
                    fit_intercept=True,
                )
                model.fit(X_train_scaled, y_train)
            probs = model.predict_proba(X_test_scaled)[:, 1]
        except Exception as exc:  # pragma: no cover - defensive pathway
            skipped_groups.append({"group": group_label, "reason": f"fit_error:{type(exc).__name__}", "group_size": int(len(indices))})
            continue
        y_true_group = y[holdout]
        metrics = compute_metrics(y_true_group, probs)
        metrics["num_folds"] = 1
        metrics.update({
            "group_size": int(len(indices)),
            "positive_in_group": int(y_true_group.sum()),
            "negative_in_group": int(len(indices) - y_true_group.sum()),
            "num_train": int(train_mask.sum()),
        })
        metrics_per_group[group_label] = metrics
        all_true.append(y_true_group)
        all_scores.append(probs)
        for idx, truth, score in zip(holdout, y_true_group, probs):
            prediction_records.append({
                "index": int(idx),
                "group": group_label,
                "y_true": int(truth),
                "y_score": float(score),
            })

    if all_true:
        concat_true = np.concatenate(all_true)
        concat_scores = np.concatenate(all_scores)
        combined_metrics = compute_metrics(concat_true, concat_scores)
    else:
        combined_metrics = compute_metrics(np.array([], dtype=int), np.array([], dtype=float))
    combined_metrics.update({
        "num_groups_total": int(len(group_to_indices)),
        "num_groups_evaluated": int(len(metrics_per_group)),
        "num_folds": int(len(metrics_per_group)),
        "group_size": int(sum(m.get("group_size", 0) for m in metrics_per_group.values())),
    })
    summary = {
        "combined_metrics": combined_metrics,
        "weighted_group_metrics": summarize_weighted_metrics(metrics_per_group),
    }
    return metrics_per_group, summary, prediction_records, skipped_groups


def run_donor_orthogroup_cv(
    X: np.ndarray,
    donor_labels: Dict[str, np.ndarray],
    group_labels: Sequence[str],
    logistic_c: float,
) -> Tuple[Dict[str, Dict], List[Dict], List[Dict]]:
    results: Dict[str, Dict] = {}
    prediction_records: List[Dict] = []
    skipped_records: List[Dict] = []
    for donor_name, y_vec in donor_labels.items():
        metrics_per_group, summary, preds, skipped = cross_validate_by_group(
            X, y_vec, group_labels, logistic_c
        )
        results[donor_name] = {
            "summary": summary,
            "groups": metrics_per_group,
            "skipped_groups": skipped,
        }
        for record in preds:
            rec = dict(record)
            rec["label"] = donor_name
            prediction_records.append(rec)
        for skip in skipped:
            sk = dict(skip)
            sk["label"] = donor_name
            skipped_records.append(sk)
    return results, prediction_records, skipped_records

def run_acceptor_orthogroup_cv(
    X: np.ndarray,
    selected_classes: Dict[str, List[int]],
    group_labels: Sequence[str],
    logistic_c: float,
    total_sequences: int,
) -> Tuple[Dict[str, Dict], List[Dict], List[Dict]]:
    results: Dict[str, Dict] = {}
    prediction_records: List[Dict] = []
    skipped_records: List[Dict] = []
    for label, indices_pos in selected_classes.items():
        y_vec = np.zeros(total_sequences, dtype=int)
        y_vec[indices_pos] = 1
        metrics_per_group, summary, preds, skipped = cross_validate_by_group(
            X, y_vec, group_labels, logistic_c
        )
        results[label] = {
            "summary": summary,
            "groups": metrics_per_group,
            "skipped_groups": skipped,
        }
        for record in preds:
            rec = dict(record)
            rec["label"] = label
            prediction_records.append(rec)
        for skip in skipped:
            sk = dict(skip)
            sk["label"] = label
            skipped_records.append(sk)
    return results, prediction_records, skipped_records




def main() -> None:
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    dataset = build_dataset(args.db, args.structures_dir, args.cache_file)
    plots_dir = Path(args.results_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    embedding_map = {
        "mean": dataset["X_mean"].cpu().numpy()
    }
    x_layer = dataset.get("X_layer")
    if x_layer is not None:
        embedding_map["layer"] = x_layer.cpu().numpy()
    fasta_ids: List[str] = dataset["fasta_ids"]
    donor_labels = {
        "aromatic": dataset["donor_aromatic"].cpu().numpy(),
        "aliphatic": dataset["donor_aliphatic"].cpu().numpy(),
    }
    acceptor_classes_per_seq: List[List[str]] = dataset["acceptor_classes_per_seq"]
    orthogroup_labels: List[str] = dataset["orthogroup_labels"]
    class_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, classes in enumerate(acceptor_classes_per_seq):
        for cls in classes:
            class_to_indices[cls].append(idx)
    selected_classes = {
        cls: indices for cls, indices in class_to_indices.items() if len(indices) >= args.min_acceptor_class_size
    }

    info_label_vectors: Dict[str, np.ndarray] = {}
    for donor_name, y_vec in donor_labels.items():
        info_label_vectors[f"donor_{donor_name}"] = y_vec
    for cls, indices in selected_classes.items():
        vec = np.zeros(len(fasta_ids), dtype=int)
        vec[indices] = 1
        info_label_vectors[f"acceptor_{cls}"] = vec

    embedding_dims = {name: int(arr.shape[1]) for name, arr in embedding_map.items()}
    embedding_labels = {}
    friendly_names = {}
    for name, dim in embedding_dims.items():
        if name == 'mean':
            embedding_labels[name] = f"{dim}-mean"
            friendly_names[name] = 'mean'
        elif name == 'layer':
            embedding_labels[name] = f"{dim}-flat"
            friendly_names[name] = 'flat'
        else:
            embedding_labels[name] = f"{dim}-{name}"
            friendly_names[name] = name
    dims_str = ", ".join(f"{friendly_names[name]}:{embedding_labels[name]}" for name in embedding_map)
    print(f"[INFO] Loaded {len(fasta_ids)} embeddings; feature sets -> {dims_str}.")
    print(
        f"[INFO] Donor positives -> aromatic: {int(donor_labels['aromatic'].sum())}, "
        f"aliphatic: {int(donor_labels['aliphatic'].sum())}"
    )
    print(f"[INFO] Using up to {max(1, args.n_jobs)} parallel worker(s) for LOOCV folds.")
    if selected_classes:
        class_summary = ", ".join(
            f"{cls} ({len(indices)})" for cls, indices in sorted(selected_classes.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        )
    else:
        class_summary = "none"
    print(
        f"[INFO] Eligible acceptor classes (>= {args.min_acceptor_class_size} enzymes): {class_summary}"
    )
    og_counts: Dict[str, int] = defaultdict(int)
    for label in orthogroup_labels:
        og_counts[label] += 1
    print(f"[INFO] Found {len(og_counts)} orthologous groups across the dataset.")

    seq_map = load_sequences_for_ids(args.fasta_file, fasta_ids)
    cdhit_dir = os.path.join(args.results_dir, "cdhit")
    os.makedirs(cdhit_dir, exist_ok=True)
    subset_fasta_path = os.path.join(cdhit_dir, "subset_sequences.fasta")
    write_subset_fasta(fasta_ids, seq_map, subset_fasta_path)
    identity_values = [thr for thr in args.identity_thresholds if thr is not None]
    cluster_paths: Dict[float, str] = {}
    if identity_values:
        cluster_paths = ensure_cdhit_clusters(args.cdhit_bin, subset_fasta_path, identity_values, cdhit_dir)
    threshold_map, threshold_summary = build_threshold_index_map(
        fasta_ids, args.identity_thresholds, cluster_paths
    )
    threshold_labels = list(threshold_map.keys())

    def format_threshold_label(th_label: str) -> str:
        info = threshold_summary.get(th_label, {})
        thr = info.get("identity_threshold")
        if thr is None:
            return "All identities"
        percent = int(round(thr * 100))
        return f"ID ≤ {percent}%"

    print("[INFO] Threshold candidate counts:")
    for label, info in threshold_summary.items():
        identity_display = (
            f"{info['identity_threshold']:.4f}" if info["identity_threshold"] is not None else "all"
        )
        dissim_display = (
            f"{info['min_dissimilarity']:.4f}" if info["min_dissimilarity"] is not None else "0.0"
        )
        print(
            f"  - {label}: candidates={info['candidate_count']}, identity={identity_display}, "
            f"min_dissimilarity={dissim_display}"
        )

    class_counts_all = {cls: len(indices) for cls, indices in sorted(class_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    class_counts_selected = {cls: len(indices) for cls, indices in sorted(selected_classes.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    default_embedding = "mean" if "mean" in embedding_map else next(iter(embedding_map))

    # Build stable, filename-safe tags for each embedding
    embedding_file_tags = {}
    for name in embedding_map:
        friendly = friendly_names.get(name, name)
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", friendly).strip("_")
        embedding_file_tags[name] = tag or name

    results = {
        "dataset": {
            "num_sequences": len(fasta_ids),
            "embedding_dims": embedding_dims,
            "embedding_labels": embedding_labels,
            "embedding_friendly_names": friendly_names,
            "embedding_file_tag": embedding_file_tags,
            "embedding_keys": list(embedding_map.keys()),
            "default_embedding_key": default_embedding,
            "default_embedding_label": embedding_labels[default_embedding],
            "cache_version": CACHE_VERSION,
            "donor_positive_counts": {k: int(v.sum()) for k, v in donor_labels.items()},
            "total_acceptor_classes": len(class_to_indices),
            "min_acceptor_class_size": args.min_acceptor_class_size,
            "n_jobs": max(1, args.n_jobs),
            "num_orthogroups": len(og_counts),
            "orthogroup_counts": dict(sorted(og_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "thresholds": threshold_summary,
        "embeddings": {},
    }

    for embed_name, X in embedding_map.items():
        friendly_label = friendly_names.get(embed_name, embed_name)
        embed_desc = embedding_labels.get(embed_name, f"{X.shape[1]}-{embed_name}")
        file_tag_str = embedding_file_tags.get(embed_name, friendly_label.replace(' ', '_'))
        print(f"[INFO] === Processing embedding '{friendly_label}' ({embed_desc}) ===")
        donor_metrics = {name: {} for name in donor_labels}
        acceptor_metrics = {cls: {} for cls in selected_classes}
        embed_results = {
            "embedding_key": embed_name,
            "embedding_label": friendly_label,
            "embedding_descriptor": embed_desc,
            "embedding_file_tag": file_tag_str,
            "embedding_dim": int(X.shape[1]),
            "embedding_metrics": compute_embedding_diagnostics(
                X,
                args.results_dir,
                file_tag_str,
                label_vectors=info_label_vectors,
            ),
            "donor": {},
            "acceptor": {
                "class_counts_all": dict(class_counts_all),
                "class_counts_selected": dict(class_counts_selected),
                "metrics": {},
            },
        }
        pred_records: List[Dict] = []
        skipped_records: List[Dict] = []

        for threshold_label, info in threshold_map.items():
            indices = info["indices"]
            identity_value = info["identity"]
            thr_meta = identity_metadata(identity_value)
            print(f"[INFO] ({friendly_label}) Running LOOCV for threshold '{threshold_label}' with {len(indices)} candidates.")
            for donor_name, y_vec in donor_labels.items():
                used_idx, y_true_arr, y_scores_arr, metrics, skipped = run_loocv(
                    X, y_vec, indices, args.logistic_c, args.n_jobs
                )
                metrics.update(thr_meta)
                metrics["positive_total"] = int(y_vec.sum())
                metrics["negative_total"] = int(len(y_vec) - y_vec.sum())
                donor_metrics[donor_name][threshold_label] = metrics
                for idx, truth, score in zip(used_idx, y_true_arr, y_scores_arr):
                    pred_records.append({
                        "task": "donor",
                        "label": donor_name,
                        "threshold": threshold_label,
                        "identity_threshold": thr_meta["identity_threshold"],
                        "min_dissimilarity": thr_meta["min_dissimilarity"],
                        "fasta_id": fasta_ids[idx],
                        "y_true": int(truth),
                        "y_score": float(score),
                        "embedding": file_tag_str,
                    })
                for skip in skipped:
                    fasta_id = fasta_ids[skip["index"]] if 0 <= skip["index"] < len(fasta_ids) else None
                    skipped_records.append({
                        "task": "donor",
                        "label": donor_name,
                        "threshold": threshold_label,
                        "fasta_id": fasta_id,
                        "reason": skip["reason"],
                        "embedding": file_tag_str,
                    })

        for cls, indices_pos in selected_classes.items():
            y_vec = np.zeros(len(fasta_ids), dtype=int)
            y_vec[indices_pos] = 1
            for threshold_label, info in threshold_map.items():
                holdout_indices = info["indices"]
                identity_value = info["identity"]
                thr_meta = identity_metadata(identity_value)
                used_idx, y_true_arr, y_scores_arr, metrics, skipped = run_loocv(
                    X, y_vec, holdout_indices, args.logistic_c, args.n_jobs
                )
                metrics.update(thr_meta)
                metrics["positive_total"] = int(len(indices_pos))
                metrics["negative_total"] = int(len(fasta_ids) - len(indices_pos))
                acceptor_metrics[cls][threshold_label] = metrics
                for idx, truth, score in zip(used_idx, y_true_arr, y_scores_arr):
                    pred_records.append({
                        "task": "acceptor",
                        "label": cls,
                        "threshold": threshold_label,
                        "identity_threshold": thr_meta["identity_threshold"],
                        "min_dissimilarity": thr_meta["min_dissimilarity"],
                        "fasta_id": fasta_ids[idx],
                        "y_true": int(truth),
                        "y_score": float(score),
                        "embedding": file_tag_str,
                    })
                for skip in skipped:
                    fasta_id = fasta_ids[skip["index"]] if 0 <= skip["index"] < len(fasta_ids) else None
                    skipped_records.append({
                        "task": "acceptor",
                        "label": cls,
                        "threshold": threshold_label,
                        "fasta_id": fasta_id,
                        "reason": skip["reason"],
                        "embedding": file_tag_str,
                    })

        embed_results["donor"] = donor_metrics
        embed_results["acceptor"]["metrics"] = acceptor_metrics

        embed_results.setdefault("plots", {})

        donor_plot_paths: Dict[str, str] = {}
        for donor_name in donor_labels:
            metrics_map = donor_metrics.get(donor_name, {})
            category_keys = threshold_labels
            category_labels: List[str] = []
            metric_series: Dict[str, List[Optional[float]]] = {"roc_auc": [], "precision": []}
            for threshold in category_keys:
                metrics = metrics_map.get(threshold)
                base_label = format_threshold_label(threshold)
                count = metrics.get("num_evaluated") if metrics else 0
                if count is None:
                    count = 0
                category_labels.append(f"{base_label} (n={int(count)})")
                for key in ("roc_auc", "precision"):
                    value = metrics.get(key) if metrics else None
                    metric_series[key].append(value)
            donor_plot_path = plots_dir / f"donor_identity_{donor_name}_{file_tag_str}.png"
            plot_two_metric_bars(
                category_keys,
                category_labels,
                metric_series,
                scatter_values=None,
                title=f"BAHD Donor {donor_name.capitalize()} Binary Classifier Metrics ({embed_desc})",
                out_path=donor_plot_path,
            )
            donor_plot_paths[donor_name] = str(donor_plot_path)
        embed_results["plots"]["donor_identity"] = donor_plot_paths

        acceptor_micro_identity: Dict[str, Dict[str, Optional[float]]] = {}
        for threshold in threshold_labels:
            filtered = [p for p in pred_records if p.get("task") == "acceptor" and p.get("threshold") == threshold]
            if not filtered:
                acceptor_micro_identity[threshold] = {"roc_auc": None, "precision": None, "num_instances": 0}
                continue
            y_true = np.array([int(p.get("y_true", 0)) for p in filtered])
            y_scores = np.array([float(p.get("y_score", 0.0)) for p in filtered])
            entry: Dict[str, Optional[float]] = {"num_instances": int(len(y_true))}
            try:
                entry["roc_auc"] = float(roc_auc_score(y_true, y_scores))
            except ValueError:
                entry["roc_auc"] = None
            y_pred = (y_scores >= 0.5).astype(int)
            entry["precision"] = float(precision_score(y_true, y_pred, zero_division=0)) if y_pred.size else None
            acceptor_micro_identity[threshold] = entry
        embed_results["acceptor"]["micro_metrics_identity"] = acceptor_micro_identity

        acceptor_scatter = {"roc_auc": {}, "precision": {}}
        for cls_name, metrics_map in acceptor_metrics.items():
            for threshold in threshold_labels:
                metrics = metrics_map.get(threshold)
                if not metrics:
                    continue
                for key in ("roc_auc", "precision"):
                    value = metrics.get(key)
                    if value is not None:
                        acceptor_scatter[key].setdefault(threshold, []).append(float(value))

        category_keys = threshold_labels
        category_labels = []
        micro_metric_values: Dict[str, List[Optional[float]]] = {"roc_auc": [], "precision": []}
        for threshold in category_keys:
            base_label = format_threshold_label(threshold)
            entry = acceptor_micro_identity.get(threshold, {})
            count = entry.get("num_instances", 0)
            category_labels.append(f"{base_label} (n={int(count)})")
            for key in ("roc_auc", "precision"):
                micro_metric_values[key].append(entry.get(key))

        acceptor_plot_path = plots_dir / f"acceptor_identity_{file_tag_str}.png"
        plot_two_metric_bars(
            category_keys,
            category_labels,
            micro_metric_values,
            acceptor_scatter,
            f"BAHD Acceptor NP Class OvR Classifier Micro-Averaged Metrics ({embed_desc})",
            acceptor_plot_path,
        )
        embed_results["plots"]["acceptor_identity"] = str(acceptor_plot_path)

        donor_ortho_results, donor_ortho_preds, donor_ortho_skips = run_donor_orthogroup_cv(
            X, donor_labels, orthogroup_labels, args.logistic_c
        )
        embed_results["donor_orthogroup_cv"] = donor_ortho_results

        acceptor_ortho_results, acceptor_ortho_preds, acceptor_ortho_skips = run_acceptor_orthogroup_cv(
            X, selected_classes, orthogroup_labels, args.logistic_c, len(fasta_ids)
        )
        embed_results["acceptor_orthogroup_cv"] = acceptor_ortho_results

        donor_micro_ortho: Dict[str, Dict[str, Optional[float]]] = {}
        for donor_name in donor_labels:
            donor_preds = [p for p in donor_ortho_preds if p.get("label") == donor_name]
            donor_micro_ortho[donor_name] = compute_micro_metrics_from_predictions(donor_preds)
            embed_results["donor_orthogroup_cv"][donor_name]["summary"]["micro_metrics"] = donor_micro_ortho[donor_name]
        embed_results["donor_orthogroup_cv"]["micro_metrics"] = donor_micro_ortho

        acceptor_micro_ortho = compute_micro_metrics_from_predictions(acceptor_ortho_preds)
        embed_results["acceptor_orthogroup_cv"]["micro_metrics"] = acceptor_micro_ortho

        ortho_categories: List[str] = []
        ortho_labels: List[str] = []
        ortho_metric_values = {"roc_auc": [], "precision": []}
        ortho_scatter = {"roc_auc": {}, "precision": {}}

        for donor_name in donor_labels:
            cat = f"donor_{donor_name}"
            ortho_categories.append(cat)
            metrics_summary = donor_micro_ortho.get(donor_name, {})
            count = metrics_summary.get("num_instances", 0)
            ortho_labels.append(f"Donor {donor_name.capitalize()} (n={int(count)})")
            roc_val = metrics_summary.get("roc_auc")
            prec_val = metrics_summary.get("precision")
            ortho_metric_values["roc_auc"].append(roc_val if roc_val is not None else np.nan)
            ortho_metric_values["precision"].append(prec_val if prec_val is not None else np.nan)
            for group_metrics in embed_results["donor_orthogroup_cv"][donor_name]["groups"].values():
                for key in ("roc_auc", "precision"):
                    value = group_metrics.get(key)
                    if value is not None:
                        ortho_scatter[key].setdefault(cat, []).append(float(value))

        ortho_categories.append("acceptor")
        acceptor_count = acceptor_micro_ortho.get("num_instances", 0)
        ortho_labels.append(f"Acceptor (n={int(acceptor_count)})")
        roc_val = acceptor_micro_ortho.get("roc_auc")
        prec_val = acceptor_micro_ortho.get("precision")
        ortho_metric_values["roc_auc"].append(roc_val if roc_val is not None else np.nan)
        ortho_metric_values["precision"].append(prec_val if prec_val is not None else np.nan)
        for cls_key, cls_data in acceptor_ortho_results.items():
            if not isinstance(cls_data, dict) or "groups" not in cls_data:
                continue
            for group_metrics in cls_data["groups"].values():
                for key in ("roc_auc", "precision"):
                    value = group_metrics.get(key)
                    if value is not None:
                        ortho_scatter[key].setdefault("acceptor", []).append(float(value))

        orth_plot_path = plots_dir / f"orthogroup_{file_tag_str}.png"
        plot_two_metric_bars(
            ortho_categories,
            ortho_labels,
            ortho_metric_values,
            ortho_scatter,
            f"BAHD Orthologous Group Micro-Averaged Metrics ({embed_desc})",
            orth_plot_path,
        )
        embed_results["plots"]["orthogroup"] = str(orth_plot_path)

        suffix = "" if embed_name == default_embedding else f"_{file_tag_str}"

        if pred_records:
            pred_df = pd.DataFrame(pred_records)
            pred_df.sort_values(["task", "label", "threshold", "fasta_id"], inplace=True)
            pred_path = os.path.join(args.results_dir, f"loocv_predictions{suffix}.tsv")
            pred_df.to_csv(pred_path, sep="	", index=False)
            print(f"[INFO] Saved fold predictions to {pred_path}")
            embed_results["loocv_predictions_file"] = pred_path
        else:
            embed_results["loocv_predictions_file"] = None

        if skipped_records:
            skipped_df = pd.DataFrame(skipped_records)
            skipped_df.sort_values(["task", "label", "threshold"], inplace=True)
            skipped_path = os.path.join(args.results_dir, f"loocv_skipped{suffix}.tsv")
            skipped_df.to_csv(skipped_path, sep="	", index=False)
            print(f"[INFO] Saved skipped-fold log to {skipped_path}")
            embed_results["loocv_skipped_file"] = skipped_path
        else:
            embed_results["loocv_skipped_file"] = None

        ortho_pred_records: List[Dict] = []
        for record in donor_ortho_preds:
            idx = record.get("index")
            fasta_id = fasta_ids[idx] if idx is not None and 0 <= idx < len(fasta_ids) else None
            ortho_pred_records.append({
                "task": "donor_orthogroup",
                "label": record.get("label"),
                "orthogroup": record.get("group"),
                "fasta_id": fasta_id,
                "y_true": record.get("y_true"),
                "y_score": record.get("y_score"),
                "embedding": file_tag_str,
            })
        for record in acceptor_ortho_preds:
            idx = record.get("index")
            fasta_id = fasta_ids[idx] if idx is not None and 0 <= idx < len(fasta_ids) else None
            ortho_pred_records.append({
                "task": "acceptor_orthogroup",
                "label": record.get("label"),
                "orthogroup": record.get("group"),
                "fasta_id": fasta_id,
                "y_true": record.get("y_true"),
                "y_score": record.get("y_score"),
                "embedding": file_tag_str,
            })
        if ortho_pred_records:
            ortho_df = pd.DataFrame(ortho_pred_records)
            ortho_df.sort_values(["task", "label", "orthogroup", "fasta_id"], inplace=True)
            ortho_path = os.path.join(args.results_dir, f"orthogroup_cv_predictions{suffix}.tsv")
            ortho_df.to_csv(ortho_path, sep="	", index=False)
            print(f"[INFO] Saved orthogroup CV predictions to {ortho_path}")
            embed_results["orthogroup_predictions_file"] = ortho_path
        else:
            embed_results["orthogroup_predictions_file"] = None

        ortho_skip_records: List[Dict] = []
        for skip in donor_ortho_skips:
            sk = dict(skip)
            sk["task"] = "donor_orthogroup"
            sk["embedding"] = embed_name
            ortho_skip_records.append(sk)
        for skip in acceptor_ortho_skips:
            sk = dict(skip)
            sk["task"] = "acceptor_orthogroup"
            sk["embedding"] = embed_name
            ortho_skip_records.append(sk)
        if ortho_skip_records:
            ortho_skip_df = pd.DataFrame(ortho_skip_records)
            ortho_skip_df.sort_values(["task", "label", "group"], inplace=True)
            ortho_skip_path = os.path.join(args.results_dir, f"orthogroup_cv_skipped{suffix}.tsv")
            ortho_skip_df.to_csv(ortho_skip_path, sep="	", index=False)
            print(f"[INFO] Saved orthogroup CV skip log to {ortho_skip_path}")
            embed_results["orthogroup_skipped_file"] = ortho_skip_path
        else:
            embed_results["orthogroup_skipped_file"] = None

        results["embeddings"][embed_name] = embed_results

    summary_path = os.path.join(args.results_dir, "function_classifier_metrics_v6.json")
    with open(summary_path, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"[INFO] Saved metrics summary to {summary_path}")

    threshold_rows = []
    for label, info in threshold_summary.items():
        row = {
            "threshold": label,
            "identity_threshold": info.get("identity_threshold"),
            "min_dissimilarity": info.get("min_dissimilarity"),
            "candidate_count": info.get("candidate_count"),
            "unique_fraction": info.get("unique_fraction"),
            "cluster_size_distribution": json.dumps(info.get("cluster_size_distribution", {})),
        }
        threshold_rows.append(row)
    if threshold_rows:
        threshold_df = pd.DataFrame(threshold_rows)
        threshold_path = os.path.join(args.results_dir, "loocv_thresholds.tsv")
        threshold_df.to_csv(threshold_path, sep="	", index=False)
        print(f"[INFO] Saved threshold summary to {threshold_path}")


if __name__ == "__main__":
    main()
