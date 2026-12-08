"""Shared data, feature and evaluation helpers for the pickle-based workflow.

These utilities support the earlier cache and training formats. For the
configuration-driven grouped benchmark, use data.py, features.py, models.py
and evaluation.py.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import subprocess
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


CACHE_EXPECTED_VERSION = 3
ID_PATTERN = re.compile(r">(.+?)\.\.\.")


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
                f"Identity thresholds must be in (0, 1] or percentages; received '{part}'."
            )
        if np.isclose(value, 1.0):
            if not seen_all:
                thresholds.append(None)
                seen_all = True
            continue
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


def load_cache(cache_file: str) -> Dict[str, Any]:
    if not cache_file or not os.path.isfile(cache_file):
        raise FileNotFoundError(f"Cache file not found: {cache_file}")
    data = torch.load(cache_file, map_location="cpu")
    required_keys = {
        "cache_version",
        "fasta_ids",
        "label_names",
        "labels",
    }
    missing = required_keys.difference(data.keys())
    if missing:
        raise ValueError(f"Cache missing required keys: {sorted(missing)}")
    version = data.get("cache_version")
    if version != CACHE_EXPECTED_VERSION:
        warnings.warn(
            f"Cache version {version} differs from expected {CACHE_EXPECTED_VERSION}; proceeding anyway.",
            RuntimeWarning,
        )
    if version == CACHE_EXPECTED_VERSION and "cache_signature" not in data:
        warnings.warn(
            "Cache is version 3 but missing cache_signature metadata; proceeding anyway.",
            RuntimeWarning,
        )
    return data


def to_numpy_label_matrix(labels: Any) -> np.ndarray:
    if torch.is_tensor(labels):
        arr = labels.detach().cpu().numpy()
    else:
        arr = np.asarray(labels)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D label matrix, got shape {arr.shape}")
    return arr.astype(np.int64, copy=False)


def to_poolable_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected tensor, found {type(tensor)}")
    t = tensor.detach().cpu().float()
    if t.ndim == 2:
        # [residues, dim] -> [residues, 1, dim]
        t = t.unsqueeze(1)
    return t


def residue_mean_pool_embedding(logits: torch.Tensor) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Expected tensor, got {type(logits)}")
    if logits.ndim == 4:
        if logits.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D logits, received {tuple(logits.shape)}")
        pooled = logits.squeeze(0).mean(dim=0)
    elif logits.ndim == 3:
        pooled = logits.mean(dim=0)
    else:
        raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")
    if pooled.ndim == 0:
        pooled = pooled.unsqueeze(0)
    return pooled.reshape(-1).float()


def prepare_embeddings(logits_list: Sequence[torch.Tensor]) -> np.ndarray:
    if not isinstance(logits_list, (list, tuple)) or not logits_list:
        raise ValueError("No tensors available to build embeddings.")
    feature_list: List[np.ndarray] = []
    expected_dim: Optional[int] = None
    for idx, raw in enumerate(logits_list):
        tensor = to_poolable_tensor(raw)
        if tensor.ndim == 4 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        if tensor.ndim != 3:
            raise ValueError(
                f"Tensor at index {idx} must be 3D after conversion; got {tuple(tensor.shape)}"
            )
        pooled = residue_mean_pool_embedding(tensor).numpy()
        if expected_dim is None:
            expected_dim = int(pooled.shape[0])
        elif int(pooled.shape[0]) != expected_dim:
            raise ValueError(
                f"Inconsistent pooled dimensions: expected {expected_dim}, got {pooled.shape[0]} at index {idx}"
            )
        feature_list.append(pooled.astype(np.float32, copy=False))
    return np.stack(feature_list, axis=0).astype(np.float32, copy=False)


def build_base_dataset(cache_data: Dict[str, Any]) -> Dict[str, Any]:
    if "fasta_ids" not in cache_data:
        raise ValueError("Cache missing fasta_ids.")
    fasta_ids = list(cache_data["fasta_ids"])
    label_names = list(cache_data.get("label_names") or [])
    label_matrix = to_numpy_label_matrix(cache_data.get("labels"))
    if len(label_names) != label_matrix.shape[1]:
        raise ValueError("label_names length does not match label matrix width.")
    if len(fasta_ids) != label_matrix.shape[0]:
        raise ValueError("fasta_ids length does not match label matrix rows.")

    dataset = {
        "fasta_ids": fasta_ids,
        "label_names": label_names,
        "label_matrix": label_matrix,
        "orthogroup_labels": list(cache_data.get("orthogroup_labels") or ["NA"] * len(fasta_ids)),
        "acceptor_class_names": list(cache_data.get("acceptor_class_names") or []),
        "acceptor_superclass_names": list(cache_data.get("acceptor_superclass_names") or []),
        "acceptor_pathway_names": list(cache_data.get("acceptor_pathway_names") or []),
        "acceptor_classes_per_seq": list(cache_data.get("acceptor_classes_per_seq") or [[] for _ in fasta_ids]),
        "acceptor_superclasses_per_seq": list(cache_data.get("acceptor_superclasses_per_seq") or [[] for _ in fasta_ids]),
        "acceptor_pathways_per_seq": list(cache_data.get("acceptor_pathways_per_seq") or [[] for _ in fasta_ids]),
    }
    return dataset


def subset_dataset(dataset: Dict[str, Any], indices: Sequence[int]) -> Dict[str, Any]:
    idx_list = list(indices)
    if not idx_list:
        raise ValueError("Cannot subset with empty indices.")
    n = len(dataset["fasta_ids"])
    if any(idx < 0 or idx >= n for idx in idx_list):
        raise ValueError("Subset indices out of bounds.")

    def subset_list(values: Sequence[Any]) -> List[Any]:
        return [values[idx] for idx in idx_list]

    out = dict(dataset)
    out["fasta_ids"] = subset_list(dataset["fasta_ids"])
    out["orthogroup_labels"] = subset_list(dataset["orthogroup_labels"])
    out["acceptor_classes_per_seq"] = subset_list(dataset["acceptor_classes_per_seq"])
    out["acceptor_superclasses_per_seq"] = subset_list(dataset["acceptor_superclasses_per_seq"])
    out["acceptor_pathways_per_seq"] = subset_list(dataset["acceptor_pathways_per_seq"])
    out["label_matrix"] = np.asarray(dataset["label_matrix"])[idx_list]
    return out


def resolve_label_index(label_names: Sequence[str], prefix: str, name: str) -> Optional[int]:
    target = f"{prefix}::{name}"
    if target in label_names:
        return label_names.index(target)
    if name in label_names:
        return label_names.index(name)
    return None


def build_donor_targets(dataset: Dict[str, Any]) -> Dict[str, np.ndarray]:
    label_names = dataset["label_names"]
    label_matrix = np.asarray(dataset["label_matrix"])
    donors: Dict[str, str] = {
        "aromatic": "donor_aromatic",
        "aliphatic": "donor_aliphatic",
    }
    out: Dict[str, np.ndarray] = {}
    for donor_name, label_key in donors.items():
        if label_key not in label_names:
            raise ValueError(f"Required donor label missing: {label_key}")
        idx = label_names.index(label_key)
        out[donor_name] = label_matrix[:, idx].astype(np.int64, copy=False)
    return out


def build_acceptor_targets(
    dataset: Dict[str, Any],
    *,
    label_type: str,
    min_size: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    if label_type == "class":
        prefix = "acceptor_class"
        members = dataset["acceptor_classes_per_seq"]
    elif label_type == "superclass":
        prefix = "acceptor_superclass"
        members = dataset["acceptor_superclasses_per_seq"]
    elif label_type == "pathway":
        prefix = "acceptor_pathway"
        members = dataset["acceptor_pathways_per_seq"]
    else:
        raise ValueError(f"Unsupported acceptor label type: {label_type}")

    label_names = dataset["label_names"]
    label_matrix = np.asarray(dataset["label_matrix"])
    label_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, labels in enumerate(members):
        for label in labels:
            label_to_indices[str(label)].append(idx)

    selected_items = [
        (label, idxs) for label, idxs in label_to_indices.items() if len(idxs) >= min_size
    ]
    selected_items.sort(key=lambda kv: (-len(kv[1]), kv[0]))

    targets: Dict[str, np.ndarray] = {}
    class_sizes: Dict[str, int] = {}
    n_rows = label_matrix.shape[0]
    for label, indices in selected_items:
        col_idx = resolve_label_index(label_names, prefix, label)
        if col_idx is None:
            continue
        vec = label_matrix[:, col_idx].astype(np.int64, copy=False)
        positives = int(vec.sum())
        if positives == 0 or positives == n_rows:
            continue
        targets[label] = vec
        class_sizes[label] = positives
    return targets, class_sizes


def compute_binary_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    y_margins: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    if y_true.shape != y_scores.shape:
        raise ValueError(f"Shape mismatch between y_true {y_true.shape} and y_scores {y_scores.shape}")
    n = int(y_true.size)
    metrics: Dict[str, Optional[float]] = {
        "num_evaluated": n,
        "positive_total": int(y_true.sum()) if n else 0,
        "negative_total": int(n - y_true.sum()) if n else 0,
        "auroc": None,
        "average_precision": None,
        "mean_margin": None,
    }
    if n == 0:
        return metrics

    has_pos = bool(np.any(y_true == 1))
    has_neg = bool(np.any(y_true == 0))
    if has_pos and has_neg:
        metrics["auroc"] = float(roc_auc_score(y_true, y_scores))
        metrics["average_precision"] = float(average_precision_score(y_true, y_scores))

    if y_margins is None:
        signed_margin = (2.0 * y_true.astype(np.float64) - 1.0) * (y_scores - 0.5)
    else:
        y_margins = np.asarray(y_margins, dtype=np.float64)
        if y_margins.shape != y_true.shape:
            raise ValueError(
                f"Shape mismatch between y_true {y_true.shape} and y_margins {y_margins.shape}"
            )
        signed_margin = (2.0 * y_true.astype(np.float64) - 1.0) * y_margins
    metrics["mean_margin"] = float(np.mean(signed_margin))
    return metrics


def micro_metrics_from_predictions(pred_rows: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not pred_rows:
        return compute_binary_metrics(np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float))
    y_true = np.array([int(row.get("y_true", 0)) for row in pred_rows], dtype=np.int64)
    y_scores = np.array([float(row.get("y_score", 0.0)) for row in pred_rows], dtype=np.float64)
    has_margin = any(row.get("y_margin") is not None for row in pred_rows)
    y_margins = None
    if has_margin:
        y_margins = np.array(
            [float(row.get("y_margin", 0.0)) if row.get("y_margin") is not None else 0.0 for row in pred_rows],
            dtype=np.float64,
        )
    return compute_binary_metrics(y_true, y_scores, y_margins=y_margins)


def weighted_metrics(
    metrics_by_label: Dict[str, Dict[str, Any]],
    class_sizes: Dict[str, int],
) -> Dict[str, Optional[float]]:
    totals = {"auroc": 0.0, "average_precision": 0.0, "mean_margin": 0.0}
    weights = {"auroc": 0.0, "average_precision": 0.0, "mean_margin": 0.0}
    total_evaluated = 0
    total_pos = 0
    total_neg = 0
    total_class_weight = 0

    for label, metrics in metrics_by_label.items():
        w = int(class_sizes.get(label, 0))
        if w <= 0:
            continue
        total_class_weight += w
        total_evaluated += int(metrics.get("num_evaluated", 0) or 0)
        total_pos += int(metrics.get("positive_total", 0) or 0)
        total_neg += int(metrics.get("negative_total", 0) or 0)
        for key in totals:
            value = metrics.get(key)
            if value is None:
                continue
            totals[key] += float(value) * w
            weights[key] += float(w)

    return {
        "num_evaluated": int(total_evaluated),
        "positive_total": int(total_pos),
        "negative_total": int(total_neg),
        "class_weight_total": int(total_class_weight),
        "auroc": (totals["auroc"] / weights["auroc"]) if weights["auroc"] > 0 else None,
        "average_precision": (
            totals["average_precision"] / weights["average_precision"]
            if weights["average_precision"] > 0
            else None
        ),
        "mean_margin": (
            totals["mean_margin"] / weights["mean_margin"] if weights["mean_margin"] > 0 else None
        ),
    }


def run_loocv_binary(
    X: np.ndarray,
    y: np.ndarray,
    candidate_indices: Sequence[int],
    logistic_params: Dict[str, Any],
    *,
    n_jobs: int = 1,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    idx_list = list(candidate_indices)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D X, got shape {X.shape}")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError(f"Expected y shape ({X.shape[0]},), got {y.shape}")
    if not idx_list:
        return [], np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float), []

    n = X.shape[0]
    model_params = dict(logistic_params)

    def evaluate(idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= n:
            return {"status": "skip", "index": idx, "reason": "invalid_index"}
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        y_train = y[mask]
        if np.unique(y_train).size < 2:
            return {"status": "skip", "index": idx, "reason": "train_single_class"}
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X[mask])
        X_test_scaled = scaler.transform(X[idx].reshape(1, -1))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = LogisticRegression(**model_params)
                model.fit(X_train_scaled, y_train)
            score = float(model.predict_proba(X_test_scaled)[0, 1])
            margin = float(model.decision_function(X_test_scaled)[0])
        except Exception as exc:
            return {"status": "skip", "index": idx, "reason": f"fit_error:{type(exc).__name__}"}
        return {
            "status": "ok",
            "index": idx,
            "y_true": int(y[idx]),
            "y_score": score,
            "y_margin": margin,
        }

    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError("--n_jobs must be >= 1 or -1 (all cores).")

    outcomes: List[Dict[str, Any]]
    if n_jobs <= 1 or len(idx_list) <= 1:
        outcomes = []
        for idx in idx_list:
            outcomes.append(evaluate(idx))
            if progress_callback is not None:
                progress_callback(1)
    else:
        max_workers = max(1, min(n_jobs, len(idx_list)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(evaluate, idx) for idx in idx_list]
            outcomes_by_pos: List[Optional[Dict[str, Any]]] = [None] * len(futures)
            future_to_pos = {future: pos for pos, future in enumerate(futures)}
            for future in concurrent.futures.as_completed(futures):
                pos = future_to_pos[future]
                outcomes_by_pos[pos] = future.result()
                if progress_callback is not None:
                    progress_callback(1)
            outcomes = [item for item in outcomes_by_pos if item is not None]

    used_indices: List[int] = []
    y_true_list: List[int] = []
    y_score_list: List[float] = []
    y_margin_list: List[float] = []
    skipped: List[Dict[str, Any]] = []
    for item in outcomes:
        if item.get("status") == "ok":
            used_indices.append(int(item["index"]))
            y_true_list.append(int(item["y_true"]))
            y_score_list.append(float(item["y_score"]))
            y_margin_list.append(float(item["y_margin"]))
        else:
            skipped.append({"index": item.get("index"), "reason": item.get("reason", "unknown")})
    return (
        used_indices,
        np.array(y_true_list, dtype=np.int64),
        np.array(y_score_list, dtype=np.float64),
        np.array(y_margin_list, dtype=np.float64),
        skipped,
    )


def fit_and_predict_binary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    logistic_params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_test = np.asarray(X_test, dtype=np.float32)
    if X_test.ndim != 2:
        raise ValueError(f"Expected 2D X_test, got shape {X_test.shape}")
    if X_train.ndim != 2 or y_train.ndim != 1 or y_train.shape[0] != X_train.shape[0]:
        raise ValueError("Training shapes are invalid for binary fitting.")
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        return np.array([], dtype=float), np.array([], dtype=float), "empty_split"
    if np.unique(y_train).size < 2:
        return np.array([], dtype=float), np.array([], dtype=float), "train_single_class"

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = LogisticRegression(**dict(logistic_params))
            model.fit(X_train_scaled, y_train)
        y_score = model.predict_proba(X_test_scaled)[:, 1]
        y_margin = model.decision_function(X_test_scaled)
    except Exception as exc:
        return np.array([], dtype=float), np.array([], dtype=float), f"fit_error:{type(exc).__name__}"
    return y_score.astype(np.float64), y_margin.astype(np.float64), None


def identity_to_label(identity: Optional[float]) -> str:
    if identity is None:
        return "max_identity_100"
    return f"max_identity_{int(round(identity * 100))}"


def identity_metadata(identity: Optional[float]) -> Dict[str, Optional[float]]:
    if identity is None:
        return {"identity_threshold": 1.0, "min_dissimilarity": 0.0}
    return {
        "identity_threshold": float(round(identity, 4)),
        "min_dissimilarity": float(round(1.0 - identity, 4)),
    }


def word_size_for_identity(identity: float) -> int:
    if identity >= 0.7:
        return 5
    if identity >= 0.6:
        return 4
    if identity >= 0.5:
        return 3
    return 2


def load_sequences_for_ids(fasta_file: str, fasta_ids: Sequence[str]) -> Dict[str, str]:
    seq_map: Dict[str, str] = {}
    alt_map: Dict[str, str] = {}
    for record in SeqIO.parse(fasta_file, "fasta"):
        seq_str = str(record.seq).upper()
        seq_map[record.id] = seq_str
        header_token = record.description.split()[0]
        alt_map[header_token] = seq_str
    out: Dict[str, str] = {}
    missing: List[str] = []
    for fid in fasta_ids:
        seq = seq_map.get(fid) or alt_map.get(fid)
        if seq is None:
            missing.append(fid)
        else:
            out[fid] = seq
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Found {len(missing)} FASTA IDs not present in {fasta_file}. Examples: {preview}"
        )
    return out


def write_subset_fasta(fasta_ids: Sequence[str], seq_map: Dict[str, str], out_path: str) -> None:
    records: List[SeqRecord] = []
    for fid in fasta_ids:
        seq = seq_map.get(fid)
        if seq is None:
            continue
        records.append(SeqRecord(Seq(seq), id=fid, description=""))
    if not records:
        raise ValueError("No sequences to write for cd-hit subset.")
    SeqIO.write(records, out_path, "fasta")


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
        subprocess.run(cmd, check=True)
        cluster_paths[identity] = clstr_path
    return cluster_paths


def load_cluster_membership(clstr_path: str) -> Dict[str, int]:
    cluster_sizes: Dict[str, int] = {}
    cluster_index = -1
    current_members: List[str] = []
    with open(clstr_path, "r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            if text.startswith(">Cluster"):
                if current_members:
                    size = len(current_members)
                    for member in current_members:
                        cluster_sizes[member] = size
                cluster_index += 1
                current_members = []
                continue
            match = ID_PATTERN.search(text)
            if match:
                current_members.append(match.group(1))
    if current_members:
        size = len(current_members)
        for member in current_members:
            cluster_sizes[member] = size
    return cluster_sizes


def build_threshold_index_map(
    fasta_ids: Sequence[str],
    thresholds: Sequence[Optional[float]],
    cluster_paths: Dict[float, str],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    threshold_map: Dict[str, Dict[str, Any]] = {}
    threshold_summary: Dict[str, Dict[str, Any]] = {}
    total = len(fasta_ids)

    for identity in thresholds:
        label = identity_to_label(identity)
        if identity is None:
            indices = list(range(total))
            threshold_map[label] = {"indices": indices, "identity": None}
            threshold_summary[label] = {
                "identity_threshold": 1.0,
                "min_dissimilarity": 0.0,
                "candidate_count": len(indices),
                "unique_fraction": 1.0 if total else 0.0,
            }
            continue

        clstr_path = cluster_paths.get(identity)
        if not clstr_path or not os.path.exists(clstr_path):
            raise FileNotFoundError(f"Missing cd-hit cluster output for identity={identity}: {clstr_path}")
        cluster_sizes = load_cluster_membership(clstr_path)
        missing = [fid for fid in fasta_ids if fid not in cluster_sizes]
        if missing:
            preview = ", ".join(missing[:10])
            raise RuntimeError(
                f"cd-hit cluster file missing {len(missing)} FASTA IDs. Examples: {preview}"
            )
        indices = [idx for idx, fid in enumerate(fasta_ids) if cluster_sizes.get(fid, 0) <= 1]
        size_dist: Dict[int, int] = defaultdict(int)
        for size in cluster_sizes.values():
            size_dist[int(size)] += 1
        threshold_map[label] = {"indices": indices, "identity": identity}
        threshold_summary[label] = {
            "identity_threshold": float(round(identity, 4)),
            "min_dissimilarity": float(round(1.0 - identity, 4)),
            "candidate_count": int(len(indices)),
            "unique_fraction": float(round((len(indices) / total), 4)) if total else 0.0,
            "cluster_size_distribution": dict(sorted(size_dist.items())),
        }

    return threshold_map, threshold_summary


__all__ = [
    "CACHE_EXPECTED_VERSION",
    "normalize_identity_thresholds",
    "load_cache",
    "to_numpy_label_matrix",
    "to_poolable_tensor",
    "residue_mean_pool_embedding",
    "prepare_embeddings",
    "build_base_dataset",
    "subset_dataset",
    "resolve_label_index",
    "build_donor_targets",
    "build_acceptor_targets",
    "compute_binary_metrics",
    "micro_metrics_from_predictions",
    "weighted_metrics",
    "run_loocv_binary",
    "fit_and_predict_binary",
    "identity_to_label",
    "identity_metadata",
    "load_sequences_for_ids",
    "write_subset_fasta",
    "ensure_cdhit_clusters",
    "build_threshold_index_map",
]
