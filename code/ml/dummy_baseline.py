#!/usr/bin/env python3
"""Calculate deterministic dummy-classifier scores for the older benchmark format.

Read a saved v12 metrics record and its label cache, and export baseline AP
summaries for the recorded training and test partitions. This compatibility
utility is separate from the grouped benchmark's prevalence baselines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score


def _parse_acceptor_label_types(raw: Any) -> List[str]:
    valid = {"class", "superclass", "pathway"}
    if isinstance(raw, list):
        vals = [str(x).strip().lower() for x in raw]
    else:
        vals = [x.strip().lower() for x in str(raw or "").split(",") if x.strip()]
    out: List[str] = []
    for v in vals:
        if v in valid and v not in out:
            out.append(v)
    return out or ["class"]


def _load_cache(cache_file: str) -> Dict[str, Any]:
    if not cache_file:
        raise FileNotFoundError("Empty cache path.")
    data = torch.load(cache_file, map_location="cpu")
    return dict(data)


def _to_numpy_label_matrix(labels: Any) -> np.ndarray:
    if torch.is_tensor(labels):
        arr = labels.detach().cpu().numpy()
    else:
        arr = np.asarray(labels)
    return arr.astype(np.int64, copy=False)


def _build_base_dataset(cache_data: Dict[str, Any]) -> Dict[str, Any]:
    fasta_ids = list(cache_data["fasta_ids"])
    label_names = list(cache_data.get("label_names") or [])
    label_matrix = _to_numpy_label_matrix(cache_data.get("labels"))
    return {
        "fasta_ids": fasta_ids,
        "label_names": label_names,
        "label_matrix": label_matrix,
        "acceptor_classes_per_seq": list(cache_data.get("acceptor_classes_per_seq") or [[] for _ in fasta_ids]),
        "acceptor_superclasses_per_seq": list(cache_data.get("acceptor_superclasses_per_seq") or [[] for _ in fasta_ids]),
        "acceptor_pathways_per_seq": list(cache_data.get("acceptor_pathways_per_seq") or [[] for _ in fasta_ids]),
    }


def _subset_dataset(dataset: Dict[str, Any], indices: Sequence[int]) -> Dict[str, Any]:
    idx = list(indices)
    out = dict(dataset)
    out["fasta_ids"] = [dataset["fasta_ids"][i] for i in idx]
    out["acceptor_classes_per_seq"] = [dataset["acceptor_classes_per_seq"][i] for i in idx]
    out["acceptor_superclasses_per_seq"] = [dataset["acceptor_superclasses_per_seq"][i] for i in idx]
    out["acceptor_pathways_per_seq"] = [dataset["acceptor_pathways_per_seq"][i] for i in idx]
    out["label_matrix"] = np.asarray(dataset["label_matrix"])[idx]
    return out


def _resolve_label_index(label_names: Sequence[str], prefix: str, name: str) -> Optional[int]:
    target = f"{prefix}::{name}"
    if target in label_names:
        return label_names.index(target)
    if name in label_names:
        return label_names.index(name)
    return None


def _build_donor_targets(dataset: Dict[str, Any]) -> Dict[str, np.ndarray]:
    names = dataset["label_names"]
    mat = np.asarray(dataset["label_matrix"])
    out: Dict[str, np.ndarray] = {}
    for donor_name, label_key in (("aromatic", "donor_aromatic"), ("aliphatic", "donor_aliphatic")):
        if label_key not in names:
            continue
        out[donor_name] = mat[:, names.index(label_key)].astype(np.int64, copy=False)
    return out


def _build_acceptor_targets(
    dataset: Dict[str, Any], *, label_type: str, min_size: int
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
        return {}, {}
    names = dataset["label_names"]
    mat = np.asarray(dataset["label_matrix"])
    label_to_indices: Dict[str, List[int]] = {}
    for i, labels in enumerate(members):
        for lbl in labels:
            label_to_indices.setdefault(str(lbl), []).append(i)
    n_rows = int(mat.shape[0])
    targets: Dict[str, np.ndarray] = {}
    sizes: Dict[str, int] = {}
    for label, idxs in sorted(label_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(idxs) < int(min_size):
            continue
        col = _resolve_label_index(names, prefix, label)
        if col is None:
            continue
        vec = mat[:, col].astype(np.int64, copy=False)
        pos = int(vec.sum())
        if pos <= 0 or pos >= n_rows:
            continue
        targets[label] = vec
        sizes[label] = pos
    return targets, sizes


def _deterministic_strategies() -> List[Tuple[str, Dict[str, Any]]]:
    return [
        ("most_frequent", {"strategy": "most_frequent"}),
        ("prior", {"strategy": "prior"}),
        ("constant_0", {"strategy": "constant", "constant": 0}),
        ("constant_1", {"strategy": "constant", "constant": 1}),
    ]


def _positive_proba(model: DummyClassifier, X: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 in classes:
        return probs[:, classes.index(1)].astype(float, copy=False)
    return np.zeros(probs.shape[0], dtype=float)


def _best_dummy_aupr_loocv(
    y_all: np.ndarray, candidate_indices: Sequence[int]
) -> Tuple[Optional[float], Optional[str]]:
    idxs = [int(i) for i in candidate_indices if 0 <= int(i) < int(y_all.shape[0])]
    if not idxs:
        return None, None
    n_all = int(y_all.shape[0])
    true_vals: List[int] = []
    strategy_scores: Dict[str, List[float]] = {k: [] for k, _ in _deterministic_strategies()}
    for idx in idxs:
        mask = np.ones(n_all, dtype=bool)
        mask[idx] = False
        y_train = y_all[mask].astype(int, copy=False)
        if np.unique(y_train).size < 2:
            continue
        true_vals.append(int(y_all[idx]))
        X_train = np.zeros((y_train.shape[0], 1), dtype=float)
        X_test = np.zeros((1, 1), dtype=float)
        for name, kwargs in _deterministic_strategies():
            clf = DummyClassifier(**kwargs)
            clf.fit(X_train, y_train)
            strategy_scores[name].append(float(_positive_proba(clf, X_test)[0]))
    y_true = np.asarray(true_vals, dtype=int)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None, None
    best: Optional[float] = None
    best_name: Optional[str] = None
    for name in strategy_scores:
        y_score = np.asarray(strategy_scores[name], dtype=float)
        if y_score.shape[0] != y_true.shape[0]:
            continue
        ap = float(average_precision_score(y_true, y_score))
        if best is None or ap > best:
            best = ap
            best_name = name
    return best, best_name


def _best_dummy_aupr_test(y_train: np.ndarray, y_test: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    if y_test.size == 0 or np.unique(y_test).size < 2 or np.unique(y_train).size < 2:
        return None, None
    X_train = np.zeros((y_train.shape[0], 1), dtype=float)
    X_test = np.zeros((y_test.shape[0], 1), dtype=float)
    best: Optional[float] = None
    best_name: Optional[str] = None
    for _, kwargs in _deterministic_strategies():
        clf = DummyClassifier(**kwargs)
        clf.fit(X_train, y_train)
        y_score = _positive_proba(clf, X_test)
        ap = float(average_precision_score(y_test, y_score))
        if best is None or ap > best:
            best = ap
            best_name = kwargs.get("strategy") if kwargs.get("strategy") != "constant" else f"constant_{kwargs.get('constant')}"
    return best, best_name


def _weighted_mean_by_class_size(values: Dict[str, Optional[float]], class_sizes: Dict[str, int]) -> Optional[float]:
    num = 0.0
    den = 0.0
    for label, val in values.items():
        if val is None:
            continue
        w = float(class_sizes.get(label, 0))
        if w <= 0:
            continue
        num += float(val) * w
        den += w
    if den <= 0:
        return None
    return float(num / den)


def _build_test_acceptor_targets(
    test_dataset: Dict[str, Any], label_type: str, selected_labels: Sequence[str]
) -> Dict[str, np.ndarray]:
    if label_type == "class":
        prefix = "acceptor_class"
    elif label_type == "superclass":
        prefix = "acceptor_superclass"
    elif label_type == "pathway":
        prefix = "acceptor_pathway"
    else:
        return {}
    names = test_dataset["label_names"]
    matrix = np.asarray(test_dataset["label_matrix"])
    out: Dict[str, np.ndarray] = {}
    for label in selected_labels:
        idx = _resolve_label_index(names, prefix, str(label))
        if idx is None:
            continue
        out[str(label)] = matrix[:, idx].astype(np.int64, copy=False)
    return out


def compute_dummy_baseline_from_metrics_payload(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    paths = payload.get("paths") or {}
    config = payload.get("config") or {}
    split = payload.get("split") or {}

    func_cache = str(paths.get("func_logit_cache") or "")
    if not func_cache:
        return []
    cache_data = _load_cache(func_cache)
    base_dataset = _build_base_dataset(cache_data)
    total_n = int(len(base_dataset["fasta_ids"]))

    train_indices = list(split.get("train_indices") or cache_data.get("train_indices") or list(range(total_n)))
    test_indices_raw = split.get("test_indices")
    if test_indices_raw is None:
        test_indices_raw = cache_data.get("test_indices")
    if test_indices_raw is None:
        train_set = set(int(i) for i in train_indices)
        test_indices = [i for i in range(total_n) if i not in train_set]
    else:
        test_indices = [int(i) for i in test_indices_raw]

    train_dataset = _subset_dataset(base_dataset, train_indices)
    test_dataset = _subset_dataset(base_dataset, test_indices) if test_indices else None
    # Baseline used by battery train/test figure: full train (max_identity_100) and held-out test set.
    threshold_map: Dict[str, Dict[str, Any]] = {
        "max_identity_100": {"indices": list(range(len(train_dataset["fasta_ids"]))), "identity": None}
    }

    rows: List[Dict[str, Any]] = []
    donor_targets_train = _build_donor_targets(train_dataset)
    donor_sizes = {k: int(np.asarray(v).sum()) for k, v in donor_targets_train.items()}
    donor_targets_test = _build_donor_targets(test_dataset) if test_dataset is not None else {}

    task_specs: List[Tuple[str, Dict[str, np.ndarray], Dict[str, int], Dict[str, np.ndarray]]] = [
        ("donor", donor_targets_train, donor_sizes, donor_targets_test),
    ]
    min_size = int(config.get("min_acceptor_class_size") or 5)
    for level in _parse_acceptor_label_types(config.get("acceptor_label_types")):
        train_targets, class_sizes = _build_acceptor_targets(train_dataset, label_type=level, min_size=min_size)
        if not train_targets:
            continue
        test_targets = (
            _build_test_acceptor_targets(test_dataset, label_type=level, selected_labels=list(train_targets.keys()))
            if test_dataset is not None
            else {}
        )
        task_specs.append((f"acceptor_{level}", train_targets, class_sizes, test_targets))

    for task_name, train_targets, class_sizes, test_targets in task_specs:
        for threshold_label, threshold_info in threshold_map.items():
            candidate_indices = list(threshold_info.get("indices") or [])
            label_ap: Dict[str, Optional[float]] = {}
            label_strategy: Dict[str, str] = {}
            for label, y_vec in train_targets.items():
                ap, strat = _best_dummy_aupr_loocv(np.asarray(y_vec, dtype=int), candidate_indices)
                label_ap[label] = ap
                if strat is not None:
                    label_strategy[label] = strat
            ap_train = _weighted_mean_by_class_size(label_ap, class_sizes)
            best_strategy = None
            if label_strategy and class_sizes:
                # majority-by-weight strategy summary for this task/split/threshold
                strat_weight: Dict[str, float] = {}
                for label, strat in label_strategy.items():
                    strat_weight[strat] = strat_weight.get(strat, 0.0) + float(class_sizes.get(label, 0))
                if strat_weight:
                    best_strategy = max(strat_weight.items(), key=lambda kv: kv[1])[0]
            rows.append(
                {
                    "task": task_name,
                    "split": "train",
                    "threshold": threshold_label,
                    "dummy_best_aupr": ap_train,
                    "best_dummy_strategy": best_strategy,
                }
            )

        if test_dataset is not None and test_targets:
            label_ap_test: Dict[str, Optional[float]] = {}
            label_strategy_test: Dict[str, str] = {}
            for label, y_train in train_targets.items():
                y_test = test_targets.get(label)
                if y_test is None:
                    continue
                ap, strat = _best_dummy_aupr_test(np.asarray(y_train, dtype=int), np.asarray(y_test, dtype=int))
                label_ap_test[label] = ap
                if strat is not None:
                    label_strategy_test[label] = strat
            ap_test = _weighted_mean_by_class_size(label_ap_test, class_sizes)
            best_strategy_test = None
            if label_strategy_test and class_sizes:
                strat_weight: Dict[str, float] = {}
                for label, strat in label_strategy_test.items():
                    strat_weight[strat] = strat_weight.get(strat, 0.0) + float(class_sizes.get(label, 0))
                if strat_weight:
                    best_strategy_test = max(strat_weight.items(), key=lambda kv: kv[1])[0]
            rows.append(
                {
                    "task": task_name,
                    "split": "test",
                    "threshold": "test_set",
                    "dummy_best_aupr": ap_test,
                    "best_dummy_strategy": best_strategy_test,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute deterministic dummy AUPR baselines for a v12 metrics file.")
    parser.add_argument("--metrics_json", required=True)
    parser.add_argument("--output_tsv", required=False, default=None)
    args = parser.parse_args()

    with open(args.metrics_json, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = compute_dummy_baseline_from_metrics_payload(payload)
    df = pd.DataFrame(rows).sort_values(["task", "split", "threshold"]).reset_index(drop=True)
    out = args.output_tsv or str(Path(args.metrics_json).with_name("dummy_baseline_aupr.tsv"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)
    print(f"[INFO] Wrote dummy baseline TSV -> {out}")


if __name__ == "__main__":
    main()
