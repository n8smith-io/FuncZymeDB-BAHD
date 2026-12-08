#!/usr/bin/env python3
"""Group construction and materialised cross-validation folds.

Every model, every baseline and every calibration step runs on the *same* folds.
A baseline evaluated on different folds proves nothing, so folds are built once,
written to disk, hashed, and passed around as an explicit list of index pairs.

Two design choices are deliberate:

- **Materialised folds** (spec S4). Meta-estimators do not reliably forward
  ``groups`` to an inner splitter, and the failure is silent -- you get a
  group-blind inner loop inside a group-aware outer one. A concrete list of
  ``(train_idx, test_idx)`` pairs passed as ``cv=`` works in every sklearn
  version and can be audited after the fact.
- **Fold integrity is checked, not assumed** (spec H3b). Every emitted fold set
  is verified to have zero group overlap between train and test before it is
  used.

The hand-rolled index-masking LOOCV of the previous stack is gone, along with
the CD-HIT singleton scheme it evaluated on (see similarity.py).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

Fold = Tuple[np.ndarray, np.ndarray]


class FoldIntegrityError(RuntimeError):
    """Raised when a fold shares a group between train and test."""


@dataclass
class FoldSet:
    """Materialised folds plus everything needed to reproduce and audit them."""

    folds: List[Fold]
    groups: np.ndarray
    scheme: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.folds)

    def __iter__(self):
        return iter(self.folds)

    @property
    def n_groups(self) -> int:
        return int(len(np.unique(self.groups)))

    def hash(self) -> str:
        """Stable digest of the fold assignment, recorded in the run manifest."""
        digest = hashlib.sha256()
        digest.update(self.scheme.encode("utf-8"))
        for train_idx, test_idx in self.folds:
            digest.update(b"|train|")
            digest.update(np.asarray(sorted(train_idx), dtype=np.int64).tobytes())
            digest.update(b"|test|")
            digest.update(np.asarray(sorted(test_idx), dtype=np.int64).tobytes())
        return digest.hexdigest()

    def summary(self) -> Dict[str, Any]:
        test_sizes = [int(len(test)) for _, test in self.folds]
        return {
            "scheme": self.scheme,
            "params": dict(self.params),
            "n_folds": len(self.folds),
            "n_groups": self.n_groups,
            "test_size_min": min(test_sizes) if test_sizes else 0,
            "test_size_max": max(test_sizes) if test_sizes else 0,
            "test_size_mean": (
                round(float(np.mean(test_sizes)), 2) if test_sizes else 0.0
            ),
            "fold_hash": self.hash(),
        }

    def as_cv(self) -> List[Fold]:
        """The form sklearn meta-estimators take as ``cv=``."""
        return [(np.asarray(tr), np.asarray(te)) for tr, te in self.folds]

    def to_json(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "groups": [str(g) for g in self.groups],
            "folds": [
                {"train": [int(i) for i in tr], "test": [int(i) for i in te]}
                for tr, te in self.folds
            ],
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
        return path

    @classmethod
    def from_json(cls, path: Path | str) -> "FoldSet":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        folds = [
            (np.asarray(item["train"], dtype=int), np.asarray(item["test"], dtype=int))
            for item in payload["folds"]
        ]
        summary = payload["summary"]
        return cls(
            folds=folds,
            groups=np.asarray(payload["groups"]),
            scheme=summary["scheme"],
            params=summary.get("params", {}),
        )


# -- groups --------------------------------------------------------------


def groups_from_clusters(
    enzyme_ids: Sequence[str], cluster_of: Dict[str, str]
) -> np.ndarray:
    """Group vector from MMseqs2 connected-component cluster assignment."""
    missing = [eid for eid in enzyme_ids if eid not in cluster_of]
    if missing:
        raise ValueError(
            f"{len(missing)} enzyme(s) absent from the clustering, e.g. {missing[:5]}. "
            "Cluster the exact sequence set being evaluated."
        )
    return np.asarray([cluster_of[eid] for eid in enzyme_ids])


def groups_from_orthogroups(
    enzyme_ids: Sequence[str], orthogroups: Sequence[str]
) -> np.ndarray:
    """Group vector from orthogroup assignment, for leave-one-OG-out.

    Enzymes with no orthogroup become their own singleton group rather than one
    shared 'NA' group -- pooling unassigned enzymes would invent a group that
    does not exist and would hold out an arbitrary mixture together.
    """
    if len(enzyme_ids) != len(orthogroups):
        raise ValueError("enzyme_ids and orthogroups differ in length.")
    out: List[str] = []
    for eid, og in zip(enzyme_ids, orthogroups):
        out.append(f"OG::{og}" if og and og != "NA" else f"UNASSIGNED::{eid}")
    return np.asarray(out)


def groups_from_cluster_and_orthogroup(
    enzyme_ids: Sequence[str],
    cluster_of: Dict[str, str],
    orthogroups: Sequence[str],
) -> np.ndarray:
    """Union of the sequence-cluster and orthogroup partitions.

    Two enzymes share a group when they share a cluster **or** an orthogroup, so
    groups are the connected components of the graph joining each enzyme to both
    of its keys. This is the grouping the OG-unseen evaluation needs.

    Leave-one-OG-out alone is not quite sufficient: an orthogroup boundary is not
    a sequence-identity boundary, and on the v8 characterized set three 0.7
    clusters straddle two orthogroups, covering 17 enzymes. Holding out an
    orthogroup would leave a >=70%-identical sequence in training for those, and
    "no characterized ortholog" would not be true of the fold. Taking the union
    closes that at a cost of two folds (54 -> 52).

    The reverse leak cannot happen: merging only ever makes groups coarser, so
    every cluster and every orthogroup stays wholly within one group.
    """
    if len(enzyme_ids) != len(orthogroups):
        raise ValueError("enzyme_ids and orthogroups differ in length.")
    missing = [eid for eid in enzyme_ids if eid not in cluster_of]
    if missing:
        raise ValueError(
            f"{len(missing)} enzyme(s) absent from the clustering, e.g. {missing[:5]}."
        )

    parent: Dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a: str, b: str) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b

    # Unassigned enzymes get a private orthogroup key, matching
    # groups_from_orthogroups -- pooling them under one 'NA' would merge
    # unrelated enzymes into a single enormous group.
    for eid, og in zip(enzyme_ids, orthogroups):
        og_key = f"OG::{og}" if og and og != "NA" else f"UNASSIGNED::{eid}"
        union(f"CLUSTER::{cluster_of[eid]}", og_key)

    return np.asarray([find(f"CLUSTER::{cluster_of[eid]}") for eid in enzyme_ids])


def groups_singleton(enzyme_ids: Sequence[str]) -> np.ndarray:
    """One group per enzyme -- recovers plain leave-one-out.

    Retained only as a deliberately leaky reference point for the port-correctness
    check against the archived stack. Never a reported evaluation.
    """
    return np.asarray([str(eid) for eid in enzyme_ids])


def build_groups(
    mode: str,
    enzyme_ids: Sequence[str],
    *,
    cluster_of: Optional[Dict[str, str]] = None,
    orthogroups: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Construct row-aligned group IDs for the requested evaluation mode."""
    if mode == "cluster":
        if cluster_of is None:
            raise ValueError("mode='cluster' requires cluster_of.")
        return groups_from_clusters(enzyme_ids, cluster_of)
    if mode == "orthogroup":
        if orthogroups is None:
            raise ValueError("mode='orthogroup' requires orthogroups.")
        return groups_from_orthogroups(enzyme_ids, orthogroups)
    if mode == "cluster+orthogroup":
        if cluster_of is None or orthogroups is None:
            raise ValueError(
                "mode='cluster+orthogroup' requires both cluster_of and orthogroups."
            )
        return groups_from_cluster_and_orthogroup(enzyme_ids, cluster_of, orthogroups)
    if mode == "singleton":
        return groups_singleton(enzyme_ids)
    raise ValueError(
        f"Unknown grouping mode {mode!r}; expected 'cluster', 'orthogroup', "
        "'cluster+orthogroup' or 'singleton'."
    )


# -- folds ---------------------------------------------------------------


def check_fold_integrity(folds: Iterable[Fold], groups: np.ndarray) -> None:
    """Assert zero group overlap between train and test in every fold (H3b)."""
    groups = np.asarray(groups)
    for i, (train_idx, test_idx) in enumerate(folds):
        train_groups = set(groups[np.asarray(train_idx, dtype=int)].tolist())
        test_groups = set(groups[np.asarray(test_idx, dtype=int)].tolist())
        overlap = train_groups & test_groups
        if overlap:
            sample = sorted(str(g) for g in overlap)[:5]
            raise FoldIntegrityError(
                f"Fold {i} shares {len(overlap)} group(s) between train and test, "
                f"e.g. {sample}. The split is leaking homologs."
            )
        if test_idx.size == 0 or train_idx.size == 0:
            raise FoldIntegrityError(f"Fold {i} has an empty train or test side.")


def make_folds(
    scheme: str,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    y: Optional[np.ndarray] = None,
    random_state: int = 0,
) -> FoldSet:
    """Materialise folds for a grouping scheme.

    ``leave_one_group_out`` supplies the grouped outer evaluation;
    ``group_kfold`` is what runs inside GridSearchCV, where one fold per group
    would be prohibitively expensive.
    """
    groups = np.asarray(groups)
    n = groups.shape[0]
    X_dummy = np.zeros((n, 1))
    unique_groups = np.unique(groups)

    if scheme == "leave_one_group_out":
        splitter = LeaveOneGroupOut()
        folds = list(splitter.split(X_dummy, y, groups))
        params: Dict[str, Any] = {}
    elif scheme == "group_kfold":
        effective = min(n_splits, len(unique_groups))
        if effective < 2:
            raise ValueError(
                f"group_kfold needs at least 2 groups, found {len(unique_groups)}."
            )
        splitter = GroupKFold(n_splits=effective)
        folds = list(splitter.split(X_dummy, y, groups))
        params = {"n_splits": effective}
    elif scheme == "stratified_group_kfold":
        if y is None:
            raise ValueError("stratified_group_kfold requires y.")
        effective = min(n_splits, len(unique_groups))
        splitter = StratifiedGroupKFold(
            n_splits=effective, shuffle=True, random_state=random_state
        )
        folds = list(splitter.split(X_dummy, y, groups))
        params = {"n_splits": effective, "random_state": random_state}
    else:
        raise ValueError(f"Unknown fold scheme {scheme!r}.")

    fold_list = [
        (np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in folds
    ]
    check_fold_integrity(fold_list, groups)
    return FoldSet(folds=fold_list, groups=groups, scheme=scheme, params=params)


def inner_folds(
    train_idx: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    y: Optional[np.ndarray] = None,
) -> List[Fold]:
    """Group-aware inner folds for hyperparameter search, in *outer-train* space.

    Indices are positions within ``train_idx``, which is what GridSearchCV sees
    once the outer training block has been sliced out. Getting this wrong is the
    quiet way to leak, so it is a function rather than an inline expression.

    When ``y`` is supplied the split is *also* stratified on it. A plain
    GroupKFold is label-blind, and at 5-30 positives per node that is not a
    detail: it freely puts every positive of a rare node into one inner fold,
    leaving the other inner training blocks single-class and the whole
    (node, fold) cell unfittable. Measured on the 62 acceptor nodes over the 52
    LOUGO@70 folds, label-blind splitting broke 109 of 3224 cells across 22
    nodes; stratifying drops that to 30 cells across 15. The remainder are
    cells whose training block holds exactly one positive, where no split can
    put that positive in every inner training fold -- an arithmetic limit, not
    a splitter choice, which the caller handles by falling back to a declared
    operating point.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    train_groups = np.asarray(groups)[train_idx]
    unique = np.unique(train_groups)
    effective = min(n_splits, len(unique))
    if effective < 2:
        raise ValueError(
            f"Inner CV needs at least 2 groups in the outer training block, found "
            f"{len(unique)}. Consider a coarser grouping or fewer outer folds."
        )
    if y is None:
        splitter = GroupKFold(n_splits=effective)
        labels = None
    else:
        splitter = StratifiedGroupKFold(n_splits=effective)
        labels = np.asarray(y)[train_idx]
    folds = [
        (np.asarray(tr, dtype=int), np.asarray(te, dtype=int))
        for tr, te in splitter.split(
            np.zeros((train_idx.size, 1)), labels, train_groups
        )
    ]
    check_fold_integrity(folds, train_groups)
    return folds


__all__ = [
    "Fold",
    "FoldIntegrityError",
    "FoldSet",
    "build_groups",
    "check_fold_integrity",
    "groups_from_cluster_and_orthogroup",
    "groups_from_clusters",
    "groups_from_orthogroups",
    "groups_singleton",
    "inner_folds",
    "make_folds",
]
