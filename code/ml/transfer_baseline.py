#!/usr/bin/env python3
"""
transfer_baseline.py

MMseqs2 sequence-similarity label transfer, evaluated under both regimes
(revision plan 3.2).

This is the homology baseline the reviewers asked for, and it is also the
technique FuncPred-OG is an instance of. Naming order matters: the operation is
"transfer the annotations of the best MMseqs2 hit", characterized generically
here; FuncPred-OG is the orthogroup-bounded special case of it.

Two regimes, one script:

``regime 1``  every other enzyme is an available donor (leave-one-enzyme-out).
              The ortholog conjecture holds -- a close relative is usually
              present -- and this is where transfer should look good.
``regime 2``  donors in the query's own group are withheld, where a group is an
              orthogroup or the cluster-or-orthogroup union at a stated identity
              threshold under the grouping alignment coverage rule.

The point of running both is that **the two arms fail differently in regime 2**.
FuncPred-OG abstains: with its own orthogroup withheld it returns nothing, for
every one of the 337 enzymes, by construction. Unbounded MMseqs2 transfer does
not abstain -- it finds a remoter hit and copies its labels anyway. The quantity
that matters is therefore not transfer's accuracy but its *precision when it
answers*: how often the confident cross-group answer is wrong. Coverage and
precision are reported separately for exactly this reason; a single accuracy
number would average the two failure modes into something meaningless.

Two scoring rules, from one identity matrix:

``best_hit``          copy the label vector of the single highest-identity
                      donor. Binary. This is the technique as practiced, and
                      the precision/recall/F1 here are the narrative numbers.
``nearest_positive``  per node, score the query by its highest identity to any
                      donor positive for that node. Graded, so it yields an
                      AP directly comparable to the classifier's -- the
                      nearest-neighbour baseline of R2/R3 #3.

Identity comes from ``similarity.pairwise_identity``. An explicit
``--alignment-coverage`` applies to the transfer search. The union regime
uses the persisted folds when supplied through ``--groups-run``.

Usage::

    python code/ml/transfer_baseline.py --min-seq-id 0.70
    python code/ml/transfer_baseline.py --task acceptor --out /tmp/tb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import similarity  # noqa: E402
from data import (  # noqa: E402
    Dataset,
    LabelSpace,
    apply_group_support_floor,
    load_dataset,
    load_orthogroup_map,
    sha256_file,
)
from metrics import node_metrics  # noqa: E402
from paired_bootstrap import load_groups  # noqa: E402
from provenance import write_json, write_rows_tsv  # noqa: E402
from splitters import build_groups  # noqa: E402

TASKS = ("donor", "acceptor")

DEFAULT_DB = REPO_ROOT / "data/database/BAHDv8.pfam.json"
DEFAULT_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_OG_DB = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_OUT = REPO_ROOT / "data/ml/eval/transfer_baseline"


# -- identity ------------------------------------------------------------


def identity_matrix(
    sequences: Dict[str, str],
    enzyme_ids: Sequence[str],
    *,
    coverage: Optional[float] = None,
) -> np.ndarray:
    """Dense all-vs-all identity, ``[i, j]`` = identity of query i to target j.

    Missing pairs stay at ``-1`` rather than 0 so "no alignment above the
    coverage floor" is distinguishable from "aligned at 0% identity". The
    diagonal is forced to ``-1``: an enzyme is never its own donor.

    ``max_seqs`` is raised to cover the whole set. At the pinned default of 1000
    it already does for n=337, but an exhaustive matrix that silently truncates
    would look exactly like pairs falling below the coverage floor.
    """
    n = len(enzyme_ids)
    index = {eid: i for i, eid in enumerate(enzyme_ids)}
    pairs = similarity.pairwise_identity(
        sequences, sequences, max_seqs=max(n + 1, similarity.PID_PARAMS["max_seqs"]),
        coverage=coverage,
    )
    matrix = np.full((n, n), -1.0, dtype=float)
    for (query, target), value in pairs.items():
        qi, ti = index.get(query), index.get(target)
        if qi is None or ti is None:
            continue
        if value > matrix[qi, ti]:
            matrix[qi, ti] = value
    np.fill_diagonal(matrix, -1.0)
    return matrix


# -- transfer ------------------------------------------------------------


def donor_mask(groups: np.ndarray) -> np.ndarray:
    """``[i, j]`` is True when enzyme j may serve as a donor for query i.

    This is the fold structure written as a mask: a donor is allowed exactly
    when it would have been in the training side of the leave-one-group-out
    fold that holds out i. Regime 1 is the same expression with singleton
    groups, so both regimes run through one code path and cannot drift apart.
    """
    groups = np.asarray(groups)
    return groups[:, None] != groups[None, :]


def best_hit_transfer(
    identity: np.ndarray, allowed: np.ndarray, Y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copy the label vector of each query's highest-identity allowed donor.

    Returns ``(covered, best_identity, Y_pred)``. Rows where ``covered`` is
    False abstained -- no allowed donor aligned -- and their ``Y_pred`` row is
    zero and must not be scored as a negative prediction. Abstention is a
    separate outcome from a wrong answer and is reported as coverage.
    """
    n = identity.shape[0]
    usable = np.where(allowed, identity, -1.0)
    best = usable.argmax(axis=1)
    best_identity = usable[np.arange(n), best]
    covered = best_identity >= 0.0
    Y_pred = np.zeros_like(Y)
    Y_pred[covered] = Y[best[covered]]
    return covered, np.where(covered, best_identity, np.nan), Y_pred


def nearest_positive_scores(
    identity: np.ndarray, allowed: np.ndarray, Y: np.ndarray
) -> np.ndarray:
    """Per node, the highest identity to any allowed donor positive for it.

    The graded companion to :func:`best_hit_transfer`, and the arm that is
    directly comparable to a classifier's AP. A node with no allowed positive
    donor scores 0 -- correctly, since the evidence for it is absent rather
    than merely weak.
    """
    # Disallowed donors and unaligned pairs both collapse to 0, which is safe
    # under a max: they can never become the reason a node scores high.
    usable = np.clip(np.where(allowed, identity, 0.0), 0.0, None)
    scores = np.zeros((identity.shape[0], Y.shape[1]), dtype=float)
    for j in range(Y.shape[1]):
        positives = np.flatnonzero(Y[:, j])
        if positives.size:
            scores[:, j] = usable[:, positives].max(axis=1)
    return scores


def set_prf(Y_true: np.ndarray, Y_pred: np.ndarray) -> Dict[str, Any]:
    """Micro precision/recall/F1 over the pooled (enzyme, node) transfers.

    Micro rather than macro because the question is "of the labels this method
    asserted, what fraction were right" -- a per-assertion quantity. The macro
    view is in the per-node table.
    """
    tp = int(np.sum((Y_pred == 1) & (Y_true == 1)))
    fp = int(np.sum((Y_pred == 1) & (Y_true == 0)))
    fn = int(np.sum((Y_pred == 0) & (Y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall
        else (0.0 if precision is not None and recall is not None else None)
    )
    exact = float(np.mean(np.all(Y_pred == Y_true, axis=1))) if Y_true.shape[0] else None
    any_correct = (
        float(np.mean(np.any((Y_pred == 1) & (Y_true == 1), axis=1)))
        if Y_true.shape[0]
        else None
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "labels_asserted": tp + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_set_match": exact,
        "any_label_correct": any_correct,
    }


# -- evaluation ----------------------------------------------------------


def evaluate_regime(
    name: str,
    groups: np.ndarray,
    identity: np.ndarray,
    dataset: Dataset,
    task: str,
    *,
    space: Optional[LabelSpace] = None,
) -> Dict[str, Any]:
    """One regime, one task: coverage, transfer precision, and NN AP."""
    space = space or dataset.task(task)
    Y = space.Y.astype(int)
    allowed = donor_mask(groups)

    covered, best_identity, Y_pred = best_hit_transfer(identity, allowed, Y)
    n = Y.shape[0]
    n_covered = int(covered.sum())

    # Precision is quoted over the covered rows only. Including abstentions
    # would credit the method for the answers it did not give, which is the
    # comparison FuncPred-OG would lose for the wrong reason.
    prf = set_prf(Y[covered], Y_pred[covered])

    scores = nearest_positive_scores(identity, allowed, Y)
    per_node: Dict[str, Dict[str, Any]] = {}
    for j, node in enumerate(space.node_names):
        per_node[node] = node_metrics(Y[:, j], scores[:, j])

    aupr = [m["aupr"] for m in per_node.values() if m["aupr"] is not None]
    prevalence = [
        m["prevalence"] for m in per_node.values() if m["aupr"] is not None
    ]

    identities = best_identity[covered]
    return {
        "regime": name,
        "task": task,
        "n_enzymes": n,
        "n_groups": int(len(np.unique(groups))),
        "coverage": {
            "n_covered": n_covered,
            "n_abstained": n - n_covered,
            "fraction": round(n_covered / n, 4) if n else 0.0,
        },
        "best_hit_identity": (
            {
                "min": round(float(identities.min()), 4),
                "p25": round(float(np.percentile(identities, 25)), 4),
                "median": round(float(np.median(identities)), 4),
                "p75": round(float(np.percentile(identities, 75)), 4),
                "max": round(float(identities.max()), 4),
                "fraction_ge_70": round(float(np.mean(identities >= 0.70)), 4),
            }
            if n_covered
            else None
        ),
        "best_hit_transfer": prf,
        "nearest_positive": {
            "n_nodes": len(aupr),
            "macro_aupr": float(np.mean(aupr)) if aupr else None,
            "macro_aupr_baseline": float(np.mean(prevalence)) if prevalence else None,
        },
        "per_node": per_node,
    }


def per_enzyme_rows(
    name: str,
    groups: np.ndarray,
    identity: np.ndarray,
    dataset: Dataset,
    task: str,
    *,
    space: Optional[LabelSpace] = None,
) -> List[Dict[str, Any]]:
    """One row per enzyme: who its donor was and whether the transfer held.

    Written because the aggregate is not auditable on its own -- a reviewer
    asking "which enzymes does this get wrong, and at what identity" needs the
    rows, and the cluster bootstrap needs the group column.
    """
    space = space or dataset.task(task)
    Y = space.Y.astype(int)
    allowed = donor_mask(groups)
    usable = np.where(allowed, identity, -1.0)
    best = usable.argmax(axis=1)
    covered, best_identity, Y_pred = best_hit_transfer(identity, allowed, Y)

    rows: List[Dict[str, Any]] = []
    for i, eid in enumerate(dataset.enzyme_ids):
        truth = set(np.flatnonzero(Y[i]).tolist())
        pred = set(np.flatnonzero(Y_pred[i]).tolist()) if covered[i] else set()
        rows.append(
            {
                "regime": name,
                "task": task,
                "enzyme_id": eid,
                "group": str(groups[i]),
                "orthogroup": (dataset.orthogroups[i] if dataset.orthogroups else None),
                "covered": int(covered[i]),
                "donor_id": dataset.enzyme_ids[best[i]] if covered[i] else None,
                "donor_identity": (
                    round(float(best_identity[i]), 4) if covered[i] else None
                ),
                "n_true_labels": len(truth),
                "n_transferred": len(pred),
                "n_correct": len(truth & pred),
                "exact_match": int(covered[i] and truth == pred),
            }
        )
    return rows


def write_regime_predictions(
    name: str,
    groups: np.ndarray,
    identity: np.ndarray,
    dataset: Dataset,
    task: str,
    path: Path,
    *,
    space: Optional[LabelSpace] = None,
) -> Path:
    """Persist the nearest-positive score matrix for one regime and task.

    :func:`evaluate_regime` reduces these scores to per-node AP and throws the
    matrix away, which is enough to quote a number and not enough to compare
    against anything. A paired bootstrap resamples enzymes and recomputes both
    methods' macro AP on each resample, so it needs the per-enzyme scores of
    *both* arms; the classifier's have always been written (``predictions_
    <task>.npz``) and the baseline's were the missing half.

    The key layout deliberately matches ``run.py``'s dump -- ``enzyme_ids``,
    ``node_names``, ``y_true``, ``y_score`` -- so one loader reads either arm and
    the pairing is a node-name join rather than a positional assumption. Both
    writers apply the same pre-fit group-support rule, so regenerated artifacts
    have the same declared node set; the paired comparison refuses old or
    otherwise mismatched schemas. ``groups`` rides along because under regime 2
    the resampling unit is the group, not the enzyme, and reconstructing it from
    the regime name would mean re-deriving the clustering.

    No calibration arm here, unlike the classifier: a score is a sequence
    identity, monotone in evidence but not a probability of anything, and Platt
    scaling it would invent a quantity the method does not produce.
    """
    space = space or dataset.task(task)
    Y = space.Y.astype(int)
    allowed = donor_mask(groups)
    covered, _, _ = best_hit_transfer(identity, allowed, Y)
    scores = nearest_positive_scores(identity, allowed, Y)
    np.savez_compressed(
        path,
        enzyme_ids=np.asarray(dataset.enzyme_ids, dtype=object),
        node_names=np.asarray(space.node_names, dtype=object),
        y_true=Y,
        y_score=scores,
        covered=covered,
        groups=np.asarray([str(g) for g in groups], dtype=object),
        regime=np.asarray(name, dtype=object),
    )
    return path


def build_regimes(
    dataset: Dataset, min_seq_id: float, workdir: Optional[Path],
    *, groups_run: Optional[Path] = None,
) -> List[Tuple[str, np.ndarray]]:
    """The regimes to evaluate, as ``(name, group vector)``.

    Three, not two: the orthogroup-only grouping is carried alongside the union
    because it is the exact fold structure FuncPred-OG abstains on, and the gap
    between it and the union is what the added identity constraint costs.
    """
    ids = dataset.enzyme_ids
    ogs = dataset.orthogroups
    if groups_run is None:
        clustering = similarity.cluster_connected_components(
            dataset.sequences, min_seq_id, workdir=workdir, max_component_fraction=None
        )
        union_groups = build_groups(
            "cluster+orthogroup", ids, cluster_of=clustering.cluster_of, orthogroups=ogs
        )
    else:
        union_groups = load_groups(groups_run, ids)
    return [
        ("regime1_leave_one_enzyme_out", build_groups("singleton", ids)),
        ("regime2_orthogroup", build_groups("orthogroup", ids, orthogroups=ogs)),
        (f"regime2_union_{min_seq_id:g}", union_groups),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="MMseqs2 label transfer under both evaluation regimes."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--fasta", default=str(DEFAULT_FASTA))
    parser.add_argument("--og-db", default=str(DEFAULT_OG_DB))
    parser.add_argument("--min-seq-id", type=float, default=0.70)
    parser.add_argument(
        "--alignment-coverage", type=float, default=None,
        help="MMseqs2 alignment coverage floor for the transfer search (0 disables it).",
    )
    parser.add_argument(
        "--groups-run", type=Path, help="Run directory containing the persisted union groups.tsv.",
    )
    parser.add_argument("--min-positive-groups", type=int, default=2)
    parser.add_argument("--min-negative-groups", type=int, default=2)
    parser.add_argument("--holdout", default="include")
    parser.add_argument("--task", choices=TASKS, default=None)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output path stem")
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args(argv)
    if args.alignment_coverage is not None and not 0 <= args.alignment_coverage <= 1:
        parser.error("--alignment-coverage must be between 0 and 1")

    dataset = load_dataset(
        args.db,
        args.fasta,
        apply_floor=False,
        holdout=args.holdout,
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    print(f"{dataset.n} enzymes, holdout={dataset.holdout_mode}")

    workdir = Path(args.workdir) if args.workdir else None
    identity = identity_matrix(
        dataset.sequences, dataset.enzyme_ids, coverage=args.alignment_coverage
    )
    aligned = float(np.mean(identity.max(axis=1) >= 0.0))
    print(
        f"identity matrix: {int((identity >= 0).sum())} aligned pairs, "
        f"{aligned:.1%} of enzymes have at least one aligned partner"
    )

    regimes = build_regimes(dataset, args.min_seq_id, workdir, groups_run=args.groups_run)
    tasks = (args.task,) if args.task else TASKS

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    written: List[Path] = []
    eligibility: Dict[str, Any] = {}
    for task in tasks:
        for name, groups in regimes:
            space, report = apply_group_support_floor(
                dataset.task(task),
                groups,
                min_positive_groups=args.min_positive_groups,
                min_negative_groups=args.min_negative_groups,
            )
            eligibility[f"{task}:{name}"] = report.summary()
            results.append(
                evaluate_regime(name, groups, identity, dataset, task, space=space)
            )
            rows.extend(
                per_enzyme_rows(name, groups, identity, dataset, task, space=space)
            )
            written.append(
                write_regime_predictions(
                    name,
                    groups,
                    identity,
                    dataset,
                    task,
                    out.with_name(f"{out.name}_predictions_{task}_{name}.npz"),
                    space=space,
                )
            )

    search_provenance = similarity.provenance()
    if args.alignment_coverage is not None:
        search_provenance["pid_params"]["coverage"] = args.alignment_coverage
    groups_file = args.groups_run / "groups.tsv" if args.groups_run else None
    payload = {
        "min_seq_id": args.min_seq_id,
        "dataset": dataset.provenance(),
        "identity_params": search_provenance,
        "union_grouping": {
            "pid_params": dict(similarity.PID_PARAMS),
            "groups_file": str(groups_file) if groups_file else None,
            "groups_file_sha256": sha256_file(groups_file) if groups_file else None,
        },
        "label_eligibility": eligibility,
        "results": results,
    }
    write_json(payload, out.with_name(out.name + ".json"))
    write_rows_tsv(rows, out.with_name(out.name + "_per_enzyme.tsv"))

    print(
        f"\n{'task':>9s} {'regime':>28s} {'groups':>7s} {'cover':>7s} "
        f"{'medPID':>7s} {'prec':>7s} {'recall':>7s} {'F1':>7s} {'exact':>7s} "
        f"{'NN AP':>7s} {'base':>7s}"
    )
    for r in results:
        pid = r["best_hit_identity"]
        prf = r["best_hit_transfer"]
        nn = r["nearest_positive"]
        print(
            f"{r['task']:>9s} {r['regime']:>28s} {r['n_groups']:>7d} "
            f"{r['coverage']['fraction']:>7.3f} "
            f"{(pid['median'] if pid else float('nan')):>7.3f} "
            f"{_fmt(prf['precision']):>7s} {_fmt(prf['recall']):>7s} "
            f"{_fmt(prf['f1']):>7s} {_fmt(prf['exact_set_match']):>7s} "
            f"{_fmt(nn['macro_aupr']):>7s} {_fmt(nn['macro_aupr_baseline']):>7s}"
        )
    print(f"\nwrote {out.with_name(out.name + '.json')}")
    for path in written:
        print(f"wrote {path}")
    return 0


def _fmt(value: Any) -> str:
    return "--" if value is None else f"{float(value):.3f}"


__all__ = [
    "best_hit_transfer",
    "donor_mask",
    "evaluate_regime",
    "identity_matrix",
    "nearest_positive_scores",
    "set_prf",
    "write_regime_predictions",
]


if __name__ == "__main__":
    sys.exit(main())
