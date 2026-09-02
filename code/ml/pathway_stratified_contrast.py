#!/usr/bin/env python3
"""Pathway breakout of the global-configuration LR versus similarity contrast.

"Break out by pathway" has two distinct readings and this script emits both,
kept in separate tables because they answer different questions.

Reading A - pathway as endpoint
    The seven pathway nodes are the label set.  `pathway_complementarity.py`
    already reports per-node average precision; this adds the frozen ranking
    endpoints (Precision@1/@3 and hit-rate@1/@3 restricted to the pathway
    node set) so score and ranking behaviour can be read on the same nodes.

Reading B - pathway as enzyme stratifier
    Enzymes are partitioned by their true pathway membership, and the donor,
    superclass, and class contrasts are recomputed inside each stratum.  This
    is what supports statements of the form "LR leads on donor for alkaloid
    enzymes but not for shikimate enzymes".  An enzyme with several true
    pathways contributes to each of its strata, so strata are overlapping and
    their counts do not sum to 337.

Both readings carry the same caveat: pathway strata are small and strongly
confounded with union-group membership, so a stratum difference is descriptive
localisation, not an independent significance claim.  Group counts and the
largest single-group share are reported alongside every stratum so that a
result driven by one clade is visible as such.

Outputs
-------
data/ml/eval/pathway_endpoint_ranking.tsv          (reading A)
data/ml/eval/pathway_stratified_contrast.tsv       (reading B)
data/ml/eval/pathway_stratified_adjudication.tsv   (reading B, head-to-head)
data/ml/eval/pathway_stratified_contrast.json      contract and provenance
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = REPO_ROOT / "data/ml/eval/bounded_global_lr/56f957c2c612"
EVAL_DIR = REPO_ROOT / "data/ml/eval"

BASELINES: Mapping[str, Tuple[str, str]] = {
    "mmseqs2": (
        "MMseqs2",
        "data/ml/eval/bounded_global_lr/56f957c2c612/mmseqs2_transfer_predictions_{task}_regime2_union_0.7.npz",
    ),
    "foldseek": (
        "Foldseek",
        "data/ml/eval/bounded_global_lr/56f957c2c612/foldseek_transfer_predictions_{task}_lddt.npz",
    ),
}

STRATIFIED_ENDPOINTS: Mapping[str, Tuple[str, str]] = {
    "donor": ("donor", "donor::"),
    "superclass": ("acceptor", "superclass::"),
    "class": ("acceptor", "class::"),
}

MIN_STRATUM_ROWS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--endpoint-only",
        action="store_true",
        help=(
            "regenerate only pathway_endpoint_ranking.tsv (reading A), without "
            "recomputing the unrelated pathway-as-stratifier contrasts"
        ),
    )
    return parser.parse_args()


def load(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {
        "enzyme_ids": np.asarray(data["enzyme_ids"], dtype=str),
        "node_names": np.asarray(data["node_names"], dtype=str),
        "y_true": np.asarray(data["y_true"], dtype=int),
        "y_score": np.asarray(data["y_score"], dtype=float),
    }


def read_groups(path: Path) -> Dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        return {
            row["enzyme_id"]: row["group"]
            for row in csv.DictReader(handle, delimiter="\t")
        }


def ordered_columns(node_names: np.ndarray, prefix: str) -> np.ndarray:
    """Columns for a resolution, ordered by node name for deterministic ties."""
    columns = np.flatnonzero(np.char.startswith(node_names, prefix))
    return columns[np.argsort(node_names[columns], kind="stable")]


def ranking_metrics(
    truth: np.ndarray, score: np.ndarray, k: int
) -> Dict[str, float]:
    """Precision/recall/hit-rate at k over rows carrying at least one label."""
    keep = truth.sum(axis=1) > 0
    if not keep.any() or k > truth.shape[1]:
        return {}
    truth = truth[keep]
    score = score[keep]
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    hits = np.take_along_axis(truth, order, axis=1)
    precision = hits.sum(axis=1) / k
    recall = hits.sum(axis=1) / truth.sum(axis=1)
    return {
        f"precision_at_{k}": float(precision.mean()),
        f"recall_at_{k}": float(recall.mean()),
        f"hit_rate_at_{k}": float((hits.sum(axis=1) > 0).mean()),
        "n_evaluated": int(keep.sum()),
    }


def macro_micro(
    truth: np.ndarray, score: np.ndarray
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    per_node = [
        average_precision_score(truth[:, j], score[:, j])
        for j in range(truth.shape[1])
        if 0 < truth[:, j].sum() < truth.shape[0]
    ]
    if per_node:
        out["macro_aupr"] = float(np.mean(per_node))
        out["n_nodes_macro"] = len(per_node)
    pooled = truth.ravel()
    if 0 < pooled.sum() < pooled.size:
        out["micro_aupr"] = float(average_precision_score(pooled, score.ravel()))
        out["micro_aupr_baseline"] = float(pooled.mean())
    return out


def paired_group_bootstrap(
    truth: np.ndarray,
    lr_score: np.ndarray,
    base_score: np.ndarray,
    groups: np.ndarray,
    metric: str,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, int]:
    """Percentile interval for the paired LR-minus-baseline difference."""
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(n_boot):
        picked = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index[g] for g in picked])
        t = truth[rows]
        if metric.startswith(("precision", "recall", "hit_rate")):
            k = int(metric.rsplit("_", 1)[1])
            a = ranking_metrics(t, lr_score[rows], k).get(metric)
            b = ranking_metrics(t, base_score[rows], k).get(metric)
        else:
            a = macro_micro(t, lr_score[rows]).get(metric)
            b = macro_micro(t, base_score[rows]).get(metric)
        if a is None or b is None:
            continue
        draws.append(a - b)
    if not draws:
        return float("nan"), float("nan"), 0
    values = np.asarray(draws, dtype=float)
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
        values.size,
    )


def concentration(groups: np.ndarray) -> Tuple[int, float]:
    unique, counts = np.unique(groups, return_counts=True)
    if not unique.size:
        return 0, float("nan")
    return int(unique.size), float(counts.max() / counts.sum())


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    if not rows:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
            restval="",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def reading_a(
    lr: Mapping[str, np.ndarray],
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Pathway as endpoint: ranking metrics over the seven pathway nodes."""
    columns = ordered_columns(lr["node_names"], "pathway::")
    truth = lr["y_true"][:, columns]
    rows: List[Dict[str, Any]] = []
    for key, (label, template) in BASELINES.items():
        base = load(REPO_ROOT / template.format(task="acceptor"))
        lr_score = lr["y_score"][:, columns]
        base_score = base["y_score"][:, columns]
        keep = truth.sum(axis=1) > 0
        for metric in ("precision_at_1", "precision_at_3", "hit_rate_at_1", "hit_rate_at_3"):
            k = int(metric.rsplit("_", 1)[1])
            a = ranking_metrics(truth, lr_score, k).get(metric)
            b = ranking_metrics(truth, base_score, k).get(metric)
            if a is None or b is None:
                continue
            lower, upper, used = paired_group_bootstrap(
                truth, lr_score, base_score, groups, metric, n_boot, seed
            )
            rows.append(
                {
                    "reading": "pathway_as_endpoint",
                    "baseline_key": key,
                    "baseline": label,
                    "metric": metric,
                    "n_nodes": int(columns.size),
                    "n_evaluated": int(keep.sum()),
                    "lr": a,
                    "baseline_value": b,
                    "difference": a - b,
                    "difference_lower": lower,
                    "difference_upper": upper,
                    "n_boot_used": used,
                    "separates": (
                        "lr" if lower > 0 else "baseline" if upper < 0 else "none"
                    ),
                }
            )
    return rows


def reading_b(
    groups_map: Mapping[str, str],
    n_boot: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pathway as enzyme stratifier: contrast and head-to-head inside strata."""
    acceptor = load(ARTIFACT / "predictions_acceptor.npz")
    pathway_columns = ordered_columns(acceptor["node_names"], "pathway::")
    pathway_names = acceptor["node_names"][pathway_columns]
    enzyme_ids = acceptor["enzyme_ids"]
    groups = np.asarray([groups_map[e] for e in enzyme_ids], dtype=str)

    contrast_rows: List[Dict[str, Any]] = []
    adjudication_rows: List[Dict[str, Any]] = []

    for offset, column in enumerate(pathway_columns):
        stratum = acceptor["y_true"][:, column] == 1
        pathway = str(pathway_names[offset]).split("::", 1)[1]
        if int(stratum.sum()) < MIN_STRATUM_ROWS:
            continue
        rows_idx = np.flatnonzero(stratum)
        n_groups, largest = concentration(groups[rows_idx])

        for endpoint, (task, prefix) in STRATIFIED_ENDPOINTS.items():
            lr = load(ARTIFACT / f"predictions_{task}.npz")
            columns = ordered_columns(lr["node_names"], prefix)
            truth = lr["y_true"][np.ix_(rows_idx, columns)]
            if truth.sum() == 0:
                continue
            lr_score = lr["y_score"][np.ix_(rows_idx, columns)]

            for key, (label, template) in BASELINES.items():
                base = load(REPO_ROOT / template.format(task=task))
                base_score = base["y_score"][np.ix_(rows_idx, columns)]

                metrics = ["macro_aupr", "micro_aupr", "precision_at_1", "hit_rate_at_3"]
                for metric in metrics:
                    if metric.startswith(("precision", "recall", "hit_rate")):
                        k = int(metric.rsplit("_", 1)[1])
                        a = ranking_metrics(truth, lr_score, k).get(metric)
                        b = ranking_metrics(truth, base_score, k).get(metric)
                    else:
                        a = macro_micro(truth, lr_score).get(metric)
                        b = macro_micro(truth, base_score).get(metric)
                    if a is None or b is None:
                        continue
                    lower, upper, used = paired_group_bootstrap(
                        truth, lr_score, base_score, groups[rows_idx],
                        metric, n_boot, seed,
                    )
                    contrast_rows.append(
                        {
                            "reading": "pathway_as_stratifier",
                            "pathway": pathway,
                            "endpoint": endpoint,
                            "baseline_key": key,
                            "baseline": label,
                            "metric": metric,
                            "n_rows": int(rows_idx.size),
                            "n_union_groups": n_groups,
                            "largest_group_share": largest,
                            "lr": a,
                            "baseline_value": b,
                            "difference": a - b,
                            "difference_lower": lower,
                            "difference_upper": upper,
                            "n_boot_used": used,
                            "separates": (
                                "lr" if lower > 0
                                else "baseline" if upper < 0
                                else "none"
                            ),
                        }
                    )

                # Head-to-head inside the stratum.
                evaluable = truth.sum(axis=1) > 0
                lr_top = np.argmax(lr_score, axis=1)
                base_top = np.argmax(base_score, axis=1)
                disagree = evaluable & (lr_top != base_top)
                sub = np.flatnonzero(disagree)
                lr_correct = truth[sub, lr_top[sub]] == 1
                base_correct = truth[sub, base_top[sub]] == 1
                lr_only = lr_correct & ~base_correct
                base_only = base_correct & ~lr_correct
                decisive = lr_only | base_only
                n_decisive = int(decisive.sum())
                dec_groups, dec_largest = concentration(
                    groups[rows_idx][sub][decisive]
                )
                adjudication_rows.append(
                    {
                        "pathway": pathway,
                        "endpoint": endpoint,
                        "baseline_key": key,
                        "baseline": label,
                        "n_rows": int(rows_idx.size),
                        "n_evaluable": int(evaluable.sum()),
                        "n_disagree": int(disagree.sum()),
                        "n_lr_only": int(lr_only.sum()),
                        "n_baseline_only": int(base_only.sum()),
                        "n_decisive": n_decisive,
                        "lr_win_fraction": (
                            float(lr_only.sum()) / n_decisive
                            if n_decisive
                            else float("nan")
                        ),
                        "n_decisive_union_groups": dec_groups,
                        "largest_group_share_of_decisive": dec_largest,
                    }
                )
    return contrast_rows, adjudication_rows


def main() -> int:
    args = parse_args()
    groups_map = read_groups(ARTIFACT / "groups.tsv")
    acceptor = load(ARTIFACT / "predictions_acceptor.npz")
    groups = np.asarray(
        [groups_map[e] for e in acceptor["enzyme_ids"]], dtype=str
    )

    rows_a = reading_a(acceptor, groups, args.n_boot, args.seed)
    write_tsv(EVAL_DIR / "pathway_endpoint_ranking.tsv", rows_a)
    if args.endpoint_only:
        print(f"wrote {EVAL_DIR / 'pathway_endpoint_ranking.tsv'}")
        return 0

    rows_b, adjudication = reading_b(groups_map, args.n_boot, args.seed)

    write_tsv(EVAL_DIR / "pathway_stratified_contrast.tsv", rows_b)
    write_tsv(EVAL_DIR / "pathway_stratified_adjudication.tsv", adjudication)

    contract = {
        "analysis": "pathway breakout of the LR-versus-similarity contrast",
        "reference_arm": "global-configuration group-aware LR (56f957c2c612)",
        "regime": "LOUGO@70 out-of-fold direct scores",
        "reading_a": "pathway nodes as the label set; ranking metrics added",
        "reading_b": (
            "enzymes partitioned by true pathway; donor/superclass/class "
            "contrast recomputed inside each stratum"
        ),
        "strata_overlap": (
            "multi-pathway enzymes contribute to each stratum, so stratum "
            "counts do not sum to the 337 evaluation rows"
        ),
        "min_stratum_rows": MIN_STRATUM_ROWS,
        "resampling_unit": "LOUGO@70 union group",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "inferential_scope": (
            "descriptive localisation; strata are small and confounded with "
            "union-group membership, and no multiplicity adjustment is applied "
            "across strata, endpoints, baselines, or metrics"
        ),
    }
    path = EVAL_DIR / "pathway_stratified_contrast.json"
    path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {EVAL_DIR / 'pathway_endpoint_ranking.tsv'}")
    print(f"wrote {EVAL_DIR / 'pathway_stratified_contrast.tsv'}")
    print(f"wrote {EVAL_DIR / 'pathway_stratified_adjudication.tsv'}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
