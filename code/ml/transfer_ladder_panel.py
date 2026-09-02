#!/usr/bin/env python3
"""Similarity-transfer performance across donor-eligibility regimes, with CIs.

This is the pre-learned-model panel: what sequence and structure similarity
transfer achieve on their own, read across five donor-eligibility regimes and
three similarity modalities, before any representation-conditioned classifier is
introduced.

Two things make the rows comparable, and both are deliberate departures from
``transfer_baseline.py``'s standalone ladder:

1. **One evaluation contract.** Every row scores the same enzymes on the same
   label nodes, taken from the LOUGO@70 eligibility floor. The standalone ladder
   re-derives eligibility per regime, so its coarser rungs keep nodes the finer
   ones drop (73/63/62 acceptor nodes) and its rows are not node-matched. Here
   the node set is fixed once at the strictest regime's floor, so a difference
   between rows is a difference in donor eligibility and nothing else.

2. **One resampling unit.** Intervals come from a group bootstrap over the
   persisted LOUGO@70 union groups -- the same unit, and the same
   ``group_bootstrap_metrics`` implementation, that the learned-model
   comparisons use. The unit does not track the regime being evaluated. That is
   the point: a unit that changed with the row would make the intervals
   incommensurable, which is exactly what blocks reporting intervals on the
   standalone ladder.

The regimes are donor-eligibility masks over one similarity matrix. Four of them
*withhold* progressively more; ``same_og_only`` inverts the relation and keeps
only the query's orthogroup, which is the OG-bounded transfer operation
(FuncPred-OG) evaluated where same-OG donors can exist.

Coverage is a first-class outcome, not an error. A regime with no eligible donor
for a row abstains there: that row keeps a zero score vector for the end-to-end
reading and is recorded in the coverage column. ``--condition-on-coverage``
switches to the among-calls reading. Both are reported for the OG-bounded row,
because reading either alone misrepresents it.

Example:
python code/ml/transfer_ladder_panel.py \
--groups data/ml/results/3c69acd2cc96/groups.tsv \
--foldseek data/structure/characterized_foldseek.npz \
--out data/ml/eval/transfer_ladder_panel
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import similarity  # noqa: E402
from data import apply_group_support_floor, load_dataset, load_orthogroup_map  # noqa: E402
from metrics import group_bootstrap_metrics  # noqa: E402
from provenance import write_json, write_rows_tsv  # noqa: E402
from transfer_baseline import identity_matrix, nearest_positive_scores  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_OG_DB = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_FOLDSEEK = REPO_ROOT / "data/structure/characterized_foldseek.npz"

LEVELS = ("pathway", "superclass", "class")

# Reported per row. Ranking metrics are available from the same suite but are
# left out of the panel: at k=1..3 over 62 nodes they say less about transfer
# than AUPR against prevalence, and the panel is already wide.
METRIC_KEYS = ("macro_aupr", "micro_aupr", "macro_aupr_baseline",
               "micro_aupr_baseline", "macro_auroc", "coverage")


def load_groups(path: Path, enzyme_ids: Sequence[str]) -> np.ndarray:
    mapping: Dict[str, str] = {}
    with path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if header[:2] != ["enzyme_id", "group"]:
            raise ValueError(f"Unexpected groups header in {path}: {header}")
        for line in handle:
            if line.strip():
                enzyme_id, group = line.rstrip("\n").split("\t")[:2]
                mapping[enzyme_id] = group
    missing = [eid for eid in enzyme_ids if eid not in mapping]
    extra = sorted(set(mapping) - set(enzyme_ids))
    if missing or extra:
        raise ValueError(
            f"Groups do not match the evaluation population: {len(missing)} "
            f"missing, {len(extra)} extra."
        )
    return np.asarray([mapping[eid] for eid in enzyme_ids], dtype=object)


def exclusion_mask(labels: Sequence[Any]) -> np.ndarray:
    """Donors outside the query's own group are eligible."""
    array = np.asarray(labels, dtype=object)
    return array[:, None] != array[None, :]


def same_group_mask(labels: Sequence[Any]) -> np.ndarray:
    """Only donors inside the query's own group are eligible, never itself.

    The inverse of :func:`exclusion_mask`, and the operation FuncPred-OG adds to
    similarity transfer. An unassigned query has no eligible donor and abstains,
    which is why the ``NA`` guard is explicit rather than left to string
    equality.
    """
    array = np.asarray(labels, dtype=object)
    assigned = np.asarray(
        [bool(value) and str(value) != "NA" for value in array], dtype=bool
    )
    same = (array[:, None] == array[None, :]) & assigned[:, None] & assigned[None, :]
    np.fill_diagonal(same, False)
    return same


def build_regimes(
    dataset,
    union_groups: np.ndarray,
    min_seq_id: float,
    workdir: Optional[Path],
) -> List[Tuple[str, str, np.ndarray]]:
    """``(key, description, allowed-donor mask)`` for each panel row."""
    ids = dataset.enzyme_ids
    ogs = dataset.orthogroups
    if ogs is None:
        raise SystemExit("The dataset carries no orthogroup assignments.")
    clustering = similarity.cluster_connected_components(
        dataset.sequences, min_seq_id, workdir=workdir, max_component_fraction=None
    )
    clusters = np.asarray([clustering.cluster_of[eid] for eid in ids], dtype=object)
    return [
        (
            "all_donors",
            "leave-one-enzyme-out: every other characterized enzyme is eligible",
            exclusion_mask(np.asarray(ids, dtype=object)),
        ),
        (
            "same_og_only",
            "OG-bounded (FuncPred-OG): only same-orthogroup donors are eligible",
            same_group_mask(ogs),
        ),
        (
            f"loco_{min_seq_id:g}",
            f"leave-one-cluster-out: the query's >={min_seq_id:.0%}-PID "
            "connected component is withheld",
            exclusion_mask(clusters),
        ),
        (
            "loogo",
            "leave-one-orthogroup-out: the query's orthogroup is withheld",
            exclusion_mask(np.asarray(ogs, dtype=object)),
        ),
        (
            "lougo_0.7",
            "leave-one-union-group-out: orthogroup and >=70%-PID component "
            "withheld together (the selection benchmark)",
            exclusion_mask(union_groups),
        ),
    ]


def transfer_scores(
    similarity_matrix: np.ndarray, allowed: np.ndarray, Y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest-positive scores and the row coverage they were produced under."""
    scores = nearest_positive_scores(similarity_matrix, allowed, Y)
    # A row is covered when some eligible donor aligned at all, independent of
    # whether that donor carried any label. Deriving coverage from a nonzero
    # score would silently reclassify "an eligible donor exists but shares no
    # label" as an abstention.
    usable = np.where(allowed, similarity_matrix, -1.0)
    covered = usable.max(axis=1) >= 0.0
    return scores, covered


def summarize(
    result: Dict[str, Any], arm: str = "arm_a"
) -> Dict[str, Optional[Dict[str, float]]]:
    intervals = result[arm]["intervals"]
    return {
        key: (
            {
                "point": intervals[key]["point"],
                "lower": intervals[key]["lower"],
                "upper": intervals[key]["upper"],
            }
            if key in intervals
            else None
        )
        for key in METRIC_KEYS
    }


def fmt(value: Optional[Dict[str, float]]) -> str:
    if not value or value.get("point") is None:
        return "--"
    return (
        f"{value['point']:.4f} [{value['lower']:.4f}, {value['upper']:.4f}]"
        if value.get("lower") is not None
        else f"{value['point']:.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", required=True, help="LOUGO@70 groups.tsv.")
    parser.add_argument("--foldseek", default=str(DEFAULT_FOLDSEEK))
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--fasta", default=str(DEFAULT_FASTA))
    parser.add_argument("--og-db", default=str(DEFAULT_OG_DB))
    parser.add_argument("--min-seq-id", type=float, default=0.7)
    parser.add_argument("--min-positive-groups", type=int, default=2)
    parser.add_argument("--min-negative-groups", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--bootstrap-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--condition-on-coverage",
        action="store_true",
        help=(
            "Score only covered rows (the among-calls reading). The default is "
            "end-to-end, where an abstention keeps a zero score vector."
        ),
    )
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--out", required=True, help="Output path stem.")
    args = parser.parse_args()

    dataset = load_dataset(
        args.db,
        args.fasta,
        apply_floor=False,
        holdout="include",
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    union_groups = load_groups(Path(args.groups), dataset.enzyme_ids)

    matrices: Dict[str, np.ndarray] = {
        "mmseqs2_identity": identity_matrix(dataset.sequences, dataset.enzyme_ids)
    }
    with np.load(args.foldseek, allow_pickle=True) as payload:
        matrix_ids = [str(value) for value in payload["enzyme_ids"]]
        foldseek = {
            "foldseek_lddt": np.asarray(payload["lddt"], dtype=float),
            "foldseek_alntmscore": np.asarray(payload["alntmscore"], dtype=float),
        }
    if set(matrix_ids) != set(dataset.enzyme_ids):
        raise SystemExit(
            "Foldseek matrix enzyme population differs from the ML dataset. "
            "Regenerate it from the characterized QC manifest; do not intersect "
            "populations."
        )
    if matrix_ids != dataset.enzyme_ids:
        index = {eid: i for i, eid in enumerate(matrix_ids)}
        order = np.asarray([index[eid] for eid in dataset.enzyme_ids])
        foldseek = {k: v[np.ix_(order, order)] for k, v in foldseek.items()}
    matrices.update(foldseek)
    for name, matrix in matrices.items():
        if matrix.shape != (dataset.n, dataset.n):
            raise SystemExit(f"{name} matrix has shape {matrix.shape}.")

    workdir = Path(args.workdir) if args.workdir else None
    regimes = build_regimes(dataset, union_groups, args.min_seq_id, workdir)

    # The node set is fixed once, at the strictest regime's eligibility floor,
    # and reused by every row. This is what makes the panel node-matched.
    spaces: Dict[str, Any] = {}
    eligibility: Dict[str, Any] = {}
    for task in ("donor", "acceptor"):
        space, report = apply_group_support_floor(
            dataset.task(task),
            union_groups,
            min_positive_groups=args.min_positive_groups,
            min_negative_groups=args.min_negative_groups,
        )
        spaces[task] = space
        eligibility[task] = report.summary()

    endpoints: List[Tuple[str, str, List[int]]] = [("donor", "donor", None)]
    for level in LEVELS:
        endpoints.append((level, "acceptor", None))

    rows: List[Dict[str, Any]] = []
    detail: Dict[str, Any] = {}
    for regime_key, description, allowed in regimes:
        for endpoint, task, _ in endpoints:
            space = spaces[task]
            Y = space.Y.astype(int)
            columns = (
                list(range(Y.shape[1]))
                if task == "donor"
                else [
                    j
                    for j, name in enumerate(space.node_names)
                    if name.startswith(endpoint + "::")
                ]
            )
            if not columns:
                continue
            # Coverage is a property of donor eligibility and alignment, so it
            # is modality-specific; each arm is reported under its own.
            arms = {
                modality: transfer_scores(matrix, allowed, Y)
                for modality, matrix in matrices.items()
            }

            for modality, (scores, covered) in arms.items():
                if args.condition_on_coverage and not covered.any():
                    # An entirely abstaining arm has no among-calls estimate.
                    # Emit the row with nulls rather than dropping it, so the
                    # panel still shows that the regime produced no calls.
                    rows.append(
                        {
                            "regime": regime_key,
                            "endpoint": endpoint,
                            "modality": modality,
                            "n_covered": 0,
                            **{key: None for key in METRIC_KEYS},
                        }
                    )
                    continue
                result = group_bootstrap_metrics(
                    Y,
                    scores,
                    union_groups,
                    columns,
                    coverage_a=covered,
                    node_names=list(space.node_names),
                    include_resolution_metrics=True,
                    include_hierarchical=False,
                    condition_on_coverage=args.condition_on_coverage,
                    n_boot=args.n_boot,
                    random_state=args.seed,
                    n_jobs=args.bootstrap_jobs,
                )
                stats = summarize(result)
                detail[f"{regime_key}|{endpoint}|{modality}"] = {
                    "description": description,
                    "n_nodes_requested": result["n_nodes_requested"],
                    "n_nodes_observed": result["n_nodes_observed"],
                    "n_groups": result["n_groups"],
                    "macro_degeneracy": result.get("macro_degeneracy", {}).get(
                        "mean_nodes_per_draw"
                    ),
                    "metrics": stats,
                }
                row: Dict[str, Any] = {
                    "regime": regime_key,
                    "endpoint": endpoint,
                    "modality": modality,
                    "n_nodes": result["n_nodes_observed"],
                    "n_covered": int(covered.sum()),
                }
                for key in METRIC_KEYS:
                    value = stats.get(key)
                    row[key] = value["point"] if value else None
                    row[f"{key}_lower"] = value["lower"] if value else None
                    row[f"{key}_upper"] = value["upper"] if value else None
                rows.append(row)

            # Paired sequence-versus-structure contrast inside the regime, on
            # identical sampled groups, rows, and nodes.
            seq_scores, seq_cov = arms["mmseqs2_identity"]
            str_scores, str_cov = arms["foldseek_lddt"]
            if seq_cov.any() and str_cov.any():
                paired = group_bootstrap_metrics(
                    Y,
                    seq_scores,
                    union_groups,
                    columns,
                    Y_score_b=str_scores,
                    coverage_a=seq_cov,
                    coverage_b=str_cov,
                    node_names=list(space.node_names),
                    include_resolution_metrics=True,
                    include_hierarchical=False,
                    condition_on_coverage=args.condition_on_coverage,
                    n_boot=args.n_boot,
                    random_state=args.seed,
                    n_jobs=args.bootstrap_jobs,
                )
                deltas = paired.get("difference_a_minus_b", {})
                detail[f"{regime_key}|{endpoint}|mmseqs2_minus_foldseek_lddt"] = {
                    key: deltas.get(key)
                    for key in ("macro_aupr", "micro_aupr", "coverage")
                }

    out = Path(args.out)
    payload = {
        "design": {
            "node_set": (
                "fixed at the LOUGO@70 group-support floor and shared by every "
                "regime, so rows are node-matched"
            ),
            "resampling_unit": (
                "persisted LOUGO@70 union groups, held fixed across regimes and "
                "identical to the learned-model comparisons"
            ),
            "coverage_reading": (
                "among calls" if args.condition_on_coverage else "end-to-end"
            ),
            "score_rule": "labelwise nearest-positive over eligible donors",
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        "groups": str(args.groups),
        "groups_sha256": hashlib.sha256(Path(args.groups).read_bytes()).hexdigest(),
        "foldseek_matrix": str(args.foldseek),
        "foldseek_matrix_sha256": hashlib.sha256(
            Path(args.foldseek).read_bytes()
        ).hexdigest(),
        "identity_params": dict(similarity.PID_PARAMS),
        "dataset": dataset.provenance(),
        "label_eligibility": eligibility,
        "regimes": [
            {"key": key, "description": description} for key, description, _ in regimes
        ],
        "rows": rows,
        "detail": detail,
    }
    write_json(payload, out.with_suffix(".json"))
    write_rows_tsv(rows, out.with_suffix(".tsv"))

    order = {key: i for i, (key, _, _) in enumerate(regimes)}
    print(
        f"\n{'regime':>12} {'endpoint':>11} {'modality':>20} "
        f"{'cov':>6} {'nod':>4} {'macro-AUPR [95% CI]':>30} "
        f"{'micro-AUPR [95% CI]':>30}"
    )
    for row in sorted(
        rows, key=lambda r: (r["endpoint"], order[r["regime"]], r["modality"])
    ):
        stats = detail.get(
            f"{row['regime']}|{row['endpoint']}|{row['modality']}", {}
        ).get("metrics", {})
        print(
            f"{row['regime']:>12} {row['endpoint']:>11} {row['modality']:>20} "
            f"{row['n_covered']:>6} {row.get('n_nodes') or 0:>4} "
            f"{fmt(stats.get('macro_aupr')):>30} "
            f"{fmt(stats.get('micro_aupr')):>30}"
        )
    print(f"\nwrote {out.with_suffix('.json')}")
    print(f"wrote {out.with_suffix('.tsv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
