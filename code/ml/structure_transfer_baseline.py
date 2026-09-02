#!/usr/bin/env python3
"""Evaluate Foldseek nearest-neighbour label transfer on persisted ML groups.

The primary structural similarity is Foldseek alignment LDDT from a 3Di-only
alignment. Alignment TM-score is emitted as a predeclared global-structure
sensitivity arm. Both use the exact group assignment of the frozen ESMC
comparator; this script never derives a new split.

``--ladder`` adds the two weaker homology controls that ``transfer_baseline.py``
already runs for MMseqs2 -- leave-one-enzyme-out and leave-one-orthogroup-out --
so the structural arm can be read down the same three rungs as the sequence arm.
The rungs come from ``splitters.build_groups``, the same constructor the MMseqs2
ladder uses, so the two modalities cannot drift apart in how a rung is defined.
The union rung is always the persisted ``--groups`` file rather than a
recomputed clustering, because that is the frozen comparator.

Example:
python code/ml/structure_transfer_baseline.py \
--matrix data/structure/characterized_foldseek.npz \
--groups data/ml/results/<loogo-config-hash>/groups.tsv \
--out data/ml/eval/foldseek_transfer
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from data import apply_group_support_floor, load_dataset, load_orthogroup_map  # noqa: E402
from provenance import write_json  # noqa: E402
from splitters import build_groups  # noqa: E402
from transfer_baseline import evaluate_regime, write_regime_predictions  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data/database/BAHDv8.pfam.json"
DEFAULT_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_OG_DB = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"


def load_groups(path: Path, enzyme_ids: List[str]) -> np.ndarray:
    mapping: Dict[str, str] = {}
    with path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if header[:2] != ["enzyme_id", "group"]:
            raise ValueError(f"Unexpected groups header in {path}: {header}")
        for line in handle:
            if line.strip():
                enzyme_id, group = line.rstrip("\n").split("\t")[:2]
                mapping[enzyme_id] = group
    missing = [enzyme_id for enzyme_id in enzyme_ids if enzyme_id not in mapping]
    extra = sorted(set(mapping) - set(enzyme_ids))
    if missing or extra:
        raise ValueError(
            f"Groups do not match the evaluation population: {len(missing)} missing, "
            f"{len(extra)} extra."
        )
    return np.asarray([mapping[enzyme_id] for enzyme_id in enzyme_ids], dtype=object)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--out", required=True, help="Output path stem.")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--fasta", default=str(DEFAULT_FASTA))
    parser.add_argument("--og-db", default=str(DEFAULT_OG_DB))
    parser.add_argument("--min-positive-groups", type=int, default=2)
    parser.add_argument("--min-negative-groups", type=int, default=2)
    parser.add_argument(
        "--ladder",
        action="store_true",
        help=(
            "Also evaluate the leave-one-enzyme-out and leave-one-orthogroup-out "
            "rungs, matching the MMseqs2 ladder in transfer_baseline.py."
        ),
    )
    args = parser.parse_args()

    dataset = load_dataset(
        args.db,
        args.fasta,
        apply_floor=False,
        holdout="include",
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    with np.load(args.matrix, allow_pickle=True) as payload:
        matrix_ids = [str(value) for value in payload["enzyme_ids"]]
        matrices = {
            "lddt": np.asarray(payload["lddt"], dtype=float),
            "alntmscore": np.asarray(payload["alntmscore"], dtype=float),
        }
    if set(matrix_ids) != set(dataset.enzyme_ids):
        raise SystemExit(
            "Foldseek matrix enzyme population differs from the ML dataset. "
            "Regenerate it from the characterized QC manifest; do not intersect "
            "populations."
        )
    if matrix_ids != dataset.enzyme_ids:
        # FASTA and database iteration order are not a scientific difference.
        # Reorder the complete square matrix only after proving exact set
        # equality; never intersect away a missing structural row.
        matrix_index = {enzyme_id: i for i, enzyme_id in enumerate(matrix_ids)}
        order = np.asarray([matrix_index[enzyme_id] for enzyme_id in dataset.enzyme_ids])
        matrices = {
            name: matrix[np.ix_(order, order)] for name, matrix in matrices.items()
        }
    groups = load_groups(Path(args.groups), dataset.enzyme_ids)
    # The union rung keeps its historical unsuffixed name so the existing
    # artifact, and everything reading it, is unchanged by adding the ladder.
    rungs: List[Tuple[str, str, np.ndarray]] = [("union", "", groups)]
    if args.ladder:
        rungs = [
            (
                "leave_one_enzyme_out",
                "_leave_one_enzyme_out",
                build_groups("singleton", dataset.enzyme_ids),
            ),
            (
                "orthogroup",
                "_orthogroup",
                build_groups(
                    "orthogroup",
                    dataset.enzyme_ids,
                    orthogroups=dataset.orthogroups,
                ),
            ),
        ] + rungs

    out = Path(args.out)
    results = []
    written = []
    eligibility: Dict[str, Dict[str, object]] = {}
    for score_name, matrix in matrices.items():
        if matrix.shape != (dataset.n, dataset.n):
            raise SystemExit(f"{score_name} matrix has unexpected shape {matrix.shape}.")
        for rung, suffix, rung_groups in rungs:
            for task in ("donor", "acceptor"):
                # Label eligibility is a property of the grouping, not of the
                # score, so a coarser rung keeps nodes a finer one drops. Keying
                # the report by rung is what stops the ladder from being read as
                # a node-matched paired contrast.
                space, report = apply_group_support_floor(
                    dataset.task(task),
                    rung_groups,
                    min_positive_groups=args.min_positive_groups,
                    min_negative_groups=args.min_negative_groups,
                )
                eligibility.setdefault(rung, {})[task] = report.summary()
                name = f"foldseek_3di_{score_name}{suffix}"
                result = evaluate_regime(
                    name,
                    rung_groups,
                    matrix,
                    dataset,
                    task,
                    space=space,
                )
                # The reused evaluator calls the generic donor score "identity".
                # Correct that label in the structural artifact rather than
                # letting a Methods reader mistake LDDT for sequence identity.
                result["best_hit_similarity"] = result.pop("best_hit_identity")
                result["similarity_score"] = score_name
                result["group_regime"] = rung
                results.append(result)
                path = out.with_name(
                    f"{out.name}_predictions_{task}_{score_name}{suffix}.npz"
                )
                write_regime_predictions(
                    name,
                    rung_groups,
                    matrix,
                    dataset,
                    task,
                    path,
                    space=space,
                )
                written.append(path)

    payload = {
        "primary_score": "lddt",
        "secondary_score": "alntmscore",
        "matrix": str(args.matrix),
        "matrix_sha256": hashlib.sha256(Path(args.matrix).read_bytes()).hexdigest(),
        "matrix_provenance": (
            json.loads(Path(args.matrix).with_suffix(".json").read_text())
            if Path(args.matrix).with_suffix(".json").is_file() else None
        ),
        "groups": str(args.groups),
        "groups_sha256": hashlib.sha256(Path(args.groups).read_bytes()).hexdigest(),
        "n_groups": int(len(np.unique(groups))),
        "dataset": dataset.provenance(),
        # Without --ladder the union rung is the only one, so its report is
        # emitted at the historical top level rather than nested behind a rung
        # key that would not have existed.
        "label_eligibility": (
            eligibility if args.ladder else eligibility["union"]
        ),
        "results": results,
    }
    if args.ladder:
        payload["ladder"] = {
            "rungs": [rung for rung, _, _ in rungs],
            "n_groups_by_rung": {
                rung: int(len(np.unique(rung_groups)))
                for rung, _, rung_groups in rungs
            },
            "group_source": {
                "leave_one_enzyme_out": "splitters.build_groups('singleton')",
                "orthogroup": "splitters.build_groups('orthogroup')",
                "union": str(args.groups),
            },
            "node_matching": (
                "Rungs are not node-matched: the group-support floor is applied "
                "per rung, so coarser groupings retain fewer eligible nodes. "
                "Read the ladder as a regime comparison, not a paired contrast."
            ),
        }
    result_path = out.with_suffix(".json")
    write_json(payload, result_path)
    for result in results:
        nn = result["nearest_positive"]
        bh = result["best_hit_similarity"]
        print(
            f"{result['task']:>8} {result['similarity_score']:>10} "
            f"{result['group_regime']:>20}: groups={result['n_groups']:>3} "
            f"nodes={nn['n_nodes']:>3} cover={result['coverage']['fraction']:.4f} "
            f"median_sim={bh['median']} "
            f"macro AUPR={nn['macro_aupr']:.4f}, baseline={nn['macro_aupr_baseline']:.4f}"
        )
    print(f"wrote {result_path}")
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
