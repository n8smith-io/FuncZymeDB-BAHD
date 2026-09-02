#!/usr/bin/env python3
"""
bootstrap_support.py

Per-prediction confidence for FuncPred-OG by resampling its evidence
(plan 6.1; R2/R3 comment 10).

LEGACY IMPLEMENTATION NOTICE (2026-08-07): this module regenerates the existing
web-tool support table. It evaluates only reference-anchored, OG-bounded
transfer under a global random mask and pools acceptor ontology levels in one
label set. Its outputs are not charter endpoints. The final matched analysis is
implemented in `sparsity_evaluation.py`.

The reviewers' point is that FuncPred-OG has no error bars. Its accuracy
depends on how many characterized enzymes happen to populate the orthogroup a
query lands in, and that varies enormously -- 46.7% of BAHDs map to an
orthogroup with no characterized member at all. A single reported hit rate
averages over a regime that ranges from "twelve characterized members" to "one",
and the user is given no way to tell which one their prediction came from.

Their suggested remedy, implemented here in its initial form: mask the annotations of a random
subset of characterized enzymes, re-run the transfer on the remainder, measure
whether the masked enzymes' substrate classes are recovered, and resample. The
analogy they draw is to phylogenetic bootstrapping (Felsenstein 1985; the
citation they give is Efron, Halloran & Holmes 1996, PNAS 93:13429) -- resampling
to put support values on an inference, applied to orthogroup-based annotation
rather than to tree branches.

Three design choices that decide what the number means:

**Abstention is not error.** Mask the only characterized member of an orthogroup
and the transfer returns nothing. That is a coverage failure, not a wrong
answer, and pooling the two would understate accuracy while overstating
coverage. They are counted separately, which is the same coverage/accuracy
distinction the rest of the revision turns on (R2/R3 #6).

**Support is reported against the number of surviving characterized members.**
That is the axis the comment is actually about -- "how confident the approach is
when annotations are sparse" -- and it is what makes the resulting number
useful downstream: an uncharacterized query inherits the support value for its
orthogroup's occupancy, so the web tool can show per-prediction confidence
rather than a bare label (plan 6.3).

**Both transfer readings are scored.** The tool displays every characterized
member of the assigned orthogroup, so the union of their labels is what a user
sees; the single best-matching member is the stricter top-1 reading. Reporting
only the union would flatter the method, and reporting only top-1 would not
describe the tool. Identity for the best-hit reading comes from
`code/ml/similarity.py`, the one pinned definition (plan 0.6).

The search runs once. Replicates resample the mask over a fixed hit table, so
several hundred replicates cost no more search than one.

Usage:
python code/orthology/bootstrap_support.py \
  --enz_db data/database/BAHDv8.pfam.json \
  --fasta data/database/BAHDv8.pfam.fa \
  --target_fasta data/orthology/unchar_BAHD.fa \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --output_dir results/orthology/bootstrap \
  --n_replicates 500 --mask_fraction 0.2 --person NS
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
for _path in (str(Path(__file__).resolve().parent), str(ML_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import og_assignment as oa  # noqa: E402
import similarity  # noqa: E402
from data import load_dataset  # noqa: E402
from provenance import Manifest, write_json, write_rows_tsv  # noqa: E402

# Occupancy bins for the sparse-annotation curve. The 1-member bin is broken out
# on its own because it is the regime the comment is about and the one where
# masking necessarily forces abstention.
OCCUPANCY_BINS: Sequence[Tuple[int, int, str]] = (
    (1, 1, "1"),
    (2, 2, "2"),
    (3, 4, "3-4"),
    (5, 9, "5-9"),
    (10, 10**9, "10+"),
)


def occupancy_bin(n: int) -> str:
    for low, high, label in OCCUPANCY_BINS:
        if low <= n <= high:
            return label
    return "0"


@dataclass
class TransferOutcome:
    """One masked enzyme's result in one replicate."""

    enzyme: str
    n_donors: int          # surviving characterized members of its orthogroup
    abstained: bool
    union_hit: bool = False
    union_jaccard: float = 0.0
    union_precision: float = 0.0
    union_recall: float = 0.0
    best_hit_hit: bool = False
    best_hit_donor: str = ""


def transfer_labels(
    enzyme: str,
    donors: Sequence[str],
    true_sets: Dict[str, Set[str]],
    identity_to: Dict[str, Dict[str, float]],
) -> TransferOutcome:
    """Transfer from surviving orthogroup members onto one masked enzyme."""
    if not donors:
        return TransferOutcome(enzyme=enzyme, n_donors=0, abstained=True)

    truth = true_sets.get(enzyme, set())
    predicted: Set[str] = set()
    for donor in donors:
        predicted |= true_sets.get(donor, set())

    intersection = truth & predicted
    union = truth | predicted
    outcome = TransferOutcome(
        enzyme=enzyme,
        n_donors=len(donors),
        abstained=False,
        union_hit=bool(intersection),
        union_jaccard=len(intersection) / len(union) if union else 0.0,
        union_precision=len(intersection) / len(predicted) if predicted else 0.0,
        union_recall=len(intersection) / len(truth) if truth else 0.0,
    )

    # Top-1 reading: the single most similar surviving member. Absence of a
    # measured identity means the pair fell below the pinned coverage floor,
    # which ranks below any measured pair rather than counting as zero.
    similarities = identity_to.get(enzyme, {})
    best_donor = max(donors, key=lambda d: similarities.get(d, -1.0))
    outcome.best_hit_donor = best_donor
    outcome.best_hit_hit = bool(truth & true_sets.get(best_donor, set()))
    return outcome


def run_bootstrap(
    enzyme_ids: Sequence[str],
    og_of_enzyme: Dict[str, str],
    true_sets: Dict[str, Set[str]],
    identity_to: Dict[str, Dict[str, float]],
    *,
    n_replicates: int = 500,
    mask_fraction: float = 0.2,
    seed: int = 20260802,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Resample the mask; return per-enzyme support rows and a pooled summary."""
    rng = np.random.default_rng(seed)

    members_of_og: Dict[str, List[str]] = defaultdict(list)
    for enzyme in enzyme_ids:
        og_id = og_of_enzyme.get(enzyme, oa.NA)
        if og_id != oa.NA:
            members_of_og[og_id].append(enzyme)

    # Per-enzyme tallies across replicates.
    tally: Dict[str, Dict[str, float]] = {
        enzyme: {
            "n_masked": 0, "n_abstained": 0, "n_union_hit": 0,
            "n_best_hit": 0, "jaccard_sum": 0.0, "precision_sum": 0.0,
            "recall_sum": 0.0, "donor_sum": 0,
        }
        for enzyme in enzyme_ids
    }
    by_bin: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"n": 0, "abstained": 0, "union_hit": 0, "best_hit": 0}
    )

    candidates = np.asarray(enzyme_ids)
    n_mask = max(1, int(round(mask_fraction * len(candidates))))

    for _ in range(n_replicates):
        masked = set(rng.choice(candidates, size=n_mask, replace=False).tolist())
        for enzyme in masked:
            og_id = og_of_enzyme.get(enzyme, oa.NA)
            donors = (
                [m for m in members_of_og.get(og_id, []) if m not in masked]
                if og_id != oa.NA
                else []
            )
            outcome = transfer_labels(enzyme, donors, true_sets, identity_to)

            record = tally[enzyme]
            record["n_masked"] += 1
            record["donor_sum"] += outcome.n_donors
            bucket = by_bin[occupancy_bin(outcome.n_donors)]
            bucket["n"] += 1
            if outcome.abstained:
                record["n_abstained"] += 1
                bucket["abstained"] += 1
                continue
            record["n_union_hit"] += outcome.union_hit
            record["n_best_hit"] += outcome.best_hit_hit
            record["jaccard_sum"] += outcome.union_jaccard
            record["precision_sum"] += outcome.union_precision
            record["recall_sum"] += outcome.union_recall
            bucket["union_hit"] += outcome.union_hit
            bucket["best_hit"] += outcome.best_hit_hit

    rows: List[Dict[str, Any]] = []
    for enzyme in enzyme_ids:
        record = tally[enzyme]
        n_masked = record["n_masked"]
        n_scored = n_masked - record["n_abstained"]
        og_id = og_of_enzyme.get(enzyme, oa.NA)
        rows.append(
            {
                "enzyme_id": enzyme,
                "orthogroup": og_id,
                "og_characterized_members": len(members_of_og.get(og_id, [])),
                "n_replicates_masked": n_masked,
                "n_replicates_scored": n_scored,
                # The support value. Fraction of replicates in which the
                # transfer, having made a call at all, recovered a true class.
                "support_union": round(record["n_union_hit"] / n_scored, 4) if n_scored else None,
                "support_best_hit": round(record["n_best_hit"] / n_scored, 4) if n_scored else None,
                # Coverage: fraction of replicates in which any call was possible.
                "coverage": round(n_scored / n_masked, 4) if n_masked else None,
                "mean_jaccard": round(record["jaccard_sum"] / n_scored, 4) if n_scored else None,
                "mean_precision": round(record["precision_sum"] / n_scored, 4) if n_scored else None,
                "mean_recall": round(record["recall_sum"] / n_scored, 4) if n_scored else None,
                "mean_surviving_donors": round(record["donor_sum"] / n_masked, 2) if n_masked else None,
                "n_true_labels": len(true_sets.get(enzyme, set())),
            }
        )

    scored = [r for r in rows if r["n_replicates_scored"]]
    summary = {
        "n_replicates": n_replicates,
        "mask_fraction": mask_fraction,
        "n_masked_per_replicate": n_mask,
        "n_enzymes": len(enzyme_ids),
        "n_enzymes_ever_scored": len(scored),
        "pooled": {
            "support_union": _mean(r["support_union"] for r in scored),
            "support_best_hit": _mean(r["support_best_hit"] for r in scored),
            "coverage": _mean(r["coverage"] for r in rows if r["coverage"] is not None),
            "mean_jaccard": _mean(r["mean_jaccard"] for r in scored),
        },
        "by_surviving_donors": {
            label: {
                "n_masked_events": bucket["n"],
                "abstention_rate": round(bucket["abstained"] / bucket["n"], 4) if bucket["n"] else None,
                "support_union": (
                    round(bucket["union_hit"] / (bucket["n"] - bucket["abstained"]), 4)
                    if bucket["n"] - bucket["abstained"] else None
                ),
                "support_best_hit": (
                    round(bucket["best_hit"] / (bucket["n"] - bucket["abstained"]), 4)
                    if bucket["n"] - bucket["abstained"] else None
                ),
            }
            for label, bucket in sorted(by_bin.items())
        },
    }
    return rows, summary


def _mean(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 4) if values else None


def og_support_table(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse per-enzyme support onto orthogroups.

    This is the table the web tool consumes (plan 6.3): an uncharacterized query
    maps to an orthogroup, and this is the confidence attached to any annotation
    transferred out of it. Orthogroups whose members were never scorable carry a
    null support and must be shown as unsupported rather than as zero.
    """
    by_og: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["orthogroup"] != oa.NA:
            by_og[row["orthogroup"]].append(row)

    table: List[Dict[str, Any]] = []
    for og_id, members in sorted(by_og.items()):
        scored = [m for m in members if m["n_replicates_scored"]]
        table.append(
            {
                "orthogroup": og_id,
                "n_characterized_members": len(members),
                "n_members_scored": len(scored),
                "support_union": _mean(m["support_union"] for m in scored),
                "support_best_hit": _mean(m["support_best_hit"] for m in scored),
                "mean_jaccard": _mean(m["mean_jaccard"] for m in scored),
                "coverage": _mean(m["coverage"] for m in members if m["coverage"] is not None),
            }
        )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Bootstrap support values for FuncPred-OG annotation transfer "
            "(plan 6.1; R2/R3 comment 10)."
        )
    )
    parser.add_argument("--enz_db", required=True,
                        help="Pinned enzyme database JSON snapshot.")
    parser.add_argument("--fasta", required=True,
                        help="Characterized enzyme FASTA, keyed on enzyme_id.")
    parser.add_argument("--target_fasta", required=True,
                        help="Reference proteome FASTA carrying orthogroup membership.")
    parser.add_argument("--orthogroups", required=True,
                        help="OrthoFinder orthogroup TSV.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--og_json", default=None,
                        help=("Reuse orthogroup assignments from a built OG database "
                              "instead of re-running the search."))
    parser.add_argument("--task", default="acceptor", choices=["acceptor", "donor"],
                        help="Which label space to score recovery against.")
    parser.add_argument("--n_replicates", type=int, default=500)
    parser.add_argument("--mask_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--apply_floor", action="store_true",
                        help=("Restrict labels to the >=5-positive evaluable space. "
                              "Off by default: the transfer moves whatever annotation "
                              "exists, and floor-restricting it would measure a tool "
                              "nobody runs."))
    parser.add_argument("--person", required=True)
    args = parser.parse_args()

    dataset = load_dataset(
        args.enz_db, args.fasta, apply_floor=args.apply_floor
    )
    print(f"loaded {dataset.n} characterized enzymes from "
          f"{dataset.db_version} ({dataset.db_sha256[:12]})")

    table = oa.load_orthogroup_table(args.orthogroups)
    params = oa.SearchParams(backend="mmseqs", threads=args.threads)

    if args.og_json:
        import json
        with open(args.og_json, "r", encoding="utf-8") as handle:
            og_db = json.load(handle)
        og_of_enzyme = {
            eid: entry["OG"]
            for eid, entry in og_db["og_map"].items()
            if eid in set(dataset.enzyme_ids)
        }
        print(f"reused orthogroup assignments from {args.og_json}")
    else:
        targets = oa.read_fasta(args.target_fasta)
        assignments = oa.assign_orthogroups(
            dataset.sequences, targets, table.og_of, params
        )
        og_of_enzyme = {
            eid: a.orthogroup for eid, a in assignments.items() if a.status == "ok"
        }
        print(f"assigned {oa.assignment_summary(assignments)}")

    label_space = dataset.task(args.task)
    true_sets = {
        eid: {label_space.node_names[j] for j in np.flatnonzero(row)}
        for eid, row in zip(dataset.enzyme_ids, label_space.Y)
    }
    # An enzyme with no annotation at this level cannot have its class
    # "recovered", so it is not a valid masking target. Excluding it is not a
    # filter on difficulty -- there is nothing to score.
    scorable = [eid for eid in dataset.enzyme_ids if true_sets.get(eid)]
    print(f"{len(scorable)}/{dataset.n} enzymes carry a {args.task} annotation")

    identities = similarity.pairwise_identity(
        {eid: dataset.sequences[eid] for eid in scorable},
        {eid: dataset.sequences[eid] for eid in scorable},
    )
    identity_to: Dict[str, Dict[str, float]] = defaultdict(dict)
    for (query, target), value in identities.items():
        identity_to[query][target] = value

    rows, summary = run_bootstrap(
        scorable,
        og_of_enzyme,
        true_sets,
        identity_to,
        n_replicates=args.n_replicates,
        mask_fraction=args.mask_fraction,
        seed=args.seed,
    )
    og_table = og_support_table(rows)

    summary["task"] = args.task
    summary["apply_floor"] = args.apply_floor
    summary["n_label_nodes"] = label_space.n_nodes
    summary["n_orthogroups_with_support"] = sum(
        1 for r in og_table if r["support_union"] is not None
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows_tsv(rows, output_dir / f"enzyme_support_{args.task}.tsv")
    write_rows_tsv(og_table, output_dir / f"og_support_{args.task}.tsv")
    write_json(summary, output_dir / f"summary_{args.task}.json")

    manifest = Manifest(
        config={
            "analysis": "funcpred_og_bootstrap_support",
            "task": args.task,
            "enz_db": args.enz_db,
            "orthogroups": args.orthogroups,
            "n_replicates": args.n_replicates,
            "mask_fraction": args.mask_fraction,
            "seed": args.seed,
            "apply_floor": args.apply_floor,
            "search_params": params.to_dict(),
        },
        extra={
            "person": args.person,
            "dataset": dataset.provenance(),
            "identity": similarity.provenance(),
            "summary": summary,
        },
    )
    write_json(manifest.to_dict(), output_dir / f"manifest_{args.task}.json")

    print(f"\nWrote {output_dir}")
    print(f"  pooled support (union)    {summary['pooled']['support_union']}")
    print(f"  pooled support (best hit) {summary['pooled']['support_best_hit']}")
    print(f"  pooled coverage           {summary['pooled']['coverage']}")
    print("  by surviving characterized members:")
    for label, bucket in summary["by_surviving_donors"].items():
        print(f"    {label:>4}: support_union={bucket['support_union']} "
              f"support_best_hit={bucket['support_best_hit']} "
              f"abstention={bucket['abstention_rate']} n={bucket['n_masked_events']}")


if __name__ == "__main__":
    main()
