#!/usr/bin/env python3
"""
Cache the leave-one-cluster-out retrieval trace across identity thresholds.

The applicability-domain figure reports one number for the split we actually
run: at the pinned union-group rule, 3 of 337 characterized enzymes retrieve no
out-of-group homolog at all. That number is only interpretable against the
curve it sits on. A reader's obvious question -- "is 70% the threshold where
the benchmark stops being retrievable, or is it comfortably inside a flat
region?" -- cannot be answered from a single point.

So this sweeps the clustering threshold from 100% down to 10% and, at each,
re-clusters the characterized set into connected components and asks the same
two questions the figure asks at 70%:

  coverage  -- fraction of characterized enzymes with at least one alignable
               neighbour *outside* their own cluster. This is the LOCO
               retrieval condition: whatever the fold construction removes,
               these are the enzymes the neighbour arm can still serve.
  distance  -- median 1 - identity to that nearest out-of-cluster neighbour,
               over the enzymes that have one. Plotted as a distance so it runs
               easy-to-hard left-to-right like every other panel in the figure.

Two properties travel with them because they bound how the curve may be read:

  largest_fraction -- connected components chain transitively, so below some
               threshold the whole family collapses into one component and
               group-aware CV becomes impossible. The trace should show that
               happening rather than let a reader extrapolate the coverage
               curve into a region where the split is degenerate. This is the
               same S3 guard as ``similarity.cluster_connected_components``,
               reported instead of raised (``max_component_fraction=None``),
               which is what that argument exists for.
  n_clusters -- the number of held-out units, i.e. how much CV the threshold
               buys.

Clustering here is sequence identity only, while the split we run is the
*union* of the 70% clusters and the orthogroups. That is deliberate: a
one-dimensional sweep needs one dimension. The pinned union rule is measured
separately and written to ``pinned_union`` so the figure can mark it as a point
against the identity-only curve, and the gap between them is the orthogroup
merge's contribution rather than something the sweep quietly absorbs.

Identity is the pinned definition throughout (similarity.PID_PARAMS), the same
rule that built the 0.7 clusters and the same one applicability_pid.py uses, so
this panel shares an x-axis with the identity row of the figure.

    code/utils/run_detached.sh loco_trace python code/ml/loco_threshold_trace.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))

from ml.applicability_pid import read_fasta  # noqa: E402
from ml.similarity import (  # noqa: E402
    PID_PARAMS,
    cluster_connected_components,
    mmseqs_version,
    pairwise_alignment_evidence,
)

DEFAULT_CACHE = REPO_ROOT / "data/ml/loco_threshold_trace.json"
# Descending, and denser at the top: 100-90 is where the cluster count moves
# fastest, and it is the region a reader considering a stricter split cares
# about. Below 30 the family is one component and the points exist only to show
# that it is.
THRESHOLDS = [1.00, 0.99, 0.95, 0.90, 0.80, 0.70,
              0.60, 0.50, 0.40, 0.30, 0.20, 0.10]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--characterized-fasta",
                   default=REPO_ROOT / "data/database/BAHDv8.pfam.fa", type=Path)
    p.add_argument("--run-dir", type=Path,
                   default=REPO_ROOT / "data/ml/results/8fb217da69cb",
                   help="supplies the persisted union groups for the marked point")
    p.add_argument("--output", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--threads", type=int, default=16)
    return p.parse_args()


def out_of_group_stats(evidence, ids, group_of) -> dict:
    """Nearest out-of-group identity per enzyme, summarised.

    ``group_of`` maps every id to its group under whichever partition is being
    scored. An enzyme with no alignable out-of-group partner has no identity
    rather than an identity of zero -- see applicability_pid.py for why that
    distinction is kept rather than imputed.
    """
    best: dict[str, float] = {}
    for (q, t), row in evidence.items():
        if q == t or q not in group_of or t not in group_of:
            continue
        if group_of[q] == group_of[t]:
            continue
        if row["identity"] > best.get(q, -1.0):
            best[q] = row["identity"]
    values = np.array([best[i] for i in ids if i in best])
    n = len(ids)
    sizes: dict[str, int] = {}
    for i in ids:
        sizes[group_of[i]] = sizes.get(group_of[i], 0) + 1
    return {
        "n": n,
        "n_groups": len(sizes),
        "largest_fraction": max(sizes.values()) / n,
        "n_with_hit": int(len(values)),
        "coverage": float(len(values) / n),
        "median_identity": float(np.median(values)) if len(values) else None,
        "median_distance": float(1.0 - np.median(values)) if len(values) else None,
        "p90_distance": (float(1.0 - np.percentile(values, 10))
                         if len(values) else None),
    }


def main() -> None:
    args = parse_args()
    char = read_fasta(args.characterized_fasta)
    ids = sorted(char)
    print(f"characterized {len(char)}", flush=True)

    print("all-vs-all identity (pinned rule) ...", flush=True)
    evidence = pairwise_alignment_evidence(char, char, threads=args.threads,
                                           max_seqs=len(char) + 50)
    print(f"  {len(evidence):,} aligned pairs", flush=True)

    rows = []
    for threshold in THRESHOLDS:
        # max_component_fraction=None: this is a scan, so a degenerate
        # threshold is a result to plot, not an error to raise.
        clustering = cluster_connected_components(
            char, threshold, max_component_fraction=None)
        stats = out_of_group_stats(evidence, ids, clustering.cluster_of)
        stats["min_seq_id"] = threshold
        rows.append(stats)
        print(f"  {threshold:.2f}  clusters {stats['n_groups']:4d}  "
              f"largest {stats['largest_fraction']:.3f}  "
              f"coverage {stats['coverage']:.3f}  "
              f"median 1-ID {stats['median_distance']}", flush=True)

    with open(args.run_dir / "groups.tsv", newline="", encoding="utf-8") as handle:
        union_of = {r["enzyme_id"]: r["group"]
                    for r in csv.DictReader(handle, delimiter="\t")}
    missing = set(union_of) - set(char)
    if missing:
        raise SystemExit(f"{len(missing)} grouped enzyme(s) absent from the fasta")
    union_ids = [i for i in ids if i in union_of]
    pinned = out_of_group_stats(evidence, union_ids, union_of)
    print(f"  pinned union  groups {pinned['n_groups']}  "
          f"coverage {pinned['coverage']:.3f}", flush=True)

    payload = {
        "pid_params": dict(PID_PARAMS),
        "mmseqs_version": mmseqs_version(),
        "characterized_fasta": str(args.characterized_fasta),
        "run_dir": str(args.run_dir),
        "n_sequences": len(char),
        "cluster_definition": (
            "mmseqs2 easy-cluster --cluster-mode 1 (connected components) at "
            "the pinned coverage rule; identity only, no orthogroup union"
        ),
        "thresholds": rows,
        "pinned_union": pinned,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
