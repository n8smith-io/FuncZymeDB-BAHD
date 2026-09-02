#!/usr/bin/env python3
"""Tabulate the LOUGO@70 score and ranking contrast between LR and the
registered similarity baselines.

The paired union-group bootstrap for global-configuration LR versus MMseqs2,
Foldseek, and registered cosine kNN was already computed when the LR artifact
was assembled.  Those runs recorded macro/micro AUPR *and* the frozen ranking
  endpoints (Precision@k, recorded-label Recall@k, hit-rate@k) with paired
  intervals, but only
the AUPR rows were ever read into a decision table.  This script extracts the
complete matched panel so the score-versus-ranking contrast can be read
directly.

It computes nothing new.  It reads `paired_<baseline>_<task>.json` from the
global-configuration LR artifact and emits one row per baseline, endpoint, and metric.

Two reporting rules are enforced here rather than left to the reader:

* `coverage` is dropped.  Its threshold-based definition compares an LR
  probability with an MMseqs2 or Foldseek similarity at a common 0.5 cut, and
  those score semantics are not commensurate.  The charter permits a
  thresholded comparison only where the operating rule is predeclared and
  commensurate, which it is not across these families.
* `hit_rate_at_1` is emitted but flagged as identical to `precision_at_1` by
  construction, so the two are never counted as independent evidence.

Outputs
-------
data/ml/eval/lr_similarity_contrast.tsv
    One row per baseline/endpoint/metric with both arm points, the paired
    difference, its union-group-bootstrap interval, and a separation flag.
data/ml/eval/lr_similarity_contrast.json
    Analysis contract and source-artifact provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = REPO_ROOT / "data/ml/eval/bounded_global_lr/56f957c2c612"
DEFAULT_OUTPUT = REPO_ROOT / "data/ml/eval/lr_similarity_contrast"

# Registered similarity/neighbour baselines only.  The fixed-layer and pinned
# LR comparators in the same artifact are LR-versus-LR and are not part of the
# complementarity contrast.
BASELINES: Mapping[str, str] = {
    "mmseqs2": "MMseqs2",
    "foldseek": "Foldseek",
    "knn": "600M cosine kNN",
}

# Frozen endpoints.  The donor task stores its two nodes under the "all" key.
ENDPOINTS: Sequence[tuple[str, str, str]] = (
    ("acceptor", "class", "acceptor class"),
    ("acceptor", "superclass", "acceptor superclass"),
    ("acceptor", "pathway", "acceptor pathway"),
    ("donor", "all", "donor type"),
)

METRICS: Sequence[str] = (
    "macro_aupr",
    "micro_aupr",
    "precision_at_1",
    "precision_at_3",
    "hit_rate_at_1",
    "hit_rate_at_3",
)

SCORE_METRICS = frozenset({"macro_aupr", "micro_aupr"})

# Excluded from the table; see the module docstring.
DROPPED_METRICS = frozenset({"coverage"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_paired(artifact: Path, baseline: str, task: str) -> Dict[str, Any]:
    path = artifact / f"paired_{baseline}_{task}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def separation(difference: Mapping[str, Any]) -> str:
    """Direction of a paired difference whose interval excludes zero."""
    if difference["lower"] > 0.0:
        return "lr"
    if difference["upper"] < 0.0:
        return "baseline"
    return "none"


def build_rows(artifact: Path) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    sources: Dict[str, str] = {}
    n_boot = None
    for baseline, baseline_label in BASELINES.items():
        for task, endpoint, endpoint_label in ENDPOINTS:
            payload = load_paired(artifact, baseline, task)
            sources[f"{baseline}_{task}"] = str(
                Path(payload["arm_b"]).as_posix()
            )
            n_boot = payload["n_boot"]
            result = payload["results"][endpoint]
            arm_a = result["arm_a"]["point"]
            arm_b = result["arm_b"]["point"]
            differences = result["difference_a_minus_b"]
            for metric in METRICS:
                if metric in DROPPED_METRICS or metric not in differences:
                    continue
                if metric not in arm_a or metric not in arm_b:
                    continue
                difference = differences[metric]
                rows.append(
                    {
                        "endpoint": endpoint_label,
                        "baseline_key": baseline,
                        "baseline": baseline_label,
                        "metric": metric,
                        "metric_family": (
                            "score" if metric in SCORE_METRICS else "ranking"
                        ),
                        "n_rows": result["n_rows"],
                        "n_groups": result["n_groups"],
                        "n_nodes": result["n_nodes_observed"],
                        "lr": arm_a[metric],
                        "baseline_value": arm_b[metric],
                        "difference": difference["point"],
                        "difference_lower": difference["lower"],
                        "difference_upper": difference["upper"],
                        "tail_mass_at_or_below_zero": difference[
                            "tail_mass_at_or_below_zero"
                        ],
                        "separates": separation(difference),
                        "duplicate_of": (
                            "precision_at_1" if metric == "hit_rate_at_1" else ""
                        ),
                    }
                )

    contract = {
        "analysis": "LOUGO@70 global-configuration LR versus registered similarity baselines",
        "computes_new_statistics": False,
        "source_artifact": str(artifact.relative_to(REPO_ROOT).as_posix()),
        "reference_arm": "global-configuration group-aware LR (56f957c2c612)",
        "baseline_arms": sources,
        "resampling_unit": "LOUGO@70 union group",
        "n_boot": n_boot,
        "dropped_metrics": sorted(DROPPED_METRICS),
        "dropped_metric_reason": (
            "threshold-based coverage compares an LR probability with a "
            "similarity score at a common 0.5 cut; the score semantics are "
            "not commensurate across these families"
        ),
        "identical_metrics": {
            "hit_rate_at_1": "equals precision_at_1 by construction"
        },
        "separation_rule": (
            "nominal paired 95% union-group-bootstrap interval excluding zero; "
            "no multiplicity adjustment across the reported metrics"
        ),
    }
    return rows, contract


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> int:
    args = parse_args()
    rows, contract = build_rows(args.artifact)
    tsv = write_tsv(args.output.with_suffix(".tsv"), rows)
    contract["n_rows_emitted"] = len(rows)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {tsv}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
