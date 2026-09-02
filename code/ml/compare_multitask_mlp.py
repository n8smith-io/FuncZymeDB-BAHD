#!/usr/bin/env python3
"""Paired seed-mean comparison of shared- and independent-head MLPs.

Both arms have ten complete LOUGO@70 OOF matrices on the same rows, labels and
union groups.  Every bootstrap draw resamples those groups once, evaluates all
ten matched seeds in both arms, and contrasts the two within the draw.  The
result is an interval for the difference between seed-mean estimands, not an
interval over ten seeds treated as independent biological observations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code" / "utils"))

from metrics import group_bootstrap_metrics, score_matrix_metric_suite  # noqa: E402
from provenance import write_json  # noqa: E402

SHARED_ARM = "esmc600m-layer35-multitask-mlp-d1_w256_relu"
INDEPENDENT_ARM = "esmc600m-layer35-mlp-d1_w256_relu"


def complete_runs(path: Path, arm: str) -> Dict[int, Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    runs = {
        int(row["seed"]): row
        for row in payload["runs"]
        if row["arm"] == arm and row["complete"]
    }
    if sorted(runs) != list(range(10)):
        raise SystemExit(f"{path}: {arm} does not have complete seeds 0--9")
    return runs


def load_prediction(
    results_dir: Path, run_hash: str, task: str
) -> Dict[str, Any]:
    path = results_dir / run_hash / f"predictions_{task}.npz"
    with np.load(path, allow_pickle=True) as data:
        return {
            "path": str(path.relative_to(REPO_ROOT)),
            "enzyme_ids": [str(value) for value in data["enzyme_ids"]],
            "node_names": [str(value) for value in data["node_names"]],
            "y_true": np.asarray(data["y_true"], dtype=int),
            "y_score": np.asarray(data["y_score"], dtype=float),
        }


def load_groups(path: Path, enzyme_ids: List[str]) -> np.ndarray:
    rows = path.read_text(encoding="utf-8").splitlines()
    if not rows or rows[0].split("\t")[:2] != ["enzyme_id", "group"]:
        raise SystemExit(f"unexpected group table: {path}")
    mapping = {
        fields[0]: fields[1]
        for fields in (row.split("\t") for row in rows[1:] if row.strip())
    }
    missing = [enzyme for enzyme in enzyme_ids if enzyme not in mapping]
    if missing:
        raise SystemExit(f"{path}: missing group assignments for {missing[:3]}")
    return np.asarray([mapping[enzyme] for enzyme in enzyme_ids])


def matched_stacks(
    shared_runs: Dict[int, Dict[str, Any]],
    independent_runs: Dict[int, Dict[str, Any]],
    results_dir: Path,
    task: str,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    reference = None
    shared_scores = []
    independent_scores = []
    sources = []
    for seed in range(10):
        shared = load_prediction(
            results_dir, shared_runs[seed]["config_hash"], task
        )
        independent = load_prediction(
            results_dir, independent_runs[seed]["config_hash"], task
        )
        for key in ("enzyme_ids", "node_names"):
            if shared[key] != independent[key]:
                raise SystemExit(f"seed {seed} {task}: {key} differ between arms")
        if not np.array_equal(shared["y_true"], independent["y_true"]):
            raise SystemExit(f"seed {seed} {task}: truth matrices differ")
        if reference is None:
            reference = shared
        else:
            for key in ("enzyme_ids", "node_names"):
                if shared[key] != reference[key]:
                    raise SystemExit(f"seed {seed} {task}: {key} differ across seeds")
            if not np.array_equal(shared["y_true"], reference["y_true"]):
                raise SystemExit(f"seed {seed} {task}: truth differs across seeds")
        shared_scores.append(shared["y_score"])
        independent_scores.append(independent["y_score"])
        sources.append(
            {
                "seed": seed,
                "shared_config_hash": shared_runs[seed]["config_hash"],
                "independent_config_hash": independent_runs[seed]["config_hash"],
            }
        )
    assert reference is not None
    return (
        reference,
        np.stack(shared_scores),
        np.stack(independent_scores),
        sources,
    )


def seed_difference_summary(
    truth: np.ndarray,
    shared: np.ndarray,
    independent: np.ndarray,
    columns: List[int],
) -> Dict[str, Any]:
    suites_a = [
        score_matrix_metric_suite(truth, scores, columns, k_values=[1, 3])
        for scores in shared
    ]
    suites_b = [
        score_matrix_metric_suite(truth, scores, columns, k_values=[1, 3])
        for scores in independent
    ]
    output: Dict[str, Any] = {}
    for metric in ("macro_aupr", "micro_aupr"):
        values = np.asarray(
            [a[metric] - b[metric] for a, b in zip(suites_a, suites_b)],
            dtype=float,
        )
        output[metric] = {
            "matched_seed_differences": values.tolist(),
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "shared_higher_seeds": int((values > 0).sum()),
            "n_seeds": int(values.size),
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shared-index",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/multitask_mlp_seed_sweep.json",
    )
    parser.add_argument(
        "--independent-index",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/seeded_panel.json",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=REPO_ROOT / "data/ml/results"
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/multitask_mlp_vs_independent_mlp.json",
    )
    args = parser.parse_args()

    shared_runs = complete_runs(args.shared_index, SHARED_ARM)
    independent_runs = complete_runs(args.independent_index, INDEPENDENT_ARM)
    report: Dict[str, Any] = {
        "comparison": "shared-trunk minus independent-head MLP",
        "status": (
            "exploratory; introduced after inspection of the fixed MLP panel"
        ),
        "shared_arm": SHARED_ARM,
        "independent_arm": INDEPENDENT_ARM,
        "estimand": "difference between ten-seed mean LOUGO@70 metrics",
        "resampling_unit": "52 persisted sequence/orthogroup union groups",
        "bootstrap_replicates": args.n_boot,
        "bootstrap_seed": 0,
        "tasks": {},
    }

    for task in ("acceptor", "donor"):
        reference, shared, independent, sources = matched_stacks(
            shared_runs, independent_runs, args.results_dir, task
        )
        first_hash = shared_runs[0]["config_hash"]
        groups = load_groups(
            args.results_dir / first_hash / "groups.tsv", reference["enzyme_ids"]
        )
        selections = (
            {
                level: [
                    j
                    for j, name in enumerate(reference["node_names"])
                    if name.startswith(level + "::")
                ]
                for level in ("class", "superclass", "pathway")
            }
            if task == "acceptor"
            else {"donor": list(range(len(reference["node_names"])))}
        )
        endpoints: Dict[str, Any] = {}
        for endpoint, columns in selections.items():
            print(f"[bootstrap] {task}/{endpoint}: {len(columns)} nodes", flush=True)
            bootstrap = group_bootstrap_metrics(
                reference["y_true"],
                shared,
                groups,
                columns,
                Y_score_b=independent,
                k_values=[1, 3],
                n_boot=args.n_boot,
                alpha=0.05,
                random_state=0,
                n_jobs=args.n_jobs,
            )
            bootstrap["observed_nodes"] = [
                reference["node_names"][j]
                for j in bootstrap.pop("observed_columns")
            ]
            bootstrap["excluded_incomplete_nodes"] = [
                reference["node_names"][j]
                for j in bootstrap.pop("excluded_incomplete_columns")
            ]
            endpoints[endpoint] = {
                "paired_seed_summary": seed_difference_summary(
                    reference["y_true"], shared, independent, columns
                ),
                "paired_group_bootstrap": bootstrap,
            }
        report["tasks"][task] = {
            "n_rows": len(reference["enzyme_ids"]),
            "n_groups": int(np.unique(groups).size),
            "sources": sources,
            "endpoints": endpoints,
        }

    write_json(report, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
