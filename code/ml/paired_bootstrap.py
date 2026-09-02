#!/usr/bin/env python3
"""
paired_bootstrap.py

Paired group-bootstrap intervals for a method difference, computed from saved
out-of-fold score matrices.

Nothing is refit here. Both arms already exist on disk as full score matrices
over the same enzymes and the same label space, produced under the same fold
structure, so a comparison such as ESMC versus MMseqs2 or matched ESM3 E versus
FL versus E-FL is an aggregation, not a compute job.

The script refuses to proceed unless the two artifacts agree on enzyme order and
node order. An unmatched comparison is the specific failure the reviewers
objected to, and silently intersecting on the way past would reproduce it.

Levels are reported separately. A macro average pooled over class, superclass
and pathway nodes mixes three prediction resolutions and counts one chemical
branch several times through ancestor closure; class and superclass are the
co-primary resolution endpoints and pathway is secondary, never summed into a
cross-level headline.

For every declared resolution it reports absolute intervals for both arms and
paired intervals for macro- and micro-AUPR, ranking metrics, and coverage.  The
acceptor report additionally carries paired hierarchical precision/recall/F1
intervals over all levels, without emitting a pooled cross-level AUPR.

Usage:

python code/ml/paired_bootstrap.py \
--run-dir data/ml/results/<method-config-hash> \
--baseline data/ml/eval/transfer_baseline_predictions_acceptor_regime2_union_0.7.npz \
--task acceptor \
--out data/ml/eval/paired_bootstrap_acceptor_<method-config-hash>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import group_bootstrap_metrics  # noqa: E402

LEVELS = ("class", "superclass", "pathway")


def relative_path(path: Path) -> str:
    """Path relative to the repo root, for the manifest. Absolute if outside."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def load_scores(path: Path, score_field: str = "auto") -> Dict[str, Any]:
    """Read a prediction npz into enzyme ids, node names, truth and scores."""
    data = np.load(path, allow_pickle=True)
    missing = {"enzyme_ids", "node_names", "y_true", "y_score"} - set(data.keys())
    if missing:
        raise SystemExit(f"{path} is missing arrays: {sorted(missing)}")
    if score_field == "auto":
        # Charter amendment 2026-08-08: paired comparisons are rank-based, so
        # they read the direct out-of-fold scores. ``y_report`` carries
        # fold-local Platt intercepts that are not on one scale across the 52
        # outer folds, which reorders rows from different folds. Ask for it
        # explicitly if you are comparing calibrated decision behaviour.
        selected = "y_score"
    else:
        selected = score_field
    if selected not in data:
        raise SystemExit(
            f"{path} has no score field {selected!r}; available: {sorted(data.keys())}"
        )
    return {
        "enzyme_ids": [str(x) for x in data["enzyme_ids"]],
        "node_names": [str(x) for x in data["node_names"]],
        "y_true": np.asarray(data["y_true"], dtype=int),
        "y_score": np.asarray(data[selected], dtype=float),
        "score_field": selected,
    }


def require_matched(a: Dict[str, Any], b: Dict[str, Any], a_path: Path, b_path: Path):
    """Fail loudly if the two arms are not on identical enzymes and nodes."""
    if a["enzyme_ids"] != b["enzyme_ids"]:
        raise SystemExit(
            f"enzyme sets differ between {a_path} ({len(a['enzyme_ids'])}) and "
            f"{b_path} ({len(b['enzyme_ids'])}). Regenerate the baseline on the "
            "matching regime rather than intersecting here."
        )
    if a["node_names"] != b["node_names"]:
        raise SystemExit(f"node sets differ between {a_path} and {b_path}.")
    if not np.array_equal(a["y_true"], b["y_true"]):
        raise SystemExit(
            f"label matrices differ between {a_path} and {b_path}; the two arms "
            "are not scoring the same truth."
        )


def load_groups(run_dir: Path, enzyme_ids: Sequence[str]) -> np.ndarray:
    """Read groups.tsv from the run directory, ordered to match the score rows."""
    path = run_dir / "groups.tsv"
    if not path.exists():
        raise SystemExit(f"no groups.tsv in {run_dir}; cannot resample by group.")
    mapping: Dict[str, str] = {}
    with path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if header[:2] != ["enzyme_id", "group"]:
            raise SystemExit(f"unexpected groups.tsv header in {run_dir}: {header}")
        for line in handle:
            if not line.strip():
                continue
            enzyme, group = line.rstrip("\n").split("\t")[:2]
            mapping[enzyme] = group
    unmapped = [e for e in enzyme_ids if e not in mapping]
    if unmapped:
        raise SystemExit(
            f"{len(unmapped)} enzymes have no group assignment, e.g. {unmapped[:3]}"
        )
    return np.array([mapping[e] for e in enzyme_ids])


def columns_for_level(node_names: Sequence[str], level: str) -> List[int]:
    return [j for j, name in enumerate(node_names) if name.startswith(level + "::")]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Charter-aligned paired group-bootstrap metric intervals."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory holding predictions_<task>.npz and groups.tsv.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Baseline prediction npz, on the matching split regime.",
    )
    parser.add_argument("--task", default="acceptor", choices=("acceptor", "donor"))
    parser.add_argument(
        "--levels",
        nargs="+",
        default=list(LEVELS),
        help="Ontology levels to report separately (acceptor only).",
    )
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument(
        "--bootstrap-jobs",
        type=int,
        default=1,
        help="parallel workers for independent group-bootstrap draws",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help=(
            "explicit PCG64 seed for the one group-bootstrap draw stream "
            "shared by both arms (default: 0)"
        ),
    )
    parser.add_argument(
        "--run-score-field",
        default="auto",
        help="Score array in the run artifact (default: y_score, the direct "
        "out-of-fold field the charter assigns to rank-based metrics).",
    )
    parser.add_argument(
        "--baseline-score-field",
        default="y_score",
        help="Score array in the baseline artifact.",
    )
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 3])
    parser.add_argument(
        "--skip-hierarchy",
        action="store_true",
        help=(
            "Do not compute hierarchical PRF. Use this for direct/raw score "
            "comparisons: the charter assigns hierarchy metrics to the "
            "calibrated branch, with metric-only ancestor expansion."
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    run_npz = args.run_dir / f"predictions_{args.task}.npz"
    arm_a = load_scores(run_npz, args.run_score_field)
    arm_b = load_scores(args.baseline, args.baseline_score_field)
    require_matched(arm_a, arm_b, run_npz, args.baseline)

    groups = load_groups(args.run_dir, arm_a["enzyme_ids"])
    node_names = arm_a["node_names"]

    selections: Dict[str, List[int]] = {}
    if args.task == "acceptor":
        for level in args.levels:
            columns = columns_for_level(node_names, level)
            if columns:
                selections[level] = columns
    else:
        selections["all"] = list(range(len(node_names)))

    results: Dict[str, Any] = {}
    for name, columns in selections.items():
        print(f"[bootstrap] {name}: {len(columns)} nodes", flush=True)
        report = group_bootstrap_metrics(
            arm_a["y_true"],
            arm_a["y_score"],
            groups,
            columns,
            Y_score_b=arm_b["y_score"],
            node_names=node_names,
            k_values=args.k_values,
            n_boot=args.n_boot,
            alpha=args.alpha,
            random_state=args.seed,
            n_jobs=args.bootstrap_jobs,
        )
        report["observed_nodes"] = [
            node_names[j] for j in report.pop("observed_columns")
        ]
        report["excluded_incomplete_nodes"] = [
            node_names[j] for j in report.pop("excluded_incomplete_columns")
        ]
        if "macro_degeneracy" in report:
            report["macro_degeneracy"]["node_retention"] = {
                node_names[int(j)]: value
                for j, value in report["macro_degeneracy"]["node_retention"].items()
            }
        results[name] = report
        delta = report.get("difference_a_minus_b", {}).get("macro_aupr", {})
        print(
            f"           macro delta={delta.get('point')} "
            f"[{delta.get('lower')}, {delta.get('upper')}] "
            f"micro delta="
            f"{report.get('difference_a_minus_b', {}).get('micro_aupr', {}).get('point')}",
            flush=True,
        )

    if args.task == "acceptor" and not args.skip_hierarchy:
        print("[bootstrap] hierarchy: all declared levels", flush=True)
        hierarchy = group_bootstrap_metrics(
            arm_a["y_true"],
            arm_a["y_score"],
            groups,
            list(range(len(node_names))),
            Y_score_b=arm_b["y_score"],
            node_names=node_names,
            include_resolution_metrics=False,
            include_hierarchical=True,
            n_boot=args.n_boot,
            alpha=args.alpha,
            random_state=args.seed,
            n_jobs=args.bootstrap_jobs,
        )
        hierarchy["observed_nodes"] = [
            node_names[j] for j in hierarchy.pop("observed_columns")
        ]
        hierarchy["excluded_incomplete_nodes"] = [
            node_names[j] for j in hierarchy.pop("excluded_incomplete_columns")
        ]
        results["hierarchy_all_levels"] = hierarchy

    payload = {
        "task": args.task,
        "arm_a": relative_path(run_npz),
        "arm_b": relative_path(args.baseline),
        "arm_a_score_field": arm_a["score_field"],
        "arm_b_score_field": arm_b["score_field"],
        "resampling_unit": "evaluation group (groups.tsv)",
        "n_boot": args.n_boot,
        "alpha": args.alpha,
        "seed": args.seed,
        "matching_contract": {
            "same_enzyme_order": True,
            "same_node_order": True,
            "same_truth_matrix": True,
            "same_group_bootstrap_draws_for_both_arms": True,
            "same_per_draw_macro_node_set_for_both_arms": True,
            "input_mismatch_policy": "fail; never silently intersect",
        },
        "degenerate_node_rule": (
            "a single-class node in a draw is dropped from both arms for macro "
            "AUPR only; micro AUPR pools every declared complete node"
        ),
        "no_cross_level_aupr": True,
        "hierarchy_included": args.task == "acceptor" and not args.skip_hierarchy,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[bootstrap] wrote {args.out}")


if __name__ == "__main__":
    main()
