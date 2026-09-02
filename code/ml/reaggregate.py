#!/usr/bin/env python3
"""
reaggregate.py

Rebuild ``charter_report`` in existing result directories from the stored
prediction artifacts, without refitting anything.

Why this exists. The charter's 2026-08-08 amendment assigns every rank-based
and threshold-free endpoint metric (per-node AP, macro/micro/weighted AUPR,
AUROC, ranking at k) to the *direct* out-of-fold scores, and keeps the
cross-fitted calibrated branch for Brier, ECE and reliability,
threshold/coverage/selective-performance curves, and declared-threshold MCC.
Hierarchical PRF uses metric-only ancestor expansion after thresholding. Runs
completed before ``run.py`` was
brought in line computed their endpoints from ``y_report``. Under LOUGO@70 the
52 fold-local Platt intercepts are not on a common scale, so pooling them
reorders rows across folds and can invert discrimination the raw scores have --
on the frozen ESMC-600M arm, class-level macro AUROC reads 0.715 from
``y_score`` and 0.139 from ``y_report``.

Every input this needs is already persisted: ``predictions_<task>.npz`` holds
truth, raw scores, calibrated scores and the reportable-node mask, and
``groups.tsv`` holds the bootstrap resampling unit. Nothing is refit, so the
rebuilt numbers describe exactly the models that were already evaluated.

The calibrated-branch calibration summary, observed hierarchy-violation
diagnostic, and metric-only hierarchical PRF are recomputed from those saved
arrays. A bootstrap interval requires running this utility with the declared
number of bootstrap draws; it is not reconstructed from a point estimate.

Usage:
  python code/ml/reaggregate.py --all
  python code/ml/reaggregate.py --run-dir data/ml/results/3c69acd2cc96
  python code/ml/reaggregate.py --all --no-bootstrap        # fast preview
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibration as calib  # noqa: E402
from data import load_orthogroup_map, og_orphan_mask  # noqa: E402
from hierarchy import NPClassifierHierarchy  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_over_columns,
    group_bootstrap_metrics,
    node_metrics,
    score_matrix_metric_suite,
)
from provenance import write_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "data/ml/results"
TASKS = ("donor", "acceptor")
SUPPORT_BINS = (("2_to_4", 2, 4), ("5_to_9", 5, 9), ("10_plus", 10, None))

SCORE_FIELD_RULE = (
    "code/ml/methods.md score-field rule: per-node AP, macro/micro/"
    "weighted AUPR, AUROC and ranking at k are computed from direct "
    "out-of-fold scores. Brier, ECE and reliability, threshold/coverage/"
    "selective-performance curves, and declared-threshold MCC use independent "
    "cross-fitted calibrated scores. Hierarchical PRF expands thresholded "
    "prediction sets to unambiguous ancestors for the metric only."
)


def level_of(node_name: str) -> str:
    """`class::Flavonols` -> `class`. Donor nodes carry no prefix."""
    return node_name.split("::", 1)[0] if "::" in node_name else "donor"


def read_groups(run_dir: Path, enzyme_ids: Sequence[str]) -> np.ndarray:
    path = run_dir / "groups.tsv"
    mapping: Dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        header = handle.readline()
        if not header.startswith("enzyme_id"):
            raise SystemExit(f"{path}: unexpected header {header!r}")
        for line in handle:
            if not line.strip():
                continue
            enzyme, group = line.rstrip("\n").split("\t")
            mapping[enzyme] = group
    missing = [e for e in enzyme_ids if e not in mapping]
    if missing:
        raise SystemExit(
            f"{path} is missing {len(missing)} enzyme(s), e.g. {missing[:3]}"
        )
    return np.asarray([mapping[e] for e in enzyme_ids], dtype=object)


def rebuild_endpoint(
    *,
    truth: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    names: Sequence[str],
    columns: Sequence[int],
    status: str,
    groups: np.ndarray,
    k_values: Sequence[int],
    n_boot: int,
    alpha: float,
    seed: int,
    n_jobs: int,
) -> Dict[str, Any]:
    columns = list(columns)
    endpoint: Dict[str, Any] = {
        "status": status,
        "node_names": [names[j] for j in columns],
        **aggregate_over_columns(
            truth, raw, names, columns, threshold_metrics=False
        ),
        "per_node": {
            names[j]: node_metrics(
                truth[:, j], raw[:, j], threshold_metrics=False
            )
            for j in columns
        },
        "ranking": score_matrix_metric_suite(
            truth, raw, columns, k_values=k_values
        ),
    }

    positives = truth.sum(axis=0).astype(int)
    endpoint["support_strata"] = {}
    for name, lower, upper in SUPPORT_BINS:
        stratum = [
            j
            for j in columns
            if positives[j] >= lower and (upper is None or positives[j] <= upper)
        ]
        endpoint["support_strata"][name] = {
            "min_positives": lower,
            "max_positives": upper,
            "node_names": [names[j] for j in stratum],
            **aggregate_over_columns(
                truth, raw, names, stratum, threshold_metrics=False
            ),
        }

    endpoint["calibrated_decision"] = {
        "score_field": "y_calibrated_cross_fitted",
        "authoritative_for": (
            "declared-threshold MCC, coverage and selective performance; see "
            "payload.calibration for Brier, ECE and reliability"
        ),
        "per_node": {
            names[j]: {
                key: value
                for key, value in node_metrics(truth[:, j], calibrated[:, j]).items()
                if key.startswith("mcc")
            }
            for j in columns
        },
        **score_matrix_metric_suite(
            truth,
            calibrated,
            columns,
            k_values=k_values,
            include_resolution_metrics=False,
        ),
    }

    if n_boot > 0:
        bootstrap = group_bootstrap_metrics(
            truth,
            raw,
            groups,
            columns,
            node_names=names,
            k_values=k_values,
            n_boot=n_boot,
            alpha=alpha,
            random_state=seed,
            n_jobs=n_jobs,
        )
        bootstrap["node_retention"] = {
            names[int(j)]: value
            for j, value in bootstrap.get("macro_degeneracy", {})
            .get("node_retention", {})
            .items()
        }
        endpoint["group_bootstrap"] = bootstrap
    return endpoint


def reaggregate_task(
    run_dir: Path,
    task: str,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    n_jobs: int,
) -> Optional[Dict[str, Any]]:
    npz_path = run_dir / f"predictions_{task}.npz"
    metrics_path = run_dir / f"metrics_{task}.json"
    if not npz_path.exists() or not metrics_path.exists():
        return None

    data = np.load(npz_path, allow_pickle=True)
    if "y_calibrated_cross_fitted" not in data and "y_report" not in data:
        # No calibrated branch was ever written, so nothing was misrouted.
        return None

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    existing = payload.get("charter_report") or {}
    if not existing.get("endpoints"):
        return None

    all_names = [str(x) for x in data["node_names"]]
    enzyme_ids = [str(x) for x in data["enzyme_ids"]]
    Y_true = np.asarray(data["y_true"], dtype=int)
    Y_raw = np.asarray(data["y_score"], dtype=float)
    calibrated_key = (
        "y_calibrated_cross_fitted"
        if "y_calibrated_cross_fitted" in data
        else "y_report"
    )
    Y_cal = np.asarray(data[calibrated_key], dtype=float)

    reportable = (
        np.asarray(data["reportable_node_mask"], dtype=bool)
        if "reportable_node_mask" in data
        else ~np.isnan(Y_raw).any(axis=0)
    )
    report_columns = np.flatnonzero(reportable).tolist()
    if not report_columns:
        return None
    names = [all_names[j] for j in report_columns]
    truth = Y_true[:, report_columns]
    raw = Y_raw[:, report_columns]
    calibrated = Y_cal[:, report_columns]
    if np.isnan(raw).any() or np.isnan(calibrated).any():
        raise SystemExit(
            f"{run_dir.name}/{task}: reportable columns contain NaN; refusing "
            "to rebuild a partially scored endpoint."
        )

    groups = read_groups(run_dir, enzyme_ids)
    k_values = [1, 3]
    if task == "acceptor":
        descendants = NPClassifierHierarchy.from_path().descendant_map(names)
        ancestors = {
            name: {
                ancestor
                for ancestor, children in descendants.items()
                if name in children
            }
            for name in names
        }
    else:
        descendants = {name: set() for name in names}
        ancestors = {name: set() for name in names}

    endpoints: Dict[str, Any] = {}
    for level, old in existing["endpoints"].items():
        columns = [names.index(n) for n in old["node_names"] if n in names]
        if not columns:
            continue
        endpoints[level] = rebuild_endpoint(
            truth=truth,
            raw=raw,
            calibrated=calibrated,
            names=names,
            columns=columns,
            status=old.get("status", "separate_task"),
            groups=groups,
            k_values=k_values,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
            n_jobs=n_jobs,
        )

    rebuilt = dict(existing)
    rebuilt["score_field"] = "y_score"
    rebuilt["calibrated_score_field"] = calibrated_key
    rebuilt["score_field_rule"] = SCORE_FIELD_RULE
    rebuilt["processing_order"] = (
        "direct OOF scores -> rank endpoints; direct OOF scores -> cross-fitted "
        "per-node Platt -> independent calibrated decision endpoints; "
        "thresholded calls -> metric-only unambiguous-ancestor expansion -> "
        "hierarchical PRF"
    )
    rebuilt["endpoints"] = endpoints
    rebuilt["rebuilt_by"] = {
        "tool": "code/ml/reaggregate.py",
        "from_artifacts": [f"predictions_{task}.npz", "groups.tsv"],
        "refit": False,
        "note": (
            "Endpoints recomputed from stored scores; no model was refit. The "
            "Calibration and hierarchical blocks were recomputed from stored "
            "cross-fitted scores; no model was refit."
        ),
    }

    calibration_block = dict(payload.get("calibration") or {})
    for key in ("ece_before_rollup", "ece_after_rollup", "rollup_violations"):
        calibration_block.pop(key, None)
    calibration_block.update(
        {
            "cross_fitted_ece": calib.expected_calibration_error(truth, calibrated)["ece"],
            "hierarchy_score_violations": calib.rollup_violation_rate(
                calibrated, names, descendants
            ),
            "reliability_by_prevalence": calib.reliability_by_prevalence(
                truth, calibrated, names
            ),
            "brier": calib.brier_scores(truth, calibrated, names),
            "threshold_sweep": calib.threshold_sweep(truth, calibrated),
            "hierarchy_interpretation": (
                "Pre-threshold score-order violations are an observed coherence "
                "diagnostic. Scores are not modified to enforce the hierarchy."
            ),
        }
    )
    payload["calibration"] = calibration_block

    hierarchy = score_matrix_metric_suite(
        truth,
        calibrated,
        list(range(len(names))),
        node_names=names,
        hierarchy_ancestors=ancestors,
        include_resolution_metrics=False,
        include_hierarchical=(task == "acceptor"),
    )
    hierarchy_block = dict(rebuilt.get("hierarchical") or {})
    hierarchy_block.pop("group_bootstrap", None)
    hierarchy_block.update(hierarchy)
    hierarchy_block["prediction_set_policy"] = (
        "threshold independent node calls, then add unambiguous ancestors for "
        "this metric only"
    )
    if task == "acceptor" and n_boot > 0:
        hierarchy_block["group_bootstrap"] = group_bootstrap_metrics(
            truth,
            calibrated,
            groups,
            list(range(len(names))),
            node_names=names,
            hierarchy_ancestors=ancestors,
            include_resolution_metrics=False,
            include_hierarchical=True,
            n_boot=n_boot,
            alpha=alpha,
            random_state=seed,
            n_jobs=n_jobs,
        )
    rebuilt["hierarchical"] = hierarchy_block

    # Named subsets are rank diagnostics, so they move to the raw field too.
    if existing.get("subsets"):
        subsets: Dict[str, Any] = {}
        for subset_name, subset in existing["subsets"].items():
            rebuilt_subset = {
                k: v for k, v in subset.items() if k != "endpoints"
            }
            rows = _subset_rows(run_dir, subset_name, enzyme_ids)
            rebuilt_subset["endpoints"] = {}
            for level, endpoint in endpoints.items():
                columns = [names.index(n) for n in endpoint["node_names"]]
                rebuilt_subset["endpoints"][level] = score_matrix_metric_suite(
                    truth, raw, columns, rows=rows, k_values=k_values
                )
            subsets[subset_name] = rebuilt_subset
        rebuilt["subsets"] = subsets

    payload["charter_report"] = rebuilt
    payload["raw_score_diagnostic"] = {
        "stage": "direct out-of-fold node scores before calibration",
        "interpretation": (
            "Pooled over the full label space, so it crosses resolutions and "
            "is a diagnostic only. The charter endpoints are computed per "
            "resolution from this same direct score field."
        ),
    }
    write_json(payload, metrics_path)
    return rebuilt


def _subset_rows(
    run_dir: Path, subset_name: str, enzyme_ids: Sequence[str]
) -> np.ndarray:
    """Recover the og_orphan / og_supported row masks.

    The masks are not persisted, so they are rederived exactly as the original
    run derived them: from the OG-annotated snapshot the manifest pins, which
    is the same assignment FuncPred-OG serves from.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    og_db = (manifest.get("config") or {}).get("data", {}).get("og_db")
    if not og_db:
        raise SystemExit(f"{run_dir.name}: manifest records no data.og_db")
    mapping = load_orthogroup_map(REPO_ROOT / og_db)
    orthogroups = [mapping.get(eid, "NA") for eid in enzyme_ids]
    mask = og_orphan_mask(list(enzyme_ids), orthogroups)
    return np.flatnonzero(mask if subset_name == "og_orphan" else ~mask)


def rewrite_summary(run_dir: Path) -> None:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for task in TASKS:
        metrics_path = run_dir / f"metrics_{task}.json"
        if task not in summary or not metrics_path.exists():
            continue
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        endpoints = (payload.get("charter_report") or {}).get("endpoints") or {}
        summary[task]["endpoints"] = {
            level: {
                "status": endpoint["status"],
                "n_nodes": endpoint.get("n_nodes"),
                "macro_aupr": endpoint.get("macro_aupr"),
                "macro_aupr_baseline": endpoint.get("macro_aupr_baseline"),
                "micro_aupr": endpoint.get("micro_aupr"),
                "micro_aupr_baseline": endpoint.get("micro_aupr_baseline"),
            }
            for level, endpoint in endpoints.items()
        }
        summary[task]["score_field"] = "y_score"
        subsets = (payload.get("charter_report") or {}).get("subsets")
        if subsets:
            summary[task]["subsets"] = subsets
    write_json(summary, summary_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--backup-suffix",
        default=".pre_amendment",
        help="Suffix for a one-time copy of each rewritten file; empty to skip.",
    )
    args = parser.parse_args()

    if args.all:
        run_dirs = sorted(
            d
            for d in args.results_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name != "slurm"
        )
    else:
        run_dirs = list(args.run_dir)
    if not run_dirs:
        parser.error("pass --run-dir at least once, or --all")

    n_boot = 0 if args.no_bootstrap else args.n_boot
    rebuilt, skipped = 0, 0
    for run_dir in run_dirs:
        touched = False
        for task in TASKS:
            metrics_path = run_dir / f"metrics_{task}.json"
            summary_path = run_dir / "summary.json"
            if args.backup_suffix and metrics_path.exists():
                backup = metrics_path.with_suffix(
                    metrics_path.suffix + args.backup_suffix
                )
                if not backup.exists():
                    shutil.copy2(metrics_path, backup)
            result = reaggregate_task(
                run_dir,
                task,
                n_boot=n_boot,
                alpha=args.alpha,
                seed=args.seed,
                n_jobs=args.n_jobs,
            )
            if result is not None:
                touched = True
                levels = ", ".join(
                    f"{lvl} macroAUPR={ep.get('macro_aupr'):.4f}"
                    for lvl, ep in result["endpoints"].items()
                    if ep.get("macro_aupr") is not None
                )
                print(f"{run_dir.name} {task}: {levels}", flush=True)
        if touched:
            if args.backup_suffix and summary_path.exists():
                backup = summary_path.with_suffix(
                    summary_path.suffix + args.backup_suffix
                )
                if not backup.exists():
                    shutil.copy2(summary_path, backup)
            rewrite_summary(run_dir)
            rebuilt += 1
        else:
            skipped += 1
    print(f"\nrebuilt {rebuilt} run(s); skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
