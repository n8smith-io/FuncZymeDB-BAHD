#!/usr/bin/env python3
"""Calibration diagnostics for global-configuration LR OOF scores.

Calibration remains useful for describing score behaviour, but it is not a
post-evaluation promotion gate and it does not choose a confidence threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import calibration as calib  # noqa: E402
from global_configuration_lr import (  # noqa: E402
    _load_spaces_and_folds,
    load_config,
    validate_acceptance_gate,
)
from hierarchy import NPClassifierHierarchy, split_node_key  # noqa: E402
from metrics import GroupBootstrapDraws, make_group_bootstrap_draws  # noqa: E402
from provenance import config_hash, write_json  # noqa: E402
from splitters import FoldSet  # noqa: E402


def reliability_group_support(
    Y_prob: np.ndarray, groups: np.ndarray, *, n_bins: int = 10
) -> list[Dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        mask = (
            (Y_prob > low) & (Y_prob <= high)
            if index
            else (Y_prob >= low) & (Y_prob <= high)
        )
        enzyme_rows = np.flatnonzero(mask.any(axis=1))
        rows.append(
            {
                "bin_lower": float(low),
                "bin_upper": float(high),
                "n_cells": int(mask.sum()),
                "n_enzymes": int(len(enzyme_rows)),
                "n_union_groups": int(len(np.unique(groups[enzyme_rows]))),
            }
        )
    return rows


def selective_bootstrap_curve(
    Y_true: np.ndarray,
    Y_prob: np.ndarray,
    groups: np.ndarray,
    *,
    thresholds: Sequence[float],
    n_boot: int,
    seed: int,
    bootstrap_draws: GroupBootstrapDraws | None = None,
) -> list[Dict[str, Any]]:
    draws = bootstrap_draws or make_group_bootstrap_draws(
        groups, n_boot=n_boot, random_state=seed
    )
    unique_groups, expected_index = np.unique(groups, return_inverse=True)
    if (
        draws.weights.shape[0] != n_boot
        or draws.provenance.get("seed") != seed
        or not np.array_equal(draws.unique_groups, unique_groups)
        or not np.array_equal(draws.group_index, expected_index)
    ):
        raise ValueError("bootstrap_draws do not match groups or n_boot")
    weights = draws.weights
    group_index = {group: i for i, group in enumerate(unique_groups)}

    n_rows_by_group = np.zeros(len(unique_groups), dtype=int)
    for group, index in group_index.items():
        n_rows_by_group[index] = int(np.sum(groups == group))
    boot_n_rows = weights @ n_rows_by_group

    curve = []
    for threshold in thresholds:
        predicted = Y_prob >= threshold
        true_calls = predicted & (Y_true == 1)
        calls_by_group = np.zeros(len(unique_groups), dtype=int)
        tp_by_group = np.zeros(len(unique_groups), dtype=int)
        covered_by_group = np.zeros(len(unique_groups), dtype=int)
        for group, index in group_index.items():
            rows = groups == group
            calls_by_group[index] = int(predicted[rows].sum())
            tp_by_group[index] = int(true_calls[rows].sum())
            covered_by_group[index] = int(predicted[rows].any(axis=1).sum())
        boot_calls = weights @ calls_by_group
        boot_tp = weights @ tp_by_group
        boot_covered = weights @ covered_by_group
        finite = boot_calls > 0
        boot_precision = boot_tp[finite] / boot_calls[finite]
        boot_coverage = boot_covered / boot_n_rows
        n_calls = int(predicted.sum())
        n_tp = int(true_calls.sum())
        curve.append(
            {
                "threshold": float(threshold),
                "precision": float(n_tp / n_calls) if n_calls else None,
                "precision_lower": (
                    float(np.percentile(boot_precision, 2.5))
                    if len(boot_precision)
                    else None
                ),
                "precision_upper": (
                    float(np.percentile(boot_precision, 97.5))
                    if len(boot_precision)
                    else None
                ),
                "coverage": float(predicted.any(axis=1).mean()),
                "coverage_lower": float(np.percentile(boot_coverage, 2.5)),
                "coverage_upper": float(np.percentile(boot_coverage, 97.5)),
                "n_calls": n_calls,
                "n_true_calls": n_tp,
                "n_boot": int(n_boot),
            }
        )
    return curve


def unselected_threshold_summary(curve: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Make explicit that a diagnostic curve does not set an operating point."""
    return {
        "status": "not_selected",
        "reason": "thresholds_are_diagnostic_only_under_hypothesis_release_policy",
        "n_thresholds_evaluated": len(curve),
    }


def aggregate_brier_skill(
    Y_true: np.ndarray, Y_prob: np.ndarray, node_names: Sequence[str]
) -> Dict[str, Any]:
    by_node = calib.brier_scores(Y_true, Y_prob, node_names)
    brier = float(np.mean([row["brier"] for row in by_node.values()]))
    baseline = float(np.mean([row["brier_baseline"] for row in by_node.values()]))
    return {
        "mean_brier": brier,
        "mean_prevalence_baseline_brier": baseline,
        "aggregate_skill": 1.0 - brier / baseline,
        "n_nodes_nonpositive_skill": sum(
            row["skill"] is None or row["skill"] <= 0 for row in by_node.values()
        ),
        "by_node": by_node,
    }


def run(
    config: Mapping[str, Any],
    *,
    n_boot: int,
    bootstrap_seed: int = 0,
    prediction_dir: Path | None = None,
    output_dir: Path | None = None,
    output_prefix: str = "",
) -> Path:
    acceptance = validate_acceptance_gate(config)
    artifact_mode = prediction_dir is not None
    if artifact_mode:
        # Post-evaluation calibration must consume the exact saved OOF truth,
        # scores and fold assignments. Rebuilding labels from an edited
        # database would silently change the estimand.
        prediction_dir = Path(prediction_dir)
        output = Path(output_dir) if output_dir is not None else prediction_dir
        folds = FoldSet.from_json(prediction_dir / "folds.json")
        dataset = None
        spaces = None
    else:
        dataset, spaces, folds = _load_spaces_and_folds(config)
        output = Path(config["output_dir"]) / config_hash(dict(config))
        prediction_dir = output
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{output_prefix}_" if output_prefix else ""
    bootstrap_draws = make_group_bootstrap_draws(
        folds.groups,
        n_boot=n_boot,
        random_state=bootstrap_seed,
    )

    for task in ("donor", "acceptor"):
        with np.load(prediction_dir / f"predictions_{task}.npz", allow_pickle=True) as payload:
            Y_true = np.asarray(payload["y_true"], dtype=int)
            Y_score = np.asarray(payload["y_score"], dtype=float)
            node_names = [str(value) for value in payload["node_names"]]
            enzyme_ids = np.asarray(payload["enzyme_ids"], dtype=object)
        if Y_true.shape != Y_score.shape or Y_true.shape[0] != folds.groups.size:
            raise ValueError(f"{task}: saved scores, truth and folds disagree")
        if artifact_mode:
            if task == "acceptor":
                descendants_all = NPClassifierHierarchy.from_path().descendant_map(node_names)
                levels_all = [split_node_key(name)[0] for name in node_names]
            else:
                descendants_all = {name: set() for name in node_names}
                levels_all = ["donor"] * len(node_names)
        else:
            assert spaces is not None
            space = spaces[task]
            if node_names != space.node_names or not np.array_equal(Y_true, space.Y):
                raise ValueError(f"assembled {task} predictions do not match label space")
            descendants_all = space.descendants
            levels_all = space.levels

        legacy_calibrated = calib.calibrate_cross_fitted(
            Y_true, Y_score, node_names, folds.as_cv()
        )
        Y_decision = calib.probability_to_logit(Y_score)
        calibrated = calib.calibrate_cross_fitted_smoothed(
            Y_true, Y_decision, node_names, folds.as_cv()
        )
        prevalence_probability = calib.cross_fitted_prevalence(
            Y_true, folds.as_cv()
        )
        deployment = calib.deployment_calibration(
            Y_true,
            Y_decision,
            node_names,
            calibrated.calibrators,
            score_input="decision_function",
            uncalibrated_probability=Y_score,
        )
        deployment_scores = deployment.pop("Y_deployment")
        enabled = np.asarray(
            [
                calibrated.calibrators[name].fitted
                and calibrated.calibrators[name].coef > 0
                for name in node_names
            ],
            dtype=bool,
        )
        enabled_names = [node_names[index] for index in np.flatnonzero(enabled)]
        enabled_set = set(enabled_names)
        descendants = {
            name: {
                child
                for child in descendants_all.get(name, set())
                if child in enabled_set
            }
            for name in enabled_names
        }
        # Closure is evaluated, not imposed. Per-node calibration does not
        # license a maximum operation across parent and child score scales.
        report_prob = calibrated.Y_calibrated[:, enabled]
        hierarchy_violations = calib.rollup_violation_rate(
            report_prob, enabled_names, descendants
        )
        report_truth = Y_true[:, enabled]
        report_levels = [levels_all[index] for index in np.flatnonzero(enabled)]

        comparison = calib.compare_calibration_methods(
            Y_true,
            {
                "selected": calibrated.Y_calibrated,
                "legacy_probability_l2": legacy_calibrated.Y_calibrated,
                "cross_fitted_prevalence": prevalence_probability,
            },
        )

        endpoints = {}
        endpoint_names = ("donor",) if task == "donor" else ("class", "superclass", "pathway")
        for endpoint in endpoint_names:
            columns = (
                list(range(len(enabled_names)))
                if task == "donor"
                else [index for index, level in enumerate(report_levels) if level == endpoint]
            )
            names = [enabled_names[index] for index in columns]
            truth = report_truth[:, columns]
            probability = report_prob[:, columns]
            ece = calib.expected_calibration_error(truth, probability)
            brier = aggregate_brier_skill(truth, probability, names)
            curve = selective_bootstrap_curve(
                truth,
                probability,
                folds.groups,
                thresholds=np.round(np.arange(0.05, 1.0, 0.01), 2),
                n_boot=n_boot,
                seed=bootstrap_seed,
                bootstrap_draws=bootstrap_draws,
            )
            threshold = unselected_threshold_summary(curve)
            endpoints[endpoint] = {
                "n_enabled_nodes": len(columns),
                "enabled_nodes": names,
                "ece": ece,
                "brier": brier,
                "reliability_group_support": reliability_group_support(
                    probability, folds.groups
                ),
                "selected_threshold": threshold,
                "threshold_curve": curve,
            }

        np.savez_compressed(
            output / f"{stem}calibrated_{task}.npz",
            enzyme_ids=enzyme_ids,
            enabled_node_names=np.asarray(enabled_names, dtype=object),
            y_true=report_truth,
            y_direct=Y_score[:, enabled],
            y_calibration_score=Y_decision[:, enabled],
            y_cross_fitted=calibrated.Y_calibrated[:, enabled],
            y_cross_fitted_legacy_probability_l2=(
                legacy_calibrated.Y_calibrated[:, enabled]
            ),
            y_cross_fitted_prevalence=prevalence_probability[:, enabled],
            y_report=report_prob,
            y_deployment=deployment_scores[:, enabled],
        )
        write_json(
            {
                "task": task,
                "procedure_config_hash": config_hash(dict(config)),
                "prediction_artifact_hash": prediction_dir.name,
                "artifact_reaggregation": bool(artifact_mode),
                "acceptance_gate": {
                    key: acceptance[key] for key in ("path", "sha256")
                },
                "diagnostic_bootstrap": {
                    "procedure": "funcpred-group-bootstrap-v1",
                    "n_boot": int(n_boot),
                    "resampling_unit": "LOUGO@70 evaluation group",
                    "bootstrap_provenance": bootstrap_draws.provenance,
                },
                "calibration_diagnostics": calibrated.diagnostics,
                "calibration_method_comparison": {
                    "selected_method": (
                        "platt_smoothed_targets_unpenalized_decision_function"
                    ),
                    "selection_scope": (
                        "global across all nodes; no per-label method selection"
                    ),
                    "legacy_status": "archived comparison arm",
                    "all_nodes": comparison,
                },
                "deployment_calibration": deployment,
                "disabled_nonpositive_slope_nodes": [
                    node_names[index] for index in np.flatnonzero(~enabled)
                ],
                "hierarchy_score_violations": hierarchy_violations,
                "hierarchy_interpretation": (
                    "Pre-threshold score-order violations are an observed coherence "
                    "diagnostic. No ancestor score was modified."
                ),
                "endpoints": endpoints,
                "caveat": (
                    "Probabilities estimate reported activity under incomplete negatives, "
                    "not biochemical activity independent of annotation practice."
                ),
            },
            output / f"{stem}calibration_{task}.json",
        )
        if not output_prefix:
            write_json(
                {
                    "task": task,
                    "node_names": enabled_names,
                    "calibrators": {
                        name: {
                            "coef": calibrated.calibrators[name].coef,
                            "intercept": calibrated.calibrators[name].intercept,
                            "fitted": calibrated.calibrators[name].fitted,
                            "n_positives": calibrated.calibrators[name].n_positives,
                            "n_negatives": calibrated.calibrators[name].n_negatives,
                            "target_positive": calibrated.calibrators[
                                name
                            ].target_positive,
                            "target_negative": calibrated.calibrators[
                                name
                            ].target_negative,
                            "reason": calibrated.calibrators[name].reason,
                        }
                        for name in enabled_names
                    },
                    "score_input": "decision_function",
                    "target_encoding": (
                        "t+=(N+ + 1)/(N+ + 2); t-=1/(N- + 2)"
                    ),
                    "penalty": (
                        "none (sklearn LogisticRegression C=infinity)"
                    ),
                    "transform": (
                        "p = 1 / (1 + exp(-(coef * decision_score + intercept)))"
                    ),
                    "passthrough_rule": (
                        "fitted=false uses smoothed training prevalence"
                    ),
                    **{
                        key: value
                        for key, value in deployment.items()
                        if key != "per_node"
                    },
                },
                output / f"calibrators_{task}.json",
            )
            write_json(
                {
                    "task": task,
                    "status": "archived_legacy_comparison_only",
                    "node_names": list(node_names),
                    "score_input": "raw_probability",
                    "target_encoding": "hard binary 0/1",
                    "penalty": "L2 C=1 (sklearn historical default)",
                    "calibrators": {
                        name: {
                            "coef": legacy_calibrated.calibrators[name].coef,
                            "intercept": legacy_calibrated.calibrators[
                                name
                            ].intercept,
                            "fitted": legacy_calibrated.calibrators[name].fitted,
                            "n_positives": legacy_calibrated.calibrators[
                                name
                            ].n_positives,
                            "reason": legacy_calibrated.calibrators[name].reason,
                        }
                        for name in node_names
                    },
                },
                output / f"calibrators_{task}_legacy_probability_l2.json",
            )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="explicit PCG64 seed for diagnostic group-bootstrap curves (default: 0)",
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        help=(
            "saved OOF artifact to calibrate directly; avoids rebuilding labels "
            "from a later database state"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for regenerated calibration artifacts (defaults to --prediction-dir)",
    )
    parser.add_argument(
        "--output-prefix",
        default="",
        help="prefix for calibration artifacts when evaluating a comparator",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = run(
        load_config(args.config),
        n_boot=args.n_boot,
        bootstrap_seed=args.bootstrap_seed,
        prediction_dir=args.prediction_dir,
        output_dir=args.output_dir,
        output_prefix=args.output_prefix,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
