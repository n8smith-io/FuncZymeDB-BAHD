#!/usr/bin/env python3
"""Materialize the conventional-Platt correction beside immutable old runs.

The source run is never edited.  Its bounded-probability/hard-target/L2 maps
are reproduced as an archived comparison arm, while the selected procedure is
one global method for every LR node: group-cross-fitted calibration of the LR
decision score with Platt's count-smoothed targets and an unpenalized
two-parameter sigmoid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sklearn

import calibration as calib
from global_lr_calibration import selective_bootstrap_curve
from metrics import GroupBootstrapDraws, make_group_bootstrap_draws
from provenance import write_json, write_rows_tsv
from splitters import FoldSet


TASKS = ("donor", "acceptor")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def endpoint_columns(node_names: Sequence[str], task: str) -> dict[str, list[int]]:
    levels = ("donor",) if task == "donor" else ("class", "superclass", "pathway")
    return {
        level: [
            index
            for index, node in enumerate(node_names)
            if ("donor" if task == "donor" else node.split("::", 1)[0]) == level
        ]
        for level in levels
    }


def calibrator_payload(calibrator: Any) -> dict[str, Any]:
    return {
        "coef": calibrator.coef,
        "intercept": calibrator.intercept,
        "fitted": calibrator.fitted,
        "n_positives": calibrator.n_positives,
        "n_negatives": getattr(calibrator, "n_negatives", None),
        "target_positive": getattr(calibrator, "target_positive", None),
        "target_negative": getattr(calibrator, "target_negative", None),
        "optimizer_iterations": getattr(calibrator, "optimizer_iterations", None),
        "optimizer_warning": getattr(calibrator, "optimizer_warning", ""),
        "reason": calibrator.reason,
    }


def add_grouped_selective_precision(
    comparison: dict[str, Any],
    Y_true: np.ndarray,
    probabilities: Mapping[str, np.ndarray],
    groups: np.ndarray,
    *,
    bootstrap_draws: GroupBootstrapDraws,
) -> None:
    thresholds = np.round(np.arange(0.1, 1.0, 0.1), 2)
    for name, values in probabilities.items():
        comparison["methods"][name]["group_bootstrap_selective_precision"] = (
            selective_bootstrap_curve(
                Y_true,
                values,
                groups,
                thresholds=thresholds,
                n_boot=bootstrap_draws.weights.shape[0],
                # Identical group draws across methods make the sensitivity
                # comparison paired rather than adding bootstrap noise.
                seed=int(bootstrap_draws.provenance["seed"]),
                bootstrap_draws=bootstrap_draws,
            )
        )


def positive_slope_ranking_audit(
    Y_true: np.ndarray,
    Y_probability: np.ndarray,
    node_names: Sequence[str],
    calibrators: Mapping[str, Any],
    groups: np.ndarray,
    *,
    task: str,
    thresholds: Sequence[float] = (0.5, 0.7),
    n_boot: int,
    seed: int,
    bootstrap_draws: GroupBootstrapDraws | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit threshold behavior only for deployable positive-slope maps.

    The full-OOF map is the map applied to genuinely new candidates. Its slope
    sign determines whether calibration preserves or reverses the base LR's
    within-node ordering. Cross-fitted probabilities remain the honest source
    for the descriptive threshold results below.
    """
    Y_true = np.asarray(Y_true, dtype=int)
    Y_probability = np.asarray(Y_probability, dtype=float)
    groups = np.asarray(groups)
    if Y_true.shape != Y_probability.shape:
        raise ValueError("truth and calibrated probability matrices disagree")
    if Y_true.shape[1] != len(node_names) or Y_true.shape[0] != len(groups):
        raise ValueError("nodes, rows, truth, and groups disagree")

    threshold_values = [float(value) for value in thresholds]
    nodes: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    for column, node in enumerate(node_names):
        calibrator = calibrators[node]
        coef = float(calibrator.coef)
        fitted = bool(calibrator.fitted)
        eligible = fitted and np.isfinite(coef) and coef > 0
        if not fitted:
            status = "excluded_unfitted"
        elif not np.isfinite(coef):
            status = "excluded_nonfinite_slope"
        elif coef <= 0:
            status = "excluded_nonpositive_slope"
        else:
            status = "positive_slope_rank_preserving"

        endpoint = "donor" if task == "donor" else node.split("::", 1)[0]
        node_payload: dict[str, Any] = {
            "node": node,
            "endpoint": endpoint,
            "full_oof_platt_slope": coef,
            "calibrator_fitted": fitted,
            "eligible_for_positive_direction_ranking": eligible,
            "status": status,
            "n_recorded_positives": int(Y_true[:, column].sum()),
            "threshold_results": [],
        }
        if eligible:
            truth = Y_true[:, [column]]
            probability = Y_probability[:, [column]]
            curve = selective_bootstrap_curve(
                truth,
                probability,
                groups,
                thresholds=threshold_values,
                n_boot=n_boot,
                seed=seed,
                bootstrap_draws=bootstrap_draws,
            )
            for result in curve:
                threshold = float(result["threshold"])
                called = probability[:, 0] >= threshold
                recorded_positive = called & (truth[:, 0] == 1)
                enriched = {
                    **result,
                    "n_called_rows": int(called.sum()),
                    "n_call_groups": int(len(np.unique(groups[called]))),
                    "n_recorded_positive_calls": int(recorded_positive.sum()),
                    "n_recorded_positive_call_groups": int(
                        len(np.unique(groups[recorded_positive]))
                    ),
                    "n_calls_without_recorded_positive": int(
                        called.sum() - recorded_positive.sum()
                    ),
                    "mean_calibrated_score_among_calls": (
                        float(probability[called, 0].mean())
                        if called.any()
                        else None
                    ),
                }
                node_payload["threshold_results"].append(enriched)
                table_rows.append(
                    {
                        "task": task,
                        "endpoint": endpoint,
                        "node": node,
                        "full_oof_platt_slope": coef,
                        "threshold": threshold,
                        "n_calls": enriched["n_calls"],
                        "n_call_groups": enriched["n_call_groups"],
                        "n_recorded_positive_calls": enriched[
                            "n_recorded_positive_calls"
                        ],
                        "n_recorded_positive_call_groups": enriched[
                            "n_recorded_positive_call_groups"
                        ],
                        "precision_against_recorded_labels": enriched["precision"],
                        "group_bootstrap_precision_lower": enriched[
                            "precision_lower"
                        ],
                        "group_bootstrap_precision_upper": enriched[
                            "precision_upper"
                        ],
                        "coverage": enriched["coverage"],
                        "mean_calibrated_score_among_calls": enriched[
                            "mean_calibrated_score_among_calls"
                        ],
                    }
                )
        nodes.append(node_payload)

    endpoint_summary: dict[str, Any] = {}
    for endpoint in sorted({row["endpoint"] for row in nodes}):
        local = [row for row in nodes if row["endpoint"] == endpoint]
        endpoint_summary[endpoint] = {
            "n_nodes": len(local),
            "n_positive_slope_rank_preserving": sum(
                row["eligible_for_positive_direction_ranking"] for row in local
            ),
            "n_excluded": sum(
                not row["eligible_for_positive_direction_ranking"] for row in local
            ),
        }

    payload = {
        "task": task,
        "status": "descriptive_prospective_ranking_audit_not_annotation_validation",
        "eligibility_policy": "fitted full-OOF Platt slope > 0",
        "eligibility_interpretation": (
            "A positive slope strictly preserves the base LR within-node ranking; "
            "a negative slope strictly reverses it and is excluded from "
            "positive-direction candidate ranking. Slope sign alone does not "
            "establish useful discrimination, calibrated probabilities, a shared "
            "cross-label scale, or biological validity."
        ),
        "evaluation_scores": "group-cross-fitted calibrated probabilities",
        "target_semantics": (
            "A zero means no positive activity is recorded in the evaluation "
            "database; it is not proof that the enzyme lacks that activity."
        ),
        "threshold_status": "diagnostic_not_selected_operating_points",
        "thresholds": threshold_values,
        "group_bootstrap": {
            "procedure": "funcpred-group-bootstrap-v1",
            "resampling_unit": "persisted LOUGO@70 evaluation group",
            "n_groups": int(len(np.unique(groups))),
            "n_boot": int(n_boot),
            "seed": int(seed),
        },
        "endpoint_summary": endpoint_summary,
        "nodes": nodes,
    }
    return payload, table_rows


def run(
    source_run: Path,
    output_dir: Path,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> Path:
    source_run = source_run.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_path = source_run / "folds.json"
    source_manifest_path = source_run / "manifest.json"
    folds = FoldSet.from_json(folds_path)
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    task_summary: dict[str, Any] = {}
    bootstrap_draws = make_group_bootstrap_draws(
        folds.groups,
        n_boot=n_boot,
        random_state=seed,
        paired=True,
    )

    for task in TASKS:
        prediction_path = source_run / f"predictions_{task}.npz"
        with np.load(prediction_path, allow_pickle=True) as payload:
            enzyme_ids = np.asarray(payload["enzyme_ids"], dtype=object)
            node_names = [str(value) for value in payload["node_names"]]
            Y_true = np.asarray(payload["y_true"], dtype=int)
            Y_probability = np.asarray(payload["y_score"], dtype=float)

        Y_decision = calib.probability_to_logit(Y_probability)
        selected = calib.calibrate_cross_fitted_smoothed(
            Y_true, Y_decision, node_names, folds.as_cv()
        )
        legacy = calib.calibrate_cross_fitted(
            Y_true, Y_probability, node_names, folds.as_cv()
        )
        prevalence = calib.cross_fitted_prevalence(Y_true, folds.as_cv())
        method_probabilities = {
            "selected_smoothed_platt_decision": selected.Y_calibrated,
            "legacy_probability_l2": legacy.Y_calibrated,
            "cross_fitted_prevalence": prevalence,
        }

        all_comparison = calib.compare_calibration_methods(
            Y_true, method_probabilities
        )
        add_grouped_selective_precision(
            all_comparison,
            Y_true,
            method_probabilities,
            folds.groups,
            bootstrap_draws=bootstrap_draws,
        )
        by_endpoint: dict[str, Any] = {}
        for endpoint, columns in endpoint_columns(node_names, task).items():
            local = {
                name: values[:, columns]
                for name, values in method_probabilities.items()
            }
            comparison = calib.compare_calibration_methods(
                Y_true[:, columns], local
            )
            add_grouped_selective_precision(
                comparison,
                Y_true[:, columns],
                local,
                folds.groups,
                bootstrap_draws=bootstrap_draws,
            )
            by_endpoint[endpoint] = comparison

        selected_deployment = calib.deployment_calibration(
            Y_true,
            Y_decision,
            node_names,
            selected.calibrators,
            score_input="decision_function",
            uncalibrated_probability=Y_probability,
        )
        Y_selected_deployment = selected_deployment.pop("Y_deployment")
        legacy_deployment = calib.deployment_calibration(
            Y_true,
            Y_probability,
            node_names,
            legacy.calibrators,
            score_input="raw_probability",
            uncalibrated_probability=Y_probability,
        )
        Y_legacy_deployment = legacy_deployment.pop("Y_deployment")

        np.savez_compressed(
            output_dir / f"calibrated_{task}.npz",
            enzyme_ids=enzyme_ids,
            node_names=np.asarray(node_names, dtype=object),
            y_true=Y_true,
            y_direct_probability=Y_probability,
            y_decision_score=Y_decision,
            y_selected_cross_fitted=selected.Y_calibrated,
            y_legacy_probability_l2_cross_fitted=legacy.Y_calibrated,
            y_cross_fitted_prevalence=prevalence,
            y_selected_deployment=Y_selected_deployment,
            y_legacy_probability_l2_deployment=Y_legacy_deployment,
        )
        write_json(
            {
                "task": task,
                "status": "selected_global_calibration_procedure",
                "source_run": str(source_run),
                "source_predictions_sha256": sha256_file(prediction_path),
                "node_names": node_names,
                "method": "platt_smoothed_targets_unpenalized",
                "score_input": "decision_function",
                "target_encoding": "t+=(N+ + 1)/(N+ + 2); t-=1/(N- + 2)",
                "penalty": "none (sklearn LogisticRegression C=infinity)",
                "optimizer": "sklearn LogisticRegression lbfgs",
                "cross_fitted_fit_diagnostics": selected.diagnostics,
                "calibrators": {
                    name: calibrator_payload(selected.calibrators[name])
                    for name in node_names
                },
                "transform": (
                    "p = 1 / (1 + exp(-(coef * decision_score + intercept)))"
                ),
                "deployment_diagnostics": selected_deployment,
            },
            output_dir / f"calibrators_{task}.json",
        )
        write_json(
            {
                "task": task,
                "status": "archived_legacy_comparison_only",
                "source_run": str(source_run),
                "source_predictions_sha256": sha256_file(prediction_path),
                "node_names": node_names,
                "method": "hard_target_probability_l2_sigmoid",
                "score_input": "raw_probability",
                "target_encoding": "hard binary 0/1",
                "penalty": "L2 C=1 (sklearn historical default)",
                "calibrators": {
                    name: calibrator_payload(legacy.calibrators[name])
                    for name in node_names
                },
                "deployment_diagnostics": legacy_deployment,
            },
            output_dir / f"calibrators_{task}_legacy_probability_l2.json",
        )
        comparison_payload = {
            "task": task,
            "selected_method": "selected_smoothed_platt_decision",
            "selection_scope": "global across all nodes; never selected per label",
            "comparison_role": (
                "transparent sensitivity analysis; conventional formulation was "
                "chosen by method, not endpoint-wise metric cherry-picking"
            ),
            "group_bootstrap": {
                "procedure": "funcpred-group-bootstrap-v1",
                "resampling_unit": "persisted LOUGO@70 evaluation group",
                "n_groups": int(len(np.unique(folds.groups))),
                "n_boot": int(n_boot),
                "seed": int(seed),
                "bootstrap_provenance": bootstrap_draws.provenance,
            },
            "all_nodes": all_comparison,
            "by_endpoint": by_endpoint,
        }
        write_json(
            comparison_payload,
            output_dir / f"calibration_comparison_{task}.json",
        )
        ranking_audit, ranking_rows = positive_slope_ranking_audit(
            Y_true,
            selected.Y_calibrated,
            node_names,
            selected.calibrators,
            folds.groups,
            task=task,
            n_boot=n_boot,
            seed=seed,
            bootstrap_draws=bootstrap_draws,
        )
        write_json(
            ranking_audit,
            output_dir / f"positive_slope_ranking_audit_{task}.json",
        )
        write_rows_tsv(
            ranking_rows,
            output_dir / f"positive_slope_ranking_audit_{task}.tsv",
        )
        task_summary[task] = {
            "n_nodes": len(node_names),
            "n_selected_positive_slopes": sum(
                value.fitted and value.coef > 0
                for value in selected.calibrators.values()
            ),
            "n_legacy_positive_slopes": sum(
                value.fitted and value.coef > 0
                for value in legacy.calibrators.values()
            ),
            "comparison": f"calibration_comparison_{task}.json",
            "selected_calibrators": f"calibrators_{task}.json",
            "legacy_archive": f"calibrators_{task}_legacy_probability_l2.json",
            "positive_slope_ranking_audit": (
                f"positive_slope_ranking_audit_{task}.json"
            ),
            "positive_slope_ranking_table": (
                f"positive_slope_ranking_audit_{task}.tsv"
            ),
        }

    write_json(
        {
            "status": "calibration_method_corrected_not_candidate_release",
            "source_run": str(source_run),
            "source_manifest_sha256": sha256_file(source_manifest_path),
            "source_config_hash": source_manifest.get("config_hash"),
            "folds_sha256": sha256_file(folds_path),
            "sklearn_version": sklearn.__version__,
            "selected_method": (
                "group-cross-fitted Platt calibration on LR decision scores; "
                "count-smoothed targets; unpenalized two-parameter sigmoid"
            ),
            "selection_scope": "one method for all donor and acceptor nodes",
            "frozen_estimator_policy": (
                "FrozenEstimator is allowed only with a calibration set disjoint "
                "from estimator fitting. It is not used to calibrate an all-data "
                "estimator on its own training rows."
            ),
            "historical_artifacts": (
                "immutable; bounded-probability/hard-target/L2 maps are copied "
                "only into explicitly named legacy comparison files"
            ),
            "tasks": task_summary,
        },
        output_dir / "manifest.json",
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = run(
        args.source_run,
        args.output_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
