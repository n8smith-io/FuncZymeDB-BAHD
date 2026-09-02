#!/usr/bin/env python3
"""Build normalized LOUGO@70 tables and the hypothesis-release record."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import calibration as calib
from global_lr_calibration import aggregate_brier_skill
from hierarchy import NPClassifierHierarchy, split_node_key


def load(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def paired_result(path: Path, endpoint: str):
    result = load(path)["results"]
    key = "all" if endpoint == "donor" else endpoint
    return result[key]


def interval_decision(delta: dict) -> str:
    """Apply the frozen paired-95%-CI direction rule to one macro contrast."""
    interval = delta["macro_aupr"]
    if float(interval["lower"]) > 0.0:
        return "superior"
    if float(interval["upper"]) < 0.0:
        return "inferior"
    return "no_significant_difference"


def frozen_claim_audit(run_dir: Path, frozen_gate: dict) -> dict:
    """Re-evaluate every resolved gate claim from the regenerated reports."""
    resolved = frozen_gate["evaluation_reporting"]["resolved_claims"]
    checks = []
    donor_comparisons = {
        "global_configuration_lr_vs_mmseqs2": ("MMseqs2", "mmseqs2"),
        "global_configuration_lr_vs_foldseek": ("Foldseek", "foldseek"),
        "global_configuration_lr_vs_cosine_knn": ("cosine kNN", "knn"),
    }
    for claim, (label, stem) in donor_comparisons.items():
        report = paired_result(run_dir / f"paired_{stem}_donor.json", "donor")
        delta = report["difference_a_minus_b"]
        observed = interval_decision(delta)
        expected = str(resolved["donor"][claim])
        macro = delta["macro_aupr"]
        checks.append(
            {
                "claim": claim,
                "comparison": label,
                "endpoint": "donor",
                "expected": expected,
                "observed": observed,
                "matches_frozen_claim": observed == expected,
                "macro_delta": macro["point"],
                "macro_lower": macro["lower"],
                "macro_upper": macro["upper"],
            }
        )

    acceptor_expectations = {
        "class": str(resolved["acceptor_class"]),
        "superclass": str(resolved["acceptor_superclass"]),
        "pathway": str(resolved["acceptor_pathway"]),
    }
    for endpoint, expected in acceptor_expectations.items():
        expected_decision = (
            "no_significant_difference"
            if expected == "no_significant_difference_from_registered_baselines"
            else expected
        )
        for label, stem in (
            ("MMseqs2", "mmseqs2"),
            ("Foldseek", "foldseek"),
            ("cosine kNN", "knn"),
        ):
            report = paired_result(
                run_dir / f"paired_{stem}_acceptor.json", endpoint
            )
            delta = report["difference_a_minus_b"]
            observed = interval_decision(delta)
            macro = delta["macro_aupr"]
            checks.append(
                {
                    "claim": f"acceptor_{endpoint}_vs_{stem}",
                    "comparison": label,
                    "endpoint": endpoint,
                    "expected": expected,
                    "expected_interval_decision": expected_decision,
                    "observed": observed,
                    "matches_frozen_claim": observed == expected_decision,
                    "macro_delta": macro["point"],
                    "macro_lower": macro["lower"],
                    "macro_upper": macro["upper"],
                }
            )
    return {
        "rule": frozen_gate["evaluation_reporting"]["significant_difference_rule"],
        "all_resolved_claims_reproduced": all(
            row["matches_frozen_claim"] for row in checks
        ),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--procedure-config",
        type=Path,
        default=Path("code/ml/configs/global_configuration_lr_loogo.yaml"),
    )
    args = parser.parse_args()
    run_dir = args.run_dir

    metrics = {}
    for task in ("acceptor", "donor"):
        metrics.update(load(run_dir / f"metrics_{task}.json")["endpoints"])
    calibration = {
        task: load(run_dir / f"calibration_{task}.json")
        for task in ("acceptor", "donor")
    }
    with args.procedure_config.open(encoding="utf-8") as handle:
        current_procedure_config = yaml.safe_load(handle)
    gate_path = Path(current_procedure_config["acceptance_gate"]["path"])
    with gate_path.open(encoding="utf-8") as handle:
        frozen_gate = yaml.safe_load(handle)
    if frozen_gate.get("status") != "frozen":
        raise ValueError("global-configuration LR report requires a frozen acceptance gate")

    profile_rows = []
    for endpoint in ("class", "superclass", "pathway", "donor"):
        point = metrics[endpoint]
        absolute = paired_result(run_dir / f"paired_mmseqs2_{'donor' if endpoint == 'donor' else 'acceptor'}.json", endpoint)["arm_a"]
        cal_task = "donor" if endpoint == "donor" else "acceptor"
        calibrated = calibration[cal_task]["endpoints"][endpoint]
        threshold = calibrated["selected_threshold"]
        profile_rows.append(
            {
                "endpoint": endpoint,
                "macro_aupr": point["macro_aupr"],
                "macro_aupr_lower": absolute["intervals"]["macro_aupr"]["lower"],
                "macro_aupr_upper": absolute["intervals"]["macro_aupr"]["upper"],
                "macro_prevalence": point["macro_aupr_baseline"],
                "macro_prevalence_lift": point["macro_aupr"] / point["macro_aupr_baseline"],
                "micro_aupr": point["micro_aupr"],
                "micro_aupr_lower": absolute["intervals"]["micro_aupr"]["lower"],
                "micro_aupr_upper": absolute["intervals"]["micro_aupr"]["upper"],
                "micro_prevalence": point["micro_aupr_baseline"],
                "micro_prevalence_lift": point["micro_aupr"] / point["micro_aupr_baseline"],
                "enabled_calibrated_nodes": calibrated["n_enabled_nodes"],
                "ece": calibrated["ece"]["ece"],
                "brier_skill": calibrated["brier"]["aggregate_skill"],
                "threshold_policy": threshold["status"],
                "module_release": "unvalidated_hypothesis_output",
            }
        )
    pd.DataFrame(profile_rows).to_csv(
        run_dir / "endpoint_profile.tsv", sep="\t", index=False
    )

    # Calibration curves remain descriptive; they do not set a threshold or
    # decide whether a module can be released as an unvalidated hypothesis.
    slope_rows = []
    for endpoint in ("class", "superclass", "pathway"):
        report = calibration["acceptor"]["endpoints"][endpoint]
        curve = [
            row
            for row in report["threshold_curve"]
            if row["precision"] is not None and row["precision_lower"] is not None
        ]
        highest_precision = max(
            curve, key=lambda row: (-1.0 if row["precision"] is None else row["precision"])
        ) if curve else {}
        highest_coverage = max(curve, key=lambda row: row["coverage"]) if curve else {}
        brier_by_node = report["brier"]["by_node"]
        slope_rows.append(
            {
                "endpoint": endpoint,
                "positive_slope_nodes": report["n_enabled_nodes"],
                "positive_brier_skill_nodes": sum(
                    row["skill"] is not None and row["skill"] > 0
                    for row in brier_by_node.values()
                ),
                "aggregate_brier_skill": report["brier"]["aggregate_skill"],
                "highest_precision": highest_precision.get("precision"),
                "precision_at_highest_precision": highest_precision.get("precision_lower"),
                "coverage_at_highest_precision": highest_precision.get("coverage"),
                "maximum_coverage": highest_coverage.get("coverage"),
                "precision_at_maximum_coverage": highest_coverage.get("precision"),
            }
        )
    pd.DataFrame(slope_rows).to_csv(
        run_dir / "positive_slope_acceptor_sensitivity.tsv", sep="\t", index=False
    )

    with np.load(run_dir / "calibrated_acceptor.npz", allow_pickle=True) as payload:
        closure_names = [str(value) for value in payload["enabled_node_names"]]
        calibrated = np.asarray(payload["y_cross_fitted"], dtype=float)
    descendants = NPClassifierHierarchy.from_path().descendant_map(closure_names)
    index = {name: j for j, name in enumerate(closure_names)}
    coherence_rows = []
    for ancestor, children in sorted(descendants.items()):
        for child in sorted(children):
            gap = calibrated[:, index[child]] - calibrated[:, index[ancestor]]
            coherence_rows.append(
                {
                    "ancestor": ancestor,
                    "descendant": child,
                    "ancestor_level": split_node_key(ancestor)[0],
                    "descendant_level": split_node_key(child)[0],
                    "n_enzymes": int(gap.size),
                    "descendant_score_exceeds_ancestor": int(np.sum(gap > 1e-12)),
                    "violation_rate": float(np.mean(gap > 1e-12)),
                    "mean_descendant_minus_ancestor": float(np.mean(gap)),
                    "max_descendant_minus_ancestor": float(np.max(gap)),
                }
            )
    pd.DataFrame(coherence_rows).to_csv(
        run_dir / "hierarchy_coherence_diagnostic.tsv", sep="\t", index=False
    )

    contrast_rows = []
    comparisons = {
        "MMseqs2": "mmseqs2",
        "Foldseek": "foldseek",
        "cosine kNN": "knn",
        "pinned 600M L35 LR": "pinned_l35",
        "fixed selected 600M L33 LR": "fixed_l33",
    }
    for label, stem in comparisons.items():
        for endpoint in ("class", "superclass", "pathway", "donor"):
            task = "donor" if endpoint == "donor" else "acceptor"
            report = paired_result(run_dir / f"paired_{stem}_{task}.json", endpoint)
            delta = report["difference_a_minus_b"]
            contrast_rows.append(
                {
                    "comparison": label,
                    "endpoint": endpoint,
                    "macro_delta": delta["macro_aupr"]["point"],
                    "macro_lower": delta["macro_aupr"]["lower"],
                    "macro_upper": delta["macro_aupr"]["upper"],
                    "micro_delta": delta["micro_aupr"]["point"],
                    "micro_lower": delta["micro_aupr"]["lower"],
                    "micro_upper": delta["micro_aupr"]["upper"],
                }
            )
    pd.DataFrame(contrast_rows).to_csv(
        run_dir / "paired_contrasts.tsv", sep="\t", index=False
    )

    selections = []
    for path in sorted(run_dir.glob("outer_*.json")):
        selected = load(path)["selected"]
        selections.append(
            {
                "outer_fold": int(path.stem.split("_")[1]),
                "candidate_key": selected["candidate_key"],
                "model_size": selected["model_size"],
                "layer": selected["layer"],
                "C": selected["C"],
            }
        )
    pd.DataFrame(selections).sort_values("outer_fold").to_csv(
        run_dir / "outer_selection_trace.tsv", sep="\t", index=False
    )
    counts = Counter(row["candidate_key"] for row in selections)
    pd.DataFrame(
        [
            {"candidate_key": key, "n_outer_folds": count, "fraction": count / 52}
            for key, count in counts.most_common()
        ]
    ).to_csv(run_dir / "outer_selection_frequency.tsv", sep="\t", index=False)

    acceptance_audit = frozen_claim_audit(run_dir, frozen_gate)
    same_release_decision = acceptance_audit["all_resolved_claims_reproduced"]
    decision = {
        "status": (
            "evaluation_closed_hypothesis_release_authorized"
            if same_release_decision
            else "corrected_evaluation_requires_release_decision_review"
        ),
        "acceptance_gate": {
            "path": str(gate_path),
            "status": frozen_gate["status"],
            "freeze_date": str(frozen_gate.get("freeze_date")),
            "authorized_by": frozen_gate.get("authorized_by"),
        },
        "selected_procedure_config_hash": run_dir.name,
        "corrected_artifact_reproduces_frozen_release_decision": same_release_decision,
        "frozen_acceptance_audit": acceptance_audit,
        "candidate_configuration": load(run_dir / "final_selection.json")["selected"],
        "enabled_modules": ["donor", "acceptor"],
        "disabled_modules": [],
        "donor": {
            "interpretation": "superior to MMseqs2 and Foldseek under the frozen CI rule",
            "claim": (
                "donor advantage over MMseqs2 and Foldseek; no demonstrated "
                "separation from registered cosine kNN"
            ),
            "caveat": (
                "Reference-proteome outputs remain unvalidated hypotheses; no "
                "calibration or selective-precision threshold confers validation."
            ),
        },
        "acceptor": {
            "interpretation": "no demonstrated superiority over registered baselines",
            "release_use": "unvalidated hypothesis generation and prospective assay design only",
        },
    }
    with (run_dir / "module_decision.json").open("w", encoding="utf-8") as handle:
        json.dump(decision, handle, indent=1)

    existing_manifest_path = run_dir / "manifest.json"
    existing_manifest = (
        load(existing_manifest_path) if existing_manifest_path.is_file() else {}
    )
    # Preserve the technical snapshot that generated the saved OOF artifact;
    # record the subsequently frozen interpretation gate separately.
    procedure_config = existing_manifest.get("procedure_config") or current_procedure_config
    final_selection = load(run_dir / "final_selection.json")
    assembled = load(run_dir / "assembled.json")
    selected = decision["candidate_configuration"]
    with (run_dir / "folds.json").open(encoding="utf-8") as handle:
        folds_payload = json.load(handle)
    manifest = {
        "config_hash": run_dir.name,
        "git_sha": final_selection["git_sha"],
        "artifact_type": "global_complete_configuration_lr",
        "promotion_status": "frozen",
        "enabled_tasks": ["donor", "acceptor"],
        "config": {
            "evaluation": {
                "regime": "lougo_70_pid",
                "role": "candidate",
                "selection_eligible": True,
                "selection_unit": "complete_configuration",
                "source_procedure_config_hash": run_dir.name,
            },
            "data": {
                **procedure_config["data"],
                "holdout": "include",
            },
            "features": {
                "name": selected["model_size"].lower().replace("-", "_"),
                "cache": selected["cache"],
            },
            "splits": {
                "grouping": "cluster+orthogroup",
                "min_seq_id": 0.70,
                "max_component_fraction": 0.5,
                "scheme": "leave_one_group_out",
                "min_positive_groups": 2,
                "min_negative_groups": 2,
                "require_complete_predictions": True,
            },
            "model": {
                "family": "logistic",
                "params": {
                    "layer__layer": selected["layer"],
                    "clf__C": selected["C"],
                    "clf__penalty": selected["penalty"],
                    "clf__solver": selected["solver"],
                },
            },
        },
        "procedure_config": procedure_config,
        "frozen_interpretation_gate": {
            **current_procedure_config["acceptance_gate"],
            "authorization": frozen_gate.get("authorized_by"),
            "freeze_date": str(frozen_gate.get("freeze_date")),
            "promotion_authority": True,
            "scope": "unvalidated hypothesis release only; not a validation or performance claim",
        },
        "folds": folds_payload["summary"],
        "assembly": {
            "outer_fold_hash": assembled["outer_fold_hash"],
            "n_outer_folds": assembled["n_outer_folds"],
            "final_inner_fold_hash": final_selection["inner_fold_hash"],
            "execution_git_sha": final_selection["git_sha"],
        },
        "candidate_configuration": selected,
        "module_decision": decision,
    }
    with (run_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
