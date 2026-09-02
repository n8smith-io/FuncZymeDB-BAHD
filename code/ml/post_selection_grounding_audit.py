#!/usr/bin/env python3
"""Audit that the closed model comparison and candidate freeze share one ground.

This is intentionally a provenance audit, not another selection procedure.  It
checks that current comparison arms use the same database, rows, eligible label
space, and persisted LOUGO@70 folds; that every logistic arm has the corrected
decision-score Platt sidecar; and that the already ordered charless-OG panel is
still byte-for-byte identical to its freeze record.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code/ml"))

from provenance import config_hash, write_json  # noqa: E402
from run import load_config  # noqa: E402
from structure_matrix import (  # noqa: E402
    ACTIVE_LINEAR_CONFIGS,
    PSC_SEEDED_CONFIGS,
)


RESULTS = REPO_ROOT / "data/ml/results"
CORRECTIONS = REPO_ROOT / "data/ml/eval/platt_calibration_correction"
CONFIGS = REPO_ROOT / "code/ml/configs"
FREEZE_DIR = (
    REPO_ROOT / "results/candidate_sets/characterized_og_donor_superclass_expansion"
)
REQUIRED_RESULT_FILES = (
    "manifest.json",
    "summary.json",
    "metrics_donor.json",
    "metrics_acceptor.json",
    "predictions_donor.npz",
    "predictions_acceptor.npz",
    "folds.json",
    "groups.tsv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def current_hash(config_path: Path, *, seed: int | None = None) -> str:
    config = load_config(config_path)
    if seed is not None:
        config = copy.deepcopy(config)
        config.setdefault("model", {})["random_state"] = seed
    return config_hash(config)


def result_record(label: str, config_path: Path, *, seed: int | None = None) -> dict[str, Any]:
    run_hash = current_hash(config_path, seed=seed)
    run_dir = RESULTS / run_hash
    missing = [name for name in REQUIRED_RESULT_FILES if not (run_dir / name).is_file()]
    record: dict[str, Any] = {
        "label": label,
        "config": str(config_path.relative_to(REPO_ROOT)),
        "config_hash": run_hash,
        "run_dir": str(run_dir.relative_to(REPO_ROOT)),
        "complete": not missing,
        "missing": missing,
    }
    if missing:
        return record
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    record.update(
        {
            "model_family": manifest["config"]["model"]["family"],
            "database_sha256": manifest["dataset"]["db_sha256"],
            "n_enzymes": manifest["dataset"]["n_enzymes"],
            "fold_hash": manifest["folds"]["fold_hash"],
            "n_groups": manifest["folds"]["n_groups"],
            "eligible_acceptor_nodes": manifest["label_eligibility"]["acceptor"]["n_kept"],
            "eligible_donor_nodes": manifest["label_eligibility"]["donor"]["n_kept"],
        }
    )
    return record


def calibration_record(label: str, source_hash: str) -> dict[str, Any]:
    correction_dir = CORRECTIONS / source_hash
    required = [
        correction_dir / "manifest.json",
        correction_dir / "calibrators_donor.json",
        correction_dir / "calibrators_acceptor.json",
        correction_dir / "calibration_comparison_donor.json",
        correction_dir / "calibration_comparison_acceptor.json",
    ]
    missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.is_file()]
    record: dict[str, Any] = {
        "label": label,
        "source_config_hash": source_hash,
        "correction_dir": str(correction_dir.relative_to(REPO_ROOT)),
        "complete": not missing,
        "missing": missing,
    }
    if missing:
        return record

    manifest = json.loads(required[0].read_text(encoding="utf-8"))
    task_checks: dict[str, Any] = {}
    for task, path in (("donor", required[1]), ("acceptor", required[2])):
        payload = json.loads(path.read_text(encoding="utf-8"))
        check = {
            "score_input": payload.get("score_input"),
            "target_encoding": payload.get("target_encoding"),
            "penalty": payload.get("penalty"),
            "optimizer": payload.get("optimizer"),
        }
        check["corrected_method"] = (
            check["score_input"] == "decision_function"
            and str(check["target_encoding"]).startswith("t+=(N+ + 1)/(N+ + 2)")
            and str(check["penalty"]).startswith("none")
            and "lbfgs" in str(check["optimizer"])
        )
        task_checks[task] = check
    record.update(
        {
            "manifest_source_matches": manifest.get("source_config_hash") == source_hash,
            "selected_method": manifest.get("selected_method"),
            "tasks": task_checks,
        }
    )
    record["complete"] = bool(
        record["complete"]
        and record["manifest_source_matches"]
        and all(check["corrected_method"] for check in task_checks.values())
    )
    return record


def freeze_record() -> dict[str, Any]:
    checksum_path = FREEZE_DIR / "charless_og_selection.sha256"
    checks: list[dict[str, Any]] = []
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = REPO_ROOT / relative.strip()
        observed = sha256_file(path) if path.is_file() else None
        checks.append(
            {
                "path": relative.strip(),
                "expected_sha256": expected,
                "observed_sha256": observed,
                "matches": observed == expected,
            }
        )
    manifest = json.loads(
        (FREEZE_DIR / "charless_og_selection_manifest.json").read_text(encoding="utf-8")
    )
    candidates = manifest.get("selected_candidates", [])
    return {
        "selection_id": manifest.get("selection_id"),
        "status": manifest.get("status"),
        "selection_count": manifest.get("selection_count"),
        "ordered_fasta_ids": [row["fasta_id"] for row in candidates],
        "orthogroups": [row["orthogroup"] for row in candidates],
        "selection_logic": manifest.get("selection_criteria"),
        "post_selection_substitution": manifest.get("post_selection_substitution"),
        "checksums": checks,
        "complete": (
            len(candidates) == manifest.get("selection_count") == 5
            and len({row["orthogroup"] for row in candidates}) == 5
            and all(check["matches"] for check in checks)
        ),
    }


def shared_ground(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(records)
    complete = [record for record in records if record.get("complete")]
    fields = (
        "database_sha256",
        "n_enzymes",
        "fold_hash",
        "n_groups",
        "eligible_acceptor_nodes",
        "eligible_donor_nodes",
    )
    values = {field: sorted({str(record[field]) for record in complete}) for field in fields}
    return {
        "fields": values,
        "all_arms_complete": len(complete) == len(records),
        "all_complete_arms_match": all(len(value) == 1 for value in values.values()),
    }


def run(output: Path, *, require_seeded: bool = True) -> dict[str, Any]:
    deterministic_specs = [
        ("ESMC-600M LR L33 fixed release source", CONFIGS / "logistic_esmc600m_loogo_max.yaml"),
        ("ESMC-600M LR L35", ACTIVE_LINEAR_CONFIGS["esmc"]),
        ("ESMC-6B LR L79", CONFIGS / "logistic_esmc6b_loogo_final.yaml"),
        ("ESMC-600M cosine kNN", CONFIGS / "knn_esmc600m_loogo.yaml"),
        ("ESMC-600M Euclidean kNN", CONFIGS / "knn_euclidean_esmc600m_loogo.yaml"),
        ("ESMC-600M RBF-SVM", CONFIGS / "svm_esmc600m_loogo.yaml"),
        ("ESM3 structure LR", ACTIVE_LINEAR_CONFIGS["esm3_e"]),
        ("ESM3 function-logit LR", ACTIVE_LINEAR_CONFIGS["esm3_fl"]),
        ("ESM3 fused LR", ACTIVE_LINEAR_CONFIGS["esm3_e_fl"]),
    ]
    deterministic = [result_record(label, path) for label, path in deterministic_specs]

    stochastic = [
        result_record(path.stem, path, seed=seed)
        for path in PSC_SEEDED_CONFIGS
        for seed in range(10)
    ]

    logistic_hashes = {
        label: record["config_hash"]
        for (label, path), record in zip(deterministic_specs, deterministic)
        if load_config(path).get("model", {}).get("family") == "logistic"
    }
    global_hash = current_hash(CONFIGS / "global_configuration_lr_loogo.yaml")
    logistic_hashes["bounded global L33 release"] = global_hash
    calibration = [
        calibration_record(label, source_hash)
        for label, source_hash in logistic_hashes.items()
    ]

    global_dir = REPO_ROOT / "data/ml/eval/bounded_global_lr" / global_hash
    transfer_files = [
        global_dir / f"{method}_transfer_predictions_{task}_{suffix}.npz"
        for method, suffix in (("mmseqs2", "regime2_union_0.7"), ("foldseek", "lddt"))
        for task in ("donor", "acceptor")
    ]
    transfer = {
        "source_config_hash": global_hash,
        "source_dir": str(global_dir.relative_to(REPO_ROOT)),
        "files": [str(path.relative_to(REPO_ROOT)) for path in transfer_files],
        "complete": (global_dir / "manifest.json").is_file()
        and all(path.is_file() for path in transfer_files),
    }

    freeze = freeze_record()
    ground = shared_ground(deterministic)
    all_model_ground = shared_ground([*deterministic, *stochastic])
    database_path = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
    database_sha256 = sha256_file(database_path)
    ground["database_file"] = str(database_path.relative_to(REPO_ROOT))
    ground["database_file_sha256"] = database_sha256
    ground["manifests_match_database_file"] = (
        ground["fields"]["database_sha256"] == [database_sha256]
    )
    all_model_ground["database_file"] = str(database_path.relative_to(REPO_ROOT))
    all_model_ground["database_file_sha256"] = database_sha256
    all_model_ground["manifests_match_database_file"] = (
        all_model_ground["fields"]["database_sha256"] == [database_sha256]
    )
    seeded_complete = all(record["complete"] for record in stochastic)
    payload = {
        "status": "pass",
        "scope": (
            "post-selection provenance only; direct OOF scores remain authoritative "
            "for model selection and the five-gene freeze is not reopened"
        ),
        "logic": {
            "model_selection": "direct out-of-fold scores under matched LOUGO@70 ground",
            "logistic_calibration": (
                "group-cross-fitted Platt on decision_function; count-smoothed "
                "targets; unpenalized two-parameter sigmoid"
            ),
            "nonlogistic_calibration": (
                "not claimed equivalent to corrected LR Platt; these arms are "
                "matched for direct-score selection only"
            ),
            "candidate_selection": (
                "closed manual within-label/within-orthogroup ranking plus model-system, "
                "QC, diversity, and documented substitution logic"
            ),
        },
        "deterministic_arms": deterministic,
        "shared_ground": ground,
        "all_model_shared_ground": all_model_ground,
        "stochastic_arms": {
            "required": require_seeded,
            "n_planned": len(stochastic),
            "n_complete": sum(record["complete"] for record in stochastic),
            "runs": stochastic,
        },
        "corrected_logistic_calibration": calibration,
        "transfer_baselines": transfer,
        "candidate_freeze": freeze,
    }
    checks = {
        "deterministic_complete": all(record["complete"] for record in deterministic),
        "deterministic_shared_ground": bool(
            ground["all_arms_complete"]
            and ground["all_complete_arms_match"]
            and ground["manifests_match_database_file"]
        ),
        "seeded_complete": seeded_complete if require_seeded else True,
        "seeded_shared_ground": (
            bool(
                all_model_ground["all_arms_complete"]
                and all_model_ground["all_complete_arms_match"]
                and all_model_ground["manifests_match_database_file"]
            )
            if require_seeded
            else True
        ),
        "logistic_calibration_complete": all(record["complete"] for record in calibration),
        "transfer_complete": transfer["complete"],
        "candidate_freeze_complete": freeze["complete"],
    }
    payload["checks"] = checks
    payload["status"] = "pass" if all(checks.values()) else "incomplete"
    write_json(payload, output)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/post_selection_grounding_audit.json",
    )
    parser.add_argument(
        "--allow-missing-seeded",
        action="store_true",
        help="diagnostic mode only; do not require the 9x10 stochastic panel",
    )
    args = parser.parse_args()
    payload = run(args.output, require_seeded=not args.allow_missing_seeded)
    print(json.dumps({"status": payload["status"], "checks": payload["checks"]}, indent=2))
    print(f"wrote {args.output}")
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
