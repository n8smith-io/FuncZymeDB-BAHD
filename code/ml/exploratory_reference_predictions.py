#!/usr/bin/env python3
"""Exploratory all-data LR predictions and LR/MMseqs2 disagreement audit.

This is deliberately separate from :mod:`deploy_logistic`.  It permits an
explicit layer override for exploratory inspection, but it does not publish an
official deployment bundle or bypass the frozen-selection guard in that tool.

The output keeps four quantities distinct:

* direct all-data logistic probabilities;
* their LR decision scores;
* conventional full-OOF Platt-mapped probabilities (without thresholded
  calls); and
* MMseqs2 nearest-positive class scores under the pinned alignment definition.

For each reference sequence, the compact table reports how far the LR top
class falls down the MMseqs2 class ranking and vice versa.  It also checks the
unambiguous class -> superclass closure relation on every reference sequence.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from calibration import (  # noqa: E402
    calibrate_out_of_fold,
    calibrate_out_of_fold_smoothed,
    deployment_calibration,
    probability_to_logit,
)
from deploy_logistic import (  # noqa: E402
    LogisticWeightBundle,
    _fixed_logistic_spec,
    _json,
    _training_context,
    materialize_bundle_features,
)
from data import apply_group_support_floor  # noqa: E402
from evaluation import fit_final_models, materialize_fixed_representation  # noqa: E402
from features import EmbeddingCache  # noqa: E402
from hierarchy import NPClassifierHierarchy, split_node_key  # noqa: E402
from similarity import PID_PARAMS, mmseqs_version, pairwise_alignment_evidence  # noqa: E402
from transfer_baseline import nearest_positive_scores  # noqa: E402


DEFAULT_CHAR_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_UNCHAR_FASTA = REPO_ROOT / "data/orthology/unchar_BAHD.fa"
DEFAULT_OG_DB = REPO_ROOT / "data/orthology/BAHDv8_OG.json"
TASKS = ("acceptor", "donor")
LINEAGE_DEPTH = {
    "species": -3,
    "genus": -2,
    "family": -1,
    "order": 0,
    **{f"clade{i}": i for i in range(1, 9)},
}
ADVISOR_APPROVED_FASTA_IDS = {
    "Zmay_Zm00001eb179050_T001",
    "Vvin_GSVIVT01035902001",
    "Vvin_GSVIVT01000469001",
    "Vvin_GSVIVT01000464001",
    "Sbic_Sobic.001G093000.1",
    "Slyc_Solyc06g071925.1.1",
    "Slyc_Solyc04g078660.1.1",
    "Ptri_Potri.001G319200.1",
    "Gmax_Glyma.18G268600.2",
    "Gmax_Glyma.19G069500.1",
    "Fana_FAN09G4863.1",
    "Fana_FAN02G1036.1",
    "Bdis_Bradi3g55670.2",
    "Ahyp_arahy.Tifrunner.gnm1.ann1.3Z1QL9.1",
    "Atha_AT4G31910.1",
    "Atha_AT1G27620.1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Completed procedure run supplying the frozen training context.",
    )
    parser.add_argument(
        "--fixed-oof-run",
        type=Path,
        required=True,
        help="Fixed-model OOF run whose layer and C must match --layer and --C.",
    )
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--layer",
        type=int,
        required=True,
        help="Embedding layer to evaluate; no deployment layer is assumed.",
    )
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--characterized-fasta", type=Path, default=DEFAULT_CHAR_FASTA)
    parser.add_argument("--uncharacterized-fasta", type=Path, default=DEFAULT_UNCHAR_FASTA)
    parser.add_argument("--orthology-db", type=Path, default=DEFAULT_OG_DB)
    return parser.parse_args()


def read_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, list[str]] = {}
    current: str | None = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                current = line[1:].strip().split()[0]
                sequences[current] = []
            elif current is not None:
                sequences[current].append(line.strip())
    return {key: "".join(value) for key, value in sequences.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def competition_ranks(values: np.ndarray) -> np.ndarray:
    """Descending competition ranks, deterministic under ties."""
    order = np.argsort(-values, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    rows = np.arange(values.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, values.shape[1] + 1, dtype=np.int16)
    sorted_values = np.take_along_axis(values, order, axis=1)
    for column in range(1, values.shape[1]):
        tied = sorted_values[:, column] == sorted_values[:, column - 1]
        ranks[rows[:, 0][tied], order[tied, column]] = ranks[
            rows[:, 0][tied], order[tied, column - 1]
        ]
    return ranks


def lineage_metadata(og_db: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    sequence_to_og = {
        str(key): str(value["OG"])
        for key, value in (og_db.get("og_map") or {}).items()
        if isinstance(value, dict) and value.get("OG")
    }
    metadata: dict[str, dict[str, Any]] = {}
    for og, entry in (og_db.get("orthogroups") or {}).items():
        lineage = str(entry.get("narrowest_common_lineage") or "")
        matching = [
            level
            for level in LINEAGE_DEPTH
            if lineage and lineage in ((entry.get("lineages") or {}).get(level) or [])
        ]
        level = matching[0] if matching else ""
        depth = LINEAGE_DEPTH.get(level, -99)
        metadata[str(og)] = {
            "og_narrowest_common_lineage": lineage,
            "og_lineage_level": level,
            "og_lineage_depth": depth,
            "n_og_species": len(entry.get("species") or []),
            "n_uncharacterized_og_members": len(entry.get("unchar_enz") or []),
            "n_characterized_og_members": len(entry.get("char_enz") or []),
        }
    return sequence_to_og, metadata


def pareto_mask(rows: list[dict[str, Any]]) -> np.ndarray:
    """Nondominated in confidence, rank disagreement, and lineage depth."""
    if not rows:
        return np.zeros(0, dtype=bool)
    values = np.asarray(
        [
            [
                float(row["lr_top_class_platt_probability"]),
                (
                    float(row["lr_top_class_similarity_rank_gap"])
                    if row["lr_top_class_similarity_rank_gap"] != ""
                    else -1.0
                ),
                float(row["og_lineage_depth"]),
            ]
            for row in rows
        ]
    )
    keep = np.ones(len(rows), dtype=bool)
    for i, value in enumerate(values):
        dominates = np.all(values >= value, axis=1) & np.any(values > value, axis=1)
        dominates[i] = False
        if np.any(dominates):
            keep[i] = False
    return keep


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        ""
                        if isinstance(value, (float, np.floating))
                        and not np.isfinite(value)
                        else f"{value:.4f}"
                        if isinstance(value, (float, np.floating))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def top_predictions(
    scores: np.ndarray,
    names: list[str],
    prefix: str,
    n: int,
) -> dict[str, Any]:
    """Return human-readable, stably ranked prediction columns."""
    order = np.argsort(-scores, kind="stable")[:n]
    result: dict[str, Any] = {}
    for rank, j in enumerate(order, start=1):
        result[f"{prefix}_{rank}"] = names[int(j)].split("::", 1)[-1]
        result[f"{prefix}_{rank}_probability"] = float(scores[int(j)])
    return result


def main() -> int:
    args = parse_args()
    source_manifest = _json(args.run_dir / "manifest.json")
    fixed_oof_manifest = _json(args.fixed_oof_run / "manifest.json")
    fixed_config = fixed_oof_manifest["config"]
    if fixed_config["model"].get("family") != "logistic":
        raise ValueError("--fixed-oof-run must contain logistic-regression predictions.")
    fixed_params = fixed_config["model"]["params"]
    fixed_layer = int(fixed_params["layer__layer"])
    fixed_c = float(fixed_params["clf__C"])
    if fixed_layer != args.layer or not np.isclose(fixed_c, args.C):
        raise ValueError(
            "The fixed OOF calibration source does not match the requested "
            f"classifier: OOF layer/C={fixed_layer}/{fixed_c:g}, requested "
            f"{args.layer}/{args.C:g}."
        )
    source_fold_hash = (source_manifest.get("folds") or {}).get("fold_hash")
    fixed_fold_hash = (fixed_oof_manifest.get("folds") or {}).get("fold_hash")
    if source_fold_hash and fixed_fold_hash and source_fold_hash != fixed_fold_hash:
        raise ValueError("The procedure and fixed OOF runs use different outer folds.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(source_manifest["config"])
    config["features"] = copy.deepcopy(fixed_config["features"])
    config["model"]["params"]["layer__layer"] = int(args.layer)
    config["model"]["params"]["clf__C"] = float(args.C)
    config["model"]["params"].setdefault("clf__penalty", "l2")
    config["model"]["params"].setdefault("clf__solver", "lbfgs")
    spec = _fixed_logistic_spec(config)

    dataset, X, folds, _, _ = _training_context(
        config,
        args.run_dir,
        args.fixed_oof_run,
        enabled_tasks=TASKS,
    )
    split_config = config["splits"]
    spaces = {}
    for task in TASKS:
        spaces[task], _ = apply_group_support_floor(
            dataset.task(task),
            folds.groups,
            min_positive_groups=int(split_config.get("min_positive_groups", 2)),
            min_negative_groups=int(split_config.get("min_negative_groups", 2)),
        )
    X_fixed = materialize_fixed_representation(
        spec.with_layers(X.shape[1] if X.ndim == 3 else 1), X
    )
    reference_cache = EmbeddingCache.load(args.reference_cache)
    if list(reference_cache.ids) != list(read_fasta(args.uncharacterized_fasta)):
        raise ValueError("Reference cache IDs/order differ from uncharacterized FASTA.")

    task_arrays: dict[str, dict[str, np.ndarray]] = {}
    task_calibrators: dict[str, dict[str, dict[str, Any]]] = {}
    for task in TASKS:
        space = spaces[task]
        fitted = fit_final_models(spec, X_fixed, space, folds, n_jobs=args.n_jobs)
        with np.load(
            args.fixed_oof_run / f"predictions_{task}.npz", allow_pickle=True
        ) as oof:
            oof_ids = [str(value) for value in oof["enzyme_ids"]]
            oof_nodes = [str(value) for value in oof["node_names"]]
            if oof_ids != list(dataset.enzyme_ids):
                raise ValueError(f"{task}: fixed-model OOF rows differ from training rows")
            if oof_nodes != list(space.node_names):
                raise ValueError(f"{task}: fixed-model OOF nodes differ from refit nodes")
            oof_truth = np.asarray(oof["y_true"], dtype=int)
            oof_scores = np.asarray(oof["y_score"], dtype=float)
        legacy_calibration = calibrate_out_of_fold(
            oof_truth, oof_scores, oof_nodes
        )
        oof_decision = probability_to_logit(oof_scores)
        calibration = calibrate_out_of_fold_smoothed(
            oof_truth, oof_decision, oof_nodes
        )
        calibrator_maps = {
            node: {
                "coef": value.coef,
                "intercept": value.intercept,
                "fitted": value.fitted,
                "n_positives": value.n_positives,
                "n_negatives": value.n_negatives,
                "target_positive": value.target_positive,
                "target_negative": value.target_negative,
                "reason": value.reason,
            }
            for node, value in calibration.calibrators.items()
        }
        deployment_report = deployment_calibration(
            oof_truth,
            oof_decision,
            oof_nodes,
            calibration.calibrators,
            score_input="decision_function",
            uncalibrated_probability=oof_scores,
        )
        deployment_report.pop("Y_deployment")
        task_calibrators[task] = calibrator_maps
        with (args.out_dir / f"matched_platt_{task}.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(
                {
                    "task": task,
                    "source_fixed_oof_run": str(args.fixed_oof_run),
                    "method": "platt_smoothed_targets_unpenalized",
                    "score_input": "decision_function",
                    "target_encoding": "t+=(N+ + 1)/(N+ + 2); t-=1/(N- + 2)",
                    "penalty": "none (sklearn LogisticRegression C=infinity)",
                    "node_names": oof_nodes,
                    "calibrators": calibrator_maps,
                    "deployment_diagnostics": deployment_report,
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        with (
            args.out_dir / f"matched_platt_{task}_legacy_probability_l2.json"
        ).open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "task": task,
                    "status": "archived_legacy_comparison_only",
                    "source_fixed_oof_run": str(args.fixed_oof_run),
                    "method": "hard_target_probability_l2_sigmoid",
                    "score_input": "raw_probability",
                    "node_names": oof_nodes,
                    "calibrators": {
                        node: {
                            "coef": value.coef,
                            "intercept": value.intercept,
                            "fitted": value.fitted,
                            "n_positives": value.n_positives,
                            "reason": value.reason,
                        }
                        for node, value in legacy_calibration.calibrators.items()
                    },
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        bundle, _ = LogisticWeightBundle.from_estimators(
            fitted,
            space.node_names,
            calibrator_maps,
            calibration_score_input="decision_function",
        )
        X_reference = materialize_bundle_features(
            reference_cache.array,
            layer=args.layer,
            expected_dim=bundle.feature_dim,
            cache_metadata=reference_cache.metadata,
        )
        decision = bundle.decision_scores(X_reference)
        raw = bundle.raw_probabilities(X_reference)
        calibrated = bundle.calibrated_probabilities(raw, decision=decision)
        task_arrays[task] = {
            "raw": raw,
            "decision": decision,
            "calibrated": calibrated,
        }
        np.savez_compressed(
            args.out_dir / f"predictions_{task}.npz",
            reference_ids=np.asarray(reference_cache.ids, dtype=np.str_),
            node_names=np.asarray(space.node_names, dtype=np.str_),
            raw_probability=raw,
            decision_score=decision,
            calibrated_probability=calibrated,
            prediction_status=np.asarray(
                ["unvalidated_FuncPred_AI_hypothesis"], dtype=np.str_
            ),
        )

    print("Running pinned MMseqs2 uncharacterized-to-characterized search...", flush=True)
    unchar = read_fasta(args.uncharacterized_fasta)
    char = read_fasta(args.characterized_fasta)
    evidence = pairwise_alignment_evidence(
        unchar,
        char,
        max_seqs=max(len(char) + 1, int(PID_PARAMS["max_seqs"])),
        threads=args.threads,
    )
    char_index = {name: i for i, name in enumerate(dataset.enzyme_ids)}
    reference_index = {name: i for i, name in enumerate(reference_cache.ids)}
    identity = np.full((len(reference_cache.ids), len(dataset.enzyme_ids)), -1.0)
    qcov = np.full_like(identity, np.nan)
    tcov = np.full_like(identity, np.nan)
    bits = np.full_like(identity, np.nan)
    for (query, target), hit in evidence.items():
        i, j = reference_index.get(query), char_index.get(target)
        if i is None or j is None:
            continue
        identity[i, j] = hit["identity"]
        qcov[i, j] = hit["query_coverage"]
        tcov[i, j] = hit["target_coverage"]
        bits[i, j] = hit["bitscore"]

    acceptor = spaces["acceptor"]
    similarity = nearest_positive_scores(
        identity, np.ones_like(identity, dtype=bool), acceptor.Y
    )
    np.savez_compressed(
        args.out_dir / "mmseqs_nearest_positive_acceptor.npz",
        reference_ids=np.asarray(reference_cache.ids, dtype=np.str_),
        node_names=np.asarray(acceptor.node_names, dtype=np.str_),
        scores=similarity,
    )

    acceptor_positive_slope = np.asarray(
        [
            bool(task_calibrators["acceptor"][name]["fitted"])
            and float(task_calibrators["acceptor"][name]["coef"]) > 0.0
            for name in acceptor.node_names
        ],
        dtype=bool,
    )
    class_columns = np.flatnonzero(
        (np.asarray(acceptor.levels) == "class") & acceptor_positive_slope
    )
    if not len(class_columns):
        raise ValueError("No positive-slope acceptor classes are available for ranking.")
    class_names = [acceptor.node_names[j] for j in class_columns]
    class_raw = task_arrays["acceptor"]["raw"][:, class_columns]
    class_platt = task_arrays["acceptor"]["calibrated"][:, class_columns]
    class_similarity = similarity[:, class_columns]
    superclass_columns = np.flatnonzero(
        (np.asarray(acceptor.levels) == "superclass") & acceptor_positive_slope
    )
    if not len(superclass_columns):
        raise ValueError("No positive-slope acceptor superclasses are available for ranking.")
    superclass_names = [acceptor.node_names[j] for j in superclass_columns]
    superclass_calibrated = task_arrays["acceptor"]["calibrated"][:, superclass_columns]
    donor_space = spaces["donor"]
    donor_positive_slope = np.asarray(
        [
            bool(task_calibrators["donor"][name]["fitted"])
            and float(task_calibrators["donor"][name]["coef"]) > 0.0
            for name in donor_space.node_names
        ],
        dtype=bool,
    )
    donor_columns = np.flatnonzero(donor_positive_slope)
    if not len(donor_columns):
        raise ValueError("No positive-slope donor labels are available for ranking.")
    donor_names = [donor_space.node_names[j] for j in donor_columns]
    donor_platt = task_arrays["donor"]["calibrated"][:, donor_columns]
    lr_ranks = competition_ranks(class_platt)
    similarity_ranks = competition_ranks(class_similarity)
    lr_top = np.argmax(class_platt, axis=1)
    # A characterized enzyme is commonly positive for several classes, so
    # nearest-positive transfer often has a genuine top-score tie.  Choose the
    # tied class with the best LR rank for display, while retaining the whole
    # tied set below; an LR class in that tied set is agreement, not discord.
    similarity_max = class_similarity.max(axis=1, keepdims=True)
    similarity_top_mask = class_similarity == similarity_max
    sim_top = np.argmax(
        np.where(similarity_top_mask, class_platt, -np.inf), axis=1
    )
    hierarchy = NPClassifierHierarchy.from_path()
    acceptor_index = {name: i for i, name in enumerate(acceptor.node_names)}
    closure_rows: list[dict[str, Any]] = []
    closure_violations = 0
    closure_pairs = 0
    for class_name in class_names:
        class_j = acceptor_index[class_name]
        parents = sorted(
            parent
            for parent in hierarchy.unambiguous_parents(class_name)
            if split_node_key(parent)[0] == "superclass"
            and parent in acceptor_index
            and acceptor_positive_slope[acceptor_index[parent]]
        )
        for parent in parents:
            parent_j = acceptor_index[parent]
            before = task_arrays["acceptor"]["calibrated"][:, class_j] > (
                task_arrays["acceptor"]["calibrated"][:, parent_j] + 1e-12
            )
            closure_pairs += len(before)
            closure_violations += int(before.sum())
            closure_rows.append(
                {
                    "class": class_name,
                    "superclass": parent,
                    "n_reference_sequences": len(before),
                    "descendant_score_exceeds_ancestor": int(before.sum()),
                    "mean_descendant_minus_ancestor": float(
                        np.mean(
                            task_arrays["acceptor"]["calibrated"][:, class_j]
                            - task_arrays["acceptor"]["calibrated"][:, parent_j]
                        )
                    ),
                }
            )
    write_tsv(args.out_dir / "class_superclass_closure_audit.tsv", closure_rows)

    og_db = _json(args.orthology_db)
    sequence_to_og, og_metadata = lineage_metadata(og_db)
    calibrators = task_calibrators["acceptor"]
    rows: list[dict[str, Any]] = []
    for i, fasta_id in enumerate(reference_cache.ids):
        lr_j = int(lr_top[i])
        sim_j = int(sim_top[i])
        lr_node = class_names[lr_j]
        sim_node = class_names[sim_j]
        best_char_j = int(np.argmax(identity[i]))
        has_hit = identity[i, best_char_j] >= 0
        og = sequence_to_og.get(fasta_id, "")
        meta = og_metadata.get(og, {})
        lr_similarity_rank = int(similarity_ranks[i, lr_j]) if has_hit else ""
        similarity_lr_rank = int(lr_ranks[i, sim_j]) if has_hit else ""
        lr_gap = int(lr_similarity_rank - 1) if has_hit else ""
        sim_gap = int(similarity_lr_rank - 1) if has_hit else ""
        lr_parent_candidates = sorted(
            parent
            for parent in hierarchy.unambiguous_parents(lr_node)
            if split_node_key(parent)[0] == "superclass"
            and parent in acceptor_index
            and acceptor_positive_slope[acceptor_index[parent]]
        )
        parent = lr_parent_candidates[0] if lr_parent_candidates else ""
        parent_probability = (
            float(task_arrays["acceptor"]["calibrated"][i, acceptor_index[parent]])
            if parent
            else np.nan
        )
        similarity_top_classes = (
            " | ".join(
                class_names[j].removeprefix("class::")
                for j in np.flatnonzero(similarity_top_mask[i])
            )
            if has_hit
            else ""
        )
        lr_is_similarity_cotop = bool(
            has_hit and similarity_ranks[i, lr_j] == 1
        )
        row = {
            "fasta_id": fasta_id,
            "approved": int(fasta_id in ADVISOR_APPROVED_FASTA_IDS),
            "species": (og_db.get("og_map", {}).get(fasta_id) or {}).get("species", ""),
            "orthogroup": og,
            **{
                "og_narrowest_common_lineage": meta.get("og_narrowest_common_lineage", ""),
                "og_lineage_level": meta.get("og_lineage_level", ""),
                "og_lineage_depth": meta.get("og_lineage_depth", -99),
                "n_og_species": meta.get("n_og_species", 0),
                "n_uncharacterized_og_members": meta.get("n_uncharacterized_og_members", 0),
                "n_characterized_og_members": meta.get("n_characterized_og_members", 0),
            },
            "charless_og": bool(og and meta.get("n_characterized_og_members", 0) == 0),
            "deep_conservation_tier": (
                "primary_embryophytes_or_broader"
                if meta.get("og_lineage_depth", -99) >= 6
                else "secondary_tracheophytes_or_bryophytes"
                if meta.get("og_lineage_depth", -99) >= 5
                else "other"
            ),
            **top_predictions(class_platt[i], class_names, "acceptor_class", 3),
            **top_predictions(
                superclass_calibrated[i],
                superclass_names,
                "acceptor_superclass",
                3,
            ),
            **top_predictions(donor_platt[i], donor_names, "donor", 1),
            "lr_top_class": lr_node.removeprefix("class::"),
            "lr_top_class_raw_probability": float(class_raw[i, lr_j]),
            "lr_top_class_raw_margin": float(
                np.partition(class_raw[i], -2)[-1] - np.partition(class_raw[i], -2)[-2]
            ),
            "lr_top_class_platt_probability": float(class_platt[i, lr_j]),
            "lr_top_class_platt_slope": float(calibrators[lr_node]["coef"]),
            "lr_top_class_positive_platt_slope": bool(calibrators[lr_node]["coef"] > 0),
            "lr_top_class_margin": float(
                np.partition(class_platt[i], -2)[-1] - np.partition(class_platt[i], -2)[-2]
            ),
            "similarity_covered": has_hit,
            "lr_top_class_similarity_score": (
                float(class_similarity[i, lr_j]) if has_hit else np.nan
            ),
            "lr_top_class_similarity_rank": lr_similarity_rank,
            "lr_top_class_similarity_rank_gap": lr_gap,
            "similarity_top_class": sim_node.removeprefix("class::") if has_hit else "",
            "similarity_top_classes": similarity_top_classes,
            "similarity_top_class_score": (
                float(class_similarity[i, sim_j]) if has_hit else np.nan
            ),
            "similarity_top_class_lr_probability": (
                float(class_platt[i, sim_j]) if has_hit else np.nan
            ),
            "similarity_top_class_lr_rank": similarity_lr_rank,
            "similarity_top_class_lr_rank_gap": sim_gap,
            "top_class_agreement": lr_is_similarity_cotop,
            "comparison_status": (
                "lr_top_is_similarity_co_top"
                if lr_is_similarity_cotop
                else "rank_disagreement"
                if has_hit
                else "similarity_abstention"
            ),
            "bidirectional_rank_disagreement": max(lr_gap, sim_gap) if has_hit else "",
            "lr_top_class_parent_superclass": parent.removeprefix("superclass::"),
            "lr_top_class_parent_probability": parent_probability,
            "lr_top_class_parent_score_ordered": bool(
                parent and class_platt[i, lr_j] <= parent_probability + 1e-12
            ),
            "nearest_characterized_id": dataset.enzyme_ids[best_char_j] if has_hit else "",
            "nearest_characterized_pid": float(identity[i, best_char_j]) if has_hit else np.nan,
            "nearest_characterized_query_coverage": float(qcov[i, best_char_j]) if has_hit else np.nan,
            "nearest_characterized_target_coverage": float(tcov[i, best_char_j]) if has_hit else np.nan,
            "nearest_characterized_bitscore": float(bits[i, best_char_j]) if has_hit else np.nan,
            "novel_below_70_pid": bool(not has_hit or identity[i, best_char_j] < 0.70),
        }
        row["candidate_eligible"] = bool(
            row["charless_og"]
            and row["novel_below_70_pid"]
            and row["lr_top_class_positive_platt_slope"]
        )
        row["confidence_disagreement_conservation_pareto"] = False
        row["candidate_rank"] = ""
        rows.append(row)

    eligible = [row for row in rows if row["candidate_eligible"]]
    for row, is_pareto in zip(eligible, pareto_mask(eligible)):
        row["confidence_disagreement_conservation_pareto"] = bool(is_pareto)

    def disagreement_key(row: dict[str, Any]) -> tuple[int, int]:
        status_order = {
            "rank_disagreement": 0,
            "lr_top_is_similarity_co_top": 1,
            "similarity_abstention": 2,
        }
        disagreement = row["bidirectional_rank_disagreement"]
        return (
            status_order[str(row["comparison_status"])],
            -(int(disagreement) if disagreement != "" else -1),
        )

    eligible.sort(
        key=lambda row: (
            -int(row["og_lineage_depth"]),
            -int(row["n_og_species"]),
            *disagreement_key(row),
            -float(row["lr_top_class_raw_probability"]),
            -float(row["lr_top_class_raw_margin"]),
            -int(row["n_uncharacterized_og_members"]),
            float(row["nearest_characterized_pid"])
            if np.isfinite(row["nearest_characterized_pid"])
            else -1.0,
            row["fasta_id"],
        )
    )
    for rank, row in enumerate(eligible, start=1):
        row["candidate_rank"] = rank

    # The eligible table is a compact panel-review view. The full reference
    # table below retains calibration, hierarchy, and eligibility diagnostics.
    review_columns = [
        "candidate_rank",
        "fasta_id",
        "approved",
        "species",
        "orthogroup",
        "og_narrowest_common_lineage",
        "og_lineage_level",
        "n_og_species",
        "n_uncharacterized_og_members",
        "acceptor_class_1",
        "acceptor_class_1_probability",
        "acceptor_class_2",
        "acceptor_class_2_probability",
        "acceptor_class_3",
        "acceptor_class_3_probability",
        "acceptor_superclass_1",
        "acceptor_superclass_1_probability",
        "acceptor_superclass_2",
        "acceptor_superclass_2_probability",
        "acceptor_superclass_3",
        "acceptor_superclass_3_probability",
        "donor_1",
        "donor_1_probability",
        "comparison_status",
        "bidirectional_rank_disagreement",
        "lr_top_class_similarity_rank",
        "similarity_top_classes",
        "similarity_top_class_score",
        "similarity_top_class_lr_rank",
        "nearest_characterized_id",
        "nearest_characterized_pid",
        "nearest_characterized_query_coverage",
        "nearest_characterized_target_coverage",
        "nearest_characterized_bitscore",
    ]
    eligible_review = [
        {column: row[column] for column in review_columns} for row in eligible
    ]

    write_tsv(args.out_dir / "reference_prediction_disagreement.tsv", rows)
    write_tsv(args.out_dir / "eligible_disagreement_candidates.tsv", eligible_review)
    summary = {
        "status": "unvalidated_hypothesis_inventory",
        "source_run": str(args.run_dir),
        "source_config_hash": source_manifest.get("config_hash"),
        "fixed_oof_run": str(args.fixed_oof_run),
        "fixed_oof_config_hash": fixed_oof_manifest.get("config_hash"),
        "platt_source": (
            "one fold-invariant per-node conventional Platt map fit to the same "
            f"fixed layer-{args.layer}/C={args.C:g} model's complete LOUGO@70 "
            "OOF decision scores using count-smoothed targets and no penalty"
        ),
        "model": {
            "representation": config["features"]["name"],
            "layer": args.layer,
            "C": args.C,
            "penalty": config["model"]["params"]["clf__penalty"],
            "solver": config["model"]["params"]["clf__solver"],
            "trained_on_all_characterized": len(dataset.enzyme_ids),
        },
        "reference_sequences": len(reference_cache.ids),
        "reference_cache": str(args.reference_cache),
        "reference_cache_sha256": sha256_file(args.reference_cache),
        "mmseqs_version": mmseqs_version(),
        "pid_params": dict(PID_PARAMS),
        "candidate_eligible": len(eligible),
        "advisor_approval": {
            "approved_ids": sorted(ADVISOR_APPROVED_FASTA_IDS),
            "n_approved": len(ADVISOR_APPROVED_FASTA_IDS),
            "n_approved_in_eligible_table": sum(
                int(row["approved"]) for row in eligible
            ),
        },
        "ranking_policy": (
            "Only labels with a fitted positive Platt slope in the explicitly matched "
            f"layer-{args.layer} OOF run enter cross-label probability rankings. "
            "All eligible sequences are ranked independently; deeper OG lineage and broader "
            "OG species representation first; then genuine similarity-covered "
            "LR-versus-MMseqs2 conflicts before co-top agreement before similarity "
            "abstention; then larger bidirectional rank gap, higher direct-score "
            "rank and margin, "
            "lower characterized PID, and FASTA ID. Approval is annotation only and "
            "does not affect rank."
        ),
        "class_superclass_closure": {
            "pairs_checked": closure_pairs,
            "descendant_score_exceeds_ancestor": closure_violations,
            "interpretation": "observed score-order coherence diagnostic; no score correction",
        },
        "rankable_label_panel": {
            "rule": "fitted deployment Platt slope > 0 in the matched fixed-layer OOF run",
            "acceptor_classes": class_names,
            "acceptor_superclasses": superclass_names,
            "donors": donor_names,
        },
        "score_caveat": (
            f"Direct scores organize unvalidated hypotheses. Matched fixed-layer-{args.layer} "
            "conventional full-OOF Platt maps supply a necessary positive-slope "
            "rankability filter; "
            "they do not establish cross-label calibration or validate a prediction."
        ),
    }
    with (args.out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
