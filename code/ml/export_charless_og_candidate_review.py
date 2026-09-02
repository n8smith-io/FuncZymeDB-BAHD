#!/usr/bin/env python3
"""Export a compact, human-filterable inventory of every charless-OG BAHD.

This is a review table, not a selector.  It does not exclude or rank candidates
by PID, prediction score, species, class, or QC.  Rows are grouped by their top
predicted acceptor superclass and ordered by that score within each group.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from bahd_reference_qc import (
    DEFAULT_TAIL_QUANTILE,
    LOW_PLDDT_CUTOFF,
    confidence_record,
    derive_reference_thresholds,
    load_population_metrics,
    population_summary,
    read_fasta,
    sequence_qc_metrics,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "data/ml/exploratory/l33_all_data_reference/reference_prediction_disagreement.tsv"
DEFAULT_FASTA = ROOT / "data/orthology/unchar_BAHD.fa"
DEFAULT_CHARACTERIZED_FASTA = ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_FOLD_MANIFEST = ROOT / "data/structure/fold_manifest.json"
DEFAULT_STRUCTURES = ROOT / "data/structure/returned_esmfold2_20260806"
DEFAULT_FIXED_OOF = ROOT / "data/ml/results/42b4df69afe1"
DEFAULT_OUTPUT = ROOT / "data/ml/exploratory/l33_all_data_reference/charless_og_candidate_review.tsv"


COLUMNS = [
    "fasta_id",
    "species",
    "orthogroup",
    "og_narrowest_common_lineage",
    "og_lineage_level",
    "og_lineage_depth",
    "n_og_species",
    "n_uncharacterized_og_members",
    "rank_within_og",
    "superclass_group_rank",
    "predicted_acceptor_superclass_1",
    "predicted_acceptor_superclass_1_score",
    "predicted_acceptor_superclass_2",
    "predicted_acceptor_superclass_2_score",
    "predicted_acceptor_superclass_3",
    "predicted_acceptor_superclass_3_score",
    "predicted_donor_1",
    "predicted_donor_1_score",
    "predicted_donor_2",
    "predicted_donor_2_score",
    "nearest_characterized_enzyme",
    "nearest_characterized_recorded_superclasses",
    "nearest_characterized_recorded_classes",
    "nearest_characterized_recorded_donors",
    "nearest_characterized_pid",
    "nearest_characterized_query_coverage",
    "nearest_characterized_target_coverage",
    "nearest_characterized_bitscore",
    "sequence_length",
    "length_gate_min",
    "length_gate_max",
    "length_gate_pass",
    "structure_data_available",
    "mean_plddt",
    "fraction_plddt_below_0_70",
    "mean_plddt_gate_min",
    "low_plddt_fraction_gate_max",
    "mean_plddt_gate_pass",
    "low_plddt_fraction_gate_pass",
    "structure_gate_pass",
    "HxxxD_motif_pass",
    "exact_DFGWG_motif_present",
    "all_construct_qc_gates_pass",
    "core_95pct_qc_pass",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument(
        "--characterized-fasta", type=Path, default=DEFAULT_CHARACTERIZED_FASTA
    )
    parser.add_argument("--fold-manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    parser.add_argument("--structures", type=Path, default=DEFAULT_STRUCTURES)
    parser.add_argument("--fixed-oof-run", type=Path, default=DEFAULT_FIXED_OOF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--qc-baseline-output",
        type=Path,
        help="default: <output stem>.qc_baseline.json",
    )
    parser.add_argument(
        "--reference-tail-quantile",
        type=float,
        default=0.0,
        help="primary characterized-reference tail probability; default 0 uses "
        "the complete observed length and structure ranges. The central 95%% "
        "reference envelope is always retained as core_95pct_qc_pass.",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        help="explicit override; otherwise derived from characterized BAHDs",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        help="explicit override; otherwise derived from characterized BAHDs",
    )
    parser.add_argument(
        "--min-plddt",
        type=float,
        help="explicit override; otherwise derived from characterized BAHDs",
    )
    parser.add_argument(
        "--max-low-plddt-fraction",
        type=float,
        help="explicit override; otherwise derived from characterized BAHDs",
    )
    return parser.parse_args()


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def load_recorded_labels(run_dir: Path, task: str) -> dict[str, dict[str, list[str]]]:
    """Return characterized ground-truth labels grouped by ontology level."""
    with np.load(run_dir / f"predictions_{task}.npz", allow_pickle=True) as payload:
        ids = [str(value) for value in payload["enzyme_ids"]]
        nodes = [str(value) for value in payload["node_names"]]
        truth = np.asarray(payload["y_true"], dtype=int)
    result: dict[str, dict[str, list[str]]] = {}
    for row_index, enzyme_id in enumerate(ids):
        levels: defaultdict[str, list[str]] = defaultdict(list)
        for column, node in enumerate(nodes):
            if truth[row_index, column] != 1:
                continue
            level, name = node.split("::", 1)
            levels[level].append(name)
        result[enzyme_id] = {
            level: sorted(names) for level, names in levels.items()
        }
    return result


def load_reference_donors(path: Path, expected_ids: list[str]) -> dict[str, list[tuple[str, float]]]:
    with np.load(path, allow_pickle=False) as payload:
        ids = [str(value) for value in payload["reference_ids"]]
        names = [str(value).removeprefix("donor::") for value in payload["node_names"]]
        scores = np.asarray(payload["calibrated_probability"], dtype=float)
    if ids != expected_ids:
        raise ValueError("Reference donor prediction rows differ from the review inventory.")
    return {
        fasta_id: [
            (names[int(column)], float(scores[row_index, int(column)]))
            for column in np.argsort(-scores[row_index], kind="stable")
        ]
        for row_index, fasta_id in enumerate(ids)
    }


def gate_columns(
    sequence: str,
    confidence: dict,
    *,
    min_length: int,
    max_length: int,
    min_plddt: float,
    max_low_plddt_fraction: float,
    core_min_length: int,
    core_max_length: int,
    core_min_plddt: float,
    core_max_low_plddt_fraction: float,
) -> dict[str, object]:
    metrics = sequence_qc_metrics(sequence, confidence)
    mean = metrics["mean_plddt"]
    low_fraction = metrics["low_plddt_fraction"]
    length_pass = min_length <= len(sequence) <= max_length
    structure_available = mean is not None and low_fraction is not None
    mean_pass = mean is not None and mean >= min_plddt
    low_fraction_pass = low_fraction is not None and low_fraction <= max_low_plddt_fraction
    structure_pass = structure_available and mean_pass and low_fraction_pass
    motif_pass = bool(re.search(r"H...D", sequence))
    core_length_pass = core_min_length <= len(sequence) <= core_max_length
    core_structure_pass = bool(
        structure_available
        and mean >= core_min_plddt
        and low_fraction <= core_max_low_plddt_fraction
    )
    return {
        "sequence_length": len(sequence),
        "length_gate_min": min_length,
        "length_gate_max": max_length,
        "length_gate_pass": int(length_pass),
        "structure_data_available": int(structure_available),
        "mean_plddt": "" if mean is None else f"{mean:.4f}",
        "fraction_plddt_below_0_70": "" if low_fraction is None else f"{low_fraction:.4f}",
        "mean_plddt_gate_min": f"{min_plddt:.4f}",
        "low_plddt_fraction_gate_max": f"{max_low_plddt_fraction:.4f}",
        "mean_plddt_gate_pass": int(mean_pass),
        "low_plddt_fraction_gate_pass": int(low_fraction_pass),
        "structure_gate_pass": int(structure_pass),
        "HxxxD_motif_pass": int(motif_pass),
        "exact_DFGWG_motif_present": int("DFGWG" in sequence),
        "all_construct_qc_gates_pass": int(length_pass and structure_pass and motif_pass),
        "core_95pct_qc_pass": int(
            core_length_pass and core_structure_pass and motif_pass
        ),
    }


def prediction_sort_key(row: dict[str, object]) -> tuple:
    return (
        str(row["predicted_acceptor_superclass_1"]).casefold(),
        -float(row["predicted_acceptor_superclass_1_score"]),
        str(row["fasta_id"]),
    )


def main() -> int:
    args = parse_args()
    with args.rows.open(encoding="utf-8", newline="") as handle:
        source = list(csv.DictReader(handle, delimiter="\t"))
    source_ids = [str(row["fasta_id"]) for row in source]
    donors = load_reference_donors(args.rows.parent / "predictions_donor.npz", source_ids)
    acceptor_truth = load_recorded_labels(args.fixed_oof_run, "acceptor")
    donor_truth = load_recorded_labels(args.fixed_oof_run, "donor")
    sequences = read_fasta(args.fasta)
    characterized_sequences = read_fasta(args.characterized_fasta)
    fold_manifest = json.loads(args.fold_manifest.read_text(encoding="utf-8"))
    characterized_metrics, missing_characterized_structures = load_population_metrics(
        characterized_sequences, fold_manifest, args.structures
    )
    if missing_characterized_structures:
        preview = ", ".join(missing_characterized_structures[:5])
        raise RuntimeError(
            f"Structure confidence is missing for {len(missing_characterized_structures)} "
            f"characterized BAHDs ({preview}). The QC baseline must be complete."
        )
    derived_thresholds = derive_reference_thresholds(
        characterized_metrics, tail_quantile=args.reference_tail_quantile
    )
    core_95pct_thresholds = derive_reference_thresholds(
        characterized_metrics, tail_quantile=DEFAULT_TAIL_QUANTILE
    )
    thresholds = {
        "min_length": derived_thresholds["min_length"]
        if args.min_length is None
        else args.min_length,
        "max_length": derived_thresholds["max_length"]
        if args.max_length is None
        else args.max_length,
        "min_plddt": derived_thresholds["min_plddt"]
        if args.min_plddt is None
        else args.min_plddt,
        "max_low_plddt_fraction": derived_thresholds["max_low_plddt_fraction"]
        if args.max_low_plddt_fraction is None
        else args.max_low_plddt_fraction,
    }
    if int(thresholds["min_length"]) > int(thresholds["max_length"]):
        raise ValueError("min_length cannot exceed max_length.")
    if not 0 <= float(thresholds["min_plddt"]) <= 1:
        raise ValueError("min_plddt must be in [0, 1].")
    if not 0 <= float(thresholds["max_low_plddt_fraction"]) <= 1:
        raise ValueError("max_low_plddt_fraction must be in [0, 1].")
    reference_length_pass = {
        fasta_id
        for fasta_id, metrics in characterized_metrics.items()
        if int(thresholds["min_length"])
        <= int(metrics["sequence_length"])
        <= int(thresholds["max_length"])
    }
    reference_structure_pass = {
        fasta_id
        for fasta_id, metrics in characterized_metrics.items()
        if float(metrics["mean_plddt"]) >= float(thresholds["min_plddt"])
        and float(metrics["low_plddt_fraction"])
        <= float(thresholds["max_low_plddt_fraction"])
    }
    reference_core_95pct_pass = {
        fasta_id
        for fasta_id, metrics in characterized_metrics.items()
        if int(core_95pct_thresholds["min_length"])
        <= int(metrics["sequence_length"])
        <= int(core_95pct_thresholds["max_length"])
        and float(metrics["mean_plddt"])
        >= float(core_95pct_thresholds["min_plddt"])
        and float(metrics["low_plddt_fraction"])
        <= float(core_95pct_thresholds["max_low_plddt_fraction"])
    }

    rows: list[dict[str, object]] = []
    candidate_metrics: dict[str, dict[str, float | int | None]] = {}
    for source_row in source:
        if not as_bool(source_row.get("charless_og", "")):
            continue
        fasta_id = str(source_row["fasta_id"])
        nearest = str(source_row.get("nearest_characterized_id", ""))
        digest = str((fold_manifest.get("id_to_hash") or {}).get(fasta_id, ""))
        if fasta_id not in sequences:
            raise ValueError(f"Review ID {fasta_id!r} is absent from {args.fasta}.")
        sequence = sequences[fasta_id]
        confidence = confidence_record(args.structures, digest)
        candidate_metrics[fasta_id] = sequence_qc_metrics(sequence, confidence)
        donor_ranks = donors[fasta_id]
        nearest_acceptor = acceptor_truth.get(nearest, {})
        nearest_donor = donor_truth.get(nearest, {})
        row: dict[str, object] = {
            "fasta_id": fasta_id,
            "species": source_row.get("species", ""),
            "orthogroup": source_row.get("orthogroup", ""),
            "predicted_acceptor_superclass_1": source_row["acceptor_superclass_1"],
            "predicted_acceptor_superclass_1_score": source_row["acceptor_superclass_1_probability"],
            "predicted_acceptor_superclass_2": source_row["acceptor_superclass_2"],
            "predicted_acceptor_superclass_2_score": source_row["acceptor_superclass_2_probability"],
            "predicted_acceptor_superclass_3": source_row["acceptor_superclass_3"],
            "predicted_acceptor_superclass_3_score": source_row["acceptor_superclass_3_probability"],
            "predicted_donor_1": donor_ranks[0][0],
            "predicted_donor_1_score": f"{donor_ranks[0][1]:.4f}",
            "predicted_donor_2": donor_ranks[1][0],
            "predicted_donor_2_score": f"{donor_ranks[1][1]:.4f}",
            "nearest_characterized_enzyme": nearest,
            "nearest_characterized_recorded_superclasses": " | ".join(nearest_acceptor.get("superclass", [])),
            "nearest_characterized_recorded_classes": " | ".join(nearest_acceptor.get("class", [])),
            "nearest_characterized_recorded_donors": " | ".join(nearest_donor.get("donor", [])),
            "nearest_characterized_pid": source_row.get("nearest_characterized_pid", ""),
            "nearest_characterized_query_coverage": source_row.get("nearest_characterized_query_coverage", ""),
            "nearest_characterized_target_coverage": source_row.get("nearest_characterized_target_coverage", ""),
            "nearest_characterized_bitscore": source_row.get("nearest_characterized_bitscore", ""),
            "og_narrowest_common_lineage": source_row.get("og_narrowest_common_lineage", ""),
            "og_lineage_level": source_row.get("og_lineage_level", ""),
            "og_lineage_depth": source_row.get("og_lineage_depth", ""),
            "n_og_species": source_row.get("n_og_species", ""),
            "n_uncharacterized_og_members": source_row.get("n_uncharacterized_og_members", ""),
            **gate_columns(
                sequence,
                confidence,
                min_length=int(thresholds["min_length"]),
                max_length=int(thresholds["max_length"]),
                min_plddt=float(thresholds["min_plddt"]),
                max_low_plddt_fraction=float(
                    thresholds["max_low_plddt_fraction"]
                ),
                core_min_length=int(core_95pct_thresholds["min_length"]),
                core_max_length=int(core_95pct_thresholds["max_length"]),
                core_min_plddt=float(core_95pct_thresholds["min_plddt"]),
                core_max_low_plddt_fraction=float(
                    core_95pct_thresholds["max_low_plddt_fraction"]
                ),
            ),
        }
        rows.append(row)

    within_og_rank: defaultdict[str, int] = defaultdict(int)
    for row in sorted(
        rows,
        key=lambda value: (
            str(value["orthogroup"]),
            -float(value["predicted_acceptor_superclass_1_score"]),
            str(value["fasta_id"]),
        ),
    ):
        orthogroup = str(row["orthogroup"])
        within_og_rank[orthogroup] += 1
        row["rank_within_og"] = within_og_rank[orthogroup]

    rows.sort(key=prediction_sort_key)
    superclass_counts: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        superclass = str(row["predicted_acceptor_superclass_1"])
        superclass_counts[superclass] += 1
        row["superclass_group_rank"] = superclass_counts[superclass]

    if not rows:
        raise RuntimeError("No charless-OG rows were available for review export.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    baseline_output = args.qc_baseline_output or args.output.with_name(
        f"{args.output.stem}.qc_baseline.json"
    )
    summary = {
        "output": str(args.output),
        "rows": len(rows),
        "orthogroups": len({str(row["orthogroup"]) for row in rows}),
        "top_superclasses": len(
            {str(row["predicted_acceptor_superclass_1"]) for row in rows}
        ),
        "reference": {
            "characterized_fasta": str(args.characterized_fasta),
            "fold_manifest": str(args.fold_manifest),
            "structures": str(args.structures),
            "low_plddt_residue_cutoff": LOW_PLDDT_CUTOFF,
            "population": population_summary(characterized_metrics),
            "derived_thresholds": derived_thresholds,
            "core_95pct_thresholds": core_95pct_thresholds,
            "applied_gate_counts": {
                "length_gate_pass": len(reference_length_pass),
                "structure_gate_pass": len(reference_structure_pass),
                "length_and_structure_gate_pass": len(
                    reference_length_pass & reference_structure_pass
                ),
            },
            "core_95pct_length_and_structure_gate_pass": len(
                reference_core_95pct_pass
            ),
        },
        "applied_thresholds": thresholds,
        "primary_qc_envelope": (
            "complete characterized-reference observed bounds"
            if args.reference_tail_quantile == 0
            and all(
                getattr(args, key) is None
                for key in (
                    "min_length",
                    "max_length",
                    "min_plddt",
                    "max_low_plddt_fraction",
                )
            )
            else "characterized-reference quantile envelope with CLI overrides as recorded"
        ),
        "core_95pct_thresholds": core_95pct_thresholds,
        "threshold_source": {
            key: "characterized_reference" if getattr(args, key) is None else "cli_override"
            for key in (
                "min_length",
                "max_length",
                "min_plddt",
                "max_low_plddt_fraction",
            )
        },
        "candidate_population": population_summary(candidate_metrics),
        "gate_counts": {
            "length_gate_pass": sum(int(row["length_gate_pass"]) for row in rows),
            "structure_gate_pass": sum(int(row["structure_gate_pass"]) for row in rows),
            "all_construct_qc_gates_pass": sum(
                int(row["all_construct_qc_gates_pass"]) for row in rows
            ),
            "core_95pct_qc_pass": sum(
                int(row["core_95pct_qc_pass"]) for row in rows
            ),
        },
    }
    baseline_output.parent.mkdir(parents=True, exist_ok=True)
    baseline_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "qc_baseline_output": str(baseline_output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
