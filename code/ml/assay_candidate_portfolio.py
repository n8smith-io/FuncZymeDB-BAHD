#!/usr/bin/env python3
"""Build a QC-audited, class-balanced BAHD assay candidate portfolio.

This post-processes the exploratory all-reference prediction table.  It does
not promote its acceptor scores to probabilities.  Sequence completeness and
structure confidence are hard gates; evolutionary regime and method agreement
are retained as separate experimental-design axes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from similarity import PID_PARAMS, cluster_connected_components, mmseqs_version


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ROOT / "data/ml/exploratory/l35_all_data_reference/reference_prediction_disagreement.tsv"
DEFAULT_FASTA = ROOT / "data/orthology/unchar_BAHD.fa"
DEFAULT_FOLD_MANIFEST = ROOT / "data/structure/fold_manifest.json"
DEFAULT_STRUCTURES = ROOT / "data/structure/returned_esmfold2_20260806"
DEFAULT_OUT = ROOT / "data/ml/exploratory/l35_all_data_reference/assay_portfolio_class_balanced_qc.tsv"
DEFAULT_AUDIT = ROOT / "data/ml/exploratory/l35_all_data_reference/assay_candidate_qc_audit.tsv"

MODEL_SPECIES = {
    "Arabidopsis thaliana", "Brachypodium distachyon", "Glycine max",
    "Medicago truncatula", "Nicotiana benthamiana", "Nicotiana tabacum",
    "Oryza sativa", "Populus trichocarpa", "Solanum lycopersicum",
    "Sorghum bicolor", "Vitis vinifera", "Zea mays",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    p.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    p.add_argument("--fold-manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    p.add_argument("--structures", type=Path, default=DEFAULT_STRUCTURES)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    p.add_argument(
        "--candidate-union-summary",
        type=Path,
        help="Candidate-union-group provenance JSON (default: beside --output).",
    )
    p.add_argument(
        "--selection-mode",
        choices=("class-balanced", "top-confidence"),
        default="class-balanced",
        help=(
            "class-balanced retains the historical evidence-stratum portfolio; "
            "top-confidence ignores PID strata and selects distinct charless OGs."
        ),
    )
    p.add_argument(
        "--n-candidates",
        type=int,
        default=10,
        help="Number of distinct-OG candidates for --selection-mode top-confidence.",
    )
    p.add_argument(
        "--per-class", type=int, default=3,
        help="Maximum candidates per acceptor class in each evidence stratum (default: 3).",
    )
    p.add_argument(
        "--target-class", action="append", default=[],
        help="Acceptor class to retain; repeat as needed. Defaults to every class represented in both strata.",
    )
    p.add_argument("--min-length", type=int, default=400)
    p.add_argument("--max-length", type=int, default=520)
    p.add_argument("--min-plddt", type=float, default=0.80)
    p.add_argument("--max-low-plddt-fraction", type=float, default=0.20)
    return p.parse_args()


def read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    current = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            current = line[1:].split()[0]
            records[current] = ""
        elif current:
            records[current] += line.strip().upper()
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def augment_prediction_contract(rows: list[dict[str, str]], rows_path: Path) -> None:
    """Add complete donor ranks and frozen prediction provenance in place."""
    manifest_path = rows_path.parent / "manifest.json"
    donor_path = rows_path.parent / "predictions_donor.npz"
    if not manifest_path.is_file() or not donor_path.is_file():
        raise FileNotFoundError(
            "Candidate decision sheets require the inventory manifest and "
            "predictions_donor.npz beside --rows."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(donor_path, allow_pickle=False) as payload:
        donor_ids = [str(value) for value in payload["reference_ids"]]
        donor_names = [str(value).removeprefix("donor::") for value in payload["node_names"]]
        donor_scores = np.asarray(payload["calibrated_probability"], dtype=float)
    row_ids = [str(row["fasta_id"]) for row in rows]
    if donor_ids != row_ids:
        raise ValueError("Donor prediction rows differ from the candidate inventory rows.")
    if donor_scores.shape != (len(rows), len(donor_names)) or len(donor_names) < 2:
        raise ValueError("Candidate decision sheets require both donor score columns.")

    model = manifest.get("model") or {}
    method = (
        f"{model.get('representation', 'unknown')} layer-{model.get('layer', 'unknown')} "
        f"L2 logistic regression C={model.get('C', 'unknown')}"
    )
    for index, row in enumerate(rows):
        order = np.argsort(-donor_scores[index], kind="stable")
        for rank, column in enumerate(order[:2], start=1):
            row[f"donor_{rank}"] = donor_names[int(column)]
            row[f"donor_{rank}_probability"] = f"{donor_scores[index, int(column)]:.4f}"
        row["selected_prediction_method"] = method
        row["prediction_artifact_hash"] = str(manifest.get("source_config_hash", ""))
        row["fixed_oof_artifact_hash"] = str(manifest.get("fixed_oof_config_hash", ""))
        row["prediction_inventory_manifest_sha256"] = sha256_file(manifest_path)
        row["prediction_status"] = str(manifest.get("status", "unvalidated_hypothesis_inventory"))
        row["score_semantics"] = (
            "matched fixed-model full-OOF Platt diagnostic score; "
            "ranked unvalidated hypothesis; no thresholded annotation call"
        )


def confidence_record(structures: Path, digest: str) -> dict:
    if not digest:
        return {}
    for store in ("folded_esmfold2", "folded_esmfold2-fast"):
        path = structures / store / digest[:2] / digest / "confidence.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def as_float(value: str) -> float | None:
    try:
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


def add_qc(row: dict[str, str], sequence: str, confidence: dict, args: argparse.Namespace) -> dict[str, object]:
    plddt = [float(x) for x in confidence.get("plddt_per_residue", [])]
    mean = as_float(confidence.get("plddt_mean", ""))
    low_fraction = sum(x < 0.70 for x in plddt) / len(plddt) if plddt else None
    length_ok = args.min_length <= len(sequence) <= args.max_length
    motif_hxxxd = bool(re.search(r"H...D", sequence))
    # Exact DFGWG is useful audit evidence but is not a hard gate: documented
    # BAHDs contain conservative variants of the second motif.
    motif_dfgwg = "DFGWG" in sequence
    structure_ok = (
        mean is not None and mean >= args.min_plddt and
        low_fraction is not None and low_fraction <= args.max_low_plddt_fraction
    )
    qc_pass = bool(sequence and length_ok and motif_hxxxd and structure_ok)
    pid = as_float(row.get("nearest_characterized_pid", ""))
    regime = (
        "LOOGO_only_sequence_near" if pid is not None and pid >= 0.70
        else "LOUGO70_analogue" if pid is None or pid < 0.70
        else ""
    )
    comparison = row.get("comparison_status", "")
    evidence_tier = (
        "confirmatory_agreement" if comparison == "lr_top_is_similarity_co_top"
        else "extrapolative_disagreement" if comparison in {"rank_disagreement", "similarity_abstention"}
        else "unclassified"
    )
    reasons = []
    if not sequence: reasons.append("missing_sequence")
    if sequence and not length_ok: reasons.append("noncanonical_length")
    if sequence and not motif_hxxxd: reasons.append("missing_HxxxD")
    if mean is None: reasons.append("missing_structure_confidence")
    elif mean < args.min_plddt: reasons.append("low_mean_plddt")
    if low_fraction is not None and low_fraction > args.max_low_plddt_fraction:
        reasons.append("excess_low_plddt")
    return {
        **row,
        "sequence_length": len(sequence) if sequence else "",
        "mean_plddt": "" if mean is None else f"{mean:.4f}",
        "fraction_plddt_below_0_70": "" if low_fraction is None else f"{low_fraction:.4f}",
        "has_HxxxD": motif_hxxxd,
        "has_exact_DFGWG": motif_dfgwg,
        "sequence_structure_qc_pass": qc_pass,
        "qc_exclusion_reasons": "|".join(reasons),
        "generalization_regime": regime,
        "evidence_tier": evidence_tier,
        "model_species": row.get("species", "") in MODEL_SPECIES,
    }


def priority(row: dict[str, object]) -> tuple:
    return (
        -int(as_bool(str(row["model_species"]))),
        -float(row.get("acceptor_class_1_probability") or 0),
        -float(row.get("lr_top_class_margin") or 0),
        -int(row.get("n_og_species") or 0),
        str(row.get("fasta_id", "")),
    )


def charless_qc_row(row: dict[str, object]) -> bool:
    """Eligibility rule for the PID-agnostic top-confidence assay panel."""
    return bool(
        as_bool(str(row.get("sequence_structure_qc_pass", "")))
        and as_bool(str(row.get("charless_og", "")))
        and str(row.get("orthogroup", ""))
    )


def top_confidence_key(row: dict[str, object]) -> tuple:
    """Transparent acceptor-first model-confidence ordering."""
    return (
        -float(row.get("acceptor_class_1_probability") or 0),
        -float(row.get("donor_1_probability") or 0),
        -float(row.get("lr_top_class_margin") or 0),
        str(row.get("fasta_id", "")),
    )


def choose_top_confidence_distinct_ogs(
    rows: list[dict[str, object]], n_candidates: int = 10
) -> list[dict[str, object]]:
    """Choose the highest-scoring QC-passing representative from distinct charless OGs."""
    if n_candidates < 1:
        raise ValueError("n_candidates must be at least 1")
    eligible = sorted(
        (row for row in rows if charless_qc_row(row)),
        key=top_confidence_key,
    )
    selected: list[dict[str, object]] = []
    used_ogs: set[str] = set()
    within_og_counts: defaultdict[str, int] = defaultdict(int)
    for row in eligible:
        orthogroup = str(row["orthogroup"])
        within_og_counts[orthogroup] += 1
        row["confidence_within_og_rank"] = within_og_counts[orthogroup]
        if orthogroup in used_ogs:
            continue
        chosen = dict(row)
        chosen["selection_rank"] = len(selected) + 1
        chosen["selection_status"] = "proposed_primary"
        chosen["selection_rationale"] = (
            "QC-passing charless OG; highest available model-confidence order; "
            "first selected representative from this OG"
        )
        chosen["pid_used_for_selection"] = False
        selected.append(chosen)
        used_ogs.add(orthogroup)
        if len(selected) == n_candidates:
            break
    if len(selected) != n_candidates:
        raise RuntimeError(
            f"Requested {n_candidates} distinct charless OGs but selected {len(selected)}."
        )
    return selected


def candidate_pool_row(row: dict[str, object]) -> bool:
    """Return whether a row enters the frozen candidate-union-group graph."""
    return bool(
        as_bool(str(row.get("sequence_structure_qc_pass", "")))
        and as_bool(str(row.get("charless_og", "")))
        and row.get("generalization_regime") == "LOUGO70_analogue"
        and row.get("evidence_tier")
        in {"confirmatory_agreement", "extrapolative_disagreement"}
    )


def assign_candidate_union_groups(
    rows: list[dict[str, object]],
    sequences: dict[str, str],
    *,
    pid_component_by_id: dict[str, str] | None = None,
) -> dict[str, object]:
    """Persist components from the union of same-OG and >=70%-PID edges.

    ``pid_component_by_id`` is injectable so the deterministic graph merge can
    be unit-tested without invoking MMseqs2.  Production calls omit it and use
    the repository's pinned connected-component identity implementation.
    """
    candidates = [row for row in rows if candidate_pool_row(row)]
    ids = [str(row["fasta_id"]) for row in candidates]
    candidate_sequences = {fasta_id: sequences.get(fasta_id, "") for fasta_id in ids}
    missing = sorted(fasta_id for fasta_id, sequence in candidate_sequences.items() if not sequence)
    if missing:
        raise ValueError(
            f"Candidate-union grouping is missing {len(missing)} sequence(s): {missing[:5]}"
        )

    pid_summary: dict[str, object]
    if pid_component_by_id is None:
        clustered = cluster_connected_components(
            candidate_sequences,
            0.70,
            max_component_fraction=None,
        )
        pid_component_by_id = clustered.cluster_of
        pid_summary = clustered.summary()
    else:
        missing_components = sorted(set(ids) - set(pid_component_by_id))
        if missing_components:
            raise ValueError(
                "Candidate PID component mapping is incomplete: "
                f"{missing_components[:5]}"
            )
        counts: defaultdict[str, int] = defaultdict(int)
        for fasta_id in ids:
            counts[str(pid_component_by_id[fasta_id])] += 1
        sizes = sorted(counts.values(), reverse=True)
        pid_summary = {
            "min_seq_id": 0.70,
            "n_sequences": len(ids),
            "n_components": len(counts),
            "largest_component": sizes[0] if sizes else 0,
        }

    parent = {fasta_id: fasta_id for fasta_id in ids}

    def find(fasta_id: str) -> str:
        while parent[fasta_id] != fasta_id:
            parent[fasta_id] = parent[parent[fasta_id]]
            fasta_id = parent[fasta_id]
        return fasta_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            keep, merge = sorted((left_root, right_root))
            parent[merge] = keep

    for key in ("orthogroup",):
        first: dict[str, str] = {}
        for row in candidates:
            value, fasta_id = str(row.get(key, "")), str(row["fasta_id"])
            if value:
                union(fasta_id, first.setdefault(value, fasta_id))
    first_pid: dict[str, str] = {}
    for fasta_id in ids:
        component = str(pid_component_by_id[fasta_id])
        union(fasta_id, first_pid.setdefault(component, fasta_id))

    members_by_root: defaultdict[str, list[str]] = defaultdict(list)
    for fasta_id in ids:
        members_by_root[find(fasta_id)].append(fasta_id)
    group_by_id: dict[str, tuple[str, int]] = {}
    for members in members_by_root.values():
        ordered = sorted(members)
        digest = hashlib.sha256("\n".join(ordered).encode()).hexdigest()[:12]
        for fasta_id in ordered:
            group_by_id[fasta_id] = (f"CUG-{digest}", len(ordered))

    for row in rows:
        group = group_by_id.get(str(row["fasta_id"]))
        row["candidate_union_group_id"] = group[0] if group else ""
        row["candidate_union_group_size"] = group[1] if group else ""

    combined_sizes = sorted((len(members) for members in members_by_root.values()), reverse=True)
    return {
        "definition": "connected component of same-OG or candidate-candidate PID >= 0.70 edges",
        "candidate_sequences": len(ids),
        "candidate_union_groups": len(members_by_root),
        "largest_candidate_union_group": combined_sizes[0] if combined_sizes else 0,
        "candidate_union_group_singletons": sum(size == 1 for size in combined_sizes),
        "pid_components": pid_summary,
    }


def choose_portfolio(
    rows: list[dict[str, object]], per_class: int, requested_classes: list[str] | None = None
) -> list[dict[str, object]]:
    if per_class < 1:
        raise ValueError("per_class must be at least 1")
    eligible = [row for row in rows if candidate_pool_row(row)]
    pools = {
        "confirmatory": sorted([
            r for r in eligible
            if r["generalization_regime"] == "LOUGO70_analogue"
            and r["evidence_tier"] == "confirmatory_agreement"
        ], key=priority),
        "extrapolative": sorted([
            r for r in eligible
            if r["generalization_regime"] == "LOUGO70_analogue"
            and r["evidence_tier"] == "extrapolative_disagreement"
        ], key=priority),
    }
    pool_classes = {
        label: {str(r["acceptor_class_1"]) for r in pool}
        for label, pool in pools.items()
    }
    shared_classes = pool_classes["confirmatory"] & pool_classes["extrapolative"]
    target_classes = list(dict.fromkeys(requested_classes or sorted(shared_classes)))

    # Allocate sparse classes first so an abundant class cannot consume the only
    # QC-passing OG available to a rare class. OG uniqueness is global across
    # both evidence strata; species diversity is preferred within model species.
    class_order = sorted(
        target_classes,
        key=lambda wanted: (
            min(
                len({str(r["orthogroup"]) for r in pools[label] if r["acceptor_class_1"] == wanted})
                for label in pools
            ),
            wanted,
        ),
    )
    selected_by_stratum: dict[str, dict[str, list[dict[str, object]]]] = {
        label: defaultdict(list) for label in pools
    }
    used_groups: set[str] = set()
    used_species: set[str] = set()

    def take_one(label: str, wanted: str) -> bool:
        candidates = [
            row for row in pools[label]
            if row["acceptor_class_1"] == wanted
            and str(row.get("candidate_union_group_id") or row["orthogroup"])
            not in used_groups
        ]
        if not candidates:
            return False
        candidates.sort(key=lambda row: (
            -int(as_bool(str(row["model_species"]))),
            int(str(row.get("species", "")) in used_species),
            *priority(row)[1:],
        ))
        row = candidates[0]
        selected_by_stratum[label][wanted].append(row)
        used_groups.add(str(row.get("candidate_union_group_id") or row["orthogroup"]))
        used_species.add(str(row.get("species", "")))
        return True

    for wanted in class_order:
        stratum_order = sorted(
            pools,
            key=lambda label: len({
                str(row["orthogroup"]) for row in pools[label]
                if row["acceptor_class_1"] == wanted
            }),
        )
        for _ in range(per_class):
            # Allocate the scarcer evidence stratum first within each class.
            for label in stratum_order:
                take_one(label, wanted)

    controls = [row for wanted in target_classes for row in selected_by_stratum["confirmatory"][wanted]]
    hard = [row for wanted in target_classes for row in selected_by_stratum["extrapolative"][wanted]]
    control_classes = {str(row["acceptor_class_1"]) for row in controls}
    hard_classes = {str(row["acceptor_class_1"]) for row in hard}
    chosen: list[dict[str, object]] = []
    for label, group in (("confirmatory", controls), ("extrapolative", hard)):
        class_ranks: defaultdict[str, int] = defaultdict(int)
        for index, row in enumerate(group, 1):
            selected = dict(row)
            wanted = str(row["acceptor_class_1"])
            class_ranks[wanted] += 1
            selected["portfolio_stratum"] = label
            selected["stratum_rank"] = index
            selected["class_rank"] = class_ranks[wanted]
            selected["portfolio_role"] = "primary" if class_ranks[wanted] == 1 else "backup"
            selected["class_matched_across_strata"] = wanted in (hard_classes & control_classes)
            selected["within_group_representative"] = True
            chosen.append(selected)
    return chosen


def write_tsv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows available for {path}")
    fields = columns or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    args = parse_args()
    sequences = read_fasta(args.fasta)
    manifest = json.loads(args.fold_manifest.read_text(encoding="utf-8"))
    with args.rows.open(encoding="utf-8", newline="") as handle:
        source = list(csv.DictReader(handle, delimiter="\t"))
    augment_prediction_contract(source, args.rows)
    audited = []
    for row in source:
        fasta_id = row["fasta_id"]
        digest = manifest.get("id_to_hash", {}).get(fasta_id, "")
        audited.append(add_qc(row, sequences.get(fasta_id, ""), confidence_record(args.structures, digest), args))
    if args.selection_mode == "top-confidence":
        selection = choose_top_confidence_distinct_ogs(audited, args.n_candidates)
        summary_path = args.candidate_union_summary or args.output.with_suffix(".json")
        summary = {
            "status": "proposed_unvalidated_assay_hypotheses",
            "selection_mode": "top-confidence",
            "eligibility": "sequence/structure QC passes and assigned OG has no characterized member",
            "pid_policy": "reported descriptively; not used for eligibility, stratification, or ranking",
            "ranking": [
                "acceptor top-1 matched-Platt diagnostic score descending",
                "donor top-1 matched-Platt diagnostic score descending",
                "acceptor top-1/top-2 margin descending",
                "FASTA ID ascending deterministic tie break",
            ],
            "distinct_og_policy": "at most one selected sequence per orthogroup",
            "eligible_sequences": sum(charless_qc_row(row) for row in audited),
            "eligible_orthogroups": len(
                {str(row["orthogroup"]) for row in audited if charless_qc_row(row)}
            ),
            "selected_candidates": len(selection),
            "selected_orthogroups": len({str(row["orthogroup"]) for row in selection}),
            "prediction_artifact_hash": selection[0]["prediction_artifact_hash"],
            "fixed_oof_artifact_hash": selection[0]["fixed_oof_artifact_hash"],
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        selection_columns = [
            "selection_rank", "selection_status", "selection_rationale",
            "pid_used_for_selection", "fasta_id", "approved", "species", "orthogroup",
            "confidence_within_og_rank", "acceptor_class_1", "acceptor_class_1_probability",
            "acceptor_class_2", "acceptor_class_2_probability",
            "acceptor_class_3", "acceptor_class_3_probability",
            "acceptor_superclass_1", "acceptor_superclass_1_probability",
            "acceptor_superclass_2", "acceptor_superclass_2_probability",
            "acceptor_superclass_3", "acceptor_superclass_3_probability",
            "donor_1", "donor_1_probability", "donor_2", "donor_2_probability",
            "lr_top_class_margin", "nearest_characterized_id", "nearest_characterized_pid",
            "nearest_characterized_query_coverage", "nearest_characterized_target_coverage",
            "sequence_length", "mean_plddt", "fraction_plddt_below_0_70",
            "has_HxxxD", "has_exact_DFGWG", "sequence_structure_qc_pass", "charless_og",
            "og_narrowest_common_lineage", "og_lineage_level", "og_lineage_depth",
            "n_og_species", "n_uncharacterized_og_members", "selected_prediction_method",
            "prediction_artifact_hash", "fixed_oof_artifact_hash",
            "prediction_inventory_manifest_sha256", "prediction_status", "score_semantics",
        ]
        write_tsv(args.output, selection, selection_columns)
        print(json.dumps({**summary, "output": str(args.output), "summary": str(summary_path)}, indent=2))
        return 0

    within_og_counts: defaultdict[str, int] = defaultdict(int)
    ranked_candidates = sorted(
        (row for row in audited if candidate_pool_row(row)),
        key=lambda row: int(str(row.get("candidate_rank") or 10**9)),
    )
    for row in ranked_candidates:
        orthogroup = str(row.get("orthogroup", ""))
        within_og_counts[orthogroup] += 1
        row["within_og_rank"] = within_og_counts[orthogroup]
    for row in audited:
        row.setdefault("within_og_rank", "")
    union_summary = assign_candidate_union_groups(audited, sequences)
    summary_path = args.candidate_union_summary or args.output.parent / "candidate_union_groups.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                **union_summary,
                "mmseqs_version": mmseqs_version(),
                "pid_params": PID_PARAMS,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    audit_columns = [
        "fasta_id", "approved", "species", "orthogroup", "acceptor_class_1",
        "acceptor_class_1_probability", "comparison_status", "nearest_characterized_pid",
        "charless_og", "lr_top_class_positive_platt_slope", "lr_top_class_margin",
        "sequence_length", "mean_plddt", "fraction_plddt_below_0_70", "has_HxxxD",
        "has_exact_DFGWG", "sequence_structure_qc_pass", "qc_exclusion_reasons",
        "generalization_regime", "evidence_tier", "model_species",
        "candidate_union_group_id", "candidate_union_group_size",
        "candidate_rank", "within_og_rank", "selected_prediction_method",
        "prediction_artifact_hash", "fixed_oof_artifact_hash",
        "prediction_inventory_manifest_sha256", "prediction_status", "score_semantics",
    ]
    write_tsv(args.audit, audited, audit_columns)
    portfolio = choose_portfolio(audited, args.per_class, args.target_class)
    portfolio_columns = [
        "portfolio_stratum", "stratum_rank", "acceptor_class_1", "class_rank",
        "portfolio_role", "class_matched_across_strata",
        "candidate_union_group_id", "candidate_union_group_size",
        "within_group_representative",
        *[
            column
            for column in audit_columns
            if column
            not in {
                "acceptor_class_1",
                "candidate_union_group_id",
                "candidate_union_group_size",
            }
        ],
        "acceptor_class_2", "acceptor_class_2_probability",
        "acceptor_class_3", "acceptor_class_3_probability",
        "acceptor_superclass_1", "acceptor_superclass_1_probability",
        "acceptor_superclass_2", "acceptor_superclass_2_probability",
        "acceptor_superclass_3", "acceptor_superclass_3_probability",
        "donor_1", "donor_1_probability", "donor_2", "donor_2_probability",
        "og_narrowest_common_lineage", "og_lineage_level", "og_lineage_depth",
        "n_og_species", "n_uncharacterized_og_members",
        "nearest_characterized_id", "nearest_characterized_query_coverage",
        "nearest_characterized_target_coverage",
    ]
    write_tsv(args.output, portfolio, portfolio_columns)
    print(json.dumps({
        "audited": len(audited), "qc_pass": sum(bool(r["sequence_structure_qc_pass"]) for r in audited),
        "portfolio": len(portfolio), "output": str(args.output), "audit": str(args.audit),
        "candidate_union_summary": str(summary_path), **union_summary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
