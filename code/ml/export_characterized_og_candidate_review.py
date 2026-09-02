#!/usr/bin/env python3
"""Export a char-OG review table parallel to the charless-OG inventory.

This is a review table, not an automatic five-candidate selector. Rows are
grouped by their first-ranked predicted acceptor superclass and ordered by that
superclass's score. ``superclass_group_rank`` is therefore the within-
superclass rank requested for review. ``rank_within_og`` orders members of the
same OG by the score of each member's first-ranked superclass, exactly as in
``export_charless_og_candidate_review.py``.

The three model-ranked superclasses and both donors are preserved without
percentile transforms. Characterized-OG donor and superclass evidence is added
as annotation only, including whether each of the top three superclasses is
OG-known or OG-new. The exact "Phytozome 14 Species (>1 entry)" membership is a
filterable column, not a hidden ranking rule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping

from bahd_reference_qc import confidence_record, read_fasta
from export_charless_og_candidate_review import (
    COLUMNS as CHARLESS_REVIEW_COLUMNS,
    gate_columns,
    load_recorded_labels,
    load_reference_donors,
    prediction_sort_key,
)
from candidate_review_workbook import write_decision_workbook


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = (
    ROOT
    / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
    / "reference_prediction_disagreement.tsv"
)
DEFAULT_FASTA = ROOT / "data/orthology/unchar_BAHD.fa"
DEFAULT_FOLD_MANIFEST = ROOT / "data/structure/fold_manifest.json"
DEFAULT_STRUCTURES = ROOT / "data/structure/returned_esmfold2_20260806"
DEFAULT_FIXED_OOF = ROOT / "data/ml/results/42b4df69afe1"
DEFAULT_OG_DB = ROOT / "data/orthology/BAHDv8_OG.json"
DEFAULT_DB = ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_PHYTOZOME = ROOT / "data/reference/phytozome_14_genomes.txt"
DEFAULT_QC_BASELINE = (
    ROOT
    / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
    / "charless_og_candidate_review.qc_baseline.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "results/candidate_sets/characterized_og_donor_superclass_expansion"
    / "characterized_og_candidate_review.tsv"
)
DEFAULT_WORKBOOK = DEFAULT_OUTPUT.with_name("characterized_og_candidate_selections.xlsx")
DEFAULT_WORKBOOK_TEMPLATE = DEFAULT_OUTPUT.with_name("charless_og_candidate_selections.xlsx")


COLUMNS = [
    *CHARLESS_REVIEW_COLUMNS,
    "n_characterized_og_members",
    "predicted_acceptor_superclass_1_og_evidence",
    "predicted_acceptor_superclass_2_og_evidence",
    "predicted_acceptor_superclass_3_og_evidence",
    "characterized_og_ids", "og_recorded_donors",
    "single_recorded_donor_og", "og_new_donor_hypothesis",
    "og_new_donor_hypothesis_score", "og_recorded_superclasses",
    "phytozome14_more_than_one_entry",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument("--fold-manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    parser.add_argument("--structures", type=Path, default=DEFAULT_STRUCTURES)
    parser.add_argument("--fixed-oof-run", type=Path, default=DEFAULT_FIXED_OOF)
    parser.add_argument("--og-db", type=Path, default=DEFAULT_OG_DB)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--phytozome-list", type=Path, default=DEFAULT_PHYTOZOME)
    parser.add_argument("--qc-baseline", type=Path, default=DEFAULT_QC_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workbook-output", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument(
        "--workbook-template", type=Path, default=DEFAULT_WORKBOOK_TEMPLATE
    )
    parser.add_argument("--manifest-output", type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_species(value: object) -> str:
    cleaned = str(value or "").strip()
    cleaned = re.sub(r"\s[×xX]\s", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    tokens = cleaned.split()
    return " ".join(tokens[:2]) if len(tokens) >= 2 else cleaned


def phytozome_species_with_multiple_entries(
    database: Mapping[str, object], phytozome_path: Path
) -> set[str]:
    phytozome = {
        normalize_species(line)
        for line in phytozome_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    counts = Counter(
        str(entry.get("organism", "")).strip()
        for entry in (database.get("enzymes") or {}).values()
        if isinstance(entry, Mapping)
    )
    return {
        normalize_species(species)
        for species, count in counts.items()
        if count > 1 and normalize_species(species) in phytozome
    }


def assign_review_ranks(rows: list[dict[str, object]]) -> None:
    """Apply the same two ranks as the charless-OG review exporter."""
    within_og_counts: defaultdict[str, int] = defaultdict(int)
    for row in sorted(
        rows,
        key=lambda value: (
            str(value["orthogroup"]),
            -float(value["predicted_acceptor_superclass_1_score"]),
            str(value["fasta_id"]),
        ),
    ):
        orthogroup = str(row["orthogroup"])
        within_og_counts[orthogroup] += 1
        row["rank_within_og"] = within_og_counts[orthogroup]

    rows.sort(key=prediction_sort_key)
    superclass_counts: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        superclass = str(row["predicted_acceptor_superclass_1"])
        superclass_counts[superclass] += 1
        row["superclass_group_rank"] = superclass_counts[superclass]


def main() -> int:
    args = parse_args()
    with args.rows.open(encoding="utf-8", newline="") as handle:
        source = list(csv.DictReader(handle, delimiter="\t"))
    source_ids = [str(row["fasta_id"]) for row in source]
    donors = load_reference_donors(args.rows.parent / "predictions_donor.npz", source_ids)
    acceptor_truth = load_recorded_labels(args.fixed_oof_run, "acceptor")
    donor_truth = load_recorded_labels(args.fixed_oof_run, "donor")
    sequences = read_fasta(args.fasta)
    fold_manifest = json.loads(args.fold_manifest.read_text(encoding="utf-8"))
    og_db = json.loads(args.og_db.read_text(encoding="utf-8"))
    database = json.loads(args.db.read_text(encoding="utf-8"))
    qc_baseline = json.loads(args.qc_baseline.read_text(encoding="utf-8"))
    exact_phytozome_species = phytozome_species_with_multiple_entries(
        database, args.phytozome_list
    )
    applied = qc_baseline["applied_thresholds"]
    core = qc_baseline["core_95pct_thresholds"]

    rows: list[dict[str, object]] = []
    orthogroups = og_db.get("orthogroups") or {}
    for source_row in source:
        orthogroup = str(source_row.get("orthogroup", ""))
        og_record = orthogroups.get(orthogroup) or {}
        characterized_ids = [str(value) for value in og_record.get("char_enz") or []]
        if not orthogroup or not characterized_ids:
            continue
        fasta_id = str(source_row["fasta_id"])
        if fasta_id not in sequences:
            raise ValueError(f"Review ID {fasta_id!r} is absent from {args.fasta}.")
        digest = str((fold_manifest.get("id_to_hash") or {}).get(fasta_id, ""))
        nearest = str(source_row.get("nearest_characterized_id", ""))
        nearest_acceptor = acceptor_truth.get(nearest, {})
        nearest_donor = donor_truth.get(nearest, {})
        og_donors = sorted({
            donor
            for enzyme_id in characterized_ids
            for donor in donor_truth.get(enzyme_id, {}).get("donor", [])
        })
        og_superclasses = sorted({
            superclass
            for enzyme_id in characterized_ids
            for superclass in acceptor_truth.get(enzyme_id, {}).get("superclass", [])
        })
        donor_ranks = donors[fasta_id]
        novel_donor = ""
        novel_donor_score: object = ""
        if len(og_donors) == 1:
            novel_donor = next(
                donor for donor in ("aromatic", "aliphatic") if donor != og_donors[0]
            )
            novel_donor_score = next(
                f"{score:.4f}" for donor, score in donor_ranks if donor == novel_donor
            )
        predicted_superclasses = [
            str(source_row[f"acceptor_superclass_{rank}"]) for rank in (1, 2, 3)
        ]
        row: dict[str, object] = {
            "fasta_id": fasta_id,
            "species": source_row.get("species", ""),
            "orthogroup": orthogroup,
            "og_narrowest_common_lineage": source_row.get("og_narrowest_common_lineage", ""),
            "og_lineage_level": source_row.get("og_lineage_level", ""),
            "og_lineage_depth": source_row.get("og_lineage_depth", ""),
            "n_og_species": source_row.get("n_og_species", ""),
            "n_uncharacterized_og_members": source_row.get("n_uncharacterized_og_members", ""),
            "n_characterized_og_members": len(characterized_ids),
            "predicted_acceptor_superclass_1": predicted_superclasses[0],
            "predicted_acceptor_superclass_1_score": source_row["acceptor_superclass_1_probability"],
            "predicted_acceptor_superclass_1_og_evidence": (
                "OG-known" if predicted_superclasses[0] in og_superclasses else "OG-new"
            ),
            "predicted_acceptor_superclass_2": predicted_superclasses[1],
            "predicted_acceptor_superclass_2_score": source_row["acceptor_superclass_2_probability"],
            "predicted_acceptor_superclass_2_og_evidence": (
                "OG-known" if predicted_superclasses[1] in og_superclasses else "OG-new"
            ),
            "predicted_acceptor_superclass_3": predicted_superclasses[2],
            "predicted_acceptor_superclass_3_score": source_row["acceptor_superclass_3_probability"],
            "predicted_acceptor_superclass_3_og_evidence": (
                "OG-known" if predicted_superclasses[2] in og_superclasses else "OG-new"
            ),
            "predicted_donor_1": donor_ranks[0][0],
            "predicted_donor_1_score": f"{donor_ranks[0][1]:.4f}",
            "predicted_donor_2": donor_ranks[1][0],
            "predicted_donor_2_score": f"{donor_ranks[1][1]:.4f}",
            "characterized_og_ids": " | ".join(characterized_ids),
            "og_recorded_donors": " | ".join(og_donors),
            "single_recorded_donor_og": int(len(og_donors) == 1),
            "og_new_donor_hypothesis": novel_donor,
            "og_new_donor_hypothesis_score": novel_donor_score,
            "og_recorded_superclasses": " | ".join(og_superclasses),
            "phytozome14_more_than_one_entry": int(
                normalize_species(source_row.get("species", "")) in exact_phytozome_species
            ),
            "nearest_characterized_enzyme": nearest,
            "nearest_characterized_recorded_superclasses": " | ".join(
                nearest_acceptor.get("superclass", [])
            ),
            "nearest_characterized_recorded_classes": " | ".join(
                nearest_acceptor.get("class", [])
            ),
            "nearest_characterized_recorded_donors": " | ".join(
                nearest_donor.get("donor", [])
            ),
            "nearest_characterized_pid": source_row.get("nearest_characterized_pid", ""),
            "nearest_characterized_query_coverage": source_row.get(
                "nearest_characterized_query_coverage", ""
            ),
            "nearest_characterized_target_coverage": source_row.get(
                "nearest_characterized_target_coverage", ""
            ),
            "nearest_characterized_bitscore": source_row.get("nearest_characterized_bitscore", ""),
            **gate_columns(
                sequences[fasta_id],
                confidence_record(args.structures, digest),
                min_length=int(applied["min_length"]),
                max_length=int(applied["max_length"]),
                min_plddt=float(applied["min_plddt"]),
                max_low_plddt_fraction=float(applied["max_low_plddt_fraction"]),
                core_min_length=int(core["min_length"]),
                core_max_length=int(core["max_length"]),
                core_min_plddt=float(core["min_plddt"]),
                core_max_low_plddt_fraction=float(core["max_low_plddt_fraction"]),
            ),
        }
        rows.append(row)

    if not rows:
        raise RuntimeError("No characterized-OG reference rows were available.")
    assign_review_ranks(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    workbook_audit = write_decision_workbook(
        args.workbook_output,
        template_path=args.workbook_template,
        sheet_name="char_og_candidate_review",
        columns=COLUMNS,
        rows=rows,
    )

    manifest_path = args.manifest_output or args.output.with_name("manifest.json")
    source_paths = (
        args.rows,
        args.rows.parent / "predictions_donor.npz",
        args.fixed_oof_run / "predictions_acceptor.npz",
        args.fixed_oof_run / "predictions_donor.npz",
        args.og_db,
        args.db,
        args.phytozome_list,
        args.qc_baseline,
        args.workbook_template,
    )
    manifest = {
        "status": "explicit_characterized_og_candidate_review_table",
        "selection_status": "review_inventory_not_automatic_five_candidate_selection",
        "model_retrained_for_export": False,
        "rows": len(rows),
        "orthogroups": len({str(row["orthogroup"]) for row in rows}),
        "top_superclasses": len({str(row["predicted_acceptor_superclass_1"]) for row in rows}),
        "phytozome14_more_than_one_entry_rows": sum(
            int(row["phytozome14_more_than_one_entry"]) for row in rows
        ),
        "single_recorded_donor_og_rows": sum(
            int(row["single_recorded_donor_og"]) for row in rows
        ),
        "rank_contract": {
            "rank_within_og": (
                "within each OG, first-ranked-superclass score descending; "
                "FASTA ID ascending tie break"
            ),
            "superclass_group_rank": (
                "within each first-ranked predicted superclass, that superclass score "
                "descending; FASTA ID ascending tie break"
            ),
            "percentiles_used": False,
            "pid_used": False,
            "og_known_superclass_required": False,
        },
        "filters_are_columns_not_selection": [
            "phytozome14_more_than_one_entry", "single_recorded_donor_og",
            "all_construct_qc_gates_pass", "core_95pct_qc_pass",
        ],
        "decision_sheet_contract": {
            "shared_columns_match_locked_charless_og": True,
            "shared_column_count": len(CHARLESS_REVIEW_COLUMNS),
            "required_filters": {
                "core_95pct_qc_pass": 1,
                "og_lineage_depth_min_inclusive": 0,
            },
            "primary_sort": {
                "column": "predicted_acceptor_superclass_1_score",
                "direction": "descending",
            },
            "selection_boundary": (
                "review options only; no five-candidate char-OG selection is frozen"
            ),
        },
        "workbook_saved_state_audit": workbook_audit,
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths
        },
        "output": str(args.output.relative_to(ROOT)),
        "output_sha256": sha256_file(args.output),
        "workbook_output": str(args.workbook_output.relative_to(ROOT)),
        "workbook_output_sha256": sha256_file(args.workbook_output),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**manifest, "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
