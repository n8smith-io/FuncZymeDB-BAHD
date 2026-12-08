"""Check the study candidate-table constraints and provenance."""

from argparse import Namespace
import json
import sys
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parents[2] / "code" / "ml"
sys.path.insert(0, str(ML_DIR))

from assay_candidate_portfolio import (  # noqa: E402
    add_qc,
    assign_candidate_union_groups,
    augment_prediction_contract,
    choose_portfolio,
    choose_top_confidence_distinct_ogs,
)


def _args():
    return Namespace(min_length=400, max_length=520, min_plddt=.8, max_low_plddt_fraction=.2)


def test_short_high_plddt_sequence_fails_completeness_qc():
    row = {"nearest_characterized_pid": "", "comparison_status": "similarity_abstention"}
    qc = add_qc(row, "HAAAD" + "A" * 155, {"plddt_mean": .95, "plddt_per_residue": [.95] * 160}, _args())
    assert not qc["sequence_structure_qc_pass"]
    assert "noncanonical_length" in qc["qc_exclusion_reasons"]
    assert qc["generalization_regime"] == "LOUGO70_analogue"


def test_portfolio_separates_near_agreement_from_far_disagreement():
    common = {
        "sequence_structure_qc_pass": True, "charless_og": "True",
        "lr_top_class_positive_platt_slope": "True", "model_species": True,
        "acceptor_class_1_probability": "0.7", "lr_top_class_margin": "0.2",
        "n_og_species": "3", "species": "Arabidopsis thaliana",
    }
    rows = [
        {**common, "fasta_id": "agree", "orthogroup": "N", "acceptor_class_1": "A",
         "generalization_regime": "LOUGO70_analogue", "evidence_tier": "confirmatory_agreement"},
        {**common, "fasta_id": "far", "orthogroup": "F", "acceptor_class_1": "A",
         "generalization_regime": "LOUGO70_analogue", "evidence_tier": "extrapolative_disagreement"},
    ]
    selected = choose_portfolio(rows, 1)
    assert [x["portfolio_stratum"] for x in selected] == ["confirmatory", "extrapolative"]
    assert all(x["class_matched_across_strata"] for x in selected)


def test_portfolio_does_not_use_calibration_slope_as_an_eligibility_gate():
    common = {
        "sequence_structure_qc_pass": True, "charless_og": "True",
        "lr_top_class_positive_platt_slope": "False", "model_species": True,
        "acceptor_class_1_probability": "0.7", "lr_top_class_margin": "0.2",
        "n_og_species": "3", "species": "Arabidopsis thaliana",
        "generalization_regime": "LOUGO70_analogue",
    }
    selected = choose_portfolio([
        {**common, "fasta_id": "agree", "orthogroup": "A", "acceptor_class_1": "X",
         "evidence_tier": "confirmatory_agreement"},
        {**common, "fasta_id": "disagree", "orthogroup": "B", "acceptor_class_1": "X",
         "evidence_tier": "extrapolative_disagreement"},
    ], 1)
    assert {row["fasta_id"] for row in selected} == {"agree", "disagree"}


def test_portfolio_keeps_all_shared_classes_with_per_class_backups():
    common = {
        "sequence_structure_qc_pass": True, "charless_og": "True",
        "lr_top_class_positive_platt_slope": "True", "model_species": True,
        "acceptor_class_1_probability": "0.7", "lr_top_class_margin": "0.2",
        "n_og_species": "3", "species": "Arabidopsis thaliana",
        "generalization_regime": "LOUGO70_analogue",
    }
    rows = []
    for evidence, prefix in (
        ("confirmatory_agreement", "C"),
        ("extrapolative_disagreement", "E"),
    ):
        for class_name in ("A", "B", "C", "D"):
            for replicate in range(2):
                rows.append({
                    **common, "fasta_id": f"{prefix}{class_name}{replicate}",
                    "orthogroup": f"{prefix}{class_name}{replicate}",
                    "acceptor_class_1": class_name, "evidence_tier": evidence,
                })

    selected = choose_portfolio(rows, 2)
    assert len(selected) == 16
    assert len({row["orthogroup"] for row in selected}) == 16
    for stratum in ("confirmatory", "extrapolative"):
        subset = [row for row in selected if row["portfolio_stratum"] == stratum]
        assert {row["acceptor_class_1"] for row in subset} == {"A", "B", "C", "D"}
        assert sum(row["portfolio_role"] == "primary" for row in subset) == 4


def test_candidate_union_groups_merge_same_og_and_pid_components():
    common = {
        "sequence_structure_qc_pass": True,
        "charless_og": "True",
        "generalization_regime": "LOUGO70_analogue",
        "evidence_tier": "confirmatory_agreement",
    }
    rows = [
        {**common, "fasta_id": "a", "orthogroup": "OG1"},
        {**common, "fasta_id": "b", "orthogroup": "OG1"},
        {**common, "fasta_id": "c", "orthogroup": "OG2"},
        {**common, "fasta_id": "d", "orthogroup": "OG3"},
    ]
    summary = assign_candidate_union_groups(
        rows,
        {fasta_id: "HAAAD" for fasta_id in "abcd"},
        pid_component_by_id={"a": "P1", "b": "P2", "c": "P2", "d": "P3"},
    )
    groups = {row["fasta_id"]: row["candidate_union_group_id"] for row in rows}
    assert groups["a"] == groups["b"] == groups["c"]
    assert groups["d"] != groups["a"]
    assert summary["candidate_union_groups"] == 2
    assert summary["largest_candidate_union_group"] == 3


def test_prediction_contract_adds_both_donors_and_provenance(tmp_path):
    rows_path = tmp_path / "reference_prediction_disagreement.tsv"
    rows_path.write_text("fasta_id\nq1\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({
            "status": "unvalidated_hypothesis_inventory",
            "source_config_hash": "selected123",
            "fixed_oof_config_hash": "oof123",
            "model": {"representation": "esmc-600m", "layer": 33, "C": 0.1},
        }),
        encoding="utf-8",
    )
    np.savez_compressed(
        tmp_path / "predictions_donor.npz",
        reference_ids=np.asarray(["q1"]),
        node_names=np.asarray(["donor::aromatic", "donor::aliphatic"]),
        calibrated_probability=np.asarray([[0.2, 0.8]]),
    )
    rows = [{"fasta_id": "q1"}]
    augment_prediction_contract(rows, rows_path)
    assert rows[0]["donor_1"] == "aliphatic"
    assert rows[0]["donor_2"] == "aromatic"
    assert rows[0]["prediction_artifact_hash"] == "selected123"
    assert rows[0]["fixed_oof_artifact_hash"] == "oof123"


def test_top_confidence_selection_ignores_pid_and_uses_distinct_ogs():
    common = {
        "sequence_structure_qc_pass": True,
        "charless_og": True,
        "donor_1_probability": "0.8",
        "lr_top_class_margin": "0.1",
    }
    rows = [
        {**common, "fasta_id": "a", "orthogroup": "OG1",
         "acceptor_class_1_probability": "0.95", "nearest_characterized_pid": "0.9"},
        {**common, "fasta_id": "b", "orthogroup": "OG1",
         "acceptor_class_1_probability": "0.90", "nearest_characterized_pid": "0.2"},
        {**common, "fasta_id": "c", "orthogroup": "OG2",
         "acceptor_class_1_probability": "0.85", "nearest_characterized_pid": "0.1"},
    ]
    selected = choose_top_confidence_distinct_ogs(rows, 2)
    assert [row["fasta_id"] for row in selected] == ["a", "c"]
    assert len({row["orthogroup"] for row in selected}) == 2
    assert all(row["pid_used_for_selection"] is False for row in selected)
