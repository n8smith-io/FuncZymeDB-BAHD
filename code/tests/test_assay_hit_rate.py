"""Check completeness and aggregation of saved assay outcomes."""

import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[2] / "code" / "ml"
sys.path.insert(0, str(ML_DIR))

from assay_hit_rate import build_assay_matrix, summarize_assay_matrix  # noqa: E402


def _predictions():
    return [
        {
            "fasta_id": "enzyme_a", "donor_1": "aromatic",
            "acceptor_superclass_1": "S1", "acceptor_superclass_1_probability": "0.8",
            "acceptor_superclass_2": "S2", "acceptor_superclass_2_probability": "0.5",
            "acceptor_superclass_3": "S3", "acceptor_superclass_3_probability": "0.3",
        },
        {
            "fasta_id": "enzyme_b", "donor_1": "aliphatic",
            "acceptor_superclass_1": "S1", "acceptor_superclass_1_probability": "0.7",
            "acceptor_superclass_2": "S2", "acceptor_superclass_2_probability": "0.4",
            "acceptor_superclass_3": "S3", "acceptor_superclass_3_probability": "0.2",
        },
    ]


def _portfolio():
    return [
        {"fasta_id": "enzyme_a", "portfolio_stratum": "confirmatory", "orthogroup": "OG1", "species": "sp1"},
        {"fasta_id": "enzyme_b", "portfolio_stratum": "extrapolative", "orthogroup": "OG2", "species": "sp2"},
    ]


def test_assay_matrix_has_two_donors_and_three_superclass_panels_per_enzyme():
    matrix = build_assay_matrix(_portfolio(), _predictions(), expected_enzymes=2)
    assert len(matrix) == 12
    enzyme_a = [row for row in matrix if row["fasta_id"] == "enzyme_a"]
    assert {(row["donor_tested"], row["acceptor_superclass_rank"]) for row in enzyme_a} == {
        ("aromatic", 1), ("aromatic", 2), ("aromatic", 3),
        ("aliphatic", 1), ("aliphatic", 2), ("aliphatic", 3),
    }
    assert sum(row["is_predicted_top_donor"] for row in enzyme_a) == 3


def test_hit_rate_summary_excludes_incomplete_matrices():
    matrix = build_assay_matrix(_portfolio(), _predictions(), expected_enzymes=2)
    for row in matrix:
        row["activity_detected"] = "false"
    next(
        row for row in matrix
        if row["fasta_id"] == "enzyme_a" and row["donor_tested"] == "aromatic"
        and row["acceptor_superclass_rank"] == 2
    )["activity_detected"] = "true"
    next(
        row for row in matrix
        if row["fasta_id"] == "enzyme_b" and row["donor_tested"] == "aliphatic"
        and row["acceptor_superclass_rank"] == 1
    )["activity_detected"] = ""

    summary, incomplete = summarize_assay_matrix(matrix)
    by_name = {row["readout"]: row for row in summary}
    assert by_name["acceptor_superclass_hit_rate_at_3"]["hits"] == 1
    assert by_name["acceptor_superclass_hit_rate_at_3"]["complete_enzymes"] == 1
    assert by_name["donor_hit_rate_at_1"]["proportion"] == 1.0
    assert incomplete == [{
        "fasta_id": "enzyme_b",
        "missing_or_unadjudicated_panels": "aliphatic:rank1",
        "n_complete_panels": 5,
        "n_required_panels": 6,
    }]
