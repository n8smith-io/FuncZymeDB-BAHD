"""Verify the uncharacterized-OG review table and its recorded QC fields."""

from pathlib import Path
import sys


ML_DIR = Path(__file__).resolve().parents[2] / "code" / "ml"
sys.path.insert(0, str(ML_DIR))

from export_charless_og_candidate_review import gate_columns, prediction_sort_key  # noqa: E402
from bahd_reference_qc import derive_reference_thresholds  # noqa: E402


def test_gate_columns_keep_length_and_structure_filters_separate():
    gates = gate_columns(
        "HAAAD" + "A" * 295,
        {"plddt_mean": 0.9, "plddt_per_residue": [0.9] * 300},
        min_length=400,
        max_length=520,
        min_plddt=0.8,
        max_low_plddt_fraction=0.2,
        core_min_length=419,
        core_max_length=512,
        core_min_plddt=0.92,
        core_max_low_plddt_fraction=0.1,
    )
    assert gates["length_gate_pass"] == 0
    assert gates["structure_gate_pass"] == 1
    assert gates["HxxxD_motif_pass"] == 1
    assert gates["all_construct_qc_gates_pass"] == 0
    assert gates["core_95pct_qc_pass"] == 0


def test_absolute_envelope_can_pass_outside_core_95pct_envelope():
    gates = gate_columns(
        "HAAAD" + "A" * 344,
        {"plddt_mean": 0.85, "plddt_per_residue": [0.85] * 349},
        min_length=293,
        max_length=591,
        min_plddt=0.795,
        max_low_plddt_fraction=0.25,
        core_min_length=419,
        core_max_length=512,
        core_min_plddt=0.88,
        core_max_low_plddt_fraction=0.12,
    )
    assert gates["all_construct_qc_gates_pass"] == 1
    assert gates["core_95pct_qc_pass"] == 0


def test_review_sort_groups_superclass_then_orders_by_score():
    rows = [
        {"fasta_id": "b", "predicted_acceptor_superclass_1": "Steroids",
         "predicted_acceptor_superclass_1_score": "0.9"},
        {"fasta_id": "a", "predicted_acceptor_superclass_1": "Flavonoids",
         "predicted_acceptor_superclass_1_score": "0.7"},
        {"fasta_id": "c", "predicted_acceptor_superclass_1": "Flavonoids",
         "predicted_acceptor_superclass_1_score": "0.8"},
    ]
    assert [row["fasta_id"] for row in sorted(rows, key=prediction_sort_key)] == ["c", "a", "b"]


def test_reference_thresholds_can_use_complete_observed_envelope():
    rows = {
        "a": {"sequence_length": 300, "mean_plddt": 0.79, "low_plddt_fraction": 0.24},
        "b": {"sequence_length": 440, "mean_plddt": 0.94, "low_plddt_fraction": 0.03},
        "c": {"sequence_length": 590, "mean_plddt": 0.90, "low_plddt_fraction": 0.05},
    }
    assert derive_reference_thresholds(rows, tail_quantile=0.0) == {
        "min_length": 300,
        "max_length": 590,
        "min_plddt": 0.79,
        "max_low_plddt_fraction": 0.24,
        "tail_quantile": 0.0,
    }


def test_reference_thresholds_default_to_95_percent_reference_gates():
    rows = {
        "a": {"sequence_length": 300, "mean_plddt": 0.79, "low_plddt_fraction": 0.24},
        "b": {"sequence_length": 440, "mean_plddt": 0.94, "low_plddt_fraction": 0.03},
        "c": {"sequence_length": 590, "mean_plddt": 0.90, "low_plddt_fraction": 0.05},
    }
    assert derive_reference_thresholds(rows) == {
        "min_length": 307,
        "max_length": 583,
        "min_plddt": 0.7955,
        "max_low_plddt_fraction": 0.23049999999999998,
        "tail_quantile": 0.025,
    }


def test_reference_quantile_length_bounds_round_outwards():
    rows = {
        str(index): {
            "sequence_length": length,
            "mean_plddt": mean,
            "low_plddt_fraction": low,
        }
        for index, (length, mean, low) in enumerate(
            [(300, 0.70, 0.30), (401, 0.80, 0.20), (499, 0.90, 0.10), (600, 1.0, 0.0)]
        )
    }
    thresholds = derive_reference_thresholds(rows, tail_quantile=0.25)
    assert thresholds["min_length"] == 375
    assert thresholds["max_length"] == 525
    assert thresholds["min_plddt"] == 0.775
    assert thresholds["max_low_plddt_fraction"] == 0.225
