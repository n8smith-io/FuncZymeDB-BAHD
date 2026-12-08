"""Verify species normalization, grouping and score-summary calculations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


VIZ_DIR = Path(__file__).resolve().parents[2] / "code" / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

from plot_documented_species_donor_scores import (  # noqa: E402
    documented_species,
    holm_adjust,
    load_reference_species_scores,
    normalize_species,
)


def test_documented_proxy_matches_exact_export_rule() -> None:
    database = {
        "enzymes": {
            "a": {"organism": "Arabidopsis thaliana"},
            "b": {"organism": "Arabidopsis thaliana"},
            "c": {"organism": "Zea mays"},
            "d": {"organism": "Other plant"},
            "e": {"organism": "Other plant"},
        }
    }
    result = documented_species(
        database,
        ["# comment", "Arabidopsis thaliana TAIR10", "Zea mays RefGen_V5"],
    )
    assert result == {"Arabidopsis thaliana"}


def test_species_normalization_keeps_binomial_and_removes_hybrid_marker() -> None:
    assert normalize_species("Fragaria × ananassa cultivar") == "Fragaria ananassa"
    assert normalize_species("  Oryza   sativa v7.0 ") == "Oryza sativa"


def test_holm_adjustment_is_monotone_in_rank() -> None:
    adjusted = holm_adjust([0.04, 0.01, 0.03])
    np.testing.assert_allclose(adjusted, [0.06, 0.03, 0.06])


def test_reference_scores_are_collapsed_to_species_medians(tmp_path: Path) -> None:
    table = tmp_path / "reference.tsv"
    table.write_text(
        "fasta_id\tspecies\n"
        "q1\tArabidopsis thaliana\n"
        "q2\tArabidopsis thaliana\n"
        "q3\tOther plant\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions_donor.npz"
    np.savez_compressed(
        predictions,
        reference_ids=np.asarray(["q1", "q2", "q3"]),
        node_names=np.asarray(["donor::aromatic", "donor::aliphatic"]),
        calibrated_probability=np.asarray([[0.2, 0.8], [0.6, 0.4], [0.9, 0.1]]),
    )
    result = load_reference_species_scores(
        table, predictions, {"Arabidopsis thaliana"}
    )
    arabidopsis = result[result["species"] == "Arabidopsis thaliana"].set_index(
        "donor_label"
    )
    assert np.isclose(arabidopsis.loc["aromatic", "value"], 0.4)
    assert np.isclose(arabidopsis.loc["aliphatic", "value"], 0.6)
    assert arabidopsis.loc["aromatic", "n_sequences"] == 2
    assert bool(arabidopsis.loc["aromatic", "documented"])
