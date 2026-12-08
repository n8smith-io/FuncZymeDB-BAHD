"""Verify sequence lengths, score alignment and descriptive trend summaries."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


VIZ_DIR = Path(__file__).resolve().parents[2] / "code" / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

from plot_reference_score_length_relationships import (  # noqa: E402
    SERIES_COLORS,
    aggregate_length_buckets,
    estimate_theil_sen,
    load_reference_length_scores,
    read_fasta_lengths,
)


def test_fasta_lengths_exclude_terminal_stop_and_reject_duplicates(tmp_path: Path) -> None:
    fasta = tmp_path / "reference.fa"
    fasta.write_text(">q1\nAAA*\n>q2 note\nAA\nAA\n", encoding="utf-8")
    assert read_fasta_lengths(fasta) == {"q1": 3, "q2": 4}

    fasta.write_text(">q1\nAAA\n>q1\nAAAA\n", encoding="utf-8")
    try:
        read_fasta_lengths(fasta)
    except ValueError as error:
        assert "Duplicate FASTA identifier" in str(error)
    else:
        raise AssertionError("Duplicate FASTA IDs should be rejected.")


def test_reference_scores_align_donors_and_take_max_superclass(tmp_path: Path) -> None:
    fasta = tmp_path / "reference.fa"
    fasta.write_text(">q1\nAAAA\n>q2\nAAAAAA*\n>unused\nAA\n", encoding="utf-8")
    donor = tmp_path / "donor.npz"
    np.savez_compressed(
        donor,
        reference_ids=np.asarray(["q1", "q2"]),
        node_names=np.asarray(["donor::aliphatic", "donor::aromatic"]),
        calibrated_probability=np.asarray([[0.2, 0.8], [0.7, 0.3]]),
    )
    acceptor = tmp_path / "acceptor.npz"
    np.savez_compressed(
        acceptor,
        reference_ids=np.asarray(["q1", "q2"]),
        node_names=np.asarray(
            ["pathway::p", "superclass::s1", "class::c", "superclass::s2"]
        ),
        calibrated_probability=np.asarray(
            [[0.99, 0.4, 0.95, 0.6], [0.98, 0.9, 0.97, 0.1]]
        ),
    )

    result = load_reference_length_scores(fasta, donor, acceptor)
    assert result["fasta_id"].tolist() == ["q1", "q2"]
    assert result["sequence_length"].tolist() == [4, 6]
    np.testing.assert_allclose(result["aromatic"], [0.8, 0.3])
    np.testing.assert_allclose(result["aliphatic"], [0.2, 0.7])
    np.testing.assert_allclose(result["max_superclass"], [0.6, 0.9])


def test_theil_sen_reports_per_residue_and_per_100_residues() -> None:
    import pandas as pd

    points = pd.DataFrame(
        {
            "sequence_length": [100, 200, 300, 400],
            "aromatic": [0.8, 0.7, 0.6, 0.5],
            "max_superclass": [0.2, 0.4, 0.6, 0.8],
            "aliphatic": [0.1, 0.2, 0.3, 0.4],
        }
    )
    estimates = {row["series"]: row for row in estimate_theil_sen(points)}
    assert np.isclose(estimates["aromatic"]["slope_per_residue"], -0.001)
    assert np.isclose(estimates["aromatic"]["slope_per_100_residues"], -0.1)
    assert np.isclose(estimates["max_superclass"]["slope_per_100_residues"], 0.2)
    assert np.isclose(estimates["aliphatic"]["slope_per_100_residues"], 0.1)
    assert SERIES_COLORS["aromatic"] != SERIES_COLORS["max_superclass"]
    assert SERIES_COLORS["max_superclass"] != SERIES_COLORS["aliphatic"]


def test_length_buckets_are_ten_residues_wide_and_use_medians() -> None:
    import pandas as pd

    points = pd.DataFrame(
        {
            "sequence_length": [100, 109, 110, 119, 120],
            "aromatic": [0.1, 0.9, 0.2, 0.6, 0.7],
            "max_superclass": [0.3, 0.7, 0.4, 0.8, 0.9],
            "aliphatic": [0.9, 0.1, 0.8, 0.4, 0.3],
        }
    )
    buckets = aggregate_length_buckets(points)
    assert buckets["length_bucket_start"].tolist() == [100, 110, 120]
    assert buckets["length_bucket_end"].tolist() == [109, 119, 129]
    assert buckets["length_bucket_midpoint"].tolist() == [105.0, 115.0, 125.0]
    assert buckets["n_sequences"].tolist() == [2, 2, 1]
    np.testing.assert_allclose(buckets["aromatic"], [0.5, 0.4, 0.7])
