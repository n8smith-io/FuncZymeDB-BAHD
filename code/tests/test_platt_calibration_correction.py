"""Check score alignment and rank-preservation diagnostics for calibration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from platt_calibration_correction import positive_slope_ranking_audit  # noqa: E402


def test_positive_slope_ranking_audit_excludes_reversed_map_and_counts_support():
    truth = np.asarray(
        [
            [1, 0],
            [0, 1],
            [1, 0],
            [0, 1],
            [0, 0],
            [1, 0],
        ]
    )
    probability = np.asarray(
        [
            [0.9, 0.8],
            [0.8, 0.7],
            [0.7, 0.6],
            [0.2, 0.5],
            [0.1, 0.4],
            [0.6, 0.3],
        ]
    )
    groups = np.asarray(["g1", "g1", "g2", "g2", "g3", "g3"])
    nodes = ["superclass::positive", "superclass::reversed"]
    calibrators = {
        nodes[0]: SimpleNamespace(fitted=True, coef=1.25),
        nodes[1]: SimpleNamespace(fitted=True, coef=-0.25),
    }

    audit, rows = positive_slope_ranking_audit(
        truth,
        probability,
        nodes,
        calibrators,
        groups,
        task="acceptor",
        thresholds=(0.5,),
        n_boot=50,
        seed=4,
    )

    assert audit["endpoint_summary"]["superclass"] == {
        "n_nodes": 2,
        "n_positive_slope_rank_preserving": 1,
        "n_excluded": 1,
    }
    assert audit["nodes"][0]["status"] == "positive_slope_rank_preserving"
    assert audit["nodes"][1]["status"] == "excluded_nonpositive_slope"
    assert audit["nodes"][1]["threshold_results"] == []
    assert len(rows) == 1
    assert rows[0]["n_calls"] == 4
    assert rows[0]["n_call_groups"] == 3
    assert rows[0]["n_recorded_positive_calls"] == 3
    assert rows[0]["n_recorded_positive_call_groups"] == 3
    assert rows[0]["precision_against_recorded_labels"] == pytest.approx(0.75)


def test_positive_slope_ranking_audit_validates_matrix_alignment():
    calibrator = {"node::x": SimpleNamespace(fitted=True, coef=1.0)}
    with pytest.raises(ValueError, match="truth and calibrated probability"):
        positive_slope_ranking_audit(
            np.zeros((3, 1), dtype=int),
            np.zeros((2, 1)),
            ["node::x"],
            calibrator,
            np.asarray(["a", "b", "c"]),
            task="acceptor",
            n_boot=10,
            seed=0,
        )
