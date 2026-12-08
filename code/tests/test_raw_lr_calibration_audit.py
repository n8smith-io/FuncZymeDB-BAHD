"""Check calibration summaries, reliability bins and shared bootstrap draws."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/viz"))

import plot_raw_lr_calibration_audit as audit  # noqa: E402
from global_lr_calibration import selective_bootstrap_curve  # noqa: E402


def test_bootstrap_group_weights_resample_the_declared_number_of_groups() -> None:
    groups = np.asarray(["a", "a", "b", "c"], dtype=object)
    draws = audit.make_group_bootstrap_draws(
        groups, n_boot=20, random_state=7
    )

    assert draws.unique_groups.tolist() == ["a", "b", "c"]
    assert draws.group_index.tolist() == [0, 0, 1, 2]
    assert draws.weights.shape == (20, 3)
    np.testing.assert_array_equal(draws.weights.sum(axis=1), np.full(20, 3))
    assert draws.provenance["rng"] == "numpy.random.Generator(PCG64)"
    assert len(draws.provenance["draw_digest_sha256"]) == 64


def test_reliability_bins_keep_probability_one_in_the_final_bin() -> None:
    truth = np.asarray([[0], [1], [0], [1]])
    probability = np.asarray([[0.0], [0.1], [0.9], [1.0]])
    groups = np.asarray(["a", "b", "c", "d"], dtype=object)
    draws = audit.make_group_bootstrap_draws(
        groups, n_boot=50, random_state=3
    )

    bins = audit.reliability_bins(
        truth,
        probability,
        draws.group_index,
        draws.weights,
        edges=np.asarray([0.0, 0.5, 1.0]),
    )

    assert [row["count"] for row in bins] == [2, 2]
    assert bins[0]["mean_predicted"] == pytest.approx(0.05)
    assert bins[0]["observed_frequency"] == pytest.approx(0.5)
    assert bins[1]["mean_predicted"] == pytest.approx(0.95)
    assert bins[1]["observed_frequency"] == pytest.approx(0.5)
    assert 0 <= bins[1]["observed_lower"] <= bins[1]["observed_upper"] <= 1


def test_pooled_metrics_use_cross_fitted_prevalence_as_brier_baseline() -> None:
    truth = np.asarray([[0], [0], [1], [1]])
    probability = np.asarray([[0.1], [0.2], [0.7], [0.8]])
    prevalence = np.full_like(probability, 0.5, dtype=float)
    groups = np.asarray(["a", "b", "c", "d"], dtype=object)
    draws = audit.make_group_bootstrap_draws(
        groups, n_boot=50, random_state=4
    )
    bins = audit.reliability_bins(
        truth, probability, draws.group_index, draws.weights
    )

    metrics = audit.pooled_metrics(truth, probability, prevalence, bins)

    assert metrics["pooled_brier"] == pytest.approx(0.045)
    assert metrics["cross_fitted_prevalence_brier"] == pytest.approx(0.25)
    assert metrics["brier_skill_vs_cross_fitted_prevalence"] == pytest.approx(0.82)


def test_selective_curve_definitions_are_explicit() -> None:
    truth = np.asarray([[1, 0], [0, 1], [1, 0]])
    probability = np.asarray([[0.9, 0.2], [0.8, 0.7], [0.4, 0.3]])
    groups = np.asarray(["a", "b", "c"], dtype=object)
    draws = audit.make_group_bootstrap_draws(
        groups, n_boot=50, random_state=5
    )

    row = audit.selective_curve(
        truth,
        probability,
        draws.group_index,
        draws.weights,
        thresholds=[0.5],
    )[0]

    # Calls are (row 1, label 1), (row 2, label 1), and (row 2, label 2).
    assert row["n_calls"] == 3
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["recorded_label_recall"] == pytest.approx(2 / 3)
    assert row["coverage"] == pytest.approx(2 / 3)
    assert row["hit_rate_among_covered"] == pytest.approx(1.0)


def test_calibration_selective_curve_uses_the_canonical_draw_object() -> None:
    truth = np.asarray([[1], [0], [1], [0]])
    probability = np.asarray([[0.9], [0.8], [0.4], [0.1]])
    groups = np.asarray(["a", "b", "c", "d"], dtype=object)
    draws = audit.make_group_bootstrap_draws(
        groups, n_boot=50, random_state=9, paired=True
    )
    kwargs = {
        "thresholds": [0.5],
        "n_boot": 50,
        "seed": 9,
    }

    direct = selective_bootstrap_curve(truth, probability, groups, **kwargs)
    shared = selective_bootstrap_curve(
        truth, probability, groups, bootstrap_draws=draws, **kwargs
    )

    assert direct == shared
    with pytest.raises(ValueError, match="do not match"):
        selective_bootstrap_curve(
            truth,
            probability,
            groups,
            thresholds=[0.5],
            n_boot=50,
            seed=10,
            bootstrap_draws=draws,
        )
