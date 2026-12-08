"""Check nested calibration contracts and cross-label score comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ML_DIR = Path(__file__).resolve().parents[2] / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from cross_class_superclass_calibration import (  # noqa: E402
    cross_fitted_independent_platt,
    decision_metrics,
    eligible_superclass_columns,
    fit_shared_slope_map,
)


def test_common_sigmoid_preserves_cross_label_order() -> None:
    scores = np.asarray(
        [[-2.0, 0.5, 1.2], [0.7, -1.0, 0.1], [2.0, 1.0, -0.5]],
        dtype=float,
    )
    y = np.asarray([[0, 0, 1], [1, 0, 0], [1, 1, 0]], dtype=int)
    fitted = fit_shared_slope_map(scores, y, label_intercept_penalty=None)
    transformed = fitted.transform(scores)
    assert fitted.slope > 0
    np.testing.assert_array_equal(
        np.argsort(-scores, axis=1, kind="stable"),
        np.argsort(-transformed, axis=1, kind="stable"),
    )


def test_partial_pool_map_has_positive_shared_slope_and_finite_output() -> None:
    rng = np.random.default_rng(4)
    scores = rng.normal(size=(40, 3))
    y = np.column_stack(
        (
            scores[:, 0] > 0.8,
            scores[:, 1] > 0.0,
            scores[:, 2] > -0.7,
        )
    ).astype(int)
    fitted = fit_shared_slope_map(scores, y, label_intercept_penalty=1.0)
    transformed = fitted.transform(scores)
    assert fitted.slope > 0
    assert transformed.shape == scores.shape
    assert np.all(np.isfinite(transformed))
    assert np.all((transformed > 0) & (transformed < 1))
    assert not np.allclose(fitted.label_intercepts, 0.0)


def test_platt_then_shared_preserves_first_stage_cross_label_order() -> None:
    rng = np.random.default_rng(8)
    groups = np.repeat(np.asarray(["a", "b", "c", "d", "e", "f"]), 8)
    scores = rng.normal(size=(groups.size, 3))
    y = np.column_stack(
        (
            scores[:, 0] > 0.7,
            scores[:, 1] > 0.2,
            scores[:, 2] > -0.5,
        )
    ).astype(int)
    first_stage = cross_fitted_independent_platt(
        scores,
        y,
        groups,
        ["a", "b", "c"],
        n_splits=3,
    )
    first_stage_logits = np.log(first_stage) - np.log1p(-first_stage)
    second_stage = fit_shared_slope_map(
        first_stage_logits,
        y,
        label_intercept_penalty=None,
    )
    transformed = second_stage.transform(first_stage_logits)
    assert second_stage.slope > 0
    np.testing.assert_array_equal(
        np.argsort(-first_stage, axis=1, kind="stable"),
        np.argsort(-transformed, axis=1, kind="stable"),
    )


def test_nested_support_requires_three_positive_groups() -> None:
    groups = np.asarray(["a", "b", "c", "d", "e", "f"])
    nodes = ["class::x", "superclass::two", "superclass::three"]
    y = np.asarray(
        [
            [0, 1, 1],
            [0, 1, 1],
            [0, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        dtype=int,
    )
    columns, rows = eligible_superclass_columns(
        y,
        nodes,
        groups,
        min_positive_groups=3,
        min_negative_groups=2,
    )
    assert columns.tolist() == [2]
    by_node = {row["node"]: row for row in rows}
    assert by_node["superclass::two"]["reason"] == "positive_groups<3"
    assert by_node["superclass::three"]["included"] is True


def test_decision_metrics_separate_cell_and_panel_questions() -> None:
    y = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=int)
    scores = np.asarray(
        [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.6]],
        dtype=float,
    )
    result = decision_metrics(y, scores)
    assert result["hit_rate_at_1"] == 1.0
    assert result["hit_rate_at_3"] == 1.0
    assert result["precision_at_3"] == 1.0 / 3.0
    assert result["max_score_correctness_ap"] == 1.0
