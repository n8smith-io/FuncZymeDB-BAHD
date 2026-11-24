"""Tests for portable sklearn-logistic deployment weights."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from deploy_logistic import (  # noqa: E402
    DEFAULT_SELECTION_RECORD,
    LogisticWeightBundle,
    _model_fit_signature,
    _rank_preserving_calibrator_nodes,
    enabled_tasks_from_manifest,
    hierarchy_consistent_calls,
    materialize_bundle_features,
    validate_frozen_selection,
)
from models import build_model  # noqa: E402


def _fitted_estimators():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(48, 7))
    X[:, 0] = 4.0  # exercise StandardScaler's zero-variance convention
    labels = {
        "node::a": (X[:, 1] - 0.4 * X[:, 2] > 0).astype(int),
        "node::b": (X[:, 3] + 0.2 * X[:, 4] > 0.1).astype(int),
    }
    estimators = {}
    for node, y in labels.items():
        estimator = build_model("logistic").pipeline
        estimator.set_params(layer__layer=5, clf__C=0.1)
        estimator.fit(X, y)
        estimators[node] = estimator
    calibrators = {
        "node::a": {"coef": 1.7, "intercept": -0.2, "fitted": True},
        "node::b": {"coef": 1.0, "intercept": 0.0, "fitted": False},
    }
    return X, estimators, calibrators


def test_collapsed_weights_match_sklearn_and_round_trip(tmp_path):
    X, estimators, calibrators = _fitted_estimators()
    nodes = list(estimators)
    bundle, metadata = LogisticWeightBundle.from_estimators(
        estimators, nodes, calibrators
    )
    expected = np.column_stack(
        [estimators[node].predict_proba(X)[:, 1] for node in nodes]
    )
    actual = bundle.raw_probabilities(X, batch_size=11)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)
    calibrated = bundle.calibrated_probabilities(actual)
    np.testing.assert_array_equal(calibrated[:, 1], actual[:, 1])
    assert set(metadata) == set(nodes)

    path = tmp_path / "weights.npz"
    bundle.save(path)
    restored = LogisticWeightBundle.load(path)
    np.testing.assert_array_equal(restored.raw_probabilities(X), actual)
    assert restored.node_names == nodes


def test_bundle_applies_conventional_platt_map_to_decision_score(tmp_path):
    X, estimators, calibrators = _fitted_estimators()
    nodes = list(estimators)
    bundle, _ = LogisticWeightBundle.from_estimators(
        estimators,
        nodes,
        calibrators,
        calibration_score_input="decision_function",
    )
    raw = bundle.raw_probabilities(X)
    decision = np.column_stack(
        [estimators[node].decision_function(X) for node in nodes]
    )
    np.testing.assert_allclose(
        bundle.decision_scores(X), decision, rtol=0, atol=1e-12
    )
    expected = 1.0 / (
        1.0 + np.exp(-(decision[:, 0] * 1.7 - 0.2))
    )
    calibrated = bundle.calibrated_probabilities(raw, decision=decision)
    np.testing.assert_allclose(calibrated[:, 0], expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(calibrated[:, 1], raw[:, 1])

    path = tmp_path / "decision_weights.npz"
    bundle.save(path)
    restored = LogisticWeightBundle.load(path)
    np.testing.assert_array_equal(restored.platt_uses_decision, [True, True])
    np.testing.assert_allclose(
        restored.calibrated_probabilities(raw), calibrated, rtol=0, atol=2e-12
    )


def test_collapsed_weights_match_sklearn_for_float32_features_at_float64_semantics():
    X, estimators, calibrators = _fitted_estimators()
    X = X.astype(np.float32)
    bundle, _ = LogisticWeightBundle.from_estimators(
        estimators, list(estimators), calibrators
    )
    expected = np.column_stack(
        [
            estimators[node].predict_proba(X.astype(np.float64))[:, 1]
            for node in estimators
        ]
    )
    np.testing.assert_allclose(bundle.raw_probabilities(X), expected, rtol=0, atol=5e-13)


def test_torch_affine_scoring_matches_numpy_float64():
    pytest.importorskip("torch")
    X, estimators, calibrators = _fitted_estimators()
    bundle, _ = LogisticWeightBundle.from_estimators(
        estimators, list(estimators), calibrators
    )
    expected_raw = bundle.raw_probabilities(X)
    expected_calibrated = bundle.calibrated_probabilities(expected_raw)
    raw, calibrated = bundle.torch_probabilities(
        X, device="cpu", dtype="float64", batch_size=13
    )
    np.testing.assert_allclose(raw, expected_raw, rtol=0, atol=1e-12)
    np.testing.assert_allclose(calibrated, expected_calibrated, rtol=0, atol=1e-12)


def test_selected_reference_cache_must_match_bundle_layer():
    X = np.zeros((3, 1, 7), dtype=np.float32)
    with pytest.raises(ValueError, match="records layer 4"):
        materialize_bundle_features(
            X, layer=5, expected_dim=7, cache_metadata={"layer": 4}
        )
    selected = materialize_bundle_features(
        X, layer=5, expected_dim=7, cache_metadata={"layer": 5}
    )
    assert selected.shape == (3, 7)


def test_tracked_selection_record_identifies_the_deployed_model():
    validate_frozen_selection(DEFAULT_SELECTION_RECORD, "56f957c2c612")


def test_selection_gate_rejects_incomplete_or_wrong_artifact(tmp_path):
    record = tmp_path / "selection.md"
    record.write_text("**Status:** incomplete\nselected abc123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not marked frozen or complete"):
        validate_frozen_selection(record, "abc123")

    record.write_text(
        "**Status:** frozen\nSelected deployment artifact hash: `abcdef123456`\n",
        encoding="utf-8",
    )
    validate_frozen_selection(record, "abcdef123456")
    record.write_text(
        "**Status:** complete; hypothesis-release artifact selected\n"
        "Selected deployment artifact hash: `abcdef123456`\n",
        encoding="utf-8",
    )
    validate_frozen_selection(record, "abcdef123456")
    with pytest.raises(ValueError, match="selects abcdef123456"):
        validate_frozen_selection(record, "123456abcdef")


def test_enabled_tasks_supports_explicit_donor_only_and_rejects_bad_lists():
    assert enabled_tasks_from_manifest({}) == ("donor", "acceptor")
    assert enabled_tasks_from_manifest({"enabled_tasks": ["donor"]}) == ("donor",)
    for value in ([], ["acceptor", "acceptor"], ["class"], "donor"):
        with pytest.raises(ValueError, match="Invalid enabled_tasks"):
            enabled_tasks_from_manifest({"enabled_tasks": value})


def test_rank_preserving_calibrator_filter_uses_source_order():
    payload = {
        "node_names": ["node::c", "node::a", "node::b"],
        "calibrators": {
            "node::a": {"fitted": True, "coef": 1.2},
            "node::b": {"fitted": True, "coef": -0.1},
            "node::c": {"fitted": False, "coef": 1.0},
        },
    }
    nodes, report = _rank_preserving_calibrator_nodes(
        payload, ["node::a", "node::b", "node::c"]
    )
    assert nodes == ["node::a"]
    assert report["n_exported"] == 1
    assert report["excluded_nodes"] == {
        "node::b": "nonpositive_slope",
        "node::c": "unfitted",
    }


def test_model_fit_signature_resolves_explicit_and_default_lr_settings():
    base = {
        "model": {
            "family": "logistic",
            "params": {"layer__layer": 33, "clf__C": 0.1},
        }
    }
    explicit = {
        "model": {
            "family": "logistic",
            "params": {
                "layer__layer": 33,
                "clf__C": 0.1,
                "clf__penalty": "l2",
                "clf__solver": "lbfgs",
            },
        }
    }
    assert _model_fit_signature(base) == _model_fit_signature(explicit)


def test_hierarchy_consistent_calls_filters_without_changing_scores():
    names = ["class::child", "superclass::parent"]
    probabilities = np.array([[0.8, 0.3], [0.8, 0.9]])
    original = probabilities.copy()
    flags = hierarchy_consistent_calls(
        probabilities,
        names,
        {"superclass::parent": ["class::child"]},
        threshold=0.5,
    )
    np.testing.assert_array_equal(flags, [[False, False], [True, True]])
    np.testing.assert_array_equal(probabilities, original)
