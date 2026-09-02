#!/usr/bin/env python3
"""Focused tests for the shared-trunk multi-label MLP estimand."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import run as ml_run  # noqa: E402
from data import LabelSpace  # noqa: E402
from models import STOCHASTIC_FAMILIES, build_model  # noqa: E402
from multitask_mlp import (  # noqa: E402
    evaluate_multitask,
    evaluate_multitask_holdout,
    fit_final_multitask_model,
)
from splitters import make_folds  # noqa: E402


def problem():
    rng = np.random.default_rng(20260811)
    groups = np.repeat([f"g{i}" for i in range(6)], 4)
    X = rng.normal(size=(groups.size, 6))
    # Every group contains both classes for both outputs. This makes any
    # single-class failure a harness error rather than a fixture accident.
    Y = np.tile(
        np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int8),
        (6, 1),
    )
    space = LabelSpace(
        node_names=["class::child", "superclass::parent"],
        Y=Y,
        levels=["class", "superclass"],
        descendants={
            "class::child": set(),
            "superclass::parent": {"class::child"},
        },
    )
    return X, space, groups


def small_spec(seed: int = 0):
    spec = build_model("multitask_mlp", random_state=seed)
    spec.pipeline.set_params(
        clf__hidden_layer_sizes=(5,),
        clf__activation="relu",
        clf__solver="adam",
        clf__alpha=0.01,
        clf__learning_rate_init=0.005,
        clf__batch_size=8,
        clf__max_iter=8,
        clf__early_stopping=False,
    )
    spec.param_grid = []
    return spec


def test_multitask_family_is_registered_as_stochastic():
    spec = build_model("multitask_mlp", random_state=7)
    assert spec.name == "multitask_mlp"
    assert spec.stochastic is True
    assert "multitask_mlp" in STOCHASTIC_FAMILIES
    assert spec.pipeline.named_steps["clf"].random_state == 7


def test_one_two_dimensional_fit_is_made_per_outer_fold(monkeypatch):
    X, space, groups = problem()
    folds = make_folds("leave_one_group_out", groups)
    observed_targets = []
    original_fit = MLPClassifier.fit

    def recording_fit(self, features, target, *args, **kwargs):
        observed_targets.append(np.asarray(target).shape)
        return original_fit(self, features, target, *args, **kwargs)

    monkeypatch.setattr(MLPClassifier, "fit", recording_fit)
    result = evaluate_multitask(
        small_spec(),
        X,
        space,
        folds,
        task="acceptor",
        n_jobs=1,
        require_complete_predictions=True,
    )

    assert observed_targets == [(20, 2)] * len(folds)
    assert result.Y_score.shape == space.Y.shape
    assert np.isfinite(result.Y_score).all()
    assert result.fold_summary["fit_unit"] == "task_outer_fold"
    assert result.fold_summary["n_model_fits"] == len(folds)
    assert result.selection["__shared_trunk__"]["cross_label_training"] is True
    assert result.selection["__shared_trunk__"]["cross_task_training"] is False


def test_held_out_labels_cannot_change_their_own_fold_predictions():
    X, space, groups = problem()
    folds = make_folds("leave_one_group_out", groups)
    first = evaluate_multitask(
        small_spec(3),
        X,
        space,
        folds,
        task="acceptor",
        n_jobs=1,
        require_complete_predictions=True,
    )

    held_out = np.flatnonzero(groups == "g0")
    changed_Y = space.Y.copy()
    changed_Y[held_out] = 1 - changed_Y[held_out]
    changed_space = LabelSpace(
        node_names=list(space.node_names),
        Y=changed_Y,
        levels=list(space.levels),
        descendants=copy.deepcopy(space.descendants),
    )
    changed = evaluate_multitask(
        small_spec(3),
        X,
        changed_space,
        folds,
        task="acceptor",
        n_jobs=1,
        require_complete_predictions=True,
    )

    np.testing.assert_array_equal(
        first.Y_score[held_out], changed.Y_score[held_out]
    )


def test_multitask_evaluation_is_seed_deterministic():
    X, space, groups = problem()
    folds = make_folds("leave_one_group_out", groups)
    first = evaluate_multitask(
        small_spec(11), X, space, folds, task="acceptor", n_jobs=1
    )
    second = evaluate_multitask(
        small_spec(11), X, space, folds, task="acceptor", n_jobs=1
    )
    np.testing.assert_array_equal(first.Y_score, second.Y_score)


def test_multitask_scores_do_not_depend_on_worker_count():
    X, space, groups = problem()
    folds = make_folds("leave_one_group_out", groups)
    serial = evaluate_multitask(
        small_spec(5), X, space, folds, task="acceptor", n_jobs=1
    )
    parallel = evaluate_multitask(
        small_spec(5), X, space, folds, task="acceptor", n_jobs=2
    )
    np.testing.assert_array_equal(serial.Y_score, parallel.Y_score)


def test_final_shared_model_scores_every_holdout_output():
    X, space, _ = problem()
    training_space = LabelSpace(
        node_names=list(space.node_names),
        Y=space.Y[:20],
        levels=list(space.levels),
        descendants=copy.deepcopy(space.descendants),
    )
    model = fit_final_multitask_model(small_spec(13), X[:20], training_space)
    holdout_space = LabelSpace(
        node_names=list(space.node_names),
        Y=space.Y[20:],
        levels=list(space.levels),
        descendants=copy.deepcopy(space.descendants),
    )
    result = evaluate_multitask_holdout(
        model, X[20:], holdout_space, task="acceptor"
    )
    assert result.Y_score.shape == holdout_space.Y.shape
    assert np.isfinite(result.Y_score).all()
    assert result.fold_summary["scheme"] == "holdout_single_shot"


def test_multitask_inner_search_is_rejected_until_it_has_a_task_objective():
    X, space, groups = problem()
    folds = make_folds("leave_one_group_out", groups)
    with pytest.raises(ValueError, match="pinned model.params"):
        evaluate_multitask(
            small_spec(), X, space, folds, task="acceptor", tune=True
        )


def test_selection_eligible_multitask_model_requires_a_seed_aggregate():
    config = {
        "evaluation": {
            "regime": "lougo_70_pid",
            "role": "candidate",
            "selection_eligible": True,
        },
        "data": {"holdout": "include"},
        "splits": {
            "grouping": "cluster+orthogroup",
            "min_seq_id": 0.7,
            "scheme": "leave_one_group_out",
        },
        "model": {"family": "multitask_mlp"},
    }
    with pytest.raises(SystemExit, match="require a seed_aggregate"):
        ml_run.validate_evaluation_contract(config)

    config["evaluation"].update(
        {
            "selection_unit": "seed_aggregate",
            "required_seeds": [0, 1, 2],
            "deployment_seed": 0,
        }
    )
    contract = ml_run.validate_evaluation_contract(config)
    assert contract["individual_run_selection_eligible"] is False


def test_exploratory_multitask_config_is_valid_and_pinned():
    path = (
        REPO_ROOT
        / "code/ml/configs/neural/multitask_mlp_d1_w256_relu_esmc600m_loogo.yaml"
    )
    config = ml_run.load_config(path)
    contract = ml_run.validate_evaluation_contract(config)
    assert contract["role"] == "sensitivity"
    assert contract["selection_eligible"] is False
    assert contract["selection_unit"] == "seed_aggregate"
    assert config["model"]["family"] == "multitask_mlp"
    assert config["model"]["params"]["clf__hidden_layer_sizes"] == [256]
