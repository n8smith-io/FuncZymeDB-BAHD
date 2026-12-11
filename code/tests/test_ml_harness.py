#!/usr/bin/env python3
"""
Tests for the FuncPred-AI ML harness.

The harness tests cover three evaluation invariants:

    a) leakage is detected when it is deliberately introduced
    b) no emitted fold shares a group between train and test
    c) an identical config gives identical results

Everything else here supports those: the closure invariant, the roll-up
restriction to unambiguous ontology edges, and the guard against a degenerate
clustering.

Run:
python -m pytest code/tests/test_ml_harness.py -q
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import calibration as calib  # noqa: E402
import global_configuration_lr as global_lr  # noqa: E402
import layer_sweep  # noqa: E402
import pathway_complementarity as pathway_comp  # noqa: E402
import run as ml_run  # noqa: E402
import run_seeded_baselines as seeded_runs  # noqa: E402
import structure_matrix  # noqa: E402
from data import (  # noqa: E402
    LabelSpace,
    apply_group_support_floor,
    apply_positive_floor,
    assert_file_sha256,
    collect_holdout_ids,
    load_database,
    load_dataset,
    og_orphan_mask,
    resolve_holdout_ids,
    select_nodes,
)
from evaluation import (  # noqa: E402
    evaluate,
    materialize_fixed_representation,
    subset_report,
)
from features import EmbeddingCache, LayerSelector, feature_set_from_config  # noqa: E402
from hierarchy import ClosureViolation, NPClassifierHierarchy  # noqa: E402
from models import ModelSpec, assert_no_class_weight, build_model  # noqa: E402
from make_temporal_config import temporal_config_from_selected  # noqa: E402
from splitters import (  # noqa: E402
    FoldIntegrityError,
    build_groups,
    check_fold_integrity,
    groups_from_cluster_and_orthogroup,
    inner_folds,
    make_folds,
)

FUNCPRED_DIR = REPO_ROOT / "code" / "funcpred"
if str(FUNCPRED_DIR) not in sys.path:
    sys.path.insert(0, str(FUNCPRED_DIR))

import FP_OG  # noqa: E402

DB_PATH = REPO_ROOT / "data" / "database" / "BAHDv8.pfam.json"

RNG = np.random.default_rng(20260802)


def test_scientific_input_hash_pin_rejects_snapshot_drift(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text("first", encoding="utf-8")
    expected = hashlib.sha256(b"first").hexdigest()
    assert assert_file_sha256(path, expected, label="test database") == expected

    path.write_text("second", encoding="utf-8")
    with pytest.raises(ValueError, match="Regenerate the artifact"):
        assert_file_sha256(path, expected, label="test database")


def lougo_candidate_config():
    return {
        "evaluation": {
            "regime": "lougo_70_pid",
            "role": "candidate",
            "selection_eligible": True,
            "complexity_tier": 3,
        },
        "data": {"holdout": "include"},
        "features": {"name": "synthetic", "cache": "synthetic.npz"},
        "splits": {
            "grouping": "cluster+orthogroup",
            "min_seq_id": 0.70,
            "scheme": "leave_one_group_out",
        },
        "model": {"family": "logistic"},
    }


def global_lr_config():
    return {
        "representations": [
            {
                "model_size": "ESMC-600M",
                "cache": "600m.npz",
                "layers": [31, 32],
            },
            {
                "model_size": "ESMC-6B",
                "cache": "6b.npz",
                "layers": [78, 79],
            },
        ],
        "classifier": {"penalty": "l2", "solver": "lbfgs", "C": [0.1, 1.0]},
    }


def test_global_configuration_lr_grid_gives_both_sizes_equal_opportunity():
    candidates = global_lr.complete_configurations(global_lr_config())
    by_size = {}
    for candidate in candidates:
        by_size.setdefault(candidate.model_size, []).append(candidate)
    assert set(by_size) == {"ESMC-600M", "ESMC-6B"}
    assert {name: len(values) for name, values in by_size.items()} == {
        "ESMC-600M": 4,
        "ESMC-6B": 4,
    }

    broken = global_lr_config()
    broken["representations"][1]["layers"].append(77)
    with pytest.raises(ValueError, match="same number of layer candidates"):
        global_lr.complete_configurations(broken)


def test_global_configuration_lr_inner_folds_are_common_group_disjoint_and_stable():
    groups = np.asarray(["a", "a", "b", "c", "d", "d", "e", "f"])
    rows = np.arange(len(groups))
    first = global_lr.common_inner_folds(rows, groups, n_splits=3)
    second = global_lr.common_inner_folds(rows, groups, n_splits=3)
    assert global_lr.fold_hash(first) == global_lr.fold_hash(second)
    check_fold_integrity(first, groups)
    assert sorted(np.concatenate([test for _, test in first]).tolist()) == list(rows)


def test_global_configuration_lr_excludes_nodes_unfit_in_an_inner_training_fold():
    folds = [
        (np.asarray([2, 3, 4, 5]), np.asarray([0, 1])),
        (np.asarray([0, 1, 4, 5]), np.asarray([2, 3])),
        (np.asarray([0, 1, 2, 3]), np.asarray([4, 5])),
    ]
    # First node's only positives occupy the first validation block, so its
    # corresponding inner training block is single-class. The second node has
    # positive support across blocks and remains a valid selection endpoint.
    space = LabelSpace(
        node_names=["rare", "viable"],
        Y=np.asarray(
            [
                [1, 1],
                [1, 0],
                [0, 1],
                [0, 0],
                [0, 1],
                [0, 0],
            ]
        ),
        levels=["class", "class"],
    )
    assert global_lr.viable_columns(space, folds).tolist() == [False, True]


def test_global_configuration_lr_selection_is_donor_noninferior_then_acceptor_balanced():
    rows = [
        {
            "candidate_key": "donor-only",
            "model_size": "ESMC-600M",
            "distance_from_final": 0,
            "C": 0.1,
            "donor": 0.91,
            "class": 0.12,
            "superclass": 0.13,
            "pathway": 0.25,
        },
        {
            "candidate_key": "balanced",
            "model_size": "ESMC-6B",
            "distance_from_final": 2,
            "C": 1.0,
            "donor": 0.89,
            "class": 0.18,
            "superclass": 0.17,
            "pathway": 0.29,
        },
        {
            "candidate_key": "outside-donor-margin",
            "model_size": "ESMC-600M",
            "distance_from_final": 1,
            "C": 0.1,
            "donor": 0.87,
            "class": 0.30,
            "superclass": 0.30,
            "pathway": 0.40,
        },
    ]
    selected = global_lr.choose_configuration(
        rows,
        donor_noninferiority_margin=0.03,
        practical_tolerance=0.005,
        model_preference=["ESMC-600M", "ESMC-6B"],
    )
    assert selected["candidate_key"] == "balanced"


def test_global_configuration_lr_direct_metrics_do_not_report_threshold_coverage():
    truth = np.asarray([[1, 0], [0, 1], [1, 0], [0, 1]])
    score = np.asarray([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])
    metrics = global_lr.direct_endpoint_metrics(
        truth, score, [0, 1], k_values=(1,)
    )
    assert metrics["macro_aupr"] == pytest.approx(1.0)
    assert "coverage" not in metrics


def test_pathway_complementarity_top_n_uses_lexical_id_for_boundary_ties():
    ids = np.asarray(["z", "b", "a", "c"])
    scores = np.asarray([0.9, 0.5, 0.5, 0.1])
    selected, boundary_ties = pathway_comp.deterministic_top_n(ids, scores, 2)
    assert ids[selected].tolist() == ["z", "a"]
    assert boundary_ties == 2


def test_pathway_complementarity_group_concentration_is_event_based():
    groups = np.asarray(["g1", "g1", "g2", "g3"])
    n_groups, largest_share = pathway_comp.group_concentration({0, 1, 2}, groups)
    assert n_groups == 2
    assert largest_share == pytest.approx(2 / 3)
    empty_groups, empty_share = pathway_comp.group_concentration(set(), groups)
    assert empty_groups == 0
    assert np.isnan(empty_share)


def test_lougo_70_contract_is_the_selection_regime():
    config = lougo_candidate_config()
    contract = ml_run.validate_evaluation_contract(config)
    assert contract["selection_eligible"] is True
    assert contract["result_scope"] == "funcpred_ai_model_selection"

    config["splits"]["min_seq_id"] = 0.8
    with pytest.raises(SystemExit, match="min_seq_id must be 0.70"):
        ml_run.validate_evaluation_contract(config)


def test_temporal_config_is_derived_after_selection_and_never_selects():
    selected = lougo_candidate_config()
    temporal = temporal_config_from_selected(selected, "selected.yaml")

    assert temporal["data"]["holdout"] == "exclude"
    assert temporal["features"] == selected["features"]
    assert temporal["model"] == selected["model"]
    assert temporal["evaluation"]["selection_eligible"] is False
    assert temporal["evaluation"]["role"] == "final_supplement"
    assert temporal["evaluation"]["selected_method_config_hash"]
    contract = ml_run.validate_evaluation_contract(temporal)
    assert contract["result_scope"] == "supplementary_or_reviewer_only"


def test_temporal_template_cannot_be_launched_directly():
    template = lougo_candidate_config()
    template["data"]["holdout"] = "exclude"
    template["evaluation"] = {
        "regime": "temporal_holdout",
        "role": "final_supplement",
        "selection_eligible": False,
        "run_after_model_selection": True,
        "source_regime": "lougo_70_pid",
        "template": True,
    }
    with pytest.raises(SystemExit, match="this is a template"):
        ml_run.validate_evaluation_contract(template)


def test_stochastic_candidate_is_selected_by_seed_aggregate():
    selected = lougo_candidate_config()
    selected["model"]["family"] = "mlp"
    with pytest.raises(SystemExit, match="require a seed_aggregate"):
        ml_run.validate_evaluation_contract(selected)

    selected["evaluation"].update(
        {
            "selection_unit": "seed_aggregate",
            "required_seeds": [0, 1, 2],
            "deployment_seed": 0,
        }
    )
    contract = ml_run.validate_evaluation_contract(selected)
    assert contract["individual_run_selection_eligible"] is False
    temporal = temporal_config_from_selected(selected, "selected_mlp.yaml")
    assert temporal["model"]["random_state"] == 0
    assert temporal["evaluation"]["selected_method_selection_unit"] == (
        "seed_aggregate"
    )


def test_selection_eligible_baseline_can_be_selected():
    baseline = lougo_candidate_config()
    baseline["evaluation"].update(
        {"role": "baseline", "complexity_tier": 2}
    )
    contract = ml_run.validate_evaluation_contract(baseline)
    assert contract["selection_eligible"] is True
    assert contract["result_scope"] == "baseline_method_selection"

    temporal = temporal_config_from_selected(baseline, "selected_baseline.yaml")
    assert temporal["evaluation"]["selected_method_config"] == (
        "selected_baseline.yaml"
    )


def test_selection_eligible_method_does_not_require_complexity_tier():
    config = lougo_candidate_config()
    del config["evaluation"]["complexity_tier"]
    contract = ml_run.validate_evaluation_contract(config)
    assert contract["selection_eligible"] is True

    config["evaluation"]["complexity_tier"] = "simple"
    with pytest.raises(SystemExit, match="complexity_tier"):
        ml_run.validate_evaluation_contract(config)


def test_active_structure_registry_is_the_only_selection_matrix():
    assert list(structure_matrix.ACTIVE_STRUCTURE_CONFIGS) == [
        "esm3_e",
        "esm3_fl",
        "esm3_e_fl",
    ]
    assert len(structure_matrix.PSC_EVALUATION_CONFIGS) == 7
    for path in structure_matrix.DETERMINISTIC_SELECTION_CONFIGS.values():
        contract = ml_run.validate_evaluation_contract(ml_run.load_config(path))
        assert contract["selection_eligible"] is True
    for path in structure_matrix.ACTIVE_MLP_CONFIGS.values():
        contract = ml_run.validate_evaluation_contract(ml_run.load_config(path))
        assert contract["selection_eligible"] is True
        assert contract["selection_unit"] == "seed_aggregate"

    retired = (
        REPO_ROOT / "code/ml/configs/structure/esm3_sequence_loogo.yaml",
        REPO_ROOT
        / "code/ml/configs/structure/esmc_esm3_structure_fusion_loogo.yaml",
        REPO_ROOT / "code/ml/configs/neural/esm3_sequence_mlp_loogo.yaml",
        REPO_ROOT
        / "code/ml/configs/neural/esmc_esm3_structure_fusion_mlp_loogo.yaml",
    )
    for path in retired:
        contract = ml_run.validate_evaluation_contract(ml_run.load_config(path))
        assert contract["role"] == "sensitivity"
        assert contract["selection_eligible"] is False


def test_seed_aggregate_preserves_hierarchy_endpoints(tmp_path):
    base = lougo_candidate_config()
    base["features"]["name"] = "candidate-arm"
    config_path = tmp_path / "candidate.json"
    config_path.write_text(json.dumps(base), encoding="utf-8")
    results_dir = tmp_path / "results"

    for seed, class_score in ((0, 0.30), (1, 0.50)):
        config = copy.deepcopy(base)
        config.setdefault("model", {})["random_state"] = seed
        run_dir = results_dir / seeded_runs.config_hash(config)
        run_dir.mkdir(parents=True)
        for name in (
            "metrics_donor.json",
            "metrics_acceptor.json",
            "predictions_donor.npz",
            "predictions_acceptor.npz",
        ):
            (run_dir / name).touch()
        summary = {
            "acceptor": {
                "endpoints": {
                    "class": {
                        "macro_aupr": class_score,
                        "macro_aupr_baseline": 0.10,
                        "micro_aupr": class_score + 0.10,
                        "micro_aupr_baseline": 0.12,
                    },
                    "superclass": {
                        "macro_aupr": class_score + 0.20,
                        "macro_aupr_baseline": 0.20,
                    },
                    "pathway": {"macro_aupr": class_score + 0.30},
                }
            },
            "donor": {"endpoints": {"donor": {"macro_aupr": 0.70 + seed * 0.10}}},
        }
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    payload = seeded_runs.rebuild_index(
        [config_path], [0, 1], results_dir, tmp_path / "seed_summary.json"
    )
    endpoints = payload["aggregates"]["candidate-arm"]["tasks"]["acceptor"][
        "endpoints"
    ]
    assert set(endpoints) == {"class", "superclass", "pathway"}
    assert endpoints["class"]["macro_aupr"]["mean"] == pytest.approx(0.40)
    assert endpoints["class"]["micro_aupr"]["mean"] == pytest.approx(0.50)
    assert payload["aggregates"]["candidate-arm"]["tasks"]["donor"][
        "endpoints"
    ]["donor"]["macro_aupr"]["mean"] == pytest.approx(0.75)


# -- feature configurations ---------------------------------------------


def test_feature_config_keeps_single_cache_layer_axis(tmp_path):
    path = tmp_path / "sequence.npz"
    array = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2)
    EmbeddingCache("sequence", ["a", "b", "c"], array).save(path)

    features = feature_set_from_config(
        {"name": "sequence", "cache": str(path)}, ["c", "a"]
    )

    assert features.X.shape == (2, 4, 2)
    np.testing.assert_array_equal(features.X[0], array[2])


def test_fusion_requires_explicit_layer_and_records_components(tmp_path):
    sequence_path = tmp_path / "sequence.npz"
    structure_path = tmp_path / "structure.npz"
    ids = ["a", "b", "c"]
    sequence = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2)
    structure = np.arange(3 * 3, dtype=np.float32).reshape(3, 3)
    EmbeddingCache("sequence", ids, sequence).save(sequence_path)
    EmbeddingCache("structure-conditioned", ids, structure).save(structure_path)
    config = {
        "name": "fusion",
        "components": [
            {"name": "sequence-layer2", "cache": str(sequence_path), "layer": 2},
            {"name": "structure-conditioned", "cache": str(structure_path)},
        ],
    }

    features = feature_set_from_config(config, ["b", "a"])

    assert features.X.shape == (2, 5)
    np.testing.assert_array_equal(features.X[:, :2], sequence[[1, 0], 2, :])
    np.testing.assert_array_equal(features.X[:, 2:], structure[[1, 0], :])
    assert features.provenance["components"][0]["selected_layer"] == 2
    assert features.provenance["components"][1]["selected_layer"] is None

    del config["components"][0]["layer"]
    with pytest.raises(ValueError, match="declare its layer explicitly"):
        feature_set_from_config(config, ids)


# -- fixtures ------------------------------------------------------------


def synthetic_problem(n=90, d=16, n_groups=15, seed=0):
    """A small grouped multi-label problem with real signal.

    Group membership drives the label, which is what makes the leakage test
    meaningful: a group-blind split can cheat, a group-aware one cannot.
    """
    rng = np.random.default_rng(seed)
    groups = np.asarray([f"g{i % n_groups}" for i in range(n)])
    group_effect = {g: rng.normal(size=d) for g in np.unique(groups)}
    X = np.stack([group_effect[g] + rng.normal(scale=0.6, size=d) for g in groups])
    w = rng.normal(size=d)
    logit = X @ w
    y = (logit > np.median(logit)).astype(int)
    y2 = (X @ rng.normal(size=d) > 0).astype(int)
    space = LabelSpace(
        node_names=["node::a", "node::b"],
        Y=np.column_stack([y, y2]).astype(np.int8),
        levels=["class", "class"],
    )
    return X, space, groups


# -- (b) fold integrity --------------------------------------------------


def test_group_aware_folds_have_no_group_overlap():
    _, _, groups = synthetic_problem()
    for scheme in ("leave_one_group_out", "group_kfold"):
        folds = make_folds(scheme, groups, n_splits=5)
        check_fold_integrity(folds.folds, groups)  # raises on overlap
        for train_idx, test_idx in folds:
            assert not (
                set(groups[train_idx]) & set(groups[test_idx])
            ), f"{scheme} leaked a group"


def test_fold_integrity_rejects_a_leaky_split():
    _, _, groups = synthetic_problem()
    n = groups.size
    leaky = [(np.arange(n - 10), np.arange(n - 20, n))]  # overlapping indices
    with pytest.raises(FoldIntegrityError):
        check_fold_integrity(leaky, groups)


def test_inner_folds_are_group_aware_within_the_outer_training_block():
    _, _, groups = synthetic_problem()
    outer = make_folds("group_kfold", groups, n_splits=5)
    train_idx, _ = outer.folds[0]
    cv = inner_folds(train_idx, groups, n_splits=3)
    train_groups = groups[train_idx]
    for inner_train, inner_test in cv:
        assert not (
            set(train_groups[inner_train]) & set(train_groups[inner_test])
        ), "inner CV leaked a group"


def test_group_support_floor_declares_estimability_before_fitting():
    groups = np.asarray(["g0", "g0", "g1", "g1", "g2", "g2"])
    space = LabelSpace(
        node_names=["class::one-group", "class::two-groups", "pathway::parent"],
        Y=np.asarray(
            [
                [1, 1, 1],
                [1, 0, 1],
                [0, 1, 1],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
            ],
            dtype=np.int8,
        ),
        levels=["class", "class", "pathway"],
        descendants={
            "pathway::parent": {"class::one-group", "class::two-groups"}
        },
    )

    reduced, report = apply_group_support_floor(space, groups)

    assert reduced.node_names == ["class::two-groups", "pathway::parent"]
    # Two positives in two independent groups is deliberately sufficient; the
    # primary path has no separate five-example convention.
    assert int(reduced.Y[:, 0].sum()) == 2
    assert reduced.descendants["pathway::parent"] == {"class::two-groups"}
    assert report.summary()["n_kept"] == 2
    assert report.summary()["n_dropped"] == 1
    dropped = report.dropped[0]
    assert dropped["node"] == "class::one-group"
    assert dropped["positive_groups"] == 1
    assert dropped["reason"] == "positive_groups<2"


def test_group_support_floor_checks_group_vector_shape():
    _, space, _ = synthetic_problem()
    with pytest.raises(ValueError, match="expected"):
        apply_group_support_floor(space, ["too", "short"])


# -- (a) leakage detection -----------------------------------------------


def test_leaked_feature_is_detected_as_such():
    """A feature copying the label must score near-perfectly; a real one must not.

    This is the canary. If a future refactor lets fold-dependent information into
    the feature matrix, this test still passes -- so it is paired with the fold
    integrity tests above, which catch the split-level version of the same bug.
    """
    X, space, groups = synthetic_problem()
    folds = make_folds("group_kfold", groups, n_splits=5)
    spec = build_model("logistic")

    honest = evaluate(spec, X, space, folds, task="honest", tune=False)
    honest_aupr = honest.per_node["node::a"]["aupr"]

    leaked_X = np.column_stack([X, space.Y[:, 0].astype(float) * 10.0])
    leaked = evaluate(spec, leaked_X, space, folds, task="leaked", tune=False)
    leaked_aupr = leaked.per_node["node::a"]["aupr"]

    assert leaked_aupr > 0.99, "the deliberately leaked feature was not detected"
    assert leaked_aupr > honest_aupr, "leakage did not inflate the score"


def test_group_blind_split_beats_group_aware_on_grouped_data():
    """Group structure must actually matter, or the harness proves nothing."""
    X, space, groups = synthetic_problem()
    aware = evaluate(
        build_model("logistic"), X, space,
        make_folds("group_kfold", groups, n_splits=5), task="aware", tune=False,
    )
    singleton = np.asarray([f"s{i}" for i in range(groups.size)])
    blind = evaluate(
        build_model("logistic"), X, space,
        make_folds("group_kfold", singleton, n_splits=5), task="blind", tune=False,
    )
    assert (
        blind.per_node["node::a"]["aupr"] >= aware.per_node["node::a"]["aupr"] - 1e-9
    ), "group-aware evaluation should not be easier than group-blind"


# -- (c) determinism -----------------------------------------------------


def test_identical_config_gives_identical_results():
    X, space, groups = synthetic_problem()
    folds_a = make_folds("group_kfold", groups, n_splits=5)
    folds_b = make_folds("group_kfold", groups, n_splits=5)
    assert folds_a.hash() == folds_b.hash(), "fold assignment is not deterministic"

    first = evaluate(build_model("logistic"), X, space, folds_a, task="t", tune=True)
    second = evaluate(build_model("logistic"), X, space, folds_b, task="t", tune=True)
    np.testing.assert_allclose(
        np.nan_to_num(first.Y_score, nan=-1.0),
        np.nan_to_num(second.Y_score, nan=-1.0),
        rtol=0,
        atol=0,
    )


# -- label space ---------------------------------------------------------

def test_og_orphan_mask_marks_sole_characterized_members():
    ids = ["e1", "e2", "e3", "e4", "e5"]
    orthogroups = ["a", "a", "b", "NA", "c"]
    mask = og_orphan_mask(ids, orthogroups)
    # a has two members; b and c have one; NA counts as an orphan.
    assert mask.tolist() == [False, False, True, True, True]


def test_subset_report_reuses_scores_and_does_not_refit():
    """A subset must be a re-aggregation, never a second selection step."""
    X, space, groups = synthetic_problem()
    folds = make_folds("group_kfold", groups, n_splits=4, y=space.Y[:, 0])
    spec = build_model("logistic")
    result = evaluate(spec, X, space, folds, task="subset", tune=False)

    mask = np.zeros(space.Y.shape[0], dtype=bool)
    mask[::2] = True
    report = subset_report(result, mask, name="evens", description="every other")

    assert report["name"] == "evens"
    assert report["n_enzymes"] == int(mask.sum())
    assert report["n_positives"] == int(result.Y_true[mask].sum())
    # Per-node metrics are intentionally absent on subsets.
    assert "per_node" not in report
    with pytest.raises(ValueError):
        subset_report(result, np.zeros(3, dtype=bool), name="wrong-length")


def test_union_grouping_merges_a_cluster_that_straddles_two_orthogroups():
    """The case leave-one-OG-out alone gets wrong.

    e2 and e3 are >=70% identical (one cluster) but sit in different orthogroups.
    Holding out OG b would leave e2 in training, so the held-out enzyme would
    still have a near-duplicate to copy from and the fold would not test the
    OG-unseen scenario it claims to.
    """
    ids = ["e1", "e2", "e3", "e4"]
    cluster_of = {"e1": "c1", "e2": "c2", "e3": "c2", "e4": "c3"}
    orthogroups = ["a", "a", "b", "b"]

    og_only = build_groups("orthogroup", ids, orthogroups=orthogroups)
    assert og_only[1] != og_only[2], "fixture is wrong: e2/e3 should differ by OG"

    merged = groups_from_cluster_and_orthogroup(ids, cluster_of, orthogroups)
    assert merged[1] == merged[2], "the straddling cluster was not merged"
    # a-b chain via the shared cluster pulls all four into one group.
    assert len(set(merged)) == 1


def test_union_grouping_never_splits_a_cluster_or_an_orthogroup():
    """Merging may only coarsen. A finer group than either input is a leak."""
    ids = [f"e{i}" for i in range(12)]
    cluster_of = {eid: f"c{i % 4}" for i, eid in enumerate(ids)}
    orthogroups = [f"og{i % 3}" for i in range(12)]

    merged = groups_from_cluster_and_orthogroup(ids, cluster_of, orthogroups)
    by_cluster, by_og = {}, {}
    for eid, group in zip(ids, merged):
        by_cluster.setdefault(cluster_of[eid], set()).add(group)
        by_og.setdefault(orthogroups[ids.index(eid)], set()).add(group)
    assert all(len(v) == 1 for v in by_cluster.values()), "a cluster was split"
    assert all(len(v) == 1 for v in by_og.values()), "an orthogroup was split"


def test_unassigned_orthogroups_do_not_pool_under_the_union():
    """'NA' is not a group. Two unassigned enzymes must not be merged by it."""
    ids = ["e1", "e2"]
    merged = groups_from_cluster_and_orthogroup(
        ids, {"e1": "c1", "e2": "c2"}, ["NA", "NA"]
    )
    assert merged[0] != merged[1]


def test_only_date_filtered_dataset_requires_partition(tmp_path, monkeypatch):
    db_path = tmp_path / "BAHDv8.json"
    db_path.write_text(json.dumps({"enzymes": {"query": {}}, "compounds": {}, "reactions": {}}))
    fasta = tmp_path / "query.fa"
    fasta.write_text(">query\nACDEFG\n")

    def missing_partition(db):
        raise FileNotFoundError("no saved partition")

    monkeypatch.setattr("data.holdout_module.partition_ids", missing_partition)
    dataset = load_dataset(db_path, fasta, apply_floor=False)
    assert dataset.enzyme_ids == ["query"]
    assert dataset.n_holdout == 0
    with pytest.raises(FileNotFoundError, match="No temporal partition"):
        load_dataset(db_path, fasta, holdout="exclude")


@pytest.mark.study_inputs
def test_both_arms_read_the_same_locked_temporal_partition():
    """The one invariant the head-to-head comparison rests on.

    If FuncPred-OG and FuncPred-AI derive the held-out set separately they can
    drift, and the comparison silently becomes a measurement of the difference
    between two exclusion rules. Neither implements the rule: both read
    data/ml/holdout_partition.json.
    """
    import holdout

    db, _ = load_database(DB_PATH)
    ml_holdout, ml_mixed = resolve_holdout_ids(db)
    og_holdout = FP_OG.collect_test_set_ids(db)

    assert set(ml_holdout) == og_holdout
    assert og_holdout, "the locked partition holds out nothing"
    # An enzyme with pre-cutoff evidence is training in both arms, whatever it
    # was published alongside later.
    assert not (set(ml_mixed) & og_holdout)


@pytest.mark.study_inputs
def test_locked_partition_holds_out_only_post_cutoff_enzymes():
    """The check the structural rule failed: every held-out enzyme is prospective.

    Five enzymes passed the old row_index-prefix rule while carrying
    publications from before the cutoff, one of them by fourteen years.
    """
    import holdout

    partition = holdout.load_partition()
    cutoff = date.fromisoformat(partition["cutoff"])
    for enzyme_id in partition["holdout_ids"]:
        record = partition["enzymes"][enzyme_id]
        assert record["n_pre_cutoff"] == 0, f"{enzyme_id} has pre-cutoff evidence"
        assert date.fromisoformat(record["earliest"]) >= cutoff


def test_superseded_structural_holdout_rule_is_pinned():
    """Documents what the row_index-prefix rule did, so the change stays legible.

    Kept because the correction it motivated (28 -> 23 held-out enzymes) has to
    remain reproducible, not because anything reported still uses it.
    """
    db = {
        "enzymes": {
            "pure_test": {"row_index": ["3.1", "3.2"]},
            "pure_train": {"row_index": ["1.4"]},
            "mixed": {"row_index": ["1.4", "3.9"]},
            "test_with_na": {"row_index": ["NA", "3.7"]},
            "no_rows": {"row_index": []},
        }
    }
    holdout, ambiguous = collect_holdout_ids(db)
    assert holdout == ["pure_test", "test_with_na"]
    assert ambiguous == ["mixed"]


def test_holdout_partition_shares_the_training_node_list():
    """The holdout cannot choose its own columns, or column j means two things."""
    space = LabelSpace(
        node_names=["a", "b", "c"],
        Y=np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]]),
        levels=["class"] * 3,
        descendants={"a": {"b"}, "b": set(), "c": set()},
    )
    reduced = select_nodes(space.subset_rows([0, 1]), ["a", "c"])
    assert reduced.node_names == ["a", "c"]
    assert reduced.Y.shape == (2, 2)
    # 'b' was dropped, so it must not survive as a descendant edge either.
    assert reduced.descendants["a"] == set()
    with pytest.raises(ValueError):
        select_nodes(space, ["a", "nonexistent"])


def test_positive_floor_applies_per_node_and_reports_drops():
    Y = np.zeros((40, 3), dtype=np.int8)
    Y[:10, 0] = 1   # kept
    Y[:3, 1] = 1    # below floor
    Y[:, 2] = 1     # no negatives
    space = LabelSpace(
        node_names=["class::keep", "class::rare", "pathway::everything"],
        Y=Y,
        levels=["class", "class", "pathway"],
    )
    reduced, report = apply_positive_floor(space, min_positives=5)
    assert reduced.node_names == ["class::keep"]
    reasons = {row["node"]: row["reason"] for row in report.dropped}
    assert "below_positive_floor" in reasons["class::rare"]
    assert reasons["pathway::everything"] == "no_negatives"


def test_layer_selector_picks_a_layer_and_passes_2d_through():
    X3 = RNG.normal(size=(20, 5, 8))
    selected = LayerSelector(layer=2).fit_transform(X3)
    np.testing.assert_allclose(selected, X3[:, 2, :])

    X2 = RNG.normal(size=(20, 8))
    np.testing.assert_allclose(LayerSelector(layer=-1).fit_transform(X2), X2)

    with pytest.raises(ValueError):
        LayerSelector(layer=99).fit(X3)


def test_all_layer_cache_does_not_add_layer_to_search_grid():
    spec = build_model("logistic").with_layers(6)
    assert all("layer__layer" not in block for block in spec.param_grid)


def test_explicit_search_grid_replaces_registry_default_without_adding_layers():
    spec = build_model("logistic")
    ml_run._apply_declared_search_grid(
        spec,
        {
            "search_grid": [
                {
                    "clf__penalty": ["l1", "l2"],
                    "clf__solver": ["liblinear"],
                    "clf__C": [0.01, 0.1, 1.0],
                }
            ],
        },
    )
    assert spec.param_grid == [
        {
            "clf__penalty": ["l1", "l2"],
            "clf__solver": ["liblinear"],
            "clf__C": [0.01, 0.1, 1.0],
        }
    ]
    layered = spec.with_layers(4)
    assert "layer__layer" not in layered.param_grid[0]


def test_svm_comparison_uses_one_fixed_specification():
    model = ml_run.load_config(ML_DIR / "configs/svm_esmc600m_loogo.yaml")["model"]
    assert "search_grid" not in model and "fallback_params" not in model
    spec = build_model(model["family"])
    assert not spec.param_grid
    params = spec.pipeline.get_params()
    assert model["params"]["layer__layer"] == 35
    for key, value in {"clf__C": 0.1, "clf__kernel": "rbf", "clf__gamma": "scale",
                       "clf__probability": True}.items():
        assert model["params"][key] == params[key] == value


def test_multi_layer_inner_search_is_rejected():
    spec = build_model("logistic")
    spec.param_grid = [{"clf__C": [0.1], "layer__layer": [2, 4]}]
    with pytest.raises(ValueError, match="cannot be searched"):
        spec.with_layers(6)


def test_single_fixed_layer_is_allowed_in_classifier_search_grid():
    spec = build_model("logistic")
    spec.param_grid = [
        {"clf__C": [0.1, 1.0], "layer__layer": [4]},
        {"clf__C": [0.1], "layer__layer": [4]},
    ]
    assert spec.with_layers(6).param_grid == spec.param_grid


def test_layer_must_be_fixed_across_every_search_grid_block():
    spec = build_model("logistic")
    spec.param_grid = [
        {"clf__C": [0.1], "layer__layer": [4]},
        {"clf__C": [1.0]},  # inherits the pipeline's final-layer default
    ]
    with pytest.raises(ValueError, match="same fixed"):
        spec.with_layers(6)


def test_psc_layer_matrix_is_fixed_and_has_unique_config_hashes():
    tasks = layer_sweep.sweep_tasks()
    assert len(tasks) == 299
    hashes = []
    for task in tasks:
        config = layer_sweep.build_config(
            task["model"], task["layer"], bootstrap=0,
            family=task["family"], params=task["params"],
        )
        assert "tune" not in config["model"]
        assert "inner_splits" not in config["splits"]
        assert "search_grid" not in config["model"]
        assert config["model"]["params"]["layer__layer"] == task["layer"]
        hashes.append(layer_sweep.config_hash(config))
    assert len(set(hashes)) == len(tasks)


def test_configs_do_not_use_deprecated_tune_or_inner_splits_fields():
    for path in (ML_DIR / "configs").rglob("*.yaml"):
        config = ml_run.load_config(path)
        assert "tune" not in config.get("model", {}), path
        assert "inner_splits" not in config.get("splits", {}), path


@pytest.mark.parametrize(
    "model_cfg, message",
    [
        ({"search_grid": []}, "non-empty"),
        ({"search_grid": [{"clf__C": []}]}, "non-empty"),
        ({"params": {"clf__C": 0.1},
          "search_grid": [{"clf__C": [0.1]}]}, "mutually exclusive"),
    ],
)
def test_invalid_explicit_search_grid_is_rejected(model_cfg, message):
    with pytest.raises(SystemExit, match=message):
        ml_run._apply_declared_search_grid(build_model("logistic"), model_cfg)


# -- M4 guard ------------------------------------------------------------


def test_class_weight_is_rejected_everywhere():
    spec = build_model("logistic")
    assert_no_class_weight(spec)  # clean spec passes

    spec.pipeline.named_steps["clf"].class_weight = "balanced"
    with pytest.raises(ValueError, match="class_weight"):
        assert_no_class_weight(spec)

    grid_spec = build_model("logistic")
    grid_spec.param_grid = [{"clf__class_weight": [None, "balanced"]}]
    with pytest.raises(ValueError, match="class_weight"):
        assert_no_class_weight(grid_spec)


def test_final_refit_tunes_on_inner_splits_not_the_outer_fold_list(monkeypatch):
    """The final refit must search ``inner_splits`` folds, not every outer fold.

    This searched on ``folds.as_cv()``, which under the temporal config meant a
    162-fold grid search per node run serially -- ~26 h for the acceptor nodes on
    one core. The cost is invisible in the output, so only a test on the fold
    count keeps it from coming back.
    """
    import evaluation as ev

    X, space, groups = synthetic_problem()
    outer = make_folds("group_kfold", groups, n_splits=15)
    assert len(outer.folds) == 15, "need an outer list longer than inner_splits"

    seen = []

    real_search = ev.GridSearchCV

    def recording_search(*args, **kwargs):
        # A function, not a subclass: sklearn rejects *args in an estimator
        # __init__, and all this needs to observe is the cv it was handed.
        seen.append(len(list(kwargs["cv"])))
        return real_search(*args, **kwargs)

    monkeypatch.setattr(ev, "GridSearchCV", recording_search)

    spec = build_model("logistic")
    spec.param_grid = [{"clf__C": [0.1, 1.0]}]
    fitted = ev.fit_final_models(spec, X, space, outer, inner_splits=3)

    assert seen, "the final refit did not run a grid search at all"
    assert set(seen) == {3}, f"searched {set(seen)} folds, expected inner_splits=3"
    assert set(fitted) == set(space.node_names)


def test_final_refit_drops_single_class_nodes_rather_than_fitting_them():
    """A node with one class yields no model, and surfaces as one missing."""
    X, space, groups = synthetic_problem()
    space = LabelSpace(
        node_names=list(space.node_names),
        Y=np.column_stack([space.Y[:, 0], np.zeros(X.shape[0], dtype=np.int8)]),
        levels=list(space.levels),
    )
    outer = make_folds("group_kfold", groups, n_splits=5)

    from evaluation import fit_final_models

    fitted = fit_final_models(build_model("logistic"), X, space, outer, inner_splits=3)
    assert set(fitted) == {"node::a"}


# -- hierarchy -----------------------------------------------------------


def test_closure_violation_is_fatal():
    hierarchy = NPClassifierHierarchy.from_path()
    # Camphane monoterpenoids -> Monoterpenoids -> Terpenoids is a single-parent
    # chain, so omitting the superclass is a genuine violation.
    broken = [
        {
            "canonical_name": "synthetic-violation",
            "npclassifier": {
                "class_results": ["Camphane monoterpenoids"],
                "superclass_results": [],
                "pathway_results": ["Terpenoids"],
            },
        }
    ]
    with pytest.raises(ClosureViolation):
        hierarchy.assert_closure(broken)


def test_multiparent_absence_is_not_a_violation():
    """ACC is an Aminoacid but not a shikimate. Blind closure would corrupt it."""
    hierarchy = NPClassifierHierarchy.from_path()
    acc = [
        {
            "canonical_name": "1-Aminocyclopropanecarboxylic acid",
            "npclassifier": {
                "class_results": ["Aminoacids"],
                "superclass_results": ["Small peptides"],
                "pathway_results": ["Amino acids and Peptides"],
            },
        }
    ]
    report = hierarchy.assert_closure(acc)  # must not raise
    assert report.ok
    assert report.multiparent_absences, "the conditional edge should be recorded"
    assert "pathway::Shikimates and Phenylpropanoids" not in hierarchy.unambiguous_parents(
        "class::Aminoacids"
    )


def test_rollup_never_crosses_a_conditional_edge():
    hierarchy = NPClassifierHierarchy.from_path()
    nodes = [
        "class::Aminoacids",
        "superclass::Small peptides",
        "pathway::Amino acids and Peptides",
        "pathway::Shikimates and Phenylpropanoids",
    ]
    descendants = hierarchy.descendant_map(nodes)
    assert "class::Aminoacids" in descendants["superclass::Small peptides"]
    assert "class::Aminoacids" not in descendants[
        "pathway::Shikimates and Phenylpropanoids"
    ], "a conditional edge must not propagate scores"

    scores = np.array([[0.9, 0.1, 0.1, 0.1]])
    rolled = calib.enforce_rollup(scores, nodes, descendants)
    assert rolled[0, 1] == pytest.approx(0.9)  # unambiguous ancestor raised
    assert rolled[0, 3] == pytest.approx(0.1)  # conditional ancestor untouched


def test_rollup_is_monotone_and_violations_are_counted():
    nodes = ["class::child", "superclass::parent"]
    descendants = {"superclass::parent": {"class::child"}, "class::child": set()}
    scores = np.array([[0.8, 0.2], [0.1, 0.9]])
    before = calib.rollup_violation_rate(scores, nodes, descendants)
    assert before["violations"] == 1

    rolled = calib.enforce_rollup(scores, nodes, descendants)
    assert np.all(rolled >= scores), "roll-up must only increase scores"
    after = calib.rollup_violation_rate(rolled, nodes, descendants)
    assert after["violations"] == 0


# -- calibration ---------------------------------------------------------


def test_calibration_improves_a_deliberately_miscalibrated_score():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.2, size=500)
    # Squashed toward 0.5: informative ranking, badly calibrated magnitudes.
    raw = np.clip(0.45 + 0.1 * y + rng.normal(scale=0.02, size=500), 0, 1)
    Y_true = y.reshape(-1, 1)
    Y_score = raw.reshape(-1, 1)

    before = calib.expected_calibration_error(Y_true, Y_score)["ece"]
    result = calib.calibrate_out_of_fold(Y_true, Y_score, ["node::x"])
    after = calib.expected_calibration_error(Y_true, result.Y_calibrated)["ece"]
    assert after < before, "Platt calibration did not improve ECE"


def test_cross_fitted_calibration_does_not_use_a_test_blocks_labels():
    """Changing held-out labels cannot change that block's calibration map."""
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1]).reshape(-1, 1)
    scores = np.array([0.1, 0.8, 0.2, 0.7, 0.3, 0.9, 0.4, 0.6]).reshape(-1, 1)
    folds = [
        (np.arange(2, 8), np.array([0, 1])),
        (np.array([0, 1, 4, 5, 6, 7]), np.array([2, 3])),
        (np.array([0, 1, 2, 3, 6, 7]), np.array([4, 5])),
        (np.arange(0, 6), np.array([6, 7])),
    ]
    first = calib.calibrate_cross_fitted(y, scores, ["node::x"], folds)
    changed = y.copy()
    changed[:2] = 1 - changed[:2]
    second = calib.calibrate_cross_fitted(changed, scores, ["node::x"], folds)
    assert np.allclose(
        first.Y_calibrated[:2], second.Y_calibrated[:2]
    ), "the map applied to the first test block used that block's labels"
    assert first.diagnostics["row_test_coverage"] == "exactly_once"


def test_cross_fitted_calibration_requires_a_partition():
    y = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    folds = [(np.array([2, 3]), np.array([0, 1]))]  # rows 2 and 3 never tested
    with pytest.raises(ValueError, match="exactly one test fold"):
        calib.calibrate_cross_fitted(y, scores, ["node::x"], folds)


def test_smoothed_platt_uses_original_targets_without_a_penalty():
    decision = np.asarray([-2.0, -1.0, 0.2, 0.8, 1.5])
    y = np.asarray([0, 0, 0, 1, 1])
    fitted = calib.SmoothedPlattCalibrator("node::x").fit(decision, y)
    assert fitted.fitted
    assert fitted.target_positive == pytest.approx(3 / 4)
    assert fitted.target_negative == pytest.approx(1 / 5)
    assert fitted.coef > 0
    assert np.all((fitted.transform(decision) > 0) & (fitted.transform(decision) < 1))


def test_smoothed_platt_matches_sklearn_calibrated_classifier_cv():
    """Our artifact form reproduces sklearn's public conventional workflow."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict

    rng = np.random.default_rng(81)
    X = rng.normal(size=(80, 4))
    y = (1.2 * X[:, 0] - 0.6 * X[:, 1] + rng.normal(size=80) > 0).astype(int)
    groups = np.repeat(np.arange(20), 4)
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    base = LogisticRegression(C=0.3, solver="lbfgs", max_iter=2000)

    oof_decision = cross_val_predict(
        base, X, y, cv=folds, method="decision_function"
    )
    artifact_map = calib.SmoothedPlattCalibrator("node::x").fit(
        oof_decision, y
    )
    final_base = LogisticRegression(C=0.3, solver="lbfgs", max_iter=2000).fit(
        X, y
    )
    expected = artifact_map.transform(final_base.decision_function(X))

    library = CalibratedClassifierCV(
        estimator=base,
        method="sigmoid",
        cv=folds,
        ensemble=False,
    ).fit(X, y)
    np.testing.assert_allclose(
        expected, library.predict_proba(X)[:, 1], rtol=0, atol=2e-7
    )


def test_smoothed_cross_fit_and_prevalence_never_use_test_labels():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1]).reshape(-1, 1)
    decision = np.array([-2.0, 2.0, -1.5, 1.5, -1.0, 1.0, -0.5, 0.5]).reshape(-1, 1)
    folds = [
        (np.arange(2, 8), np.array([0, 1])),
        (np.array([0, 1, 4, 5, 6, 7]), np.array([2, 3])),
        (np.array([0, 1, 2, 3, 6, 7]), np.array([4, 5])),
        (np.arange(0, 6), np.array([6, 7])),
    ]
    first = calib.calibrate_cross_fitted_smoothed(
        y, decision, ["node::x"], folds
    )
    first_prevalence = calib.cross_fitted_prevalence(y, folds)
    changed = y.copy()
    changed[:2] = 1 - changed[:2]
    second = calib.calibrate_cross_fitted_smoothed(
        changed, decision, ["node::x"], folds
    )
    second_prevalence = calib.cross_fitted_prevalence(changed, folds)
    np.testing.assert_allclose(first.Y_calibrated[:2], second.Y_calibrated[:2])
    np.testing.assert_allclose(first_prevalence[:2], second_prevalence[:2])
    assert first.diagnostics["score_input"] == "decision_function"


def test_calibration_comparison_uses_one_global_method_matrix():
    y = np.asarray([[0], [0], [1], [1]])
    comparison = calib.compare_calibration_methods(
        y,
        {
            "selected": np.asarray([[0.1], [0.2], [0.8], [0.9]]),
            "cross_fitted_prevalence": np.full((4, 1), 0.5),
        },
    )
    assert comparison["selection_policy"].startswith("one procedure globally")
    assert comparison["methods"]["selected"]["pooled_brier"] < comparison[
        "methods"
    ]["cross_fitted_prevalence"]["pooled_brier"]


def test_aupr_always_carries_its_prevalence_baseline():
    from metrics import node_metrics

    y = np.zeros(100, dtype=int)
    y[:11] = 1
    scores = np.linspace(0, 1, 100)
    result = node_metrics(y, scores)
    assert result["aupr_baseline"] == pytest.approx(0.11)
    assert result["aupr_lift"] is not None


def test_mcc_is_zero_for_a_constant_predictor_at_any_prevalence():
    """The property that makes MCC worth carrying next to AUPR.

    A predictor that calls everything negative scores 0.99 accuracy on a rare
    node and an AUPR equal to prevalence. MCC calls it what it is, and does so
    identically at 1% and at 50% positives, so no baseline column is needed.
    """
    from metrics import matthews

    for prevalence in (0.01, 0.1, 0.5):
        y = (np.arange(1000) < 1000 * prevalence).astype(int)
        assert matthews(y, np.zeros_like(y)) == pytest.approx(0.0)
        assert matthews(y, np.ones_like(y)) == pytest.approx(0.0)
    y = np.array([1, 1, 0, 0])
    assert matthews(y, y) == pytest.approx(1.0)
    assert matthews(y, 1 - y) == pytest.approx(-1.0)


def test_reported_mcc_is_the_declared_threshold_not_the_best_one():
    """`mcc` must be the 0.5 operating point, with the ceiling kept separate.

    Reporting the maximum over a threshold grid would be selection on the same
    scores being reported -- the bias the whole harness is built to avoid -- so
    the two live under different names and only one of them is the result.
    """
    from metrics import DECLARED_THRESHOLD, node_metrics

    y = np.zeros(200, dtype=int)
    y[:20] = 1
    # Positives score 0.3-0.4: well separated, but every one of them sits below
    # 0.5, so the declared operating point calls nothing positive.
    scores = np.full(200, 0.05)
    scores[:20] = np.linspace(0.3, 0.4, 20)

    result = node_metrics(y, scores)
    assert result["mcc"] == pytest.approx(0.0)
    assert result["mcc_threshold"] == DECLARED_THRESHOLD
    assert result["mcc_max"] > 0.9
    assert result["mcc_max_threshold"] < DECLARED_THRESHOLD


def test_column_subset_resolves_completeness_within_its_own_columns():
    """A dead node elsewhere must not null a level that is fully scored.

    Micro pools over enzymes scored at every node it averages. If completeness
    were evaluated against the whole label space, one unevaluable node would
    take every per-level micro down with it -- the failure mode viability.py
    documents for the run-level number.
    """
    from metrics import aggregate_over_columns

    rng = np.random.default_rng(0)
    Y_true = (rng.random((60, 3)) < 0.3).astype(int)
    Y_score = rng.random((60, 3))
    Y_score[:, 2] = np.nan  # a node no fold managed to score

    scored = aggregate_over_columns(Y_true, Y_score, ["a", "b", "dead"], [0, 1])
    assert scored["micro_aupr"] is not None
    assert scored["n_enzymes_complete"] == 60
    assert scored["macro_mcc"] is not None

    whole = aggregate_over_columns(Y_true, Y_score, ["a", "b", "dead"], [0, 1, 2])
    assert whole["micro_aupr"] is not None
    assert whole["n_nodes_fully_scored"] == 2
    assert whole["excluded_partial_nodes"] == ["dead"]
    assert whole["n_enzymes_complete"] == 60


def test_precision_recall_and_hit_rate_at_k_differ():
    Y_true = np.array([[1, 0, 0, 0], [1, 1, 0, 0]])
    Y_score = np.array([[0.9, 0.8, 0.2, 0.1], [0.9, 0.1, 0.8, 0.2]])
    from metrics import precision_recall_at_k

    out = precision_recall_at_k(Y_true, Y_score, k=2)
    # enzyme 1: 1 of 2 top hits correct; enzyme 2: 1 of 2 -> precision 0.5
    assert out["precision_at_2"] == pytest.approx(0.5)
    # enzyme 1 recovers its only label, enzyme 2 recovers 1 of 2 -> 0.75
    assert out["recall_at_2"] == pytest.approx(0.75)
    assert out["hit_rate_at_2"] == pytest.approx(1.0)


def test_hierarchical_metric_credits_the_right_superclass():
    from metrics import hierarchical_prf

    truth = [{"class::a1", "superclass::A", "pathway::P"}]
    near_miss = [{"class::a2", "superclass::A", "pathway::P"}]
    exact = [{"class::a1", "superclass::A", "pathway::P"}]
    miss = [{"class::b1", "superclass::B", "pathway::Q"}]

    assert hierarchical_prf(truth, exact)["hierarchical_f1"] == pytest.approx(1.0)
    partial = hierarchical_prf(truth, near_miss)["hierarchical_f1"]
    assert 0.0 < partial < 1.0, "a near-miss should earn partial credit"
    assert hierarchical_prf(truth, miss)["hierarchical_f1"] == pytest.approx(0.0)


def test_hierarchical_metric_adds_ancestors_to_sets_not_scores():
    from metrics import score_matrix_metric_suite

    truth = np.array([[1, 1]])
    scores = np.array([[0.8, 0.2]])
    original = scores.copy()
    report = score_matrix_metric_suite(
        truth,
        scores,
        [0, 1],
        node_names=["class::child", "superclass::parent"],
        hierarchy_ancestors={
            "class::child": {"superclass::parent"},
            "superclass::parent": set(),
        },
        include_resolution_metrics=False,
        include_hierarchical=True,
    )
    assert report["hierarchical_f1"] == pytest.approx(1.0)
    np.testing.assert_array_equal(scores, original)


# -- label viability accounting (spec E8) --------------------------------


def _node(aupr, positives, skipped, n=100, unevaluated=0):
    return {
        "n": n,
        "positives": positives,
        "prevalence": positives / n,
        "aupr": aupr,
        "aupr_baseline": positives / n,
        "auroc": None if aupr is None else 0.5 + aupr / 4,
        "n_skipped_folds": skipped,
        "n_unevaluated": unevaluated,
    }


def test_viability_separates_evaluable_partial_and_unevaluable():
    from viability import classify_node

    assert classify_node(_node(0.4, 20, 0), n_folds=52) == "evaluable"
    assert classify_node(_node(0.3, 5, 3, unevaluated=8), n_folds=52) == "partial"
    assert classify_node(_node(None, 0, 52, unevaluated=100), n_folds=52) == "unevaluable"
    # Skipped in only a few folds, but every evaluated row was one class, so no
    # score exists: unevaluable, not partial.
    assert classify_node(_node(None, 0, 2, unevaluated=10), n_folds=52) == "unevaluable"


def test_macro_over_viable_nodes_excludes_partially_scored_ones():
    """The defect this module exists for: a partially-scored node must not be
    averaged in beside nodes scored on every fold."""
    from viability import restricted_aggregates, viable_nodes

    metrics = {
        "folds": {"n_folds": 10},
        "per_node": {
            "class::a": _node(0.60, 20, 0),
            "class::b": _node(0.40, 20, 0),
            "class::c": _node(0.02, 5, 4, unevaluated=40),  # partial, near-zero
            "class::d": _node(None, 0, 10, unevaluated=100),  # unevaluable
        },
    }

    assert viable_nodes(metrics) == ["class::a", "class::b"]
    restricted = restricted_aggregates(metrics, viable_nodes(metrics))
    assert restricted["macro_aupr"] == pytest.approx(0.50)
    assert restricted["node_set_size"] == 2

    # Averaging the partial node in drags the estimate down by a third without
    # any statement of what it was measured over.
    from metrics import aggregate_node_metrics

    as_reported = aggregate_node_metrics(metrics["per_node"])
    assert as_reported["n_nodes"] == 3
    assert as_reported["macro_aupr"] < restricted["macro_aupr"]


def test_micro_is_recoverable_once_dead_nodes_are_dropped():
    """A node no fold could score makes every enzyme incomplete, which is what
    drove micro AUPR to null on the LOOGO acceptor run."""
    from viability import restricted_aggregates

    rng = np.random.default_rng(0)
    n = 40
    y_true = rng.integers(0, 2, size=(n, 3))
    y_score = rng.random((n, 3))
    y_score[:, 2] = np.nan  # node 2: never evaluated
    predictions = {
        "node_names": np.array(["a", "b", "dead"], dtype=object),
        "y_true": y_true,
        "y_score": y_score,
    }
    metrics = {
        "folds": {"n_folds": 5},
        "per_node": {
            "a": _node(0.5, 20, 0),
            "b": _node(0.5, 20, 0),
            "dead": _node(None, 0, 5, unevaluated=n),
        },
    }

    all_nodes = restricted_aggregates(metrics, ["a", "b", "dead"], predictions)
    assert all_nodes["n_enzymes_complete"] == 0
    assert all_nodes.get("micro_aupr") is None

    viable = restricted_aggregates(metrics, ["a", "b"], predictions)
    assert viable["n_enzymes_complete"] == n
    assert viable["micro_aupr"] is not None


def test_single_positive_fold_falls_back_instead_of_voiding_the_run():
    """One positive in the training block must not void a whole nested search.

    No split can put a single positive into every inner training fold, so the
    inner CV is arithmetically impossible, not merely awkward. Under
    require_complete_predictions one such cell voids the entire run -- which is
    how the first PSC submission of the tuned arms failed. With a declared
    fallback the cell is fitted at the predeclared point and labelled as such.
    """
    X, space, groups = synthetic_problem()
    rare = np.zeros((space.Y.shape[0], 1), dtype=np.int8)
    # Two positives in two different groups: survives the outer group-support
    # rule, but any outer fold holding out one of them leaves a single positive.
    rare[np.flatnonzero(groups == "g0")[0]] = 1
    rare[np.flatnonzero(groups == "g1")[0]] = 1
    space = LabelSpace(
        node_names=[*space.node_names, "node::rare"],
        Y=np.column_stack([space.Y, rare]).astype(np.int8),
        levels=[*space.levels, "class"],
    )
    folds = make_folds("leave_one_group_out", groups)
    spec = build_model("logistic")

    without = evaluate(spec, X, space, folds, task="t", tune=True)
    assert np.isnan(without.Y_score[:, -1]).any(), (
        "expected the rare node to be unfittable without a fallback"
    )

    with_fallback = evaluate(
        spec, X, space, folds, task="t", tune=True,
        fallback_params={"clf__C": 0.1},
    )
    assert not np.isnan(with_fallback.Y_score).any(), (
        "a declared fallback must complete every cell"
    )
    used = [
        p for p in with_fallback.selection["node::rare"]
        if p.get("tuning") == "fallback_default"
    ]
    assert used, "the fallback fired but was not recorded"
    assert all(p["fallback_reason"] for p in used)
    assert with_fallback.per_node["node::rare"]["n_fallback_folds"] == len(used)


def test_evaluate_scores_do_not_depend_on_n_jobs():
    """Dispatch grain is a scheduling choice and must not move a number.

    ``evaluate`` dispatches (node, fold) pairs rather than whole nodes, so that
    a two-node donor task can still use every allocated core. That is only a
    scheduling change if the reassembled out-of-fold matrix is bit-identical to
    the serial one, which is what this pins.
    """
    X, space, groups = synthetic_problem()
    folds = make_folds("leave_one_group_out", groups)
    spec = build_model("logistic")

    serial = evaluate(spec, X, space, folds, task="t", tune=True, n_jobs=1)
    parallel = evaluate(spec, X, space, folds, task="t", tune=True, n_jobs=4)

    np.testing.assert_array_equal(serial.Y_score, parallel.Y_score)
    assert serial.selection == parallel.selection
    assert serial.skipped == parallel.skipped


def test_fixed_layer_is_materialized_before_parallel_fits():
    """The worker input is 2-D and numerically identical to pipeline selection."""
    X2, space, groups = synthetic_problem()
    X3 = np.stack([X2 - 3.0, X2, X2 + 7.0], axis=1)
    folds = make_folds("leave_one_group_out", groups)
    spec = build_model("logistic")
    spec.pipeline.set_params(layer__layer=1, clf__C=0.1)
    spec.param_grid = []

    selected = materialize_fixed_representation(spec.with_layers(3), X3)
    assert selected.ndim == 2
    assert selected.flags.c_contiguous
    np.testing.assert_array_equal(selected, X2)

    stacked = evaluate(spec, X3, space, folds, task="t", tune=False, n_jobs=2)
    direct = evaluate(spec, X2, space, folds, task="t", tune=False, n_jobs=2)
    np.testing.assert_array_equal(stacked.Y_score, direct.Y_score)


def test_singleton_layer_grid_can_be_materialized_safely():
    X2, _, _ = synthetic_problem()
    X3 = np.stack([X2, X2 + 1.0, X2 + 2.0], axis=1)
    spec = build_model("logistic")
    spec.param_grid = [{"layer__layer": [2], "clf__C": [0.1, 1.0]}]

    selected = materialize_fixed_representation(spec.with_layers(3), X3)
    np.testing.assert_array_equal(selected, X3[:, 2, :])


def test_evaluate_reports_micro_despite_a_node_no_fold_could_fit():
    """The primary path must not need `restricted_aggregates` to stay reportable.

    A node whose every fold is single-class contributes no scores to anyone. It
    used to null micro for the whole task -- the LOOGO acceptor runs reported
    `micro_aupr: null` off four such nodes out of fifty -- which made arms
    comparable only when they happened to fail identically.
    """
    X, space, groups = synthetic_problem()
    dead = np.zeros((space.Y.shape[0], 1), dtype=np.int8)  # no positives anywhere
    space = LabelSpace(
        node_names=[*space.node_names, "node::dead"],
        Y=np.column_stack([space.Y, dead]).astype(np.int8),
        levels=[*space.levels, "class"],
    )
    folds = make_folds("group_kfold", groups, n_splits=4, y=space.Y[:, 0])
    result = evaluate(build_model("logistic"), X, space, folds, task="t", tune=False)

    agg = result.aggregates
    assert agg["n_nodes_dead"] == 1
    assert agg["dead_nodes"] == ["node::dead"]
    assert agg["n_nodes_live"] == 2
    # The two live nodes are fully scored, so micro is available and honest.
    assert agg["n_enzymes_complete"] == space.Y.shape[0]
    assert agg["micro_aupr"] is not None
    assert "micro_reason" not in agg


def test_primary_evaluation_rejects_partial_prediction_matrices():
    X, space, groups = synthetic_problem()
    one_group = (groups == groups[0]).astype(np.int8)
    space = LabelSpace(
        node_names=[*space.node_names, "node::one-group"],
        Y=np.column_stack([space.Y, one_group]),
        levels=[*space.levels, "class"],
    )
    folds = make_folds("leave_one_group_out", groups)

    with pytest.raises(RuntimeError, match="requires one out-of-fold prediction"):
        evaluate(
            build_model("logistic"),
            X,
            space,
            folds,
            task="primary",
            tune=False,
            require_complete_predictions=True,
        )


# -- paired group bootstrap ----------------------------------------------


def test_paired_bootstrap_resamples_groups_not_enzymes():
    """The interval must widen when enzymes are nested inside groups.

    This is the whole reason the resampling unit is the group. Identical enzyme
    rows replicated within groups carry no extra information, and a bootstrap
    that resampled enzymes would report a narrower interval for the same
    evidence.
    """
    from sklearn.metrics import average_precision_score

    from metrics import bootstrap_ci, paired_group_bootstrap_macro_aupr

    rng = np.random.default_rng(0)
    n_groups, per_group = 12, 8
    groups = np.repeat(np.arange(n_groups), per_group)
    y = np.zeros((n_groups * per_group, 1), dtype=int)
    # Label is a property of the group, so enzymes within one are not
    # independent draws.
    positive_groups = rng.choice(n_groups, size=4, replace=False)
    for g in positive_groups:
        y[groups == g, 0] = 1
    score_a = (y[:, 0] + rng.normal(0, 0.6, size=y.shape[0])).reshape(-1, 1)
    score_b = rng.normal(0, 1, size=y.shape).reshape(-1, 1)

    grouped = paired_group_bootstrap_macro_aupr(
        y, score_a, score_b, groups, [0], n_boot=400, random_state=0
    )
    enzymewise = bootstrap_ci(
        np.arange(y.shape[0]),
        lambda rows: float(
            average_precision_score(y[rows, 0], score_a[rows, 0])
            - average_precision_score(y[rows, 0], score_b[rows, 0])
        ),
        n_boot=400,
        random_state=0,
    )
    grouped_width = grouped["upper"] - grouped["lower"]
    enzyme_width = enzymewise["upper"] - enzymewise["lower"]
    assert grouped_width > enzyme_width


def test_paired_bootstrap_scores_both_arms_on_identical_rows_and_nodes():
    """Both arms must use identical enzymes and labels.

    Feeding the same score matrix as both arms must give exactly zero
    difference in every draw, which can only hold if the rows and the surviving
    node set are shared.
    """
    from metrics import paired_group_bootstrap_macro_aupr

    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(10), 5)
    y = rng.integers(0, 2, size=(50, 4))
    scores = rng.random((50, 4))

    result = paired_group_bootstrap_macro_aupr(
        y, scores, scores, groups, range(4), n_boot=200, random_state=0
    )
    assert result["difference"] == pytest.approx(0.0)
    assert result["lower"] == pytest.approx(0.0)
    assert result["upper"] == pytest.approx(0.0)
    assert result["mean_difference_over_draws"] == pytest.approx(0.0)


def test_paired_bootstrap_drops_a_degenerate_node_from_both_arms():
    """The declared degeneracy rule, and the diagnostic that exposes it.

    A node whose positives all sit in one group vanishes from any draw that
    misses that group. It must be dropped from both arms rather than scored as
    zero, and its retention rate must be reported so the interval is not read
    as though the node were fully represented.
    """
    from metrics import paired_group_bootstrap_macro_aupr

    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(10), 5)
    y = np.zeros((50, 2), dtype=int)
    y[::3, 0] = 1  # spread across groups
    y[groups == 7, 1] = 1  # confined to one group
    score_a = rng.random((50, 2))
    score_b = rng.random((50, 2))

    result = paired_group_bootstrap_macro_aupr(
        y, score_a, score_b, groups, [0, 1], n_boot=300, random_state=0
    )
    assert result["n_nodes_observed"] == 2
    retention = result["node_retention"]
    assert retention["0"] > retention["1"]
    assert retention["1"] < 1.0
    assert 1.0 < result["mean_nodes_per_draw"] < 2.0


def test_paired_bootstrap_ignores_nodes_unevaluable_on_the_full_data():
    """A node no fold could score is absent from the estimand, not scored as zero."""
    from metrics import paired_group_bootstrap_macro_aupr

    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(8), 5)
    y = rng.integers(0, 2, size=(40, 3))
    y[:, 2] = 0  # no positives anywhere: unevaluable
    score_a = rng.random((40, 3))
    score_b = rng.random((40, 3))

    result = paired_group_bootstrap_macro_aupr(
        y, score_a, score_b, groups, [0, 1, 2], n_boot=100, random_state=0
    )
    assert result["n_nodes_requested"] == 3
    assert result["n_nodes_observed"] == 2
    assert 2 not in result["observed_columns"]


def test_charter_group_bootstrap_reports_absolute_micro_ranking_and_coverage():
    from metrics import group_bootstrap_metrics

    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(10), 5)
    y = rng.integers(0, 2, size=(50, 4))
    score_a = rng.random((50, 4))
    score_b = rng.random((50, 4))
    coverage_a = np.arange(50) % 3 != 0
    coverage_b = np.ones(50, dtype=bool)

    report = group_bootstrap_metrics(
        y,
        score_a,
        groups,
        range(4),
        Y_score_b=score_b,
        coverage_a=coverage_a,
        coverage_b=coverage_b,
        n_boot=80,
        random_state=0,
    )
    for metric in (
        "macro_aupr",
        "micro_aupr",
        "precision_at_1",
        "recall_at_1",
        "hit_rate_at_1",
        "coverage",
    ):
        assert metric in report["arm_a"]["intervals"]
        assert metric in report["arm_b"]["intervals"]
        assert metric in report["difference_a_minus_b"]
    assert report["arm_a"]["point"]["coverage"] == pytest.approx(33 / 50)
    assert report["arm_b"]["point"]["coverage"] == pytest.approx(1.0)


def test_group_bootstrap_seed_and_paired_draw_stream_are_auditable():
    """A fixed seed reproduces the stream; pairing is recorded separately."""
    from metrics import group_bootstrap_metrics, make_group_bootstrap_draws

    rng = np.random.default_rng(31)
    groups = np.repeat(np.arange(8), 4)
    y = np.tile(np.array([[0, 1], [1, 0], [1, 1], [0, 0]]), (8, 1))
    score_a = rng.random(y.shape)
    score_b = rng.random(y.shape)
    kwargs = dict(Y_score_b=score_b, n_boot=40, random_state=0)

    first = group_bootstrap_metrics(y, score_a, groups, range(2), **kwargs)
    second = group_bootstrap_metrics(y, score_a, groups, range(2), **kwargs)

    assert first == second
    provenance = first["bootstrap_provenance"]
    canonical = make_group_bootstrap_draws(
        groups, n_boot=40, random_state=0, paired=True
    )
    assert provenance["seed"] == 0
    assert provenance["rng"] == "numpy.random.Generator(PCG64)"
    assert len(provenance["draw_digest_sha256"]) == 64
    assert provenance["draws_shared_across_arms"] is True
    assert provenance["draws_shared_across_metrics"] is True
    assert provenance == canonical.provenance


def test_charter_group_bootstrap_can_report_hierarchical_prf_without_pooled_aupr():
    from metrics import group_bootstrap_metrics

    groups = np.repeat(np.arange(6), 4)
    names = ["pathway::p", "superclass::s", "class::c"]
    y = np.zeros((24, 3), dtype=int)
    y[:8] = 1
    scores = np.tile(np.array([0.8, 0.8, 0.8]), (24, 1))
    scores[8:] = 0.1
    report = group_bootstrap_metrics(
        y,
        scores,
        groups,
        range(3),
        node_names=names,
        include_resolution_metrics=False,
        include_hierarchical=True,
        n_boot=40,
    )
    assert "hierarchical_f1" in report["arm_a"]["intervals"]
    assert "macro_aupr" not in report["arm_a"]["point"]
    assert "micro_aupr" not in report["arm_a"]["point"]


def test_charter_group_bootstrap_parallel_matches_serial_exactly():
    from metrics import group_bootstrap_metrics

    rng = np.random.default_rng(17)
    groups = np.repeat(np.arange(8), 4)
    y = rng.integers(0, 2, size=(32, 3))
    score_a = rng.random((3, 32, 3))
    score_b = rng.random((3, 32, 3))
    coverage_a = rng.random((3, 32)) > 0.2
    coverage_b = rng.random((3, 32)) > 0.1
    kwargs = dict(
        Y_score_b=score_b,
        coverage_a=coverage_a,
        coverage_b=coverage_b,
        n_boot=24,
        random_state=11,
    )

    serial = group_bootstrap_metrics(
        y, score_a, groups, range(3), n_jobs=1, **kwargs
    )
    parallel = group_bootstrap_metrics(
        y, score_a, groups, range(3), n_jobs=2, **kwargs
    )

    assert parallel == serial


# -- charter 2026-08-08: rank metrics read the direct out-of-fold scores ----


def test_fold_local_platt_intercepts_can_invert_a_pooled_ranking():
    """The failure the amendment exists to prevent, reproduced in miniature.

    Two folds. Within each fold the raw score ranks its own rows correctly, and
    each fold's calibrator is increasing. The folds sit at different score
    scales, so pooling their calibrated outputs interleaves them and destroys
    the ranking the raw scores had. This is not a bug in Platt scaling; it is
    what fitting one intercept per LOUGO@70 fold does to a pooled comparison.
    """
    from metrics import node_metrics

    y = np.array([[0], [0], [1], [1], [0], [0], [1], [1]])
    # Rows 0-3 are fold A, rows 4-7 are fold B. Each fold ranks its own
    # positives above its own negatives, and the pooled raw ranking is perfect:
    # every negative (0.1-0.4) sits below every positive (0.5-0.8). The folds
    # occupy overlapping score ranges, which is what makes their fitted
    # intercepts differ.
    scores = np.array([[0.1], [0.2], [0.5], [0.6],
                       [0.3], [0.4], [0.7], [0.8]])
    folds = [
        (np.arange(4, 8), np.arange(0, 4)),
        (np.arange(0, 4), np.arange(4, 8)),
    ]
    raw_auroc = node_metrics(y[:, 0], scores[:, 0])["auroc"]
    assert raw_auroc == pytest.approx(1.0)

    result = calib.calibrate_cross_fitted(y, scores, ["node::x"], folds)
    pooled_auroc = node_metrics(y[:, 0], result.Y_calibrated[:, 0])["auroc"]
    assert pooled_auroc < raw_auroc, (
        "this test is only meaningful if cross-fitted calibration degrades the "
        "pooled ranking; if it no longer does, the amendment's premise changed"
    )

    # The deployment map is one map for all rows, so it cannot reorder.
    deployment = calib.deployment_calibration(
        y, scores, ["node::x"], result.calibrators
    )
    deployed = deployment.pop("Y_deployment")
    assert deployment["rank_preserving"]
    assert node_metrics(y[:, 0], deployed[:, 0])["auroc"] == pytest.approx(
        raw_auroc
    )


def test_deployment_calibration_flags_a_decreasing_map():
    """A node whose OOF scores are anti-correlated with truth is named."""
    y = np.array([[1], [1], [0], [0]])
    scores = np.array([[0.1], [0.2], [0.8], [0.9]])
    calibrators = {"node::x": calib.PlattCalibrator(node="node::x").fit(
        scores[:, 0], y[:, 0]
    )}
    report = calib.deployment_calibration(y, scores, ["node::x"], calibrators)
    assert report["decreasing_nodes"] == ["node::x"]
    assert not report["rank_preserving"]


def test_node_metrics_can_omit_threshold_dependent_fields():
    """Raw decision-function scores must not carry a 0.5-threshold MCC."""
    from metrics import node_metrics

    y = np.array([0, 0, 1, 1])
    scores = np.array([-2.0, -1.0, 1.0, 2.0])  # an SVM margin, not a probability
    with_threshold = node_metrics(y, scores)
    without = node_metrics(y, scores, threshold_metrics=False)
    assert "mcc" in with_threshold
    assert "mcc" not in without
    assert without["aupr"] == with_threshold["aupr"]
    assert without["auroc"] == with_threshold["auroc"]


def test_paired_bootstrap_defaults_to_the_direct_score_field(tmp_path):
    """`auto` must resolve to y_score even when y_report is present."""
    from paired_bootstrap import load_scores

    path = tmp_path / "predictions_acceptor.npz"
    np.savez_compressed(
        path,
        enzyme_ids=np.asarray(["a", "b"], dtype=object),
        node_names=np.asarray(["class::x"], dtype=object),
        y_true=np.array([[0], [1]]),
        y_score=np.array([[0.25], [0.75]]),
        y_report=np.array([[0.9], [0.1]]),
    )
    loaded = load_scores(path)
    assert loaded["score_field"] == "y_score"
    assert loaded["y_score"].ravel().tolist() == [0.25, 0.75]
    explicit = load_scores(path, score_field="y_report")
    assert explicit["score_field"] == "y_report"


# -- applicability-domain statistics -------------------------------------


def test_cliffs_delta_matches_the_pairwise_definition_with_ties():
    """The rank-sum shortcut must equal the O(n_a n_b) definition exactly.

    Ties are the case that separates them: a tied pair counts toward neither
    direction, so a searchsorted implementation that uses one side of the
    insertion point for both counts silently converts every tie into a win.
    """
    from applicability_stats import cliffs_delta

    a = np.array([0.1, 0.2, 0.2, 0.5, 0.9])
    b = np.array([0.2, 0.3, 0.5])
    greater = sum(1 for x in a for y in b if x > y)
    less = sum(1 for x in a for y in b if x < y)
    expected = (greater - less) / (len(a) * len(b))
    assert cliffs_delta(a, b) == pytest.approx(expected)
    assert cliffs_delta(a, a) == pytest.approx(0.0)
    assert cliffs_delta(np.array([2.0, 3.0]), np.array([0.0])) == pytest.approx(1.0)


def test_verdict_separates_equivalence_from_a_nonzero_but_trivial_gap():
    """A large p-value is not equivalence, and a small one is not a difference.

    The middle case is the one this evaluation actually lands in: an interval
    that clears zero while the effect stays inside the negligible band. Folding
    it into either neighbour would either overstate a gap a reader cannot see or
    hide a direction that is established.
    """
    from applicability_stats import NEGLIGIBLE, verdict

    assert verdict(0.02, [-0.05, 0.09]) == "equivalent"
    assert verdict(0.60, [0.50, 0.70]) == "different"
    assert verdict(0.09, [0.02, 0.16]) == "nonzero, negligible"
    assert verdict(0.10, [-0.30, 0.50]) == "inconclusive"
    # The band edge belongs to "different", so a point estimate exactly at the
    # margin is never reported as negligible.
    assert verdict(NEGLIGIBLE, [0.10, 0.20]) == "different"


def test_holm_adjustment_is_monotone_and_order_preserving():
    from applicability_stats import holm

    raw = [1e-9, 0.04, 0.03, 0.9]
    adjusted = holm(raw)
    assert adjusted[0] == pytest.approx(4e-9)
    # 0.03 is tested at m-1=3 and 0.04 at m-2=2, so the step-down would rank
    # them 0.09 and 0.08; the running maximum has to keep the larger raw p at
    # or above the smaller one.
    assert adjusted[1] >= adjusted[2] == pytest.approx(0.09)
    assert adjusted[3] == pytest.approx(0.9)
    assert all(0.0 <= p <= 1.0 for p in adjusted)


def test_worst_case_imputation_only_moves_a_population_further_away():
    """Unalignable pairs are more distant than any measured one, never nearer."""
    from applicability_stats import censored

    values = {"lougo": np.array([0.5, 0.6]), "deploy": np.array([0.4])}
    info = {"n_missing": {"lougo": 0, "deploy": 2}}
    out = censored(values, info)
    assert out["lougo"].tolist() == [0.5, 0.6]
    assert out["deploy"].tolist() == [0.4, 1.0, 1.0]
    assert np.median(out["deploy"]) >= np.median(values["deploy"])


def test_og_composition_crosses_alignability_rather_than_nesting_it(tmp_path):
    """Sharing an orthogroup and clearing an alignment are independent facts.

    A sequence can sit in an orthogroup with a characterized enzyme and still
    have no MMseqs2 hit at 80% coverage -- orthogroup membership comes from a
    tree over whole proteomes, coverage from the pair. Filtering one by the
    other would move those sequences into the wrong regime, which is the half of
    the deployment set a LOUGO@70 number describes directly.
    """
    import applicability_stats

    orthology = {
        "orthogroups": {
            "OG0": {"char_enz": ["c1"], "unchar_enz": ["u1", "u2"]},
            "OG1": {"char_enz": [], "unchar_enz": ["u3"]},
        },
        "og_map": {"u1": {"OG": "OG0"}, "u2": {"OG": "OG0"},
                   "u3": {"OG": "OG1"}},
    }
    pid = {"deploy": {"u1": 0.4, "u2": None, "u3": 0.3, "u4": None}}
    og_path = tmp_path / "orthology.json"
    pid_path = tmp_path / "pid.json"
    og_path.write_text(json.dumps(orthology))
    pid_path.write_text(json.dumps(pid))

    args = SimpleNamespace(orthology_db=og_path, pid_cache=pid_path)
    comp = applicability_stats.og_composition(args)

    assert comp["n_unchar"] == 4
    # u2 shares an orthogroup with c1 and is unalignable: it belongs to the
    # shares-an-OG bar, in its hatched segment, not to the other bar.
    assert comp["shares_og"] == {"alignable": 1, "unalignable": 1, "total": 2}
    # u4 was never placed in an orthogroup, so it has no characterized OG-mate.
    assert comp["no_char_og"] == {"alignable": 1, "unalignable": 1, "total": 2}
    assert comp["unplaced_in_any_orthogroup"] == 1
    assert comp["n_orthogroups_with_characterized"] == 1
    total = comp["shares_og"]["total"] + comp["no_char_og"]["total"]
    assert total == comp["n_unchar"]
