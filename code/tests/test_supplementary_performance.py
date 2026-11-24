"""Verify the supplement's weighted calculations against canonical row draws."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/viz'))
from plot_supplementary_performance import (
    extra_draws, interval, macro_draws, micro_draws, summarize_contrast,
)
from metrics import group_bootstrap_metrics, make_group_bootstrap_draws


def test_group_counts_match_unit_weight_replicated_rows():
    # Group A contains enzymes 0 and 1, B contains 2, and C contains 3.
    # The first draw selects A twice and B once. The second selects only C.
    truth = np.array([[1, 0], [0, 0], [1, 0], [0, 1]])
    scores = np.array([[.4, .5], [.8, .3], [.4, .2], [.1, .8]])
    weights = np.array([[2, 2, 1, 0], [0, 0, 0, 3]])
    rows = [0, 1, 0, 1, 2]
    macro, retained = macro_draws(truth, scores, weights)
    micro = micro_draws(truth, scores, weights)
    np.testing.assert_array_equal(retained, [[True, False], [False, False]])
    assert macro[0] == pytest.approx(average_precision_score(truth[rows, 0], scores[rows, 0]))
    assert np.isnan(macro[1])
    for actual, sampled in zip(micro, [rows, [3, 3, 3]]):
        assert actual == pytest.approx(average_precision_score(
            truth[sampled].ravel(), scores[sampled].ravel()))


@pytest.mark.parametrize('seeded', [False, True])
def test_exact_weighted_bootstrap_with_ties_and_node_degeneracy(seeded):
    truth = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0],
                      [0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 0]])
    a = np.array([[.5, .2, 0, .1], [.5, .4, 0, .1], [.9, .4, .6, .1],
                  [.1, .2, .6, .1], [.1, .8, .6, .1], [.5, .4, .2, .1]])
    scores = np.stack([a, 1-a]) if seeded else a[None]
    groups = np.array(['a', 'a', 'b', 'c', 'c', 'd'])
    bootstrap = make_group_bootstrap_draws(groups, n_boot=24, random_state=0, paired=True)
    weights = np.vstack([np.ones(len(groups)), bootstrap.weights[:, bootstrap.group_index]])
    per_seed = [macro_draws(truth, s, weights)[0] for s in scores]
    macro = np.mean(per_seed, axis=0)
    extras = [extra_draws(truth, s, weights) for s in scores]
    baseline = 1-a
    b, _ = macro_draws(truth, baseline, weights)
    report = group_bootstrap_metrics(truth, scores, groups, range(4),
                                    Y_score_b=baseline, n_boot=24, random_state=0)
    for actual, expected in ((interval(macro[0], macro[1:]), report['arm_a']['intervals']['macro_aupr']),
                             (interval(macro[0]-b[0], macro[1:]-b[1:]),
                              report['difference_a_minus_b']['macro_aupr'])):
        for key in ('point', 'lower', 'upper'):
            assert actual[key] == pytest.approx(expected[key], abs=1e-12)
    for metric in ('micro_aupr', 'precision_at_1', 'precision_at_3', 'recall_at_3', 'hit_rate_at_3'):
        values = np.mean([e[metric] for e in extras], axis=0)
        actual = interval(values[0], values[1:])
        expected = report['arm_a']['intervals'][metric]
        for key in ('point', 'lower', 'upper'):
            assert actual[key] == pytest.approx(expected[key], abs=1e-12)
    # The last node has no positive labels; it is never part of macro AUPR.
    _, retained = macro_draws(truth, a, weights)
    assert not retained[:, -1].any()
    assert (retained[1:].sum(axis=1) < retained[0].sum()).any()


def test_requested_micro_contrast_matches_canonical_paired_interval():
    truth = np.array([[1, 0], [0, 1], [1, 1], [0, 1], [1, 0], [0, 1]])
    lr = np.array([[.8, .1], [.2, .8], [.7, .6], [.3, .8], [.5, .5], [.6, .4]])
    knn = np.array([[.5, .5], [.5, .5], [.8, .8], [.2, .8], [.2, .8], [.1, .9]])
    groups = np.array(['a', 'a', 'b', 'c', 'c', 'd'])
    bootstrap = make_group_bootstrap_draws(groups, n_boot=24, random_state=0, paired=True)
    weights = np.vstack([np.ones(len(groups)), bootstrap.weights[:, bootstrap.group_index]])
    a = extra_draws(truth, lr, weights)['micro_aupr']
    b = extra_draws(truth, knn, weights)['micro_aupr']
    summary, draws = summarize_contrast('donor', 'micro_aupr', 'LR', 'kNN', a, b,
                                        np.full(24, 2), 4, 6, 2, 'test-digest')
    canonical = group_bootstrap_metrics(truth, lr, groups, range(2),
                                        Y_score_b=knn, n_boot=24, random_state=0)
    expected = canonical['difference_a_minus_b']['micro_aupr']
    assert [summary['difference'], summary['ci_lower'], summary['ci_upper']] == \
        pytest.approx([expected['point'], expected['lower'], expected['upper']], abs=1e-12)
    assert summary['ci_excludes_zero'] == (expected['lower'] > 0 or expected['upper'] < 0)
    np.testing.assert_allclose(draws.difference, a[1:] - b[1:])
    assert (draws.metric == 'micro_aupr').all()
    assert (draws.evaluated_nodes == 2).all()


def test_label_support_quartiles_match_canonical_bootstrap_and_preserve_ties():
    from plot_supplementary_performance import label_support_quartiles, LR, KNN_OPTIONS, BASELINES
    assert set(KNN_OPTIONS) <= set(BASELINES)
    truth = np.column_stack([np.arange(8) < p for p in (1, 2, 3, 4, 5, 6) for _ in range(2)]).astype(int)
    names = [f'superclass::{i}' for i in range(12)]
    score = np.random.default_rng(8).random(truth.shape)
    groups = np.array(['a', 'a', 'b', 'c', 'c', 'd', 'e', 'f'])
    bootstrap = make_group_bootstrap_draws(groups, n_boot=24, random_state=0, paired=True)
    weights = np.vstack([np.ones(8), bootstrap.weights[:, bootstrap.group_index]])
    scores = {LR: score, KNN_OPTIONS[0]: 1-score}
    rows, nodes, raw = label_support_quartiles(truth, scores, weights, names)
    assert len(rows) == 8 and len(nodes) == 12 and len(raw) == 8
    assert {row['quartile'] for row in rows} == {'Q1', 'Q2', 'Q3', 'Q4'}
    assert len({n['node'] for n in nodes}) == 12
    for row in rows:
        columns = [names.index(n['node']) for n in nodes if n['quartile'] == row['quartile']]
        assert row['n_nodes'] == len(columns)
        for count in {n['positive_enzymes'] for n in nodes}:
            assert len({n['quartile'] for n in nodes if n['positive_enzymes'] == count}) == 1
        canonical = group_bootstrap_metrics(truth, scores[row['method']], groups, columns, n_boot=24)
        expected = canonical['arm_a']['intervals']['macro_aupr']
        assert [row['point'], row['lower'], row['upper']] == pytest.approx(
            [expected['point'], expected['lower'], expected['upper']], abs=1e-12)


def test_micro_tests_only_models_against_baselines_and_lr_labels_keep_parameters():
    from itertools import combinations
    import pandas as pd
    from plot_supplementary_performance import (
        SHORT, BASELINES, LR, eligible_micro_pair, presentation_table,
    )
    pairs = [(a, b) for a, b in combinations(SHORT, 2) if eligible_micro_pair(a, b, BASELINES)]
    models = set(SHORT) - set(BASELINES)
    assert len(pairs) == 32
    assert all((a in BASELINES) != (b in BASELINES) for a, b in pairs)
    assert set(pairs) == {(model, baseline) for model in models for baseline in BASELINES}
    for model in models:
        for baseline in BASELINES:
            assert eligible_micro_pair(baseline, model, BASELINES)
    assert not any(eligible_micro_pair(label, label, BASELINES) for label in SHORT)
    assert all('layer 35' in label for key, label in SHORT.items() if key.startswith('ESMC-600M '))
    assert SHORT['ESMC-6B logistic (L79)'] == 'ESMC-6B layer 79 LR (C=0.1)'
    for key, label in SHORT.items():
        if ' LR' in label:
            assert 'C=0.1' in label
    original = pd.DataFrame({'method': ['ESMC-6B logistic (L79)'], 'baseline': [LR]})
    display = presentation_table(original)
    assert display.method.iloc[0] == SHORT['ESMC-6B logistic (L79)']
    assert display.baseline.iloc[0] == SHORT[LR]
    assert display.method_id.iloc[0] == original.method.iloc[0]
    assert display.baseline_id.iloc[0] == original.baseline.iloc[0]
