"""Scientific invariants for the current-label Figure 5 paired endpoints."""
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/ml'))
from figure5_endpoint_stats import align, score_seed
import manuscript_bootstrap
from metrics import make_group_bootstrap_draws


def test_micro_seed_estimand_averages_metrics_on_identical_group_draws():
    truth = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [0, 0]])
    scores = np.array([[.9, .1], [.8, .7], [.6, .2], [.4, .5], [.3, .8], [.2, .1]])
    seeds = [scores, 1 - scores]
    groups = np.array(['a', 'a', 'b', 'c', 'c', 'd'])
    bootstrap = make_group_bootstrap_draws(groups, n_boot=2000, random_state=0, paired=True)
    weights = np.vstack([np.ones(len(groups)), bootstrap.weights[:, bootstrap.group_index]])
    values = np.mean([score_seed(truth, s, weights, 'micro_aupr')[0] for s in seeds], axis=0)
    for index in (0, 1, 7, 37, 2000):
        rows = np.repeat(np.arange(len(groups)), weights[index].astype(int))
        expected = np.mean([average_precision_score(truth[rows].ravel(), s[rows].ravel()) for s in seeds])
        assert values[index] == pytest.approx(expected, abs=1e-12)
    pooled_scores = average_precision_score(truth.ravel(), np.mean(seeds, axis=0).ravel())
    assert abs(values[0] - pooled_scores) > .01


def test_alignment_joins_ids_and_heads_and_rejects_different_current_truth(tmp_path):
    truth = np.array([[1, 0], [0, 1], [1, 1]])
    scores = np.array([[.9, .1], [.2, .8], [.7, .6]])
    ids, names = ['a', 'b', 'c'], ['superclass::A', 'superclass::B']
    path = tmp_path / 'predictions.npz'
    np.savez(path, enzyme_ids=['c', 'a', 'b'], node_names=names[::-1],
             y_true=truth[[2, 0, 1]][:, ::-1], y_score=scores[[2, 0, 1]][:, ::-1])
    np.testing.assert_array_equal(align(path, ids, names, truth), scores)
    changed = truth.copy()
    changed[0, 1] = 1
    with pytest.raises(ValueError, match='Current truth mismatch'):
        align(path, ids, names, changed)


def test_manuscript_bootstrap_uses_the_same_persisted_draws_in_any_row_order(tmp_path, monkeypatch):
    reference = tmp_path / 'benchmark'
    reference.mkdir()
    (reference / 'groups.tsv').write_text('enzyme_id\tgroup\na\tx\nb\ty\nc\tx\nd\tz\n')
    path = tmp_path / 'draws.npz'
    monkeypatch.setattr(manuscript_bootstrap, 'RES', tmp_path)
    monkeypatch.setattr(manuscript_bootstrap, 'REFERENCE', reference.name)
    monkeypatch.setattr(manuscript_bootstrap, 'N_BOOT', 24)
    monkeypatch.setattr(manuscript_bootstrap, 'draw_path', lambda: path)

    original = manuscript_bootstrap.manuscript_draws(['a', 'b', 'c', 'd'])
    canonical = make_group_bootstrap_draws(['x', 'y', 'x', 'z'], n_boot=24, random_state=0, paired=True)
    assert original.provenance == canonical.provenance
    np.testing.assert_array_equal(original.sampled_group_indices, canonical.sampled_group_indices)

    def unexpected_resampling(*args, **kwargs):
        pytest.fail('Existing draws must be loaded from disk')

    monkeypatch.setattr(manuscript_bootstrap, 'make_group_bootstrap_draws', unexpected_resampling)
    permuted = manuscript_bootstrap.manuscript_draws(['c', 'a', 'd', 'b'])
    np.testing.assert_array_equal(permuted.sampled_group_indices, original.sampled_group_indices)
    np.testing.assert_array_equal(permuted.weights[:, permuted.group_index],
                                  original.weights[:, original.group_index[[2, 0, 3, 1]]])
