"""Scientific checks for source-derived representation separation statistics."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/viz'))
from plot_supplementary_representation_fdr import (
    align_cache, calculate, endpoint_labels, one_vs_rest_fdr, summarize_labels,
)
from data import LabelSpace
from features import EmbeddingCache


def example_dataset():
    return SimpleNamespace(
        donor=LabelSpace(['donor::aromatic', 'donor::aliphatic'],
                         np.array([[1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1], [0, 0]]),
                         ['donor', 'donor']),
        acceptor=LabelSpace(['superclass::a', 'superclass::b', 'class::c'],
                            np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1],
                                      [0, 1, 1], [0, 1, 1], [0, 0, 0]]),
                            ['superclass', 'superclass', 'class']),
        orthogroups=['g1', 'g1', 'g2', 'g2', 'g3', 'g3', 'NA'],
    )


def test_fdr_uses_sample_variance_and_full_pca_is_equivalent():
    X = np.array([[0, 0], [2, 0], [4, 2], [6, 2]])
    positive = np.array([True, True, False, False])
    # Squared centroid distance 20 / summed sample variances 4.
    assert one_vs_rest_fdr(X, positive) == 5
    rng = np.random.default_rng(0)
    rank_deficient = rng.normal(size=(9, 14))
    rank_deficient[:, -1] = rank_deficient[:, 0] * 2
    standardized = StandardScaler().fit_transform(rank_deficient)
    positive = np.arange(9) < 4
    full_pca = PCA(n_components=min(standardized.shape), svd_solver='full').fit_transform(standardized)
    np.testing.assert_allclose(one_vs_rest_fdr(standardized, positive),
                               one_vs_rest_fdr(full_pca, positive), rtol=1e-12)


def test_multilabel_columns_overlap_and_singletons_are_excluded():
    X = np.arange(12).reshape(6, 2)
    Y = np.array([[1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0]])
    mean, rows = summarize_labels(X, Y, ['a', 'b', 'singleton'], 'superclass')
    assert [r['included'] for r in rows] == [True, True, False]
    assert [r['n_positive'] for r in rows] == [4, 4, 1]
    np.testing.assert_allclose(mean, np.mean([one_vs_rest_fdr(X, Y[:, i]) for i in (0, 1)]))
    assert np.isnan(rows[2]['fdr'])


def test_endpoint_labels_preserve_multilabel_and_exclude_missing_annotations():
    labels = endpoint_labels(example_dataset(), example_dataset().orthogroups)
    for mask, _, _ in labels.values():
        assert mask.tolist() == [True] * 6 + [False]
    assert labels['donor'][1].sum(axis=1).tolist() == [1] * 6 + [0]
    assert labels['superclass'][1].sum(axis=1).tolist() == [1, 1, 2, 2, 1, 1, 0]
    assert labels['orthogroup'][2] == ['g1', 'g2', 'g3']


def test_cache_alignment_selects_layer_and_rejects_missing_or_duplicate_ids():
    array = np.arange(24).reshape(3, 2, 4)
    cache = EmbeddingCache('test', ['c', 'a', 'b'], array)
    np.testing.assert_array_equal(align_cache(cache, ['a', 'b', 'c'], 1), array[[1, 2, 0], 1])
    with pytest.raises(KeyError):
        align_cache(cache, ['absent'], 1)
    with pytest.raises(ValueError, match='Layer must be declared'):
        align_cache(cache, ['a'])
    with pytest.raises(ValueError, match='Duplicate enzyme IDs'):
        align_cache(EmbeddingCache('test', ['a', 'a', 'b'], array), ['a', 'b'], 1)


def test_calculation_recomputes_raw_and_normalized_values_from_features():
    dataset = example_dataset()
    X = np.random.default_rng(42).normal(size=(7, 9)) * np.arange(1, 10)
    summary, details, labels = calculate(dataset, {'esm3_e_fl': X}, dataset.orthogroups)
    assert len(summary) == 6
    for scaling in ['raw', 'normalized']:
        transformed = StandardScaler().fit_transform(normalize(X) if scaling == 'normalized' else X)
        for endpoint, (mask, Y, names) in labels.items():
            independent = [one_vs_rest_fdr(transformed[mask], Y[mask, i]) for i in range(len(names))]
            row = summary[(summary.normalization == scaling) & (summary.endpoint == endpoint)].iloc[0]
            np.testing.assert_allclose(row.mean_fdr, np.nanmean(independent), rtol=1e-12)
    changed = X.copy()
    changed[:2] += 10
    revised, _, _ = calculate(dataset, {'esm3_e_fl': changed}, dataset.orthogroups)
    assert not np.allclose(summary.mean_fdr, revised.mean_fdr)
    assert set(details.endpoint) == {'donor', 'superclass', 'orthogroup'}
