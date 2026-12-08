"""Check singleton kNN equivalence and strict completed-input gating."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/ml'))
sys.path.insert(0, str(ROOT / 'code/viz'))
from evaluation import _fit_fold
from models import build_model
from prepare_support_knn_loocv import predict_fold, sha
import plot_lougo_support_theilsen as plot


@pytest.mark.parametrize('metric', ['cosine', 'euclidean'])
def test_multioutput_singleton_knn_equals_canonical_binary_fits(metric):
    # Duplicate vectors exercise zero-distance weighting and tied neighbours;
    # the outlier exercises fold-local scaling when that row is held out.
    X = np.array([[1., 2., 3.], [1., 2., 3.], [3., 2., 1.], [2., 1., 3.],
                  [4., 3., 1.], [2., 3., 4.], [1., 4., 2.], [100., 1., 3.]])
    truth = np.array([[1, 0], [0, 1], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 0]])
    spec = build_model('knn')
    spec.pipeline.set_params(clf__n_neighbors=5, clf__metric=metric)
    population = np.arange(len(X))
    for test in population:
        actual = predict_fold(spec.pipeline, X, truth, test)
        expected = []
        for j in range(truth.shape[1]):
            scores, _, failure = _fit_fold(spec, X, truth[:, j], population[population != test],
                np.array([test]), population, inner_splits=5, tune=False, scoring='average_precision')
            assert failure is None
            expected.append(scores[0])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_missing_completion_manifest_keeps_entire_loocv_panel_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(plot, 'ROOT', tmp_path)
    monkeypatch.setattr(plot, 'CURRENT_LOOCV', tmp_path / 'current.json')
    monkeypatch.setattr(plot, 'KNN_LOOCV', tmp_path / 'knn.json')
    paths, sources, missing = plot.loocv_sources()
    assert paths is None and sources == set()
    assert set(missing) == {'current.json', 'knn.json'}


def completed_fixture(tmp_path, monkeypatch):
    work, knn = tmp_path / 'current', tmp_path / 'knn'
    work.mkdir()
    knn.mkdir()
    for name in ['lr_seed0', 'sequence', 'structure']:
        np.savez(work / f'{name}.npz', enzyme_ids=['a', 'b'])
    for name in ['cosine', 'euclidean']:
        np.savez(knn / f'{name}.npz', enzyme_ids=['a', 'b'])
    (work / 'folds.json').write_text(json.dumps({'folds': [
        {'train': [1], 'test': [0]}, {'train': [0], 'test': [1]}]}))
    current_path, knn_path = tmp_path / 'current.json', tmp_path / 'knn.json'
    current_path.write_text(json.dumps(dict(reference='ref', directory='current',
        output_sha256={str(p.relative_to(tmp_path)): sha(p) for p in work.glob('*.npz')})))
    knn_path.write_text(json.dumps(dict(signature=dict(reference='ref',
        source_sha256={'current.json': sha(current_path)}), directory='knn',
        output_sha256={str(p.relative_to(tmp_path)): sha(p) for p in knn.glob('*.npz')})))
    monkeypatch.setattr(plot, 'ROOT', tmp_path)
    monkeypatch.setattr(plot, 'CURRENT_LOOCV', current_path)
    monkeypatch.setattr(plot, 'KNN_LOOCV', knn_path)
    monkeypatch.setattr(plot, 'RUN_ARMS', [(plot.LR, 'esmc', 'ref')])
    return work


def test_completed_input_gate_rejects_changed_predictions(tmp_path, monkeypatch):
    work = completed_fixture(tmp_path, monkeypatch)
    paths, sources, missing = plot.loocv_sources()
    assert len(paths) == 5 and not missing
    (work / 'sequence.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='archive changed'):
        plot.loocv_sources()


def test_completed_input_gate_rejects_training_leakage(tmp_path, monkeypatch):
    work = completed_fixture(tmp_path, monkeypatch)
    (work / 'folds.json').write_text(json.dumps({'folds': [
        {'train': [0, 1], 'test': [0]}, {'train': [0], 'test': [1]}]}))
    with pytest.raises(ValueError, match='singleton training/test'):
        plot.loocv_sources()


@pytest.mark.study_inputs
def test_completed_figure_has_two_panels_on_letter_page(tmp_path, monkeypatch):
    def collect(evaluation='LOUGO@70', loocv_paths=None, *, sequence_nn_dir):
        rows = [dict(evaluation=evaluation, endpoint=endpoint, label=f'{endpoint}::{i}',
                     mode=method, class_size=2 ** (i + 1), prevalence=.1 * (i + 1),
                     aupr=.15 + .15 * i)
                for method in [plot.LR, *plot.BASELINES]
                for i, endpoint in enumerate(['superclass', 'superclass', 'donor', 'donor'])]
        return pd.DataFrame(rows), pd.DataFrame([dict(evaluation=evaluation, macro_aupr=.375)]), set()
    captured = {}

    def save(fig, path, metadata, caption, sources):
        plot.MS.normalize(fig)
        plot.MS.validate(fig)
        assert tuple(fig.get_size_inches()) == (8.5, 11)
        assert len(fig.axes) == 2 and all(ax.lines for ax in fig.axes)
        assert all(ax.get_title() == '' and len(ax.texts) == 1 for ax in fig.axes)
        from matplotlib.collections import PolyCollection
        for ax in fig.axes:
            assert ax.texts[0].get_text().count('slope =') == 5
            assert ax.texts[0].get_text().count('ρ =') == 5
            assert 'p=' not in ax.texts[0].get_text()
            assert sum(isinstance(c, PolyCollection) for c in ax.collections) == 5
        assert {t.get_text() for t in fig.texts if (t.get_gid() or '').startswith('panel-')} == {'A', 'B'}
        assert metadata['status'] == 'complete' and 'pending completed' not in caption
        assert metadata['sequence_nn_pid_params']['coverage'] == 0
        assert 'without a minimum alignment coverage requirement' in caption
        fig.savefig(tmp_path / 'complete.pdf')
        plot.plt.close(fig)
        captured['saved'] = True

    monkeypatch.setattr(plot, 'collect_points', collect)
    monkeypatch.setattr(plot, 'manuscript_sequence_nn_parameters',
                        lambda directory, groups_file: {'coverage': 0})
    monkeypatch.setattr(plot, 'loocv_sources', lambda: ({'test': 'complete'}, set(), []))
    monkeypatch.setattr(plot.MS, 'save', save)
    monkeypatch.setattr(sys, 'argv', ['plot', '--output-prefix', str(tmp_path / 'figure'),
                                    '--require-loocv', '--n-bootstrap', '32'])
    plot.main()
    assert captured['saved']
    assert set(pd.read_csv(tmp_path / 'figure_points.tsv', sep='\t').evaluation) == {'LOUGO@70', 'LOOCV'}
