#!/usr/bin/env python3
"""Prepare the two fixed kNN LOOCV arms for the support supplementary figure.

Run after the current-label Figure 5 prediction manifest is complete:
conda run -n fz python code/ml/prepare_support_knn_loocv.py

Multioutput kNN shares neighbours across heads, exactly as independent binary
fits do. Scaling and neighbour selection are refitted within each singleton
fold using the canonical model pipeline and fixed LOUGO hyperparameters.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone

from features import feature_set_from_config
from models import build_model
from provenance import config_hash, library_versions
from run import load_config
from summary_figure_stats import REFERENCE

ROOT = Path(__file__).resolve().parents[2]
CURRENT = ROOT / 'data/ml/eval/figure5_current_endpoints/manifest.json'
OUT = ROOT / 'data/ml/eval/support_knn_loocv'
CONFIGS = {
    'cosine': ROOT / 'code/ml/configs/knn_esmc600m_loogo.yaml',
    'euclidean': ROOT / 'code/ml/configs/knn_euclidean_esmc600m_loogo.yaml',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_fold(pipeline, X, truth, test):
    train = np.arange(len(X)) != test
    if not np.all((truth[train].sum(axis=0) > 0) &
                  (truth[train].sum(axis=0) < train.sum())):
        raise ValueError('LOOCV training fold lost a label class')
    fitted = clone(pipeline).fit(X[train], truth[train])
    probabilities = fitted.predict_proba(X[test:test + 1])
    return np.asarray([p[0, list(classes).index(1)]
                       for p, classes in zip(probabilities, fitted['clf'].classes_)])


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads(CURRENT.read_text())
    if manifest['reference'] != REFERENCE:
        raise ValueError('LOOCV manifest uses a different LOUGO reference')
    work = ROOT / manifest['directory']
    source = work / 'lr_seed0.npz'
    if sha(source) != manifest['output_sha256'][str(source.relative_to(ROOT))]:
        raise ValueError('Completed LR prediction archive changed')
    with np.load(source, allow_pickle=True) as saved:
        ids, names = saved['enzyme_ids'].astype(str), saved['node_names'].astype(str)
        truth = saved['y_true'].astype(int)
    configs = {key: load_config(path) for key, path in CONFIGS.items()}
    features = configs['cosine']['features']
    if configs['euclidean']['features'] != features:
        raise ValueError('kNN representations differ')
    sources = {CURRENT, source, Path(__file__), ROOT / 'code/ml/models.py',
               ROOT / 'code/ml/features.py', ROOT / features['cache'], *CONFIGS.values()}
    signature = dict(source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(sources)},
                     libraries=library_versions(), reference=REFERENCE,
                     evaluation='LOOCV', model_configs=configs)
    directory = OUT / config_hash(signature)
    directory.mkdir(exist_ok=True)
    paths = {key: directory / f'{key}.npz' for key in CONFIGS}
    complete = OUT / 'manifest.json'
    if complete.exists():
        old = json.loads(complete.read_text())
        if old.get('signature') == signature and all(
                p.exists() and sha(p) == old['output_sha256'].get(str(p.relative_to(ROOT)))
                for p in paths.values()):
            return complete
    X = feature_set_from_config(features, list(ids)).X
    for key, config in configs.items():
        pipeline = build_model('knn').pipeline
        pipeline.set_params(**config['model']['params'])
        # Selecting the fixed layer once is equivalent to the pipeline selector;
        # the scaler still sees training rows only, separately in every fold.
        selected = pipeline['layer'].fit_transform(X)
        scores = np.vstack([predict_fold(pipeline, selected, truth, i) for i in range(len(ids))])
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError(f'Invalid {key} LOOCV scores')
        np.savez_compressed(paths[key], enzyme_ids=ids, node_names=names, y_true=truth,
                            y_score=scores, groups=np.arange(len(ids)))
        print(f'Prepared {key} kNN: {len(ids)} singleton folds, {len(names)} heads', flush=True)
    payload = dict(signature=signature, directory=str(directory.relative_to(ROOT)),
                   output_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths.values()})
    temporary = complete.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(complete)
    return complete


if __name__ == '__main__':
    print(prepare())
