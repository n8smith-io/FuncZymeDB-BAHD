#!/usr/bin/env python3
"""Current-label Figure 5 endpoint LOOCV predictions, checkpointed by fold block.

Uses the canonical model factory and outer-fold fitter with pinned LOUGO
hyperparameters. Only current donor/superclass heads are fitted; these artifacts
are scoped to Figure 5 and are not complete model-selection evaluations.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  conda run -n fz python code/ml/prepare_figure5_endpoints.py --jobs 40
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from joblib import Parallel, delayed

from evaluation import _fit_fold
from features import feature_set_from_config
from models import build_model
from provenance import config_hash, library_versions
from run import load_config
from summary_figure_stats import REFERENCE, TRANSFER, PRIMARY_SEEDED_ARMS
from transfer_baseline import nearest_positive_scores

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/ml/eval/figure5_current_endpoints'
MODEL_CONFIGS = {
    'lr': ROOT / 'code/ml/configs/logistic_esmc600m_loogo_final.yaml',
    'rf': ROOT / 'code/ml/configs/random_forest_esmc600m_loogo.yaml',
    'mlp': ROOT / 'code/ml/configs/neural/panel/mlp_d1_w256_relu_esmc600m_loogo.yaml',
}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_block(spec, X, truth, column, tests, output):
    """Use exactly the project outer-fold fit, including within-fold scaling."""
    population = np.arange(len(X))
    values = []
    for test in tests:
        score, _, failure = _fit_fold(spec, X, truth[:, column], population[population != test],
                                     np.array([test]), population, inner_splits=5,
                                     tune=False, scoring='average_precision')
        if failure or score is None:
            raise RuntimeError(f'node={column}, test={test}: {failure}')
        values.append(float(score[0]))
    np.savez_compressed(output, tests=tests, scores=values)
    return str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=40)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    reference = ROOT / 'data/ml/results' / REFERENCE
    config = json.loads((reference / 'manifest.json').read_text())['config']
    if file_sha(ROOT / config['data']['db']) != config['data']['db_sha256']:
        raise ValueError('Current database differs from reference')
    truths, names, sources = [], [], [reference / 'manifest.json', reference / 'groups.tsv']
    ids = None
    for task, prefix in [('donor', 'donor::'), ('acceptor', 'superclass::')]:
        path = reference / f'predictions_{task}.npz'
        with np.load(path, allow_pickle=True) as saved:
            task_ids = saved['enzyme_ids'].astype(str)
            if ids is not None and not np.array_equal(ids, task_ids):
                raise ValueError('Reference tasks use different enzyme order')
            ids = task_ids
            cols = [j for j, n in enumerate(saved['node_names'].astype(str)) if n.startswith(prefix)]
            truths.append(saved['y_true'][:, cols].astype(int))
            names.extend(saved['node_names'].astype(str)[cols])
        sources.append(path)
    truth = np.column_stack(truths)
    X = np.ascontiguousarray(feature_set_from_config(config['features'], list(ids)).X[:, 35, :])
    for path in [ROOT / config['features']['cache'], ROOT / config['data']['db'],
                 Path(__file__), ROOT / 'code/ml/evaluation.py', ROOT / 'code/ml/models.py']:
        sources.append(path)
    model_configs = {key: load_config(path) for key, path in MODEL_CONFIGS.items()}
    # Use the reference LR config verbatim even if a source config is later edited.
    model_configs['lr'] = config
    sources.extend(MODEL_CONFIGS.values())
    signature = {str(p.relative_to(ROOT)): file_sha(p) for p in sources}
    signature.update(libraries=library_versions(), heads=names, seeds={'lr': [0], 'rf': list(range(10)), 'mlp': list(range(10))},
                     scope='current-reference donor and superclass only', grouping='singleton',
                     model_configs=model_configs)
    key = config_hash(signature)
    work = OUT / key
    work.mkdir(exist_ok=True)
    (work / 'design.json').write_text(json.dumps(signature, indent=2) + '\n')
    folds = [{'train': [j for j in range(len(ids)) if j != i], 'test': [i]} for i in range(len(ids))]
    (work / 'folds.json').write_text(json.dumps({'folds': folds, 'n_folds': len(ids), 'grouping': 'singleton'}) + '\n')
    baseline_paths = []
    sequence_dir = TRANSFER['acceptor']['mmseqs'].parent
    for task in ('donor', 'acceptor'):
        source = sequence_dir / f'mmseqs2_transfer_predictions_{task}_regime1_leave_one_enzyme_out.npz'
        with np.load(source, allow_pickle=True) as saved:
            rows = [list(saved['enzyme_ids'].astype(str)).index(e) for e in ids]
            cols = [j for j, name in enumerate(names) if name.startswith('donor::' if task == 'donor' else 'superclass::')]
            src_cols = [list(saved['node_names'].astype(str)).index(names[j]) for j in cols]
            if not np.array_equal(truth[:, cols], saved['y_true'][np.ix_(rows, src_cols)]):
                raise ValueError('Sequence LOOCV truth mismatch')
            baseline_paths.append((source, cols, saved['y_score'][np.ix_(rows, src_cols)]))
    sequence_scores = np.empty_like(truth, dtype=float)
    for source, cols, values in baseline_paths:
        sequence_scores[:, cols] = values
    np.savez_compressed(work / 'sequence.npz', enzyme_ids=ids, node_names=names, y_true=truth,
                        y_score=sequence_scores, groups=np.arange(len(ids)))
    matrix_path = ROOT / 'data/structure/characterized_foldseek.npz'
    with np.load(matrix_path, allow_pickle=True) as saved:
        order = [list(saved['enzyme_ids'].astype(str)).index(e) for e in ids]
        matrix = saved['lddt'][np.ix_(order, order)]
    structure_scores = nearest_positive_scores(matrix, ~np.eye(len(ids), dtype=bool), truth)
    np.savez_compressed(work / 'structure.npz', enzyme_ids=ids, node_names=names, y_true=truth,
                        y_score=structure_scores, groups=np.arange(len(ids)))
    units, arms = [], []
    for model, seeds in [('lr', [0]), ('rf', range(10)), ('mlp', range(10))]:
        base = model_configs[model]
        for seed in seeds:
            spec = build_model(base['model']['family'], random_state=seed)
            spec.pipeline.set_params(**base['model']['params'])
            spec.param_grid = []
            arm = f'{model}_seed{seed}'
            arms.append(arm)
            for column in range(len(names)):
                for start in range(0, len(ids), 16):
                    path = work / f'{arm}_node{column}_fold{start}.npz'
                    if not path.exists():
                        units.append((spec, column, np.arange(start, min(start + 16, len(ids))), path))
    print(f'{key}: {len(ids)} enzymes, {len(names)} heads, {len(units)} pending fold blocks; {args.jobs} workers', flush=True)
    start_time = time.monotonic()
    generator = Parallel(n_jobs=args.jobs, return_as='generator_unordered', prefer='processes',
                         batch_size=1, pre_dispatch=2 * args.jobs)(
        delayed(fit_block)(spec, X, truth, column, tests, path)
        for spec, column, tests, path in units)
    for count, path in enumerate(generator, 1):
        if count % 50 == 0 or count == len(units):
            print(f'{count}/{len(units)} blocks; {(time.monotonic()-start_time)/60:.1f} min; {Path(path).name}', flush=True)
    for arm in arms:
        scores = np.full_like(truth, np.nan, dtype=float)
        for column in range(len(names)):
            for start in range(0, len(ids), 16):
                with np.load(work / f'{arm}_node{column}_fold{start}.npz') as saved:
                    scores[saved['tests'], column] = saved['scores']
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError(f'Incomplete/invalid scores: {arm}')
        np.savez_compressed(work / f'{arm}.npz', enzyme_ids=ids, node_names=names,
                            y_true=truth, y_score=scores, groups=np.arange(len(ids)))
    manifest = dict(design_hash=key, reference=REFERENCE, directory=str(work.relative_to(ROOT)),
                    arms=arms, n_enzymes=len(ids), node_names=names,
                    source_sha256={**signature, **{str(p.relative_to(ROOT)): file_sha(p)
                                   for p in [matrix_path, *[v[0] for v in baseline_paths]]}},
                    output_sha256={str(p.relative_to(ROOT)): file_sha(p)
                                   for p in [work / f'{arm}.npz' for arm in [*arms, 'sequence', 'structure']]},
                    conditioning='Direct held-out predict_proba; pinned hyperparameters; scaler fitted separately within every fold; no homology exclusions')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Complete: ' + str(OUT / 'manifest.json'), flush=True)


if __name__ == '__main__':
    main()
