#!/usr/bin/env python3
"""Summarize guarded and unguarded endpoint evaluations for Figure 6.

Align the fixed prediction archives by enzyme and label, check the recorded
truth and score completeness, then calculate AP estimates and paired
intervals. All methods and regimes use the same persisted group-bootstrap
draws. The historical output directory name also serves Figures 5 and S7.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/viz'))
from plot_supplementary_performance import BASELINES, RES, RUN_ARMS, macro_draws, micro_draws, interval
from prepare_support_knn_loocv import OUT as KNN_OUT
from manuscript_bootstrap import N_BOOT, draw_path, manuscript_draws
from metrics import score_matrix_metric_suite
from paired_bootstrap import load_groups
from summary_figure_stats import (
    MANUSCRIPT_SEQUENCE_NN_DIR, REFERENCE, TRANSFER,
    manuscript_sequence_nn_parameters, manuscript_sequence_nn_scores,
)

OUT = ROOT / 'data/ml/eval/figure5_current_endpoints'
METHOD_KEYS = ['lr', 'sequence', 'structure', 'cosine', 'euclidean']
METHOD_LABELS = ['ESMC-600M logistic regression', 'MMseqs2 NN', 'Foldseek NN',
                 'ESMC-600M cosine kNN', 'ESMC-600M Euclidean kNN']
REGIMES = ['LOUGO@70', 'LOOCV (no homology guard)']


def score_seed(truth, scores, weights, metric):
    """Calculate weighted AP draws and check selected draws against the canonical metric suite."""
    if metric == 'macro_aupr':
        values, _ = macro_draws(truth, scores, weights)
    else:
        values = micro_draws(truth, scores, weights)
    error = 0.
    for index in [0, 1, 7, 37, len(weights) - 1]:
        rows = np.repeat(np.arange(len(truth)), weights[index].astype(int))
        canonical = score_matrix_metric_suite(truth, scores, range(truth.shape[1]), rows=rows)[metric]
        error = max(error, abs(values[index] - canonical))
    if error > 1e-12:
        raise ValueError(f'Weighted/canonical metric mismatch: {error}')
    return values, error


def align(path, ids, names, truth):
    """Align a saved score matrix by enzyme and label, rejecting mismatched truth or invalid scores."""
    with np.load(path, allow_pickle=True) as saved:
        src_ids, src_names = list(saved['enzyme_ids'].astype(str)), list(saved['node_names'].astype(str))
        if len(src_ids) != len(ids) or set(src_ids) != set(ids):
            raise ValueError(f'Population mismatch: {path}')
        rows, cols = [src_ids.index(e) for e in ids], [src_names.index(n) for n in names]
        if not np.array_equal(truth, saved['y_true'][np.ix_(rows, cols)]):
            raise ValueError(f'Current truth mismatch: {path}')
        scores = saved['y_score'][np.ix_(rows, cols)]
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError(f'Invalid/incomplete scores: {path}')
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--sequence-nn-dir', type=Path, default=MANUSCRIPT_SEQUENCE_NN_DIR,
                        help='Directory containing the relaxed MMseqs2 NN benchmark scores.')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['reference'] != REFERENCE:
        raise ValueError('LOOCV preparation uses a different reference')
    knn_manifest_path = KNN_OUT / 'manifest.json'
    knn_manifest = json.loads(knn_manifest_path.read_text())
    signature = knn_manifest['signature']
    if (signature['reference'] != REFERENCE
            or signature['source_sha256'][str(manifest_path.relative_to(ROOT))]
            != hashlib.sha256(manifest_path.read_bytes()).hexdigest()):
        raise ValueError('kNN predictions use a different LOOCV completion manifest')
    work, knn_work = ROOT / manifest['directory'], ROOT / knn_manifest['directory']
    loocv_paths = {
        'lr': work / 'lr_seed0.npz', 'structure': work / 'structure.npz',
        'cosine': knn_work / 'cosine.npz', 'euclidean': knn_work / 'euclidean.npz',
    }
    for path in loocv_paths.values():
        completion = knn_manifest if path.parent == knn_work else manifest
        if hashlib.sha256(path.read_bytes()).hexdigest() != completion['output_sha256'][str(path.relative_to(ROOT))]:
            raise ValueError(f'LOOCV archive changed after completion: {path}')
    guarded_runs = {label: RES / run for label, _, run in RUN_ARMS}
    reference = RES / REFERENCE
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sequence_dir = args.sequence_nn_dir.resolve()
    sequence_parameters = manuscript_sequence_nn_parameters(sequence_dir, reference / 'groups.tsv')
    paths = {str(p) for p in [manifest_path, knn_manifest_path, Path(__file__),
             ROOT / 'code/viz/plot_supplementary_performance.py', ROOT / 'code/ml/metrics.py',
             ROOT / 'code/ml/manuscript_bootstrap.py', draw_path(),
             sequence_dir / 'mmseqs2_transfer.json']}
    points, contrasts, validation, draw_columns, metadata = [], [], [], {}, {}
    for endpoint, task, metric, regimes in [
        ('donor', 'donor', 'macro_aupr', REGIMES),
        ('superclass', 'acceptor', 'micro_aupr', REGIMES),
        ('superclass', 'acceptor', 'macro_aupr', REGIMES),
    ]:
        with np.load(reference / f'predictions_{task}.npz', allow_pickle=True) as saved:
            ids = list(saved['enzyme_ids'].astype(str))
            cols = [j for j, n in enumerate(saved['node_names'].astype(str)) if n.startswith(endpoint + '::')]
            names = list(saved['node_names'].astype(str)[cols])
            truth = saved['y_true'][:, cols]
        groups = load_groups(reference, ids)
        bootstrap = manuscript_draws(ids)
        weights = np.vstack([np.ones(len(ids)), bootstrap.weights[:, bootstrap.group_index]])
        paths.update([str(reference / 'groups.tsv'), str(reference / f'predictions_{task}.npz')])
        metadata[endpoint] = dict( n_enzymes=len(ids), n_nodes=len(names), n_groups=len(set(groups)),
                                  prevalence=float(truth.mean()), node_names=names,
                                  bootstrap_provenance=bootstrap.provenance)
        for regime in regimes:
            values_by_model = {}
            arms = (loocv_paths if regime == REGIMES[1] else {
                'lr': reference,
                'structure': TRANSFER[task]['foldseek'],
                'cosine': guarded_runs[BASELINES[2]],
                'euclidean': guarded_runs[BASELINES[3]],
            })
            arms = dict(arms, sequence=manuscript_sequence_nn_scores(
                sequence_dir, task, loocv=regime == REGIMES[1]
            ))
            predictions = []
            for key in METHOD_KEYS:
                source = arms[key]
                path = source / f'predictions_{task}.npz' if source.is_dir() else source
                paths.add(str(path))
                if regime == REGIMES[0] and source.is_dir():
                    if not np.array_equal(load_groups(source, ids), groups):
                        raise ValueError(f'Guarded group assignments differ: {path}')
                    paths.update(str(source / name) for name in ['groups.tsv', 'folds.json', 'manifest.json'])
                else:
                    with np.load(path, allow_pickle=True) as saved:
                        order = [list(saved['enzyme_ids'].astype(str)).index(e) for e in ids]
                        stored_groups = saved['groups'].astype(str)[order]
                    if regime == REGIMES[0] and not np.array_equal(stored_groups, groups.astype(str)):
                        raise ValueError(f'Guarded baseline groups differ: {path}')
                    if regime == REGIMES[1] and len(set(stored_groups)) != len(ids):
                        raise ValueError(f'Expected singleton folds: {path}')
                predictions.append((path, align(path, ids, names, truth)))
            values = Parallel(n_jobs=args.jobs)(
                delayed(score_seed)(truth, scores, weights, metric) for _, scores in predictions)
            for key, label, (path, _), (draws, error) in zip(METHOD_KEYS, METHOD_LABELS, predictions, values):
                values_by_model[key] = draws
                draw_endpoint = 'superclass_macro' if endpoint == 'superclass' and metric == 'macro_aupr' else endpoint
                draw_columns[f'{draw_endpoint}|{regime}|{key}'] = draws
                points.append(dict(endpoint=endpoint, metric=metric, model=key, method=label,
                                   evaluation=regime, n_seeds=1, n_boot=N_BOOT,
                                   n_enzymes=len(ids), n_nodes=len(names), **interval(draws[0], draws[1:])))
                validation.append(dict(endpoint=endpoint, metric=metric, evaluation=regime, model=key, seed=0,
                                       source=str(path.relative_to(ROOT)), max_absolute_error=error))
                print(f'{endpoint} {metric} {regime} {label}: {draws[0]:.6f}', flush=True)
            a = 'lr'
            for b in METHOD_KEYS[1:]:
                delta = values_by_model[a] - values_by_model[b]
                if not np.isfinite(delta).all():
                    raise ValueError(f"Undefined bootstrap contrast: {endpoint}, {regime}, {b}")
                lo, hi = np.quantile(delta[1:], [.025, .975])
                contrasts.append(dict(endpoint=endpoint, metric=metric, evaluation=regime,
                    model_a=a, model_b=b, method_a=METHOD_LABELS[METHOD_KEYS.index(a)],
                    method_b=METHOD_LABELS[METHOD_KEYS.index(b)],
                    point_a=float(values_by_model[a][0]), point_b=float(values_by_model[b][0]),
                    difference=float(delta[0]), lower=float(lo), upper=float(hi),
                    ci_excludes_zero=bool(lo > 0 or hi < 0),
                    comparison_type='model-baseline', n_boot=N_BOOT))
    report = dict(endpoints=metadata, reference=REFERENCE, design_hash=manifest['design_hash'],
                  point_estimates=points, contrasts=contrasts, validation=validation,
                  source_sha256={str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(paths)})
    report['sequence_nn_pid_params'] = sequence_parameters
    (out / 'statistics.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(out / 'bootstrap_metrics.npz', **draw_columns)
    pd.DataFrame(points).to_csv(out / 'points.tsv', sep='\t', index=False)
    pd.DataFrame(contrasts).to_csv(out / 'paired_differences.tsv', sep='\t', index=False)
    print('Wrote ' + str(out / 'statistics.json'), flush=True)


if __name__ == '__main__':
    main()
