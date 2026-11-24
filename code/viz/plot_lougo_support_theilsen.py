#!/usr/bin/env python3
"""Letter-size supplementary support figure: LOUGO@70 above matched LOOCV.

Run: conda run -n fz python code/viz/plot_lougo_support_theilsen.py

Reuse the original aggregate_summary.py trend and bootstrap-band estimators.
Each point is one label's AP, the equal-weight contribution to macro AP;
the endpoint macro averages are exported separately. Fits pool both endpoints,
as in the original donor/acceptor scatter, rather than fitting two donor labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from plot_supplementary_performance import (
    ROOT, RES, RUN_ARMS, TRANSFER, LR, BASELINES, ESMC_600M, BASELINE_COLOR,
    load_arm, read_groups,
)
from summary_figure_stats import (
    MANUSCRIPT_SEQUENCE_NN_DIR, SEQUENCE_NN_CAPTION, manuscript_sequence_nn_parameters,
    manuscript_sequence_nn_scores, score_matrix_metric_suite,
)
from aggregate_summary import _model_class_size_trend, _theilsen_prediction_band
import manuscript_style as MS

OUT = ROOT / 'results/manuscript_figures/supplementary_figure7'
CURRENT_LOOCV = ROOT / 'data/ml/eval/figure5_current_endpoints/manifest.json'
KNN_LOOCV = ROOT / 'data/ml/eval/support_knn_loocv/manifest.json'
LINE_STYLES = ['-', '-', '--', '-.', ':']
SUPPORT_STYLES = {
    LR: (ESMC_600M, 'o', '-', 'ESMC-600M layer 35 LR'),
    BASELINES[0]: (BASELINE_COLOR, '^', '-', 'MMseqs2 NN'),
    BASELINES[1]: (BASELINE_COLOR, 'v', '--', 'Foldseek NN'),
    BASELINES[2]: (BASELINE_COLOR, 's', '-', 'ESMC-600M layer 35 cosine kNN'),
    BASELINES[3]: (BASELINE_COLOR, 'D', '--', 'ESMC-600M layer 35 Euclidean kNN'),
}


def collect_points(evaluation='LOUGO@70', loocv_paths=None, *, sequence_nn_dir):
    paths = {label: RES / run for label, _, run in RUN_ARMS}
    reference = paths[LR]
    points, macros = [], []
    sources = {Path(__file__), ROOT / 'code/ml/aggregate_summary.py',
               ROOT / 'code/viz/plot_supplementary_performance.py',
               reference / 'groups.tsv'}
    population = None
    for endpoint, task in [('superclass', 'acceptor'), ('donor', 'donor')]:
        ref = load_arm(reference, task)
        ids = ref['enzyme_ids']
        assert len(ids) == len(set(ids)), 'Duplicate reference enzyme IDs'
        if population is not None:
            assert set(ids) == population, 'Endpoint population mismatch'
        population = set(ids)
        groups = read_groups(reference / 'groups.tsv', ids)
        names = [n for n in ref['node_names'] if n.startswith(endpoint + '::')]
        assert names and len(names) == len(set(names)), 'Missing/duplicate endpoint nodes'
        truth = ref['y_true'][:, [ref['node_names'].index(n) for n in names]]
        for method in [LR, *BASELINES]:
            source = (manuscript_sequence_nn_scores(sequence_nn_dir, task, loocv=loocv_paths is not None)
                      if method == BASELINES[0] else
                      loocv_paths[method] if loocv_paths is not None else
                      TRANSFER[task]['foldseek'] if method == BASELINES[1] else paths[method])
            archive = source / f'predictions_{task}.npz' if source.is_dir() else source
            sources.add(archive)
            arm = load_arm(source, task)
            assert len(arm['enzyme_ids']) == len(set(arm['enzyme_ids']))
            assert set(arm['enzyme_ids']) == set(ids), f'Population mismatch: {archive}'
            rows = [arm['enzyme_ids'].index(e) for e in ids]
            cols = [arm['node_names'].index(n) for n in names]
            scores = arm['y_score'][np.ix_(rows, cols)]
            assert np.array_equal(truth, arm['y_true'][np.ix_(rows, cols)])
            assert np.isfinite(scores).all(), f'Nonfinite scores: {archive}'
            assert ((scores >= 0) & (scores <= 1)).all(), f'Invalid probabilities: {archive}'
            if loocv_paths is not None:
                with np.load(archive, allow_pickle=True) as saved:
                    singleton = saved['groups'][rows].astype(str)
                    assert len(set(singleton)) == len(ids), f'Expected singleton folds: {archive}'
            elif source.is_dir():
                assert np.array_equal(read_groups(source / 'groups.tsv', ids), groups)
                sources.add(source / 'groups.tsv')
            elif method == BASELINES[0]:
                with np.load(archive, allow_pickle=True) as saved:
                    assert np.array_equal(saved['groups'][rows].astype(str), groups.astype(str))
            aps = []
            for j, node in enumerate(names):
                y = truth[:, j]
                assert 0 < y.sum() < len(y), f'Degenerate node: {node}'
                ap = float(average_precision_score(y, scores[:, j]))
                aps.append(ap)
                points.append(dict(evaluation=evaluation, endpoint=endpoint, task=task, label=node, mode=method,
                    class_size=int(y.sum()), positive_groups=len(set(groups[y == 1])),
                    n_enzymes=len(y), n_groups=len(set(groups)), prevalence=float(y.mean()),
                    aupr=ap, source=str(archive.relative_to(ROOT))))
            canonical = score_matrix_metric_suite(truth, scores, range(len(names)))['macro_aupr']
            assert np.isclose(np.mean(aps), canonical, rtol=0, atol=1e-12)
            macros.append(dict(evaluation=evaluation, endpoint=endpoint, method=method, n_labels=len(names),
                               macro_aupr=canonical))
    # Also check against the already-published panel's observed macro estimates.
    published = ROOT / 'results/manuscript_figures/supplementary_performance_values.tsv'
    if loocv_paths is None and published.exists():
        existing = pd.read_csv(published, sep='\t')
        for row in macros:
            match = existing[(existing.endpoint == row['endpoint']) &
                             (existing.method == row['method']) &
                             (existing.metric == 'macro_aupr')]
            assert len(match) == 1
            assert np.isclose(match.iloc[0].point, row['macro_aupr'], rtol=0, atol=1e-12)
        sources.add(published)
    return pd.DataFrame(points), pd.DataFrame(macros), sources


def loocv_sources():
    """Require completed, hashed current-label results for every displayed arm."""
    missing = [p for p in [CURRENT_LOOCV, KNN_LOOCV] if not p.exists()]
    if missing:
        return None, set(), [str(p.relative_to(ROOT)) for p in missing]
    current, knn = [json.loads(p.read_text()) for p in [CURRENT_LOOCV, KNN_LOOCV]]
    reference = next(run for label, _, run in RUN_ARMS if label == LR)
    if current['reference'] != reference or knn['signature']['reference'] != reference:
        raise ValueError('LOOCV results use a different LOUGO reference')
    expected_hash = knn['signature']['source_sha256'][str(CURRENT_LOOCV.relative_to(ROOT))]
    if hashlib.sha256(CURRENT_LOOCV.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('kNN preparation used a different LOOCV completion manifest')
    work, knn_work = ROOT / current['directory'], ROOT / knn['directory']
    paths = dict(zip([LR, *BASELINES], [work / 'lr_seed0.npz', work / 'sequence.npz',
                 work / 'structure.npz', knn_work / 'cosine.npz', knn_work / 'euclidean.npz']))
    sources = {CURRENT_LOOCV, KNN_LOOCV, work / 'folds.json'}
    for path in paths.values():
        manifest = knn if path.parent == knn_work else current
        digest = manifest['output_sha256'][str(path.relative_to(ROOT))]
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'LOOCV archive changed after completion: {path}')
        sources.add(path)
    folds = json.loads((work / 'folds.json').read_text())['folds']
    with np.load(paths[LR], allow_pickle=True) as saved:
        population = set(range(len(saved['enzyme_ids'])))
    tests = [i for fold in folds for i in fold['test']]
    if sorted(tests) != sorted(population) or any(
            len(f['test']) != 1 or set(f['train']) != population - set(f['test']) for f in folds):
        raise ValueError('Expected complete singleton training/test folds')
    return paths, sources, []


def draw_panel(ax, points, n_bootstrap):
    stats = []
    annotations = []
    for index, method in enumerate([LR, *BASELINES]):
        sub = points[points['mode'] == method]
        color, marker, _, name = SUPPORT_STYLES[method]
        for endpoint, filled in [('superclass', True), ('donor', False)]:
            block = sub[sub.endpoint == endpoint]
            ax.scatter(np.log10(block.class_size), block.aupr, s=23,
                       marker=marker, facecolors=color if filled else 'none',
                       edgecolors=color, linewidths=.8, alpha=.8, zorder=3)
        trend = _model_class_size_trend(points, method)
        stats.append(dict(evaluation=points.evaluation.iloc[0], method=method,
                          endpoints='superclass + donor', **trend))
        x = np.log10(sub.class_size.to_numpy())
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, trend['slope'] * x_line + trend['intercept'],
                color=color, ls=LINE_STYLES[index], lw=1.3, label=name)
        # Reset to the same seed so all methods resample the same label rows.
        lo, hi = _theilsen_prediction_band(x, sub.aupr.to_numpy(), x_line,
            rng=np.random.default_rng(0), n_bootstrap=n_bootstrap)
        ax.fill_between(x_line, lo, hi, color=color,
                        alpha=.12 if method == LR else .055, linewidth=0)
        ax.plot(x_line, lo, color=color, ls=LINE_STYLES[index], lw=.5, alpha=.4)
        ax.plot(x_line, hi, color=color, ls=LINE_STYLES[index], lw=.5, alpha=.4)
        annotations.append(
            f"{name}: slope={trend['slope']:.2f} "
            f"[{trend['slope_low_95']:.2f}, {trend['slope_high_95']:.2f}], "
            f"ρ={trend['rho']:.2f}, p={trend['p_value']:.3g}")
    ax.text(.02, .97, '\n'.join(annotations), transform=ax.transAxes,
            ha='left', va='top', linespacing=1.35,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=3), zorder=5)
    return stats


def format_axes(ax, xlim):
    ax.set(xlabel='log10(Positive label count)', ylabel='Per-label AP',
           ylim=(0, 1.05), xlim=xlim)
    MS.style_axes(ax)


def wait_for_preparation(pid):
    print(f'Waiting for current-label LOOCV preparation PID {pid}', flush=True)
    while True:
        try:
            os.kill(pid, 0)
            stat = Path(f'/proc/{pid}/stat')
            if stat.exists() and stat.read_text().split()[2] == 'Z':
                break
        except ProcessLookupError:
            break
        time.sleep(30)
    if not CURRENT_LOOCV.exists():
        raise RuntimeError('LOOCV preparation exited without a completed manifest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-prefix', type=Path, default=OUT)
    parser.add_argument('--sequence-nn-dir', type=Path, default=MANUSCRIPT_SEQUENCE_NN_DIR)
    parser.add_argument('--n-bootstrap', type=int, default=2000)
    parser.add_argument('--figure-number', default='S7')
    parser.add_argument('--font-dir', type=Path)
    parser.add_argument('--require-loocv', action='store_true',
                        help='Fail instead of rendering an explicitly pending panel B.')
    parser.add_argument('--prepare-loocv-knn', action='store_true',
                        help='Calculate the two singleton kNN arms after current LOOCV completes.')
    parser.add_argument('--wait-for-pid', type=int,
                        help='For a detached rebuild: wait for the current LOOCV preparation process.')
    args = parser.parse_args()
    if args.n_bootstrap < 1:
        parser.error('--n-bootstrap must be positive')
    if args.wait_for_pid:
        wait_for_preparation(args.wait_for_pid)
    if args.prepare_loocv_knn:
        from prepare_support_knn_loocv import prepare
        prepare()
    loocv_paths, loocv_inputs, missing = loocv_sources()
    if missing and args.require_loocv:
        raise FileNotFoundError('Panel B pending: ' + ', '.join(missing))
    sequence_nn_dir = args.sequence_nn_dir.resolve()
    reference = RES / next(run for label, _, run in RUN_ARMS if label == LR)
    nn_parameters = manuscript_sequence_nn_parameters(sequence_nn_dir, reference / 'groups.tsv')
    points, macros, sources = collect_points(sequence_nn_dir=sequence_nn_dir)
    sources.add(sequence_nn_dir / 'mmseqs2_transfer.json')
    sources |= loocv_inputs | {ROOT / 'code/viz/manuscript_style.py',
                              ROOT / 'code/ml/prepare_support_knn_loocv.py'}
    panels = [('A', 'LOUGO@70', points)]
    if loocv_paths is not None:
        other, other_macros, other_sources = collect_points('LOOCV', loocv_paths, sequence_nn_dir=sequence_nn_dir)
        a = points[["endpoint", "label", "mode", "class_size", "prevalence"]]
        b = other[["endpoint", "label", "mode", "class_size", "prevalence"]]
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
        panels.append(('B', 'LOOCV', other))
        points = pd.concat([points, other], ignore_index=True)
        macros = pd.concat([macros, other_macros], ignore_index=True)
        sources |= other_sources
    else:
        panels.append(('B', 'LOOCV', None))
    MS.configure(args.font_dir)
    fig = plt.figure(figsize=MS.PAGE)
    stats = []
    x = np.log10(points.class_size)
    xlim = (float(x.min() - .10), float(x.max() + .10))
    for (letter, evaluation, data), bottom in zip(panels, [.59, .245]):
        ax = fig.add_axes([.10, bottom, .85, .28])
        format_axes(ax, xlim)
        fig.text(.035, bottom + .29, letter, fontweight='bold', fontstyle='italic',
                 va='top', gid=f'panel-{letter}')
        if data is not None:
            stats.extend(draw_panel(ax, data, args.n_bootstrap))
    handles = [Line2D([], [], color=SUPPORT_STYLES[m][0],
                     marker=SUPPORT_STYLES[m][1], ls=LINE_STYLES[i],
                     label=SUPPORT_STYLES[m][3]) for i, m in enumerate([LR, *BASELINES])]
    handles += [Line2D([], [], color='#555555', marker='o', ls='', label='Acceptor superclass (filled)'),
                Line2D([], [], color='#555555', marker='o', markerfacecolor='none', ls='',
                       label='Donor-type (open)')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.09, .98),
               ncol=3, frameon=False, fontsize=8)
    status = ('Panel B is pending completed current-label LOOCV predictions and both kNN baselines; '
              'no LOOCV estimates are displayed. ' if missing else '')
    body = (
        '(A) Leave-one-union-group-out evaluation at 70% identity. (B) Leave-one-enzyme-out cross-validation (LOOCV), without homology exclusions. '
        + status +
        'Both panels use the same enzymes and donor-type and acceptor-superclass labels. '
        'Points show held-out average precision (AP) for each label against the number of positive enzymes on a logarithmic scale; '
        'each label contributes equally to its endpoint macro AP. Filled symbols denote '
        'acceptor superclasses and open symbols denote donor types. Purple marks LR (C=0.1) and yellow marks the four nearest-neighbor baselines. '
        'LR and both embedding kNN methods (k=5) use ESMC-600M layer 35. '
        f'{SEQUENCE_NN_CAPTION} '
        'Lines are Theil–Sen fits pooled across both endpoints. All five methods have 95% '
        f'pointwise percentile trend bands from {args.n_bootstrap:,} paired label-bootstrap draws'
        '. These are fitted-trend '
        'intervals, rather than union-group performance intervals. Annotations give slopes '
        '(AP per tenfold increase in positives), analytical 95% slope intervals in brackets, '
        'Spearman ρ, and unadjusted Spearman p values. Label frequency, endpoint and '
        'prevalence vary together.'

    )
    caption = MS.caption(fig, args.figure_number,
        'Label support and prediction performance under homology-controlled and leave-one-out evaluation',
        body, top=1.95)
    out = args.output_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, table in [('points', points), ('macro_aupr', macros), ('trends', pd.DataFrame(stats))]:
        table.to_csv(out.with_name(out.name + '_' + suffix + '.tsv'), sep='\t', index=False)
    metadata = dict(
        status='draft_pending_loocv' if missing else 'complete',
        panels={'A': {'evaluation': 'LOUGO@70', 'status': 'complete'},
                'B': {'evaluation': 'LOOCV', 'status': 'pending' if missing else 'complete'}},
        missing_inputs=missing, original_panel='scratch/SuppFigs_v2.pdf, Fig. 3C',
        original_function='code/ml/aggregate_summary.py::_plot_train_aupr_vs_class_size',
        x='log10(positive enzyme count), matching the original panel',
        y='Direct OOF per-label average precision; equal-weight macro components',
        fit_population='Pooled donor and acceptor superclass labels; descriptive association',
        endpoint_label_counts=points.groupby('endpoint').label.nunique().to_dict(),
        interval='95% pointwise percentile label-bootstrap fitted-trend intervals for all five methods; not group-bootstrap performance CIs',
        slope_interval='Analytical 95% Theil–Sen slope interval from scipy.stats.theilslopes',
        p_value='Two-sided unadjusted Spearman correlation test, not a slope test',
        n_bootstrap=args.n_bootstrap, seed=0, styles=SUPPORT_STYLES,
        sequence_nn_pid_params=nn_parameters)
    MS.save(fig, out, metadata, caption, sources=sorted(sources))
    print(macros.to_string(index=False))
    print('Panel B pending: ' + ', '.join(missing) if missing else 'Both panels complete')


if __name__ == '__main__':
    main()
