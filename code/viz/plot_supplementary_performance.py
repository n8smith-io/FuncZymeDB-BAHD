#!/usr/bin/env python3
"""Supplementary Figures S4–S5, paired LOUGO@70 comparisons, and audit tables.

conda run -n fz python code/viz/plot_supplementary_performance.py

No refitting. Bootstrap multiplicities are an exact weighted representation of
replicated group rows. Each AP call uses sklearn.metrics.average_precision_score.
The executable validation checks this against the canonical metric suite on
materialized draws, including seeded arms. All displayed intervals are recomputed from the current prediction archives;
the current model and ten-seed registries define the compared methods.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import palette as P
import manuscript_style as MS
from manuscript_supplements import finish_analysis_book

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/ml'))
from manuscript_bootstrap import N_BOOT, SEED, draw_path, manuscript_draws
from metrics import score_matrix_metric_suite
from summary_figure_stats import REFERENCE, RUN_ARMS, RES, TRANSFER, load_arm, read_groups, PRIMARY_SEEDED_ARMS, empirical_quantile_bins, support_bin_label
from summary_figure_stats import (
    MANUSCRIPT_SEQUENCE_NN_DIR, SEQUENCE_NN_CAPTION,
    manuscript_sequence_nn_parameters, manuscript_sequence_nn_scores,
)

OUT = ROOT / 'results/manuscript_figures/supplementary_performance'
LEVELS = ('superclass', 'donor')
FIGURES = {'donor': (4, 'donor-type'), 'superclass': (5, 'acceptor superclass')}
METRIC_LABELS = {
    'macro_aupr': 'Macro AP',
    'micro_aupr': 'Micro AP',
    'precision_at_1': 'Precision@1',
    'precision_at_3': 'Precision@3',
    'recall_at_3': 'Recall@3',
    'hit_rate_at_3': 'Hit rate@3',
}
TOP3_METRICS = ('precision_at_3', 'recall_at_3', 'hit_rate_at_3')
RECALL_DESCRIPTION = ('Recall@3 averages the fraction of recorded positive labels recovered in the top three '
                      'predictions for each enzyme with at least one recorded label. ')
LR = 'ESMC-600M logistic (L35, C=0.1)'
KNN_OPTIONS = ('ESMC-600M kNN (cosine, k=5)', 'ESMC-600M kNN (Euclidean, k=5)')
SHORT = {
    'ESMC-600M logistic (L35, C=0.1)': 'ESMC-600M layer 35 LR (C=0.1)',
    'ESMC-600M kNN (cosine, k=5)': 'ESMC-600M layer 35 kNN (cosine, k=5)',
    'ESMC-600M kNN (Euclidean, k=5)': 'ESMC-600M layer 35 kNN (Euclidean, k=5)',
    'ESMC-600M SVM (RBF, C=0.1)': 'ESMC-600M layer 35 SVM (RBF, C=0.1)',
    'ESMC-600M random forest (10-seed aggregate)': 'ESMC-600M layer 35 random forest (10 seeds)',
    'ESMC-600M MLP d1/w256/ReLU (10-seed aggregate)': 'ESMC-600M layer 35 MLP d1/w256/ReLU (10 seeds)',
    'ESMC-6B logistic (L79)': 'ESMC-6B layer 79 LR (C=0.1)',
    'ESM3 structure embedding LR': 'ESM3 final embedding LR (C=0.1)',
    'ESM3 function-logit LR': 'ESM3 function-logit LR (C=0.1)',
    'ESM3 E + FL logistic': 'ESM3 embedding + logits LR (C=0.1)',
    'MMseqs2 sequence NN': 'MMseqs2 sequence NN (identity)',
    'Foldseek structure NN (lDDT)': 'Foldseek structure NN (lDDT)',
}
BASELINES = ['MMseqs2 sequence NN', 'Foldseek structure NN (lDDT)', *KNN_OPTIONS]
# Keep baseline arms together in the displayed method order.
SHORT = {**{k: v for k, v in SHORT.items() if k not in BASELINES},
         **{k: v for k, v in SHORT.items() if k in BASELINES}}


# Four evenly spaced plasma colors spanning Figure 5's purple and yellow.
ESMC_600M, ESMC_6B, ESM3, BASELINE_COLOR = P.plasma_colors(4, lo=.25, hi=.90)


def method_color(label):
    if label in BASELINES:
        return BASELINE_COLOR
    if label.startswith('ESM3'):
        return ESM3
    if label.startswith('ESMC-6B'):
        return ESMC_6B
    return ESMC_600M


def eligible_micro_pair(a, b, baselines):
    """Test exactly one learned model against one baseline."""
    return (a in baselines) != (b in baselines)


def presentation_table(frame):
    """Readable workbook labels with original registry identifiers retained."""
    frame = frame.copy()
    for column in ('method', 'baseline'):
        if column in frame:
            frame[column+'_id'] = frame[column]
            frame[column] = frame[column].map(lambda value: SHORT.get(value, value))
    return frame


def macro_draws(truth, scores, weights):
    """Macro AP across labels with positives and negatives in each group draw."""
    positives = weights @ truth
    retained = (positives > 0) & (positives < weights.sum(axis=1)[:, None])
    values = np.full(len(weights), np.nan)
    for i, (counts, labels) in enumerate(zip(weights, retained)):
        if labels.any():
            values[i] = average_precision_score(
                truth[:, labels], scores[:, labels], average='macro', sample_weight=counts)
    return values, retained


def micro_draws(truth, scores, weights):
    """Pool enzyme–label pairs, giving each enzyme its group multiplicity once."""
    positives = weights @ truth.sum(axis=1)
    total = weights.sum(axis=1) * truth.shape[1]
    values = np.full(len(weights), np.nan)
    for i in np.flatnonzero((positives > 0) & (positives < total)):
        values[i] = average_precision_score(truth, scores, average='micro', sample_weight=weights[i])
    return values


def extra_draws(truth, scores, weights):
    positives = truth.sum(axis=1)
    micro = micro_draws(truth, scores, weights)
    result = {'micro_aupr': micro}
    valid = positives > 0
    denominator = weights[:, valid].sum(axis=1)
    for k in (1, 3):
        if k >= truth.shape[1]:
            continue
        top = np.argsort(-scores, axis=1, kind='stable')[:, :k]
        hits = np.take_along_axis(truth, top, axis=1).sum(axis=1)
        hits = hits[valid]
        for name, value in ((f'precision_at_{k}', hits / k),
                            (f'recall_at_{k}', hits / positives[valid]),
                            (f'hit_rate_at_{k}', (hits > 0).astype(float))):
            result[name] = np.divide(weights[:, valid] @ value, denominator,
                                     out=np.zeros(len(weights)), where=denominator > 0)
    return result


def interval(point, draws):
    finite = draws[np.isfinite(draws)]
    lo, hi = np.quantile(finite, [.025, .975])
    return dict(point=float(point), lower=float(lo), upper=float(hi))


def prepare(baselines, sequence_nn_dir):
    # Fixed primary method comparison; global configuration selection is separate.
    labels = list(SHORT)
    paths = {label: [RES / run] for label, _, run in RUN_ARMS}
    seed_registry = ROOT / 'data/ml/eval/seeded_panel.json'
    runs = json.loads(seed_registry.read_text())['runs']
    for key, label in PRIMARY_SEEDED_ARMS.items():
        selected = sorted([r for r in runs if r['arm'] == key and r['complete']], key=lambda r: r['seed'])
        if [r['seed'] for r in selected] != list(range(10)):
            raise ValueError(f'Incomplete ten-seed arm: {key}')
        paths[label] = [RES / r['config_hash'] for r in selected]
    reference = paths['ESMC-600M logistic (L35, C=0.1)'][0]
    ref = load_arm(reference, 'acceptor')
    groups = read_groups(reference / 'groups.tsv', ref['enzyme_ids'])
    bootstrap = manuscript_draws(ref['enzyme_ids'])
    weights = np.vstack([np.ones(len(groups)), bootstrap.weights[:, bootstrap.group_index]])
    points, comparisons, retention, validation, draws_table = [], [], [], [], []
    support_rows, support_nodes, support_draws = [], [], []
    sources = {reference / 'groups.tsv', Path(__file__), seed_registry, draw_path(),
               ROOT / 'code/ml/metrics.py', ROOT / 'code/ml/manuscript_bootstrap.py'}
    sources.add(sequence_nn_dir / 'mmseqs2_transfer.json')
    nn_parameters = manuscript_sequence_nn_parameters(sequence_nn_dir, reference / 'groups.tsv')
    metadata = dict(evaluation='LOUGO@70', n_groups=len(bootstrap.unique_groups),
                    n_enzymes=len(groups), n_boot=len(bootstrap.weights), alpha=.05,
                    bracket_rule='paired 95% percentile CI for the difference excludes zero',
                    baselines=baselines, bootstrap_provenance=bootstrap.provenance,
                    excluded_methods='Retired parameter-surface arms and separate MLP architecture sensitivity panel',
                    seed_estimand='Mean of metrics over all ten seeds within each draw; seeds are not resampled',
                    validation=[], endpoints={}, display_labels=SHORT,
                    sequence_nn_pid_params=nn_parameters,
                    testing_scope='Model-baseline comparisons only; no model-model or baseline-baseline tests')
    for level in LEVELS:
        task = 'donor' if level == 'donor' else 'acceptor'
        reference_arm = load_arm(reference, task)
        names = [n for n in reference_arm['node_names'] if n.startswith(level + '::')]
        cols = [reference_arm['node_names'].index(n) for n in names]
        truth = reference_arm['y_true'][:, cols]
        draws, micro_draw_values, support_scores = {}, {}, {}
        retained = None
        print(f'Computing {level}: {len(names)} nodes, {len(labels)} methods', flush=True)
        for label in labels:
            arm_paths = ([manuscript_sequence_nn_scores(sequence_nn_dir, task)] if label == BASELINES[0] else
                         [TRANSFER[task]['foldseek']] if label == BASELINES[1] else paths[label])
            per_seed, per_seed_extra = [], []
            for source in arm_paths:
                arm = load_arm(source, task)
                filename = source / f'predictions_{task}.npz' if source.is_dir() else source
                sources.add(filename)
                if len(set(arm['enzyme_ids'])) != len(groups) or set(arm['enzyme_ids']) != set(ref['enzyme_ids']):
                    raise ValueError(f'Enzyme population mismatch: {filename}')
                rows = [arm['enzyme_ids'].index(e) for e in ref['enzyme_ids']]
                columns = [arm['node_names'].index(n) for n in names]
                arm_truth = arm['y_true'][np.ix_(rows, columns)]
                scores = arm['y_score'][np.ix_(rows, columns)]
                if not np.array_equal(truth, arm_truth) or not np.isfinite(scores).all():
                    raise ValueError(f'Truth/score mismatch: {filename}')
                if source.is_dir() and (source / 'groups.tsv').exists():
                    if not np.array_equal(read_groups(source / 'groups.tsv', ref['enzyme_ids']), groups):
                        raise ValueError(f'Group assignment mismatch: {filename}')
                    sources.add(source / 'groups.tsv')
                if label == BASELINES[0]:
                    with np.load(filename, allow_pickle=True) as saved:
                        if not np.array_equal(saved['groups'][rows].astype(str), groups.astype(str)):
                            raise ValueError(f'Group assignment mismatch: {filename}')
                if level == 'superclass' and label in [LR, *BASELINES]:
                    support_scores[label] = scores
                values, kept = macro_draws(truth, scores, weights)
                if retained is not None and not np.array_equal(retained, kept):
                    raise ValueError('Unequal paired node retention')
                retained = kept
                per_seed.append(values)
                extra = extra_draws(truth, scores, weights)
                per_seed_extra.append(extra)
                # Compare exact replicated-row scores to canonical repository metrics.
                error = 0.
                for b in (0, 1, 7, 37, N_BOOT):
                    sampled_rows = np.repeat(np.arange(len(groups)), weights[b].astype(int))
                    canonical = score_matrix_metric_suite(truth, scores, range(len(names)), rows=sampled_rows)
                    error = max(error, abs(canonical['macro_aupr'] - values[b]))
                    for metric, value in extra.items():
                        if metric in canonical:
                            error = max(error, abs(canonical[metric] - value[b]))
                if error > 1e-12:
                    raise ValueError(f'Weighted metrics disagree with canonical metrics: {error}')
                validation.append(dict(endpoint=level, method=label, source=str(filename.relative_to(ROOT)),
                                       checked_draw_indices=f'observed,0,6,36,{N_BOOT - 1}', max_absolute_error=error))
            draws[label] = np.mean(per_seed, axis=0)
            metrics = {}
            macro = interval(draws[label][0], draws[label][1:])
            metrics['macro_aupr'] = macro
            for k in per_seed_extra[0]:
                v = np.mean([entry[k] for entry in per_seed_extra], axis=0)
                metrics[k] = interval(v[0], v[1:])
                if k == 'micro_aupr':
                    micro_draw_values[label] = v
            for metric in METRIC_LABELS:
                if metric not in metrics or (metric.endswith('_at_3') and len(names) <= 3) or (level == 'donor' and metric == 'micro_aupr'):
                    continue
                if level == 'superclass' and metric == 'precision_at_1':
                    continue
                points.append(dict(endpoint=level, method=label, metric=metric,
                                   n_seeds=len(arm_paths), n_nodes=len(names), n_enzymes=len(groups), **metrics[metric]))
        for j, name in enumerate(names):
            retention.append(dict(endpoint=level, node=name, retained_draws=int(retained[1:, j].sum()),
                                  retention_fraction=float(retained[1:, j].mean())))
        metadata['endpoints'][level] = dict(n_nodes=len(names),
            mean_nodes_per_draw=float(retained[1:].sum(axis=1).mean()),
            min_nodes_per_draw=int(retained[1:].sum(axis=1).min()),
            prevalence=float(truth.mean()))
        # Compare learned models with baselines for each metric.
        contrasts = [('macro_aupr', label, baseline, draws)
                     for label in labels if label not in baselines for baseline in baselines]
        if level == 'superclass':
            contrasts += [('micro_aupr', a, b, micro_draw_values)
                          for a in labels if a not in baselines for b in baselines
                          if eligible_micro_pair(a, b, baselines)]
        for metric, label, baseline, values in contrasts:
            summary, draw_frame = summarize_contrast(
                level, metric, label, baseline, values[label], values[baseline],
                retained[1:].sum(axis=1), len(bootstrap.unique_groups), len(groups), len(names),
                bootstrap.provenance['draw_digest_sha256'])
            comparisons.append(summary)
            draws_table.append(draw_frame)
        if level == 'superclass':
            support_rows, support_nodes, support_draws = label_support_quartiles(
                truth, support_scores, weights, names)
            metadata['support_quartiles'] = dict(
                definition='Tie-preserving empirical quartiles of positive-enzyme count per superclass node',
                methods=[LR, *BASELINES], n_bins=len({r['quartile'] for r in support_rows}),
                macro_node_rule='Exclude single-class nodes jointly within each group draw',
                resampling=f'Same {len(bootstrap.unique_groups)} union groups and {N_BOOT:,} '
                           f'seed-{SEED} draws as aggregate estimates',
                tests='Descriptive intervals only; no quartile significance tests')
    metadata['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(sources)}
    return labels, pd.DataFrame(points), pd.DataFrame(comparisons), pd.DataFrame(retention), \
        pd.DataFrame(validation), pd.concat(draws_table, ignore_index=True), metadata, \
        pd.DataFrame(support_rows), pd.DataFrame(support_nodes), pd.concat(support_draws, ignore_index=True)


def label_support_quartiles(truth, scores, weights, names):
    """Comparable marginal macro AP estimates on one shared node partition."""
    positives = truth.sum(axis=0)
    bins = empirical_quantile_bins(positives, max_bins=4, min_items=3)
    rows, nodes, draws = [], [], []
    for index, block in enumerate(bins):
        columns = block['indices']
        tag = f'Q{index+1}'
        for column in columns:
            nodes.append(dict(quartile=tag, node=names[column], positive_enzymes=int(positives[column])))
        for label, matrix in scores.items():
            values, retained = macro_draws(truth[:, columns], matrix[:, columns], weights)
            rows.append(dict(endpoint='superclass', quartile=tag,
                quartile_label=support_bin_label(block, index), method=label, metric='macro_aupr',
                n_nodes=len(columns), n_enzymes=len(truth), support_min=int(block['observed_min']),
                support_max=int(block['observed_max']), prevalence=float(truth[:, columns].mean()),
                n_boot_used=int(np.isfinite(values[1:]).sum()),
                mean_nodes_per_draw=float(retained[1:].sum(axis=1).mean()),
                **interval(values[0], values[1:])))
            # Validate all observed stratum estimates with the canonical suite.
            canonical = score_matrix_metric_suite(truth, matrix, columns)['macro_aupr']
            if abs(canonical-values[0]) > 1e-12:
                raise ValueError('Label-support point estimate disagrees with canonical metric')
            draws.append(pd.DataFrame(dict(quartile=tag, method=label, draw=np.arange(len(weights)-1),
                                           macro_aupr=values[1:], retained_nodes=retained[1:].sum(axis=1))))
    return rows, nodes, draws


def summarize_contrast(level, metric, method, baseline, method_values, baseline_values,
                       retained_nodes, n_groups, n_enzymes, n_nodes, draw_digest):
    delta = method_values - baseline_values
    v = delta[1:][np.isfinite(delta[1:])]
    limits = interval(delta[0], v)
    lower, upper = limits['lower'], limits['upper']
    summary = dict(endpoint=level, metric=metric, method=method, baseline=baseline,
        method_point=method_values[0], baseline_point=baseline_values[0],
        difference=limits['point'], ci_lower=lower, ci_upper=upper,
        ci_excludes_zero=bool(lower > 0 or upper < 0),
        direction='method > baseline' if lower > 0 else
                  'method < baseline' if upper < 0 else 'interval includes zero',
        n_boot_requested=len(delta)-1, n_boot_used=len(v),
        bootstrap_mean=float(v.mean()), bootstrap_sd=float(v.std(ddof=1)),
        comparison_type='baseline', n_groups=n_groups, n_enzymes=n_enzymes, n_nodes=n_nodes,
        mean_nodes_per_draw=float(np.mean(retained_nodes)) if metric == 'macro_aupr' else n_nodes,
        rng_seed=SEED, draw_digest_sha256=draw_digest)
    frame = pd.DataFrame(dict(endpoint=level, metric=metric, draw=np.arange(len(delta)-1),
        method=method, baseline=baseline, method_aupr=method_values[1:],
        baseline_aupr=baseline_values[1:], difference=delta[1:],
        evaluated_nodes=retained_nodes if metric == 'macro_aupr' else n_nodes))
    return summary, frame


def render(labels, points, comparisons, metadata, *, combined_pdf=False):
    """Render the numbered donor and acceptor superclass figures."""
    from matplotlib.backends.backend_pdf import PdfPages
    MS.configure()
    n = len(labels)
    baseline_start = next(i for i, label in enumerate(labels) if label in BASELINES)

    def labels_at(fig, bottom, height, *, wrap_mlp=False):
        ax = fig.add_axes([.45/8.5, bottom/11, 2.8/8.5, height/11])
        ax.set_facecolor('none')
        ax.set(xlim=(0, 1), ylim=(n-.5, -.5))
        ax.axis('off')
        for y, label in enumerate(labels):
            name = SHORT[label]
            if wrap_mlp and ' MLP ' in name:
                name = name.replace(' (10 seeds)', '\n(10 seeds)')
            ax.text(0, y, name, va='center', fontsize=8, linespacing=1.0,
                    fontweight='bold' if label == LR else 'normal')
        ax.axhline(baseline_start-.5, color='#bbbbbb', lw=.6)

    def metric_axis(fig, level, metric, rect):
        ax = fig.add_axes([rect[0]/8.5, rect[1]/11, rect[2]/8.5, rect[3]/11])
        sub = points[(points.endpoint == level) & (points.metric == metric)]
        ax.set_facecolor('none')
        ax.set_ylim(n-.5, -.5)
        ax.set_yticks([])
        is_ap = metric in ('macro_aupr', 'micro_aupr')
        prevalence = metadata['endpoints'][level]['prevalence']
        # Donor AP and Precision@1 share a scale. Include prevalence on the AP
        # axis and round outwards so that every method's full interval fits.
        xmin = np.floor(min(sub.lower.min(), prevalence) * 10) / 10 if level == 'donor' else 0
        step = .2 if metric in ('recall_at_3', 'hit_rate_at_3') else .1
        highest = max(sub.upper.max(), prevalence if is_ap else 0)
        xmax = min(1., np.ceil(highest / step) * step)
        if level == 'superclass' and is_ap:
            xmax = max(.4, xmax)
        ax.set_xticks(np.arange(xmin, xmax + .001, step))
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel(METRIC_LABELS[metric])
        ax.tick_params(labelsize=8)
        MS.style_axes(ax, 'x')
        ax.axhline(baseline_start-.5, color='#bbbbbb', lw=.6)
        if is_ap:
            ax.axvline(prevalence, color='black', lw=.9, ls=(0, (3, 2)))
        for y, label in enumerate(labels):
            row = sub[sub.method == label].iloc[0]
            MS.draw_interval(ax, row.lower, row.point, row.upper, y, method_color(label),
                             f'{level}-{metric}-ci-{y}', half_height=.17,
                             marker='s' if row.n_seeds > 1 else 'o')

    def brackets(fig, level, metric, rect):
        ax = fig.add_axes([rect[0]/8.5, rect[1]/11, rect[2]/8.5, rect[3]/11])
        sig = comparisons[(comparisons.endpoint == level) & (comparisons.metric == metric)
                          & comparisons.ci_excludes_zero].copy()
        row_index = {label: i for i, label in enumerate(labels)}
        first = sig.method.map(row_index)
        second = sig.baseline.map(row_index)
        sig['_upper_row'] = np.minimum(first, second)
        sig['_lower_row'] = np.maximum(first, second)
        sig['_span'] = sig['_lower_row'] - sig['_upper_row']
        sig = sig.sort_values(['_upper_row', '_span', 'method', 'baseline'])
        group_gaps = sig['_upper_row'].ne(sig['_upper_row'].shift()).cumsum().to_numpy()-1
        positions = np.arange(len(sig)) + .25*group_gaps
        ax.set_facecolor('none')
        ax.set(xlim=(-.5, positions[-1]+.7 if len(sig) else 1), ylim=(n-.5, -.5))
        ax.axis('off')
        # In the donor panel up to four intervals start on the same row.
        # Stagger those labels above their caps, keeping a leader to each cap.
        stagger = sig.groupby('_upper_row').cumcount(ascending=False) * 3 if level == 'donor' else np.zeros(len(sig))
        for lane, row, lift in zip(positions, sig.itertuples(), stagger):
            a, b = sorted((labels.index(row.method), labels.index(row.baseline)))
            color = 'black'
            ax.plot([lane-.16, lane, lane, lane-.16], [a, a, b, b], lw=.6, color=color,
                    gid=f'{level}-{metric}-paired-bracket-{a}-{b}')
            if lift:
                ax.annotate('', xy=(lane, a), xytext=(0, lift), textcoords='offset points',
                            arrowprops=dict(arrowstyle='-', color=P.MUTED_INK, lw=.5,
                                            shrinkA=0, shrinkB=0))
            ax.annotate(MS.paired_ci_label(row.ci_lower, row.ci_upper), xy=(lane, a),
                        xytext=(0, 3 + lift), textcoords='offset points', rotation=45,
                        rotation_mode='anchor', ha='left', va='center', annotation_clip=False,
                        gid=f'{level}-{metric}-paired-bracket-{a}-{b}-label')

    with (PdfPages(OUT.with_suffix('.pdf')) if combined_pdf else nullcontext()) as combined:
        for level, (number, endpoint) in FIGURES.items():
            path = OUT.with_name(f'supplementary_figure{number}')
            fig = plt.figure(figsize=(8.5, 11))
            if level == 'superclass':
                height = 2.20
                macro_bottom, micro_bottom, ranking_bottom = 7.70, 4.91, 2.12
                for bottom in (macro_bottom, micro_bottom, ranking_bottom):
                    labels_at(fig, bottom, height)
                fig.text(.45/8.5, 10.11/11, 'A', fontsize=16, weight='bold', fontstyle='italic', gid='panel-A')
                metric_axis(fig, level, 'macro_aupr', (3.45, macro_bottom, 1.75, height))
                brackets(fig, level, 'macro_aupr', (5.5, macro_bottom, 2.5, height))
                fig.text(.45/8.5, 7.32/11, 'B', fontsize=16, weight='bold', fontstyle='italic', gid='panel-B')
                metric_axis(fig, level, 'micro_aupr', (3.45, micro_bottom, 1.75, height))
                brackets(fig, level, 'micro_aupr', (5.5, micro_bottom, 2.5, height))
                for letter, metric, left in zip('CDE', TOP3_METRICS, (3.45, 5.08, 6.71)):
                    fig.text(left/8.5, 4.53/11, letter, fontsize=16, weight='bold', fontstyle='italic', gid=f'panel-{letter}')
                    metric_axis(fig, level, metric, (left, ranking_bottom, 1.3, height))
                footer_top = 1.90
            else:
                labels_at(fig, 6.35, 3.12, wrap_mlp=True)
                labels_at(fig, 2.2, 3.4)
                fig.text(.45/8.5, 10.02/11, 'A', fontsize=16, weight='bold', fontstyle='italic', gid='panel-A')
                metric_axis(fig, level, 'macro_aupr', (2.84, 6.35, 1.25, 3.12))
                brackets(fig, level, 'macro_aupr', (4.15, 6.35, 3.67, 3.12))
                fig.text(.45/8.5, 5.82/11, 'B', fontsize=16, weight='bold', fontstyle='italic', gid='panel-B')
                metric_axis(fig, level, 'precision_at_1', (3.45, 2.2, 4.55, 3.4))
                footer_top = 1.65
            # Reserve a bottom caption and align the panel block with primary figures.
            for ax in fig.axes:
                pos = ax.get_position()
                ax.set_position([pos.x0, (0.65 + .985 * pos.y0 * 11) / 11,
                                 pos.width, .985 * pos.height])
            for artist in fig.texts:
                x, y = artist.get_position()
                artist.set_position((x, (0.65 + .985 * y * 11) / 11))
            panel_description = (
                '(A) Macro average precision (AP). (B) Micro AP. (C) Precision@3. (D) Recall@3. (E) Hit rate@3. '
                + RECALL_DESCRIPTION
                if level == 'superclass' else '(A) Macro average precision (AP). (B) Precision@1. '
            )
            short_caption = (
                panel_description + 'All 12 methods were evaluated on 337 enzymes by holding out one union group at a time (52 groups, 70% identity threshold). '
                f'{SEQUENCE_NN_CAPTION} '
                'Purple marks ESMC-600M classifiers and rose the ESMC-6B classifier. Orange marks ESM3 classifiers using the final structure-conditioned embedding, function-head logits, or both. Yellow marks nearest-neighbor baselines. '
                f'Points show estimates and capped bands give marginal 95% intervals from {metadata["n_boot"]:,} group bootstrap samples. Dashed lines mark prevalence in the AP panels. '
                'Squares denote means across ten random seeds. Brackets give paired 95% percentile intervals for model minus baseline AP when the interval excludes zero (unadjusted for multiple comparisons).'
            )
            caption = MS.caption(fig, f'S{number}',
                                 f'Comparison of 12 methods for {endpoint} prediction',
                                 short_caption, top=footer_top)
            MS.normalize(fig)
            MS.validate(fig)
            path.with_suffix('.caption.txt').write_text(caption+'\n')
            for ext in ('pdf', 'svg', 'png'):
                fig.savefig(path.with_suffix('.'+ext), dpi=180)
            if combined is not None:
                combined.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--sequence-nn-dir', type=Path, default=MANUSCRIPT_SEQUENCE_NN_DIR)
    parser.add_argument('--combined-pdf', action='store_true',
                        help='Also export S4 and S5 together as supplementary_performance.pdf.')
    args = parser.parse_args()
    sequence_nn_dir = args.sequence_nn_dir.resolve()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        metadata = json.loads(OUT.with_suffix('.json').read_text())
        for label, _, run in RUN_ARMS:
            for task in ('acceptor', 'donor'):
                source = RES / run / f'predictions_{task}.npz'
                digest = metadata['source_sha256'].get(str(source.relative_to(ROOT)))
                if label not in metadata['display_labels'] or digest != hashlib.sha256(source.read_bytes()).hexdigest():
                    parser.error(f'Saved estimates do not match {label}. Run without --render-only.')
        nn_parameters = manuscript_sequence_nn_parameters(sequence_nn_dir, RES / REFERENCE / 'groups.tsv')
        for task in ('acceptor', 'donor'):
            source = manuscript_sequence_nn_scores(sequence_nn_dir, task)
            if (metadata.get('sequence_nn_pid_params') != nn_parameters
                    or metadata['source_sha256'].get(str(source.relative_to(ROOT)))
                    != hashlib.sha256(source.read_bytes()).hexdigest()):
                parser.error('Saved estimates use different sequence NN scores. Run without --render-only.')
        ids = load_arm(RES / REFERENCE)['enzyme_ids']
        if (metadata['n_boot'] != N_BOOT
                or metadata['bootstrap_provenance'] != manuscript_draws(ids).provenance):
            parser.error('Saved estimates use different bootstrap draws. Run without --render-only.')
        labels = list(SHORT)
        points = pd.read_csv(OUT.with_name(OUT.name+'_values.tsv'), sep='\t')
        superclass_metrics = set(points.loc[points.endpoint == 'superclass', 'metric'])
        if not superclass_metrics.issuperset(TOP3_METRICS):
            parser.error('Saved S5 values lack a top-three metric. Run without --render-only to rebuild them.')
        comparisons = pd.read_csv(OUT.with_name(OUT.name+'_bootstrap_differences.tsv'), sep='\t')
        if 'ci_excludes_zero' not in comparisons:
            parser.error('Saved comparisons use an older format. Run without --render-only to rebuild them.')
    else:
        baselines = BASELINES
        labels, points, comparisons, retention, validation, draws, metadata, support, support_nodes, support_draws = prepare(baselines, sequence_nn_dir)
        for suffix, frame in (('values', points), ('bootstrap_differences', comparisons),
                              ('node_retention', retention), ('validation', validation),
                              ('support_quartiles', support), ('support_quartile_nodes', support_nodes)):
            for column in ('method', 'baseline'):
                if column in frame:
                    frame[column+'_label'] = frame[column].map(lambda value: SHORT.get(value, value))
            frame.to_csv(OUT.with_name(OUT.name+'_'+suffix+'.tsv'), sep='\t', index=False)
        for frame in (draws, support_draws):
            for column in ('method', 'baseline'):
                if column in frame:
                    frame[column+'_label'] = frame[column].map(lambda value: SHORT.get(value, value))
        support_draws.to_csv(OUT.with_name(OUT.name+'_support_quartile_draws.tsv.gz'), sep='\t', index=False, compression='gzip')
        draws.to_csv(OUT.with_name(OUT.name+'_bootstrap_draws.tsv.gz'), sep='\t', index=False, compression='gzip')
        metadata['validation'] = dict(canonical_comparisons=len(validation)*5,
                                     max_absolute_error=float(validation.max_absolute_error.max()))
        metadata['calculations'] = {
            'AP': 'sklearn.metrics.average_precision_score on the original enzyme rows with group multiplicities as sample_weight',
            'difference': 'method_aupr - baseline_aupr for identical group draw, within the stated metric',
            'CI': 'numpy.quantile(finite differences, [0.025, 0.975], method="linear")',
            'ci_excludes_zero': 'ci_lower > 0 or ci_upper < 0',
            'micro_comparisons': 'Eight models against four baselines on superclass',
            'macro_comparisons': 'Eight models against four baselines on superclass and donor',
            'micro_node_rule': 'Pool all declared enzyme-label pairs within the same resampled groups',
            'macro_node_rule': 'Drop single-class nodes from all arms in the draw; average remaining node APs',
            'recall_at_3': RECALL_DESCRIPTION.strip(),
            'label_columns': 'Workbook method/baseline columns are display labels; method_id/baseline_id preserve registry keys. TSVs retain keys and add *_label columns.',
            'ten_seeds': 'Average AP metrics across seeds within each draw, then subtract baseline metric',
        }
        with pd.ExcelWriter(OUT.with_name(OUT.name+'_bootstrap_table.xlsx'), engine='openpyxl') as writer:
            for name, frame in (('Paired AP', comparisons), ('Figure values', points),
                                ('Node retention', retention), ('Validation', validation),
                                ('Calculations', pd.DataFrame(list(metadata['calculations'].items()), columns=['quantity', 'calculation']))):
                presentation_table(frame).to_excel(writer, sheet_name=name, index=False)
            finish_analysis_book(writer.book, 7)
        OUT.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    render(labels, points, comparisons, metadata, combined_pdf=args.combined_pdf)
    numbered = [OUT.with_name(f"supplementary_figure{number}.caption.txt") for number, _ in FIGURES.values()]
    OUT.with_suffix(".caption.txt").write_text("\n\n".join(path.read_text().strip() for path in numbered) + "\n")
    metadata['display_labels'] = SHORT
    metadata['bracket_style'] = dict(color='black', grouping='upper row, top to bottom', within_group='shortest to longest')
    metadata['render_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(comparisons.groupby(['endpoint', 'metric']).ci_excludes_zero.agg(['sum', 'count']).to_string(), flush=True)
    print('Wrote supplementary_figure4.pdf, supplementary_figure5.pdf, and captions', flush=True)


if __name__ == '__main__':
    main()
