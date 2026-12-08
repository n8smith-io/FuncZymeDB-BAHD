#!/usr/bin/env python3
"""Compute leave-one-enzyme-out transfer by substrate label level for Supplementary Figure 2.

From the project root, run python code/ml/figure4_og_bootstrap.py, then
python code/ml/plot_og_transfer_clades.py.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/funcpred'))
import FP_OG
from bahd_query import hit_warning, matching_og, select_characterized_hits
from data import load_fasta
from figure5_endpoint_stats import align, score_seed
from manuscript_bootstrap import N_BOOT, SEED
from metrics import make_group_bootstrap_draws
import og_assignment as oa
from plot_supplementary_performance import interval
from similarity import provenance
from summary_figure_stats import (MANUSCRIPT_SEQUENCE_NN_DIR, RES, REFERENCE,
                                  manuscript_sequence_nn_parameters, manuscript_sequence_nn_scores)
from transfer_baseline import nearest_positive_scores

OUT = ROOT / 'data/ml/eval/figure4_og_bootstrap'
METHODS = ('FuncPred-OG', 'OG-only transfer')


def transfer_masks(ids, hits, placements, group_of):
    index = {eid: i for i, eid in enumerate(ids)}
    identity = np.full((len(ids), len(ids)), -1.)
    current = np.zeros(identity.shape, dtype=bool)
    within = np.zeros_like(current)
    query_rows, hit_rows = [], []
    for i, eid in enumerate(ids):
        ref = placements.get(eid, {}).get('hit_id', '')
        og = group_of.get(ref)
        candidates = []
        for h in hits.get(eid, []):
            if h.target == eid:
                continue
            j = index[h.target]
            identity[i, j] = h.fident
            within[i, j] = matching_og(og, group_of.get(h.target))
            candidates.append(dict(hit_id=h.target, pident=h.fident, evalue=h.evalue, bitscore=h.bits))
        for h in select_characterized_hits(candidates, og, group_of):
            target = h['hit_id']
            j = index[target]
            current[i, j] = True
            hit_rows.append(dict(query=eid, reference_hit=ref, query_og=og, hit=target,
                                 hit_og=group_of.get(target), identity=h['pident'], evalue=h['evalue'],
                                 og_match=int(within[i, j]), warning=hit_warning(og, group_of.get(target))))
        query_rows.append(dict(query=eid, reference_hit=ref, query_og=og,
                               n_other_mapped_members=sum(matching_og(og, group_of.get(t)) for t in ids if t != eid),
                               n_same_og_hits=int(within[i].sum()), n_selected=int(current[i].sum())))
    return identity, dict(zip(METHODS, (current, within))), query_rows, hit_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = FP_OG.FAMILY_CONFIG['bahd']
    ref_dir = RES / REFERENCE
    baseline_dir = MANUSCRIPT_SEQUENCE_NN_DIR
    pid = manuscript_sequence_nn_parameters(baseline_dir, ref_dir / 'groups.tsv')
    fasta = config['char_fasta']
    sequences = load_fasta(fasta)
    with np.load(ref_dir / 'predictions_donor.npz', allow_pickle=True) as saved:
        ids = saved['enzyme_ids'].astype(str).tolist()
    if len(set(ids)) != len(ids) or not set(ids).issubset(sequences):
        raise ValueError('Missing or duplicate benchmark enzyme IDs')
    sequences = {e: sequences[e] for e in ids}
    group_of = {e: entry.get('OG') for e, entry in json.loads(config['og_json'].read_text())['og_map'].items()}
    params = oa.SearchParams(coverage=pid['coverage'], sensitivity=pid['sensitivity'],
                             max_seqs=pid['max_seqs'], cov_mode=pid['cov_mode'],
                             alignment_mode=pid['alignment_mode'])
    reference_params = replace(params, max_seqs=1)
    reference_hits = oa.search(sequences, oa.read_fasta(config['unchar_fasta']),
                               reference_params, exclude_self=False)
    placements = {eid: {'hit_id': ranked[0].target} for eid, ranked in reference_hits.items()}
    hits = oa.search(sequences, sequences, params, exclude_self=True)
    identity, masks, queries, evidence = transfer_masks(ids, hits, placements, group_of)
    # Each held-out enzyme is a sampling unit. Its entire multilabel outcome
    # travels together, and both methods use its multiplicity in every draw.
    boot = make_group_bootstrap_draws(ids, n_boot=N_BOOT, random_state=SEED, paired=True)
    weights = np.vstack([np.ones(len(ids)), boot.weights[:, boot.group_index]])
    sources = [fasta, config['og_json'], config['unchar_fasta'], ref_dir / 'groups.tsv',
               baseline_dir / 'mmseqs2_transfer.json', Path(__file__), Path(FP_OG.__file__), Path(oa.__file__),
               ROOT / 'code/funcpred/bahd_query.py', ROOT / 'code/ml/transfer_baseline.py',
               ROOT / 'code/ml/figure5_endpoint_stats.py', ROOT / 'code/viz/plot_supplementary_performance.py',
               ROOT / 'code/ml/manuscript_bootstrap.py', ROOT / 'code/ml/metrics.py']
    work, predictions, prevalences = [], {}, {}
    for level, task in [('donor', 'donor'), ('pathway', 'acceptor'),
                        ('superclass', 'acceptor'), ('class', 'acceptor')]:
        path = ref_dir / f'predictions_{task}.npz'
        baseline = manuscript_sequence_nn_scores(baseline_dir, task, loocv=True)
        sources.extend([path, baseline])
        with np.load(path, allow_pickle=True) as saved:
            if list(saved['enzyme_ids'].astype(str)) != ids:
                raise ValueError(f'Enzyme order mismatch in {path}')
            cols = np.flatnonzero(np.char.startswith(saved['node_names'].astype(str), level + '::'))
            names = saved['node_names'].astype(str)[cols]
            truth = saved['y_true'][:, cols]
        unrestricted = nearest_positive_scores(identity, identity >= 0, truth)
        if not np.array_equal(unrestricted, align(baseline, ids, names, truth)):
            raise ValueError(f'Unrestricted {level} scores differ from the published LOOCV sequence baseline')
        prevalences[level] = float(truth.mean())
        predictions[level + '_labels'] = names
        predictions[level + '_truth'] = truth
        for method, allowed in masks.items():
            scores = nearest_positive_scores(identity, allowed, truth)
            predictions[f'{level}|{method}'] = scores
            for metric in (['macro_aupr'] if level == 'donor' else ['macro_aupr', 'micro_aupr']):
                work.append((level, metric, method, truth, scores))
    print(f'Verified sequence baseline scores for {len(ids)} enzymes. Computing {N_BOOT:,} shared draws.', flush=True)
    values = Parallel(n_jobs=args.jobs)(delayed(score_seed)(truth, scores, weights, metric)
                                        for _, metric, _, truth, scores in work)
    points, differences, draws = [], [], {}
    for (level, metric, method, _, _), (v, error) in zip(work, values, strict=True):
        if not np.isfinite(v).all():
            raise ValueError(f'Undefined draw for {level} {metric} {method}')
        draws[f'{level}|{metric}|{method}'] = v[1:]
        points.append(dict(endpoint=level, metric=metric, method=method, **interval(v[0], v[1:]),
                           canonical_check_max_error=error))
    for level, metric in dict.fromkeys((r['endpoint'], r['metric']) for r in points):
        a, b = [r for r in points if (r['endpoint'], r['metric']) == (level, metric)]
        delta = draws[f'{level}|{metric}|{a["method"]}'] - draws[f'{level}|{metric}|{b["method"]}']
        ci = interval(a['point'] - b['point'], delta)
        differences.append(dict(endpoint=level, metric=metric, method_a=a['method'], method_b=b['method'],
                                **ci, ci_excludes_zero=ci['lower'] > 0 or ci['upper'] < 0))
    report = dict(n_enzymes=len(ids), n_boot=N_BOOT, resampling_unit='held-out enzyme',
                  enzymes_per_draw=len(ids), reference=REFERENCE,
                  bootstrap=boot.provenance, transfer_search=params.to_dict(),
                  reference_search=reference_params.to_dict(), mmseqs_version=provenance()['mmseqs_version'],
                  prevalence=prevalences, point_estimates=points, contrasts=differences,
                  coverage={m: int(v.any(axis=1).sum()) for m, v in masks.items()},
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sources})
    pd.DataFrame(evidence).to_csv(out / 'selected_hits.tsv', sep='\t', index=False)
    pd.DataFrame(queries).to_csv(out / 'held_out_queries.tsv', sep='\t', index=False)
    pd.DataFrame(points).to_csv(out / 'points.tsv', sep='\t', index=False)
    pd.DataFrame(differences).to_csv(out / 'paired_differences.tsv', sep='\t', index=False)
    np.savez_compressed(out / 'held_out_scores.npz', enzyme_ids=ids, **predictions)
    np.savez_compressed(out / 'bootstrap_metrics.npz', **draws)
    (out / 'statistics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Wrote {out}', flush=True)


if __name__ == '__main__':
    main()
