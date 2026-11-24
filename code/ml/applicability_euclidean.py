#!/usr/bin/env python3
"""Cache Figure 5D Euclidean retrieval distances in standardized L35 embeddings.

Uses the same characterized population, layer, scaling, exclusions, and
orthogroup deployment strata as applicability_stats.py. No model is fitted.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]


def main():
    app_path = ROOT / 'data/ml/applicability_stats.json'
    app = json.loads(app_path.read_text())
    paths = [ROOT / name for name in (
        'data/ml/embeddings/esmc_600m_all_layers.npz',
        'data/ml/embeddings/esmc_600m_layer35_reference.npz',
        'data/ml/results/8fb217da69cb/predictions_acceptor.npz',
        'data/ml/results/8fb217da69cb/groups.tsv',
        'data/orthology/BAHDv8_OG.json')]
    characterized, reference, predictions, groups_path, og_path = paths
    with np.load(predictions, allow_pickle=True) as saved:
        ids = saved['enzyme_ids'].astype(str)
    with np.load(characterized, allow_pickle=True) as saved:
        lookup = {str(e): i for i, e in enumerate(saved['ids'])}
        char = saved['array'][[lookup[e] for e in ids], 35, :].astype(float)
    with np.load(reference, allow_pickle=True) as saved:
        meta = json.loads(str(saved['metadata']))
        if meta['shared_shard_provenance']['layer'] != 35:
            raise ValueError('Reference embedding layer differs')
        deploy = saved['array'][:, 0, :].astype(float)
        deploy_ids = saved['ids'].astype(str)
    mu, sd = char.mean(0), char.std(0)
    if np.any(sd == 0):
        raise ValueError('Constant embedding dimension')
    char, deploy = (char - mu) / sd, (deploy - mu) / sd
    groups = pd.read_csv(groups_path, sep='\t').set_index('enzyme_id').group.loc[ids].to_numpy()
    distances = cdist(char, char, metric='euclidean')
    values = {name: np.where(mask, np.inf, distances).min(1).tolist()
              for name, mask in [('random', np.eye(len(ids), dtype=bool)),
                                 ('lougo', groups[:, None] == groups[None, :])]}
    values['deploy'] = cdist(deploy, char, metric='euclidean').min(1).tolist()
    og = json.loads(og_path.read_text())
    with_char = {name for name, row in og['orthogroups'].items() if row['char_enz']}
    regime = ['shares_og' if og['og_map'].get(e, {}).get('OG') in with_char
              else 'no_char_og' for e in deploy_ids]
    if len(deploy_ids) != app['cosine_info']['n_unchar']:
        raise ValueError('Deployment population differs from Figure 5 retrieval panels')
    payload = dict(metric='Euclidean distance', layer=35,
                   transform='Per-feature population z-score fit on all 337 characterized embeddings; no L2 normalization',
                   n_characterized=len(ids), n_deployment=len(deploy_ids),
                   euclidean=values, deployment_regime={'euclidean': regime},
                   source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in paths + [app_path, Path(__file__)]})
    out = ROOT / 'data/ml/applicability_euclidean.json'
    out.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Wrote {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
