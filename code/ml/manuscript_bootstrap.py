"""Persist the shared manuscript bootstrap for the current LOUGO benchmark."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from metrics import GroupBootstrapDraws, _bootstrap_draw_provenance, make_group_bootstrap_draws
from summary_figure_stats import REFERENCE, RES, read_groups

ROOT = Path(__file__).resolve().parents[2]
N_BOOT = 20_000
SEED = 0


def draw_path():
    return ROOT / 'data/ml/eval' / f'manuscript_group_draws_{REFERENCE}.npz'


def manuscript_draws(enzyme_ids):
    """Read one ordered draw matrix and align its weights to the caller's enzyme order."""
    groups = read_groups(RES / REFERENCE / 'groups.tsv', enzyme_ids).astype(str)
    unique, group_index = np.unique(groups, return_inverse=True)
    path = draw_path()
    if not path.exists():
        bootstrap = make_group_bootstrap_draws(groups, n_boot=N_BOOT, random_state=SEED, paired=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as tmp:
            temporary_path = Path(tmp.name)
            try:
                np.savez_compressed(tmp, groups=unique, indices=bootstrap.sampled_group_indices,
                                    digest=bootstrap.provenance['draw_digest_sha256'])
                tmp.flush()
                temporary_path.chmod(0o664)
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as archive:
        indices = archive['indices']
        if (not np.array_equal(archive['groups'], unique)
                or indices.shape != (N_BOOT, len(unique))
                or not np.issubdtype(indices.dtype, np.integer)
                or np.any((indices < 0) | (indices >= len(unique)))):
            raise ValueError(f'Invalid manuscript bootstrap draws: {path}')
        provenance = _bootstrap_draw_provenance(random_state=SEED, unique_groups=unique,
                                                sampled_group_indices=indices, paired=True)
        if provenance['draw_digest_sha256'] != archive['digest'].item():
            raise ValueError(f'Manuscript bootstrap draw digest mismatch: {path}')
    weights = np.zeros((N_BOOT, len(unique)), dtype=np.int64)
    np.add.at(weights, (np.arange(N_BOOT)[:, None], indices), 1)
    return GroupBootstrapDraws(unique, group_index, indices, weights, provenance)
