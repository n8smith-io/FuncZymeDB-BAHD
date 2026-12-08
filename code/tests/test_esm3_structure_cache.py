"""Check residue pooling and sequence-position validation in feature caches."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from cache_esm3_structure_features import mean_pool_embedding  # noqa: E402


def test_mean_pool_excludes_bos_and_eos():
    embedding = torch.tensor([
        [100.0, 100.0],
        [1.0, 3.0],
        [3.0, 5.0],
        [-100.0, -100.0],
    ])
    np.testing.assert_allclose(mean_pool_embedding(embedding, 2), [2.0, 4.0])


def test_mean_pool_rejects_unexplained_position_count():
    with pytest.raises(ValueError, match="positions"):
        mean_pool_embedding(torch.zeros(5, 3), 2)
