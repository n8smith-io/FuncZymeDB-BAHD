"""Tests for PSC shard integrity and post-selection deployment contracts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from features import EmbeddingCache  # noqa: E402
from merge_embedding_shards import merge  # noqa: E402
from data import sha256_file  # noqa: E402


def _metadata(
    shard_index: int, source_fasta_sha256: str, *, revision: str = "revision-a"
):
    return {
        "model": "esmc_600m",
        "model_repo": "EvolutionaryScale/esmc-600m-2024-12",
        "model_revision": revision,
        "source_fasta_sha256": source_fasta_sha256,
        "embedding_script_sha256": "script-hash",
        "pooling": "mean residues",
        "layer": 35,
        "num_shards": 2,
        "shard_index": shard_index,
    }


def _write_inputs(tmp_path: Path, *, second_revision: str = "revision-a"):
    fasta = tmp_path / "reference.fa"
    fasta.write_text(
        ">a\nAAAA\n>b\nBBBB\n>c\nCCCC\n>d\nDDDD\n",
        encoding="utf-8",
    )
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    fasta_hash = sha256_file(fasta)
    EmbeddingCache(
        "esmc_600m",
        ["a", "c"],
        np.array([[[1.0, 1.0]], [[3.0, 3.0]]]),
        _metadata(0, fasta_hash),
    ).save(first)
    EmbeddingCache(
        "esmc_600m",
        ["b", "d"],
        np.array([[[2.0, 2.0]], [[4.0, 4.0]]]),
        _metadata(1, fasta_hash, revision=second_revision),
    ).save(second)
    return fasta, first, second


def test_merge_reorders_shards_and_records_shared_provenance(tmp_path):
    fasta, first, second = _write_inputs(tmp_path)
    merged = merge(
        fasta,
        [first, second],
        tmp_path / "merged.npz",
        expected_model="esmc_600m",
        expected_layers=1,
        expected_dim=2,
    )

    assert merged.ids == ["a", "b", "c", "d"]
    np.testing.assert_array_equal(merged.array[:, 0, 0], [1.0, 2.0, 3.0, 4.0])
    assert merged.metadata["shared_shard_provenance"]["model_revision"] == (
        "revision-a"
    )


def test_merge_rejects_mixed_model_revisions(tmp_path):
    fasta, first, second = _write_inputs(tmp_path, second_revision="revision-b")
    with pytest.raises(ValueError, match="shard provenance differs"):
        merge(
            fasta,
            [first, second],
            tmp_path / "merged.npz",
            expected_model="esmc_600m",
            expected_layers=1,
            expected_dim=2,
        )
