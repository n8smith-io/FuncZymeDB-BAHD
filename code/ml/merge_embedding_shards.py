#!/usr/bin/env python3
"""Validate and merge independently generated embedding shards in FASTA order."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = REPO_ROOT / "code" / "ml"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from data import load_fasta, sha256_file  # noqa: E402
from features import EmbeddingCache  # noqa: E402


def merge(
    fasta: Path,
    inputs: List[Path],
    out: Path,
    *,
    expected_model: str,
    expected_layers: int,
    expected_dim: int,
) -> EmbeddingCache:
    expected_ids = list(load_fasta(fasta))
    expected_fasta_sha256 = sha256_file(fasta)
    rows = {}
    shard_metadata = []
    invariant_metadata = None

    if not inputs:
        raise ValueError("no shard inputs supplied")
    for path in inputs:
        cache = EmbeddingCache.load(path)
        if cache.plm != expected_model:
            raise ValueError(f"{path}: model {cache.plm!r}, expected {expected_model!r}")
        if cache.array.ndim != 3 or cache.array.shape[1:] != (
            expected_layers,
            expected_dim,
        ):
            raise ValueError(
                f"{path}: shape {cache.array.shape}, expected (*, {expected_layers}, {expected_dim})"
            )
        if not np.isfinite(cache.array).all():
            raise ValueError(f"{path}: contains non-finite values")
        current_invariants = {
            key: cache.metadata.get(key)
            for key in (
                "model",
                "model_repo",
                "model_revision",
                "source_fasta_sha256",
                "embedding_script_sha256",
                "pooling",
                "layer",
                "num_shards",
            )
        }
        # ``layer=None`` is the explicit all-layer contract used by ESMC-6B;
        # every other invariant must be present and resolved.
        missing_metadata = [
            key
            for key, value in current_invariants.items()
            if key != "layer" and value in (None, "", "unresolved")
        ]
        if missing_metadata:
            raise ValueError(f"{path}: missing provenance metadata {missing_metadata}")
        if invariant_metadata is None:
            invariant_metadata = current_invariants
        elif current_invariants != invariant_metadata:
            raise ValueError(
                f"{path}: shard provenance differs from the first shard: "
                f"{current_invariants} != {invariant_metadata}"
            )
        if current_invariants["source_fasta_sha256"] != expected_fasta_sha256:
            raise ValueError(
                f"{path}: source FASTA hash does not match {fasta}"
            )
        for enzyme_id, row in zip(cache.ids, cache.array):
            if enzyme_id in rows:
                raise ValueError(f"duplicate ID across shards: {enzyme_id}")
            rows[enzyme_id] = row
        shard_metadata.append({"path": str(path), **cache.metadata})

    expected_set = set(expected_ids)
    missing = [eid for eid in expected_ids if eid not in rows]
    extra = sorted(set(rows) - expected_set)
    if missing or extra:
        raise ValueError(
            f"shard coverage mismatch: missing={len(missing)} {missing[:3]}, "
            f"extra={len(extra)} {extra[:3]}"
        )

    array = np.stack([rows[eid] for eid in expected_ids]).astype(np.float32, copy=False)
    merged = EmbeddingCache(
        plm=expected_model,
        ids=expected_ids,
        array=array,
        metadata={
            "source_fasta": str(fasta),
            "source_sequence_count": len(expected_ids),
            "merged_shards": len(inputs),
            "expected_layers": expected_layers,
            "expected_dim": expected_dim,
            "shared_shard_provenance": invariant_metadata,
            "shards": shard_metadata,
        },
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.merge-{os.getpid()}.npz")
    merged.save(temporary)
    check = EmbeddingCache.load(temporary)
    if check.ids != expected_ids or check.array.shape != array.shape:
        raise RuntimeError("temporary merged cache failed round-trip validation")
    os.replace(temporary, out)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--expected-layers", type=int, required=True)
    parser.add_argument("--expected-dim", type=int, required=True)
    args = parser.parse_args()

    merged = merge(
        args.fasta,
        args.inputs,
        args.out,
        expected_model=args.expected_model,
        expected_layers=args.expected_layers,
        expected_dim=args.expected_dim,
    )
    print(
        f"wrote {args.out}: ids={len(merged.ids)} shape={merged.array.shape} "
        f"size={merged.array.nbytes / 1e9:.2f} GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
