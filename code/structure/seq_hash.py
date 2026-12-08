#!/usr/bin/env python3
"""Content-addressing for the structure store.

A structure is a function of the sequence, not of the `fasta_id`. Keying the
store on `fasta_id` -- as `build_structure_database.py` and
`code/ml/prediction/00_fetch_structures.py` both do today -- means a rename, a
version bump, or the characterized/uncharacterized split all cause the same
residues to be folded again. Folding is the expensive stage, so the key has to
survive all three.

This module is the one definition of that key. It deliberately depends on the
standard library only: it is imported both from `fz` and from the `esmfold2`
env, and it travels to Bridges-2 inside the fold bundle, where neither repo
env exists. Do not add imports that are not stdlib.

The canonical form is uppercased, with gaps and stop characters removed, so an
aligned copy and an unaligned copy of one sequence hash identically.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

# Bumped only if canonical_sequence() changes. A stored hash is meaningless
# without the rule that produced it, so the manifest records this alongside.
HASH_SCHEME = "sha256-upper-ungapped-v1"

_STRIP = set("-.* \t\r\n")


def canonical_sequence(sequence: str) -> str:
    """Uppercased, ungapped residues -- the form the hash is taken over."""
    return "".join(c for c in sequence.upper() if c not in _STRIP)


def sequence_hash(sequence: str) -> str:
    """Full-length sha256 hex digest of the canonical sequence."""
    return hashlib.sha256(canonical_sequence(sequence).encode("utf-8")).hexdigest()


def store_path(store_dir: Path | str, seq_hash: str) -> Path:
    """Directory holding one folded structure.

    Sharded one level on the first two hex characters: a flat directory of
    ~9,000 entries is workable but a flat directory of every sequence we ever
    fold is not, and rebalancing later would invalidate paths already recorded
    in the database.
    """
    return Path(store_dir) / seq_hash[:2] / seq_hash


def structure_file(store_dir: Path | str, seq_hash: str) -> Path:
    """Return the PDB path for an existing or planned structure-store entry."""
    return store_path(store_dir, seq_hash) / "structure.pdb"


def confidence_file(store_dir: Path | str, seq_hash: str) -> Path:
    """Return the confidence-record path for a structure-store entry."""
    return store_path(store_dir, seq_hash) / "confidence.json"


def is_folded(store_dir: Path | str, seq_hash: str) -> bool:
    """True only when both artifacts are present.

    Both are checked because the fold driver writes them separately; a
    structure without its confidence record is a partial write from an
    interrupted job and must be refolded, not silently accepted.
    """
    return (
        structure_file(store_dir, seq_hash).is_file()
        and confidence_file(store_dir, seq_hash).is_file()
    )


def read_fasta(path: Path | str) -> Iterator[Tuple[str, str]]:
    """Minimal FASTA reader -- (id, sequence) pairs.

    Hand-rolled rather than Bio.SeqIO so this module stays stdlib-only; see the
    module docstring.
    """
    header: Optional[str] = None
    chunks: List[str] = []
    with open(path, "r") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].strip().split()[0] if line[1:].strip() else ""
                chunks = []
            elif header is not None:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def write_fasta(path: Path | str, records: Iterable[Tuple[str, str]], width: int = 60) -> int:
    """Write wrapped FASTA records and return the number written."""
    n = 0
    with open(path, "w") as handle:
        for name, seq in records:
            handle.write(f">{name}\n")
            for i in range(0, len(seq), width):
                handle.write(seq[i:i + width] + "\n")
            n += 1
    return n


def load_manifest(path: Path | str) -> Dict:
    """Read a manifest only if it uses the current sequence-hash scheme."""
    with open(path, "r") as handle:
        manifest = json.load(handle)
    scheme = manifest.get("hash_scheme")
    if scheme != HASH_SCHEME:
        raise ValueError(
            f"{path} was written with hash scheme {scheme!r}, but this code "
            f"produces {HASH_SCHEME!r}. The stored hashes are not comparable; "
            f"rebuild the manifest rather than mixing schemes."
        )
    return manifest


def write_manifest(path: Path | str, manifest: Dict) -> None:
    """Write the manifest through a temporary file and replace the destination on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    tmp.replace(path)
