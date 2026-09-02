#!/usr/bin/env python3
"""
Tests for the content-addressed structure store.

The store's key is load-bearing in a way that fails silently. If
`canonical_sequence` ever changes, every hash already on disk becomes
unreachable and the next run refolds everything -- at GPU cost, with no error.
So the canonical form is pinned here against a literal digest rather than
against a recomputation of itself, which would pass no matter what changed.

The rest targets the partial-write and collision cases: a structure without its
confidence record is an interrupted job, not a finished fold, and a fasta_id
that names two different sequences means the id is no longer a usable handle.

Run:
python -m pytest code/tests/test_structure_store.py -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from seq_hash import (  # noqa: E402
    HASH_SCHEME,
    canonical_sequence,
    confidence_file,
    is_folded,
    read_fasta,
    sequence_hash,
    store_path,
    structure_file,
    write_fasta,
)

# sha256 of the canonical form of "MKVLAA". Pinned as a literal on purpose: the
# point is to fail if the canonical form ever changes, and any expression that
# recomputed it would silently agree with the change it is meant to catch.
MKVLAA_SHA256 = "1d9e50ef61eda3493efb3b97c8aa7640cce74a0e5d693faf02c470261384503c"


def test_hash_is_pinned_to_a_literal_digest():
    """Guards every hash already on disk: a changed key silently orphans them."""
    assert sequence_hash("MKVLAA") == MKVLAA_SHA256
    assert sequence_hash("mkv-laa*") == MKVLAA_SHA256


def test_hash_scheme_name_is_pinned():
    # The manifest records this string and refuses to load under a different
    # one; changing it is a deliberate act, not a refactor.
    assert HASH_SCHEME == "sha256-upper-ungapped-v1"


@pytest.mark.parametrize(
    "raw",
    [
        "mkvlaa",
        "MKVLAA",
        "MKV-LAA",
        "MKV LAA",
        "MKVLAA*",
        "MKV\nLAA",
        "mkv.laa",
    ],
)
def test_canonical_form_collapses_case_gaps_and_stops(raw):
    """An aligned, lowercased, or stop-terminated copy is the same structure."""
    assert canonical_sequence(raw) == "MKVLAA"
    assert sequence_hash(raw) == sequence_hash("MKVLAA")


def test_different_sequences_hash_differently():
    assert sequence_hash("MKVLAA") != sequence_hash("MKVLAG")


def test_store_path_shards_on_first_two_characters(tmp_path):
    h = sequence_hash("MKVLAA")
    assert store_path(tmp_path, h) == tmp_path / h[:2] / h
    assert structure_file(tmp_path, h).name == "structure.pdb"
    assert confidence_file(tmp_path, h).name == "confidence.json"


def test_partial_write_is_not_treated_as_folded(tmp_path):
    """Structure without confidence is an interrupted job and must be refolded."""
    h = sequence_hash("MKVLAA")
    store_path(tmp_path, h).mkdir(parents=True)
    assert not is_folded(tmp_path, h)

    structure_file(tmp_path, h).write_text("ATOM\n")
    assert not is_folded(tmp_path, h), "structure alone must not count as folded"

    confidence_file(tmp_path, h).write_text("{}")
    assert is_folded(tmp_path, h)


def test_fasta_roundtrip_survives_wrapping(tmp_path):
    seq = "MKVLAA" * 40
    path = tmp_path / "x.fa"
    write_fasta(path, [("seq1", seq)], width=60)
    assert dict(read_fasta(path)) == {"seq1": seq}


def _run_manifest(tmp_path, fastas, store_dir=None):
    out_fa = tmp_path / "queue.fa"
    out_json = tmp_path / "manifest.json"
    cmd = [
        sys.executable,
        str(STRUCTURE_DIR / "build_fold_manifest.py"),
        "--store_dir", str(store_dir or tmp_path / "store"),
        "--out_fasta", str(out_fa),
        "--out_manifest", str(out_json),
    ]
    for f in fastas:
        cmd += ["--fasta", str(f)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc, out_fa, out_json


def test_manifest_deduplicates_across_inputs(tmp_path):
    """The same residues in two files are one fold, with both ids recorded."""
    a = tmp_path / "a.fa"
    b = tmp_path / "b.fa"
    write_fasta(a, [("char_id", "MKVLAA"), ("other", "MKVLAG")])
    write_fasta(b, [("unchar_id", "mkvlaa")])  # same sequence, different id/case

    proc, out_fa, out_json = _run_manifest(tmp_path, [a, b])
    assert proc.returncode == 0, proc.stderr

    manifest = json.loads(out_json.read_text())
    assert manifest["counts"]["records_read"] == 3
    assert manifest["counts"]["unique_sequences"] == 2
    assert manifest["counts"]["queued"] == 2

    h = sequence_hash("MKVLAA")
    assert sorted(manifest["sequences"][h]["ids"]) == ["char_id", "unchar_id"]
    assert manifest["id_to_hash"]["char_id"] == manifest["id_to_hash"]["unchar_id"]

    # Queue headers are hashes, so the fold job needs no database.
    assert sorted(name for name, _ in read_fasta(out_fa)) == sorted(manifest["sequences"])


def test_manifest_skips_already_folded(tmp_path):
    a = tmp_path / "a.fa"
    write_fasta(a, [("keep", "MKVLAA"), ("done", "MKVLAG")])

    store = tmp_path / "store"
    h_done = sequence_hash("MKVLAG")
    store_path(store, h_done).mkdir(parents=True)
    structure_file(store, h_done).write_text("ATOM\n")
    confidence_file(store, h_done).write_text("{}")

    proc, out_fa, out_json = _run_manifest(tmp_path, [a], store_dir=store)
    assert proc.returncode == 0, proc.stderr

    manifest = json.loads(out_json.read_text())
    assert manifest["counts"]["already_folded"] == 1
    assert manifest["counts"]["queued"] == 1
    assert [name for name, _ in read_fasta(out_fa)] == [sequence_hash("MKVLAA")]


def test_manifest_rejects_one_id_naming_two_sequences(tmp_path):
    """A fasta_id that means two things would be attached to an arbitrary one."""
    a = tmp_path / "a.fa"
    b = tmp_path / "b.fa"
    write_fasta(a, [("dup", "MKVLAA")])
    write_fasta(b, [("dup", "MKVLAG")])

    proc, _, _ = _run_manifest(tmp_path, [a, b])
    assert proc.returncode == 1
    assert "more than one sequence" in proc.stderr
