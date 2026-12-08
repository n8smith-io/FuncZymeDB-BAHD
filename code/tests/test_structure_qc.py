"""Check structure parsing, store selection and residue-confidence validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from audit_folded_structures import audit, pdb_sequence  # noqa: E402
from seq_hash import HASH_SCHEME, sequence_hash  # noqa: E402


def atom(serial: int, residue: str, number: int) -> str:
    return (
        f"ATOM  {serial:5d}  CA  {residue:>3s} A{number:4d}    "
        "   0.000   0.000   0.000  1.00  0.90           C  \n"
    )


def test_pdb_sequence_uses_one_ca_per_residue(tmp_path):
    path = tmp_path / "structure.pdb"
    path.write_text(atom(1, "MET", 1) + atom(2, "ALA", 2) + "END\n")
    assert pdb_sequence(path) == ("MA", [])


def test_audit_prefers_first_store_and_checks_residue_confidence(tmp_path):
    sequence = "MA"
    seq_hash = sequence_hash(sequence)
    stores = [tmp_path / "full", tmp_path / "fast"]
    entry = stores[0] / seq_hash[:2] / seq_hash
    entry.mkdir(parents=True)
    (entry / "structure.pdb").write_text(atom(1, "MET", 1) + atom(2, "ALA", 2))
    (entry / "confidence.json").write_text(json.dumps({
        "hash": seq_hash,
        "length": 2,
        "model": "full",
        "run_id": "run-1",
        "plddt_mean": 0.8,
        "plddt_per_residue": [0.6, 1.0],
    }))
    manifest = {
        "hash_scheme": HASH_SCHEME,
        "id_to_hash": {"enzyme": seq_hash},
        "sequences": {seq_hash: {"length": 2}},
    }

    row = audit(manifest, [("enzyme", sequence)], stores, 0.7)[0]

    assert row["usable"] is True
    assert row["selected_store"] == str(stores[0])
    assert row["residues_below_threshold"] == 1
    assert row["fraction_below_threshold"] == 0.5
    assert row["pdb_sequence_matches_fasta"] is True
