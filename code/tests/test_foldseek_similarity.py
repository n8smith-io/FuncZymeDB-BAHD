"""Check complete matrix parsing and preservation of the comparison population."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from foldseek_similarity import FIELDS, load_qc, parse_matrix  # noqa: E402


def test_parse_matrix_requires_every_ordered_pair(tmp_path):
    path = tmp_path / "pairs.tsv"
    rows = []
    for query in range(2):
        for target in range(2):
            rows.append(
                "\t".join([f"s{query}", f"s{target}", "0.8", "0.9", "10", "1e-4", "1", "1"])
            )
    path.write_text("\n".join(rows) + "\n")
    matrices = parse_matrix(path, 2)
    assert set(matrices) == set(FIELDS[2:])
    assert matrices["lddt"][0, 1] == pytest.approx(0.8)
    assert np.all(np.diag(matrices["lddt"]) == -1)

    path.write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="Refuse an incomplete matrix"):
        parse_matrix(path, 2)


def test_qc_loader_refuses_silent_population_shrinkage(tmp_path):
    path = tmp_path / "qc.tsv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["enzyme_id", "usable", "plddt_threshold"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerow({"enzyme_id": "a", "usable": "True", "plddt_threshold": 0.7})
        writer.writerow({"enzyme_id": "b", "usable": "False", "plddt_threshold": 0.7})
    with pytest.raises(ValueError, match="do not silently shrink"):
        load_qc(path)
