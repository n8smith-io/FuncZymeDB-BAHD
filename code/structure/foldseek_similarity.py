#!/usr/bin/env python3
"""Build the label-blind all-vs-all Foldseek matrix for characterized enzymes.

The input is the QC manifest from ``audit_folded_structures.py``. Structures
are exposed to Foldseek through temporary, index-named symlinks so content-
addressed storage remains untouched and arbitrary enzyme identifiers cannot be
misparsed as filenames. Low-confidence residues are masked for Foldseek seeding
using the threshold frozen in the QC manifest.

Example:
python code/structure/foldseek_similarity.py \
--qc data/structure/characterized_structure_qc.tsv \
--output-stem data/structure/characterized_foldseek
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np


DEFAULT_FOLDSEEK = Path("/programs/foldseek-10/foldseek")
FIELDS = ("query", "target", "lddt", "alntmscore", "bits", "evalue", "qcov", "tcov")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qc", required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--foldseek", default=None)
    parser.add_argument("--threads", type=int, default=min(40, os.cpu_count() or 1))
    return parser.parse_args()


def resolve_foldseek(explicit: str | None = None) -> Path:
    """Resolve the Foldseek executable from the explicit path, environment or installed tools."""
    candidates = [explicit, os.environ.get("FZ_FOLDSEEK_BIN"), str(DEFAULT_FOLDSEEK),
                  shutil.which("foldseek")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return Path(candidate).resolve()
    raise FileNotFoundError(
        "Foldseek not found. Set FZ_FOLDSEEK_BIN or pass --foldseek; the documented "
        "cluster CPU build is /programs/foldseek-10/foldseek."
    )


def load_qc(path: Path) -> List[Dict[str, str]]:
    """Load the complete QC population and reject inconsistent or unusable rows."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"No rows in {path}.")
    unusable = [row["enzyme_id"] for row in rows if row.get("usable") != "True"]
    if unusable:
        raise ValueError(
            f"{len(unusable)} QC rows are unusable, e.g. {unusable[:5]}; do not "
            "silently shrink the paired comparison population."
        )
    thresholds = {float(row["plddt_threshold"]) for row in rows}
    if len(thresholds) != 1:
        raise ValueError(f"QC rows carry inconsistent pLDDT thresholds: {thresholds}.")
    return rows


def parse_matrix(path: Path, n: int) -> Dict[str, np.ndarray]:
    """Read ordered-pair scores into square matrices and mark self-comparisons with -1."""
    matrices = {
        field: np.full((n, n), -1.0, dtype=np.float32)
        for field in FIELDS[2:]
    }
    seen = set()
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(FIELDS):
                raise ValueError(f"{path}:{line_number}: expected {len(FIELDS)} columns.")
            try:
                query = int(fields[0].removeprefix("s"))
                target = int(fields[1].removeprefix("s"))
            except ValueError as exc:
                raise ValueError(f"Unexpected Foldseek identifiers: {fields[:2]}") from exc
            if not (0 <= query < n and 0 <= target < n):
                raise ValueError(f"Foldseek index outside 0..{n - 1}: {query}, {target}.")
            for name, value in zip(FIELDS[2:], fields[2:]):
                matrices[name][query, target] = float(value)
            seen.add((query, target))
    if len(seen) != n * n:
        raise ValueError(
            f"Foldseek returned {len(seen):,}/{n*n:,} ordered pairs despite the "
            "exhaustive, permissive search. Refuse an incomplete matrix."
        )
    for matrix in matrices.values():
        np.fill_diagonal(matrix, -1.0)
    return matrices


def main() -> int:
    args = parse_args()
    qc_path = Path(args.qc)
    rows = load_qc(qc_path)
    threshold = float(rows[0]["plddt_threshold"])
    foldseek = resolve_foldseek(args.foldseek)
    version = subprocess.check_output([str(foldseek), "version"], text=True).strip()
    stem = Path(args.output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    raw_path = stem.with_suffix(".tsv")
    matrix_path = stem.with_suffix(".npz")
    provenance_path = stem.with_suffix(".json")

    with tempfile.TemporaryDirectory(prefix="funczymedb-foldseek-") as temp_raw:
        temp = Path(temp_raw)
        pdb_dir = temp / "pdb"
        work_dir = temp / "work"
        pdb_dir.mkdir()
        for index, row in enumerate(rows):
            source = Path(row["structure_path"]).resolve()
            if not source.is_file():
                raise FileNotFoundError(f"QC structure disappeared: {source}")
            (pdb_dir / f"s{index}.pdb").symlink_to(source)

        command = [
            str(foldseek), "easy-search", str(pdb_dir), str(pdb_dir),
            str(raw_path.resolve()), str(work_dir),
            "--exhaustive-search", "1",
            "--alignment-type", "0",
            "--mask-bfactor-threshold", str(threshold),
            "-e", "1000000000",
            "--max-seqs", str(len(rows) + 1),
            "--threads", str(args.threads),
            "--format-output", ",".join(FIELDS),
        ]
        subprocess.run(command, check=True)

    matrices = parse_matrix(raw_path, len(rows))
    np.savez_compressed(
        matrix_path,
        enzyme_ids=np.asarray([row["enzyme_id"] for row in rows], dtype=object),
        **matrices,
    )
    provenance = {
        "foldseek_binary": str(foldseek),
        "foldseek_version": version,
        "qc_manifest": str(qc_path),
        "qc_manifest_sha256": hashlib.sha256(qc_path.read_bytes()).hexdigest(),
        "n_structures": len(rows),
        "n_ordered_pairs": len(rows) ** 2,
        "plddt_threshold": threshold,
        "alignment_type": 0,
        "alignment_description": "3Di-only",
        "exhaustive_search": True,
        "evalue_ceiling": 1_000_000_000,
        "max_seqs": len(rows) + 1,
        "threads": args.threads,
        "fields": list(FIELDS),
        "raw_tsv": str(raw_path),
        "matrix_npz": str(matrix_path),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    off_diagonal = ~np.eye(len(rows), dtype=bool)
    print(
        f"wrote {matrix_path}: {len(rows)} structures, "
        f"3Di LDDT median={np.median(matrices['lddt'][off_diagonal]):.3f}, "
        f"alignment TM-score median={np.median(matrices['alntmscore'][off_diagonal]):.3f}"
    )
    print(f"wrote {provenance_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
