#!/usr/bin/env python3
"""Audit landed fold stores and emit a per-enzyme structure QC manifest.

This is the label-blind gate documented in ``code/ml/methods.md``.
It resolves structures by sequence hash, prefers stores in command-line order,
and independently reconstructs the residue sequence from PDB CA records.  A
row is usable only when the FASTA, fold manifest, confidence record and PDB all
agree. Missing structures remain explicit rows.

Example:
python code/structure/audit_folded_structures.py \
--manifest data/structure/fold_manifest.json \
--fasta data/database/BAHDv8.pfam.fa \
--store data/structure/returned_esmfold2_20260806/folded_esmfold2 \
--store data/structure/returned_esmfold2_20260806/folded_esmfold2-fast \
--plddt-threshold 0.70 \
--output-tsv data/structure/characterized_structure_qc.tsv \
--output-json data/structure/characterized_structure_qc.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from seq_hash import (
    HASH_SCHEME,
    canonical_sequence,
    confidence_file,
    load_manifest,
    read_fasta,
    sequence_hash,
    structure_file,
)


AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "ASX": "B", "GLX": "Z", "UNK": "X",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--fasta", required=True,
                        help="Population to audit; normally the characterized FASTA.")
    parser.add_argument("--store", action="append", required=True,
                        help="Content-addressed store, in preference order.")
    parser.add_argument("--plddt-threshold", type=float, default=0.70,
                        help="Residue confidence threshold, on the stored 0-1 scale.")
    parser.add_argument("--output-tsv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def pdb_sequence(path: Path) -> Tuple[str, List[str]]:
    """Reconstruct sequence from one CA atom per ordered PDB residue."""
    residues: List[str] = []
    unknown: List[str] = []
    seen = set()
    with path.open() as handle:
        for line in handle:
            if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
                continue
            altloc = line[16:17]
            if altloc not in (" ", "A"):
                continue
            key = (line[21:22], line[22:26], line[26:27])
            if key in seen:
                continue
            seen.add(key)
            residue = line[17:20].strip().upper()
            code = AA3_TO_1.get(residue)
            if code is None:
                code = "X"
                unknown.append(residue)
            residues.append(code)
    return "".join(residues), sorted(set(unknown))


def locate(stores: Iterable[Path], seq_hash: str) -> Optional[Tuple[Path, Path, Path]]:
    for store in stores:
        pdb = structure_file(store, seq_hash)
        confidence = confidence_file(store, seq_hash)
        if pdb.is_file() and confidence.is_file():
            return store, pdb, confidence
    return None


def audit(
    manifest: Dict,
    records: Iterable[Tuple[str, str]],
    stores: List[Path],
    plddt_threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    id_to_hash = manifest["id_to_hash"]
    manifest_sequences = manifest.get("sequences", {})

    for enzyme_id, raw_sequence in records:
        sequence = canonical_sequence(raw_sequence)
        computed_hash = sequence_hash(sequence)
        declared_hash = id_to_hash.get(enzyme_id)
        errors: List[str] = []
        if declared_hash is None:
            errors.append("id_absent_from_fold_manifest")
        elif declared_hash != computed_hash:
            errors.append("fasta_manifest_hash_mismatch")

        located = locate(stores, computed_hash)
        base: Dict[str, object] = {
            "enzyme_id": enzyme_id,
            "sequence_hash": computed_hash,
            "sequence_length": len(sequence),
            "structure_available": bool(located),
            "selected_store": "",
            "structure_path": "",
            "confidence_path": "",
            "model": "",
            "run_id": "",
            "plddt_mean": "",
            "residues_below_threshold": "",
            "fraction_below_threshold": "",
            "plddt_threshold": plddt_threshold,
            "pdb_residue_count": "",
            "pdb_sequence_matches_fasta": False,
            "usable": False,
            "errors": "",
        }
        if located is None:
            errors.append("structure_missing")
            base["errors"] = ";".join(errors)
            rows.append(base)
            continue

        store, pdb_path, confidence_path = located
        base.update({
            "selected_store": str(store),
            "structure_path": str(pdb_path),
            "confidence_path": str(confidence_path),
        })
        try:
            confidence = json.loads(confidence_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"confidence_unreadable:{type(exc).__name__}")
            confidence = {}

        reported_hash = confidence.get("hash")
        reported_length = confidence.get("length")
        per_residue = confidence.get("plddt_per_residue")
        base["model"] = confidence.get("model", "")
        base["run_id"] = confidence.get("run_id", "")
        base["plddt_mean"] = confidence.get("plddt_mean", "")
        if reported_hash != computed_hash:
            errors.append("confidence_hash_mismatch")
        if reported_length != len(sequence):
            errors.append("confidence_length_mismatch")
        known = manifest_sequences.get(computed_hash)
        if known is not None and known.get("length") != len(sequence):
            errors.append("manifest_sequence_length_mismatch")
        if not isinstance(per_residue, list) or len(per_residue) != len(sequence):
            errors.append("plddt_length_mismatch")
        else:
            below = sum(float(value) < plddt_threshold for value in per_residue)
            base["residues_below_threshold"] = below
            base["fraction_below_threshold"] = below / len(per_residue)

        try:
            sequence_from_pdb, unknown = pdb_sequence(pdb_path)
            base["pdb_residue_count"] = len(sequence_from_pdb)
            matches = sequence_from_pdb == sequence
            base["pdb_sequence_matches_fasta"] = matches
            if unknown:
                errors.append("unknown_pdb_residue:" + ",".join(unknown))
            if not matches:
                errors.append("pdb_sequence_mismatch")
        except OSError as exc:
            errors.append(f"pdb_unreadable:{type(exc).__name__}")

        base["errors"] = ";".join(errors)
        base["usable"] = not errors
        rows.append(base)
    return rows


def write_tsv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if not 0 <= args.plddt_threshold <= 1:
        raise SystemExit("--plddt-threshold must be on the stored 0-1 scale.")
    stores = [Path(path) for path in args.store]
    missing_stores = [str(path) for path in stores if not path.is_dir()]
    if missing_stores:
        raise SystemExit("Store directory not found: " + ", ".join(missing_stores))

    manifest = load_manifest(args.manifest)
    rows = audit(
        manifest,
        list(read_fasta(args.fasta)),
        stores,
        args.plddt_threshold,
    )
    if not rows:
        raise SystemExit(f"No FASTA records found in {args.fasta}.")

    output_tsv = Path(args.output_tsv)
    output_json = Path(args.output_json)
    write_tsv(output_tsv, rows)
    counts = Counter(
        "usable" if row["usable"] else
        "missing" if not row["structure_available"] else "invalid"
        for row in rows
    )
    selected = Counter(str(row["selected_store"]) for row in rows if row["selected_store"])
    fractions = [
        float(row["fraction_below_threshold"])
        for row in rows if row["fraction_below_threshold"] != ""
    ]
    summary = {
        "hash_scheme": HASH_SCHEME,
        "manifest": str(args.manifest),
        "fasta": str(args.fasta),
        "stores_in_preference_order": [str(path) for path in stores],
        "plddt_threshold": args.plddt_threshold,
        "counts": {"total": len(rows), **counts},
        "selected_store_counts": dict(selected),
        "fraction_below_threshold": {
            "mean": sum(fractions) / len(fractions) if fractions else None,
            "max": max(fractions) if fractions else None,
        },
        "rows_tsv": str(output_tsv),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if counts["invalid"] == 0 and counts["missing"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
