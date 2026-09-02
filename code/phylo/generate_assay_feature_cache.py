#!/usr/bin/env python3
"""
Generate a one-off pooled feature cache for the XY assay set.

This reuses the existing Slyc data/structure/embedding folder and stages the Zmay
AlphaFold PDB locally so the standard prediction feature generator can build a
small cache that is only used by the assay comparison.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local feature cache for XY assay sequences.")
    parser.add_argument(
        "--xy-dir",
        default=str(Path(__file__).resolve().parent),
        help="Directory containing BAHDv8_XYchar.pfam.fa, BAHDv8_XYchar.tsv, and assay structures.",
    )
    parser.add_argument(
        "--pickled-models-dir",
        default="data/ml/results/v12/20260318_174804/pickled_models",
        help="Battery pickle directory used to determine required modes.",
    )
    parser.add_argument(
        "--feature-cache",
        default=None,
        help="Output pooled feature cache path. Default: <xy-dir>/assay_features.pt",
    )
    parser.add_argument(
        "--structures-dir",
        default=None,
        help="Prepared assay structures directory. Default: <xy-dir>/assay_structures",
    )
    parser.add_argument(
        "--person",
        required=True,
        help="Initials or name for the generation log.",
    )
    return parser.parse_args()


def ensure_symlink_or_copy(src: Path, dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        return
    try:
        os.symlink(src, dest, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dest)
        else:
            shutil.copy2(src, dest)


def load_fasta_sequences(fasta_path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []
    with fasta_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(chunks)
                current_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if current_id is not None:
            sequences[current_id] = "".join(chunks)
    return sequences


def write_assay_only_fasta(xy_dir: Path) -> Path:
    source_fasta = xy_dir / "BAHDv8_XYchar.pfam.fa"
    if not source_fasta.is_file():
        raise FileNotFoundError(f"Source assay FASTA not found: {source_fasta}")
    source_sequences = load_fasta_sequences(source_fasta)
    if "Slyc_Solyc12g010980.2.1" not in source_sequences:
        raise KeyError("Slyc_Solyc12g010980.2.1 is missing from BAHDv8_XYchar.pfam.fa")

    zmay_fasta = xy_dir / "Zmay_GRMZM2G095327.fasta"
    if not zmay_fasta.is_file():
        raise FileNotFoundError(f"Zmay FASTA not found: {zmay_fasta}")
    zmay_sequences = load_fasta_sequences(zmay_fasta)
    if not zmay_sequences:
        raise ValueError(f"No sequences found in {zmay_fasta}")
    zmay_sequence = next(iter(zmay_sequences.values()))

    assay_fasta = xy_dir / "assay_sequences.fa"
    with assay_fasta.open("w", encoding="utf-8") as handle:
        handle.write(">Slyc_Solyc12g010980.2.1\n")
        handle.write(source_sequences["Slyc_Solyc12g010980.2.1"] + "\n")
        handle.write(">Zmay_GRMZM2G095327\n")
        handle.write(zmay_sequence + "\n")
    return assay_fasta


def cleanup_previous_outputs(xy_dir: Path, structures_dir: Path) -> None:
    for path in [
        xy_dir / "assay_features.pt",
        xy_dir / "assay_prediction_log.json",
        xy_dir / "assay_feature_timing.tsv",
        xy_dir / "assay_sequences.fa",
    ]:
        if path.exists():
            path.unlink()
    if structures_dir.exists():
        shutil.rmtree(structures_dir)


def prepare_assay_structures(xy_dir: Path, structures_dir: Path) -> None:
    structures_dir.mkdir(parents=True, exist_ok=True)

    slyc_src = REPO_ROOT / "data" / "structure" / "unchar_structures" / "Solanum_lycopersicum" / "Slyc_Solyc12g010980.2.1"
    slyc_dest = structures_dir / "Slyc_Solyc12g010980.2.1"
    if not slyc_src.is_dir():
        raise FileNotFoundError(f"Existing Slyc structure folder not found: {slyc_src}")
    ensure_symlink_or_copy(slyc_src, slyc_dest)

    zmay_dir = structures_dir / "Zmay_GRMZM2G095327"
    (zmay_dir / "structure_file").mkdir(parents=True, exist_ok=True)
    zmay_pdb_src = xy_dir / "AF-A0A1D6EU87-F1-model_v6.pdb"
    if not zmay_pdb_src.is_file():
        raise FileNotFoundError(f"Zmay AlphaFold PDB not found: {zmay_pdb_src}")
    shutil.copy2(zmay_pdb_src, zmay_dir / "structure_file" / zmay_pdb_src.name)


def main() -> None:
    args = parse_args()
    xy_dir = Path(args.xy_dir).resolve()
    feature_cache = Path(args.feature_cache).resolve() if args.feature_cache else (xy_dir / "assay_features.pt")
    structures_dir = Path(args.structures_dir).resolve() if args.structures_dir else (xy_dir / "assay_structures")
    pickled_models_dir = Path(args.pickled_models_dir).resolve()
    if not pickled_models_dir.is_dir():
        raise FileNotFoundError(f"Pickled model directory not found: {pickled_models_dir}")

    cleanup_previous_outputs(xy_dir, structures_dir)
    fasta_path = write_assay_only_fasta(xy_dir)
    prepare_assay_structures(xy_dir, structures_dir)

    prediction_log = xy_dir / "assay_prediction_log.json"
    timing_tsv = xy_dir / "assay_feature_timing.tsv"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "code" / "ml" / "prediction" / "01_generate_features.py"),
        "--fasta",
        str(fasta_path),
        "--funcpred_structures_dir",
        str(structures_dir),
        "--pickled_models_dir",
        str(pickled_models_dir),
        "--feature_cache",
        str(feature_cache),
        "--prediction_log",
        str(prediction_log),
        "--timing_tsv",
        str(timing_tsv),
        "--raw_artifacts_dir",
        str(structures_dir),
        "--skip_existing",
        "--person",
        str(args.person),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
