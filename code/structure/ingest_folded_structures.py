#!/usr/bin/env python3
"""
ingest_folded_structures.py

Merge a returned fold bundle into the structure store and annotate the enzyme
database with `structure_files`.

This is the return leg of the GPU round trip and the replacement for
`place_structures_in_directory.py`, which assumes AlphaFold's `alphafold_out/`
layout and keys on `fasta_id`. Because the incoming store is content-addressed,
merging is order-independent and safe to repeat: an entry either exists or it
does not, and nothing is attributed by name.

Verification is not optional here. The current checks confirm that the directory
hash agrees with the fold metadata and that the reported sequence length agrees
with the manifest. They do not yet reconstruct the residue sequence from the PDB
and independently hash it; do not describe this as full content verification.

Usage:
python code/structure/ingest_folded_structures.py \
--incoming data/structure/fold_bundle/folded \
--store_dir data/structure/folded \
--manifest data/structure/fold_manifest.json \
--enzyme_db data/database/BAHDv8.pfam.og.json \
--output_enz_db data/database/BAHDv8.pfam.og.struct.json \
--min_plddt 0.7
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from seq_hash import (  # noqa: E402
    confidence_file,
    is_folded,
    load_manifest,
    store_path,
    structure_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge returned folds into the store and annotate the database."
    )
    parser.add_argument("--incoming", required=True,
                        help="Returned `folded/` directory from the remote job.")
    parser.add_argument("--store_dir", default="data/structure/folded",
                        help="Repo-side content-addressed store to merge into.")
    parser.add_argument("--manifest", required=True,
                        help="Manifest from build_fold_manifest.py.")
    parser.add_argument("--enzyme_db", default="",
                        help="Enzyme JSON to annotate. Omit to merge the store only.")
    parser.add_argument("--output_enz_db", default="",
                        help="Where to write the annotated database. Defaults to in-place.")
    parser.add_argument("--min_plddt", type=float, default=0.0,
                        help="Refuse structures below this mean pLDDT (0 accepts all). "
                             "Recorded in the summary either way.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace store entries that already exist.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Report what would change without writing.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    manifest = load_manifest(args.manifest)
    sequences = manifest["sequences"]
    incoming = Path(args.incoming)
    store_dir = Path(args.store_dir)

    if not incoming.is_dir():
        print(f"ERROR: incoming directory not found: {incoming}", file=sys.stderr)
        return 1

    stats = Counter()
    accepted: dict[str, float] = {}
    low_confidence: list[tuple[str, float]] = []

    for conf_path in sorted(incoming.glob("*/*/confidence.json")):
        entry_dir = conf_path.parent
        h = entry_dir.name
        pdb_path = entry_dir / "structure.pdb"

        if not pdb_path.is_file():
            stats["missing_structure"] += 1
            continue

        try:
            confidence = json.loads(conf_path.read_text())
        except json.JSONDecodeError:
            stats["unreadable_confidence"] += 1
            continue

        # Check metadata consistency. This is not independent content verification:
        # the PDB residue sequence is not currently reconstructed and re-hashed.
        if confidence.get("hash") != h:
            stats["hash_mismatch"] += 1
            continue

        known = sequences.get(h)
        if known is None:
            # Not an error: a bundle may legitimately carry folds we no longer
            # need. It is still worth keeping in the store for a future build.
            stats["not_in_manifest"] += 1
        elif known["length"] != confidence.get("length"):
            print(f"WARNING: {h[:12]} length {confidence.get('length')} != "
                  f"manifest {known['length']}; skipping", file=sys.stderr)
            stats["length_mismatch"] += 1
            continue

        plddt = float(confidence.get("plddt_mean") or 0.0)
        if args.min_plddt and plddt < args.min_plddt:
            low_confidence.append((h, plddt))
            stats["below_min_plddt"] += 1
            continue

        if is_folded(store_dir, h) and not args.overwrite:
            stats["already_present"] += 1
            accepted[h] = plddt
            continue

        if not args.dry_run:
            target = store_path(store_dir, h)
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdb_path, structure_file(store_dir, h))
            shutil.copy2(conf_path, confidence_file(store_dir, h))
        stats["merged"] += 1
        accepted[h] = plddt

    # Run records travel with the structures. They hold the hardware, settings
    # and timings behind every fold in this bundle, and each confidence.json
    # references one by run_id -- dropping them here would leave those
    # references dangling and the compute claims unsupportable.
    incoming_runs = sorted(incoming.glob("runs/*.json"))
    for run_path in incoming_runs:
        target = store_dir / "runs" / run_path.name
        if target.exists() and not args.overwrite:
            stats["run_record_present"] += 1
            continue
        if not args.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run_path, target)
        stats["run_records"] += 1

    print(f"incoming entries merged : {stats['merged']}")
    if incoming_runs:
        print(f"run records merged      : {stats['run_records']} "
              f"({stats['run_record_present']} already present)")
    else:
        print("WARNING: no runs/ directory in the incoming bundle -- the folds "
              "carry no hardware or timing provenance", file=sys.stderr)
    print(f"already present         : {stats['already_present']}")
    for key in ("missing_structure", "unreadable_confidence", "hash_mismatch",
                "length_mismatch", "not_in_manifest", "below_min_plddt"):
        if stats[key]:
            print(f"{key:24}: {stats[key]}")
    if low_confidence:
        worst = sorted(low_confidence, key=lambda x: x[1])[:5]
        print(f"  lowest pLDDT rejected  : " +
              ", ".join(f"{h[:8]}={p:.3f}" for h, p in worst))

    if not args.enzyme_db:
        return 0

    # Annotate: every fasta_id whose sequence hash now has a structure gets a
    # path. Recorded relative to the repo root so the database stays portable.
    db_path = Path(args.enzyme_db)
    db = json.loads(db_path.read_text())
    # The database is nested -- enzymes sit under an "enzymes" key alongside
    # compounds/reactions/log -- but older exports were a flat fasta_id -> record
    # mapping, so accept both rather than silently annotating nothing.
    enzymes = db["enzymes"] if isinstance(db.get("enzymes"), dict) else db
    id_to_hash = manifest["id_to_hash"]

    annotated = missing = 0
    for fasta_id, seq_hash in id_to_hash.items():
        record = enzymes.get(fasta_id)
        if record is None:
            continue
        if not is_folded(store_dir, seq_hash):
            missing += 1
            continue
        rel = structure_file(store_dir, seq_hash)
        record["structure_files"] = [str(rel)]
        record["structure_hash"] = seq_hash
        record["structure_source"] = "esmfold2"
        annotated += 1

    print(f"database entries annotated: {annotated}")
    if missing:
        print(f"database entries still unfolded: {missing}")

    if not args.dry_run:
        out_path = Path(args.output_enz_db) if args.output_enz_db else db_path
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(db, indent=2))
        tmp.replace(out_path)
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
