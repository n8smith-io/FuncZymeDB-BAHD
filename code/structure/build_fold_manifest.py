#!/usr/bin/env python3
"""
build_fold_manifest.py

Collapse every sequence that needs a structure into the unique set to fold, and
record which `fasta_id`s map onto each folded structure.

This is the cache-first, delta-only step: sequences already present in the
structure store are dropped from the work list, so an interrupted or partial
fold campaign costs only what is genuinely missing. Deduplication is by
sequence hash rather than `fasta_id`, which is what lets the characterized and
uncharacterized stages share one store -- on BAHDv8 the two FASTAs carry 9,234
records but only 9,055 distinct sequences.

Usage:
python code/structure/build_fold_manifest.py \
--fasta data/database/BAHDv8.pfam.fa \
--fasta data/orthology/unchar_BAHD.fa \
--store_dir data/structure/folded \
--out_fasta data/structure/fold_queue.fa \
--out_manifest data/structure/fold_manifest.json
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from seq_hash import (  # noqa: E402
    HASH_SCHEME,
    canonical_sequence,
    is_folded,
    read_fasta,
    sequence_hash,
    write_fasta,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the unique fold queue and the fasta_id -> hash manifest."
    )
    parser.add_argument(
        "--fasta",
        action="append",
        required=True,
        help="Input FASTA. Repeat for each source (characterized, uncharacterized, ...).",
    )
    parser.add_argument(
        "--store_dir",
        default="data/structure/folded",
        help="Content-addressed structure store; already-folded sequences are skipped.",
    )
    parser.add_argument(
        "--out_fasta",
        required=True,
        help="Unique sequences still needing a fold, written for the fold driver.",
    )
    parser.add_argument(
        "--out_manifest",
        required=True,
        help="JSON manifest mapping fasta_id -> hash and hash -> member ids.",
    )
    parser.add_argument(
        "--min_length",
        type=int,
        default=1,
        help="Skip sequences shorter than this (default: 1, i.e. only empties).",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=0,
        help="Skip sequences longer than this. 0 disables. Folding cost grows "
             "steeply with length, so a cap keeps one outlier from dominating a shard.",
    )
    parser.add_argument(
        "--include_folded",
        action="store_true",
        help="Emit every unique sequence, even those already in the store. Use to "
             "rebuild a queue from scratch.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # hash -> {sequence, length, ids[], sources[]}. Ordered so the queue FASTA is
    # deterministic across runs, which keeps shard assignment stable.
    unique: "OrderedDict[str, dict]" = OrderedDict()
    id_to_hash: dict[str, str] = {}
    collisions: list[tuple[str, str, str]] = []
    skipped_length = 0
    total_records = 0

    for fasta in args.fasta:
        path = Path(fasta)
        if not path.is_file():
            print(f"ERROR: input FASTA not found: {path}", file=sys.stderr)
            return 1
        for name, raw in read_fasta(path):
            total_records += 1
            seq = canonical_sequence(raw)
            if len(seq) < args.min_length or (args.max_length and len(seq) > args.max_length):
                skipped_length += 1
                continue
            h = sequence_hash(seq)

            # One fasta_id must not name two different sequences. That would mean
            # the id is no longer a stable handle and the annotation step would
            # attach an arbitrary one of them, so report rather than pick.
            prior = id_to_hash.get(name)
            if prior is not None and prior != h:
                collisions.append((name, prior, h))
                continue
            id_to_hash[name] = h

            entry = unique.get(h)
            if entry is None:
                unique[h] = {
                    "sequence": seq,
                    "length": len(seq),
                    "ids": [name],
                    "sources": [str(path)],
                }
            else:
                if name not in entry["ids"]:
                    entry["ids"].append(name)
                if str(path) not in entry["sources"]:
                    entry["sources"].append(str(path))

    if collisions:
        print(
            f"ERROR: {len(collisions)} fasta_id(s) map to more than one sequence; "
            f"the inputs disagree about what these ids mean:",
            file=sys.stderr,
        )
        for name, a, b in collisions[:10]:
            print(f"  {name}: {a[:12]}... vs {b[:12]}...", file=sys.stderr)
        return 1

    store_dir = Path(args.store_dir)
    queue = [
        (h, entry)
        for h, entry in unique.items()
        if args.include_folded or not is_folded(store_dir, h)
    ]
    already = len(unique) - len(queue)

    out_fasta = Path(args.out_fasta)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    # Headers are the hash: the fold driver never needs to know the fasta_ids,
    # which is what keeps the travel bundle independent of the database.
    write_fasta(out_fasta, ((h, entry["sequence"]) for h, entry in queue))

    manifest = {
        "hash_scheme": HASH_SCHEME,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": [str(Path(f)) for f in args.fasta],
        "store_dir": str(store_dir),
        "counts": {
            "records_read": total_records,
            "unique_sequences": len(unique),
            "already_folded": already,
            "queued": len(queue),
            "skipped_by_length": skipped_length,
        },
        "id_to_hash": id_to_hash,
        "sequences": {
            h: {"length": e["length"], "ids": e["ids"], "sources": e["sources"]}
            for h, e in unique.items()
        },
    }
    write_manifest(args.out_manifest, manifest)

    print(f"records read       : {total_records}")
    print(f"unique sequences   : {len(unique)}")
    print(f"already folded     : {already}")
    print(f"queued for folding : {len(queue)}  -> {out_fasta}")
    if skipped_length:
        print(f"skipped by length  : {skipped_length}")
    print(f"manifest           : {args.out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
