#!/usr/bin/env python3
"""
Cache the identity vectors the applicability-domain figure's PID row needs.

All of them use the pinned identity definition in similarity.PID_PARAMS -- the
same --cov-mode 0 / -c 0.8 / -s 7.5 rule that built the 0.7 clusters. Using a
looser rule here would draw a panel whose x-axis is not the quantity the split
was constructed on, and the row would no longer be a check on the split.

Four conditions, three of them the same 337 characterized enzymes measured
under progressively stricter homology control, and the fourth the deployment
population:

  random  -- each characterized enzyme to its nearest *other* characterized
             enzyme, nothing removed. This is what a random CV split leaves in
             training, and it is the reference point for how much the grouped
             split actually costs.
  loogo   -- nearest characterized neighbour outside its own orthogroup
             (leave-one-orthogroup-out), grouped exactly as
             splitters.groups_from_orthogroups does, unassigned enzymes
             singleton rather than pooled under one 'NA'.
  test    -- nearest characterized neighbour outside its own *union* group
             (the pinned LOUGO@70 test condition).
  deploy  -- each uncharacterized BAHD to its nearest characterized enzyme,
             with nothing removed, because at deployment nothing is.

The three characterized conditions are nested by construction -- a union group
contains its orthogroup, which contains the enzyme -- so their distances can
only increase along that order, and the figure reads left to right as a ladder.

A pair that clears no alignment at the pinned coverage has no defined identity.
Those are recorded as NaN with an explicit count rather than silently imputed to
zero: "no homolog at 80% coverage" and "a 0%-identical homolog" are different
statements, and only the first is true of them.

    python code/ml/applicability_pid.py            # writes the default cache
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
# ml.data's own imports (hierarchy, labels) are flat module names, so the package
# directory has to be importable as well as its parent.
sys.path.insert(1, str(REPO_ROOT / "code" / "ml"))

from ml.data import load_orthogroup_map  # noqa: E402
from ml.similarity import (  # noqa: E402
    PID_PARAMS,
    mmseqs_version,
    pairwise_alignment_evidence,
)
from ml.splitters import groups_from_orthogroups  # noqa: E402

DEFAULT_CACHE = REPO_ROOT / "data/ml/applicability_pid.json"


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    name = None
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                name = line[1:].strip().split()[0]
                seqs[name] = []
            elif name is not None:
                seqs[name].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--characterized-fasta",
                   default=REPO_ROOT / "data/database/BAHDv8.pfam.fa", type=Path)
    p.add_argument("--uncharacterized-fasta",
                   default=REPO_ROOT / "data/orthology/unchar_BAHD.fa", type=Path)
    p.add_argument("--run-dir", type=Path,
                   default=REPO_ROOT / "data/ml/results/8fb217da69cb",
                   help="supplies the persisted union groups")
    p.add_argument("--og-db", type=Path,
                   default=REPO_ROOT / "data/database/BAHDv8.pfam.og.json",
                   help="OG-annotated snapshot, for the leave-one-OG-out arm")
    p.add_argument("--output", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--threads", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    char = read_fasta(args.characterized_fasta)
    unchar = read_fasta(args.uncharacterized_fasta)

    with open(args.run_dir / "groups.tsv", newline="", encoding="utf-8") as handle:
        group_of = {r["enzyme_id"]: r["group"]
                    for r in csv.DictReader(handle, delimiter="\t")}
    missing = set(group_of) - set(char)
    if missing:
        raise SystemExit(f"{len(missing)} grouped enzyme(s) absent from the fasta")

    # Leave-one-OG-out keys, built by the splitter's own function rather than
    # from the raw map, so an enzyme with no OG assignment is its own singleton
    # here exactly as it is in a real LOOGO fold.
    ids = list(group_of)
    og_map = load_orthogroup_map(args.og_db)
    og_of = dict(zip(ids, groups_from_orthogroups(
        ids, [og_map.get(i, "NA") for i in ids])))

    print(f"characterized {len(char)}  uncharacterized {len(unchar)}", flush=True)

    print("characterized vs characterized (three removal rules) ...", flush=True)
    ev = pairwise_alignment_evidence(char, char, threads=args.threads,
                                     max_seqs=len(char) + 50)
    # One search, three filters. The pair scan is over the same evidence for all
    # three conditions, which is what makes them exactly comparable: any
    # difference between the curves is the removal rule and nothing else.
    random_: dict[str, float] = {}
    loogo: dict[str, float] = {}
    test: dict[str, float] = {}
    for (q, t), row in ev.items():
        if q == t or q not in group_of or t not in group_of:
            continue
        pid = row["identity"]
        if pid > random_.get(q, -1.0):
            random_[q] = pid
        if og_of[q] != og_of[t] and pid > loogo.get(q, -1.0):
            loogo[q] = pid
        if group_of[q] != group_of[t] and pid > test.get(q, -1.0):
            test[q] = pid

    print("deployment: uncharacterized vs characterized ...", flush=True)
    ev = pairwise_alignment_evidence(unchar, char, threads=args.threads,
                                     max_seqs=len(char) + 50)
    deploy: dict[str, float] = {}
    for (q, t), row in ev.items():
        if row["identity"] > deploy.get(q, -1.0):
            deploy[q] = row["identity"]

    payload = {
        "pid_params": dict(PID_PARAMS),
        "mmseqs_version": mmseqs_version(),
        "identity_definition": (
            "mmseqs2 fident, bidirectional coverage >= "
            f"{PID_PARAMS['coverage']:.0%} (--cov-mode 0); identical to the rule "
            "that built the 0.7 clusters"
        ),
        "characterized_fasta": str(args.characterized_fasta),
        "uncharacterized_fasta": str(args.uncharacterized_fasta),
        "run_dir": str(args.run_dir),
        "og_db": str(args.og_db),
        "n_og_groups": len(set(og_of.values())),
        "n_union_groups": len(set(group_of.values())),
        "random": {k: random_.get(k) for k in group_of},
        "loogo": {k: loogo.get(k) for k in group_of},
        "test": {k: test.get(k) for k in group_of},
        "deploy": {k: deploy.get(k) for k in unchar},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    for label, values, total in (("random", random_, len(group_of)),
                                 ("loogo", loogo, len(group_of)),
                                 ("test", test, len(group_of)),
                                 ("deploy", deploy, len(unchar))):
        arr = np.array(list(values.values()))
        print(f"{label:7s} {len(arr)}/{total} with a hit "
              f"({total - len(arr)} none at {PID_PARAMS['coverage']:.0%} coverage)"
              f"   median {np.median(arr):.3f}  max {arr.max():.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
