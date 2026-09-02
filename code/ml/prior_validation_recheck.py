#!/usr/bin/env python3
"""Would unbounded similarity transfer have made the same calls on the
previously validated enzymes?

The published FuncPred-OG validation selected its candidates under the
orthogroup bound: a query was mapped to a reference-anchored OG, and the
characterized enzymes *in that OG* were returned as the ranked evidence.  The
revision's matched contrast finds that the bound does not improve transfer, so a
fair question is whether demoting it would have changed those published calls.

This script answers that question retrospectively.  It does **not** revisit how
the candidates were chosen -- they were chosen under the prior study's
assumption, which is a fact about the timeline and is not editable.  It asks the
narrow question: for each already-validated query, is the globally nearest
characterized donor the same enzyme (or does it carry the same labels) as the
nearest *same-OG* characterized donor?

Two readouts, matching the two the charter declares for transfer:

* **best-enzyme** -- the single highest-identity eligible donor and its labels.
  This is the readout the deployed FuncPred-OG page actually shows.
* **labelwise nearest-positive** -- per label, the highest identity among
  eligible donors carrying it; the top-scoring label per level is reported.
  This is the continuous rule the charter uses for the matched comparison.

An arm abstains when no eligible donor clears the pinned coverage floor.
Abstention is a coverage outcome, not a wrong label.

Outputs
-------
data/ml/eval/prior_validation_recheck.tsv
    One row per query and arm.
data/ml/eval/prior_validation_recheck.json
    Per-query detail, the observed activity each call is checked against, and
    full provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_dataset, load_fasta  # noqa: E402
from provenance import write_json  # noqa: E402
from similarity import pairwise_alignment_evidence, provenance  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

DB_PATH = REPO / "data/database/BAHDv8.pfam.og.json"
CHAR_FASTA = REPO / "data/database/BAHDv8.pfam.fa"
REF_FASTA = REPO / "data/orthology/unchar_BAHD.fa"
OG_JSON = REPO / "data/orthology/BAHDv8_OG.json"
ASSAY_FASTA = REPO / "data/phylo/BAHDv8_XYchar/assay_sequences.fa"

OUT_TSV = REPO / "data/ml/eval/prior_validation_recheck.tsv"
OUT_JSON = REPO / "data/ml/eval/prior_validation_recheck.json"

# The four enzymes the preprint reports as validating OG-derived predictions.
# `observed` records what the assay or the subsequent literature actually found,
# so a reproduced call can be checked against the activity rather than against
# the other arm alone.
QUERIES = [
    {
        "query_id": "Slyc_Solyc12g010980.2.1",
        "name": "SlSpmHT",
        "source": "assayed in this work",
        "observed": "spermine + feruloyl-CoA; weak spermidine activity",
        "published_basis": (
            "same OG as best BLAST hit SrSpmHT (AMB21755.1) at 70.6% identity"
        ),
    },
    {
        "query_id": "Zmay_GRMZM2G095327",
        "name": "ZmPHT",
        "source": "assayed in this work",
        "observed": "feruloyl-CoA + agmatine and putrescine",
        "published_basis": "FuncPred-OG prediction",
    },
    {
        "query_id": "Slyc_Solyc02g093180.3.1",
        "name": "Solyc02g093180",
        "source": "validated by others after prediction",
        "observed": "isochorismoyl-L-glutamate (as for Atha_EPS1)",
        "published_basis": (
            "maps to an OG containing Atha_EPS1, Amem_AT7-3, Lsat_BOS, Hpol_BAHD3"
        ),
    },
    {
        "query_id": "OsBEBT_Os10G35950",
        "name": "OsBEBT",
        "source": "validated by others after prediction",
        "observed": "benzyl alcohol + benzoyl-CoA",
        "published_basis": "maps to an OG with similar activities",
        # The 85-proteome reference set carries RAP-DB rice identifiers, so the
        # MSU locus in the preprint does not resolve there. This is the
        # translated ORF of the codon-optimized construct that was synthesized
        # and cloned (author-supplied, 2026-08-12): 1428 nt, single ORF, no
        # internal stop, 475 aa, HXXXD and DFGWG both present.
        "sequence": (
            "MAGSTAAALKFTVRRKPAELVAPAGPTPRELKKLSDIDDQDGLRFHIPVIQFYRRSAAMGG"
            "RDPAPVIRAAVARALVSYYPFAGRLRELEGRKLAVDCTGEGVLFIEADADVRLEHFGGALQ"
            "PPFPCLEELVFDVPGSSEVLGSPLLLFQVTRLACGGFILAVRLHHTMADAQGLVQFLGAVA"
            "EMARGGAAAAPSVAPVWGREMLEARSPPRPAFAHREYDEVPDTKGTIIPLDDMAHRSFFFG"
            "AREVAAVRSHLAPGIRERATTFEVLTGCLWRCRTAALAPDDDEVMRMICIVNARGGGKSGG"
            "GAGMIPEGYYGNAFAFPVAVATAGELRARPLGYAVELVRAAKGEVSVEYMRSVADLMVQRG"
            "RPHFTVVRAYLVSDVTKAGFGDLDFGWGKPAYGGPAKGGVGAIPGVASFLIPFKNAKGEDG"
            "IVVPMCLPGPAMDKFVEEMGKLMKPAAAATAATRQQPADMFAMIKSAL"
        ),
        "sequence_provenance": (
            "translated from the author-supplied codon-optimized construct, "
            "2026-08-12; the synthesized construct is not the native rice CDS, "
            "so the protein is the comparable unit"
        ),
    },
]


def load_og_map() -> Dict[str, str]:
    payload = json.loads(OG_JSON.read_text())
    return {k: v["OG"] for k, v in payload["og_map"].items() if v.get("OG")}


def query_sequences() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (sequences found, note per query id that was not found)."""
    pool: Dict[str, str] = {}
    pool.update(load_fasta(ASSAY_FASTA))
    pool.update(load_fasta(REF_FASTA))

    found: Dict[str, str] = {}
    missing: Dict[str, str] = {}
    for spec in QUERIES:
        qid = spec["query_id"]
        if spec.get("sequence"):
            found[qid] = spec["sequence"]
        elif qid in pool:
            found[qid] = pool[qid]
        else:
            missing[qid] = (
                "sequence not present in the reference proteome set or the assay "
                "FASTA under this identifier; the preprint cites an MSU locus ID "
                "that the 85-proteome reference set does not carry"
            )
    return found, missing


def best_hits(
    evidence: Dict[Tuple[str, str], Dict[str, float]], query_id: str
) -> List[Tuple[str, float]]:
    """Eligible donors for one query, ranked by pinned identity, best first."""
    rows = [
        (target, float(row["identity"]))
        for (q, target), row in evidence.items()
        if q == query_id
    ]
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows


def labels_of(space, enzyme_index: int, level: Optional[str] = None) -> List[str]:
    row = space.Y[enzyme_index]
    out = []
    for j in np.flatnonzero(row):
        if level is None or space.levels[j] == level:
            out.append(space.node_names[j])
    return sorted(out)


def labelwise_top(
    space, ranked: List[Tuple[str, float]], index_of: Dict[str, int], level: str
) -> Tuple[Optional[str], float]:
    """Top label at one level under the labelwise nearest-positive rule."""
    mask = space.level_mask(level)
    scores = np.zeros(space.n_nodes, dtype=float)
    for donor, pid in ranked:
        row = space.Y[index_of[donor]]
        scores = np.maximum(scores, np.where(row > 0, pid, 0.0))
    scores = np.where(mask, scores, 0.0)
    if not scores.any():
        return None, 0.0
    j = int(np.argmax(scores))
    return space.node_names[j], float(scores[j])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    og_map = load_og_map()
    dataset = load_dataset(
        DB_PATH,
        CHAR_FASTA,
        orthogroup_map=og_map,
        apply_floor=False,
        holdout="include",
    )
    char_seqs = {eid: dataset.sequences[eid] for eid in dataset.enzyme_ids}
    index_of = {eid: i for i, eid in enumerate(dataset.enzyme_ids)}
    char_og = {
        eid: (dataset.orthogroups[i] if dataset.orthogroups else None)
        for i, eid in enumerate(dataset.enzyme_ids)
    }

    queries, missing = query_sequences()
    if not queries:
        raise SystemExit("No query sequences resolved; nothing to check.")

    # Guard against a query that has since entered the characterized set: an
    # identical sequence there would make the query its own donor.
    char_by_seq = {seq: eid for eid, seq in char_seqs.items()}
    self_donor = {
        qid: char_by_seq[seq] for qid, seq in queries.items() if seq in char_by_seq
    }

    q_to_c = pairwise_alignment_evidence(
        queries, char_seqs, threads=args.threads
    )
    q_to_r = pairwise_alignment_evidence(
        queries,
        {k: v for k, v in load_fasta(REF_FASTA).items() if k not in queries},
        threads=args.threads,
    )

    rows: List[Dict[str, object]] = []
    detail: Dict[str, object] = {}

    for spec in QUERIES:
        qid = spec["query_id"]
        if qid not in queries:
            detail[qid] = {**spec, "status": "unresolved", "reason": missing[qid]}
            continue

        # Reference-anchored OG: the map when the query is itself a reference
        # protein, otherwise the OG of its best reference hit (q -> R -> OG).
        ref_route = None
        if qid in og_map:
            query_og = og_map[qid]
            og_basis = "query is a reference protein; OG read from the map"
        else:
            ref_ranked = best_hits(q_to_r, qid)
            ref_route = [
                {"target": t, "identity": pid, "og": og_map.get(t)}
                for t, pid in ref_ranked[:5]
            ]
            query_og = next(
                (og_map[t] for t, _ in ref_ranked if t in og_map), None
            )
            og_basis = "q -> R -> OG from the best assigned reference hit"

        ranked = [
            (t, pid)
            for t, pid in best_hits(q_to_c, qid)
            if t != self_donor.get(qid)
        ]
        bounded = [
            (t, pid) for t, pid in ranked if query_og and char_og.get(t) == query_og
        ]

        arms = {"unbounded": ranked, "og_bounded": bounded}
        per_arm = {}
        for arm, eligible in arms.items():
            if not eligible:
                per_arm[arm] = {"abstained": True}
                rows.append(
                    {
                        "query": qid,
                        "name": spec["name"],
                        "arm": arm,
                        "best_donor": "",
                        "best_pid": "",
                        "best_donor_og": "",
                        "donor_type": "",
                        "pathway": "",
                        "superclass": "",
                        "class": "",
                        "abstained": True,
                    }
                )
                continue
            top_donor, top_pid = eligible[0]
            di = index_of[top_donor]
            entry = {
                "abstained": False,
                "n_eligible": len(eligible),
                "best_donor": top_donor,
                "best_pid": top_pid,
                "best_donor_og": char_og.get(top_donor),
                "best_donor_labels": {
                    "donor": labels_of(dataset.donor, di),
                    "pathway": labels_of(dataset.acceptor, di, "pathway"),
                    "superclass": labels_of(dataset.acceptor, di, "superclass"),
                    "class": labels_of(dataset.acceptor, di, "class"),
                },
                "labelwise_top": {
                    level: labelwise_top(
                        dataset.acceptor if level != "donor" else dataset.donor,
                        eligible,
                        index_of,
                        level,
                    )
                    for level in ("donor", "pathway", "superclass", "class")
                },
                "top5": [
                    {"donor": t, "identity": p, "og": char_og.get(t)}
                    for t, p in eligible[:5]
                ],
            }
            per_arm[arm] = entry
            rows.append(
                {
                    "query": qid,
                    "name": spec["name"],
                    "arm": arm,
                    "best_donor": top_donor,
                    "best_pid": round(top_pid, 4),
                    "best_donor_og": char_og.get(top_donor) or "",
                    "donor_type": ";".join(entry["best_donor_labels"]["donor"]),
                    "pathway": ";".join(entry["best_donor_labels"]["pathway"]),
                    "superclass": ";".join(entry["best_donor_labels"]["superclass"]),
                    "class": ";".join(entry["best_donor_labels"]["class"]),
                    "abstained": False,
                }
            )

        agree = None
        if not per_arm["unbounded"].get("abstained") and not per_arm[
            "og_bounded"
        ].get("abstained"):
            agree = {
                "same_best_donor": per_arm["unbounded"]["best_donor"]
                == per_arm["og_bounded"]["best_donor"],
                "same_best_donor_labels": per_arm["unbounded"]["best_donor_labels"]
                == per_arm["og_bounded"]["best_donor_labels"],
                "same_labelwise_top": {
                    level: per_arm["unbounded"]["labelwise_top"][level][0]
                    == per_arm["og_bounded"]["labelwise_top"][level][0]
                    for level in ("donor", "pathway", "superclass", "class")
                },
            }

        detail[qid] = {
            **spec,
            "status": "checked",
            "query_og": query_og,
            "og_basis": og_basis,
            "reference_route_top5": ref_route,
            "self_donor_masked": self_donor.get(qid),
            "arms": per_arm,
            "agreement": agree,
        }

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "query",
        "name",
        "arm",
        "best_donor",
        "best_pid",
        "best_donor_og",
        "donor_type",
        "pathway",
        "superclass",
        "class",
        "abstained",
    ]
    with OUT_TSV.open("w") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(k, "")) for k in header) + "\n")

    write_json(
        {
            "question": (
                "Would unbounded similarity transfer have reproduced the "
                "published FuncPred-OG calls on the already-validated enzymes?"
            ),
            "scope": (
                "Retrospective check on already-published calls. It does not "
                "revisit how those candidates were selected: they were chosen "
                "under the prior study's within-OG transfer assumption, which "
                "the revision tests rather than edits."
            ),
            "identity_params": provenance(),
            "dataset": dataset.provenance(),
            "characterized_fasta": str(CHAR_FASTA),
            "reference_fasta": str(REF_FASTA),
            "og_source": str(OG_JSON),
            "queries": detail,
        },
        OUT_JSON,
    )
    print(f"wrote {OUT_TSV}")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
