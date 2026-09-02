#!/usr/bin/env python3
"""Profile nearest training sequence and structure similarity on frozen groups.

This artifact is label-blind. It identifies the deployment strata in which
structure can add evidence beyond sequence and fixes their membership before
the ESM3 comparison is interpreted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from data import load_dataset, load_orthogroup_map
from provenance import write_json, write_rows_tsv
from structure_transfer_baseline import load_groups
from transfer_baseline import donor_mask, identity_matrix


REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--out", required=True, help="Output path stem.")
    parser.add_argument("--db", default=str(REPO_ROOT / "data/database/BAHDv8.pfam.json"))
    parser.add_argument("--fasta", default=str(REPO_ROOT / "data/database/BAHDv8.pfam.fa"))
    parser.add_argument("--og-db", default=str(REPO_ROOT / "data/database/BAHDv8.pfam.og.json"))
    args = parser.parse_args()

    dataset = load_dataset(
        args.db,
        args.fasta,
        min_positives=5,
        holdout="include",
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    groups = load_groups(Path(args.groups), dataset.enzyme_ids)
    with np.load(args.matrix, allow_pickle=True) as payload:
        matrix_ids = [str(value) for value in payload["enzyme_ids"]]
        structure = np.asarray(payload["lddt"], dtype=float)
    if set(matrix_ids) != set(dataset.enzyme_ids):
        raise SystemExit("Structure matrix population does not match the ML dataset.")
    index = {enzyme_id: i for i, enzyme_id in enumerate(matrix_ids)}
    order = np.asarray([index[enzyme_id] for enzyme_id in dataset.enzyme_ids])
    structure = structure[np.ix_(order, order)]
    sequence = identity_matrix(dataset.sequences, dataset.enzyme_ids)
    allowed = donor_mask(groups)

    sequence_allowed = np.where(allowed, sequence, -1.0)
    structure_allowed = np.where(allowed, structure, -1.0)
    seq_donor = sequence_allowed.argmax(axis=1)
    struct_donor = structure_allowed.argmax(axis=1)
    max_sequence = sequence_allowed[np.arange(dataset.n), seq_donor]
    max_structure = structure_allowed[np.arange(dataset.n), struct_donor]
    if np.any(max_structure < 0):
        raise SystemExit("At least one enzyme has no allowed structural donor.")

    q25, q50, q75 = np.quantile(max_structure, [0.25, 0.5, 0.75])

    def sequence_bin(value: float) -> str:
        if value < 0:
            return "no_alignment"
        return "low_le_0.4" if value <= 0.4 else "mid_0.4_0.7" if value <= 0.7 else "high_gt_0.7"

    def structure_bin(value: float) -> str:
        if value <= q25:
            return "q1"
        if value <= q50:
            return "q2"
        if value <= q75:
            return "q3"
        return "q4"

    rows = []
    for i, enzyme_id in enumerate(dataset.enzyme_ids):
        rows.append({
            "enzyme_id": enzyme_id,
            "group": str(groups[i]),
            "max_training_sequence_identity": float(max_sequence[i]),
            "sequence_identity_bin": sequence_bin(float(max_sequence[i])),
            "nearest_sequence_id": (
                dataset.enzyme_ids[int(seq_donor[i])] if max_sequence[i] >= 0 else ""
            ),
            "max_training_foldseek_lddt": float(max_structure[i]),
            "foldseek_lddt_quartile": structure_bin(float(max_structure[i])),
            "nearest_structure_id": dataset.enzyme_ids[int(struct_donor[i])],
            "same_nearest_donor": (
                bool(seq_donor[i] == struct_donor[i]) if max_sequence[i] >= 0 else ""
            ),
        })
    out = Path(args.out)
    write_rows_tsv(rows, out.with_suffix(".tsv"))
    aligned = max_sequence >= 0
    rho, p_value = spearmanr(max_sequence[aligned], max_structure[aligned])
    summary = {
        "n_enzymes": dataset.n,
        "groups": str(args.groups),
        "structure_matrix": str(args.matrix),
        "spearman_sequence_vs_structure": {"rho": float(rho), "p_value": float(p_value)},
        "same_nearest_donor_fraction_among_sequence_aligned": float(
            np.mean(seq_donor[aligned] == struct_donor[aligned])
        ),
        "structure_lddt_quartile_boundaries": {
            "q25": float(q25), "q50": float(q50), "q75": float(q75)
        },
        "sequence_identity_bins": {
            label: sum(row["sequence_identity_bin"] == label for row in rows)
            for label in ("no_alignment", "low_le_0.4", "mid_0.4_0.7", "high_gt_0.7")
        },
        "joint_bin_counts": {
            f"{seq_bin}|{struct_bin}": sum(
                row["sequence_identity_bin"] == seq_bin
                and row["foldseek_lddt_quartile"] == struct_bin
                for row in rows
            )
            for seq_bin in ("no_alignment", "low_le_0.4", "mid_0.4_0.7", "high_gt_0.7")
            for struct_bin in ("q1", "q2", "q3", "q4")
        },
    }
    write_json(summary, out.with_suffix(".json"))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
