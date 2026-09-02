#!/usr/bin/env python3
"""Stratify matched structure gains by precomputed sequence/structure novelty."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code/ml"))

from metrics import aggregate_over_columns  # noqa: E402
from paired_bootstrap import load_scores, require_matched  # noqa: E402
from provenance import config_hash, write_json  # noqa: E402
from run import load_config  # noqa: E402
from structure_matrix import (  # noqa: E402
    ACTIVE_LINEAR_CONFIGS,
    ACTIVE_LINEAR_CONTRASTS,
)


def metrics(scores: Dict[str, Any], mask: np.ndarray, task: str) -> Dict[str, Any]:
    names = scores["node_names"]
    selections = {"all": list(range(len(names)))}
    if task == "acceptor":
        selections = {
            level: [j for j, name in enumerate(names) if name.startswith(level + "::")]
            for level in ("class", "superclass", "pathway")
        }
    return {
        name: aggregate_over_columns(
            scores["y_true"][mask], scores["y_score"][mask], names, columns
        )
        for name, columns in selections.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/joint_sequence_structure_similarity.tsv",
    )
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "data/ml/results")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "data/ml/eval/structure_stratified.json"
    )
    args = parser.parse_args()

    with args.profile.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    profile = {row["enzyme_id"]: row for row in rows}

    config_paths = ACTIVE_LINEAR_CONFIGS
    dirs = {
        name: args.results_root / config_hash(load_config(path))
        for name, path in config_paths.items()
    }

    report: Dict[str, Any] = {
        "strata_source": str(args.profile.relative_to(REPO_ROOT)),
        "note": (
            "Strata were computed label-blind before classifier outcomes. Small "
            "strata are exploratory and are reported with n; no stratum is a new "
            "selection criterion."
        ),
        "contrasts": {},
    }
    for contrast, arm_a, arm_b in ACTIVE_LINEAR_CONTRASTS:
        report["contrasts"][contrast] = {}
        for task in ("donor", "acceptor"):
            a_path = dirs[arm_a] / f"predictions_{task}.npz"
            b_path = dirs[arm_b] / f"predictions_{task}.npz"
            a = load_scores(a_path)
            b = load_scores(b_path)
            require_matched(a, b, a_path, b_path)
            missing = [enzyme for enzyme in a["enzyme_ids"] if enzyme not in profile]
            if missing:
                raise SystemExit(f"profile lacks {len(missing)} enzymes, e.g. {missing[:3]}")

            seq_bins = np.array([profile[e]["sequence_identity_bin"] for e in a["enzyme_ids"]])
            struct_q = np.array([profile[e]["foldseek_lddt_quartile"] for e in a["enzyme_ids"]])
            masks = {
                "all": np.ones(len(seq_bins), dtype=bool),
                "sequence_no_alignment_or_le_0.4": np.isin(
                    seq_bins, ["no_alignment", "low_le_0.4"]
                ),
                "sequence_0.4_to_0.7": seq_bins == "mid_0.4_0.7",
                **{f"foldseek_{q}": struct_q == q for q in ("q1", "q2", "q3", "q4")},
                "low_sequence_high_structure": np.isin(
                    seq_bins, ["no_alignment", "low_le_0.4"]
                ) & (struct_q == "q4"),
            }
            strata: Dict[str, Any] = {}
            for name, mask in masks.items():
                a_metrics = metrics(a, mask, task)
                b_metrics = metrics(b, mask, task)
                deltas: Dict[str, Any] = {}
                for level in a_metrics:
                    a_value = a_metrics[level].get("macro_aupr")
                    b_value = b_metrics[level].get("macro_aupr")
                    deltas[level] = (
                        None if a_value is None or b_value is None else a_value - b_value
                    )
                strata[name] = {
                    "n_enzymes": int(mask.sum()),
                    "arm_a": a_metrics,
                    "arm_b": b_metrics,
                    "macro_aupr_delta_a_minus_b": deltas,
                }
            report["contrasts"][contrast][task] = strata

    write_json(report, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
