#!/usr/bin/env python3
"""
Summarize uncharacterized BAHD donor predictions by phylogenetic clade.

The clade mapping mirrors code/viz/plot_pca_from_cache.py for
pca_esmc_unchar_clades_grid.pdf: OG-to-clade labels are joined to uncharacterized
OG members, then filtered to the ESMC feature-cache sequence IDs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN_DIR = REPO_ROOT / "data/ml/results/v12/20260318_174804"
COMBO_COLUMNS = ("aromatic_only", "aliphatic_only", "both", "neither")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unchar-feature-cache",
        type=Path,
        default=REPO_ROOT / "data/ml/prediction/unchar_BAHD_features.pt",
        help="Uncharacterized BAHD feature cache used by the PCA figure.",
    )
    parser.add_argument(
        "--feature-variant",
        default="esmc_seq_embed",
        help="Feature-cache variant to match to the PCA figure.",
    )
    parser.add_argument(
        "--orthology-db",
        type=Path,
        default=REPO_ROOT / "data/orthology/BAHDv8_OG.json",
        help="Orthology JSON containing uncharacterized OG members.",
    )
    parser.add_argument(
        "--og-clade-labels",
        type=Path,
        default=REPO_ROOT / "data/phylo/iTOL_tree_annotation/BAHDv8_og_to_clade_labels.tsv",
        help="TSV with OG, optional subclade, and clade label columns.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=REPO_ROOT / "data/ml/prediction/unchar_BAHD_predictions_all_species_esmc_seq_embed.tsv",
        help="Uncharacterized prediction TSV with donor aromatic/aliphatic rows.",
    )
    parser.add_argument(
        "--mode-alias",
        default="esmc_seq_embed",
        help="Prediction mode_alias to summarize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RUN_DIR
        / "results/_from_cache/unchar_bahd_clade_donor_prediction_summary.tsv",
        help="Output clade summary TSV.",
    )
    return parser.parse_args()


def load_feature_cache_ids(path: Path, variant: str) -> list[str]:
    cache: dict[str, Any] = torch.load(path, map_location="cpu")
    ids_by_variant = cache.get("structure_embedding_fasta_ids_by_variant") or {}
    fasta_ids = ids_by_variant.get(variant) or cache.get("fasta_ids") or []
    return [str(fasta_id) for fasta_id in fasta_ids]


def load_og_to_clade(path: Path) -> dict[str, str]:
    og_to_clade: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 3:
                continue
            og = row[0].strip()
            clade = row[2].strip()
            if og and clade:
                og_to_clade[og] = clade
    return og_to_clade


def build_seq_to_clade(
    *,
    orthology_db_path: Path,
    og_to_clade: dict[str, str],
    allowed_ids: set[str],
) -> dict[str, dict[str, str]]:
    with orthology_db_path.open("r", encoding="utf-8") as handle:
        og_db = json.load(handle)
    orthogroups = og_db.get("orthogroups") or {}
    seq_to_info: dict[str, dict[str, str]] = {}
    for og, clade in og_to_clade.items():
        entry = orthogroups.get(og) or {}
        for seq_id_raw in entry.get("unchar_enz") or []:
            seq_id = str(seq_id_raw)
            if seq_id in allowed_ids:
                seq_to_info[seq_id] = {"og": og, "clade": clade}
    return seq_to_info


def load_donor_calls(
    *,
    predictions_path: Path,
    mode_alias: str,
    seq_to_clade: dict[str, dict[str, str]],
) -> dict[str, dict[str, int]]:
    donor_calls: dict[str, dict[str, int]] = defaultdict(dict)
    with predictions_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row.get("mode_alias") != mode_alias or row.get("task") != "donor":
                continue
            label = row.get("label")
            fasta_id = row.get("fasta_id")
            if label not in {"aromatic", "aliphatic"} or fasta_id not in seq_to_clade:
                continue
            donor_calls[fasta_id][label] = int(row.get("predicted_positive") or 0)
    return donor_calls


def combo_from_calls(calls: dict[str, int]) -> str | None:
    if set(calls) != {"aromatic", "aliphatic"}:
        return None
    aromatic = calls["aromatic"] == 1
    aliphatic = calls["aliphatic"] == 1
    if aromatic and aliphatic:
        return "both"
    if aromatic:
        return "aromatic_only"
    if aliphatic:
        return "aliphatic_only"
    return "neither"


def clade_sort_key(clade: str) -> tuple[int, str]:
    try:
        return int(clade.split("_", 1)[1]), clade
    except (IndexError, ValueError):
        return 10**9, clade


def main() -> None:
    args = parse_args()

    feature_ids = load_feature_cache_ids(args.unchar_feature_cache, args.feature_variant)
    seq_to_clade = build_seq_to_clade(
        orthology_db_path=args.orthology_db,
        og_to_clade=load_og_to_clade(args.og_clade_labels),
        allowed_ids=set(feature_ids),
    )
    donor_calls = load_donor_calls(
        predictions_path=args.predictions,
        mode_alias=args.mode_alias,
        seq_to_clade=seq_to_clade,
    )

    summary: dict[str, dict[str, int]] = defaultdict(lambda: {combo: 0 for combo in COMBO_COLUMNS})
    missing_complete_calls = 0
    for fasta_id, info in seq_to_clade.items():
        combo = combo_from_calls(donor_calls.get(fasta_id, {}))
        if combo is None:
            missing_complete_calls += 1
            continue
        summary[info["clade"]][combo] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "clade",
        "total_count",
        "aromatic_only_count",
        "aliphatic_only_count",
        "both_count",
        "neither_count",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        for clade in sorted(summary, key=clade_sort_key):
            counts = summary[clade]
            row = {
                "clade": clade,
                "total_count": sum(counts.values()),
                "aromatic_only_count": counts["aromatic_only"],
                "aliphatic_only_count": counts["aliphatic_only"],
                "both_count": counts["both"],
                "neither_count": counts["neither"],
            }
            writer.writerow(row)

    print(f"Wrote {args.output}")
    print(f"Feature-cache IDs: {len(feature_ids)}")
    print(f"Clade-mapped figure sequences: {len(seq_to_clade)}")
    print(f"Sequences missing complete donor calls: {missing_complete_calls}")


if __name__ == "__main__":
    main()
