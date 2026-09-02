#!/usr/bin/env python3
"""Pairwise-identity nearest-neighbor label overlap in the reference database.

This is a set-based companion to ``transfer_ladder_panel.py``.  The ladder's
primary estimand is labelwise nearest-positive macro-AUPR, which is continuous
and therefore cannot be drawn as a Venn diagram without choosing a threshold.
Here each characterized entry is paired with its highest-identity eligible
neighbor, either within its OG or without an OG bound.  A Venn region then
counts known enzyme-label associations shared with the within-OG neighbor, the
unrestricted neighbor, or both.  This is a descriptive property of the
database rather than an independent predictive validation.

The database population and node floor are identical to the node-matched
transfer ladder (337 entries; 34 Class, 21 Superclass, 7 Pathway, and 2 donor
nodes).  The four regions partition the known query-label associations by
whether each label is also present in either nearest neighbor.  The emitted
tables retain the prediction-oriented diagnostics used by the companion
analysis, but those are not the claim made by this figure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from math import acos, pi, sqrt
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

VIZ_DIR = MODULE_DIR.parent / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

import palette as P  # noqa: E402
import similarity  # noqa: E402
from data import apply_group_support_floor, load_dataset, load_orthogroup_map  # noqa: E402
from transfer_baseline import best_hit_transfer, identity_matrix  # noqa: E402
from transfer_ladder_panel import exclusion_mask, load_groups, same_group_mask  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_GROUPS = REPO_ROOT / "data/ml/results/3c69acd2cc96/groups.tsv"
DEFAULT_OUTPUT = REPO_ROOT / "data/ml/eval/og_transfer_true_positive_overlap"
DEFAULT_FIGURE = REPO_ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded/og_transfer_true_positive_overlap"

ENDPOINTS = (
    ("class", "Class", "acceptor"),
    ("superclass", "Superclass", "acceptor"),
    ("pathway", "Pathway", "acceptor"),
    ("donor", "Donor type", "donor"),
)
ARM_KEYS = ("within_og", "unrestricted")
ARM_LABELS = {
    "within_og": "Within-OG neighbor",
    "unrestricted": "Unrestricted neighbor",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument("--og-db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-prefix", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def endpoint_columns(node_names: Sequence[str], endpoint: str) -> np.ndarray:
    if endpoint == "donor":
        return np.arange(len(node_names), dtype=int)
    prefix = endpoint + "::"
    return np.asarray(
        [j for j, name in enumerate(node_names) if str(name).startswith(prefix)],
        dtype=int,
    )


def association_set(
    matrix: np.ndarray,
    enzyme_ids: Sequence[str],
    node_names: Sequence[str],
) -> set[tuple[str, str]]:
    rows, columns = np.where(matrix.astype(bool))
    return {(str(enzyme_ids[i]), str(node_names[j])) for i, j in zip(rows, columns)}


def arm_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    covered: np.ndarray,
) -> Dict[str, Any]:
    tp = int(np.sum((truth == 1) & (prediction == 1) & covered[:, None]))
    fp = int(np.sum((truth == 0) & (prediction == 1) & covered[:, None]))
    fn = int(np.sum((truth == 1) & ~((prediction == 1) & covered[:, None])))
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    exact = covered & np.all(prediction == truth, axis=1)
    any_correct = covered & np.any((prediction == 1) & (truth == 1), axis=1)
    return {
        "n_covered": int(covered.sum()),
        "coverage": float(covered.mean()),
        "true_positive_associations": tp,
        "false_positive_associations": fp,
        "false_negative_associations": fn,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1(precision, recall),
        "exact_label_set_matches": int(exact.sum()),
        "exact_label_set_match_fraction_all_queries": float(exact.mean()),
        "queries_with_any_correct_label": int(any_correct.sum()),
        "queries_with_any_correct_label_fraction_all_queries": float(any_correct.mean()),
    }


def circle_intersection_area(r1: float, r2: float, distance: float) -> float:
    """Area shared by two circles, including disjoint and nested limits."""
    if distance >= r1 + r2:
        return 0.0
    if distance <= abs(r1 - r2):
        return pi * min(r1, r2) ** 2
    term = max(
        0.0,
        (-distance + r1 + r2)
        * (distance + r1 - r2)
        * (distance - r1 + r2)
        * (distance + r1 + r2),
    )
    return (
        r1**2 * acos((distance**2 + r1**2 - r2**2) / (2 * distance * r1))
        + r2**2 * acos((distance**2 + r2**2 - r1**2) / (2 * distance * r2))
        - 0.5 * sqrt(term)
    )


def proportional_circle_geometry(
    left_only_area: float,
    shared_area: float,
    right_only_area: float,
    area_scale: float,
) -> tuple[float, float, float]:
    """Return radii and separation matching three requested display areas."""
    r_left = sqrt((left_only_area + shared_area) / pi) * area_scale
    r_right = sqrt((right_only_area + shared_area) / pi) * area_scale
    target = shared_area * area_scale**2
    lower = abs(r_left - r_right)
    upper = r_left + r_right
    if np.isclose(target, pi * min(r_left, r_right) ** 2):
        return r_left, r_right, lower
    for _ in range(80):
        midpoint = (lower + upper) / 2
        if circle_intersection_area(r_left, r_right, midpoint) > target:
            lower = midpoint
        else:
            upper = midpoint
    return r_left, r_right, (lower + upper) / 2


def draw_venn_panel(
    ax: plt.Axes,
    row: Mapping[str, Any],
    colors: Sequence[str],
    area_scale: float,
) -> None:
    left_only = int(row["within_og_only"])
    shared = int(row["shared"])
    right_only = int(row["unrestricted_only"])
    neither = int(row["neither"])
    left_only_area = sqrt(left_only)
    shared_area = sqrt(shared)
    right_only_area = sqrt(right_only)
    neither_area = sqrt(neither)
    r_left, r_right, separation = proportional_circle_geometry(
        left_only_area, shared_area, right_only_area, area_scale
    )
    pair_center = (0.34, 0.53)
    left_center = (pair_center[0] - separation / 2, pair_center[1])
    right_center = (pair_center[0] + separation / 2, pair_center[1])

    for center, radius, color in zip(
        (left_center, right_center), (r_left, r_right), colors
    ):
        ax.add_patch(
            Circle(
                center,
                radius,
                facecolor=color,
                edgecolor=P.INK,
                linewidth=1.1,
                alpha=0.48,
            )
        )

    # A separate complement circle puts all four transformed partition areas
    # on the same visual scale.
    neither_radius = sqrt(neither_area / pi) * area_scale
    neither_center = (0.78, 0.20)
    ax.add_patch(
        Circle(
            neither_center,
            neither_radius,
            facecolor=P.ZERO_COLOR,
            edgecolor=P.MUTED_INK,
            linewidth=1.1,
        )
    )

    # Compact keys identify two circles whose boundaries nearly coincide.
    for x, color, arm in (
        (0.055, colors[0], "within_og"),
        (0.535, colors[1], "unrestricted"),
    ):
        ax.add_patch(
            Circle(
                (x, 0.865),
                0.014,
                facecolor=color,
                edgecolor=P.INK,
                linewidth=0.7,
            )
        )
        ax.text(x + 0.025, 0.865, ARM_LABELS[arm], ha="left", va="center", fontsize=7.2)

    ax.text(
        pair_center[0],
        pair_center[1] + 0.012,
        str(shared),
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )
    ax.text(
        pair_center[0],
        pair_center[1] - 0.050,
        "shared",
        ha="center",
        va="center",
        fontsize=7,
        color=P.MUTED_INK,
    )

    # The unique sectors are extremely small (including one exact zero), so
    # their numerals sit in white space with leader lines to the actual zones.
    left_target = (left_center[0] - r_left, left_center[1])
    right_target = (right_center[0] + r_right, right_center[1])
    leader = {"arrowstyle": "-", "color": P.MUTED_INK, "linewidth": 0.8}
    ax.annotate(
        str(left_only),
        xy=left_target,
        xytext=(0.035, 0.57),
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        arrowprops=leader,
    )
    ax.text(
        0.035,
        0.625,
        "Within-OG\nonly",
        ha="center",
        va="center",
        fontsize=6.8,
        color=P.MUTED_INK,
    )
    ax.annotate(
        str(right_only),
        xy=right_target,
        xytext=(0.675, 0.57),
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        arrowprops=leader,
    )
    ax.text(
        0.675,
        0.625,
        "Unrestricted\nonly",
        ha="center",
        va="center",
        fontsize=6.8,
        color=P.MUTED_INK,
    )

    ax.text(
        neither_center[0],
        neither_center[1] + neither_radius + 0.022,
        "Neither",
        ha="center",
        va="center",
        fontsize=7.2,
        color=P.MUTED_INK,
    )
    ax.text(
        neither_center[0],
        neither_center[1],
        str(neither),
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        pair_center[0],
        0.055,
        f"n = {row['n_truth_associations']} known associations",
        ha="center",
        va="center",
        fontsize=7,
        color=P.MUTED_INK,
    )
    ax.set_title(str(row["endpoint_label"]), loc="left", fontsize=10, fontweight="bold", pad=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")


def make_figure(rows: Sequence[Mapping[str, Any]], prefix: Path, dpi: int) -> list[Path]:
    colors = P.plasma_middle_colors(2)
    max_circle_area = max(
        max(
            sqrt(int(row["within_og_only"])) + sqrt(int(row["shared"])),
            sqrt(int(row["unrestricted_only"])) + sqrt(int(row["shared"])),
            sqrt(int(row["neither"])),
        )
        for row in rows
    )
    area_scale = 0.26 / sqrt(max_circle_area / pi)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.2))
    for ax, row in zip(axes.flat, rows):
        draw_venn_panel(ax, row, colors, area_scale)
    fig.suptitle(
        "Pairwise-identity nearest-neighbor shared labels",
        x=0.06,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.018,
        "Unit: known enzyme–label association shared with the highest-identity eligible MMseqs2 neighbor. "
        "Displayed area is proportional to the square root of count on a common scale across panels; "
        "numerals report raw counts.",
        fontsize=7.5,
        color=P.MUTED_INK,
    )
    fig.tight_layout(rect=(0.035, 0.06, 0.985, 0.94), h_pad=1.0, w_pad=0.8)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in (".svg", ".pdf", ".png"):
        path = prefix.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def write_caption(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "**Supplementary Fig. X. Pairwise-identity nearest-neighbor shared "
        "labels.** For each characterized database entry, we identified the "
        "single highest-identity eligible MMseqs2 neighbor within its OG and "
        "without an OG bound. Venn regions count known enzyme–label "
        "associations shared with the within-OG neighbor, the unrestricted "
        "neighbor, or both, using the "
        "same 337 entries and node-matched label floor as the sequence-transfer "
        "ladder (34 Classes, 21 Superclasses, 7 Pathways, and 2 donor types). "
        "The separate grey circle contains associations shared with neither "
        "neighbor. To keep small unique sectors visible, displayed area is "
        "proportional to the square root of association count on a common scale "
        "across panels; numerals give the raw counts. Leader lines identify "
        "regions too small to label internally. This is a descriptive property "
        "of the assembled reference database, not an independent predictive "
        "validation.\n",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> Dict[str, Any]:
    dataset = load_dataset(
        args.db,
        args.fasta,
        apply_floor=False,
        holdout="include",
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    union_groups = load_groups(args.groups, dataset.enzyme_ids)
    identity = identity_matrix(dataset.sequences, dataset.enzyme_ids)
    if dataset.orthogroups is None:
        raise ValueError("The evaluation dataset has no orthogroup assignments")
    allowed = {
        "within_og": same_group_mask(dataset.orthogroups),
        "unrestricted": exclusion_mask(np.asarray(dataset.enzyme_ids, dtype=object)),
    }

    spaces = {}
    eligibility = {}
    for task in ("acceptor", "donor"):
        space, report = apply_group_support_floor(
            dataset.task(task),
            union_groups,
            min_positive_groups=2,
            min_negative_groups=2,
        )
        spaces[task] = space
        eligibility[task] = report.summary()

    summary_rows: list[Dict[str, Any]] = []
    arm_rows: list[Dict[str, Any]] = []
    event_rows: list[Dict[str, Any]] = []
    for endpoint, endpoint_label, task in ENDPOINTS:
        space = spaces[task]
        columns = endpoint_columns(space.node_names, endpoint)
        if not len(columns):
            raise ValueError(f"No eligible nodes for endpoint {endpoint}")
        node_names = np.asarray(space.node_names, dtype=str)[columns]
        truth = space.Y[:, columns].astype(int)
        truth_set = association_set(truth, dataset.enzyme_ids, node_names)

        recovered: Dict[str, set[tuple[str, str]]] = {}
        for arm in ARM_KEYS:
            covered, _, prediction = best_hit_transfer(identity, allowed[arm], truth)
            recovered_matrix = (truth == 1) & (prediction == 1) & covered[:, None]
            recovered[arm] = association_set(
                recovered_matrix, dataset.enzyme_ids, node_names
            )
            arm_rows.append(
                {
                    "endpoint": endpoint,
                    "endpoint_label": endpoint_label,
                    "arm": arm,
                    "n_enzymes": dataset.n,
                    "n_nodes": len(columns),
                    "n_truth_associations": len(truth_set),
                    **arm_metrics(truth, prediction, covered),
                }
            )

        within = recovered["within_og"]
        unrestricted = recovered["unrestricted"]
        union = within | unrestricted
        regions = {
            "within_og_only": len(within - unrestricted),
            "shared": len(within & unrestricted),
            "unrestricted_only": len(unrestricted - within),
            "neither": len(truth_set - union),
        }
        summary_rows.append(
            {
                "endpoint": endpoint,
                "endpoint_label": endpoint_label,
                "n_enzymes": dataset.n,
                "n_nodes": len(columns),
                "n_truth_associations": len(truth_set),
                **regions,
                "within_og_total_recovered": len(within),
                "unrestricted_total_recovered": len(unrestricted),
                "oracle_union_recovered": len(union),
                "oracle_union_recall": safe_ratio(len(union), len(truth_set)),
                "true_positive_jaccard": safe_ratio(len(within & unrestricted), len(union)),
            }
        )
        for enzyme_id, node_name in sorted(truth_set):
            in_within = (enzyme_id, node_name) in within
            in_unrestricted = (enzyme_id, node_name) in unrestricted
            if in_within and in_unrestricted:
                region = "shared"
            elif in_within:
                region = "within_og_only"
            elif in_unrestricted:
                region = "unrestricted_only"
            else:
                region = "neither"
            event_rows.append(
                {
                    "endpoint": endpoint,
                    "enzyme_id": enzyme_id,
                    "node": node_name,
                    "region": region,
                    "recovered_within_og": int(in_within),
                    "recovered_unrestricted": int(in_unrestricted),
                }
            )

    summary_path = args.output_prefix.with_name(args.output_prefix.name + "_venn.tsv")
    arm_path = args.output_prefix.with_name(args.output_prefix.name + "_performance.tsv")
    event_path = args.output_prefix.with_name(args.output_prefix.name + "_associations.tsv")
    metadata_path = args.output_prefix.with_suffix(".json")
    caption_path = args.figure_prefix.with_suffix(".caption.md")
    write_tsv(summary_path, summary_rows)
    write_tsv(arm_path, arm_rows)
    write_tsv(event_path, event_rows)
    figure_paths = make_figure(summary_rows, args.figure_prefix, args.dpi)
    write_caption(caption_path)

    metadata = {
        "status": "descriptive_database_nearest_neighbor_label_overlap",
        "estimand": (
            "known enzyme-label associations shared with the single "
            "highest-identity eligible characterized neighbor"
        ),
        "primary_table_distinction": (
            "transfer_ladder_panel uses continuous labelwise nearest-positive "
            "scores and macro-AUPR; this figure describes label concordance "
            "with each entry's single nearest neighbor in the reference database"
        ),
        "venn_caveat": (
            "the four regions partition known query-label associations by whether "
            "the label is shared with the within-OG and unrestricted nearest neighbors"
        ),
        "display_area_transform": "square_root_of_region_count",
        "n_enzymes": dataset.n,
        "identity_params": dict(similarity.PID_PARAMS),
        "inputs": {
            "db": str(args.db),
            "db_sha256": sha256(args.db),
            "fasta": str(args.fasta),
            "fasta_sha256": sha256(args.fasta),
            "og_db": str(args.og_db),
            "og_db_sha256": sha256(args.og_db),
            "groups": str(args.groups),
            "groups_sha256": sha256(args.groups),
        },
        "label_eligibility": eligibility,
        "outputs": {
            "venn_summary": str(summary_path),
            "performance": str(arm_path),
            "associations": str(event_path),
            "figures": [str(path) for path in figure_paths],
            "caption": str(caption_path),
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {
        "summary": summary_path,
        "performance": arm_path,
        "associations": event_path,
        "metadata": metadata_path,
        "caption": caption_path,
        "figures": figure_paths,
    }


def main() -> int:
    outputs = run(parse_args())
    for key, value in outputs.items():
        if isinstance(value, Iterable) and not isinstance(value, (str, Path)):
            for path in value:
                print(f"{key}: {path}")
        else:
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
