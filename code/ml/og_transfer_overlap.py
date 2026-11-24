#!/usr/bin/env python3
"""Render Supplementary Figure 1 on US Letter with its caption.

Prepare the leave-one-enzyme-out statistics with code/ml/figure4_og_bootstrap.py,
then run python code/ml/og_transfer_overlap.py to assemble panels A–D.

This is a set-based companion to ``transfer_ladder_panel.py``.  The ladder's
primary estimand is labelwise nearest-positive macro AP, which is continuous
and therefore cannot be drawn as a Venn diagram without choosing a threshold.
Here each characterized entry is paired with its highest-identity eligible
neighbor, either within its OG or without an OG bound.  A Venn region then
counts known enzyme-label associations shared with the within-OG neighbor, the
unrestricted neighbor, or both.  This is a descriptive property of the
database rather than an independent predictive validation.

The label support rule follows the node-matched transfer ladder. The four
regions partition the known query-label associations by
whether each label is also present in either nearest neighbor.  The emitted
tables retain the prediction-oriented diagnostics used by the companion
analysis. Each label-level panel includes the paired enzyme-bootstrap
comparison of the two transfer rules.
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

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

VIZ_DIR = MODULE_DIR.parent / "viz"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))

from manuscript_style import (FONT_SIZE, OUT, PAGE, PANEL_REFERENCE, PANEL_SIZE,  # noqa: E402
                              configure, draw_caption_body, plt)
import manuscript_style as S
from matplotlib.lines import Line2D
from matplotlib.patches import Circle  # noqa: E402
import palette as P  # noqa: E402
import similarity  # noqa: E402
from data import apply_group_support_floor, load_dataset, load_orthogroup_map  # noqa: E402
from transfer_baseline import best_hit_transfer, identity_matrix  # noqa: E402
from transfer_ladder_panel import exclusion_mask, load_groups, same_group_mask  # noqa: E402
from summary_figure_stats import REFERENCE, RES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_GROUPS = RES / REFERENCE / "groups.tsv"
DEFAULT_OUTPUT = REPO_ROOT / "data/ml/eval/og_transfer_true_positive_overlap"
DEFAULT_FIGURE = OUT / "supplementary_figure1"
DEFAULT_BOOTSTRAP = REPO_ROOT / "data/ml/eval/figure4_og_bootstrap/statistics.json"
CAPTION_TITLE = "Supplementary Figure 1: Shared substrate labels and FuncPred-OG performance in FZ-BAHD."

ENDPOINTS = (
    ("class", "Class", "acceptor"),
    ("superclass", "Superclass", "acceptor"),
    ("pathway", "Pathway", "acceptor"),
    ("donor", "Donor-type", "donor"),
)
ARM_KEYS = ("within_og", "unrestricted")
PANEL_LETTERS = "ABCD"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument("--og-db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-prefix", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--bootstrap-stats", type=Path, default=DEFAULT_BOOTSTRAP,
                        help="Paired enzyme-bootstrap report from figure4_og_bootstrap.py.")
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
    pair_center = (0.53, 0.39)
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
    neither_center = (1.32, 0.39)
    ax.add_patch(
        Circle(
            neither_center,
            neither_radius,
            facecolor=P.ZERO_COLOR,
            edgecolor=P.MUTED_INK,
            linewidth=1.1,
        )
    )

    # Place callouts above the narrow exclusive regions.
    leader = {"arrowstyle": "-", "color": P.MUTED_INK, "linewidth": 0.8, "shrinkB": 0}
    for x, count, label, center, radius, side in (
        (0.19, left_only, "Within OG only", left_center, r_left, -1),
        (0.87, right_only, "Unrestricted only", right_center, r_right, 1),
    ):
        ax.text(
            x, 0.89, label,
            ha="center", va="center", fontsize=FONT_SIZE,
        )
        ax.annotate(
            str(count),
            xy=(center[0] + side * radius * sqrt(3) / 2, center[1] + radius / 2),
            xytext=(x, 0.795),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            arrowprops=leader if count else None,
        )

    for (x, y), count, label in (
        (pair_center, shared, "Both"),
        (neither_center, neither, "Neither"),
    ):
        ax.text(
            x, y + 0.048, str(count),
            ha="center", va="center", fontsize=11, fontweight="bold",
        )
        ax.text(
            x, y - 0.052, label,
            ha="center", va="center", fontsize=FONT_SIZE,
        )
    ax.set_xlim(-.03, 1.68)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")


def og_bootstrap_panel(ax, level, report, method_colors, letter):
    metrics = ['macro_aupr'] if level == 'donor' else ['macro_aupr', 'micro_aupr']
    ax.set(xlim=(0, 1), ylim=(len(metrics) - .5, -.5))
    ax.set_yticks(range(len(metrics)), [metric.split('_')[0].capitalize() + ' AP' for metric in metrics])
    ax.tick_params(axis='y', length=0)
    for i, metric in enumerate(metrics):
        def matches(row):
            return (row['endpoint'], row['metric']) == (level, metric)

        rows = {r['method']: r for r in report['point_estimates'] if matches(r)}
        for (method, color), offset in zip(method_colors.items(), (-.17, .17)):
            r = rows[method]
            S.draw_interval(ax, r['lower'], r['point'], r['upper'], i + offset,
                            color, f'{letter}-{level}-{metric}-{method}')
        ax.vlines(report['prevalence'][level], i-.43, i+.43, color='black', lw=.9, ls=(0, (3, 2)))
        comparison, = [r for r in report['contrasts'] if matches(r)]
        if [comparison['method_a'], comparison['method_b']] != list(method_colors):
            raise ValueError('Unexpected direction of the FuncPred-OG paired contrast')
        if comparison['ci_excludes_zero']:
            transform = ax.get_yaxis_transform()
            ax.plot([1.018, 1.038, 1.038, 1.018], [i-.17, i-.17, i+.17, i+.17],
                    transform=transform, clip_on=False, color=P.INK, lw=.65)
            ax.annotate(S.paired_ci_label(comparison['lower'], comparison['upper']),
                        (1.038, i), xycoords=transform, xytext=(2, 0), textcoords='offset points',
                        va='center', annotation_clip=False)
    S.style_axes(ax, 'x')


def caption_body(rows: Sequence[Mapping[str, Any]], report: Mapping[str, Any]) -> str:
    panels = " ".join(
        f"({letter}) {row['endpoint_label']} ({row['n_nodes']} labels, "
        f"{row['n_truth_associations']} associations)."
        for letter, row in zip(PANEL_LETTERS, rows)
    )
    return (
        f"For {report['n_enzymes']} characterized enzymes in FuncZymeDB-BAHD (FZ-BAHD), "
        f"we evaluated three NPClassifier acceptor levels and donor type. {panels} "
        "Left, counts of known enzyme–label associations shared with the highest-identity neighbor within the "
        "orthogroup (OG), the highest-identity neighbor across FZ-BAHD, both, or neither. Areas scale with "
        "the square root of the count. Right, average precision (AP) after withholding each enzyme’s annotations. "
        "Both MMseqs2 searches used no minimum alignment coverage. Both transfer rules retain aligned within-OG "
        "hits. FuncPred-OG also retains outside hits above the lowest within-OG identity, or one best hit if "
        "no within-OG hit aligns. Each label receives the highest identity among retained hits carrying it, or zero "
        "without one. Macro AP averages across labels and micro AP pools enzyme–label pairs. Dashed lines mark prevalence. "
        f"Bands show 95% intervals from {report['n_boot']:,} paired resamples of held-out enzymes. Brackets show "
        "paired 95% intervals for FuncPred-OG minus OG-only AP when they exclude zero."
    )


def make_figure(
    rows: Sequence[Mapping[str, Any]], prefix: Path, dpi: int, caption: str, report: Mapping[str, Any]
) -> list[Path]:
    configure()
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
    fig = plt.figure(figsize=PAGE)
    method_colors = {'FuncPred-OG': P.plasma_middle_colors(3)[0],
                     'OG-only transfer': P.plasma_colors(1, lo=.90, hi=.90)[0]}
    fig.text(.25, .963, 'Labels shared with the nearest neighbor', ha='center', fontweight='bold')
    fig.text(.705, .963, 'Leave-one-enzyme-out average precision', ha='center', fontweight='bold')
    fig.legend(handles=[Line2D([], [], ls='', marker='o', color=color, label=method)
                        for method, color in method_colors.items()], loc='center',
               bbox_to_anchor=(.705, .94), ncol=2, frameon=False, handletextpad=.2)
    for i, (row, letter) in enumerate(zip(rows, PANEL_LETTERS, strict=True)):
        top = .913 - .180 * i
        level = row['endpoint']
        label = 'Donor type' if level == 'donor' else 'Acceptor ' + row['endpoint_label']
        fig.text(.055, top, letter, va='center', fontsize=PANEL_SIZE, fontweight='bold',
                 fontstyle='italic', gid='panel-' + letter)
        fig.text(.09, top, label, va='center', fontweight='bold')
        venn = fig.add_axes([.073, top-.144, .365, .142])
        draw_venn_panel(venn, row, colors, area_scale)
        height = .049 if level == 'donor' else .098
        ax = fig.add_axes([.55, top-.073-height/2, .285, height])
        og_bootstrap_panel(ax, level, report, method_colors, letter)
    fig.text(.06, .194, CAPTION_TITLE, va="top", fontsize=FONT_SIZE, fontweight="bold")
    draw_caption_body(fig, caption, .06, .176, .88 * PAGE[0], linespacing=1.2)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in (".svg", ".pdf", ".png"):
        path = prefix.with_suffix(suffix)
        fig.savefig(path, dpi=dpi)
        paths.append(path)
    plt.close(fig)
    return paths


def run(args: argparse.Namespace) -> Dict[str, Any]:
    dataset = load_dataset(
        args.db,
        args.fasta,
        apply_floor=False,
        holdout="include",
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    union_groups = load_groups(args.groups, dataset.enzyme_ids)
    identity = identity_matrix(dataset.sequences, dataset.enzyme_ids, coverage=0.0)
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
    report = json.loads(args.bootstrap_stats.read_text())
    if (report["n_enzymes"] != dataset.n or report["enzymes_per_draw"] != dataset.n
            or report["n_boot"] != 20_000 or report["resampling_unit"] != "held-out enzyme"
            or any(report[stage]["coverage"] != 0 for stage in ("reference_search", "transfer_search"))):
        raise ValueError("The bootstrap panels require matching enzyme counts, 20,000 enzyme-level draws and zero minimum coverage")
    with np.load(args.bootstrap_stats.with_name("held_out_scores.npz")) as held:
        if not np.array_equal(held["enzyme_ids"], dataset.enzyme_ids):
            raise ValueError("Enzyme IDs differ between the overlap and bootstrap panels")
        for level, _, task in ENDPOINTS:
            space = spaces[task]
            columns = endpoint_columns(space.node_names, level)
            if not np.array_equal(held[level + "_labels"], np.asarray(space.node_names)[columns]):
                raise ValueError(f"{level} label sets differ between the overlap and bootstrap panels")
            if not np.array_equal(held[level + "_truth"], space.Y[:, columns]):
                raise ValueError(f"{level} annotations differ between the overlap and bootstrap panels")
    write_tsv(summary_path, summary_rows)
    write_tsv(arm_path, arm_rows)
    write_tsv(event_path, event_rows)
    caption = caption_body(summary_rows, report)
    figure_paths = make_figure(summary_rows, args.figure_prefix, args.dpi, caption, report)
    markdown_caption = PANEL_REFERENCE.sub(r"**\1**", caption)
    caption_path.write_text(f"**{CAPTION_TITLE}** {markdown_caption}\n", encoding="utf-8")

    metadata = {
        "status": "nearest_neighbor_label_overlap_and_held_out_annotation_transfer",
        "estimand": (
            "known enzyme-label associations shared with the single "
            "highest-identity eligible characterized neighbor"
        ),
        "primary_table_distinction": (
            "transfer_ladder_panel uses continuous labelwise nearest-positive "
            "scores and macro AP; the overlap diagrams describe label concordance "
            "with each entry's single nearest neighbor in the reference database"
        ),
        "venn_caveat": (
            "the four regions partition known query-label associations by whether "
            "the label is shared with the within-OG and unrestricted nearest neighbors"
        ),
        "display_area_transform": "square_root_of_region_count",
        "n_enzymes": dataset.n,
        "bootstrap_by_label_level": {"report": str(args.bootstrap_stats), "sha256": sha256(args.bootstrap_stats),
                    "bootstrap": report["bootstrap"], "points": report["point_estimates"],
                    "paired_differences": report["contrasts"]},
        "identity_params": {**similarity.PID_PARAMS, "coverage": 0.0},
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
