#!/usr/bin/env python3
"""Pathway-resolved complementarity of logistic regression, MMseqs2, and Foldseek.

This is a descriptive analysis of the matched direct LOUGO@70 OOF scores.  It
does not assume common score calibration and does not search a fusion rule.
Per-pathway AP and paired union-group bootstrap differences describe ranking
performance.  A prevalence-matched top-N audit then shows which true positives
each method retrieves alone and the oracle union gain over the better member of
each pair.  Lexical enzyme ID is the deterministic tie-break at the N boundary.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from splitters import FoldSet

REPO_ROOT = Path(__file__).resolve().parents[2]
# Historical directory name retained as an immutable source-artifact locator.
DEFAULT_RUN = REPO_ROOT / "data/ml/eval/bounded_global_lr/56f957c2c612"
DEFAULT_LR = DEFAULT_RUN / "predictions_acceptor.npz"
DEFAULT_MMSEQS = DEFAULT_RUN / "mmseqs2_transfer_predictions_acceptor_regime2_union_0.7.npz"
DEFAULT_FOLDSEEK = DEFAULT_RUN / "foldseek_transfer_predictions_acceptor_lddt.npz"
DEFAULT_FOLDS = DEFAULT_RUN / "folds.json"
DEFAULT_OUTPUT = REPO_ROOT / "data/ml/eval/pathway_complementarity"
DEFAULT_FIGURE = REPO_ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded/pathway_complementarity"

METHOD_LABELS = {
    "logistic_regression": "Logistic regression",
    "mmseqs2": "MMseqs2",
    "foldseek": "Foldseek",
}
METHOD_COLORS = {
    "logistic_regression": "#5B2A86",
    "mmseqs2": "#D55E00",
    "foldseek": "#009E73",
}
PAIRS = (
    ("logistic_regression", "mmseqs2"),
    ("logistic_regression", "foldseek"),
    ("mmseqs2", "foldseek"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=Path, default=DEFAULT_LR)
    parser.add_argument("--mmseqs2", type=Path, default=DEFAULT_MMSEQS)
    parser.add_argument("--foldseek", type=Path, default=DEFAULT_FOLDSEEK)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-prefix", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260811)
    return parser.parse_args()


def load_predictions(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as payload:
        required = {"enzyme_ids", "node_names", "y_true", "y_score"}
        missing = required - set(payload.files)
        if missing:
            raise ValueError(f"{path} lacks {sorted(missing)}")
        result = {
            "enzyme_ids": np.asarray(payload["enzyme_ids"], dtype=str),
            "node_names": np.asarray(payload["node_names"], dtype=str),
            "y_true": np.asarray(payload["y_true"], dtype=int),
            "y_score": np.asarray(payload["y_score"], dtype=float),
            "covered": (
                np.asarray(payload["covered"], dtype=bool)
                if "covered" in payload.files
                else np.ones(len(payload["enzyme_ids"]), dtype=bool)
            ),
        }
    if not np.isfinite(result["y_score"]).all():
        raise ValueError(f"{path} contains non-finite scores")
    return result


def matched(reference: Mapping[str, np.ndarray], candidate: Mapping[str, np.ndarray], path: Path) -> None:
    for key in ("enzyme_ids", "node_names", "y_true"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"{path} differs in {key}")


def safe_ap(y: np.ndarray, score: np.ndarray, weights: np.ndarray | None = None) -> float:
    active = np.ones(len(y), dtype=bool) if weights is None else weights > 0
    if not active.any():
        return float("nan")
    y_active = y[active]
    if np.unique(y_active).size < 2:
        return float("nan")
    return float(average_precision_score(y, score, sample_weight=weights))


def interval(values: np.ndarray) -> tuple[float, float, int]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float("nan"), float("nan"), 0
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return float(lower), float(upper), int(len(finite))


def deterministic_top_n(ids: np.ndarray, scores: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Return exactly N rows; enzyme ID breaks score ties reproducibly."""
    order = np.lexsort((ids, -scores))
    selected = order[:n]
    boundary = scores[selected[-1]]
    return selected, int(np.sum(scores == boundary))


def group_concentration(indices: set[int], groups: np.ndarray) -> tuple[int, float]:
    if not indices:
        return 0, float("nan")
    _, counts = np.unique(groups[sorted(indices)], return_counts=True)
    return int(len(counts)), float(counts.max() / counts.sum())


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> Dict[str, Path]:
    if args.n_boot < 1:
        raise ValueError("--n-boot must be positive")
    paths = {
        "logistic_regression": args.lr,
        "mmseqs2": args.mmseqs2,
        "foldseek": args.foldseek,
    }
    data = {key: load_predictions(path) for key, path in paths.items()}
    reference = data["logistic_regression"]
    for key in ("mmseqs2", "foldseek"):
        matched(reference, data[key], paths[key])

    columns = np.flatnonzero(np.char.startswith(reference["node_names"], "pathway::"))
    names = reference["node_names"][columns]
    short_names = np.asarray([name.split("::", 1)[1] for name in names])
    y = reference["y_true"][:, columns]
    scores = {key: value["y_score"][:, columns] for key, value in data.items()}
    ids = reference["enzyme_ids"]
    folds = FoldSet.from_json(args.folds)
    if len(folds.groups) != len(ids):
        raise ValueError("fold groups do not match prediction rows")

    method_keys = tuple(METHOD_LABELS)
    point_ap = np.empty((len(names), len(method_keys)), dtype=float)
    for j in range(len(names)):
        for m, key in enumerate(method_keys):
            point_ap[j, m] = safe_ap(y[:, j], scores[key][:, j])

    unique_groups, inverse = np.unique(folds.groups, return_inverse=True)
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(unique_groups), size=(args.n_boot, len(unique_groups)))
    group_weights = np.zeros((args.n_boot, len(unique_groups)), dtype=np.int16)
    rows = np.arange(args.n_boot)[:, None]
    np.add.at(group_weights, (rows, draws), 1)
    boot_ap = np.full((args.n_boot, len(names), len(method_keys)), np.nan, dtype=float)
    for draw_index in range(args.n_boot):
        weights = group_weights[draw_index, inverse]
        for j in range(len(names)):
            for m, key in enumerate(method_keys):
                boot_ap[draw_index, j, m] = safe_ap(y[:, j], scores[key][:, j], weights)

    method_rows = []
    top_sets: Dict[tuple[str, int], set[int]] = {}
    for j, pathway in enumerate(short_names):
        positives = y[:, j].astype(bool)
        n_positive = int(positives.sum())
        positive_groups = int(len(np.unique(folds.groups[positives])))
        for m, key in enumerate(method_keys):
            selected, boundary_ties = deterministic_top_n(ids, scores[key][:, j], n_positive)
            true_selected = set(int(index) for index in selected if positives[index])
            top_sets[(key, j)] = true_selected
            low, high, valid = interval(boot_ap[:, j, m])
            method_rows.append(
                {
                    "pathway": pathway,
                    "method": key,
                    "method_label": METHOD_LABELS[key],
                    "n_positive": n_positive,
                    "n_positive_union_groups": positive_groups,
                    "average_precision": point_ap[j, m],
                    "ap_lower": low,
                    "ap_upper": high,
                    "valid_bootstrap_draws": valid,
                    "covered_positive_rows": int(np.sum(data[key]["covered"] & positives)),
                    "top_n_true_positives": len(true_selected),
                    "top_n_recall": len(true_selected) / n_positive,
                    "score_ties_at_top_n_boundary": boundary_ties,
                }
            )

    pair_rows = []
    event_rows = []
    method_index = {key: index for index, key in enumerate(method_keys)}
    for j, pathway in enumerate(short_names):
        positives = y[:, j].astype(bool)
        n_positive = int(positives.sum())
        for a, b in PAIRS:
            ai, bi = method_index[a], method_index[b]
            delta_draws = boot_ap[:, j, ai] - boot_ap[:, j, bi]
            low, high, valid = interval(delta_draws)
            a_tp, b_tp = top_sets[(a, j)], top_sets[(b, j)]
            shared = a_tp & b_tp
            a_only = a_tp - b_tp
            b_only = b_tp - a_tp
            union = a_tp | b_tp
            a_only_groups, a_only_largest_group_share = group_concentration(
                a_only, folds.groups
            )
            b_only_groups, b_only_largest_group_share = group_concentration(
                b_only, folds.groups
            )
            correlation = float(spearmanr(scores[a][:, j], scores[b][:, j]).statistic)
            pair_key = f"{a}_vs_{b}"
            pair_rows.append(
                {
                    "pathway": pathway,
                    "method_a": a,
                    "method_b": b,
                    "pair": pair_key,
                    "n_positive": n_positive,
                    "ap_delta_a_minus_b": point_ap[j, ai] - point_ap[j, bi],
                    "ap_delta_lower": low,
                    "ap_delta_upper": high,
                    "valid_bootstrap_draws": valid,
                    "within_pathway_score_spearman": correlation,
                    "shared_true_positives_at_n": len(shared),
                    "method_a_only_true_positives_at_n": len(a_only),
                    "method_a_only_union_groups": a_only_groups,
                    "method_a_only_largest_group_share": a_only_largest_group_share,
                    "method_b_only_true_positives_at_n": len(b_only),
                    "method_b_only_union_groups": b_only_groups,
                    "method_b_only_largest_group_share": b_only_largest_group_share,
                    "oracle_union_true_positives_at_n": len(union),
                    "oracle_union_recall_at_n": len(union) / n_positive,
                    "oracle_union_gain_over_better_at_n": len(union) - max(len(a_tp), len(b_tp)),
                    "true_positive_jaccard_at_n": len(shared) / len(union) if union else float("nan"),
                }
            )
            for direction, indices in ((f"{a}_only", a_only), (f"{b}_only", b_only)):
                for row_index in sorted(indices):
                    event_rows.append(
                        {
                            "pathway": pathway,
                            "pair": pair_key,
                            "direction": direction,
                            "enzyme_id": ids[row_index],
                            "union_group": folds.groups[row_index],
                            "method_a_score": scores[a][row_index, j],
                            "method_b_score": scores[b][row_index, j],
                        }
                    )

    method_path = args.output_prefix.with_name(args.output_prefix.name + "_method_performance.tsv")
    pair_path = args.output_prefix.with_name(args.output_prefix.name + "_pairwise.tsv")
    event_path = args.output_prefix.with_name(args.output_prefix.name + "_unique_events.tsv")
    json_path = args.output_prefix.with_suffix(".json")
    write_tsv(method_path, method_rows)
    write_tsv(pair_path, pair_rows)
    write_tsv(event_path, event_rows)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(
            {
                "status": "descriptive_complementarity_not_fusion_selection",
                "estimand": "direct matched LOUGO@70 OOF pathway ranking",
                "n_enzymes": len(ids),
                "n_union_groups": len(unique_groups),
                "n_boot": args.n_boot,
                "seed": args.seed,
                "inputs": {key: str(path) for key, path in paths.items()},
                "top_n_rule": "N equals pathway positives; descending score with lexical enzyme-ID tie-break",
                "oracle_union_caveat": "descriptive upper bound, not a deployable routing or fusion estimate",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.6), gridspec_kw={"width_ratios": [1.2, 1.0]})
    y_positions = np.arange(len(short_names))
    width = 0.23
    for offset, key in zip((-width, 0.0, width), method_keys):
        lows = []
        highs = []
        for pathway in short_names:
            row = next(
                item
                for item in method_rows
                if item["pathway"] == pathway and item["method"] == key
            )
            lows.append(row["average_precision"] - row["ap_lower"])
            highs.append(row["ap_upper"] - row["average_precision"])
        axes[0].barh(
            y_positions + offset,
            point_ap[:, method_index[key]],
            height=width * 0.88,
            color=METHOD_COLORS[key],
            label=METHOD_LABELS[key],
            xerr=np.vstack([lows, highs]),
            error_kw={"elinewidth": 0.7, "capsize": 1.5, "capthick": 0.7},
        )
    axes[0].set_yticks(y_positions, short_names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Average precision")
    axes[0].set_title("Direct pathway ranking")
    axes[0].legend(frameon=False, fontsize=8)

    plotted_pairs = PAIRS
    pair_colors = ("#D55E00", "#009E73", "#6F6F6F")
    pair_labels = ("LR+MMseqs2", "LR+Foldseek", "MMseqs2+Foldseek")
    for offset, pair, color, label in zip((-width, 0.0, width), plotted_pairs, pair_colors, pair_labels):
        values = []
        for pathway in short_names:
            row = next(
                item
                for item in pair_rows
                if item["pathway"] == pathway
                and item["method_a"] == pair[0]
                and item["method_b"] == pair[1]
            )
            values.append(row["oracle_union_gain_over_better_at_n"] / row["n_positive"])
        axes[1].barh(y_positions + offset, values, height=width * 0.88, color=color, label=label)
    axes[1].set_yticks(y_positions, short_names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Additional true-positive recall in oracle top-N union")
    axes[1].set_title("Top-N oracle union gain")
    axes[1].legend(
        frameon=False,
        fontsize=8,
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.18),
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Pathway-resolved complementarity: logistic regression, sequence transfer, and structure transfer",
        x=0.07,
        ha="left",
        fontsize=12,
    )
    fig.text(
        0.07,
        0.015,
        "Top-N union is a descriptive oracle upper bound; it is not a fusion rule. AP intervals use 2,000 paired union-group bootstrap draws.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0.04, 0.08, 0.99, 0.93))
    args.figure_prefix.parent.mkdir(parents=True, exist_ok=True)
    figure_paths = []
    for suffix in (".pdf", ".svg", ".png"):
        path = args.figure_prefix.with_suffix(suffix)
        fig.savefig(path, dpi=300)
        figure_paths.append(path)
    plt.close(fig)
    return {
        "method": method_path,
        "pair": pair_path,
        "events": event_path,
        "json": json_path,
        "figure": figure_paths[1],
    }


def main() -> int:
    outputs = run(parse_args())
    for path in outputs.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
