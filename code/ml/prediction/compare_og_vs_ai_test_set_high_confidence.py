#!/usr/bin/env python3
"""
Ad hoc high-confidence FuncPred-AI test-set hit-rate summary.

This is a narrow copy/adaptation of compare_og_vs_ai_test_set.py for the
manuscript text asking how the acceptor-class top3 hit rate changes when
FuncPred-AI predictions are filtered by a top1 probability threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SUMMARY_TSV = (
    REPO_ROOT
    / "data/ml/prediction/og_ai_test_set_compare/20260318_174804/post_correction"
    / "test_set_sequence_prediction_summary.tsv"
)
METHODS = {
    "ESM3:FL-SE": "ESM3_FL_SE",
    "ESMC:SeqEmbed": "ESMC_SE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print original and high-confidence test-set top-k hit rates."
    )
    parser.add_argument(
        "--summary-tsv",
        default=str(DEFAULT_SUMMARY_TSV),
        help="test_set_sequence_prediction_summary.tsv produced by the OG-vs-AI comparison.",
    )
    parser.add_argument(
        "--method-label",
        default="ESM3:FL-SE",
        choices=tuple(METHODS),
        help="FuncPred-AI method to summarize. Default: ESM3:FL-SE.",
    )
    parser.add_argument(
        "--task",
        default="acceptor_class",
        choices=("acceptor_class",),
        help="Acceptor task to summarize. Default: acceptor_class.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Top-k hit flag to use. This script expects the summary's topk columns. Default: 3.",
    )
    parser.add_argument(
        "--probability-threshold",
        type=float,
        default=0.9,
        help="Minimum top1 probability required for a high-confidence prediction. Default: 0.9.",
    )
    parser.add_argument(
        "--print-all-ai-methods",
        action="store_true",
        help="Also print the same calculation for every non-OG method found in the summary TSV.",
    )
    return parser.parse_args()


def require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise SystemExit(f"Missing required column in summary TSV: {column}")


def rate(hits: int, total: int) -> float:
    return hits / total if total else float("nan")


def format_percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def probability_from_rank1(value: object) -> float:
    text = str(value or "").strip()
    if not text:
        return float("nan")
    pieces = [piece.strip() for piece in text.split("|")]
    try:
        return float(pieces[-1])
    except ValueError:
        return float("nan")


def score_from_rank(value: object) -> float:
    text = str(value or "").strip()
    if not text:
        return float("nan")
    pieces = [piece.strip() for piece in text.split("|")]
    try:
        return float(pieces[0])
    except ValueError:
        return float("nan")


def truth_labels(value: object) -> set[str]:
    return {part.strip() for part in str(value or "").split(";") if part.strip()}


def expand_candidate_label(label: str) -> set[str]:
    return {part.strip() for part in str(label or "").split(" + ") if part.strip()}


def top_k_boundary_labels(row: pd.Series, *, sequence_prefix: str, top_k: int) -> list[str]:
    ranked: list[tuple[str, float]] = []
    for rank in range(1, 11):
        label_col = f"Rank{rank}_{sequence_prefix}_Acceptor"
        score_col = f"Rank{rank}_{sequence_prefix}_Acceptor_Score_Probability"
        label = str(row.get(label_col, "") or "").strip()
        score = score_from_rank(row.get(score_col, ""))
        if label and pd.notna(score):
            ranked.append((label, score))
    if not ranked:
        return []
    if len(ranked) <= top_k:
        return [label for label, _ in ranked]
    cutoff = ranked[top_k - 1][1]
    return [label for label, score in ranked if score >= cutoff]


def top_k_hit(row: pd.Series, *, sequence_prefix: str, top_k: int) -> int:
    truth = truth_labels(row.get("known_acceptor_class_labels", ""))
    candidates = top_k_boundary_labels(row, sequence_prefix=sequence_prefix, top_k=top_k)
    return int(any(expand_candidate_label(label) & truth for label in candidates))


def summarize_method(
    sequence_df: pd.DataFrame,
    *,
    method_label: str,
    task: str,
    top_k: int,
    probability_threshold: float,
) -> dict[str, object]:
    sequence_prefix = METHODS[method_label]
    score_col = f"Rank1_{sequence_prefix}_Acceptor_Score_Probability"
    for column in ("fasta_id", "known_acceptor_class_labels", score_col):
        require_column(sequence_df, column)

    evaluable = sequence_df.loc[
        sequence_df["known_acceptor_class_labels"].astype(str).str.strip().ne("")
    ].copy()
    evaluable["topk_hit"] = evaluable.apply(
        top_k_hit,
        axis=1,
        sequence_prefix=sequence_prefix,
        top_k=top_k,
    )
    total = len(evaluable)
    original_hits = int(evaluable["topk_hit"].sum())

    scores = evaluable[score_col].map(probability_from_rank1)
    high_confidence = evaluable.loc[scores >= probability_threshold].copy()
    filtered_total = len(high_confidence)
    filtered_hits = int(high_confidence["topk_hit"].sum())

    return {
        "method_label": method_label,
        "task": task,
        "probability_threshold": probability_threshold,
        "top_k": top_k,
        "original_total": total,
        "original_hits": original_hits,
        "original_rate": rate(original_hits, total),
        "filtered_total": filtered_total,
        "filtered_hits": filtered_hits,
        "filtered_rate": rate(filtered_hits, filtered_total),
    }


def method_labels_for_task(df: pd.DataFrame, task: str) -> list[str]:
    del df, task
    return list(METHODS)


def print_summary(summary: dict[str, object]) -> None:
    print(f"Method: {summary['method_label']}")
    print(f"Task: {summary['task']}")
    print(f"Probability threshold: {summary['probability_threshold']}")
    print(
        f"Original top{summary['top_k']} hit rate: "
        f"{format_percent(float(summary['original_rate']))} "
        f"({summary['original_hits']}/{summary['original_total']})"
    )
    print(
        "High-confidence enzymes with predictions: "
        f"{summary['filtered_total']} of {summary['original_total']}"
    )
    print(
        f"High-confidence top{summary['top_k']} hit rate: "
        f"{format_percent(float(summary['filtered_rate']))} "
        f"({summary['filtered_hits']}/{summary['filtered_total']})"
    )
    print(
        "Manuscript fill-in: "
        f"reduced the number of enzymes with predictions from {summary['original_total']} "
        f"to {summary['filtered_total']} - nonetheless increased the top3 hit-rate from "
        f"{format_percent(float(summary['original_rate']))} to "
        f"{format_percent(float(summary['filtered_rate']))}."
    )


def main() -> None:
    args = parse_args()

    summary_tsv = Path(args.summary_tsv)
    sequence_df = pd.read_csv(summary_tsv, sep="\t")

    labels = (
        method_labels_for_task(sequence_df, args.task)
        if args.print_all_ai_methods
        else [args.method_label]
    )
    for index, label in enumerate(labels):
        if index:
            print()
        print_summary(
            summarize_method(
                sequence_df,
                method_label=label,
                task=args.task,
                top_k=args.top_k,
                probability_threshold=args.probability_threshold,
            )
        )


if __name__ == "__main__":
    main()
