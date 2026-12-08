"""Write the tabular reports used by the pickle-based training workflow.

Keep training/test, task and label identifiers explicit in per-label metrics
and predictions. The configuration-driven harness has its own manifest and
prediction archive format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd


SUMMARY_COLUMNS = [
    "run_id",
    "feature_set",
    "structure_variant",
    "train_variant",
    "test_variant",
    "acceptor_label_type",
    "split",
    "threshold",
    "task",
    "aggregation",
    "label",
    "class_size",
    "num_evaluated",
    "positive_total",
    "negative_total",
    "aupr",
    "auroc",
    "mean_margin",
]


def _to_float(value: Any) -> Any:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def make_summary_row(
    *,
    run_meta: Dict[str, Any],
    split: str,
    threshold: str,
    task: str,
    aggregation: str,
    label: str,
    class_size: Any,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run_id": run_meta.get("run_id"),
        "feature_set": run_meta.get("feature_set"),
        "structure_variant": run_meta.get("structure_variant"),
        "train_variant": run_meta.get("train_variant"),
        "test_variant": run_meta.get("test_variant"),
        "acceptor_label_type": run_meta.get("acceptor_label_type"),
        "split": split,
        "threshold": threshold,
        "task": task,
        "aggregation": aggregation,
        "label": label,
        "class_size": class_size,
        "num_evaluated": metrics.get("num_evaluated"),
        "positive_total": metrics.get("positive_total"),
        "negative_total": metrics.get("negative_total"),
        "aupr": _to_float(metrics.get("average_precision")),
        "auroc": _to_float(metrics.get("auroc")),
        "mean_margin": _to_float(metrics.get("mean_margin")),
    }


def write_summary_tsv(rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        frame = pd.DataFrame(columns=SUMMARY_COLUMNS)
    else:
        for column in SUMMARY_COLUMNS:
            if column not in frame.columns:
                frame[column] = None
        frame = frame[SUMMARY_COLUMNS]
    frame.to_csv(out_path, sep="\t", index=False)


def write_json(payload: Dict[str, Any], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_predictions_tsv(rows: Iterable[Dict[str, Any]], out_path: Path) -> None:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        frame = pd.DataFrame(
            columns=[
                "run_id",
                "feature_set",
                "train_variant",
                "test_variant",
                "acceptor_label_type",
                "split",
                "threshold",
                "task",
                "label",
                "fasta_id",
                "y_true",
                "y_score",
                "y_margin",
            ]
        )
    frame.to_csv(out_path, sep="\t", index=False)
