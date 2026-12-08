#!/usr/bin/env python3
"""Held-out superclass score heatmaps for Figure 6 and Supplementary Figure 7."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_superclass(label):
    return label.replace("Fatty Acids and Conjugates", "Fatty acids & conjugates")


def superclass_heatmap(report, *, guarded):
    """Return mean held-out scores, per-cell records, metadata and the verified source archive."""
    from figure5_endpoint_stats import REGIMES, align
    from summary_figure_stats import REFERENCE, RES

    if report["reference"] != REFERENCE:
        raise ValueError("Endpoint statistics use a different benchmark")
    reference = RES / REFERENCE / "predictions_acceptor.npz"
    with np.load(reference, allow_pickle=True) as saved:
        ids = saved["enzyme_ids"].astype(str).tolist()
        all_names = saved["node_names"].astype(str)
        all_truth = saved["y_true"]
        cols = sorted((j for j, name in enumerate(all_names) if name.startswith("superclass::")),
                      key=lambda j: (-int(all_truth[:, j].sum()), all_names[j]))
        names = all_names[cols].tolist()
        truth = all_truth[:, cols]
    if set(names) != set(report["endpoints"]["superclass"]["node_names"]):
        raise ValueError("Endpoint statistics use a different superclass label space")
    regime = REGIMES[0 if guarded else 1]
    source, = [row["source"] for row in report["validation"]
               if (row["endpoint"], row["metric"], row["evaluation"], row["model"])
               == ("superclass", "macro_aupr", regime, "lr")]
    path = ROOT / source
    hashes = report["source_sha256"]
    for input_path in {path, reference}:
        if sha256(input_path) != hashes[str(input_path.relative_to(ROOT))]:
            raise ValueError(f"Prediction archive changed after endpoint analysis: {input_path}")
    scores = align(path, ids, names, truth)
    labels = [name.split("::", 1)[1] for name in names]
    evaluation = "LOUGO@70" if guarded else "LOOCV"
    counts = truth.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("Cannot average a superclass with no positive enzymes")
    means = truth.T @ scores / counts[:, None]
    top_columns = np.argmax(means, axis=1)
    frame = pd.DataFrame(means, index=labels, columns=labels)
    score_column = "mean_lougo_score" if guarded else "mean_loocv_score"
    cells = pd.DataFrame([
        {"true_superclass": row, "predicted_superclass": col,
         "n_positive_enzymes": int(counts[i]), score_column: float(means[i, j]),
         "is_row_maximum": bool(j == top_columns[i])}
        for i, row in enumerate(labels) for j, col in enumerate(labels)])
    metadata = {
        "status": "measured out-of-fold predictions",
        "source": str(path.relative_to(ROOT)), "source_sha256": sha256(path),
        "model": "ESMC-600M logistic, layer 35, C=0.1; StandardScaler fitted within each fold",
        "evaluation": evaluation,
        "benchmark_reference": REFERENCE,
        "score_field": "y_score (direct held-out scores; no post-hoc calibration)",
        "rows": labels, "columns": labels, "n_enzymes": len(ids),
        "order": "Descending current benchmark positive-enzyme count, then superclass name",
        "axis_label_numbers": {str(i): label for i, label in enumerate(labels, 1)},
        "axis_label_format": "True labels end with a parenthesized bold index; predicted labels show the matching bold index",
        "statistic": "Mean held-out score for the predicted column among all enzymes positive for the row label; multilabel enzymes contribute to each applicable row",
        "positive_enzymes_per_row": dict(zip(labels, counts.astype(int).tolist())),
        "row_maximum_marker": "Black circle at the highest mean score in each true-label row, filled on the diagonal (true = predicted) and open otherwise; exact ties use the first column in display order",
        "top_predicted_superclass_per_row": {label: labels[top_columns[i]]
                                             for i, label in enumerate(labels)},
        "colorbar": {"cmap": "plasma", "limits": [0, 1], "label": f"Mean {evaluation} score"},
    }
    return frame, cells, metadata, path


def draw_superclass_heatmap(fig, frame, rect, colorbar_x, evaluation):
    """Draw the score matrix and mark each row's highest mean score."""
    ax = fig.add_axes([rect[0] / 8.5, rect[1] / 11, rect[2] / 8.5, rect[3] / 11])
    labels = frame.index.tolist()
    size = len(labels)
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("#fafafa")
    mesh = ax.pcolormesh(np.arange(size + 1), np.arange(size + 1),
                         np.ma.masked_invalid(frame.to_numpy()),
                         cmap=cmap, vmin=0, vmax=1,
                         edgecolors="#dddddd", linewidth=.3)
    rows = np.flatnonzero(frame.notna().any(axis=1).to_numpy())
    if len(rows):
        columns = np.nanargmax(frame.to_numpy()[rows], axis=1)
        for on_diagonal, facecolor in ((False, "none"), (True, "black")):
            selected = (rows == columns) == on_diagonal
            ax.plot(columns[selected] + .5, rows[selected] + .5,
                    linestyle="none", marker="o", markersize=4.5,
                    markerfacecolor=facecolor, markeredgecolor="black",
                    markeredgewidth=.8, zorder=3,
                    gid="row-maxima-" + ("diagonal" if on_diagonal else "off-diagonal"))
    display = [display_superclass(label) for label in labels]
    ax.set(xlim=(0, size), ylim=(size, 0))
    ax.set_xticks(np.arange(size) + .5, [str(i) for i in range(1, size + 1)],
                  fontsize=6.2, fontweight="bold")
    ax.set_yticks(np.arange(size) + .5,
                  [rf"{label} ($\mathbf{{{i}}}$)" for i, label in enumerate(display, 1)],
                  fontsize=6.2)
    ax.tick_params(length=0, pad=2)
    ax.set_xlabel("Predicted acceptor superclass", fontsize=7, labelpad=4)
    ax.set_ylabel("True acceptor superclass", fontsize=7, labelpad=4)
    for spine in ax.spines.values():
        spine.set_linewidth(.65)
    cax = fig.add_axes([colorbar_x / 8.5, rect[1] / 11, .075 / 8.5, rect[3] / 11])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks([0, .25, .5, .75, 1])
    cb.ax.tick_params(labelsize=5.2, length=2, pad=2)
    cb.set_label(f"Mean {evaluation} score", fontsize=6.2, labelpad=4)
    cb.outline.set_linewidth(.4)
    return ax


def add_heatmap(fig, output, report, rect, colorbar_x, *, guarded, compact=False):
    """Draw the selected evaluation heatmap and export its numerical source tables."""
    import manuscript_style as MS

    frame, cells, metadata, source = superclass_heatmap(report, guarded=guarded)
    ax = draw_superclass_heatmap(fig, frame, rect, colorbar_x, metadata["evaluation"])
    if compact:
        for tick in ax.get_xticklabels():
            tick.set_gid(f"embedded-superclass-{tick.get_text()}")
            tick.set_fontsize(6.2)
    stem = output.stem + ("_lougo_heatmap" if guarded else "_loocv_heatmap")
    table = output.with_name(stem + ".tsv")
    table.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table, sep="\t", index_label="true_acceptor_superclass")
    cells.to_csv(output.with_name(stem + "_cells.tsv"), sep="\t", index=False)
    metadata["table"] = MS.source_name(table)
    return metadata, [source]
