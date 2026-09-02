#!/usr/bin/env python3
"""
Cross-label results heatmap for v12 prediction tables.

The heatmap places true labels on the y axis and predicted labels on the x axis,
ordered by the number of enzymes with that true label. Each cell shows the mean
activation (y_score) for the predicted label among enzymes that carry the true
label. Values are expected to fall in [0, 1] and are colored with a plasma
gradient similar to the acceptor_superclass_donor_network heatmap. When a
database JSON is supplied for acceptor_superclass, pathway fallbacks are used
for compounds missing superclass assignments.

Usage:
    python code/viz/cross_label_results_heatmap.py \
        data/ml/results/v12/20260318_174804/results/run_0/predictions_v12_0.tsv \
        --task acceptor_class \
        --per-feature-set \
        --acceptor-label-type class \
        --cluster-labels \
        --mark-cells \
        --output data/ml/results/v12/20260318_174804/results/cross_label_results_heatmap_v12.pdf
"""

import argparse
import itertools
import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

NA_VALUES = {"", "NA", "N/A", None}
UNCLASSIFIED_SUPERCLASS = "Unclassified"
PATHWAY_SUFFIX = " (p)"
FEATURE_SET_ALIASES = {
    "concat": "esm3_concat",
    "esm3_concat": "esm3_concat",
    "func_logit": "esm3_func_logit",
    "esm3_func_logit": "esm3_func_logit",
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}
SPLIT_ALIASES = {
    "train": "loocv",
    "loocv": "loocv",
    "test": "test",
}
SPLIT_DISPLAY_NAMES = {
    "loocv": "train",
    "test": "test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a cross-label results heatmap (true y vs predicted x) "
            "from class prediction tables."
        )
    )
    parser.add_argument(
        "predictions",
        type=Path,
        help="Path to predictions TSV (legacy tables or v12 predictions_v12_*.tsv).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("results/figures/ml/03_results_funcpred_ai_homology_guarded/cross_label_results_heatmap.svg"),
        help=(
            "Where to save the heatmap image "
            "(default: results/figures/ml/03_results_funcpred_ai_homology_guarded/cross_label_results_heatmap.svg)."
        ),
    )
    parser.add_argument(
        "--task",
        help=(
            "Task name to filter (e.g., acceptor, acceptor_class, donor). "
            "If omitted, prefer acceptor_class, then acceptor, then donor."
        ),
    )
    parser.add_argument(
        "--split",
        help=(
            "Optional split filter for battery results. Use 'train' (default) "
            "or 'test'. Legacy 'loocv' is accepted as an alias for 'train'."
        ),
    )
    parser.add_argument(
        "--database",
        type=Path,
        help=(
            "Optional enzyme/compound JSON database (e.g., data/database/BAHDv8.pfam.og.struct.json). "
            "When provided for acceptor_superclass, pathway fallbacks are used to "
            "assign true labels when superclasses are missing."
        ),
    )
    parser.add_argument(
        "--threshold",
        help=(
            "Threshold label to filter (e.g., all_sequences or a numeric identity label). "
            "If omitted, split-specific defaults are preferred (max_identity_100 "
            "for train, test_set for test, all_sequences otherwise)."
        ),
    )
    parser.add_argument(
        "--embedding",
        help="Restrict to a specific embedding column value (e.g., residue_mean_pool).",
    )
    parser.add_argument(
        "--model",
        help="Restrict to a specific model column value (for neural pooling outputs).",
    )
    parser.add_argument(
        "--feature-set",
        help="Restrict to a specific feature_set value (v12 predictions).",
    )
    parser.add_argument(
        "--per-feature-set",
        "--per-battery-mode",
        dest="per_feature_set",
        action="store_true",
        help=(
            "When multiple feature_set values are present, write one independent output "
            "per feature_set by appending the feature_set name to the output path. "
            "Ignored when --feature-set is provided."
        ),
    )
    parser.add_argument(
        "--train-variant",
        help="Optional advanced filter for a specific train_variant value (v12 predictions).",
    )
    parser.add_argument(
        "--test-variant",
        help="Optional advanced filter for a specific test_variant value (v12 predictions).",
    )
    parser.add_argument(
        "--acceptor-label-type",
        help="Restrict to a specific acceptor_label_type value (v12 predictions).",
    )
    parser.add_argument(
        "--figure-size",
        nargs=2,
        type=float,
        metavar=("WIDTH", "HEIGHT"),
        default=(12.0, 9.0),
        help="Figure size in inches (default: 12 9).",
    )
    parser.add_argument(
        "--cluster-labels",
        action="store_true",
        help=(
            "Apply hierarchical clustering to labels using column activations; "
            "when row/column labels match, both axes share the clustered order."
        ),
    )
    parser.add_argument(
        "--mark-cells",
        action="store_true",
        help=(
            "Mark cells whose activation exceeds the configured thresholds "
            "(default: hollow >0.5, filled >0.7)."
        ),
    )
    parser.add_argument(
        "--mark-threshold",
        "--box-threshold",
        dest="mark_threshold",
        type=float,
        default=0.5,
        help="Activation threshold for marking cells when --mark-cells is set (default: 0.5).",
    )
    parser.add_argument(
        "--mark-filled-threshold",
        type=float,
        default=0.7,
        help=(
            "Activation threshold for filled black markers when --mark-cells is set "
            "(default: 0.7)."
        ),
    )
    parser.add_argument(
        "--pci-output",
        type=Path,
        help="Write a Pairwise Confusion Index TSV (defaults to heatmap output path with .pci.tsv).",
    )
    parser.add_argument(
        "--pci-merge-threshold",
        type=float,
        default=0.7,
        help="Minimum symmetric Pairwise Confusion Index required to merge labels (default: 0.7).",
    )
    parser.add_argument(
        "--pci-directional-floor",
        type=float,
        default=0.7,
        help="Minimum directional activation required in both directions to merge labels (default: 0.7).",
    )
    parser.add_argument(
        "--test-predictions",
        type=Path,
        help=(
            "Optional test-set predictions TSV. When provided, a second heatmap is "
            "rendered using the same label ordering derived from the first heatmap."
        ),
    )
    parser.add_argument(
        "--test-output",
        type=Path,
        help="Where to save the test-set heatmap image (defaults to output with _test suffix).",
    )
    parser.add_argument(
        "--title",
        help="Optional custom plot title.",
    )
    return parser.parse_args()


def _choose_value(
    values: Sequence[str],
    preferred: Optional[str] = None,
) -> Optional[str]:
    """Pick a value from a sequence, preferring a specific option when available."""
    if not values:
        return None
    if preferred and preferred in values:
        return preferred
    return values[0]


def _feature_set_candidates(value: str) -> set[str]:
    canonical = FEATURE_SET_ALIASES.get(str(value), str(value))
    candidates = {canonical}
    for raw, alias in FEATURE_SET_ALIASES.items():
        if alias == canonical:
            candidates.add(raw)
    return candidates


def _canonical_feature_set(value: str) -> str:
    return FEATURE_SET_ALIASES.get(str(value), str(value))


def _feature_set_sort_key(value: str) -> tuple[int, str]:
    canonical = _canonical_feature_set(value)
    preferred_order = (
        "esmc_seq_embed",
        "esm3_struc_embed",
        "esm3_func_logit",
        "esm3_concat",
    )
    try:
        index = preferred_order.index(canonical)
    except ValueError:
        index = len(preferred_order)
    return index, canonical


def _validate_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in predictions file.")


def _choose_task(df: pd.DataFrame, requested: Optional[str]) -> str:
    _validate_column(df, "task")
    available = list(df["task"].dropna().unique())
    if requested:
        if requested not in available:
            raise SystemExit(
                f"Requested task '{requested}' not found. Available tasks: {available}"
            )
        return requested
    for preferred in ("acceptor_class", "acceptor", "donor"):
        if preferred in available:
            return preferred
    if not available:
        raise SystemExit("No task values found in predictions.")
    return str(available[0])


def _choose_threshold(
    thresholds: Sequence[str],
    requested: Optional[str],
    split: Optional[str],
) -> Optional[str]:
    if requested:
        return requested
    preferred = "all_sequences"
    if split == "test":
        preferred = "test_set"
    elif split == "loocv":
        preferred = "max_identity_100"
    return _choose_value(thresholds, preferred=preferred)


def _normalize_requested_split(split: Optional[str]) -> Optional[str]:
    if split is None:
        return None
    normalized = SPLIT_ALIASES.get(str(split).lower())
    if normalized is None:
        valid = ", ".join(sorted({"train", "test"}))
        raise SystemExit(f"Unsupported split '{split}'. Use one of: {valid}.")
    return normalized


def _display_split_name(split: Optional[str]) -> Optional[str]:
    if split is None:
        return None
    return SPLIT_DISPLAY_NAMES.get(split, split)


def _label_order(counts: dict[str, int], labels: Iterable[str]) -> list[str]:
    """Order labels by descending count (then alphabetical)."""
    return sorted(labels, key=lambda lbl: (-counts.get(lbl, 0), lbl.lower()))


def _load_database(json_path: Path) -> Dict[str, dict]:
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected database format in {json_path}")
    return payload


def _resolve_database_path(requested: Optional[Path]) -> Optional[Path]:
    if requested is not None:
        return requested
    default_path = Path("data/database/BAHDv8.pfam.og.struct.json")
    if default_path.is_file():
        return default_path
    return None


def _normalize_npclassifier_field(values: Iterable[str] | str | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        iter_values: Iterable[str] = [values]
    else:
        iter_values = values
    cleaned: list[str] = []
    for raw in iter_values:
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item or item.upper() in NA_VALUES:
            continue
        cleaned.append(item)
    return cleaned


def _resolve_superclass_label(record: Mapping[str, object]) -> str:
    npclassifier = record.get("npclassifier") or {}
    super_candidates = _normalize_npclassifier_field(npclassifier.get("superclass_results"))
    pathway_candidates = _normalize_npclassifier_field(npclassifier.get("pathway_results"))
    if super_candidates:
        return super_candidates[0]
    if pathway_candidates:
        return f"{pathway_candidates[0]}{PATHWAY_SUFFIX}"
    return UNCLASSIFIED_SUPERCLASS


def _build_acceptor_superclass_lookup(
    compounds: Mapping[str, Mapping[str, object]],
) -> Dict[str, str]:
    alias_to_superclass: Dict[str, str] = {}
    for compound_name, info in compounds.items():
        if not info.get("is_acceptor"):
            continue
        label = _resolve_superclass_label(info)
        names = {compound_name}
        canonical = info.get("canonical_name")
        if isinstance(canonical, str) and canonical:
            names.add(canonical)
        for alt in info.get("alternative_names") or []:
            if isinstance(alt, str) and alt:
                names.add(alt)
        for name in names:
            alias_to_superclass[name] = label
    return alias_to_superclass


def _build_acceptor_class_lookup(
    compounds: Mapping[str, Mapping[str, object]],
) -> Dict[str, Set[str]]:
    alias_to_classes: Dict[str, Set[str]] = {}
    for compound_name, info in compounds.items():
        if not info.get("is_acceptor"):
            continue
        npclassifier = info.get("npclassifier") or {}
        classes = set(_normalize_npclassifier_field(npclassifier.get("class_results")))
        if not classes:
            continue
        names = {compound_name}
        canonical = info.get("canonical_name")
        if isinstance(canonical, str) and canonical:
            names.add(canonical)
        for alt in info.get("alternative_names") or []:
            if isinstance(alt, str) and alt:
                names.add(alt)
        for name in names:
            alias_to_classes[name] = set(classes)
    return alias_to_classes


def _derive_true_labels_with_fallback(
    df: pd.DataFrame,
    database_path: Path,
) -> Dict[str, Set[str]]:
    payload = _load_database(database_path)
    compounds = payload.get("compounds") or {}
    enzymes = payload.get("enzymes") or {}
    if not isinstance(compounds, dict) or not isinstance(enzymes, dict):
        raise ValueError(f"Database missing compounds/enzymes tables: {database_path}")

    alias_to_superclass = _build_acceptor_superclass_lookup(compounds)
    fasta_ids = set(df["fasta_id"].unique())
    true_labels: Dict[str, Set[str]] = {}
    for enzyme_id, enzyme in enzymes.items():
        fasta_id = enzyme.get("fasta_id") or enzyme_id
        if fasta_id not in fasta_ids:
            continue
        labels: Set[str] = set()
        for compound_name in enzyme.get("associated_compounds") or []:
            label = alias_to_superclass.get(compound_name)
            if label:
                labels.add(label)
        if labels:
            true_labels[fasta_id] = labels
    return true_labels


def _build_shared_training_compound_class_pair_counts(
    database_path: Optional[Path],
    training_fasta_ids: Set[str],
) -> Dict[frozenset[str], int]:
    if database_path is None or not training_fasta_ids:
        return {}
    payload = _load_database(database_path)
    compounds = payload.get("compounds") or {}
    enzymes = payload.get("enzymes") or {}
    if not isinstance(compounds, dict) or not isinstance(enzymes, dict):
        raise ValueError(f"Database missing compounds/enzymes tables: {database_path}")

    alias_to_classes = _build_acceptor_class_lookup(compounds)
    pair_to_compounds: Dict[frozenset[str], Set[str]] = defaultdict(set)
    for enzyme in enzymes.values():
        fasta_id = enzyme.get("fasta_id") or enzyme.get("enzyme_id")
        if fasta_id not in training_fasta_ids:
            continue
        for compound_name in enzyme.get("associated_compounds") or []:
            classes = alias_to_classes.get(compound_name)
            if not classes or len(classes) < 2:
                continue
            for label_i, label_j in itertools.combinations(sorted(classes), 2):
                pair_to_compounds[frozenset((label_i, label_j))].add(str(compound_name))
    return {pair: len(compounds) for pair, compounds in pair_to_compounds.items()}


def _build_shared_positive_enzyme_pair_counts(df: pd.DataFrame) -> Dict[frozenset[str], int]:
    positives = df[df["y_true"] == 1][["fasta_id", "label"]].copy()
    if positives.empty:
        return {}
    positives["fasta_id"] = positives["fasta_id"].astype(str)
    positives["label"] = positives["label"].astype(str)
    labels_by_fasta = (
        positives.groupby("fasta_id")["label"]
        .apply(lambda values: sorted(set(values.tolist())))
        .to_dict()
    )
    pair_counts: Dict[frozenset[str], int] = defaultdict(int)
    for labels in labels_by_fasta.values():
        if len(labels) < 2:
            continue
        for label_i, label_j in itertools.combinations(labels, 2):
            pair_counts[frozenset((label_i, label_j))] += 1
    return dict(pair_counts)


def build_activation_matrix(
    df: pd.DataFrame,
    true_labels_by_fasta: Optional[Mapping[str, Set[str]]] = None,
) -> Tuple[np.ndarray, list[str], list[str], dict[str, int]]:
    """Return (matrix, row_labels, col_labels, true_counts)."""
    predicted_labels = sorted(df["label"].unique())
    if true_labels_by_fasta is None:
        positives = df[df["y_true"] == 1]
        true_sets = (
            positives.groupby("label")["fasta_id"]
            .apply(lambda vals: set(vals.tolist()))
            .to_dict()
        )
    else:
        true_sets: Dict[str, Set[str]] = {}
        for fasta_id, labels in true_labels_by_fasta.items():
            for label in labels:
                true_sets.setdefault(label, set()).add(fasta_id)

    true_counts = {label: len(ids) for label, ids in true_sets.items()}
    row_labels = _label_order(true_counts, true_sets.keys())
    if not row_labels:
        row_labels = []
    col_labels = _label_order(true_counts, predicted_labels)

    score_pivot = df.pivot_table(
        index="fasta_id",
        columns="label",
        values="y_score",
        aggfunc="mean",
    )
    matrix = np.full((len(row_labels), len(col_labels)), np.nan, dtype=float)
    for row_idx, true_label in enumerate(row_labels):
        fasta_ids = true_sets.get(true_label, set())
        if not fasta_ids:
            continue
        subset = score_pivot.loc[score_pivot.index.intersection(fasta_ids)]
        if subset.empty:
            continue
        for col_idx, pred_label in enumerate(col_labels):
            values = subset.get(pred_label)
            if values is None:
                continue
            vals = values.dropna()
            if vals.empty:
                continue
            matrix[row_idx, col_idx] = float(vals.mean())
    return matrix, row_labels, col_labels, true_counts


def _hierarchical_order(mat: np.ndarray) -> Tuple[list[int], Optional[np.ndarray]]:
    if mat.shape[0] <= 1:
        return list(range(mat.shape[0])), None
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import pdist
    except ImportError:
        warnings.warn("SciPy not installed; falling back to default label ordering.", RuntimeWarning)
        return list(range(mat.shape[0])), None
    filled = np.nan_to_num(mat, nan=0.0)
    try:
        dist = pdist(filled, metric="euclidean")
        linkage_matrix = linkage(dist, method="average")
        order = leaves_list(linkage_matrix).tolist()
        return order, linkage_matrix
    except Exception as exc:
        warnings.warn(f"Failed to cluster labels ({exc}); using default ordering.", RuntimeWarning)
        return list(range(mat.shape[0])), None


def _resolve_orders(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    cluster: bool,
) -> Tuple[list[int], list[int], Optional[np.ndarray]]:
    row_order = list(range(len(row_labels)))
    row_linkage = None
    if cluster:
        row_order, row_linkage = _hierarchical_order(matrix)
    col_order = list(range(len(col_labels)))
    if cluster and len(row_labels) == len(col_labels) and list(row_labels) == list(col_labels):
        col_order = row_order
    return row_order, col_order, row_linkage


def plot_heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    output: Path,
    figure_size: Tuple[float, float],
    title: Optional[str],
    cluster: bool = False,
    mark_cells: bool = False,
    mark_threshold: float = 0.5,
    mark_filled_threshold: float = 0.7,
    row_order: Optional[Sequence[int]] = None,
    col_order: Optional[Sequence[int]] = None,
    row_linkage: Optional[np.ndarray] = None,
) -> None:
    """Render and save the heatmap."""
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("#ffffff")

    def _plot_scaled_dendrogram(
        ax: plt.Axes,
        linkage_matrix: Optional[np.ndarray],
        orientation: str,
        leaf_count: int,
    ) -> None:
        if linkage_matrix is None or leaf_count <= 1:
            ax.axis("off")
            return
        try:
            from scipy.cluster.hierarchy import dendrogram
        except ImportError:
            warnings.warn("SciPy not installed; skipping dendrogram overlays.", RuntimeWarning)
            ax.axis("off")
            return
        dend = dendrogram(linkage_matrix, orientation=orientation, no_plot=True, color_threshold=None)
        if not dend.get("icoord"):
            ax.axis("off")
            return

        def _scale(coords: list[float]) -> list[float]:
            # Default SciPy coordinates place leaves at 5, 15, 25...
            return [((value - 5.0) / 10.0) for value in coords]

        color = "#4d4d4d"
        linewidth = 1.0
        for icoord, dcoord in zip(dend["icoord"], dend["dcoord"]):
            scaled = _scale(icoord)
            if orientation in {"top", "bottom"}:
                xs = scaled
                ys = dcoord if orientation == "top" else [-val for val in dcoord]
            else:
                xs = dcoord if orientation == "right" else [-val for val in dcoord]
                ys = scaled
            ax.plot(xs, ys, color=color, linewidth=linewidth)
        if orientation in {"top", "bottom"}:
            ax.set_xlim(-0.5, leaf_count - 0.5)
        else:
            ax.set_ylim(-0.5, leaf_count - 0.5)
        ax.axis("off")

    masked = np.ma.masked_invalid(matrix)
    if row_order is None or col_order is None:
        row_order, col_order, row_linkage = _resolve_orders(
            masked, row_labels, col_labels, cluster
        )

    ordered_row_labels = [row_labels[idx] for idx in row_order]
    ordered_col_labels = [col_labels[idx] for idx in col_order]
    ordered_matrix = masked[np.ix_(row_order, col_order)]

    if cluster:
        fig = plt.figure(figsize=figure_size)
        gs = fig.add_gridspec(
            nrows=1,
            ncols=3,
            width_ratios=[24, 4.5, 1.2],
            wspace=0.05,
        )
        ax_heatmap = fig.add_subplot(gs[0, 0])
        ax_row_dend = fig.add_subplot(gs[0, 1])
        ax_color = fig.add_subplot(gs[0, 2])
        ax_col_dend = None
    else:
        fig, ax_heatmap = plt.subplots(figsize=figure_size)
        ax_col_dend = ax_row_dend = ax_color = None

    im = ax_heatmap.imshow(
        ordered_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )

    if mark_cells:
        # Use hollow circles for the lower threshold and filled circles for the higher threshold.
        filled_matrix = ordered_matrix.filled(np.nan)
        open_xs: list[float] = []
        open_ys: list[float] = []
        filled_xs: list[float] = []
        filled_ys: list[float] = []
        for row_idx in range(filled_matrix.shape[0]):
            for col_idx in range(filled_matrix.shape[1]):
                val = filled_matrix[row_idx, col_idx]
                if np.isnan(val):
                    continue
                if val > mark_filled_threshold:
                    filled_xs.append(col_idx)
                    filled_ys.append(row_idx)
                elif val > mark_threshold:
                    open_xs.append(col_idx)
                    open_ys.append(row_idx)
        if open_xs and open_ys:
            ax_heatmap.scatter(
                open_xs,
                open_ys,
                s=32,
                facecolors="none",
                edgecolors="#000000",
                linewidths=1.0,
                zorder=3,
            )
        if filled_xs and filled_ys:
            ax_heatmap.scatter(
                filled_xs,
                filled_ys,
                s=32,
                facecolors="#000000",
                edgecolors="#000000",
                linewidths=1.0,
                zorder=4,
            )

    ax_heatmap.set_xticks(np.arange(len(ordered_col_labels)))
    ax_heatmap.set_xticklabels(ordered_col_labels, rotation=45, ha="right", fontsize=8)
    ax_heatmap.set_yticks(np.arange(len(ordered_row_labels)))
    ax_heatmap.set_yticklabels(ordered_row_labels, fontsize=9)
    ax_heatmap.set_xticks(np.arange(-0.5, len(ordered_col_labels), 1.0), minor=True)
    ax_heatmap.set_yticks(np.arange(-0.5, len(ordered_row_labels), 1.0), minor=True)
    ax_heatmap.tick_params(axis="x", bottom=True, top=False, labelbottom=True, length=3)
    ax_heatmap.tick_params(axis="y", left=True, right=False, labelleft=True, length=3)
    ax_heatmap.tick_params(which="minor", bottom=False, left=False)
    ax_heatmap.grid(which="minor", color="#d3d3d3", linestyle="-", linewidth=0.35)
    ax_heatmap.set_xlabel("Predicted Label")
    ax_heatmap.set_ylabel("True Label")
    if title:
        ax_heatmap.set_title(title, fontsize=14, pad=16)

    if cluster:
        _plot_scaled_dendrogram(
            ax_row_dend, row_linkage, orientation="right", leaf_count=len(ordered_row_labels)
        )

    if cluster:
        cbar = fig.colorbar(im, cax=ax_color)
    else:
        cbar = fig.colorbar(im, ax=ax_heatmap, fraction=0.046, pad=0.04)
    ticks = np.linspace(0.0, 1.0, 11)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{tick:.1f}" for tick in ticks])
    cbar.set_label("Mean Activation", rotation=270, labelpad=12)

    if cluster:
        fig.subplots_adjust(left=0.18, bottom=0.25, right=0.93, top=0.95)
    else:
        fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_heatmap_panel(
    fig: plt.Figure,
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: Optional[str],
    figure_size: Tuple[float, float],
    cluster: bool,
    mark_cells: bool,
    mark_threshold: float,
    mark_filled_threshold: float,
    row_order: Optional[Sequence[int]] = None,
    col_order: Optional[Sequence[int]] = None,
    row_linkage: Optional[np.ndarray] = None,
    ax_heatmap: Optional[plt.Axes] = None,
    ax_row_dend: Optional[plt.Axes] = None,
    ax_color: Optional[plt.Axes] = None,
) -> None:
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("#ffffff")

    def _plot_scaled_dendrogram(
        ax: Optional[plt.Axes],
        linkage_matrix: Optional[np.ndarray],
        orientation: str,
        leaf_count: int,
    ) -> None:
        if ax is None:
            return
        if linkage_matrix is None or leaf_count <= 1:
            ax.axis("off")
            return
        try:
            from scipy.cluster.hierarchy import dendrogram
        except ImportError:
            warnings.warn("SciPy not installed; skipping dendrogram overlays.", RuntimeWarning)
            ax.axis("off")
            return
        dend = dendrogram(linkage_matrix, orientation=orientation, no_plot=True, color_threshold=None)
        if not dend.get("icoord"):
            ax.axis("off")
            return

        def _scale(coords: list[float]) -> list[float]:
            return [((value - 5.0) / 10.0) for value in coords]

        for icoord, dcoord in zip(dend["icoord"], dend["dcoord"]):
            scaled = _scale(icoord)
            xs = dcoord if orientation == "right" else [-val for val in dcoord]
            ys = scaled
            ax.plot(xs, ys, color="#4d4d4d", linewidth=1.0)
        ax.set_ylim(-0.5, leaf_count - 0.5)
        ax.axis("off")

    masked = np.ma.masked_invalid(matrix)
    if row_order is None or col_order is None:
        row_order, col_order, row_linkage = _resolve_orders(
            masked, row_labels, col_labels, cluster
        )

    ordered_row_labels = [row_labels[idx] for idx in row_order]
    ordered_col_labels = [col_labels[idx] for idx in col_order]
    ordered_matrix = masked[np.ix_(row_order, col_order)]

    if ax_heatmap is None:
        fig, ax_heatmap = plt.subplots(figsize=figure_size)
        ax_row_dend = None
        ax_color = None

    im = ax_heatmap.imshow(
        ordered_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )

    if mark_cells:
        filled_matrix = ordered_matrix.filled(np.nan)
        open_xs: list[float] = []
        open_ys: list[float] = []
        filled_xs: list[float] = []
        filled_ys: list[float] = []
        for row_idx in range(filled_matrix.shape[0]):
            for col_idx in range(filled_matrix.shape[1]):
                val = filled_matrix[row_idx, col_idx]
                if np.isnan(val):
                    continue
                if val > mark_filled_threshold:
                    filled_xs.append(col_idx)
                    filled_ys.append(row_idx)
                elif val > mark_threshold:
                    open_xs.append(col_idx)
                    open_ys.append(row_idx)
        if open_xs and open_ys:
            ax_heatmap.scatter(
                open_xs,
                open_ys,
                s=32,
                facecolors="none",
                edgecolors="#000000",
                linewidths=1.0,
                zorder=3,
            )
        if filled_xs and filled_ys:
            ax_heatmap.scatter(
                filled_xs,
                filled_ys,
                s=32,
                facecolors="#000000",
                edgecolors="#000000",
                linewidths=1.0,
                zorder=4,
            )

    ax_heatmap.set_xticks(np.arange(len(ordered_col_labels)))
    ax_heatmap.set_xticklabels(ordered_col_labels, rotation=45, ha="right", fontsize=8)
    ax_heatmap.set_yticks(np.arange(len(ordered_row_labels)))
    ax_heatmap.set_yticklabels(ordered_row_labels, fontsize=9)
    ax_heatmap.set_xticks(np.arange(-0.5, len(ordered_col_labels), 1.0), minor=True)
    ax_heatmap.set_yticks(np.arange(-0.5, len(ordered_row_labels), 1.0), minor=True)
    ax_heatmap.tick_params(axis="x", bottom=True, top=False, labelbottom=True, length=3)
    ax_heatmap.tick_params(axis="y", left=True, right=False, labelleft=True, length=3)
    ax_heatmap.tick_params(which="minor", bottom=False, left=False)
    ax_heatmap.grid(which="minor", color="#d3d3d3", linestyle="-", linewidth=0.35)
    ax_heatmap.set_xlabel("Predicted Label")
    ax_heatmap.set_ylabel("True Label")
    if title:
        ax_heatmap.set_title(title, fontsize=14, pad=16)

    if cluster:
        _plot_scaled_dendrogram(
            ax_row_dend, row_linkage, orientation="right", leaf_count=len(ordered_row_labels)
        )

    if ax_color is None:
        cbar = fig.colorbar(im, ax=ax_heatmap, fraction=0.046, pad=0.04)
    else:
        cbar = fig.colorbar(im, cax=ax_color)
    ticks = np.linspace(0.0, 1.0, 11)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{tick:.1f}" for tick in ticks])
    cbar.set_label("Mean Activation", rotation=270, labelpad=12)


def plot_stacked_heatmaps(
    top_matrix: np.ndarray,
    top_row_labels: Sequence[str],
    top_col_labels: Sequence[str],
    bottom_matrix: np.ndarray,
    bottom_row_labels: Sequence[str],
    bottom_col_labels: Sequence[str],
    output: Path,
    figure_size: Tuple[float, float],
    top_title: Optional[str],
    bottom_title: Optional[str],
    cluster: bool = False,
    mark_cells: bool = False,
    mark_threshold: float = 0.5,
    mark_filled_threshold: float = 0.7,
) -> None:
    width_ratios = [24, 4.5, 1.2] if cluster else [24, 1.2]
    fig = plt.figure(figsize=(figure_size[0], figure_size[1] * 1.85))
    gs = fig.add_gridspec(
        nrows=2,
        ncols=len(width_ratios),
        width_ratios=width_ratios,
        hspace=0.5,
        wspace=0.08 if cluster else 0.12,
    )

    top_row_order, top_col_order, top_row_linkage = _resolve_orders(
        np.ma.masked_invalid(top_matrix), top_row_labels, top_col_labels, cluster
    )
    bottom_row_order, bottom_col_order, bottom_row_linkage = _resolve_orders(
        np.ma.masked_invalid(bottom_matrix), bottom_row_labels, bottom_col_labels, cluster
    )

    top_heat = fig.add_subplot(gs[0, 0])
    bottom_heat = fig.add_subplot(gs[1, 0])
    if cluster:
        top_dend = fig.add_subplot(gs[0, 1])
        bottom_dend = fig.add_subplot(gs[1, 1])
        top_cax = fig.add_subplot(gs[0, 2])
        bottom_cax = fig.add_subplot(gs[1, 2])
    else:
        top_dend = bottom_dend = None
        top_cax = fig.add_subplot(gs[0, 1])
        bottom_cax = fig.add_subplot(gs[1, 1])

    _draw_heatmap_panel(
        fig=fig,
        matrix=top_matrix,
        row_labels=top_row_labels,
        col_labels=top_col_labels,
        title=top_title,
        figure_size=figure_size,
        cluster=cluster,
        mark_cells=mark_cells,
        mark_threshold=mark_threshold,
        mark_filled_threshold=mark_filled_threshold,
        row_order=top_row_order,
        col_order=top_col_order,
        row_linkage=top_row_linkage,
        ax_heatmap=top_heat,
        ax_row_dend=top_dend,
        ax_color=top_cax,
    )
    _draw_heatmap_panel(
        fig=fig,
        matrix=bottom_matrix,
        row_labels=bottom_row_labels,
        col_labels=bottom_col_labels,
        title=bottom_title,
        figure_size=figure_size,
        cluster=cluster,
        mark_cells=mark_cells,
        mark_threshold=mark_threshold,
        mark_filled_threshold=mark_filled_threshold,
        row_order=bottom_row_order,
        col_order=bottom_col_order,
        row_linkage=bottom_row_linkage,
        ax_heatmap=bottom_heat,
        ax_row_dend=bottom_dend,
        ax_color=bottom_cax,
    )

    fig.subplots_adjust(left=0.18, bottom=0.08, right=0.94, top=0.96)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_pairwise_confusion(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    shared_training_compound_pair_counts: Optional[Mapping[frozenset[str], int]] = None,
    shared_positive_enzyme_pair_counts: Optional[Mapping[frozenset[str], int]] = None,
) -> pd.DataFrame:
    """Compute pairwise confusion index (mean of off-diagonal activations) between label pairs."""
    if list(row_labels) != list(col_labels):
        return pd.DataFrame(
            columns=[
                "label_i",
                "label_j",
                "pci",
                "mean_i_to_j",
                "mean_j_to_i",
                "shared_compound_in_training",
                "shared_positive_enzymes_in_training",
            ]
        )
    data: list[dict[str, object]] = []
    for i in range(len(row_labels)):
        for j in range(i + 1, len(row_labels)):
            a_to_b = matrix[i, j]
            b_to_a = matrix[j, i]
            if np.isnan(a_to_b) and np.isnan(b_to_a):
                continue
            pci = float(np.nanmean([a_to_b, b_to_a]))
            label_pair = frozenset((row_labels[i], row_labels[j]))
            shared_compound_count = 0
            if shared_training_compound_pair_counts is not None:
                shared_compound_count = int(shared_training_compound_pair_counts.get(label_pair, 0))
            shared_positive_enzyme_count = 0
            if shared_positive_enzyme_pair_counts is not None:
                shared_positive_enzyme_count = int(shared_positive_enzyme_pair_counts.get(label_pair, 0))
            data.append(
                {
                    "label_i": row_labels[i],
                    "label_j": row_labels[j],
                    "pci": pci,
                    "mean_i_to_j": a_to_b,
                    "mean_j_to_i": b_to_a,
                    "shared_compound_in_training": shared_compound_count,
                    "shared_positive_enzymes_in_training": shared_positive_enzyme_count,
                }
            )
    df = pd.DataFrame(data)
    if not df.empty:
        df.sort_values("pci", ascending=False, inplace=True, ignore_index=True)
    return df


def _derive_merge_groups(
    pci_df: pd.DataFrame,
    labels: Sequence[str],
    pci_threshold: float,
    directional_floor: float,
) -> Tuple[Dict[str, str], list[list[str]]]:
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for _, row in pci_df.iterrows():
        pci = row.get("pci")
        forward = row.get("mean_i_to_j")
        reverse = row.get("mean_j_to_i")
        if pd.isna(pci) or float(pci) < pci_threshold:
            continue
        if pd.isna(forward) or float(forward) < directional_floor:
            continue
        if pd.isna(reverse) or float(reverse) < directional_floor:
            continue
        label_i = str(row["label_i"])
        label_j = str(row["label_j"])
        adjacency[label_i].add(label_j)
        adjacency[label_j].add(label_i)

    label_order = {label: idx for idx, label in enumerate(labels)}
    visited: Set[str] = set()
    groups: list[list[str]] = []
    for label in labels:
        if label in visited:
            continue
        stack = [label]
        component: list[str] = []
        visited.add(label)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in sorted(adjacency.get(current, set()), key=lambda item: label_order.get(item, 10**9)):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                stack.append(neighbor)
        groups.append(sorted(component, key=lambda item: label_order.get(item, 10**9)))

    label_to_group: Dict[str, str] = {}
    for members in groups:
        group_label = " + ".join(sorted(members, key=str.lower))
        for member in members:
            label_to_group[member] = group_label
    return label_to_group, groups


def _collapse_predictions_by_group(
    df: pd.DataFrame,
    label_to_group: Mapping[str, str],
) -> pd.DataFrame:
    corrected = df.copy()
    corrected["label"] = corrected["label"].map(lambda label: label_to_group.get(str(label), str(label)))
    group_cols = [col for col in corrected.columns if col not in {"y_true", "y_score", "y_margin"}]
    agg_spec: Dict[str, str] = {"y_true": "max", "y_score": "max"}
    if "y_margin" in corrected.columns:
        agg_spec["y_margin"] = "max"
    corrected = (
        corrected.groupby(group_cols, dropna=False, as_index=False)
        .agg(agg_spec)
    )
    return corrected


def _collapse_true_labels_by_group(
    true_labels_by_fasta: Optional[Mapping[str, Set[str]]],
    label_to_group: Mapping[str, str],
) -> Optional[Dict[str, Set[str]]]:
    if true_labels_by_fasta is None:
        return None
    grouped: Dict[str, Set[str]] = {}
    for fasta_id, labels in true_labels_by_fasta.items():
        remapped = {label_to_group.get(label, label) for label in labels}
        if remapped:
            grouped[fasta_id] = remapped
    return grouped


def _align_matrix_to_labels(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    target_row_labels: Sequence[str],
    target_col_labels: Sequence[str],
) -> np.ndarray:
    row_index = {label: idx for idx, label in enumerate(row_labels)}
    col_index = {label: idx for idx, label in enumerate(col_labels)}
    aligned = np.full((len(target_row_labels), len(target_col_labels)), np.nan, dtype=float)
    for i, row_label in enumerate(target_row_labels):
        src_row = row_index.get(row_label)
        if src_row is None:
            continue
        for j, col_label in enumerate(target_col_labels):
            src_col = col_index.get(col_label)
            if src_col is None:
                continue
            aligned[i, j] = matrix[src_row, src_col]
    return aligned


def _append_suffix_to_path(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def _merge_json_output_path(output: Path, df: pd.DataFrame) -> Path:
    feature_tag = None
    if "feature_set" in df.columns:
        feature_sets = sorted(
            {_canonical_feature_set(value) for value in df["feature_set"].dropna().astype(str)}
        )
        if len(feature_sets) == 1:
            feature_tag = feature_sets[0]
    if feature_tag is None:
        return output.with_name("cross_label_merges.json")
    return output.with_name(f"cross_label_merges_{feature_tag}.json")


def _prepare_predictions_df(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, str, Optional[str], Optional[str]]:
    for col in ("task", "label", "fasta_id", "y_true", "y_score"):
        _validate_column(df, col)

    requested_split = _normalize_requested_split(args.split) if args.split else None
    if requested_split and "split" not in df.columns:
        raise SystemExit("Requested --split, but 'split' column is missing.")
    if "split" in df.columns:
        split_values = list(df["split"].dropna().unique())
        split = (
            requested_split
            if requested_split
            else _choose_value(split_values, preferred=_normalize_requested_split("train"))
        )
        if split:
            df = df[df["split"] == split]
    else:
        split = requested_split

    task = _choose_task(df, args.task)
    df = df[df["task"] == task]
    if df.empty:
        raise SystemExit(f"No rows remain after filtering for task '{task}'.")

    if args.model:
        _validate_column(df, "model")
        df = df[df["model"] == args.model]
        if df.empty:
            raise SystemExit(f"No rows remain after filtering for model '{args.model}'.")

    if args.embedding:
        _validate_column(df, "embedding")
        df = df[df["embedding"] == args.embedding]
        if df.empty:
            raise SystemExit(
                f"No rows remain after filtering for embedding '{args.embedding}'."
            )
    elif "embedding" in df.columns:
        embeddings = list(df["embedding"].dropna().unique())
        chosen = _choose_value(embeddings, preferred="residue_mean_pool")
        if chosen:
            df = df[df["embedding"] == chosen]

    if args.feature_set:
        _validate_column(df, "feature_set")
        candidates = _feature_set_candidates(args.feature_set)
        df = df[df["feature_set"].astype(str).isin(candidates)]
        if df.empty:
            raise SystemExit(
                f"No rows remain after filtering for feature_set '{args.feature_set}'."
            )

    if args.train_variant:
        _validate_column(df, "train_variant")
        df = df[df["train_variant"] == args.train_variant]
        if df.empty:
            raise SystemExit(
                f"No rows remain after filtering for train_variant '{args.train_variant}'."
            )

    if args.test_variant:
        _validate_column(df, "test_variant")
        df = df[df["test_variant"] == args.test_variant]
        if df.empty:
            raise SystemExit(
                f"No rows remain after filtering for test_variant '{args.test_variant}'."
            )

    if args.acceptor_label_type:
        _validate_column(df, "acceptor_label_type")
        df = df[df["acceptor_label_type"] == args.acceptor_label_type]
        if df.empty:
            raise SystemExit(
                "No rows remain after filtering for "
                f"acceptor_label_type '{args.acceptor_label_type}'."
            )

    thresholds = list(df["threshold"].dropna().unique()) if "threshold" in df.columns else []
    threshold = _choose_threshold(thresholds, args.threshold, split)
    if threshold:
        _validate_column(df, "threshold")
        df = df[df["threshold"] == threshold]
    if df.empty:
        raise SystemExit("No rows remain after applying threshold/embedding filters.")
    return df, task, split, threshold


def _prepare_test_predictions_df(
    df: pd.DataFrame,
    args: argparse.Namespace,
    task: str,
) -> tuple[pd.DataFrame, str, Optional[str], Optional[str]]:
    for col in ("task", "label", "fasta_id", "y_true", "y_score", "threshold"):
        _validate_column(df, col)

    test_task = _choose_task(df, args.task or task)
    df = df[df["task"] == test_task]
    if df.empty:
        raise SystemExit(f"No test rows remain after filtering for task '{test_task}'.")

    requested_split = _normalize_requested_split(args.split) if args.split else None
    if "split" in df.columns:
        test_split_values = list(df["split"].dropna().unique())
        preferred_split = requested_split if requested_split else _normalize_requested_split("test")
        test_split = _choose_value(test_split_values, preferred=preferred_split)
        if test_split:
            df = df[df["split"] == test_split]
    else:
        test_split = requested_split

    if args.model:
        _validate_column(df, "model")
        df = df[df["model"] == args.model]
        if df.empty:
            raise SystemExit(f"No test rows remain after filtering for model '{args.model}'.")

    if args.embedding:
        _validate_column(df, "embedding")
        df = df[df["embedding"] == args.embedding]
        if df.empty:
            raise SystemExit(
                f"No test rows remain after filtering for embedding '{args.embedding}'."
            )
    elif "embedding" in df.columns:
        embeddings = list(df["embedding"].dropna().unique())
        chosen = _choose_value(embeddings, preferred="residue_mean_pool")
        if chosen:
            df = df[df["embedding"] == chosen]

    if args.feature_set:
        _validate_column(df, "feature_set")
        candidates = _feature_set_candidates(args.feature_set)
        df = df[df["feature_set"].astype(str).isin(candidates)]
        if df.empty:
            raise SystemExit(
                f"No test rows remain after filtering for feature_set '{args.feature_set}'."
            )

    if args.train_variant:
        _validate_column(df, "train_variant")
        df = df[df["train_variant"] == args.train_variant]
        if df.empty:
            raise SystemExit(
                f"No test rows remain after filtering for train_variant '{args.train_variant}'."
            )

    if args.test_variant:
        _validate_column(df, "test_variant")
        df = df[df["test_variant"] == args.test_variant]
        if df.empty:
            raise SystemExit(
                f"No test rows remain after filtering for test_variant '{args.test_variant}'."
            )

    if args.acceptor_label_type:
        _validate_column(df, "acceptor_label_type")
        df = df[df["acceptor_label_type"] == args.acceptor_label_type]
        if df.empty:
            raise SystemExit(
                "No test rows remain after filtering for "
                f"acceptor_label_type '{args.acceptor_label_type}'."
            )

    test_thresholds = list(df["threshold"].dropna().unique())
    test_threshold = _choose_threshold(test_thresholds, args.threshold, test_split)
    if test_threshold:
        df = df[df["threshold"] == test_threshold]
    if df.empty:
        raise SystemExit("No test rows remain after applying threshold/embedding filters.")
    return df, test_task, test_split, test_threshold


def _mode_title_suffix(df: pd.DataFrame) -> str:
    if "feature_set" not in df.columns:
        return ""
    feature_sets = sorted({_canonical_feature_set(value) for value in df["feature_set"].dropna().astype(str)})
    if len(feature_sets) != 1:
        return ""
    return f", feature_set={feature_sets[0]}"


def _render_single_output(
    args: argparse.Namespace,
    df: pd.DataFrame,
    output: Path,
    pci_output: Optional[Path],
    test_df: Optional[pd.DataFrame],
    test_output: Optional[Path],
    database_path: Optional[Path],
) -> None:
    task, split, threshold = _choose_task(df, args.task), None, None
    if "split" in df.columns:
        split_values = list(df["split"].dropna().unique())
        requested_split = _normalize_requested_split(args.split) if args.split else None
        split = (
            requested_split
            if requested_split
            else _choose_value(split_values, preferred=_normalize_requested_split("train"))
        )
    thresholds = list(df["threshold"].dropna().unique()) if "threshold" in df.columns else []
    threshold = _choose_threshold(thresholds, args.threshold, split)

    true_labels_by_fasta = None
    if database_path and task == "acceptor_superclass":
        true_labels_by_fasta = _derive_true_labels_with_fallback(df, database_path)

    matrix, row_labels, col_labels, counts = build_activation_matrix(
        df, true_labels_by_fasta=true_labels_by_fasta
    )
    if matrix.size == 0 or not row_labels:
        raise SystemExit("Unable to build activation matrix: no labels found.")

    default_title = f"Cross-Class Confusion Heatmap\n({task}"
    display_split = _display_split_name(split)
    if display_split:
        default_title += f", split={display_split}"
    if threshold:
        default_title += f", threshold={threshold}"
    default_title += _mode_title_suffix(df)
    if args.embedding:
        default_title += f", embedding={args.embedding}"
    if args.model:
        default_title += f", model={args.model}"
    default_title += ")"
    plot_title = args.title or default_title

    shared_training_compound_pair_counts: Dict[frozenset[str], int] = {}
    if task == "acceptor_class" and database_path is not None:
        shared_training_compound_pair_counts = _build_shared_training_compound_class_pair_counts(
            database_path=database_path,
            training_fasta_ids=set(df["fasta_id"].astype(str).unique()),
        )
    shared_positive_enzyme_pair_counts = _build_shared_positive_enzyme_pair_counts(df)
    pci_path = pci_output or output.with_suffix(".pci.tsv")
    pci_df = compute_pairwise_confusion(
        matrix,
        row_labels,
        col_labels,
        shared_training_compound_pair_counts=shared_training_compound_pair_counts,
        shared_positive_enzyme_pair_counts=shared_positive_enzyme_pair_counts,
    )
    pci_path.parent.mkdir(parents=True, exist_ok=True)
    pci_df.to_csv(pci_path, sep="\t", index=False)

    label_to_group = {label: label for label in row_labels}
    merge_groups: list[list[str]] = [[label] for label in row_labels]
    corrected_df = df
    corrected_true_labels = true_labels_by_fasta
    corrected_matrix = matrix
    corrected_row_labels = row_labels
    corrected_col_labels = col_labels
    corrected_counts = counts
    if task == "acceptor_class" and not pci_df.empty:
        label_to_group, merge_groups = _derive_merge_groups(
            pci_df=pci_df,
            labels=row_labels,
            pci_threshold=float(args.pci_merge_threshold),
            directional_floor=float(args.pci_directional_floor),
        )
        corrected_df = _collapse_predictions_by_group(df, label_to_group)
        corrected_true_labels = _collapse_true_labels_by_group(true_labels_by_fasta, label_to_group)
        corrected_matrix, corrected_row_labels, corrected_col_labels, corrected_counts = build_activation_matrix(
            corrected_df,
            true_labels_by_fasta=corrected_true_labels,
        )
    merge_json_path = _merge_json_output_path(output, df)
    merge_json_path.parent.mkdir(parents=True, exist_ok=True)
    with merge_json_path.open("w", encoding="utf-8") as handle:
        json.dump(dict(sorted(label_to_group.items())), handle, indent=2, sort_keys=True)
        handle.write("\n")

    corrected_title = (
        plot_title.replace("Cross-Class Confusion Heatmap", "Merged Cross-Class Confusion Heatmap", 1)
        if plot_title
        else "Merged Cross-Class Confusion Heatmap"
    )
    plot_stacked_heatmaps(
        top_matrix=matrix,
        top_row_labels=row_labels,
        top_col_labels=col_labels,
        bottom_matrix=corrected_matrix,
        bottom_row_labels=corrected_row_labels,
        bottom_col_labels=corrected_col_labels,
        output=output,
        figure_size=(float(args.figure_size[0]), float(args.figure_size[1])),
        top_title=plot_title,
        bottom_title=corrected_title,
        cluster=args.cluster_labels,
        mark_cells=args.mark_cells,
        mark_threshold=float(args.mark_threshold),
        mark_filled_threshold=float(args.mark_filled_threshold),
    )
    row_order, col_order, _ = _resolve_orders(
        np.ma.masked_invalid(matrix), row_labels, col_labels, args.cluster_labels
    )

    print(f"Saved heatmap to {output}")
    print(f"Saved Pairwise Confusion Index to {pci_path} ({len(pci_df)} pairs).")
    print(f"Saved label merge mapping to {merge_json_path}")
    print("Label counts (true positives):")
    for label in row_labels:
        print(f"  {label}: {counts.get(label, 0)}")
    merged_components = [group for group in merge_groups if len(group) > 1]
    print(
        "Post-correction merge settings: "
        f"pci>={float(args.pci_merge_threshold):.3f}, "
        f"both directions>={float(args.pci_directional_floor):.3f}"
    )
    if merged_components:
        print("Merged label groups:")
        for group in merged_components:
            print(f"  {' + '.join(group)}")
    else:
        print("Merged label groups: none")
    if corrected_row_labels:
        print("Corrected label counts (true positives):")
        for label in corrected_row_labels:
            print(f"  {label}: {corrected_counts.get(label, 0)}")

    if test_df is None:
        return

    test_task, test_split, test_threshold = _choose_task(test_df, args.task or task), None, None
    if "split" in test_df.columns:
        test_split_values = list(test_df["split"].dropna().unique())
        requested_test_split = _normalize_requested_split(args.split) if args.split else None
        preferred_split = requested_test_split if requested_test_split else _normalize_requested_split("test")
        test_split = _choose_value(test_split_values, preferred=preferred_split)
    test_thresholds = list(test_df["threshold"].dropna().unique())
    test_threshold = _choose_threshold(test_thresholds, args.threshold, test_split)

    test_true_labels = None
    if database_path and test_task == "acceptor_superclass":
        test_true_labels = _derive_true_labels_with_fallback(test_df, database_path)

    test_matrix, test_row_labels, test_col_labels, test_counts = build_activation_matrix(
        test_df, true_labels_by_fasta=test_true_labels
    )
    if test_matrix.size == 0 or not test_row_labels:
        raise SystemExit("Unable to build test activation matrix: no labels found.")

    ordered_row_labels = [row_labels[idx] for idx in row_order]
    ordered_col_labels = [col_labels[idx] for idx in col_order]
    aligned_matrix = _align_matrix_to_labels(
        test_matrix,
        test_row_labels,
        test_col_labels,
        ordered_row_labels,
        ordered_col_labels,
    )

    resolved_test_output = test_output
    if resolved_test_output is None:
        resolved_test_output = output.with_name(f"{output.stem}_test{output.suffix}")

    test_title = args.title
    if not test_title:
        test_title = f"Cross-Class Confusion Heatmap\n({test_task}"
        display_test_split = _display_split_name(test_split)
        if display_test_split:
            test_title += f", split={display_test_split}"
        if test_threshold:
            test_title += f", threshold={test_threshold}"
        test_title += _mode_title_suffix(test_df)
        if args.embedding:
            test_title += f", embedding={args.embedding}"
        if args.model:
            test_title += f", model={args.model}"
        test_title += ")"

    plot_heatmap(
        matrix=aligned_matrix,
        row_labels=ordered_row_labels,
        col_labels=ordered_col_labels,
        output=resolved_test_output,
        figure_size=(float(args.figure_size[0]), float(args.figure_size[1])),
        title=test_title,
        cluster=False,
        mark_cells=args.mark_cells,
        mark_threshold=float(args.mark_threshold),
        mark_filled_threshold=float(args.mark_filled_threshold),
        row_order=list(range(len(ordered_row_labels))),
        col_order=list(range(len(ordered_col_labels))),
    )

    print(f"Saved test heatmap to {resolved_test_output}")
    print("Test label counts (true positives):")
    for label in ordered_row_labels:
        print(f"  {label}: {test_counts.get(label, 0)}")


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions, sep="\t")
    df, task, _, _ = _prepare_predictions_df(df, args)
    database_path = _resolve_database_path(args.database)
    test_df = None
    if args.test_predictions:
        test_df = pd.read_csv(args.test_predictions, sep="\t")
        test_df, _, _, _ = _prepare_test_predictions_df(test_df, args, task)

    render_by_feature_set = (
        bool(args.per_feature_set)
        and not args.feature_set
        and "feature_set" in df.columns
    )
    if render_by_feature_set:
        feature_sets = sorted(df["feature_set"].dropna().astype(str).unique(), key=_feature_set_sort_key)
        if len(feature_sets) <= 1:
            render_by_feature_set = False
        else:
            print(
                "Rendering independent outputs for feature_set values: "
                + ", ".join(_canonical_feature_set(value) for value in feature_sets)
            )
            for feature_set in feature_sets:
                feature_candidates = _feature_set_candidates(feature_set)
                feature_df = df[df["feature_set"].astype(str).isin(feature_candidates)].copy()
                feature_test_df = None
                if test_df is not None and "feature_set" in test_df.columns:
                    feature_test_df = test_df[test_df["feature_set"].astype(str).isin(feature_candidates)].copy()
                    if feature_test_df.empty:
                        feature_test_df = None
                feature_suffix = _canonical_feature_set(feature_set)
                feature_output = _append_suffix_to_path(args.output, feature_suffix)
                feature_pci_output = (
                    _append_suffix_to_path(args.pci_output, feature_suffix)
                    if args.pci_output is not None
                    else None
                )
                feature_test_output = (
                    _append_suffix_to_path(args.test_output, feature_suffix)
                    if args.test_output is not None
                    else None
                )
                _render_single_output(
                    args=args,
                    df=feature_df,
                    output=feature_output,
                    pci_output=feature_pci_output,
                    test_df=feature_test_df,
                    test_output=feature_test_output,
                    database_path=database_path,
                )

    if not render_by_feature_set:
        _render_single_output(
            args=args,
            df=df,
            output=args.output,
            pci_output=args.pci_output,
            test_df=test_df,
            test_output=args.test_output,
            database_path=database_path,
        )


if __name__ == "__main__":
    main()
