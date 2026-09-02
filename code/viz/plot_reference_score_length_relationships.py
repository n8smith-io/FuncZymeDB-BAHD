#!/usr/bin/env python3
"""Plot calibrated reference-prediction scores against protein length.

All reference sequences are summarized into fixed 10-residue length buckets.
The plot connects each bucket's median aromatic and aliphatic donor probability
and maximum calibrated probability across the acceptor-superclass nodes.
Theil--Sen slopes retain the individual sequences as the analysis units.  The
view focuses on the central 95% of sequence lengths so sparse tail buckets do
not dominate the graphic.

Example:

python code/viz/plot_reference_score_length_relationships.py \
--output-prefix results/figures/ml/03_results_funcpred_ai_homology_guarded/reference_score_vs_length
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import theilslopes

from palette import FONT_FAMILY, INK, MUTED_INK, RULE, plasma_colors


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_DIR = (
    REPO_ROOT / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
)
DEFAULT_FASTA = REPO_ROOT / "data/orthology/unchar_BAHD.fa"
DEFAULT_DONOR_PREDICTIONS = DEFAULT_REFERENCE_DIR / "predictions_donor.npz"
DEFAULT_ACCEPTOR_PREDICTIONS = DEFAULT_REFERENCE_DIR / "predictions_acceptor.npz"
DEFAULT_OUTPUT_PREFIX = (
    REPO_ROOT
    / "results/figures/ml/03_results_funcpred_ai_homology_guarded"
    / "reference_score_vs_length"
)

SERIES_ORDER = ("aromatic", "max_superclass", "aliphatic")
SERIES_LABELS = {
    "aromatic": "Aromatic donor",
    "max_superclass": "Maximum superclass",
    "aliphatic": "Aliphatic donor",
}
# The requested purple -> midpoint -> yellow ordering on the shared plasma ramp.
SERIES_COLORS = dict(zip(SERIES_ORDER, plasma_colors(3)))
BUCKET_WIDTH = 10

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument(
        "--donor-predictions", type=Path, default=DEFAULT_DONOR_PREDICTIONS
    )
    parser.add_argument(
        "--acceptor-predictions", type=Path, default=DEFAULT_ACCEPTOR_PREDICTIONS
    )
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    return parser.parse_args(argv)


def read_fasta_lengths(path: Path) -> dict[str, int]:
    """Return residue counts keyed by FASTA ID, excluding terminal stop marks."""

    sequences: dict[str, list[str]] = {}
    current = ""
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line.startswith(">"):
            current = line[1:].strip().split()[0]
            if not current:
                raise ValueError(f"Empty FASTA identifier at {path}:{line_number}.")
            if current in sequences:
                raise ValueError(f"Duplicate FASTA identifier {current!r} in {path}.")
            sequences[current] = []
        elif current:
            sequences[current].append("".join(line.split()).upper())
        elif line.strip():
            raise ValueError(f"Sequence data precedes the first header at {path}:{line_number}.")
    return {
        fasta_id: len("".join(parts).rstrip("*"))
        for fasta_id, parts in sequences.items()
    }


def _prediction_matrix(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    archive = np.load(path, allow_pickle=False)
    required = {"reference_ids", "node_names", "calibrated_probability"}
    missing = required.difference(archive.files)
    if missing:
        raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
    reference_ids = archive["reference_ids"].astype(str)
    node_names = archive["node_names"].astype(str)
    probabilities = np.asarray(archive["calibrated_probability"], dtype=float)
    if probabilities.shape != (len(reference_ids), len(node_names)):
        raise ValueError(
            f"Unexpected calibrated_probability shape {probabilities.shape} in {path}."
        )
    if not np.all(np.isfinite(probabilities)):
        raise ValueError(f"Non-finite calibrated probabilities in {path}.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError(f"Calibrated probabilities outside [0, 1] in {path}.")
    return reference_ids, node_names, probabilities


def load_reference_length_scores(
    fasta_path: Path,
    donor_path: Path,
    acceptor_path: Path,
) -> pd.DataFrame:
    """Return aligned lengths and the three requested sequence-level scores."""

    donor_ids, donor_nodes, donor_probability = _prediction_matrix(donor_path)
    acceptor_ids, acceptor_nodes, acceptor_probability = _prediction_matrix(
        acceptor_path
    )
    if donor_ids.tolist() != acceptor_ids.tolist():
        raise ValueError(
            "Donor and acceptor reference prediction IDs are not row-aligned."
        )

    donor_labels = [name.split("::", 1)[-1] for name in donor_nodes]
    if set(donor_labels) != {"aromatic", "aliphatic"} or len(donor_labels) != 2:
        raise ValueError(
            "Expected exactly donor::aromatic and donor::aliphatic; "
            f"found {donor_nodes.tolist()}."
        )
    superclass_mask = np.char.startswith(acceptor_nodes, "superclass::")
    if not np.any(superclass_mask):
        raise ValueError(f"No superclass nodes found in {acceptor_path}.")

    lengths = read_fasta_lengths(fasta_path)
    missing_ids = [fasta_id for fasta_id in donor_ids if fasta_id not in lengths]
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} prediction IDs are absent from {fasta_path}; "
            f"first: {missing_ids[:3]}."
        )
    sequence_lengths = np.asarray(
        [lengths[fasta_id] for fasta_id in donor_ids], dtype=int
    )
    if np.any(sequence_lengths < 1):
        raise ValueError("Reference predictions include an empty protein sequence.")

    result = pd.DataFrame(
        {
            "fasta_id": donor_ids,
            "sequence_length": sequence_lengths,
            "aromatic": donor_probability[:, donor_labels.index("aromatic")],
            "max_superclass": np.max(
                acceptor_probability[:, superclass_mask], axis=1
            ),
            "aliphatic": donor_probability[:, donor_labels.index("aliphatic")],
        }
    )
    return result


def aggregate_length_buckets(
    points: pd.DataFrame,
    *,
    bucket_width: int = BUCKET_WIDTH,
) -> pd.DataFrame:
    """Collapse sequence scores to medians in fixed, left-closed length buckets."""

    if bucket_width < 1:
        raise ValueError("bucket_width must be positive.")
    required = {"sequence_length", *SERIES_ORDER}
    missing = required.difference(points.columns)
    if missing:
        raise ValueError(f"Length-score table is missing columns: {sorted(missing)}")
    working = points.copy()
    working["length_bucket_start"] = (
        working["sequence_length"].astype(int) // bucket_width
    ) * bucket_width
    buckets = (
        working.groupby("length_bucket_start", sort=True, observed=True)
        .agg(
            n_sequences=("sequence_length", "size"),
            aromatic=("aromatic", "median"),
            max_superclass=("max_superclass", "median"),
            aliphatic=("aliphatic", "median"),
        )
        .reset_index()
    )
    buckets["length_bucket_end"] = buckets["length_bucket_start"] + bucket_width - 1
    buckets["length_bucket_midpoint"] = (
        buckets["length_bucket_start"] + bucket_width / 2.0
    )
    return buckets[
        [
            "length_bucket_start",
            "length_bucket_end",
            "length_bucket_midpoint",
            "n_sequences",
            *SERIES_ORDER,
        ]
    ]


def estimate_theil_sen(
    points: pd.DataFrame,
    *,
    x_column: str = "sequence_length",
) -> list[dict[str, object]]:
    """Fit one exact Theil--Sen slope per series against untransformed length."""

    x_values = points[x_column].to_numpy(dtype=float)
    if len(x_values) < 3 or np.unique(x_values).size < 2:
        raise ValueError("Theil-Sen estimation requires at least two distinct lengths.")
    is_bucketed = "n_sequences" in points
    n_sequences = int(points["n_sequences"].sum()) if is_bucketed else int(len(points))
    estimates: list[dict[str, object]] = []
    for series in SERIES_ORDER:
        y_values = points[series].to_numpy(dtype=float)
        fit = theilslopes(
            y_values, x_values, alpha=0.95, method="separate"
        )
        estimate: dict[str, object] = {
                "series": series,
                "label": SERIES_LABELS[series],
                "color": SERIES_COLORS[series],
                "n_sequences": n_sequences,
                "x": x_column,
                "y": (
                    "bucket_median_calibrated_probability"
                    if is_bucketed
                    else "calibrated_probability"
                ),
                "estimator": "Theil-Sen",
                "intercept_method": "separate medians",
                "slope_per_residue": float(fit.slope),
                "slope_per_100_residues": float(100.0 * fit.slope),
                "slope_ci95_per_residue": [
                    float(fit.low_slope),
                    float(fit.high_slope),
                ],
                "slope_ci95_per_100_residues": [
                    float(100.0 * fit.low_slope),
                    float(100.0 * fit.high_slope),
                ],
                "intercept": float(fit.intercept),
            }
        if is_bucketed:
            estimate["n_length_buckets"] = int(len(points))
        estimates.append(estimate)
    return estimates


def _draw_series(
    ax: plt.Axes,
    buckets: pd.DataFrame,
    *,
    x_limits: tuple[float, float],
) -> None:
    width = int(
        buckets["length_bucket_end"].iloc[0]
        - buckets["length_bucket_start"].iloc[0]
        + 1
    )
    starts = np.arange(
        int(buckets["length_bucket_start"].min()),
        int(buckets["length_bucket_start"].max()) + width,
        width,
    )
    indexed = buckets.set_index("length_bucket_start")
    x_values = starts.astype(float) + width / 2.0
    for series in SERIES_ORDER:
        color = SERIES_COLORS[series]
        # Reindexing inserts gaps rather than joining nonadjacent occupied bins
        # across the sparse long-protein tail.
        y_values = indexed[series].reindex(starts).to_numpy(dtype=float)
        ax.plot(x_values, y_values, color=INK, linewidth=3.2, zorder=2)
        ax.plot(
            x_values,
            y_values,
            color=color,
            linewidth=2.0,
            zorder=3,
        )
    ax.set_xlim(*x_limits)
    ax.set_ylim(0.0, 1.0)
    ax.grid(color=RULE, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_figure(
    points: pd.DataFrame,
    buckets: pd.DataFrame,
    estimates: Sequence[Mapping[str, object]],
    output_prefix: Path,
) -> None:
    x_values = points["sequence_length"].to_numpy(dtype=float)
    central_limits = tuple(float(value) for value in np.quantile(x_values, [0.025, 0.975]))
    if central_limits[0] == central_limits[1]:
        central_limits = full_limits

    figure, ax = plt.subplots(figsize=(8.1, 5.0))
    _draw_series(
        ax,
        buckets,
        x_limits=central_limits,
    )
    ax.set_xlabel("Protein length (residues)")
    ax.set_ylabel("Calibrated prediction probability")
    ax.set_title(
        "Reference prediction score relationships with protein length",
        loc="left",
        y=1.105,
        pad=0,
        fontweight="bold",
        fontsize=11,
    )
    ax.text(
        0.0,
        1.035,
        (
            f"Median scores in {BUCKET_WIDTH}-aa buckets; sequence-level Theil–Sen "
            f"fits use all {len(points):,} predictions"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=MUTED_INK,
    )

    handles = []
    for estimate in estimates:
        ci = estimate["slope_ci95_per_100_residues"]
        handles.append(
            Line2D(
                [0],
                [0],
                color=str(estimate["color"]),
                marker="o",
                markeredgecolor=INK,
                markeredgewidth=0.45,
                linewidth=2.5,
                label=(
                    f"{estimate['label']}: {float(estimate['slope_per_100_residues']):+.3f} "
                    f"per 100 aa (95% CI {float(ci[0]):+.3f} to {float(ci[1]):+.3f})"
                ),
            )
        )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
        fontsize=8,
        handlelength=3.0,
    )

    figure.subplots_adjust(left=0.10, right=0.98, top=0.83, bottom=0.28)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_caption(
    path: Path,
    points: pd.DataFrame,
    buckets: pd.DataFrame,
    estimates: Sequence[Mapping[str, object]],
) -> None:
    result_by_series = {str(row["series"]): row for row in estimates}

    def result(series: str) -> str:
        row = result_by_series[series]
        ci = row["slope_ci95_per_100_residues"]
        return (
            f"{row['label']} {float(row['slope_per_100_residues']):+.3f} "
            f"probability per 100 residues (95% CI {float(ci[0]):+.3f} to "
            f"{float(ci[1]):+.3f})"
        )

    length_range = (
        f"{int(points['sequence_length'].min()):,}–"
        f"{int(points['sequence_length'].max()):,}"
    )
    caption = f"""# Reference prediction score versus protein length

The {len(points):,} uncharacterized BAHD reference sequences are assigned to
{BUCKET_WIDTH}-residue intervals; each colored line connects the median score
in the {len(buckets):,} nonempty buckets. Exact sequence-level Theil–Sen slopes
using all predictions are: {result('aromatic')}; {result('max_superclass')}; and
{result('aliphatic')}. Maximum superclass is the largest conventional Platt-
calibrated probability among all acceptor-superclass nodes for each sequence.
The plotted window shows the central 95% of observed sequence lengths for
legibility ({length_range} residues is the complete input range); the slope
estimates still use every sequence. Colors follow the shared
plasma scheme: aromatic purple, maximum superclass at the ramp midpoint, and
aliphatic yellow. The lines describe association, not a causal length effect.
"""
    path.write_text(caption, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    points = load_reference_length_scores(
        args.reference_fasta,
        args.donor_predictions,
        args.acceptor_predictions,
    )
    buckets = aggregate_length_buckets(points)
    estimates = estimate_theil_sen(points)
    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    points.to_csv(
        output_prefix.with_name(output_prefix.name + ".points.tsv"),
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    buckets.to_csv(
        output_prefix.with_name(output_prefix.name + ".buckets.tsv"),
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    stats_payload = {
        "analysis_unit": "reference sequence",
        "plot_aggregation": "nonempty 10-residue length bucket",
        "bucket_summary": "median calibrated probability",
        "bucket_width_residues": BUCKET_WIDTH,
        "n_sequences": int(len(points)),
        "n_nonempty_buckets": int(len(buckets)),
        "length_range_residues": [
            int(points["sequence_length"].min()),
            int(points["sequence_length"].max()),
        ],
        "inputs": {
            "reference_fasta": str(args.reference_fasta),
            "donor_predictions": str(args.donor_predictions),
            "acceptor_predictions": str(args.acceptor_predictions),
        },
        "fits": estimates,
    }
    output_prefix.with_suffix(".stats.json").write_text(
        json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8"
    )
    draw_figure(points, buckets, estimates, output_prefix)
    write_caption(
        output_prefix.with_suffix(".caption.md"), points, buckets, estimates
    )
    print(f"Wrote {output_prefix}.{{pdf,svg,png}}")
    print(f"Wrote {output_prefix}.points.tsv")
    print(f"Wrote {output_prefix}.buckets.tsv")
    print(f"Wrote {output_prefix}.stats.json")
    print(f"Wrote {output_prefix}.caption.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
