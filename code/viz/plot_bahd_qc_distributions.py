#!/usr/bin/env python3
"""Plot sequence-length and structure-confidence distributions for BAHDs.

The characterized collection is the reference population used to define the
candidate-review QC envelope. A single band shows the applied 95%-reference
gate: the central interval for length, the lower-bound gate for global mean
pLDDT, and the upper-bound gate for local low-confidence burden. No parametric
distribution is assumed.

The figure compares three nested/usefully distinct populations:

* 337 characterized BAHDs used by the prediction model;
* the complete uncharacterized database; and
* the charless-orthogroup subset exported for candidate review.

It writes both PDF and editable SVG, plus a long-form TSV of the descriptive
statistics and applied thresholds.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code/ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from bahd_reference_qc import (  # noqa: E402
    DEFAULT_TAIL_QUANTILE,
    LOW_PLDDT_CUTOFF,
    derive_reference_thresholds,
    load_population_metrics,
    metric_values,
    population_summary,
    read_fasta,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402


DEFAULT_ROWS = (
    REPO_ROOT
    / "data/ml/exploratory/l33_all_data_reference/reference_prediction_disagreement.tsv"
)
DEFAULT_CHARACTERIZED_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_UNCHARACTERIZED_FASTA = REPO_ROOT / "data/orthology/unchar_BAHD.fa"
DEFAULT_MANIFEST = REPO_ROOT / "data/structure/fold_manifest.json"
DEFAULT_STRUCTURES = REPO_ROOT / "data/structure/returned_esmfold2_20260806"
DEFAULT_OUTPUT = REPO_ROOT / "results/figures/ml/05_results_candidate_selection_and_validation/bahd_qc_distributions.pdf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument(
        "--characterized-fasta", type=Path, default=DEFAULT_CHARACTERIZED_FASTA
    )
    parser.add_argument(
        "--uncharacterized-fasta", type=Path, default=DEFAULT_UNCHARACTERIZED_FASTA
    )
    parser.add_argument("--fold-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--structures", type=Path, default=DEFAULT_STRUCTURES)
    parser.add_argument(
        "--reference-tail-quantile", type=float, default=DEFAULT_TAIL_QUANTILE
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--stats-output",
        type=Path,
        help="default: <output stem>.tsv",
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def charless_ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            str(row["fasta_id"])
            for row in csv.DictReader(handle, delimiter="\t")
            if as_bool(row.get("charless_og", ""))
        ]


def histogram(
    ax: plt.Axes,
    populations: list[dict[str, object]],
    *,
    key: str,
    bins: np.ndarray,
    xlabel: str,
    gate_range: tuple[float, float],
    xlim: tuple[float, float],
    xticks: np.ndarray,
) -> None:
    """Draw histograms with the applied characterized-reference QC gate."""
    if not all(np.any(np.isclose(bins, tick, atol=1e-12)) for tick in xticks):
        raise ValueError("Every displayed x-axis tick must coincide with a bin edge.")
    ax.axvspan(*gate_range, color=P.ZERO_COLOR, zorder=0)
    for boundary in gate_range:
        ax.axvline(
            boundary,
            color=P.FAINT_INK,
            lw=0.7,
            ls=(0, (2, 2)),
            zorder=5,
        )

    for population in populations:
        values = metric_values(population["metrics"], key)
        n_total = len(population["metrics"])
        weights = np.full(values.size, 1 / n_total)
        common = dict(
            bins=bins,
            weights=weights,
            color=population["colour"],
            label=f"{population['label']}, n={n_total:,}",
            zorder=population["zorder"],
        )
        if population["filled"]:
            ax.hist(
                values,
                alpha=0.62,
                edgecolor="white",
                linewidth=0.35,
                **common,
            )
        else:
            ax.hist(
                values,
                histtype="step",
                linewidth=population["linewidth"],
                linestyle=population["linestyle"],
                **common,
            )
        if values.size:
            ax.plot(
                float(np.median(values)),
                0,
                marker="o",
                ms=4.0,
                markerfacecolor=population["colour"],
                markeredgecolor="white",
                markeredgewidth=0.55,
                clip_on=False,
                zorder=8,
            )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel("fraction of population in bin", fontsize=8.0)
    ax.grid(axis="y", color=P.RULE, lw=0.5, zorder=-1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.3)


def write_stats(
    path: Path,
    populations: list[dict[str, object]],
    thresholds: dict[str, float | int],
) -> None:
    fieldnames = [
        "population",
        "metric",
        "n_sequences",
        "n_measured",
        "mean",
        "min",
        "q0.01",
        "q0.025",
        "q0.05",
        "q0.25",
        "q0.5",
        "q0.75",
        "q0.95",
        "q0.975",
        "q0.99",
        "max",
        "sd",
        "reference_gate_min",
        "reference_gate_max",
        "reference_mean",
        "reference_sd",
        "reference_mean_minus_1sd",
        "reference_mean_plus_1sd",
        "reference_mean_minus_2sd",
        "reference_mean_plus_2sd",
    ]
    threshold_ranges = {
        "sequence_length": (thresholds["min_length"], thresholds["max_length"]),
        "mean_plddt": (thresholds["min_plddt"], 1.0),
        "low_plddt_fraction": (0.0, thresholds["max_low_plddt_fraction"]),
    }
    reference = next(
        population for population in populations if population["name"] == "characterized_reference"
    )
    reference_summary = population_summary(reference["metrics"])["metrics"]
    output_rows: list[dict[str, object]] = []
    for population in populations:
        summary = population_summary(population["metrics"])
        for metric, values in summary["metrics"].items():
            gate_min, gate_max = threshold_ranges[metric]
            reference_mean = reference_summary[metric]["mean"]
            reference_sd = reference_summary[metric]["sd"]
            output_rows.append(
                {
                    "population": population["name"],
                    "metric": metric,
                    "n_sequences": summary["n_sequences"],
                    "n_measured": values["n"],
                    **{key: values[key] for key in fieldnames if key in values},
                    "reference_gate_min": gate_min,
                    "reference_gate_max": gate_max,
                    "reference_mean": reference_mean,
                    "reference_sd": reference_sd,
                    "reference_mean_minus_1sd": reference_mean - reference_sd,
                    "reference_mean_plus_1sd": reference_mean + reference_sd,
                    "reference_mean_minus_2sd": reference_mean - 2 * reference_sd,
                    "reference_mean_plus_2sd": reference_mean + 2 * reference_sd,
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(output_rows)


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.fold_manifest.read_text(encoding="utf-8"))
    characterized = read_fasta(args.characterized_fasta)
    uncharacterized = read_fasta(args.uncharacterized_fasta)
    characterized_metrics, characterized_missing = load_population_metrics(
        characterized, manifest, args.structures
    )
    uncharacterized_metrics, uncharacterized_missing = load_population_metrics(
        uncharacterized, manifest, args.structures
    )
    if characterized_missing:
        raise RuntimeError(
            f"Missing confidence for {len(characterized_missing)} characterized BAHDs."
        )
    review_ids = charless_ids(args.rows)
    absent = [fasta_id for fasta_id in review_ids if fasta_id not in uncharacterized_metrics]
    if absent:
        raise ValueError(
            f"{len(absent)} review IDs are absent from the uncharacterized FASTA."
        )
    review_metrics = {
        fasta_id: uncharacterized_metrics[fasta_id] for fasta_id in review_ids
    }
    thresholds = derive_reference_thresholds(
        characterized_metrics, tail_quantile=args.reference_tail_quantile
    )

    c_reference, c_review, c_database = P.plasma_middle_colors(3)
    populations: list[dict[str, object]] = [
        {
            "name": "uncharacterized_database",
            "label": "uncharacterized database",
            "metrics": uncharacterized_metrics,
            "colour": c_database,
            "filled": True,
            "linestyle": "solid",
            "linewidth": 1.2,
            "zorder": 1,
        },
        {
            "name": "charless_og_review",
            "label": "charless-OG review subset",
            "metrics": review_metrics,
            "colour": c_review,
            "filled": False,
            "linestyle": (0, (4, 2)),
            "linewidth": 1.45,
            "zorder": 3,
        },
        {
            "name": "characterized_reference",
            "label": "characterized reference",
            "metrics": characterized_metrics,
            "colour": c_reference,
            "filled": False,
            "linestyle": "solid",
            "linewidth": 1.9,
            "zorder": 4,
        },
    ]

    P.apply_print_rcparams()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7))
    histogram(
        axes[0],
        populations,
        key="sequence_length",
        bins=np.arange(0, 700 + 20, 20),
        xlabel="sequence length (aa)",
        gate_range=(float(thresholds["min_length"]), float(thresholds["max_length"])),
        xlim=(0, 700),
        xticks=np.arange(0, 700 + 1, 100),
    )
    histogram(
        axes[1],
        populations,
        key="mean_plddt",
        bins=np.linspace(0.50, 1.00, 26),
        xlabel="mean pLDDT",
        gate_range=(float(thresholds["min_plddt"]), 1.0),
        xlim=(0.50, 1.0),
        xticks=np.arange(0.50, 1.0001, 0.10),
    )
    histogram(
        axes[2],
        populations,
        key="low_plddt_fraction",
        bins=np.linspace(0.0, 1.0, 51),
        xlabel=f"fraction of residues with pLDDT < {LOW_PLDDT_CUTOFF:.2f}",
        gate_range=(0.0, float(thresholds["max_low_plddt_fraction"])),
        xlim=(0, 1.0),
        xticks=np.arange(0.0, 1.0001, 0.20),
    )
    n_database_long = int(
        np.sum(metric_values(uncharacterized_metrics, "sequence_length") > 700)
    )
    n_review_long = int(np.sum(metric_values(review_metrics, "sequence_length") > 700))

    axes[0].set_title("Sequence length", fontsize=10)
    axes[1].set_title("Global model confidence", fontsize=10)
    axes[2].set_title("Local low-confidence burden", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.855),
        ncol=3,
        frameon=False,
        fontsize=7.2,
        handlelength=2.2,
        columnspacing=1.6,
    )
    fig.suptitle(
        "Sequence and structure distributions across the BAHD collection",
        fontsize=12,
        y=0.985,
    )
    fig.text(
        0.5,
        0.905,
        "Characterized-reference 95% QC gates: "
        f"length {thresholds['min_length']}–{thresholds['max_length']} aa · "
        f"mean pLDDT ≥ {thresholds['min_plddt']:.3f} · "
        f"low-confidence fraction ≤ {thresholds['max_low_plddt_fraction']:.3f}",
        ha="center",
        va="top",
        fontsize=8.2,
        color=P.MUTED_INK,
    )
    fig.text(
        0.5,
        0.015,
        "Shaded bands mark the applied empirical 95%-reference gates; "
        "dashed rules are gate boundaries; dots on axes are population medians.\n"
        f"The length axis omits {n_database_long:,} database sequences "
        f"({n_review_long:,} review-set sequences) above 700 aa. "
        f"Structure confidence is available for {len(uncharacterized_metrics) - len(uncharacterized_missing):,} "
        f"of {len(uncharacterized_metrics):,} uncharacterized sequences.",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color=P.MUTED_INK,
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.215, top=0.76, wspace=0.34)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    svg_output = args.output.with_suffix(".svg")
    fig.savefig(svg_output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    stats_output = args.stats_output or args.output.with_suffix(".tsv")
    write_stats(stats_output, populations, thresholds)
    print(
        json.dumps(
            {
                "pdf": str(args.output),
                "svg": str(svg_output),
                "stats": str(stats_output),
                "thresholds": thresholds,
                "population_sizes": {
                    population["name"]: len(population["metrics"])
                    for population in populations
                },
                "uncharacterized_missing_structure": len(uncharacterized_missing),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
