#!/usr/bin/env python3
"""Compare donor predictions for well-documented and other BAHD species.

The documentation proxy is fixed to species that are present in Phytozome 14
and have more than one characterized entry in the pinned BAHD database.  The
top row shows the requested all-reference probability comparison.  Because an
aromatic or aliphatic probability is a label-specific prediction rather than a
generic confidence score, the bottom row adds the performance diagnostic that
can actually address whether one group is better served: mean per-species
LOUGO@70 Brier loss from corrected, cross-fitted Platt probabilities.

Species is the analysis unit throughout.  Using individual sequences as
independent replicates would be pseudoreplication because the proxy is assigned
once per species.

Example:

python code/viz/plot_documented_species_donor_scores.py \
--output-prefix results/figures/ml/03_results_funcpred_ai_homology_guarded/documented_species_donor_scores
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from palette import FONT_FAMILY, INK, MUTED_INK, RULE, plasma_middle_colors


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_TABLE = (
    REPO_ROOT
    / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
    / "reference_prediction_disagreement.tsv"
)
DEFAULT_REFERENCE_PREDICTIONS = DEFAULT_REFERENCE_TABLE.with_name(
    "predictions_donor.npz"
)
DEFAULT_OOF_PREDICTIONS = (
    REPO_ROOT
    / "data/ml/eval/platt_calibration_correction/42b4df69afe1"
    / "calibrated_donor.npz"
)
DEFAULT_DATABASE = REPO_ROOT / "data/database/BAHDv8.pfam.og.json"
DEFAULT_PHYTOZOME = REPO_ROOT / "data/reference/phytozome_14_genomes.txt"
DEFAULT_OUTPUT_PREFIX = (
    REPO_ROOT
    / "results/figures/ml/03_results_funcpred_ai_homology_guarded"
    / "documented_species_donor_scores"
)

DONOR_LABELS = ("aromatic", "aliphatic")
GROUP_ORDER = ("Other species", "Phytozome 14 + >1 BAHD entry")
GROUP_COLORS = dict(zip(GROUP_ORDER, plasma_middle_colors(2)))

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
    parser.add_argument(
        "--reference-table", type=Path, default=DEFAULT_REFERENCE_TABLE
    )
    parser.add_argument(
        "--reference-predictions", type=Path, default=DEFAULT_REFERENCE_PREDICTIONS
    )
    parser.add_argument(
        "--oof-predictions", type=Path, default=DEFAULT_OOF_PREDICTIONS
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--phytozome-list", type=Path, default=DEFAULT_PHYTOZOME)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260826)
    return parser.parse_args(argv)


def normalize_species(value: object) -> str:
    """Normalize database organism strings to the binomial used by the proxy."""

    cleaned = str(value or "").strip()
    cleaned = re.sub(r"\s[\u00d7xX]\s", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    tokens = cleaned.split()
    return " ".join(tokens[:2]) if len(tokens) >= 2 else cleaned


def documented_species(
    database: Mapping[str, object], phytozome_lines: Iterable[str]
) -> set[str]:
    """Reproduce the review export's exact Phytozome-plus-entry proxy."""

    phytozome = {
        normalize_species(line)
        for line in phytozome_lines
        if line.strip() and not line.lstrip().startswith("#")
    }
    entries = database.get("enzymes") or {}
    counts = Counter(
        str(entry.get("organism", "")).strip()
        for entry in entries.values()
        if isinstance(entry, Mapping)
    )
    return {
        normalize_species(species)
        for species, count in counts.items()
        if count > 1 and normalize_species(species) in phytozome
    }


def load_reference_species_scores(
    table_path: Path,
    predictions_path: Path,
    documented: set[str],
) -> pd.DataFrame:
    """Return one median calibrated probability per species and donor label."""

    table = pd.read_csv(
        table_path, sep="\t", usecols=["fasta_id", "species"], dtype=str
    )
    archive = np.load(predictions_path, allow_pickle=False)
    required = {"reference_ids", "node_names", "calibrated_probability"}
    missing = required.difference(archive.files)
    if missing:
        raise ValueError(f"{predictions_path} is missing arrays: {sorted(missing)}")

    reference_ids = archive["reference_ids"].astype(str)
    if len(table) != len(reference_ids):
        raise ValueError(
            f"Reference row mismatch: {len(table)} table rows versus "
            f"{len(reference_ids)} prediction rows."
        )
    if table["fasta_id"].tolist() != reference_ids.tolist():
        raise ValueError("Reference table and donor prediction IDs are not row-aligned.")

    node_names = [str(value).split("::", 1)[-1] for value in archive["node_names"]]
    if set(node_names) != set(DONOR_LABELS):
        raise ValueError(f"Expected donor nodes {DONOR_LABELS}, found {node_names}.")
    probabilities = np.asarray(archive["calibrated_probability"], dtype=float)
    if probabilities.shape != (len(table), len(node_names)):
        raise ValueError(
            f"Unexpected calibrated_probability shape {probabilities.shape}."
        )

    table["species"] = table["species"].map(normalize_species)
    if (table["species"] == "").any():
        raise ValueError("Reference predictions contain empty species names.")
    for column_index, label in enumerate(node_names):
        table[label] = probabilities[:, column_index]
    table["documented"] = table["species"].isin(documented)
    table["group"] = np.where(
        table["documented"], GROUP_ORDER[1], GROUP_ORDER[0]
    )

    long = table.melt(
        id_vars=["fasta_id", "species", "documented", "group"],
        value_vars=list(DONOR_LABELS),
        var_name="donor_label",
        value_name="probability",
    )
    result = (
        long.groupby(
            ["species", "documented", "group", "donor_label"],
            observed=True,
            sort=True,
        )
        .agg(value=("probability", "median"), n_sequences=("fasta_id", "nunique"))
        .reset_index()
    )
    result["analysis"] = "all_reference_probability"
    result["metric"] = "median_calibrated_probability"
    return result


def _database_id_to_species(database: Mapping[str, object]) -> dict[str, str]:
    id_to_species: dict[str, str] = {}
    entries = database.get("enzymes") or {}
    # Database keys are the evaluated enzyme IDs and take precedence.  A small
    # number of synonym records intentionally share one FASTA sequence ID while
    # retaining different historical organism names.
    for enzyme_key, entry in entries.items():
        if not isinstance(entry, Mapping):
            continue
        species = normalize_species(entry.get("organism", ""))
        enzyme_id = str(entry.get("enzyme_id", "") or enzyme_key).strip()
        if not enzyme_id or not species:
            continue
        id_to_species[enzyme_id] = species
        id_to_species[str(enzyme_key)] = species
    for entry in entries.values():
        if not isinstance(entry, Mapping):
            continue
        fasta_id = str(entry.get("fasta_id", "")).strip()
        species = normalize_species(entry.get("organism", ""))
        if fasta_id and fasta_id != "NA" and species:
            id_to_species.setdefault(fasta_id, species)
    return id_to_species


def load_oof_species_brier(
    predictions_path: Path,
    database: Mapping[str, object],
    documented: set[str],
) -> pd.DataFrame:
    """Return mean corrected-Platt LOUGO@70 Brier loss per species and label."""

    archive = np.load(predictions_path, allow_pickle=True)
    required = {"enzyme_ids", "node_names", "y_true", "y_selected_cross_fitted"}
    missing = required.difference(archive.files)
    if missing:
        raise ValueError(f"{predictions_path} is missing arrays: {sorted(missing)}")
    enzyme_ids = archive["enzyme_ids"].astype(str)
    node_names = [str(value).split("::", 1)[-1] for value in archive["node_names"]]
    if set(node_names) != set(DONOR_LABELS):
        raise ValueError(f"Expected donor nodes {DONOR_LABELS}, found {node_names}.")
    truth = np.asarray(archive["y_true"], dtype=float)
    probability = np.asarray(archive["y_selected_cross_fitted"], dtype=float)
    if truth.shape != probability.shape or truth.shape != (len(enzyme_ids), len(node_names)):
        raise ValueError("Corrected OOF truth and probability matrices are not aligned.")

    id_to_species = _database_id_to_species(database)
    absent = sorted(set(enzyme_ids).difference(id_to_species))
    if absent:
        raise ValueError(
            f"{len(absent)} evaluated enzyme IDs are absent from the database; "
            f"first: {absent[:3]}"
        )

    records: list[dict[str, object]] = []
    for row_index, enzyme_id in enumerate(enzyme_ids):
        species = id_to_species[enzyme_id]
        for column_index, label in enumerate(node_names):
            residual = probability[row_index, column_index] - truth[row_index, column_index]
            records.append(
                {
                    "fasta_id": enzyme_id,
                    "species": species,
                    "documented": species in documented,
                    "group": GROUP_ORDER[1] if species in documented else GROUP_ORDER[0],
                    "donor_label": label,
                    "brier": float(residual * residual),
                }
            )
    long = pd.DataFrame.from_records(records)
    result = (
        long.groupby(
            ["species", "documented", "group", "donor_label"],
            observed=True,
            sort=True,
        )
        .agg(value=("brier", "mean"), n_sequences=("fasta_id", "nunique"))
        .reset_index()
    )
    result["analysis"] = "lougo70_oof_brier"
    result["metric"] = "mean_brier_loss"
    return result


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm family-wise adjusted p-values in the original order."""

    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * values[order]
    )
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


def bootstrap_median_difference(
    documented_values: np.ndarray,
    other_values: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    """Independent species bootstrap CI for documented minus other medians."""

    rng = np.random.default_rng(seed)
    differences = np.empty(replicates, dtype=float)
    for index in range(replicates):
        documented_draw = rng.choice(
            documented_values, len(documented_values), replace=True
        )
        other_draw = rng.choice(other_values, len(other_values), replace=True)
        differences[index] = np.median(documented_draw) - np.median(other_draw)
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


def summarize_tests(
    species_points: pd.DataFrame,
    *,
    analysis: str,
    alternative: str,
    replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    """Compute one species-level test per donor label and Holm-adjust the pair."""

    rows: list[dict[str, object]] = []
    for label_index, label in enumerate(DONOR_LABELS):
        subset = species_points[
            (species_points["analysis"] == analysis)
            & (species_points["donor_label"] == label)
        ]
        documented_values = subset.loc[subset["documented"], "value"].to_numpy(float)
        other_values = subset.loc[~subset["documented"], "value"].to_numpy(float)
        if len(documented_values) < 2 or len(other_values) < 2:
            raise ValueError(
                f"Too few species for {analysis}/{label}: "
                f"{len(documented_values)} documented, {len(other_values)} other."
            )
        test = mannwhitneyu(
            documented_values, other_values, alternative=alternative, method="auto"
        )
        u_statistic = float(test.statistic)
        cliffs_delta = 2.0 * u_statistic / (
            len(documented_values) * len(other_values)
        ) - 1.0
        ci_low, ci_high = bootstrap_median_difference(
            documented_values,
            other_values,
            replicates=replicates,
            seed=seed + label_index,
        )
        rows.append(
            {
                "analysis": analysis,
                "donor_label": label,
                "alternative": alternative,
                "n_documented_species": len(documented_values),
                "n_other_species": len(other_values),
                "documented_median": float(np.median(documented_values)),
                "other_median": float(np.median(other_values)),
                "median_difference_documented_minus_other": float(
                    np.median(documented_values) - np.median(other_values)
                ),
                "median_difference_bootstrap_ci95": [ci_low, ci_high],
                "mann_whitney_u": u_statistic,
                "p_one_sided": float(test.pvalue),
                "cliffs_delta_documented_minus_other": float(cliffs_delta),
            }
        )
    adjusted = holm_adjust([float(row["p_one_sided"]) for row in rows])
    for row, adjusted_value in zip(rows, adjusted):
        row["p_holm_two_donor_labels"] = adjusted_value
    return rows


def _stable_jitter(species: str, width: float = 0.12) -> float:
    digest = hashlib.sha256(species.encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return width * (2.0 * fraction - 1.0)


def draw_group_distribution(
    ax: plt.Axes,
    subset: pd.DataFrame,
    statistic: Mapping[str, object],
    *,
    ylabel: str,
    title: str,
    panel: str,
) -> None:
    values_by_group = [
        subset.loc[subset["group"] == group, "value"].to_numpy(float)
        for group in GROUP_ORDER
    ]
    box = ax.boxplot(
        values_by_group,
        positions=[0, 1],
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.5},
        boxprops={"color": INK, "linewidth": 0.9},
        whiskerprops={"color": MUTED_INK, "linewidth": 0.8},
        capprops={"color": MUTED_INK, "linewidth": 0.8},
    )
    for patch, group in zip(box["boxes"], GROUP_ORDER):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_alpha(0.28)

    for x_position, group in enumerate(GROUP_ORDER):
        group_rows = subset[subset["group"] == group]
        x_values = [
            x_position + _stable_jitter(species) for species in group_rows["species"]
        ]
        ax.scatter(
            x_values,
            group_rows["value"],
            s=20,
            color=GROUP_COLORS[group],
            edgecolor=INK,
            linewidth=0.35,
            alpha=0.82,
            zorder=3,
        )

    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        [
            f"Other species\n(n={statistic['n_other_species']})",
            f"Phytozome 14 + >1 entry\n(n={statistic['n_documented_species']})",
        ]
    )
    ax.set_title(title, loc="left", x=0.08, fontweight="bold", fontsize=10)
    ax.text(
        -0.08,
        1.075,
        panel,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.98,
        0.965,
        (
            f"Holm P={float(statistic['p_holm_two_donor_labels']):.3f}\n"
            f"Cliff's δ={float(statistic['cliffs_delta_documented_minus_other']):+.2f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=MUTED_INK,
    )
    ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_figure(
    species_points: pd.DataFrame,
    statistics: Sequence[Mapping[str, object]],
    output_prefix: Path,
) -> None:
    stats_index = {
        (str(row["analysis"]), str(row["donor_label"])): row for row in statistics
    }
    figure, axes = plt.subplots(2, 2, figsize=(8.1, 7.0), sharey="row")
    panels = ("A", "B", "C", "D")
    panel_index = 0
    for row_index, analysis in enumerate(
        ("all_reference_probability", "lougo70_oof_brier")
    ):
        for column_index, label in enumerate(DONOR_LABELS):
            subset = species_points[
                (species_points["analysis"] == analysis)
                & (species_points["donor_label"] == label)
            ]
            if analysis == "all_reference_probability":
                ylabel = "Species median calibrated probability"
                title = label.capitalize()
            else:
                ylabel = "Species mean Brier loss (lower is better)"
                title = label.capitalize()
            draw_group_distribution(
                axes[row_index, column_index],
                subset,
                stats_index[(analysis, label)],
                ylabel=ylabel if column_index == 0 else "",
                title=title,
                panel=panels[panel_index],
            )
            panel_index += 1

    figure.text(
        0.5,
        0.985,
        "All-reference predictions (8,897 uncharacterized BAHD sequences)",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.495,
        "Held-out performance (337 characterized BAHDs; LOUGO@70)",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.012,
        "Each point is one species; tests use species, not sequences, as replicates.",
        ha="center",
        va="bottom",
        fontsize=8,
        color=MUTED_INK,
    )
    figure.subplots_adjust(left=0.10, right=0.98, top=0.91, bottom=0.09, hspace=0.55, wspace=0.16)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_caption(
    output_path: Path,
    statistics: Sequence[Mapping[str, object]],
    n_reference_sequences: int,
) -> None:
    index = {
        (str(row["analysis"]), str(row["donor_label"])): row for row in statistics
    }

    def result(analysis: str, label: str) -> str:
        row = index[(analysis, label)]
        return (
            f"{label} {float(row['documented_median']):.3f} versus "
            f"{float(row['other_median']):.3f}, Holm-adjusted one-sided "
            f"*P*={float(row['p_holm_two_donor_labels']):.3f}, "
            f"Cliff's δ={float(row['cliffs_delta_documented_minus_other']):+.2f}"
        )

    caption = f"""# Documented-species donor-score audit

**Exploratory analysis.** Species in Phytozome 14 with more than one
characterized BAHD database entry were used as a proxy for well-documented
reference species. Each point is one species, preventing the species-level
proxy from being pseudoreplicated across its sequences. Boxes show the median
and interquartile range.

**A–B, requested score comparison.** Species medians of conventional
Platt-calibrated all-reference probabilities across {n_reference_sequences:,}
uncharacterized BAHD sequences. Tests are one-sided Mann–Whitney comparisons
for the prespecified direction documented > other, Holm-adjusted across the two
donor labels: {result('all_reference_probability', 'aromatic')};
{result('all_reference_probability', 'aliphatic')}.

**C–D, performance check.** Mean per-species Brier loss from corrected
cross-fitted Platt probabilities in the homology-guarded LOUGO@70 evaluation.
The prespecified direction is documented < other (lower loss is better), with
the same two-label Holm adjustment: {result('lougo70_oof_brier', 'aromatic')};
{result('lougo70_oof_brier', 'aliphatic')}.

The aromatic and aliphatic probabilities in A–B are label-specific biological
predictions, not generic certainty scores; a shift in either panel would not by
itself demonstrate better accuracy. The held-out Brier comparison is the
relevant performance diagnostic. Neither analysis supports a documented-
species advantage. The proxy is also entangled with taxonomic composition and
characterized training abundance, and no phylogenetic correction was applied.
"""
    output_path.write_text(caption, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive.")

    database = json.loads(args.database.read_text(encoding="utf-8"))
    documented = documented_species(
        database, args.phytozome_list.read_text(encoding="utf-8").splitlines()
    )
    reference_points = load_reference_species_scores(
        args.reference_table, args.reference_predictions, documented
    )
    oof_points = load_oof_species_brier(args.oof_predictions, database, documented)
    species_points = pd.concat([reference_points, oof_points], ignore_index=True)

    statistics = [
        *summarize_tests(
            species_points,
            analysis="all_reference_probability",
            alternative="greater",
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        ),
        *summarize_tests(
            species_points,
            analysis="lougo70_oof_brier",
            alternative="less",
            replicates=args.bootstrap_replicates,
            seed=args.seed + 10,
        ),
    ]
    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    species_points.to_csv(
        output_prefix.with_name(output_prefix.name + ".species.tsv"),
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    stats_payload = {
        "status": "exploratory",
        "analysis_unit": "species",
        "documentation_proxy": (
            "Phytozome 14 species with more than one characterized BAHD database entry"
        ),
        "n_proxy_species_in_database": len(documented),
        "inputs": {
            "reference_table": str(args.reference_table),
            "reference_predictions": str(args.reference_predictions),
            "oof_predictions": str(args.oof_predictions),
            "database": str(args.database),
            "phytozome_list": str(args.phytozome_list),
        },
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.seed,
        "tests": statistics,
        "interpretation": (
            "No documented-species advantage is supported. Raw donor probabilities "
            "are label-specific predictions, not generic model confidence; OOF Brier "
            "loss is the performance diagnostic."
        ),
    }
    output_prefix.with_suffix(".stats.json").write_text(
        json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8"
    )
    draw_figure(species_points, statistics, output_prefix)
    write_caption(
        output_prefix.with_suffix(".caption.md"),
        statistics,
        n_reference_sequences=pd.read_csv(
            args.reference_table, sep="\t", usecols=["fasta_id"]
        ).shape[0],
    )
    print(f"Wrote {output_prefix}.{{pdf,svg,png}}")
    print(f"Wrote {output_prefix}.species.tsv")
    print(f"Wrote {output_prefix}.stats.json")
    print(f"Wrote {output_prefix}.caption.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
