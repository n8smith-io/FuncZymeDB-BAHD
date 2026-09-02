#!/usr/bin/env python3
"""Test simple parametric distributions against characterized BAHD QC metrics.

Maximum-likelihood fits are compared with AIC/BIC and a parametric-bootstrap
Kolmogorov--Smirnov test that refits the model in every bootstrap sample.  The
bootstrap is important: ordinary KS p-values are too conservative when model
parameters were estimated from the same observations being tested.

The candidate families respect the natural support where practical:

* length: normal, gamma, and lognormal;
* mean pLDDT: normal, beta, and logit-normal;
* low-pLDDT fraction: zero-inflated beta and zero-inflated gamma, because the
  characterized set contains an exact point mass at zero.

These are descriptive approximations, not generative biological models.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import expit, logit

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code/ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
from bahd_reference_qc import (  # noqa: E402
    load_population_metrics,
    metric_values,
    read_fasta,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402


DEFAULT_CHARACTERIZED_FASTA = REPO_ROOT / "data/database/BAHDv8.pfam.fa"
DEFAULT_MANIFEST = REPO_ROOT / "data/structure/fold_manifest.json"
DEFAULT_STRUCTURES = REPO_ROOT / "data/structure/returned_esmfold2_20260806"
DEFAULT_OUTPUT = REPO_ROOT / "results/figures/ml/05_results_candidate_selection_and_validation/bahd_qc_distribution_fits.pdf"


@dataclass
class FittedModel:
    family: str
    parameters: dict[str, float]
    n_parameters: int
    log_likelihood: float
    pdf: Callable[[np.ndarray], np.ndarray]
    cdf: Callable[[np.ndarray], np.ndarray]
    cdf_left: Callable[[np.ndarray], np.ndarray]
    sample: Callable[[int, np.random.Generator], np.ndarray]
    point_mass_zero: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--characterized-fasta", type=Path, default=DEFAULT_CHARACTERIZED_FASTA
    )
    parser.add_argument("--fold-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--structures", type=Path, default=DEFAULT_STRUCTURES)
    parser.add_argument("--bootstrap-samples", type=int, default=499)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stats-output", type=Path)
    parser.add_argument("--correlation-output", type=Path)
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def fit_normal(values: np.ndarray) -> FittedModel:
    loc, scale = stats.norm.fit(values)
    return FittedModel(
        "normal",
        {"location": float(loc), "scale": float(scale)},
        2,
        float(np.sum(stats.norm.logpdf(values, loc, scale))),
        lambda x: stats.norm.pdf(x, loc, scale),
        lambda x: stats.norm.cdf(x, loc, scale),
        lambda x: stats.norm.cdf(x, loc, scale),
        lambda n, rng: rng.normal(loc, scale, n),
    )


def fit_gamma(values: np.ndarray) -> FittedModel:
    shape, _, scale = stats.gamma.fit(values, floc=0)
    return FittedModel(
        "gamma",
        {"shape": float(shape), "scale": float(scale)},
        2,
        float(np.sum(stats.gamma.logpdf(values, shape, loc=0, scale=scale))),
        lambda x: stats.gamma.pdf(x, shape, loc=0, scale=scale),
        lambda x: stats.gamma.cdf(x, shape, loc=0, scale=scale),
        lambda x: stats.gamma.cdf(x, shape, loc=0, scale=scale),
        lambda n, rng: rng.gamma(shape, scale, n),
    )


def fit_lognormal(values: np.ndarray) -> FittedModel:
    shape, _, scale = stats.lognorm.fit(values, floc=0)
    return FittedModel(
        "lognormal",
        {"log_scale": float(shape), "scale": float(scale)},
        2,
        float(np.sum(stats.lognorm.logpdf(values, shape, loc=0, scale=scale))),
        lambda x: stats.lognorm.pdf(x, shape, loc=0, scale=scale),
        lambda x: stats.lognorm.cdf(x, shape, loc=0, scale=scale),
        lambda x: stats.lognorm.cdf(x, shape, loc=0, scale=scale),
        lambda n, rng: rng.lognormal(math.log(scale), shape, n),
    )


def fit_beta(values: np.ndarray) -> FittedModel:
    alpha, beta, _, _ = stats.beta.fit(values, floc=0, fscale=1)
    return FittedModel(
        "beta",
        {"alpha": float(alpha), "beta": float(beta)},
        2,
        float(np.sum(stats.beta.logpdf(values, alpha, beta))),
        lambda x: stats.beta.pdf(x, alpha, beta),
        lambda x: stats.beta.cdf(x, alpha, beta),
        lambda x: stats.beta.cdf(x, alpha, beta),
        lambda n, rng: rng.beta(alpha, beta, n),
    )


def fit_logit_normal(values: np.ndarray) -> FittedModel:
    transformed = logit(values)
    location, scale = stats.norm.fit(transformed)

    def density(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        result = np.zeros_like(x)
        inside = (x > 0) & (x < 1)
        result[inside] = stats.norm.pdf(logit(x[inside]), location, scale) / (
            x[inside] * (1 - x[inside])
        )
        return result

    def cumulative(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(
            x <= 0,
            0.0,
            np.where(x >= 1, 1.0, stats.norm.cdf(logit(x), location, scale)),
        )

    log_likelihood = np.sum(
        stats.norm.logpdf(transformed, location, scale)
        - np.log(values)
        - np.log1p(-values)
    )
    return FittedModel(
        "logit-normal",
        {"logit_location": float(location), "logit_scale": float(scale)},
        2,
        float(log_likelihood),
        density,
        cumulative,
        cumulative,
        lambda n, rng: expit(rng.normal(location, scale, n)),
    )


def fit_zero_inflated(values: np.ndarray, positive_family: str) -> FittedModel:
    zero_fraction = float(np.mean(values == 0))
    positive = values[values > 0]
    if not positive.size or zero_fraction == 0:
        raise ValueError("A zero-inflated fit requires zero and positive observations.")
    if positive_family == "beta":
        base = fit_beta(positive)
    elif positive_family == "gamma":
        base = fit_gamma(positive)
    else:
        raise ValueError(positive_family)

    def density(x: np.ndarray) -> np.ndarray:
        return (1 - zero_fraction) * base.pdf(np.asarray(x, dtype=float))

    def cumulative(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(
            x < 0,
            0.0,
            zero_fraction + (1 - zero_fraction) * base.cdf(x),
        )

    def cumulative_left(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(
            x <= 0,
            0.0,
            zero_fraction + (1 - zero_fraction) * base.cdf(x),
        )

    def sample(n: int, rng: np.random.Generator) -> np.ndarray:
        is_zero = rng.random(n) < zero_fraction
        result = base.sample(n, rng)
        result[is_zero] = 0.0
        return result

    log_likelihood = (
        int(np.sum(values == 0)) * math.log(zero_fraction)
        + positive.size * math.log1p(-zero_fraction)
        + base.log_likelihood
    )
    return FittedModel(
        f"zero-inflated {positive_family}",
        {"zero_probability": zero_fraction, **base.parameters},
        base.n_parameters + 1,
        float(log_likelihood),
        density,
        cumulative,
        cumulative_left,
        sample,
        point_mass_zero=zero_fraction,
    )


FITTERS: dict[str, Callable[[np.ndarray], FittedModel]] = {
    "normal": fit_normal,
    "gamma": fit_gamma,
    "lognormal": fit_lognormal,
    "beta": fit_beta,
    "logit-normal": fit_logit_normal,
    "zero-inflated beta": lambda x: fit_zero_inflated(x, "beta"),
    "zero-inflated gamma": lambda x: fit_zero_inflated(x, "gamma"),
}


def ks_statistic(values: np.ndarray, model: FittedModel) -> float:
    """KS distance with tied observations and a possible point mass handled."""
    unique, counts = np.unique(values, return_counts=True)
    empirical_right = np.cumsum(counts) / values.size
    empirical_left = np.r_[0.0, empirical_right[:-1]]
    right_distance = np.max(np.abs(empirical_right - model.cdf(unique)))
    left_distance = np.max(np.abs(empirical_left - model.cdf_left(unique)))
    return float(max(right_distance, left_distance))


def bootstrap_ks(
    values: np.ndarray,
    family: str,
    fitted: FittedModel,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    observed = ks_statistic(values, fitted)
    simulated = np.empty(samples, dtype=float)
    for index in range(samples):
        draw = fitted.sample(values.size, rng)
        simulated[index] = ks_statistic(draw, FITTERS[family](draw))
    p_value = (1 + int(np.sum(simulated >= observed))) / (samples + 1)
    return observed, float(p_value)


METRICS = {
    "sequence_length": {
        "label": "Sequence length",
        "xlabel": "sequence length (aa)",
        "families": ("normal", "gamma", "lognormal"),
        "bins": np.arange(280, 621, 10),
        "grid": np.linspace(280, 620, 800),
    },
    "mean_plddt": {
        "label": "Mean pLDDT",
        "xlabel": "mean pLDDT",
        "families": ("normal", "beta", "logit-normal"),
        "bins": np.arange(0.78, 0.9901, 0.01),
        "grid": np.linspace(0.78, 0.99, 800),
    },
    "low_plddt_fraction": {
        "label": "Low-confidence residue fraction",
        "xlabel": "fraction of residues with pLDDT < 0.70",
        "families": ("zero-inflated beta", "zero-inflated gamma"),
        "bins": np.arange(0, 0.2601, 0.01),
        "grid": np.linspace(0.0001, 0.26, 800),
    },
}


def p_label(value: float, samples: int) -> str:
    floor = 1 / (samples + 1)
    return f"≤{floor:.3f}" if value == floor else f"{value:.3f}"


def main() -> int:
    args = parse_args()
    if args.bootstrap_samples < 99:
        raise ValueError("Use at least 99 bootstrap samples for a useful diagnostic.")
    manifest = json.loads(args.fold_manifest.read_text(encoding="utf-8"))
    sequences = read_fasta(args.characterized_fasta)
    metrics, missing = load_population_metrics(sequences, manifest, args.structures)
    if missing:
        raise RuntimeError(f"Missing structure confidence for {len(missing)} references.")

    rng = np.random.default_rng(args.seed)
    all_fits: dict[str, list[tuple[FittedModel, dict[str, object]]]] = {}
    table_rows: list[dict[str, object]] = []
    for metric, spec in METRICS.items():
        values = metric_values(metrics, metric)
        fitted_rows = []
        for family in spec["families"]:
            fitted = FITTERS[family](values)
            ks, bootstrap_p = bootstrap_ks(
                values,
                family,
                fitted,
                samples=args.bootstrap_samples,
                rng=rng,
            )
            row = {
                "metric": metric,
                "family": family,
                "n": values.size,
                "n_parameters": fitted.n_parameters,
                "log_likelihood": fitted.log_likelihood,
                "aic": 2 * fitted.n_parameters - 2 * fitted.log_likelihood,
                "bic": fitted.n_parameters * math.log(values.size)
                - 2 * fitted.log_likelihood,
                "ks_statistic": ks,
                "bootstrap_ks_p": bootstrap_p,
                "bootstrap_samples": args.bootstrap_samples,
                "parameters_json": json.dumps(fitted.parameters, sort_keys=True),
                "point_mass_zero": fitted.point_mass_zero,
                "gof_rejected_at_0_05": int(bootstrap_p < 0.05),
            }
            table_rows.append(row)
            fitted_rows.append((fitted, row))
        all_fits[metric] = fitted_rows

    colours = P.plasma_middle_colors(3)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    correlation_rows: list[dict[str, object]] = []
    metric_names = list(METRICS)
    for left_index, left in enumerate(metric_names):
        for right in metric_names[left_index + 1 :]:
            left_values = metric_values(metrics, left)
            right_values = metric_values(metrics, right)
            pearson = stats.pearsonr(left_values, right_values)
            spearman = stats.spearmanr(left_values, right_values)
            correlation_rows.append(
                {
                    "metric_1": left,
                    "metric_2": right,
                    "n": left_values.size,
                    "pearson_r": pearson.statistic,
                    "pearson_p": pearson.pvalue,
                    "spearman_rho": spearman.statistic,
                    "spearman_p": spearman.pvalue,
                }
            )
    structure_correlation = next(
        row
        for row in correlation_rows
        if row["metric_1"] == "mean_plddt"
        and row["metric_2"] == "low_plddt_fraction"
    )
    for ax, (metric, spec) in zip(axes, METRICS.items(), strict=True):
        values = metric_values(metrics, metric)
        empirical_label = f"characterized BAHDs, n={values.size}"
        if metric == "low_plddt_fraction":
            empirical_label += f"; zero={np.mean(values == 0):.1%}"
        ax.hist(
            values,
            bins=spec["bins"],
            density=True,
            color=P.NEUTRAL_GREY,
            alpha=0.52,
            edgecolor="white",
            linewidth=0.4,
            label=empirical_label,
            zorder=1,
        )
        for index, (fitted, row) in enumerate(all_fits[metric]):
            colour = colours[index] if len(all_fits[metric]) == 3 else colours[index * 2]
            ax.plot(
                spec["grid"],
                fitted.pdf(spec["grid"]),
                color=colour,
                lw=1.65,
                label=f"{fitted.family}; bootstrap KS p={p_label(row['bootstrap_ks_p'], args.bootstrap_samples)}",
                zorder=3 + index,
            )
        ax.set_title(spec["label"], fontsize=10)
        ax.set_xlabel(spec["xlabel"], fontsize=8.5)
        ax.set_ylabel("probability density", fontsize=8.0)
        ax.grid(axis="y", color=P.RULE, lw=0.5, zorder=-1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.3)
        ax.legend(frameon=False, fontsize=6.2, loc="upper left", handlelength=1.8)

    fig.suptitle(
        "Simple parametric distributions do not fit every characterized BAHD QC metric",
        fontsize=12,
        y=0.99,
    )
    fig.text(
        0.5,
        0.91,
        "Curves are maximum-likelihood fits; bootstrap KS refits each model in "
        f"{args.bootstrap_samples} simulated samples. p ≥ 0.05 means not rejected, "
        "not proven correct.",
        ha="center",
        va="top",
        fontsize=7.4,
        color=P.MUTED_INK,
    )
    fig.text(
        0.5,
        0.015,
        "Length is discrete and contains characterized fragments/long homologs. "
        "For zero-inflated models the curve is the continuous positive component; "
        "the probability mass at zero is reported separately. "
        f"Mean pLDDT and low-confidence burden are redundant (Spearman ρ="
        f"{structure_correlation['spearman_rho']:.3f}).",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=P.MUTED_INK,
    )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.19, top=0.79, wspace=0.32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    svg_output = args.output.with_suffix(".svg")
    fig.savefig(svg_output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    stats_output = args.stats_output or args.output.with_suffix(".tsv")
    stats_output.parent.mkdir(parents=True, exist_ok=True)
    with stats_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(table_rows)
    correlation_output = args.correlation_output or args.output.with_name(
        f"{args.output.stem}_correlations.tsv"
    )
    correlation_output.parent.mkdir(parents=True, exist_ok=True)
    with correlation_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(correlation_rows[0]), delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(correlation_rows)

    print(
        json.dumps(
            {
                "pdf": str(args.output),
                "svg": str(svg_output),
                "stats": str(stats_output),
                "correlations": str(correlation_output),
                "bootstrap_samples": args.bootstrap_samples,
                "results": [
                    {
                        "metric": row["metric"],
                        "family": row["family"],
                        "bic": row["bic"],
                        "ks": row["ks_statistic"],
                        "bootstrap_p": row["bootstrap_ks_p"],
                    }
                    for row in table_rows
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
