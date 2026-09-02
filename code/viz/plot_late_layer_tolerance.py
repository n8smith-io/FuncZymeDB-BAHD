#!/usr/bin/env python3
"""Plot paired late-layer macro-AUPR differences from each final layer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402

ENDPOINTS = (
    ("class", "Acceptor class"),
    ("superclass", "Acceptor superclass"),
    ("pathway", "Acceptor pathway"),
    ("donor", "Donor type"),
)
COLORS = {
    "esmc_600m": P.plasma_middle_colors(3)[2],
    "esmc_6b": P.plasma_middle_colors(3)[0],
}
LABELS = {"esmc_600m": "ESMC-600M", "esmc_6b": "ESMC-6B"}
MARKERS = {"logistic": "o", "knn": "s"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/late_layer_tolerance.tsv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results/figures/ml/04_results_deployment_and_close_homologs/late_layer_tolerance.pdf",
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = pd.read_csv(args.input, sep="\t")
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8), sharex=True, sharey=True)

    for ax, (endpoint, title) in zip(axes, ENDPOINTS):
        endpoint_data = data[data["endpoint"] == endpoint]
        for (model, family), frame in endpoint_data.groupby(["model", "family"]):
            frame = frame.sort_values("distance_from_final")
            x = frame["distance_from_final"].to_numpy()
            y = frame["delta_from_final"].to_numpy()
            lower = y - frame["delta_lower"].to_numpy()
            upper = frame["delta_upper"].to_numpy() - y
            linestyle = "-" if family == "logistic" else "--"
            ax.errorbar(
                x,
                y,
                yerr=np.vstack([lower, upper]),
                color=COLORS[model],
                marker=MARKERS[family],
                linestyle=linestyle,
                linewidth=1.5,
                markersize=4.5,
                capsize=2,
                label=f"{LABELS[model]} {family}",
            )
            best = frame[frame["within_late_best_0p005"]]
            ax.scatter(
                best["distance_from_final"],
                best["delta_from_final"],
                marker="*",
                s=70,
                color=COLORS[model],
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
            )
        ax.axhline(0, color="#444444", linewidth=0.9)
        ax.axhspan(-0.03, 0.03, color="#777777", alpha=0.08)
        ax.axhline(-0.03, color="#777777", linewidth=0.7, linestyle=":")
        ax.axhline(0.03, color="#777777", linewidth=0.7, linestyle=":")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("layers before final", fontsize=8.5)
        ax.grid(True, color="#ECECEC", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("macro-AUPR difference from same-head final layer", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        "Late-layer representation tolerance with fixed heads; paired 95% union-group bootstrap intervals\n"
        "LR: L2/lbfgs C=0.1; kNN: cosine k=5. Shaded band: ±0.03 practical difference; stars: within 0.005 of the late-zone point maximum.",
        fontsize=9.5,
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".svg")):
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight", format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
