#!/usr/bin/env python3
"""Standalone architecture and seed-stability diagnostic for ESMC-600M MLPs.

The primary endpoint figures show one fixed independent-head architecture,
d1/w256/ReLU. This figure retains the particulars: all eight registered
independent-head depth x width x activation cells, every declared seed, and the
post-panel shared-trunk sensitivity. It is an architecture/stability plot, not
a confidence-interval plot: small points are seed realizations, diamonds are
ten-seed means, and horizontal bars are +/- one sample SD across seeds.

The shared-trunk row is visually separated and labelled exploratory. It does
not enter the architecture selection that chose the primary representative.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL = REPO_ROOT / "data/ml/eval"

PRIMARY_ARM_KEY = "esmc600m-layer35-mlp-d1_w256_relu"
SHARED_ARM_KEY = "esmc600m-layer35-multitask-mlp-d1_w256_relu"

ENDPOINTS: Sequence[tuple] = (
    ("acceptor", "class", "Class"),
    ("acceptor", "superclass", "Superclass"),
    ("acceptor", "pathway", "Pathway"),
    ("donor", "donor", "Donor-type"),
)

# ReLU and tanh form two compact, readable blocks. The shared-trunk row is a
# third block because its coupling changes the estimand, not merely a parameter.
ARM_SPECS: Sequence[Dict[str, Any]] = (
    {"key": "esmc600m-layer35-mlp-d1_w64_relu", "depth": 1, "width": 64,
     "activation": "ReLU", "coupling": "independent"},
    {"key": PRIMARY_ARM_KEY, "depth": 1, "width": 256,
     "activation": "ReLU", "coupling": "independent"},
    {"key": "esmc600m-layer35-mlp-d2_w64_relu", "depth": 2, "width": 64,
     "activation": "ReLU", "coupling": "independent"},
    {"key": "esmc600m-layer35-mlp-d2_w256_relu", "depth": 2, "width": 256,
     "activation": "ReLU", "coupling": "independent"},
    {"key": "esmc600m-layer35-mlp-d1_w64_tanh", "depth": 1, "width": 64,
     "activation": "tanh", "coupling": "independent"},
    {"key": "esmc600m-layer35-mlp-d1_w256_tanh", "depth": 1, "width": 256,
     "activation": "tanh", "coupling": "independent"},
    {"key": "esmc600m-layer35-mlp-d2_w64_tanh", "depth": 2, "width": 64,
     "activation": "tanh", "coupling": "independent"},
    {"key": "esmc600m-layer35-mlp-d2_w256_tanh", "depth": 2, "width": 256,
     "activation": "tanh", "coupling": "independent"},
    {"key": SHARED_ARM_KEY, "depth": 1, "width": 256,
     "activation": "ReLU", "coupling": "shared-trunk exploratory"},
)

COLORS = dict(zip(
    ("ReLU", "tanh", "shared-trunk exploratory"),
    P.plasma_middle_colors(3),
))


def display_label(spec: Dict[str, Any]) -> str:
    base = f"d{spec['depth']} / w{spec['width']} / {spec['activation']}"
    if spec["key"] == PRIMARY_ARM_KEY:
        return f"{base}  [primary representative]"
    if spec["coupling"] != "independent":
        return f"{base}  [shared trunk; exploratory]"
    return base


def load_seed_rows(
    independent_index: Path, shared_index: Path,
) -> List[Dict[str, Any]]:
    """Return one tidy row per arm x seed x endpoint."""
    independent = json.loads(independent_index.read_text(encoding="utf-8"))
    shared = json.loads(shared_index.read_text(encoding="utf-8"))
    runs = independent["runs"] + shared["runs"]
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for run in runs:
        if run.get("complete"):
            by_key.setdefault(run["arm"], []).append(run)

    result: List[Dict[str, Any]] = []
    for order, spec in enumerate(ARM_SPECS):
        arm_runs = sorted(by_key.get(spec["key"], []), key=lambda r: r["seed"])
        if [int(r["seed"]) for r in arm_runs] != list(range(10)):
            raise SystemExit(
                f"{spec['key']} does not have the complete declared seed set 0--9"
            )
        for run in arm_runs:
            for task, endpoint, endpoint_label in ENDPOINTS:
                metric = run["summary"][task]["endpoints"][endpoint]["macro_aupr"]
                result.append({
                    "arm_key": spec["key"],
                    "arm_order": order,
                    "arm_label": display_label(spec),
                    "coupling": spec["coupling"],
                    "depth": spec["depth"],
                    "width": spec["width"],
                    "activation": spec["activation"],
                    "selection_status": (
                        "primary independent-head representative"
                        if spec["key"] == PRIMARY_ARM_KEY
                        else "registered independent-head panel cell"
                        if spec["coupling"] == "independent"
                        else "post-panel exploratory; not selection-eligible"
                    ),
                    "seed": int(run["seed"]),
                    "task": task,
                    "endpoint": endpoint,
                    "endpoint_label": endpoint_label,
                    "macro_aupr": float(metric),
                })
    return result


def reference_points() -> Dict[str, float]:
    points: Dict[str, float] = {}
    label = "ESMC-600M logistic (L35, C=0.1)"
    for _task, endpoint, _endpoint_label in ENDPOINTS:
        payload = json.loads(
            (EVAL / f"summary_figure_stats_{endpoint}.json").read_text(
                encoding="utf-8"
            )
        )
        points[endpoint] = float(
            payload["arms"][label]["metrics"]["macro_aupr"]["point"]
        )
    return points


def write_points(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "arm_key", "arm_order", "arm_label", "coupling", "depth", "width",
        "activation", "selection_status", "seed", "task", "endpoint",
        "endpoint_label", "macro_aupr",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def draw(rows: Sequence[Dict[str, Any]], output: Path, dpi: int) -> None:
    refs = reference_points()
    labels = [display_label(spec) for spec in ARM_SPECS]
    y = np.arange(len(ARM_SPECS), dtype=float)
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 6.0), sharey=True)

    for axis_index, ((_, endpoint, endpoint_label), ax) in enumerate(
        zip(ENDPOINTS, axes)
    ):
        endpoint_rows = [r for r in rows if r["endpoint"] == endpoint]
        all_values = [float(r["macro_aupr"]) for r in endpoint_rows]
        all_values.append(refs[endpoint])
        pad = max(0.012, 0.10 * (max(all_values) - min(all_values)))
        ax.set_xlim(max(0.0, min(all_values) - pad), min(1.0, max(all_values) + pad))
        ax.axhspan(7.5, 8.5, color="#F3F3F3", zorder=-3)

        for row_index, spec in enumerate(ARM_SPECS):
            values = np.asarray([
                float(r["macro_aupr"])
                for r in endpoint_rows if r["arm_key"] == spec["key"]
            ])
            color_key = (
                spec["activation"] if spec["coupling"] == "independent"
                else "shared-trunk exploratory"
            )
            color = COLORS[color_key]
            jitter = np.linspace(-0.105, 0.105, values.size)
            ax.scatter(
                values, row_index + jitter, s=14, color=color, alpha=0.42,
                edgecolors="none", zorder=2,
            )
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            ax.plot([mean - sd, mean + sd], [row_index, row_index],
                    color=color, lw=2.0, solid_capstyle="round", zorder=3)
            marker = "X" if spec["coupling"] != "independent" else "D"
            ax.plot(
                [mean], [row_index], marker=marker, markersize=6.0,
                color=color, markeredgecolor="white", markeredgewidth=0.8,
                linestyle="none", zorder=4,
            )

        ax.axvline(refs[endpoint], color="#555555", lw=1.0,
                   ls=(0, (3, 2)), zorder=1)
        ax.axhline(3.5, color="#D4D4D4", lw=0.7)
        ax.axhline(7.5, color="#909090", lw=0.9)
        ax.set_title(endpoint_label, fontsize=10, fontweight="bold")
        ax.set_xlabel("Macro AP", fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color="#E7E7E7", lw=0.6, zorder=-2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        if axis_index == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8.3)
            ax.get_yticklabels()[1].set_fontweight("bold")
            ax.get_yticklabels()[-1].set_fontstyle("italic")
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(len(ARM_SPECS) - 0.45, -0.55)

    handles = [
        Patch(facecolor=COLORS["ReLU"], edgecolor="none",
              label="Independent head, ReLU"),
        Patch(facecolor=COLORS["tanh"], edgecolor="none",
              label="Independent head, tanh"),
        Patch(facecolor=COLORS["shared-trunk exploratory"], edgecolor="none",
              label="Shared trunk (exploratory)"),
        Line2D([], [], marker="o", linestyle="none", markersize=4,
               color="#777777", alpha=0.55, label="Declared seed"),
        Line2D([], [], marker="D", linestyle="none", markersize=5,
               color="#777777", markeredgecolor="white", label="10-seed mean"),
        Line2D([], [], color="#777777", lw=2, label="+/- 1 seed SD"),
        Line2D([], [], color="#555555", lw=1, ls=(0, (3, 2)),
               label="Pinned LR point estimate"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False,
        fontsize=8.3, bbox_to_anchor=(0.5, 0.035), columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.suptitle(
        "Supplementary MLP architecture and label-coupling sensitivity",
        fontsize=12, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.915,
        "Eight registered independent-head cells (2 depths x 2 widths x 2 "
        "activations); shared-trunk row was introduced post-panel and is not "
        "selection-eligible",
        ha="center", fontsize=9,
    )
    fig.text(
        0.5, 0.010,
        "Seed SD describes initialization stability, not uncertainty over the "
        "52 held-out union groups.",
        ha="center", fontsize=8, color="#555555",
    )
    fig.subplots_adjust(left=0.255, right=0.992, top=0.865, bottom=0.16,
                        wspace=0.18)
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, output.with_suffix(".svg")):
        fig.savefig(path, dpi=dpi, bbox_inches="tight",
                    format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--independent-index", type=Path,
        default=EVAL / "seeded_panel.json",
    )
    parser.add_argument(
        "--shared-index", type=Path,
        default=EVAL / "multitask_mlp_seed_sweep.json",
    )
    parser.add_argument(
        "--out-tsv", type=Path,
        default=EVAL / "mlp_architecture_panel_points.tsv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded/supplementary_mlp_architecture_panel.pdf",
    )
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_seed_rows(args.independent_index, args.shared_index)
    write_points(rows, args.out_tsv)
    print(f"wrote {args.out_tsv} ({len(rows)} rows)")
    draw(rows, args.output, args.dpi)


if __name__ == "__main__":
    main()
