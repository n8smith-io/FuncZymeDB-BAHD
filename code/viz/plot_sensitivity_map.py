#!/usr/bin/env python3
"""
Plot the layer x regularisation response surface written by sensitivity_map.py.

The nested sweep asks "which layer wins?" and reports one number. That hides
whether the winner sits on a broad plateau or a single lucky cell, which is
exactly the question R2/R3 #1 turns on: a structured, reproducible depth profile
is evidence the classifier uses learned representation, whereas a lone spike is
evidence of fold noise. So this plots the whole surface, not the argmax.

Two things every panel here depends on:

  * Every cell is re-aggregated over the *intersection* of the common node sets
    of all loaded runs, not over each run's own set. A macro-AUPR is only
    comparable across cells if the labels going into the mean are the same
    labels, and a node that fails to return a score in one cell would otherwise
    silently change the denominator.
  * Per-layer maxima are taken over the C values *shared* by all sources for
    that model. The coarse probes carry a wider C grid than the concentrated
    runs; letting coarse-sampled layers maximise over extra columns would hand
    them an advantage that is an artifact of the grid, not the embedding.

Donor is excluded from the default figure. It has 2 common nodes, which makes it
a sanity check rather than evidence; --task donor renders it anyway, labelled.

Example:
    python code/viz/plot_sensitivity_map.py \
        --logistic esmc_600m=data/ml/eval/sensmap_600m_coarse.json \
        --logistic esmc_600m=data/ml/eval/sensmap_600m_late.json \
        --logistic esmc_6b=data/ml/eval/sensmap_6b_coarse.json \
        --logistic esmc_6b=data/ml/eval/sensmap_6b_late.json \
        --knn esmc_600m=data/ml/eval/knnprofile_600m_coarse.json \
        --knn esmc_6b=data/ml/eval/knnprofile_6b_coarse.json \
        --output results/figures/ml/04_results_deployment_and_close_homologs/plm_sensitivity_map.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

# The figure re-aggregates over the intersection of the loaded maps' node sets,
# which is narrower than the set any single map summarised. Micro and MCC cannot
# be re-averaged from per-node summaries, so both come from the stored scores
# through the same function the map itself uses -- one definition, not two.
from metrics import aggregate_over_columns  # noqa: E402
from sensitivity_map import cell_scores_path  # noqa: E402

#: Metrics the surface can be drawn in. macro_aupr is the only one available for
#: maps written before scores were stored, so it stays the default.
METRIC_LABELS = {
    "macro_aupr": "Macro AUPR",
    "micro_aupr": "Micro AUPR",
    "macro_mcc": "Macro MCC @0.5",
    "micro_mcc": "Micro MCC @0.5",
}


FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]

# Same hues as plot_plm_depth_profile.py -- the two figures are read together.
PLM_COLORS = {"esmc_600m": "#1668b0", "esmc_6b": "#d95f02"}
PLM_LABELS = {"esmc_600m": "ESMC-600M", "esmc_6b": "ESMC-6B"}
PLM_ORDER = ["esmc_600m", "esmc_6b"]

TASK_TITLES = {"donor": "Acyl donor type", "acceptor": "Acceptor class"}

GRID_COLOR = "#BDBDBD"
MUTED_INK = "#4d4d4d"
CLAIM_INK = "#6a3d9a"
BASELINE_INK = "#8c8c8c"

# The ESMC report profiles depth by kNN accuracy on EC class and puts functional
# information at roughly three-quarters depth. That is the claim this figure is
# positioned against, so it is drawn rather than described.
ESMC_CLAIMED_DEPTH = 0.75

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logistic",
        dest="logistic",
        action="append",
        default=[],
        metavar="PLM=PATH",
        help="Logistic sensitivity map, as plm=path. Repeat to merge a coarse "
        "probe with a concentrated run, or to add a second model.",
    )
    parser.add_argument(
        "--knn",
        dest="knn",
        action="append",
        default=[],
        metavar="PLM=PATH",
        help="kNN depth profile, as plm=path. Drawn dashed on the profile panel.",
    )
    parser.add_argument(
        "--task",
        default="acceptor",
        choices=sorted(TASK_TITLES),
        help="Task to plot. Default acceptor; donor has too few common nodes to "
        "carry weight and is labelled as a sanity check when selected.",
    )
    parser.add_argument(
        "--output",
        default="results/figures/ml/04_results_deployment_and_close_homologs/plm_sensitivity_map.pdf",
        type=Path,
        help="Output path. An editable .svg sibling is always written alongside.",
    )
    parser.add_argument(
        "--metric",
        default="macro_aupr",
        choices=sorted(METRIC_LABELS),
        help="Quantity the surface is drawn in. macro_aupr is the only one "
        "available for maps written before their scores were stored.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def split_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"expected plm=path, got {spec!r}")
    plm, path = spec.split("=", 1)
    return plm.strip(), Path(path.strip())


def load_runs(specs: list[str]) -> list[tuple[str, Path, dict]]:
    runs: list[tuple[str, Path, dict]] = []
    for spec in specs:
        plm, path = split_spec(spec)
        if not path.exists():
            print(f"skipping absent map: {path}")
            continue
        runs.append((plm, path, json.loads(path.read_text())))
    return runs


def shared_nodes(runs: list[tuple[str, Path, dict]], task: str) -> list[str]:
    """Intersect the common node sets, and say so when a run disagrees."""
    sets = {path: set(doc["common_nodes"].get(task, [])) for _, path, doc in runs}
    shared = set.intersection(*sets.values()) if sets else set()
    for path, node_set in sets.items():
        dropped = len(node_set) - len(shared)
        if dropped:
            print(f"note: {path} contributes {dropped} node(s) absent elsewhere")
    return sorted(shared)


def check_folds(runs: list[tuple[str, Path, dict]]) -> str:
    """A differing fold hash means the surfaces are not on the same splits."""
    hashes = {doc["folds"]["fold_hash"] for _, _, doc in runs}
    if len(hashes) > 1:
        raise ValueError(
            "runs disagree on the evaluation folds; these surfaces are not "
            f"comparable: {sorted(h[:16] for h in hashes)}"
        )
    return hashes.pop()


def cell_metric(
    cell: dict, nodes: list[str], scores_dir: Path | None, metric: str, path: Path
) -> float | None:
    """One cell's value of `metric` over `nodes`.

    Macro AUPR is averaged from the per-node summaries in the JSON, which every
    map has. Anything else needs the score matrix, so a map written before
    ``<out>_scores/`` existed cannot supply it and says so rather than dropping
    the cell silently and leaving a hole in the surface.
    """
    if metric == "macro_aupr":
        scores = [cell["per_node"][n] for n in nodes if n in cell["per_node"]]
        if len(scores) != len(nodes):
            return None
        return float(np.mean(scores))

    if scores_dir is None:
        raise KeyError(
            f"{path} has no stored scores, so {metric} cannot be computed over "
            "the shared node set. Re-run that map, or plot --metric macro_aupr."
        )
    score_file = cell_scores_path(scores_dir, cell)
    if not score_file.exists():
        return None
    with np.load(score_file, allow_pickle=True) as data:
        names = [str(n) for n in data["node_names"]]
        index = {name: j for j, name in enumerate(names)}
        columns = [index[n] for n in nodes if n in index]
        if len(columns) != len(nodes):
            return None
        value = aggregate_over_columns(
            data["y_true"], data["y_score"], names, columns
        ).get(metric)
    return None if value is None else float(value)


def surfaces(
    runs: list[tuple[str, Path, dict]],
    task: str,
    nodes: list[str],
    metric: str = "macro_aupr",
) -> dict[str, dict[int, dict[float, float]]]:
    """{plm: {layer: {param value: `metric` over `nodes`}}}, re-aggregated."""
    out: dict[str, dict[int, dict[float, float]]] = defaultdict(lambda: defaultdict(dict))
    for plm, path, doc in runs:
        raw_dir = doc.get("scores_dir")
        scores_dir = Path(raw_dir) if raw_dir else None
        if scores_dir is not None and not scores_dir.is_absolute():
            scores_dir = REPO_ROOT / scores_dir
        for cell in doc["cells"]:
            if cell["task"] != task:
                continue
            value = cell_metric(cell, nodes, scores_dir, metric, path)
            if value is None:
                continue
            out[plm][int(cell["layer"])][float(cell["value"])] = value
    return {plm: dict(layers) for plm, layers in out.items()}


def prevalence_baseline(
    runs: list[tuple[str, Path, dict]], task: str, nodes: list[str]
) -> float:
    """Macro class-prevalence baseline over `nodes`, the number AUPR must beat.

    AUPR's null is prevalence, not 0.5, so a bare 0.91 on a two-label task and a
    bare 0.23 on a 46-label task are not on the same scale and cannot be read
    off the same axis without this line. Every cell of every map carries the
    same baseline by construction; a disagreement means the maps are not on the
    same labels and the figure would be lying, so it raises.
    """
    seen: set[tuple[float, ...]] = set()
    for _, path, doc in runs:
        for cell in doc["cells"]:
            if cell["task"] != task:
                continue
            base = cell.get("per_node_baseline")
            if base is None:
                raise KeyError(
                    f"{path} predates per_node_baseline; backfill it with "
                    "`sensitivity_map.py --backfill`"
                )
            seen.add(tuple(round(base[n], 9) for n in nodes))
    if len(seen) != 1:
        raise ValueError(f"maps disagree on the {task} prevalence baseline")
    return float(np.mean(seen.pop()))


def depth_fraction(surface: dict[int, dict[float, float]]) -> dict[int, float]:
    final = max(surface)
    return {layer: layer / final for layer in surface}


def best_per_layer(surface: dict[int, dict[float, float]]) -> dict[int, float]:
    """Max over the parameter values every layer in this surface actually has.

    Layers sampled by more than one run can carry a wider grid than layers
    sampled by one; restricting to the shared columns keeps the profile from
    rewarding grid coverage instead of depth.
    """
    shared = set.intersection(*(set(row) for row in surface.values()))
    if not shared:
        raise ValueError("no parameter value is present at every layer")
    return {layer: max(row[v] for v in shared) for layer, row in surface.items()}


def plot_profile(
    ax, log_surf, knn_surf, task: str, panel: str, baseline: float, metric: str
) -> None:
    plms = [p for p in PLM_ORDER if p in log_surf]
    plms += [p for p in sorted(log_surf) if p not in PLM_ORDER]

    # MCC's null is 0 at every prevalence, so the line it must beat is not the
    # class-prevalence line an AUPR axis carries.
    is_mcc = "mcc" in metric
    baseline_label = (
        "no-skill MCC (0.000)" if is_mcc
        else f"class-prevalence baseline ({baseline:.3f})"
    )
    ax.axhline(baseline, color=BASELINE_INK, linestyle=":", linewidth=1.6, zorder=2)
    ax.annotate(
        baseline_label,
        xy=(0.01, baseline),
        xytext=(0, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8,
        color=BASELINE_INK,
    )
    ax.axvline(ESMC_CLAIMED_DEPTH, color=CLAIM_INK, linestyle="--", linewidth=1.4, zorder=2)
    ax.annotate(
        "ESMC report: functional\ninformation peaks ~3/4 depth",
        # Pinned to the top of the axes: the baseline annotation owns the
        # bottom-left, and on the donor panel the two collide there.
        xy=(ESMC_CLAIMED_DEPTH, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8,
        color=CLAIM_INK,
    )

    for idx, plm in enumerate(plms):
        color = PLM_COLORS.get(plm, MUTED_INK)
        for family, surf, style, width in (
            ("logistic", log_surf.get(plm), "-", 2.0),
            ("kNN", knn_surf.get(plm), (0, (4, 2)), 1.5),
        ):
            if not surf:
                continue
            best = best_per_layer(surf)
            frac = depth_fraction(surf)
            layers = sorted(best)
            ax.plot(
                [frac[l] for l in layers],
                [best[l] for l in layers],
                linestyle=style,
                linewidth=width,
                color=color,
                alpha=1.0 if family == "logistic" else 0.65,
                zorder=3,
                label=f"{PLM_LABELS.get(plm, plm)} {family} ({max(surf) + 1} layers)",
            )
            if family != "logistic":
                continue

            peak_layer = max(best, key=best.get)
            ax.plot(
                frac[peak_layer],
                best[peak_layer],
                marker="o",
                markersize=8,
                color=color,
                markeredgecolor="white",
                markeredgewidth=1.6,
                linestyle="none",
                zorder=4,
            )
            # Peaks from both models land in the last few layers, so the two
            # callouts sit almost on top of each other unless they are pushed
            # apart on both axes -- one left of its marker, one right.
            side = -1 if idx % 2 == 0 else 1
            lift = (
                "" if is_mcc or baseline <= 0
                else f"  [{best[peak_layer] / baseline:.1f}x baseline]"
            )
            ax.annotate(
                f"layer {peak_layer} ({frac[peak_layer]:.2f})  "
                f"{best[peak_layer]:.3f}{lift}",
                xy=(frac[peak_layer], best[peak_layer]),
                xytext=(side * 26, 14 + 26 * idx),
                textcoords="offset points",
                ha="right" if side < 0 else "left",
                va="bottom",
                fontsize=8,
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.6},
            )

    ax.set_title(f"{panel}  Depth profile", loc="left", fontsize=11, pad=8)
    ax.set_xlabel("Relative transformer depth (embedding layer / final layer)")
    ax.set_ylabel(f"{METRIC_LABELS[metric]} (best over shared grid)")
    ax.set_xlim(0.0, 1.02)

    # The baseline sets the floor -- an AUPR axis that starts above its own null
    # exaggerates every difference on it. Headroom at the top is for the stacked
    # peak callouts, which otherwise run off the axes.
    curves = [
        v
        for surfs in (log_surf, knn_surf)
        for surf in surfs.values()
        for v in best_per_layer(surf).values()
    ]
    top, floor = max(curves), min(min(curves), baseline)
    span = max(top - floor, 1e-6)
    ax.set_ylim(floor - 0.04 * span, top + (0.12 + 0.10 * len(plms)) * span)
    legend = ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")


def plot_heatmap(ax, surface, plm: str, panel: str, vmin: float, vmax: float):
    layers = sorted(surface)
    values = sorted(set.intersection(*(set(row) for row in surface.values())))
    grid = np.array([[surface[l][v] for l in layers] for v in values])

    mesh = ax.imshow(
        grid,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, fontsize=7, rotation=90)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels([f"{v:g}" for v in values], fontsize=8)
    ax.set_xlabel("Embedding layer")
    ax.set_ylabel("Inverse regularisation C")

    peak = np.unravel_index(int(np.argmax(grid)), grid.shape)
    ax.plot(peak[1], peak[0], marker="s", markersize=9, markerfacecolor="none",
            markeredgecolor="white", markeredgewidth=1.8, zorder=4)
    ax.annotate(
        f"{grid[peak]:.4f}",
        xy=(peak[1], peak[0]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color="white",
    )
    ax.set_title(
        f"{panel}  {PLM_LABELS.get(plm, plm)} response surface",
        loc="left",
        fontsize=11,
        pad=8,
    )
    ax.grid(False)
    return mesh


def style_axes(ax) -> None:
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.0)


def save_figure(fig, output_path: Path, dpi: int) -> list[Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for path in (output_path, output_path.with_suffix(".svg")):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", format=path.suffix.lstrip("."))
        written.append(path)
    return written


def main() -> None:
    args = parse_args()
    log_runs = load_runs(args.logistic)
    knn_runs = load_runs(args.knn)
    if not log_runs:
        raise FileNotFoundError("no logistic sensitivity map found")

    fold_hash = check_folds(log_runs + knn_runs)
    nodes = shared_nodes(log_runs + knn_runs, args.task)
    if not nodes:
        raise ValueError(f"no node is common to every run for task {args.task!r}")
    print(f"folds {fold_hash[:16]} | {len(nodes)} shared {args.task} node(s)")

    log_surf = surfaces(log_runs, args.task, nodes, args.metric)
    knn_surf = surfaces(knn_runs, args.task, nodes, args.metric)

    plms = [p for p in PLM_ORDER if p in log_surf]
    plms += [p for p in sorted(log_surf) if p not in PLM_ORDER]

    fig = plt.figure(figsize=(6.2 * max(len(plms), 1), 8.4))
    grid = fig.add_gridspec(2, len(plms), height_ratios=[1.0, 0.95], hspace=0.32, wspace=0.16)

    if "mcc" in args.metric:
        baseline = 0.0
        print("no-skill MCC is 0 at every prevalence")
    else:
        baseline = prevalence_baseline(log_runs + knn_runs, args.task, nodes)
        print(f"prevalence baseline over the shared node set: {baseline:.4f}")

    ax_profile = fig.add_subplot(grid[0, :])
    plot_profile(ax_profile, log_surf, knn_surf, args.task, "A", baseline, args.metric)
    style_axes(ax_profile)

    flat = [v for surf in log_surf.values() for row in surf.values() for v in row.values()]
    vmin, vmax = float(np.min(flat)), float(np.max(flat))
    mesh = None
    for idx, plm in enumerate(plms):
        ax = fig.add_subplot(grid[1, idx])
        mesh = plot_heatmap(ax, log_surf[plm], plm, "BCDE"[idx], vmin, vmax)
        style_axes(ax)
    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=fig.axes[1:], fraction=0.03, pad=0.02)
        cbar.set_label(METRIC_LABELS[args.metric], fontsize=9)

    note = (
        f"{TASK_TITLES.get(args.task, args.task)} | "
        f"{METRIC_LABELS[args.metric].lower()} over the "
        f"{len(nodes)} labels scored in every cell of every run | "
        + ("no-skill 0" if "mcc" in args.metric
           else f"prevalence baseline {baseline:.3f}")
        + f" | {fold_hash[:16]} leave-one-group-out folds"
    )
    if args.task == "donor":
        note += " | too few labels to carry weight: sanity check only"
    fig.suptitle(note, y=0.995, fontsize=9, color=MUTED_INK)

    for path in save_figure(fig, args.output, args.dpi):
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
