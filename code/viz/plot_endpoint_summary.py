#!/usr/bin/env python3
"""
Endpoint summary: the method-result panel on one set of axes, with the
pinned reference arm broken out by empirical label-support and
nearest-training-identity quantiles. The reference is described as the selected
hypothesis-release model, not as an experimentally validated annotator.

Panel A compresses the complete result table to the methods needed for the
endpoint comparison. The independent-head MLP family is represented by one
fixed d1/w256/ReLU ten-seed aggregate, selected once by the co-primary maximin
rule rather than separately for each endpoint. The eight-cell architecture
breakout and shared-trunk sensitivity live in the supplementary MLP figure.

Runs for any declared endpoint -- acceptor class, superclass, or pathway, and
the separate donor task -- from the matching `summary_figure_stats.py` output.
The donor task has two nodes, so hit-rate@3 is undefined there and that column
is dropped rather than left blank; its support panel is also dropped, since
both donor nodes fall in one support bin and a one-row panel says nothing.

Form. A forest grid, not bars. Each cell carries a point estimate and a spread,
and the spread is the point of the figure -- a bar would imply a zero baseline
these metrics do not have, and would hide the uncertainty that drives every
conclusion here. Metrics run across columns on shared x-scales so a row can be
scanned horizontally and a column vertically.

Every row carries the same interval: a 95% bootstrap over the 52 union groups.
The ten-seed arms are not an exception -- their ten seeds are stacked as
bootstrap replicates so each draw averages over them, which makes the interval
a confidence statement about the seed-mean estimand and puts those rows on the
same footing as the single fits. Only the estimand differs, and a square marker
rather than a round one says so; the seeds' own sample SD lives in the JSON as
a stability number and is deliberately not drawn, since at two to three orders
of magnitude narrower it would read as an implausibly precise interval.

Colour follows `palette.py`, the project's single definition of figure colour.
Two jobs, two encodings:

  * method family is identity  -> three discrete plasma steps, the measured
    ceiling for that ramp being four; validated on a light surface at worst
    adjacent dE 16.8 (protan) / 22.1 (normal). The lightest step sits below 3:1
    on white, so every row is directly labelled and every marker carries a
    surface ring -- fill alone never identifies a row.
  * label support and percent identity are magnitudes -> an ordered plasma
    window, `plasma_colors(4, lo=0.12, hi=0.62)`, which passes the ordinal
    checks (monotone lightness, adjacent dL >= 0.06, light end clears the
    surface, hue spread under 40 degrees). The full ramp does not: its yellow
    end reads at 1.46:1 on white.

Panels B and C answer a question the aggregate cannot. Macro AUPR falls with
prevalence by construction, so a rare node drags the aggregate down even where
the model beats chance by a wide margin; and the deployment regime is defined
by distance from the characterized set, not by the average over it.

Inputs come from `code/ml/summary_figure_stats.py`, which does the resampling.

    python code/viz/plot_endpoint_summary.py \
        --points data/ml/eval/summary_figure_points_class.tsv \
        --stats data/ml/eval/summary_figure_stats_class.json \
        --output results/figures/ml/03_results_funcpred_ai_homology_guarded/endpoint_summary_class.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402  (import applies the project print rcParams)

REPO_ROOT = Path(__file__).resolve().parents[2]

METRICS: Sequence[tuple] = (
    ("macro_aupr", "Macro AUPR", True),
    ("micro_aupr", "Micro AUPR", True),
    ("precision_at_1", "Precision@1", False),
    ("precision_at_3", "Precision@3", False),
    ("hit_rate_at_3", "Hit rate@3", False),
)

FAMILY_COLORS = dict(zip(("esmc", "other_plm", "transfer"), P.plasma_middle_colors(3)))
FAMILY_LABELS = {
    "esmc": "ESMC-600M representation",
    "other_plm": "Other protein language model",
    "transfer": "Similarity transfer (no learned model)",
}
ORDINAL_COLORS = P.plasma_colors(4, lo=0.12, hi=0.62)

# Mirrors the same names in `code/ml/summary_figure_stats.py`, which writes
# them into the points file. Kept as literals rather than imported so the viz
# script stays free of the ML package; `code/tests/test_viz.py` compares the two
# modules' values, so a drift fails the suite instead of emptying a tier.
SINGLE_FIT = "single_fit"
SEED_MEAN = "seed_mean_10"
SELECTION_ELIGIBLE = "selection_eligible"
EXPLORATORY_SENSITIVITY = "exploratory_sensitivity"

# Panel A row order. Grouping by representation keeps each colour contiguous,
# and the seeded aggregates sit with the deterministic ESMC arms they share a
# feature input with rather than being exiled for having a different spread.
TIERS: Sequence[tuple] = (
    ("ESMC-600M layer 35, single fit", "esmc", SINGLE_FIT,
     SELECTION_ELIGIBLE),
    ("ESMC-600M layer 35, ten-seed mean", "esmc", SEED_MEAN,
     SELECTION_ELIGIBLE),
    ("Other protein language models", "other_plm", SINGLE_FIT,
     SELECTION_ELIGIBLE),
    ("Similarity transfer baselines", "transfer", SINGLE_FIT,
     SELECTION_ELIGIBLE),
)

BAND_ALPHA = 0.30
ROW_H = 0.30          # inches per row
MARKER = 7.0          # points; ~9 px at 96 dpi, above the 8 px floor
RING = 1.1            # surface ring so a light fill still reads as a mark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", type=Path,
                        default=REPO_ROOT / "data/ml/eval/summary_figure_points_class.tsv")
    parser.add_argument("--stats", type=Path,
                        default=REPO_ROOT / "data/ml/eval/summary_figure_stats_class.json")
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded/endpoint_summary.pdf")
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def draw_row(ax, y: float, row: pd.Series, color: str, xmax: float) -> None:
    """One point estimate with its 95% group-bootstrap interval.

    Geometry is uniform because the interval is: every row, seeded or not, is a
    bootstrap over the same 52 union groups. Only the marker changes, and only
    to name the estimand -- a square for a ten-seed mean, a circle for a single
    fit.

    An interval running past the axis is clipped and flagged with an arrow
    rather than allowed to set the scale for every other row: the widest
    intervals can be wide in small endpoint strata, and letting them stretch the
    axis would flatten the comparisons the figure is for.
    """
    lo, hi, point = float(row["lower"]), float(row["upper"]), float(row["point"])
    seed_mean = str(row.get("estimand", SINGLE_FIT)) == SEED_MEAN
    drawn_lo, drawn_hi = min(lo, xmax), min(hi, xmax)

    ax.add_patch(
        plt.Rectangle((drawn_lo, y - 0.28), max(drawn_hi - drawn_lo, 1e-9),
                      0.56, facecolor=color, edgecolor="none",
                      alpha=BAND_ALPHA, zorder=2)
    )
    # Interval ends, so a very narrow band is still visible as a range.
    for edge in (lo, hi):
        if edge <= xmax:
            ax.plot([edge, edge], [y - 0.28, y + 0.28], color=color, lw=1.0,
                    solid_capstyle="butt", zorder=3)
    if hi > xmax:
        ax.plot([xmax * 0.995], [y], marker=">", markersize=4.5, color=color,
                linestyle="none", zorder=3, clip_on=False)
    if point <= xmax:
        ax.plot([point], [y], marker="s" if seed_mean else "o",
                markersize=MARKER - 0.6 if seed_mean else MARKER, color=color,
                markeredgecolor="white", markeredgewidth=RING, linestyle="none",
                zorder=4)


def style_column(ax, label: str, xmax: float, *, show_ylabels: bool,
                 y_labels: List[str], baseline: float | None,
                 heading_rows: Sequence[int] = ()) -> None:
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(y_labels) - 0.5, -0.5)
    ax.set_yticks(range(len(y_labels)))
    if show_ylabels:
        ax.set_yticklabels(y_labels, fontsize=8)
        # Tier headings read as structure, not as another arm: bolder, larger,
        # and darker than a row label, with a rule beneath each so the block it
        # opens is bounded rather than merely preceded.
        for index in heading_rows:
            tick = ax.get_yticklabels()[index]
            tick.set_fontweight("bold")
            tick.set_fontsize(8.5)
            tick.set_color("#333333")
    else:
        ax.set_yticklabels([])
    for index in heading_rows:
        ax.axhline(index - 0.5, color="#D8D8D8", lw=0.6, zorder=0)
    ax.set_title(label, fontsize=9, pad=6)
    # Ticks and gridlines every 0.05 so a point can be read off the axis. Only
    # every second or fourth is labelled: at this column width the full set
    # collides, and the last label of one column would run into the first of
    # the next.
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    label_step = 0.1 if xmax <= 0.55 else 0.2
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _pos: (f"{v:.2f}".rstrip("0").rstrip(".") or "0")
        if abs(v / label_step - round(v / label_step)) < 1e-6
        and v <= xmax - 0.02 else ""))
    ax.tick_params(axis="x", labelsize=7.5, length=2.5)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#E6E6E6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9A9A9A")
    ax.spines["bottom"].set_linewidth(0.8)
    if baseline is not None:
        ax.axvline(baseline, color=P.UNCLASSIFIED_GREY, lw=1.0, ls=(0, (3, 2)),
                   zorder=1)


def panel_rows(df: pd.DataFrame, panel: str) -> List[tuple]:
    """Slots in first-seen order, as ``(kind, text)`` with kind ``row``."""
    sub = df[df["panel"] == panel]
    seen: List[tuple] = []
    for label in sub["row_label"]:
        if ("row", label) not in seen:
            seen.append(("row", label))
    return seen


def arm_rows(df: pd.DataFrame) -> List[tuple]:
    """Panel A slots, grouped into labelled tiers.

    A tier heading is a slot with no data drawn on it. The alternative --
    ordering the arms and trusting colour to convey the grouping -- fails for
    the one distinction that matters most here, since the seeded aggregates
    share both a colour and a feature input with the deterministic ESMC arms
    and differ only in what their spread means.
    """
    sub = df[df["panel"] == "arms"]
    slots: List[tuple] = []
    placed: set = set()
    for heading, family, estimand, status in TIERS:
        tier = sub[
            (sub["family"] == family)
            & (sub["estimand"] == estimand)
            & (sub["presentation_status"] == status)
        ]
        labels: List[str] = []
        for label in tier["row_label"]:
            if label not in labels:
                labels.append(label)
        if not labels:
            continue
        slots.append(("head", heading))
        slots.extend(("row", label) for label in labels)
        placed.update(labels)

    # An arm whose (family, estimand, status) triple matches no tier would not be
    # drawn. Silently omitting a comparator from the method-comparison panel is
    # the one failure this figure cannot be allowed to have, so a new
    # combination is a hard error rather than a missing row.
    missing = sorted(set(sub["row_label"]) - placed)
    if missing:
        raise SystemExit(
            "no TIERS entry accepts these arms, so they would be dropped from "
            f"panel A: {', '.join(missing)}"
        )
    return slots


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.points, sep="\t")
    # A points file written before the estimand column existed would otherwise
    # fail deep inside the draw loop with a bare KeyError, which reads like a
    # plotting bug rather than what it is: stale inputs for a figure whose arm
    # population has changed.
    required = {"panel", "row_label", "family", "estimand",
                "presentation_status", "metric", "point", "lower", "upper"}
    if not required.issubset(df.columns):
        raise SystemExit(
            f"{args.points} is missing {sorted(required - set(df.columns))}; "
            "regenerate it with code/ml/summary_figure_stats.py"
        )
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    base = stats.get("prevalence_baseline", {})
    level = stats.get("level", "class")
    task = stats.get("task", "acceptor")
    # Donor carries two nodes, so hit-rate@3 is undefined and never emitted.
    # Defensive against points files written before the vacuity guard: a
    # ranking@k over k or fewer nodes is 1.0 by construction, not a result.
    at_k = df["metric"].str.extract(r"_at_(\d+)$")[0].astype(float)
    df = df[~(at_k.notna() & (at_k >= df["n_nodes"]))].copy()
    present = set(df["metric"])
    metrics = [m for m in METRICS if m[0] in present]

    n_pid_missing = int(
        stats.get("pid_stratification", {}).get("n_without_identity", 0)
    )
    pid_missing_note = (
        f" ({n_pid_missing} no-alignment row"
        f"{'s' if n_pid_missing != 1 else ''} excluded)"
        if n_pid_missing else ""
    )
    panels = [
        ("arms",
         "A  Method results   (one fixed independent-head MLP representative; "
         "architecture breakout reported separately)",
         arm_rows(df)),
        ("support",
         "B  Pinned reference arm by empirical label-support quantile   "
         "(ranking metrics are computed within each stratum's own nodes, so "
         "they are not comparable across rows or to panel A)",
         panel_rows(df, "support")),
        ("pid", "C  Pinned reference arm vs sequence transfer, by empirical "
                f"nearest-training-PID quartile{pid_missing_note}",
         panel_rows(df, "pid")),
    ]
    # Count data rows, not headings: a tier heading is not a result.
    panels = [
        p for p in panels
        if sum(kind == "row" for kind, _ in p[2]) >= (2 if p[0] == "support"
                                                      else 1)
    ]

    # One shared x-scale per metric across all panels, so a column is scannable
    # top to bottom without re-reading the axis. Empirical PID strata contain
    # 78--90 enzymes, so every displayed interval can set the common scale.
    xmax = {}
    for key, _, _ in metrics:
        vals = df[df["metric"] == key]["upper"]
        xmax[key] = float(min(1.0, np.ceil(vals.max() * 20) / 20 + 0.05))

    # Margins are fixed in inches and converted, not left as fractions: panel A
    # now runs to two dozen arms, and a fractional top margin would grow the
    # title gap in step with the row count.
    # Margins and the inter-panel gap are fixed in inches and converted, not
    # left as fractions. Panel A now runs to two dozen arms, so a fractional
    # top margin would grow the title gap in step with the row count and a
    # fractional hspace -- which matplotlib takes against the *mean* axes
    # height -- would open a hand's width between panels A and C.
    heights = [len(rows) * ROW_H + 0.55 for _, _, rows in panels]
    top_in, bottom_in, gap_in = 1.05, 1.05, 0.80
    fig_h = sum(heights) + top_in + bottom_in + gap_in * (len(panels) - 1)
    fig = plt.figure(figsize=(13.0, fig_h))
    gs = fig.add_gridspec(
        len(panels), len(metrics),
        height_ratios=heights, width_ratios=[1.0] * len(metrics),
        left=0.255, right=0.995,
        top=1.0 - top_in / fig_h, bottom=bottom_in / fig_h,
        hspace=gap_in / (sum(heights) / len(heights)), wspace=0.155,
    )

    panel_first_axes = []
    for pi, (panel, title, rows) in enumerate(panels):
        sub = df[df["panel"] == panel]
        for mi, (key, mlabel, has_baseline) in enumerate(metrics):
            ax = fig.add_subplot(gs[pi, mi])
            if mi == 0:
                panel_first_axes.append(ax)
            cell = sub[sub["metric"] == key].set_index("row_label")
            data_index = 0
            for yi, (kind, text) in enumerate(rows):
                if kind == "head":
                    continue
                if text not in cell.index:
                    data_index += 1
                    continue
                row = cell.loc[text]
                if panel == "support":
                    color = ORDINAL_COLORS[
                        min(data_index, len(ORDINAL_COLORS) - 1)]
                else:
                    color = FAMILY_COLORS[row["family"]]
                draw_row(ax, yi, row, color, xmax[key])
                data_index += 1
            display = [text if kind == "head"
                       else _display_label(panel, text, sub)
                       for kind, text in rows]
            style_column(
                ax, "", xmax[key],
                show_ylabels=(mi == 0), y_labels=display,
                heading_rows=[i for i, (kind, _) in enumerate(rows)
                              if kind == "head"],
                # The endpoint-wide prevalence belongs only to panel A.
                # Support and PID strata have different prevalences; repeating
                # the global line there would give those rows a false baseline.
                baseline=(base.get(key)
                          if has_baseline and panel == "arms" else None),
            )
            if pi == 0:
                ax.set_title(mlabel, fontsize=9.5, pad=7, fontweight="medium")

    # Panel captions, placed from the rendered axes rather than guessed
    # offsets. Panel A clears the metric column titles as well as its own axes.
    fig.canvas.draw()
    for pi, (ax, (_, title, _)) in enumerate(zip(panel_first_axes, panels)):
        box = ax.get_position()
        clearance = (0.30 if pi == 0 else 0.11) / fig_h
        fig.text(0.012, box.y1 + clearance, title, ha="left", va="bottom",
                 fontsize=9.5, fontweight="bold")

    # Colour keys the family, so the family entries are swatches. Marker shape
    # keys the spread and nothing else; giving the families markers too would
    # make shape look like it carried two meanings at once.
    handles = [
        Patch(facecolor=FAMILY_COLORS[k], edgecolor="none", alpha=0.55,
              label=FAMILY_LABELS[k])
        for k in FAMILY_COLORS
    ]
    # The estimand, keyed by marker shape, since it varies within one colour.
    # The interval needs no key per row -- it is the same procedure everywhere,
    # so it is stated once.
    handles.extend([
        plt.Line2D([], [], marker="o", linestyle="none", markersize=MARKER,
                   color="#6E6E6E", markeredgecolor="white",
                   markeredgewidth=RING, label="Single fit"),
        plt.Line2D([], [], marker="s", linestyle="none",
                   markersize=MARKER - 0.6, color="#6E6E6E",
                   markeredgecolor="white", markeredgewidth=RING,
                   label="Mean over 10 declared seeds"),
        plt.Line2D([], [], color=P.UNCLASSIFIED_GREY, lw=1.0, ls=(0, (3, 2)),
                   label="Panel A prevalence baseline (AUPR columns only)"),
    ])
    # Panel B is one model, so its fill is an ordered magnitude rather than an
    # identity. Keyed explicitly: its light end would otherwise read as the
    # transfer hue from panels A and C. Omitted when that panel is absent --
    # the donor task puts both its nodes in one support bin.
    # Swatches, not squares: a square marker now means a seed aggregate.
    has_support = any(p[0] == "support" for p in panels)
    handles.extend(
        Patch(facecolor=c, edgecolor="none", alpha=0.55,
              label=("Panel B, label support: fewest" if i == 0
                     else "most" if i == len(ORDINAL_COLORS) - 1 else ""))
        for i, c in enumerate(ORDINAL_COLORS if has_support else [])
    )
    fig.legend(handles=handles, loc="lower center",
               ncol=4 if has_support else 3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.008),
               columnspacing=1.1, handletextpad=0.5)

    endpoint = f"{task.capitalize()} {level}" if task == "acceptor" else "Donor type"
    counts = stats.get("presentation_counts", {})
    n_selected = int(counts.get(
        SELECTION_ELIGIBLE,
        sum(
            arm.get("presentation_status", SELECTION_ELIGIBLE)
            == SELECTION_ELIGIBLE
            for arm in stats.get("arms", {}).values()
        ),
    ))
    n_exploratory = int(counts.get(
        EXPLORATORY_SENSITIVITY,
        sum(
            arm.get("presentation_status") == EXPLORATORY_SENSITIVITY
            for arm in stats.get("arms", {}).values()
        ),
    ))
    exploratory_text = (
        f" + {n_exploratory} exploratory sensitivit"
        f"{'y' if n_exploratory == 1 else 'ies'}"
        if n_exploratory else ""
    )
    fig.suptitle(
        f"{endpoint} endpoint under LOUGO@70 "
        f"({stats.get('n_nodes', '?')} nodes, {stats.get('n_enzymes', '?')} enzymes; "
        f"{n_selected} primary arms{exploratory_text}; "
        "95% group-bootstrap intervals "
        "over 52 union groups; method selection is not frozen)",
        fontsize=11.5, y=1.0 - 0.30 / fig_h,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".svg")):
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight",
                    format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)


def _display_label(panel: str, label: str, sub: pd.DataFrame) -> str:
    """Row label carrying its own denominator, so no cell needs a footnote.

    Read from the whole panel rather than one metric column: a stratum can be
    single-class for macro AUPR -- which drops that cell -- while still
    carrying the ranking metrics, and its label must not silently revert.
    """
    match = sub[sub["row_label"] == label]
    if match.empty:
        return label
    row = match.iloc[0]
    if panel == "support":
        return f"{label.replace('support ', '')}  ({int(row['n_nodes'])} nodes)"
    if panel == "pid":
        bucket, arm = label.split(" | ", 1)
        short = "ESMC-600M LR" if "ESMC" in arm else "MMseqs2 NN"
        return f"{bucket}  n={int(row['n'])}   {short}"
    return label


if __name__ == "__main__":
    main()
