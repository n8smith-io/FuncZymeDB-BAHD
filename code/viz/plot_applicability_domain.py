#!/usr/bin/env python3
"""
Applicability domain: is the LOUGO@70 test condition as hard as deployment, and
harder than a random split?

Two transfer populations are drawn, both measured to the nearest
*characterized* enzyme:

  LOUGO@70 test condition -- each of the 337 characterized enzymes to its
    nearest characterized neighbour **outside its own union group**. This is
    exactly what the kNN arm sees at test time, because the fold construction
    removes the group.
  Deployment -- each of the 8,897 uncharacterized BAHDs to its nearest
    characterized enzyme, with nothing removed, because at deployment nothing is.

The question the figure answers is whether a reported LOUGO@70 number transfers,
and it has two halves that are easy to conflate. The benchmark must not be
*easier* than deployment: if the deployment distances were systematically
larger, the evaluation would be flattering the method and every predicted
annotation on the uncharacterized set would rest on neighbours more distant than
any the benchmark ever tested. They are not larger. And the benchmark must not
be trivially easy to begin with: this family carries close paralogues across
species, so an ungrouped split leaves a near-twin of most test enzymes in
training -- median nearest neighbour 81% identical, against 39.5% under
LOUGO@70 -- and would measure retrieval rather than generalisation.

That second condition is shown directly on both rows as a dashed mid-palette
distribution: every characterized enzyme to its nearest other characterized
enzyme, with nothing removed. The leave-one-orthogroup-out curve
lands within 0.006 of the benchmark's median cosine distance, where it can only
be drawn as a texture on the curve it is being compared to, so it remains a
reported effect size rather than another line.

The deployment bars in both histograms split every distance bucket by whether
the sequence shares an orthogroup with a characterized enzyme, which is the
relation the fold construction removes. 53% do: their OG-mate is available at
deployment and is exactly what LOUGO@70 withholds. The other 47% have no
characterized OG-mate. Between them the two regimes cover the whole deployment
set, and the bucket-level stacks show where each regime lies on both retrieval
axes.

The pairwise tests behind those statements are computed in
code/ml/applicability_stats.py and read from its cache, so the panel text and
the numbers in the record cannot drift apart. Each panel reports Cliff's delta
against LOUGO@70 with a bootstrap interval, because the deployment comparison is
an *equivalence* claim and a large p-value does not establish one; the module
docstring carries the margin, the bands and the dependence caveat.

Two rows, two metrics, because they answer to different objections:

  Top, embedding cosine -- the quantity kNN actually ranks on, so a sequence's
    position is its true retrieval difficulty. This is the operationally correct
    axis and the one the transfer claim rests on.
  Bottom, sequence identity -- the quantity the *split* was built on, under the
    identical pinned rule (similarity.PID_PARAMS: --cov-mode 0, -c 0.8, -s 7.5).
    It is the axis a reader who distrusts embedding geometry will ask for, and
    it independently confirms the split's own guarantee: no characterized enzyme
    sees an out-of-group neighbour above 0.70, so the LOUGO curve is hard-bounded
    at 1 - PID = 0.30 by construction and visibly stops there.

The two rows disagree in an informative way, and the disagreement is the reason
both are drawn. Cosine distance is defined for every pair; identity is not. Under
the pinned 80% coverage rule 2,095 of the 8,897 uncharacterized sequences clear
no alignment to any characterized enzyme at all. They are not plotted inside the
distribution -- "no detectable homolog at 80% coverage" and "a 0%-identical
homolog" are different statements and only the first is true of them -- but they
are not hidden either: the deployment ECDF is normalised by the full 8,897, so it
terminates at 0.765 rather than 1.0, and the shortfall is the no-hit fraction,
labelled directly. Those sequences are overwhelmingly fragmentary gene models
(median 231 aa against 449 for the rest and 442 for the characterized set), so
the bar is mostly a sequence-completeness artefact of the reference proteomes
rather than a biological hole in the applicability domain. The figure says so, in
the panel, because a reader who is not told will assume the harder reading.

The two histogram panels deliberately share the same fixed 0--1 distance scale
and per-bin probability normalization. Both use bins anchored at zero with width 0.025, so
bar widths and positions are comparable across metrics rather than being tuned
to the observed range. At the available benchmark size, the apparent two peaks
in the identity histogram disappear after a small change in bin width or KDE
bandwidth; the histogram is therefore a distribution display, not evidence of
two biological populations. The adjacent ECDF supplies the bin-independent
view.

Read both rows as axes, not projections. A UMAP of the same embeddings would
invite the reader to infer neighbourhood from 2D proximity, which in 1152
dimensions it does not track.

Both rows run left-to-right from easy to hard. That is why the bottom row plots
1 - identity rather than identity: it keeps the direction, the mean markers and
the "within benchmark pQ" readout meaning the same thing in every panel. The
familiar units are not lost -- the mirrored top axis is ticked in %ID.

Colour: LOUGO@70 is the dark plasma step. In both histograms, deployment bars
are stacked orange for sequences with a characterized OG-mate and off-ramp grey
for those without one; the all-characterized reference is the middle plasma
step and dashed. Means are dots on the axis rather than vertical rules.

    python code/ml/applicability_pid.py            # builds the identity cache
    python code/ml/applicability_stats.py          # cosine vectors + the tests
    python code/viz/plot_applicability_domain.py \
        --output results/figures/ml/03_results_funcpred_ai_homology_guarded/applicability_domain.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette as P  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO_ROOT / "data/ml/results/8fb217da69cb"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN,
                   help="supplies enzyme order and the persisted union groups")
    p.add_argument("--stats-cache", type=Path,
                   default=REPO_ROOT / "data/ml/applicability_stats.json",
                   help="written by code/ml/applicability_stats.py; carries the "
                        "distance vectors for all four conditions and the "
                        "pairwise tests drawn on the panels")
    p.add_argument("--output", type=Path,
                   default=REPO_ROOT / "results/figures/ml/03_results_funcpred_ai_homology_guarded/applicability_domain.pdf")
    p.add_argument("--dpi", type=int, default=400)
    return p.parse_args()


def load_stats(args) -> dict:
    """Load every distance vector and every test from the one cache.

    The figure computes nothing itself. Both the vectors it draws and the effect
    sizes it prints come from code/ml/applicability_stats.py, so a panel cannot
    report a delta that was measured on a different set of distances than the
    one plotted beside it -- which is exactly what happens when a figure script
    recomputes its own copy of the nearest-neighbour search.
    """
    if not args.stats_cache.exists():
        raise SystemExit(
            f"no stats cache at {args.stats_cache}; run\n"
            f"    code/utils/run_detached.sh applicability_stats "
            f"python code/ml/applicability_stats.py")
    payload = json.loads(args.stats_cache.read_text())
    if str(payload.get("run_dir")) != str(args.run_dir):
        raise SystemExit(
            f"stats cache was built against {payload.get('run_dir')}, not "
            f"{args.run_dir}; the rows would use different union groups")
    for metric in ("cosine", "identity"):
        payload[metric] = {k: np.asarray(v, dtype=float)
                           for k, v in payload[metric].items()}
    return payload


def effect(payload: dict, metric: str, other: str,
           reference: str = "lougo") -> dict:
    """Cliff's delta of ``reference`` against ``other``, sign fixed to that view.

    The cache stores each pair once, in a fixed condition order. A panel that
    always reads "LOUGO@70 versus X" needs half of them flipped, and flipping
    the sign means flipping the interval and swapping its ends too -- doing that
    at the call site is where a plus becomes a minus.
    """
    for row in payload["tests"][metric]:
        if {row["a"], row["b"]} != {reference, other}:
            continue
        flip = row["a"] != reference
        sign = -1.0 if flip else 1.0
        ci = [sign * row["delta_ci"][1], sign * row["delta_ci"][0]] if flip \
            else list(row["delta_ci"])
        return {"delta": sign * row["cliffs_delta"], "ci": ci,
                "magnitude": row["magnitude"], "verdict": row["verdict"],
                "ks_p": row["ks_p_holm"]}
    raise KeyError(f"no {reference} vs {other} row in the {metric} tests")


BIN_WIDTH = 0.025


def aligned_bins(upper: float, width: float = BIN_WIDTH) -> np.ndarray:
    """Bin edges on a fixed grid from zero, extended past ``upper``.

    Anchored at zero with a width that divides the 0.1 tick spacing, so every
    labelled tick falls on a bin edge and exactly four bars span one tick
    interval. A linspace over the data range does neither: its edges drift with
    the observed maximum, so bars straddle the ticks and the two rows -- whose
    maxima differ -- get silently different bin widths, which makes their shapes
    not comparable even though they are drawn as a matched pair.
    """
    n = int(np.ceil(round(upper / width, 6)))
    return np.arange(n + 1) * width


def draw_histogram(ax, series, upper, probability_upper: float,
                   legend_loc: str = "upper right", regimes=None) -> np.ndarray:
    """Per-bin probabilities with means marked on the axis.

    Deployment is filled and the benchmark is an outline, so the reader can see
    at a glance which curve rests on thousands of points and which rests on a
    few hundred, and so the two stay separable where they overlap -- which,
    since that overlap is the result, is most of the axis.
    """
    # At 0.025 the characterized series are near the resolution where sampling
    # noise starts drawing as structure at n=337, so this is the floor, not a
    # default to tighten further.
    bins = aligned_bins(upper)
    deploy = next(s for s in series if s["name"] == "deploy")
    deployment_mean_specs = []
    if regimes is None:
        ax.hist(deploy["values"], bins=bins,
                weights=np.full(len(deploy["values"]), 1 / len(deploy["values"])),
                color=deploy["colour"], alpha=0.68, edgecolor="white",
                linewidth=0.35, zorder=1, label=deploy["label"])
        deployment_mean_specs.append((deploy["values"], deploy["colour"]))
    else:
        regimes = np.asarray(regimes)
        if len(regimes) != len(deploy["values"]):
            raise ValueError("deployment regimes and distances are not aligned")
        shares = deploy["values"][regimes == "shares_og"]
        without = deploy["values"][regimes == "no_char_og"]
        deployment_mean_specs.extend([
            (shares, deploy["colour"]),
            (without, P.NEUTRAL_GREY),
        ])
        denominator = len(deploy["values"])
        ax.hist([shares, without], bins=bins, stacked=True,
                weights=[np.full(len(shares), 1 / denominator),
                         np.full(len(without), 1 / denominator)],
                color=[deploy["colour"], P.NEUTRAL_GREY],
                edgecolor="white", linewidth=0.35, zorder=1,
                label=["deployment: characterized OG-mate",
                       "deployment: no characterized OG-mate"])

    for s in series:
        if s["name"] == "deploy":
            continue
        ax.hist(s["values"], bins=bins,
                weights=np.full(len(s["values"]), 1 / len(s["values"])),
                histtype="step", color=s["colour"], linewidth=s["lw"],
                linestyle=s["ls"], zorder=s["zorder"], label=s["label"])

    # Means are point estimates, so show them as points on the axis rather than
    # tall rules that can be mistaken for thresholds or extra histogram edges.
    mean_specs = deployment_mean_specs + [
        (s["values"], s["colour"]) for s in series if s["name"] != "deploy"
    ]
    for values, colour in mean_specs:
        ax.plot(np.mean(values), 0, marker="o", ms=6.2,
                markerfacecolor=colour, markeredgecolor="white",
                markeredgewidth=0.75, clip_on=False, zorder=8)
    ax.text(0.995, 0.02, "dots on axis = means", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.0, color=P.MUTED_INK)
    ax.set_ylabel("fraction of sequences in bin", fontsize=8.5)
    ax.set_ylim(0, probability_upper)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels,
              frameon=False, fontsize=6.4, loc=legend_loc,
              handlelength=1.8, borderaxespad=0.2, labelspacing=0.35)
    return bins


def draw_ecdf(ax, series, d_test, d_deploy, colours, n_test, n_deploy,
              offsets=None) -> None:
    """ECDFs normalised by the *full* population sizes.

    Dividing by ``n_test`` / ``n_deploy`` rather than by the number of plotted
    points is what makes an undefined identity visible: a curve that covers only
    part of its population terminates below 1.0, and the shortfall is exactly the
    fraction with no measurable distance. On the cosine row every distance is
    defined and both curves reach 1.0, so the normalisation costs nothing there.
    """
    c_test, c_deploy = colours
    # All four conditions, because the ECDF is the bin-independent view and the
    # separation the figure claims -- benchmark on top of deployment, both far
    # right of the random split -- is a statement about whole distributions, not
    # about where a mode happens to land.
    for s in series:
        v = np.sort(s["values"])
        ax.plot(v, np.arange(1, len(v) + 1) / s["n_total"], color=s["colour"],
                lw=s["ecdf_lw"], ls=s["ls"], zorder=s["zorder"])

    # Label placement is per-panel. On the cosine row the three benchmark
    # percentiles are spread across the axis and the default upper-left
    # placement works; on the identity row they fall within 0.05 of each other,
    # because the benchmark's identity distribution is far narrower than its
    # cosine distribution, and three stacked two-line labels would overprint.
    # ``offsets`` lets the caller fan them out rather than have this function
    # guess from geometry it cannot see.
    default = {50: (-8, 5, "right", "bottom"), 75: (-8, 5, "right", "bottom"),
               90: (10, -4, "left", "top")}
    offsets = offsets or default
    for q in (50, 75, 90):
        t = np.percentile(d_test, q)
        frac = (d_deploy <= t).sum() / n_deploy
        ax.plot([t, t], [0, frac], color=P.FAINT_INK, lw=0.8, ls=(0, (2, 2)),
                zorder=1)
        ax.plot([0, t], [frac, frac], color=P.FAINT_INK, lw=0.8, ls=(0, (2, 2)),
                zorder=1)
        ax.plot([t], [frac], marker="o", ms=4.5, color=P.INK, zorder=5)
        dx_, dy_, ha, va = offsets[q]
        ax.annotate(f"{frac*100:.0f}% within\nbenchmark p{q}", xy=(t, frac),
                    xytext=(dx_, dy_), textcoords="offset points",
                    ha=ha, va=va, fontsize=7.0, color=P.MUTED_INK, zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=P.FAINT_INK,
                                    shrinkA=0, shrinkB=2)
                    if offsets is not default else None)
    ax.set_ylabel("cumulative fraction", fontsize=8.5)
    ax.set_ylim(0, 1.0)


def draw_loco(ax, trace: dict, colours) -> None:
    """LOCO difficulty and retrieval against the clustering threshold.

    Plotted on categorical x positions, not on the identity value: the sweep is
    denser at the top (100, 99, 95, 90) than at the bottom, and on a linear
    identity axis those four points would pile into the left margin while the
    30-10 tail -- which exists only to show the degenerate region -- would get
    most of the width. Even spacing gives each threshold the same say.

    Direction matches every other panel: looser clustering is a harder
    benchmark, so difficulty rises to the right.
    """
    c_test, _ = colours
    rows = trace["thresholds"]
    x = np.arange(len(rows))
    thr = [r["min_seq_id"] for r in rows]

    # Where connected components have chained the family into one piece there is
    # no out-of-cluster neighbour to retrieve, so the difficulty curve is not
    # merely high there -- it is undefined. Shade it rather than let the line
    # run to the axis and read as "hardest".
    degenerate = [i for i, r in enumerate(rows) if r["median_distance"] is None]
    if degenerate:
        ax.axvspan(min(degenerate) - 0.5, x[-1] + 0.5, color="#F2F2F2",
                   zorder=0, linewidth=0)
        ax.annotate("family is one\nconnected component:\nnothing left to retrieve",
                    xy=((min(degenerate) + x[-1]) / 2, 0.5),
                    ha="center", va="center", rotation=90, fontsize=5.6,
                    color=P.MUTED_INK, zorder=6)

    defined = [i for i, r in enumerate(rows) if r["median_distance"] is not None]
    ax.plot(x[defined], [rows[i]["median_distance"] for i in defined],
            color=c_test, lw=1.9, marker="o", ms=3.2, zorder=4)
    ax.plot(x, [r["coverage"] for r in rows], color=P.MUTED_INK, lw=1.2,
            ls=(0, (4, 2)), zorder=3)
    # Two traces and direct labels, not three and a legend: at this column width
    # a three-entry legend covers the curve it explains. The largest-component
    # fraction is what makes coverage collapse, and the shaded region says so in
    # words, so the trace itself was the redundant one.
    # Both labels go in the panel's one large empty region, the upper left: the
    # difficulty curve starts low and the coverage line runs along the top, so
    # everything between them at the strict end is free.
    ax.annotate("median 1 − ID to\nnearest\nout-of-cluster\nneighbour",
                xy=(0.03, 0.80), xycoords="axes fraction", ha="left",
                va="top", fontsize=5.8, color=c_test, zorder=6)
    ax.annotate("fraction with any\nout-of-cluster hit",
                xy=(0.03, rows[0]["coverage"] - 0.03), xycoords=("axes fraction",
                                                                 "data"),
                ha="left", va="top", fontsize=5.8, color=P.MUTED_INK, zorder=6)

    # The pinned split marked as a point, not read off the curve: it is the
    # union of the 70% clusters with the orthogroups, so it is coarser than any
    # point on an identity-only sweep and the vertical gap at 0.70 is exactly
    # what the orthogroup merge buys.
    pinned = trace["pinned_union"]
    i70 = thr.index(0.70)
    ax.plot([i70], [pinned["median_distance"]], marker="D", ms=6,
            color="white", markeredgecolor=c_test, markeredgewidth=1.6,
            zorder=6)
    ax.annotate(f"pinned split\n(∪ orthogroups)\n{pinned['n_groups']} groups",
                xy=(i70, pinned["median_distance"]), xytext=(6, 7),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=5.8, color=c_test, zorder=6)
    ax.annotate(f"identity only\n{rows[i70]['n_groups']} clusters",
                xy=(i70, rows[i70]["median_distance"]), xytext=(3, -4),
                textcoords="offset points", ha="left", va="top",
                fontsize=5.8, color=P.MUTED_INK, zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.0%}".rstrip("%") for t in thr], fontsize=5.8,
                       rotation=90)
    ax.set_xlim(-0.5, x[-1] + 0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("clustering threshold (% identity)", fontsize=7.5)
    ax.set_ylabel("distance, or fraction of the set", fontsize=7.5)


def draw_og_composition(ax, comp: dict, pinfo: dict) -> None:
    """Which of the two deployment regimes each uncharacterized BAHD is in.

    The distribution panels measure how far the nearest characterized enzyme is.
    This one asks what *relation* it stands in, which is the question the
    LOUGO@70 split is defined by:

      Shares an orthogroup with a characterized enzyme. That OG-mate is
        available at deployment and is exactly what the fold construction
        removes, so for these sequences the benchmark is a strictly harder task
        than the real one and its number is a floor.
      No characterized OG-mate. Nothing an OG-aware split would have withheld is
        there at deployment either, so the benchmark condition is the matched
        one.

    Split in grey and stacked by alignability rather than drawn as two separate
    panels, because the two properties cross: 726 sequences share an orthogroup
    with a characterized enzyme and still clear no alignment at the pinned
    coverage. Stacking keeps the unalignable count visible inside the relation
    it belongs to instead of implying it is a third, disjoint group. Grey
    throughout: this panel is the population's aggregate composition, while
    both histograms use orange/grey to show the same relation within bins.
    """
    n = comp["n_unchar"]
    groups = ("shares_og", "no_char_og")
    # Wrapped narrow rather than set smaller: two bars share a panel 62% the
    # width of a main one, so a label wider than about thirteen characters
    # collides with its neighbour whatever the point size.
    labels = ("shares an OG\nwith a\ncharacterized\nenzyme",
              "no\ncharacterized\nOG-mate")
    for i, group in enumerate(groups):
        g = comp[group]
        base = g["alignable"] / n
        ax.bar(i, base, width=0.62, color=P.NEUTRAL_GREY,
               edgecolor=P.MUTED_INK, linewidth=0.6, zorder=3)
        ax.bar(i, g["unalignable"] / n, bottom=base, width=0.62,
               color="white", edgecolor=P.MUTED_INK, linewidth=0.6,
               hatch="////", zorder=3)
        ax.annotate(f"{g['total']:,}\n({g['total'] / n * 100:.0f}%)",
                    xy=(i, g["total"] / n), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.0, color=P.INK, zorder=4)
        # Inside the hatched segment, the count alone: what the hatch means is
        # said once, under the panel, rather than twice inside a bar 0.6 inches
        # wide.
        ax.annotate(f"{g['unalignable']:,}",
                    xy=(i, (base + g["total"] / n) / 2), ha="center",
                    va="center", fontsize=6.0, color=P.INK, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.18", fc="white",
                              ec="none"))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, fontsize=6.2)
    ax.set_xlim(-0.62, len(groups) - 0.38)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel(f"fraction of the {n:,} uncharacterized BAHDs", fontsize=7.5)


def build_series(values: dict, n_total: dict, colours,
                 *, include_all_characterized: bool = False) -> list[dict]:
    """The drawn conditions as draw specs, benchmark first.

    ``n_total`` is the *population* size, not the number of plotted points, so
    an ECDF over a condition with undefined identities terminates below 1.0 by
    exactly the undefined fraction.
    """
    c_test, c_deploy = colours
    c_all = P.plasma_middle_colors(3)[1]
    # Both rows show the all-characterized reference alongside the two transfer
    # populations; LOOGO remains measured but not drawn.
    # LOOGO lands within 0.006 of the benchmark in median cosine distance, so on
    # this axis it can only be rendered as a texture on the LOUGO@70 curve and
    # remains an effect size rather than another line. The orthogroup composition
    # panel carries that question in the form that has a visible answer: how much
    # of the deployment set stands in the relation an OG-aware split removes.
    style = [
        ("lougo", c_test, "solid", 1.9, 3.0, "LOUGO@70 (outside own union group)"),
        ("deploy", c_deploy, "solid", 1.4, 2.0,
         "deployment (uncharacterized, nothing removed)"),
    ]
    if include_all_characterized:
        style.append(
            ("random", c_all, "--", 1.5, 2.5,
             "all characterized (nearest other characterized)")
        )
    series = []
    for name, colour, ls, lw, zorder, label in style:
        v = values[name]
        series.append({
            "name": name, "values": v, "colour": colour, "ls": ls, "lw": lw,
            "ecdf_lw": 2.0, "zorder": zorder, "fill": name == "deploy",
            "n_total": n_total[name],
            "label": f"{label}, n={len(v):,}",
            "legend_rank": len(series),
        })
    return series


CONDITION_KEY = ("LOUGO@70 = each characterized enzyme to its nearest "
                 "characterized neighbour outside its\nown union group, the "
                 "condition the pinned folds impose · deployment = each "
                 "uncharacterized\nBAHD to its nearest characterized enzyme, "
                 "with nothing removed")


def footnote(ax, text: str, *, y: float = -0.235, fontsize: float = 6.0,
             family: str | None = None) -> None:
    """Text under a panel, where it costs no plotting area.

    A legend, an effect-size table and a censoring caveat do not fit inside a
    square panel alongside the distributions they describe without one of them
    being shrunk past reading size or laid over a curve. Everything that is
    prose rather than data moves below the axis instead.
    """
    ax.annotate(text, xy=(0.0, y), xycoords="axes fraction", ha="left",
                va="top", fontsize=fontsize, color=P.MUTED_INK,
                family=family, linespacing=1.45, annotation_clip=False,
                zorder=7)


def read(e: dict) -> str:
    """Magnitude and verdict as one phrase, without saying "negligible" twice.

    The verdict for a gap whose sign is established but whose size is not worth
    acting on already names the magnitude, so pasting the band in front of it
    produces "negligible, nonzero, negligible".
    """
    if e["verdict"].startswith("nonzero"):
        return "nonzero but negligible"
    return f"{e['magnitude']}, {e['verdict']}"


def stats_lines(payload: dict, metric: str, note: str | None = None) -> str:
    """The pairwise effect sizes, with LOUGO@70 as the reference condition.

    Reported rather than left to the caption because the two claims the figure
    makes are not symmetric and a reader cannot get either by eye. A large gap
    to the random split is a difference claim; no gap to deployment is an
    *equivalence* claim, which needs the interval, not the p-value -- so the
    interval is what is shown, and the verdict word beside it is read off that
    interval against a fixed negligible margin, not off a significance test.

    The random-split row corresponds to the dashed all-characterized reference
    drawn in both metric rows. Without it the panel would show only that the
    benchmark matches deployment -- true of a trivially easy benchmark too.
    """
    margin = payload["negligible_margin"]
    lines = ["Cliff's δ vs LOUGO@70, 95% CI  (+ = LOUGO@70 harder)"]
    for other, label in (("deploy", "vs deployment"),
                         ("random", "vs random split*")):
        e = effect(payload, metric, other)
        lines.append(f" {label:<17}{e['delta']:+.2f} "
                     f"[{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]  {read(e)}")
    if note:
        lines.append(f" {note}")
    lines.append(" * nothing removed, the ungrouped-split condition; dashed in "
                 "both rows")
    lines.append(f" equivalent = whole CI inside ±{margin:g}; intervals are "
                 f"{payload['bootstrap']:,} resamples")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    payload = load_stats(args)
    cos, pid = payload["cosine"], payload["identity"]
    d_test, d_deploy = cos["lougo"], cos["deploy"]
    p_test, p_deploy = pid["lougo"], pid["deploy"]
    info = payload["cosine_info"]
    idinfo = payload["identity_info"]
    pinfo = {"n_test": idinfo["n_total"]["lougo"],
             "n_deploy": idinfo["n_total"]["deploy"],
             "n_test_miss": idinfo["n_missing"]["lougo"],
             "n_deploy_miss": idinfo["n_missing"]["deploy"],
             "coverage": idinfo["coverage"]}
    comp = payload["og_composition"]
    c_test, c_deploy = P.plasma_middle_colors(3)[0], P.plasma_middle_colors(3)[2]
    colours = (c_test, c_deploy)
    P.apply_print_rcparams()

    # Both distance axes and both cumulative axes run 0-1, so square boxes make
    # the two rows directly superimposable by eye. A wide box would exaggerate
    # horizontal separation between the populations, which is the comparison
    # the figure turns on and the one it should not flatter.
    fig = plt.figure(figsize=(9.2, 8.8))
    gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=1.02)
    ax, bx = (fig.add_subplot(gs[0, i]) for i in range(2))
    cx, dx = (fig.add_subplot(gs[1, i]) for i in range(2))

    # -- row 1: embedding cosine, the quantity kNN ranks on -----------------
    cos_total = {k: len(v) for k, v in cos.items()}
    cos_series = build_series(
        cos, cos_total, colours, include_all_characterized=True
    )
    # Fixed full distance scale in both rows. Matching 0--1 prevents either
    # metric's observed maximum from visually stretching its distribution.
    cos_bins = draw_histogram(
        ax, cos_series, 1.0, probability_upper=0.32,
        regimes=payload["deployment_regime"]["cosine"],
    )
    draw_ecdf(bx, cos_series, d_test, d_deploy, colours,
              info["n_char"], info["n_unchar"])
    footnote(ax, stats_lines(payload, "cosine"), fontsize=5.7,
             family="monospace")
    footnote(bx, CONDITION_KEY, fontsize=6.0)
    ax.set_title("Retrieval difficulty — embedding cosine", fontsize=10)
    bx.set_title("Fraction of the uncharacterized family\n"
                 "inside the tested range", fontsize=10)
    for a in (ax, bx):
        a.set_xlabel("cosine distance to nearest characterized enzyme",
                     fontsize=8.5)
        a.set_xlim(0, cos_bins[-1])

    # -- row 2: sequence identity, the quantity the split was built on ------
    n_pt, n_pd = pinfo["n_test"], pinfo["n_deploy"]
    pid_series = build_series(
        pid, idinfo["n_total"], colours, include_all_characterized=True
    )
    # Match the upper-left histogram exactly: same full distance scale, grid,
    # probability normalization and fixed bin grid. The adjacent ECDF is the
    # bin-independent check; neither panel assigns biological meaning to modes.
    pid_upper = 1.0
    draw_histogram(
        cx, pid_series, pid_upper, probability_upper=0.24,
        legend_loc="upper left",
        regimes=payload["deployment_regime"]["identity"],
    )
    draw_ecdf(dx, pid_series, p_test, p_deploy, colours, n_pt, n_pd,
              offsets={50: (-10, -16, "right", "top"),
                       75: (-10, 12, "right", "bottom"),
                       90: (12, -2, "left", "top")})
    # The identity row's deployment comparison is the one censoring can move, so
    # the box carries the worst-case reading as well: 24% of the family has no
    # measurable identity, and an unalignable neighbour is further away than any
    # plotted one, never nearer.
    worst = effect(payload, "identity_worst_case", "deploy")
    footnote(cx, stats_lines(
        payload, "identity",
        note=(f"vs deployment, with unalignable imputed to 1.0:\n"
              f"   {worst['delta']:+.2f} "
              f"[{worst['ci'][0]:+.2f}, {worst['ci'][1]:+.2f}]  {read(worst)}")),
        fontsize=5.7, family="monospace")
    cx.set_title("Retrieval difficulty — sequence identity\n"
                 "(fixed-bin histogram; no mode claim)", fontsize=10)
    dx.set_title("Fraction of the uncharacterized family\n"
                 "inside the tested range", fontsize=10, pad=8)
    for a in (cx, dx):
        a.set_xlabel("1 − identity to nearest characterized enzyme", fontsize=8.5)
        a.set_xlim(0, pid_upper)

    # The construction bound, drawn as a rule and not as a shaded region. The
    # bound constrains the benchmark series only: union groups merge anything
    # joined by a >=70% edge, so no characterized enzyme can have an
    # out-of-group neighbour left of this line. Deployment sequences may and do
    # sit there -- that is the easy end of the family, not a violation -- so
    # shading the strip would brand a legitimate and populated region as
    # forbidden.
    for a, ymax in ((cx, 1.0), (dx, 0.82)):
        a.axvline(0.30, color=c_test, lw=1.0, ls=(0, (1, 2)), ymax=ymax,
                  zorder=1)
    # The rule is drawn in the panel and explained under it. With four
    # distributions on this axis there is no interior region wide enough for the
    # explanation that does not sit on top of a curve, and the region it used to
    # occupy is now the random split's -- which is the point the rule makes
    # anyway: an ungrouped split puts most of its mass exactly where the
    # benchmark is forbidden to go.
    footnote(cx, "dotted rule at 0.30 is the union-group bound: no "
                 "out-of-group pair above 70% ID exists, so the\nbenchmark "
                 "curve stops there. Deployment sequences do sit left of it — "
                 "that is the easy\nend of the family, not a violation, and it "
                 "is resolved by deployment regime in the orange/grey bins.",
             y=-0.60, fontsize=6.0)

    # Familiar units on the mirrored axis: the row is plotted as a distance so
    # that it reads like the row above it, but nobody thinks in 1 - identity.
    for a in (cx, dx):
        secondary = a.secondary_xaxis(
            "top", functions=(lambda x: (1.0 - x) * 100.0,
                              lambda p: 1.0 - p / 100.0))
        secondary.set_xlabel("% identity to nearest characterized enzyme",
                             fontsize=8.5, labelpad=4)
        secondary.tick_params(labelsize=7.5)
    for a, pad in ((cx, 34), (dx, 34)):
        a.set_title(a.get_title(), fontsize=10, pad=pad)

    for a in (ax, bx, cx, dx):
        a.grid(True, color="#ECECEC", lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(labelsize=7.5)
        a.set_box_aspect(1)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    # The identity row's headline is the coverage caveat, not the median gap:
    # the medians agree with the cosine row, but 24% of the family has no
    # measurable identity at all and a reader must meet that number early. The
    # gap on the axis is marked where it happens; the explanation goes under the
    # panel, because the interior that used to hold it is now four ECDFs deep.
    ceiling = 1 - pinfo["n_deploy_miss"] / n_pd
    dx.annotate("", xy=(pid_upper * 0.995, ceiling),
                xytext=(pid_upper * 0.995, 1.0),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=P.FAINT_INK),
                zorder=6)
    footnote(
        dx,
        f"deployment ECDF tops out at {ceiling:.3f}, not 1.0: "
        f"{pinfo['n_deploy_miss']:,} sequences "
        f"({pinfo['n_deploy_miss'] / n_pd * 100:.0f}%) clear no "
        f"alignment\nto any characterized enzyme at "
        f"{pinfo['coverage']:.0%} coverage — mostly fragmentary gene models "
        f"(median\n231 aa vs 449 for the rest, 442 characterized). Curves are "
        f"normalised by the full\npopulation, so each one ends short of 1.0 by "
        f"its own unalignable fraction.",
        fontsize=6.0)

    delta = np.median(d_deploy) - np.median(d_test)
    pdelta = np.median(p_deploy) - np.median(p_test)
    # Both halves of the claim in the headline, in the order a sceptical reader
    # needs them: first that the benchmark is not easier than deployment, then
    # that it is not easy in absolute terms. Either alone is a weaker statement
    # than the pair. The identity medians are conditional on an identity
    # existing, and the headline says so; reporting them flat would let a reader
    # carry them over the 24% for which no identity is defined, which is the one
    # misreading this row exists to prevent.
    d_random = effect(payload, "cosine", "random")
    p_random = effect(payload, "identity", "random")
    fig.suptitle(
        f"LOUGO@70 tests at deployment difficulty, and a random split does "
        f"not\n"
        f"Deployment is "
        f"{'no harder than' if delta <= 0 and pdelta <= 0 else 'harder than'} "
        f"the benchmark on either metric — cosine median "
        f"{np.median(d_deploy):.3f} vs {np.median(d_test):.3f} ({delta:+.3f}); "
        f"\n"
        f"1 − identity {np.median(p_deploy):.3f} vs {np.median(p_test):.3f} "
        f"({pdelta:+.3f}), over the {n_pd - pinfo['n_deploy_miss']:,} of "
        f"{n_pd:,} with a measurable identity.\n"
        f"An ungrouped split would leave a neighbour at "
        f"{(1 - np.median(pid['random']))*100:.0f}% identity against "
        f"{(1 - np.median(p_test))*100:.1f}% here\n(Cliff's δ "
        f"{d_random['delta']:+.2f} cosine, {p_random['delta']:+.2f} identity, "
        f"both large), so it is not flattered by an easier test population nor "
        f"inflated by near-twins.\n"
        f"{comp['shares_og']['total'] / comp['n_unchar']:.0%} of the "
        f"uncharacterized family shares an orthogroup with a characterized "
        f"enzyme — a neighbour the folds withhold —\nso the benchmark is the "
        f"harder task for them and the matched one for the rest. "
        f"ESMC-600M layer {info['layer']} cosine (top); pinned MMseqs2 "
        f"identity, {pinfo['coverage']:.0%} bidirectional coverage (bottom).",
        fontsize=9.2, y=1.075)
    # No tight_layout: the panels are square by box aspect, so the spacing that
    # matters is between the boxes and tight_layout reasons about the cells,
    # which here are wider than what they hold. wspace/hspace are set on the
    # gridspec instead.

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".svg")):
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight",
                    format=path.suffix.lstrip("."))
        print(f"wrote {path}")
    plt.close(fig)

    for name, metric, values, t, d, n_d in (
            ("cosine", "cosine", cos, d_test, d_deploy, info["n_unchar"]),
            ("1-identity", "identity", pid, p_test, p_deploy, n_pd)):
        print(f"\n[{name}]")
        for cond in ("random", "loogo", "lougo", "deploy"):
            v = values[cond]
            print(f"median {cond:<7} {np.median(v):.4f}   "
                  f"IQR {np.percentile(v,25):.4f}-{np.percentile(v,75):.4f}"
                  f"   n={len(v):,}")
        for other in ("random", "loogo", "deploy"):
            e = effect(payload, metric, other)
            print(f"  lougo vs {other:<7} delta {e['delta']:+.3f} "
                  f"[{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]  {read(e)}  "
                  f"KS p(Holm) {e['ks_p']:.2e}")
        for q in (50, 75, 90, 95):
            th = np.percentile(t, q)
            print(f"  within benchmark p{q} ({th:.4f}): "
                  f"{(d<=th).sum()/n_d*100:5.1f}% of the full set")
    print(f"\nunalignable at {pinfo['coverage']:.0%} coverage: "
          f"deployment {pinfo['n_deploy_miss']:,}/{n_pd:,}, "
          f"benchmark {pinfo['n_test_miss']}/{n_pt}")
    print(f"max out-of-group identity: {1 - p_test.min():.4f} "
          f"(bound is 0.70 by construction)")


if __name__ == "__main__":
    main()
