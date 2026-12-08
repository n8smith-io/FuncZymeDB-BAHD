#!/usr/bin/env python3
"""Render manuscript Figure 6 from the fixed evaluation artifacts.

Compare donor and acceptor AP under LOUGO@70 and LOOCV, summarize the depth
sensitivity analysis, and draw the LOOCV superclass heatmap. Display the
persisted estimates and intervals rather than fitting classifiers.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

import manuscript_style as MS
import palette as P
from plot_loocv_heatmap import add_heatmap
from plot_main_figure5 import EVAL, ROOT, PURPLE, YELLOW, axes, letter, place_print_panels
from figure5_endpoint_stats import METHOD_KEYS, METHOD_LABELS, REGIMES
from manuscript_bootstrap import N_BOOT
from summary_figure_stats import REFERENCE, RES, SEQUENCE_NN_CAPTION

DEPTH_DIR = EVAL / "late_layer_bootstrap_current"
DEPTH_VALUES = DEPTH_DIR / "depth_profile.tsv"
DEPTH_MANIFEST = DEPTH_DIR / "manifest.json"


def endpoint(fig, level, metric, report, regime, rect, panel, *, show_labels):
    """Compare LR with four baselines in two CV regimes."""
    methods = METHOD_KEYS
    ax = axes(fig, *rect)
    display = dict(zip(methods, METHOD_LABELS))
    rows = [dict(r, method=display[r["model"]]) for r in report["point_estimates"]
            if r["endpoint"] == level and r["metric"] == metric and r["evaluation"] == regime]
    rows.sort(key=lambda row: methods.index(row["model"]))
    if [r["model"] for r in rows] != list(methods) or any(r["metric"] != metric for r in rows):
        raise ValueError(f"Incomplete {level} results for {regime}")
    ax.set_ylim(4.5, -.5)
    for y, row in enumerate(rows):
        method = row["model"]
        color = PURPLE if method == "lr" else YELLOW
        low, point, high = [row[k] for k in ("lower", "point", "upper")]
        if not (0 <= low <= point <= high <= 1):
            raise ValueError(f"Invalid interval: {row}")
        MS.draw_interval(ax, low, point, high, y, color, f"{level}-{method}-{panel}")
    ax.set_yticks(range(len(methods)), [name.replace("ESMC-600M ", "ESMC-600M\n") for name in METHOD_LABELS])
    ax.tick_params(axis="y", labelleft=show_labels, length=0, pad=5)
    guarded = regime == REGIMES[0]
    xmax = max(.4 if guarded else .8, min(1., np.ceil(max(r["upper"] for r in rows) * 10) / 10))
    ax.set_xlim((.5, 1.) if level == "donor" else (0, xmax))
    ax.set_xticks([.5, .6, .7, .8, .9, 1.] if level == "donor" else np.arange(0, xmax + .001, .1 if guarded else .2))
    if level == "donor":
        ax.set_xlabel("Donor-type macro AP")
    else:
        ax.set_xlabel(f"Acceptor-superclass {metric.removesuffix('_aupr')} AP")
    ax.axvline(report["endpoints"][level]["prevalence"], color="black", lw=.9, ls=(0, (3, 2)))
    MS.style_axes(ax, "x")
    comparisons = [dict(r, method_a=display[r["model_a"]], method_b=display[r["model_b"]])
                   for r in report["contrasts"]
                   if (r["endpoint"], r["metric"], r["evaluation"]) == (level, metric, regime)]
    if any(row["n_boot"] != N_BOOT for row in rows + comparisons):
        raise ValueError(f"{level} results must use the shared {N_BOOT:,} draws")
    comparisons.sort(key=lambda r: methods.index(r["model_b"]))
    transform = ax.get_yaxis_transform()
    for comparison in comparisons:
        for model_key, point_key in (("model_a", "point_a"), ("model_b", "point_b")):
            row = next(r for r in rows if r["model"] == comparison[model_key]
                       and r["evaluation"] == comparison["evaluation"])
            if not np.isclose(row["point"], comparison[point_key], rtol=0, atol=1e-12):
                raise ValueError("Paired contrast differs from plotted estimand")
    visible = [(index, row) for index, row in enumerate(comparisons) if row["ci_excludes_zero"]]
    for lane, (index, comparison) in enumerate(visible):
        y0, y1 = sorted(methods.index(comparison[k]) for k in ("model_a", "model_b"))
        # Keep shorter brackets farther right so each interval label can sit
        # beside its baseline cap without crossing another bracket.
        bx = 1.035 + (len(visible) - 1 - lane) * .038
        ax.plot([bx-.018, bx, bx, bx-.018], [y0, y0, y1, y1], color=P.INK,
                lw=.65, transform=transform, clip_on=False, zorder=5, gid=f"{panel}-paired-{index}")
        ax.annotate(MS.paired_ci_label(comparison["lower"], comparison["upper"]),
                    xy=(bx, y1), xycoords=transform, xytext=(4, 2),
                    textcoords="offset points", va="center", ha="left",
                    rotation=45, rotation_mode="anchor",
                    annotation_clip=False, gid=f"{panel}-paired-{index}-label")
    return dict(endpoint=level, metric=metric, evaluation=regime, values=rows, paired=comparisons,
                bootstrap_provenance=report["endpoints"][level]["bootstrap_provenance"],
                x_limits=list(ax.get_xlim()))


def depth_profile(fig, report):
    manifest = json.loads(DEPTH_MANIFEST.read_text())
    if (ROOT / manifest["reference_run"] != RES / REFERENCE
            or hashlib.sha256(DEPTH_VALUES.read_bytes()).hexdigest() != manifest["depth_profile_sha256"]
            or manifest["bootstrap_provenance"] != report["endpoints"]["superclass"]["bootstrap_provenance"]
            or manifest["n_boot"] != N_BOOT):
        raise ValueError("Run code/ml/late_layer_bootstrap.py for the current benchmark and draw matrix")
    df = pd.read_csv(DEPTH_VALUES, sep="\t")
    ax = axes(fig, 6.32, .78, 1.77, 1.99)
    layers = np.arange(36)
    plotted = []
    trends = {}
    for level, label, color in (("donor", "Donor type", YELLOW),
                                 ("superclass", "Acceptor superclass", PURPLE)):
        sub = df[df.endpoint == level].sort_values("layer")
        if (not np.array_equal(sub.layer, layers) or not sub.C.eq(0.1).all()
                or not np.isfinite(sub.macro_aupr).all()):
            raise ValueError(f"Incomplete 600M {level} sweep")
        row, = [r for r in report["point_estimates"]
                if (r["endpoint"], r["metric"], r["model"], r["evaluation"])
                == (level, "macro_aupr", "lr", REGIMES[0])]
        if not np.allclose(sub.iloc[-1][["macro_aupr", "lower", "upper"]].to_numpy(dtype=float),
                           [row["point"], row["lower"], row["upper"]], rtol=0, atol=1e-12):
            raise ValueError(f"Layer-35 {level} results differ from the comparison")
        ax.fill_between(sub.layer, sub.lower, sub.upper,
                        color=color, alpha=0.18, lw=0)
        fit = theilslopes(sub.macro_aupr, layers)
        # Layers share the network and evaluation folds; summarize depth descriptively.
        rho = spearmanr(layers, sub.macro_aupr).statistic
        trends[level] = dict(slope=fit.slope, intercept=fit.intercept,
                             spearman_rho=rho)
        ax.plot(layers, sub.macro_aupr, color=color, lw=1.5,
                label=f"{label}\nρ = {rho:.2f}")
        ax.plot(layers, fit.intercept + fit.slope * layers, color=P.INK, lw=.9,
                ls=(0, (3, 2)), gid=f"theil-sen-{level}")
        peak = sub.loc[sub.macro_aupr.idxmax()]
        layer, aupr = int(peak.layer), peak.macro_aupr
        ax.plot(layer, aupr, "D", ms=5.5, mfc=color, mec="white", mew=.65,
                clip_on=False, zorder=5, gid=f"layer-peak-{level}")
        above = level == "donor"
        ax.annotate(f"Layer {layer}", (layer, aupr), xytext=(-6, 3 if above else -6),
                    textcoords="offset points", ha="right", va="bottom" if above else "top",
                    zorder=6, gid=f"layer-peak-label-{level}")
        plotted.extend(sub.to_dict(orient="records"))
    ax.set(xlim=(layers[0], layers[-1]), ylim=(0, 1.02),
           xlabel="ESMC-600M layer", ylabel="Macro AP")
    ax.set_xticks([0, 8, 17, 26, 35])
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    MS.style_axes(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(-.02, 0.52),
              handlelength=1.6, labelspacing=0.5)
    return plotted, trends


def write_panel_tables(output, panels):
    for key, suffix in (("values", "_endpoint_values.tsv"), ("paired", "_paired_differences.tsv")):
        rows = [row for panel in panels.values() for row in panel[key]]
        pd.DataFrame(rows).to_csv(output.with_name(output.stem + suffix), sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--endpoint-stats", type=Path,
                        default=EVAL / "figure5_current_endpoints/statistics.json")
    parser.add_argument("--output", type=Path, default=MS.OUT / "figure6.pdf")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    MS.configure(args.font_dir)
    report = json.loads(args.endpoint_stats.read_text())
    fig = plt.figure(figsize=MS.PAGE)
    # The donor column leaves extra room on both sides for method names and paired intervals.
    columns = (("donor", "macro_aupr", 1.50, .32),
               ("superclass", "macro_aupr", 4.08, 4.05),
               ("superclass", "micro_aupr", 5.91, 5.88))
    panels = {}
    for letters, regime, bottom in (("ABC", REGIMES[0], 6.70), ("DEF", REGIMES[1], 3.97)):
        for panel, (level, metric, x, label_x) in zip(letters, columns, strict=True):
            letter(fig, panel, label_x, bottom + 2.02)
            panels[panel] = endpoint(fig, level, metric, report, regime, (x, bottom, 1.43, 1.65),
                                     panel, show_labels=level == "donor")

    letter(fig, "G", .32, 3.26)
    heatmap, heatmap_sources = add_heatmap(fig, args.output, report, (2.17, .40, 2.70, 2.65), 4.97,
                                          guarded=False, compact=True)
    letter(fig, "H", 5.78, 3.26)
    depth, trends = depth_profile(fig, report)
    # Center the compact block on Letter and keep the caption directly below G–H.
    print_offset = 2.36
    place_print_panels(fig, offset=print_offset)

    sequence_note = (SEQUENCE_NN_CAPTION + " "
                     if report.get("sequence_nn_pid_params", {}).get("coverage") == 0 else "")
    caption = MS.caption(fig, 6, "BAHD function prediction under two cross-validation schemes", (
        "(A–C) Performance on 337 enzymes under leave-one-union-group-out evaluation (LOUGO@70). "
        "(D–F) Performance on the same enzymes under leave-one-enzyme-out cross-validation (LOOCV). From left to right, "
        "panels show donor-type macro, acceptor-superclass macro and acceptor-superclass micro average "
        "precision (AP). In A–F, logistic regression (LR), cosine kNN and Euclidean kNN use ESMC-600M "
        "layer 35 embeddings. Both kNN methods use five neighbors (k=5). "
        "Yellow marks nearest-neighbor baselines, including MMseqs2 NN and Foldseek NN. "
        f"{sequence_note}Dashed vertical lines mark prevalence. Bands in A–F and H give marginal 95% intervals "
        f"from {N_BOOT:,} resamples of {report['endpoints']['donor']['n_groups']} union groups. "
        "Brackets give unadjusted paired 95% intervals for LR minus baseline AP when they exclude zero. "
        "(G) Mean held-out layer-35 LR score under LOOCV for each column superclass among enzymes "
        "annotated with the row superclass. Bold indices link rows and columns. Circles mark row maxima "
        "and are filled on the diagonal. "
        "(H) LOUGO@70 macro AP across ESMC-600M layers 0–35 (C = 0.1). Dashed Theil–Sen fits rise by "
        f"{trends['donor']['slope']:.4f} AP per layer for donor type and {trends['superclass']['slope']:.4f} "
        "for acceptor superclass. Spearman’s ρ describes the rank correlation between layer depth and macro AP. "
        "All layers share the same held-out enzymes."),
        top=print_offset + .03)
    sources = [args.endpoint_stats, DEPTH_VALUES, DEPTH_MANIFEST, *heatmap_sources, Path(__file__),
               Path(__file__).with_name("plot_main_figure5.py"), Path(__file__).with_name("plot_loocv_heatmap.py"),
               Path(MS.__file__), *(ROOT / path for path in report["source_sha256"])]
    MS.save(fig, args.output, {**panels, "G": heatmap, "H": depth, "H_trends": trends},
            caption, sources=sources, dpi=args.dpi)
    write_panel_tables(args.output, panels)


if __name__ == "__main__":
    main()
