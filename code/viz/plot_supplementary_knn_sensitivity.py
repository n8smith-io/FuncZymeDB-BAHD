#!/usr/bin/env python3
"""Render the persisted ESMC-600M kNN neighbourhood-size screen as a supplementary manuscript figure.

python code/viz/plot_supplementary_knn_sensitivity.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import manuscript_style as MS
import palette as P
import plot_knn_depth_k as screen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/ml"))
from knn_grid_scan import BENCHMARK_GRID, BENCHMARK_LAYER
from summary_figure_stats import REFERENCE, RES

DISPLAY_LEVELS = ("donor", "superclass")
LAYER = BENCHMARK_LAYER
DISPLAY_METRICS = (("euclidean", "Euclidean distance"), ("cosine", "Cosine distance"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/manuscript_figures/supplementary_figure4.pdf")
    args = parser.parse_args()
    MS.configure()
    frames, sources, responses = {}, [], []
    path = BENCHMARK_GRID
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    if (manifest["reference"] != REFERENCE
            or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["values_sha256"]):
        raise ValueError("Run code/ml/knn_grid_scan.py --benchmark for the current sensitivity results")
    for task in ("acceptor", "donor"):
        reference = RES / REFERENCE / f"predictions_{task}.npz"
        if hashlib.sha256(reference.read_bytes()).hexdigest() != manifest["source_sha256"][str(reference.relative_to(ROOT))]:
            raise ValueError(f"Benchmark predictions changed: {reference}")
    grid = pd.read_csv(path, sep="\t")
    sources.extend((path, manifest_path))
    for key, _ in DISPLAY_METRICS:
        df = grid[(grid.model == "esmc_600m") & (grid.metric == key)
                  & (grid.scaling == "standard") & grid.k.isin(screen.KS)
                  & grid.level.isin(DISPLAY_LEVELS) & (grid.layer == LAYER)].copy()
        expected = {(layer, k, level) for layer in [LAYER]
                    for k in screen.KS for level in DISPLAY_LEVELS}
        actual = list(zip(df.layer, df.k, df.level))
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"Incomplete or duplicated sensitivity grid: {path}")
        if not np.isfinite(df.macro_aupr).all() or not df.macro_aupr.between(0, 1).all():
            raise ValueError(f"Invalid AP values: {path}")
        frames[key] = df
        for level in DISPLAY_LEVELS:
            resp = df[df.level == level].set_index("k").macro_aupr.reindex(screen.KS)
            for k, value in resp.items():
                responses.append(dict(model="esmc_600m", layer=LAYER, metric=key, level=level, k=int(k),
                                      macro_aupr=float(value), percent_of_best=float(value / resp.max() * 100)))
    fig = plt.figure(figsize=MS.PAGE)
    level_colors = dict(zip(screen.RESPONSE_LEVELS, P.plasma_middle_colors(4)))
    for col, (key, title) in enumerate(DISPLAY_METRICS):
        x = .10 + .45 * col
        bx = fig.add_axes([x, .33, .33, .57])
        for level in DISPLAY_LEVELS:
            resp = frames[key][frames[key].level == level].set_index("k").macro_aupr.reindex(screen.KS)
            name, style, _ = screen.LEVEL_STYLE[level]
            bx.plot(range(len(screen.KS)), resp / resp.max() * 100,
                    color=level_colors[level], ls=style, lw=1.3, marker="o", ms=2.5, label=name)
        bx.axhline(100, color=P.RULE, lw=.7, zorder=0)
        bx.axvline(screen.KS.index(5), color=P.UNCLASSIFIED_GREY, ls="--", lw=.8, zorder=0)
        bx.set_xticks(range(len(screen.KS)), [str(k) for k in screen.KS], rotation=45)
        bx.set_xlim(-.4, len(screen.KS) - .6)
        bx.set_ylim(0, 105)
        bx.set_xlabel("k (evenly spaced sampled values)")
        bx.set_ylabel("% of endpoint's best macro AP" if col == 0 else "")
        fig.text(x - .065, .92, "AB"[col], fontweight="bold", fontstyle="italic", gid=f"panel-{col}")
        bx.spines[["top", "right"]].set_visible(False)
        bx.grid(axis="y", color=".90", lw=.5)
        bx.set_axisbelow(True)
    handles = [Line2D([], [], color=level_colors[level], ls=screen.LEVEL_STYLE[level][1],
                      label=screen.LEVEL_STYLE[level][0], lw=1.3) for level in DISPLAY_LEVELS]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.51, .25), ncol=2, frameon=False)
    body = (
        "(A) Euclidean and (B) cosine distance for distance-weighted nearest-neighbor prediction. "
        "Each curve gives donor-type or acceptor-superclass macro average precision (AP) "
        "as a percentage of its maximum across neighborhood sizes. All comparisons used layer 35 embeddings "
        "and the same leave-one-union-group-out folds at 70% identity, with standardization fitted on each training fold. "
        "Sampled neighborhood sizes are equally spaced. The dashed line marks the five neighbors used in the baseline."
    )
    caption = MS.caption(fig, "S4", "Sensitivity of ESMC-600M kNN to neighborhood size",
                         body, top=1.65)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames.values(), ignore_index=True).to_csv(out.with_suffix(".source.tsv"), sep="\t", index=False)
    pd.DataFrame(responses).to_csv(out.with_suffix(".responses.tsv"), sep="\t", index=False)
    MS.save(fig, out, {"analysis": "exploratory kNN sensitivity screen", "k_values": screen.KS,
                      "display_levels": list(DISPLAY_LEVELS),
                      "layer": LAYER, "selection_eligible": False,
                      "screen_reference_run": str((RES / REFERENCE).relative_to(ROOT)),
                      "fold_hash": manifest["fold_hash"],
                      "model": "esmc_600m", "metrics": [m for m, _ in DISPLAY_METRICS],
                      "scaling": "standard"}, caption,
            sources=sources + [Path(__file__), ROOT / "code/viz/plot_knn_depth_k.py",
                               ROOT / "code/viz/manuscript_style.py", ROOT / "code/viz/palette.py",
                               ROOT / "code/ml/knn_grid_scan.py"])


if __name__ == "__main__":
    main()
