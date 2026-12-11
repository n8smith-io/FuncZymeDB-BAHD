#!/usr/bin/env python3
"""Compose Figure 7: Platt calibration, predictions, and six assays.

conda run -n fz python code/viz/plot_main_figure7.py

The standalone assay-violin entry point can also build this layout. No models
are fitted; the tracked panel manifest and source artwork identify the panels.
Poppler and librsvg preserve the supplied chromatograms as vector artwork,
including the raster spectrum insets already embedded in the source PDF.
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde

import manuscript_style as MS
from plot_assay_prediction_violins import ROOT, load_data, parse_args, sha256
from plot_main_figure5 import SCORE_TICK_LABELS, SCORE_TICKS, SIGMOID_SCORE_LABEL, calibration

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)
ASSAY_PDF = ROOT / "results/assay/Fig_EnzyAssay.pdf"
ASSAY_STYLE_REFERENCE = ROOT / "data/viz/assays/figure4_assays.pdf"
GLYCINE_CLASSIFICATION = ROOT / "results/assay/glycine_npclassifier.json"
FIGURE = ROOT / "results/manuscript_figures/figure7"
CHROMATOGRAM_STYLE = {
    "reference": str(ASSAY_STYLE_REFERENCE.relative_to(ROOT)),
    "enzyme_color": "#cb4777", "ev_color": "#00aeef", "guide_color": "#bdbdbd",
    "font_family": "Arial", "label_size_source_pt": MS.FONT_SIZE / (2.30 * 72 / 296),
    "external_label_size_pt": MS.FONT_SIZE,
    # Figure 4's 1 pt axes and 2 pt traces on a 200 pt wide panel.
    "axis_width_source_pt": 296 / 200, "trace_width_source_pt": 2 * 296 / 200,
    "guide_dash_source_pt": [1.951 * 296 / 200, .975 * 296 / 200],
    "titles": "Reaction only; gene IDs and quantifier m/z retained in companion table",
}
SUPPORT_TICKS = [0, 50, 100, 150, 188]
PRODUCTION = ROOT / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
SUPPORT_REFERENCE = PRODUCTION / "matched_platt_acceptor.json"
ASSAY_GRID = {"rows": 2, "columns": 3, "left": .52, "top": 4.50,
              "column_step": 2.72, "row_step": 1.55, "width": 2.30, "height": 1.50}
# Source artwork x origins, y baselines, and intensity units in D–I order.
ASSAY_AXES = [(64.22, 232.17, 7), (62.49, 429.00, 6), (63.63, 626.98, 7),
              (353.07, 232.27, 7), (353.20, 428.91, 6), (352.53, 627.48, 7)]
# Positions are inches from the lower-left corner of the letter-size canvas.
CALIBRATION_RECT = (.85, 8.25, 2.55, 2.55)
DONOR_RECT = (5.05, 8.25, 1.80, 2.55)
ACCEPTOR_RECT = (.80, 6.15, 7.35, 1.65)
MARKER_LEGEND_RECT = (6.96, 8.975, 1.42, 1.10)
MARKER_LEGEND_FONT_SIZE = 7
ACCEPTOR_LEFT_PADDING = .60
TRIANGLE_AREA, CIRCLE_AREA, NUMBER_SIZE = 144, 77, 6.5
TRIANGLE_TEXT_OFFSET, CIRCLE_TEXT_OFFSET = -2.1, -.5
MARKER_CLEARANCE = 0.0  # pt, between the reduced collision silhouettes
MARKER_PACKING_SCALE = .88  # permit modest edge overlap of displayed markers

# Crops in source-page points, top-left origin; preserve every trace and inset.
# Read across rows in enzyme-number order; source crops retain the PDF artwork.
ASSAY_MANIFEST_PATH = ROOT / "data/viz/assays/figure7_panel_manifest.json"
ASSAY_MANIFEST = json.loads(ASSAY_MANIFEST_PATH.read_text())
ASSAYS = ASSAY_MANIFEST["ASSAYS"]
ASSAY_QUANTIFIERS = ASSAY_MANIFEST["ASSAY_QUANTIFIERS"]
FOLLOW_UP_ASSAYS = ASSAY_MANIFEST["FOLLOW_UP_ASSAYS"]
POINT_NOTES = ASSAY_MANIFEST["POINT_NOTES"]


def production_calibration_data():
    """Load the exact deployment maps and their matched L33 OOF domains."""
    from calibration import probability_to_logit

    records, sources = [], []
    for task in ("acceptor", "donor"):
        source = PRODUCTION / f"matched_platt_{task}.json"
        payload = json.loads(source.read_text())
        if payload["score_input"] != "decision_function":
            raise ValueError(f"Unexpected calibration input in {source}")
        predictions = ROOT / payload["source_fixed_oof_run"] / f"predictions_{task}.npz"
        sources.extend([source, predictions])
        with np.load(predictions, allow_pickle=True) as archive:
            names = archive["node_names"].astype(str)
            scores = probability_to_logit(archive["y_score"])
            truth = archive["y_true"]
        for j, node in enumerate(names):
            calibrator = payload["calibrators"][node]
            if int(truth[:, j].sum()) != calibrator["n_positives"]:
                raise ValueError(f"Training support mismatch: {node}")
            records.append(dict(task=task, level=node.split("::", 1)[0], node=node,
                platt_slope=calibrator["coef"], platt_intercept=calibrator["intercept"],
                fitted=int(calibrator["fitted"]),
                positive_slope_rankable=int(calibrator["fitted"] and calibrator["coef"] > 0),
                n_positives=calibrator["n_positives"],
                raw_score_min=float(scores[:, j].min()), raw_score_max=float(scores[:, j].max())))
    return pd.DataFrame(records), sources


def archive(path, id_key):
    with np.load(path, allow_pickle=True) as a:
        ids = a[id_key].astype(str)
        names = a["node_names"].astype(str)
        scores = a["calibrated_probability" if id_key == "reference_ids" else "y_true"]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise ValueError(f"Duplicate IDs or nodes in {path}")
    if scores.shape != (len(ids), len(names)) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score matrix in {path}")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Scores outside [0, 1] in {path}")
    return ids, names, scores


def prepare(args, data):
    ids, train_ids, matrix, stats, panel, points, audit, background = data
    points = points.copy()
    points["previous_outcome"] = points.outcome
    points["previous_evidence"] = points.evidence
    points["evidence_source"] = "Previous curated workbook calls"
    points["assayed_outside_frozen_top3"] = False
    classification = json.loads(GLYCINE_CLASSIFICATION.read_text())
    if classification["classification"]["superclass_results"] != ["Small peptides"]:
        raise ValueError("Glycine's cached NPClassifier superclass must match panel H.")
    # Add successful assays outside the frozen top three (G4 isoflavonoids and
    # G8 glycine/Small peptides) at their actual, unmodified model scores.
    ref_ids, names, all_scores = archive(args.predictions, "reference_ids")
    for label, number, superclass, donor, acceptor, compound, crop in ASSAYS:
        match = points.enzyme_number.eq(number) & points.superclass.eq(superclass)
        if not match.any():
            candidate = panel.set_index("global_order").loc[number]
            record = {key: candidate[key] for key in ("fasta_id", "orthogroup", "candidate_panel")}
            record.update(enzyme_number=number, superclass=superclass,
                          frozen_acceptor_rank=np.nan, in_background=True,
                          platt_probability=all_scores[list(ref_ids).index(candidate.fasta_id),
                                                     list(names).index("superclass::" + superclass)],
                          review_evidence="", assayed_outside_frozen_top3=True)
            points = pd.concat([points, pd.DataFrame([record])], ignore_index=True)
            match = points.enzyme_number.eq(number) & points.superclass.eq(superclass)
        points.loc[match, "counts_as_confirmed_or_probable"] = True
        points.loc[match, "evidence_source"] = f"Fig_EnzyAssay.pdf, Figure 7{label}"
        points.loc[match, "evidence"] = f"User-supplied successful assay: {acceptor} + {compound}"
        points.loc[match, "outcome"] = "successful_assay_figure"
    g4_follow_up = points.enzyme_number.eq(4) & points.superclass.eq("Isoflavonoids")
    g8_follow_up = points.enzyme_number.eq(8) & points.superclass.eq("Small peptides")
    points["follow_up_assay"] = g4_follow_up | g8_follow_up
    points["caption_symbol"] = ""
    points.loc[g4_follow_up, "caption_symbol"] = "†"
    points.loc[g8_follow_up, "caption_symbol"] = "*"

    review = pd.read_csv(args.characterized_review, sep="\t").set_index("fasta_id")

    def novelty(row, label, column):
        if row["candidate_panel"] == "charless_og":
            return "uncharacterized_og"
        known = {item.strip() for item in str(review.loc[row["fasta_id"], column]).split("|")}
        return "recorded_in_og" if label in known else "outside_recorded_og"

    points["og_activity_status"] = [novelty(row, row["superclass"], "og_recorded_superclasses")
                                     for row in points.to_dict("records")]
    donor_path = args.predictions.with_name("predictions_donor.npz")
    donor_training = args.training.with_name("predictions_donor.npz")
    dids, dnames, dscores = archive(donor_path, "reference_ids")
    if set(dids) != set(ref_ids):
        raise ValueError("Donor and acceptor reference ID sets differ.")
    tids, tnames, truth = archive(donor_training, "enzyme_ids")
    if set(tids) != set(train_ids):
        raise ValueError("Donor and acceptor training enzyme ID sets differ.")
    donor_labels = ["aliphatic", "aromatic"]
    if set(dnames) != {"donor::" + label for label in donor_labels}:
        raise ValueError("Expected exactly the aromatic and aliphatic donor heads.")
    donor_matrix = dscores[[list(dids).index(enzyme) for enzyme in ids]][:,
                          [list(dnames).index("donor::" + label) for label in donor_labels]]
    donor_stats = pd.DataFrame({
        "superclass": donor_labels,
        "training_positive_enzymes": [int(truth[:, list(tnames).index("donor::" + label)].sum())
                                      for label in donor_labels],
        "reference_enzymes": len(ids),
    })
    # Apply the curated G6 donor correction after loading the historical calls.
    ranked_path = ROOT / "results/assay/BAHD_assay_ranked_donor_acceptor_activities.tsv"
    ranked = pd.read_csv(ranked_path, sep="\t")
    supported = set(zip(ranked.loc[ranked.has_confirmed_or_probable.eq(True), "enzyme_number"],
                        ranked.loc[ranked.has_confirmed_or_probable.eq(True), "donor_type"]))
    supported.update((assay[1], assay[3]) for assay in ASSAYS)
    for correction in ASSAY_MANIFEST["donor_support_corrections"]:
        key = (correction["enzyme_number"], correction["donor_type"])
        if correction["supported"]:
            supported.add(key)
        else:
            supported.discard(key)
    records = []
    for row in panel.to_dict("records"):
        for label in donor_labels:
            number = int(row["global_order"])
            records.append({
                "enzyme_number": number, "fasta_id": row["fasta_id"],
                "orthogroup": row["orthogroup"], "candidate_panel": row["candidate_panel"],
                "superclass": label,
                "platt_probability": dscores[list(dids).index(row["fasta_id"]),
                                              list(dnames).index("donor::" + label)],
                "counts_as_confirmed_or_probable": (number, label) in supported,
                "support_note": ("User correction: G6 has no aliphatic activity"
                                 if (number, label) == (6, "aliphatic") else ""),
                "og_activity_status": novelty(row, label, "og_recorded_donors"),
            })
    donors = pd.DataFrame(records)
    for frame in (points, donors):
        # An uncharacterized OG has an empty recorded label set, so every
        # predicted label is new to that OG, as in characterized OG expansion.
        frame["new_to_og"] = frame.og_activity_status.ne("recorded_in_og")
        frame["counts_as_confirmed_or_probable"] = frame.counts_as_confirmed_or_probable.astype(bool)
        frame["display_outcome"] = np.where(frame.counts_as_confirmed_or_probable,
                                             "Supported product", "No supported product")
    return points, donors, donor_matrix, donor_stats, [donor_path, donor_training, ranked_path,
                                                    GLYCINE_CLASSIFICATION, args.assay_evidence, ASSAY_MANIFEST_PATH]


def axes(fig, x, y, w, h):
    return fig.add_axes([x / 8.5, y / 11, w / 8.5, h / 11])


def text(fig, x, y, value, **kwargs):
    if value in "ABCDEFGHI" and len(value) == 1:
        kwargs.setdefault("gid", "panel-" + value)
    return fig.text(x / 8.5, y / 11, value, **kwargs)


def marker(ax, x, y, label, supported, novel=False, transform=None, caption_symbol=""):
    transform = ax.transData if transform is None else transform
    # Keep the complete supported marker above gray bodies, numerals, and notes.
    layer = 9 if supported else 6
    ax.scatter([x], [y], s=TRIANGLE_AREA if novel else CIRCLE_AREA, marker="^" if novel else "o",
               c="black" if supported else "#d0d0d0",
               edgecolors="white", linewidths=.35,
               zorder=layer, clip_on=False, transform=transform)
    offset = TRIANGLE_TEXT_OFFSET if novel else CIRCLE_TEXT_OFFSET
    numeral_transform = transform + ScaledTranslation(0, offset / 72, ax.figure.dpi_scale_trans)
    ax.text(x, y, str(label), ha="center", va="center", fontsize=NUMBER_SIZE,
            fontweight="bold", color="white" if supported else "#343434",
            zorder=layer + 1, clip_on=False, transform=numeral_transform,
            gid=f"embedded-marker-number-{ax.figure.axes.index(ax)}-{label}-{x:.6f}-{y:.6f}")
    if caption_symbol:
        symbol_transform = transform + ScaledTranslation(6 / 72, 6 / 72, ax.figure.dpi_scale_trans)
        ax.text(x, y, caption_symbol, transform=symbol_transform, ha="left", va="center",
                fontsize=8.5, color="black", fontweight="bold", zorder=20, clip_on=False,
                path_effects=[path_effects.withStroke(linewidth=1.5, foreground="white")],
                gid=f"follow-up-point-{label}")


def horizontal_clearances(points, screen, dpi):
    """Use slightly reduced marker silhouettes to allow modest edge overlap.

    A horizontal slice through each pair's Minkowski difference gives the
    required horizontal separation at the exact vertical score difference.
    Displayed sizes stay fixed; only collision silhouettes are reduced.
    """
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    unit_circle = np.column_stack([np.cos(theta), np.sin(theta)])
    shapes = {
        False: unit_circle * np.sqrt(CIRCLE_AREA) / 2 * MARKER_PACKING_SCALE,
        True: np.array([[0, .5], [-.5, -.5], [.5, -.5]]) * np.sqrt(TRIANGLE_AREA) * MARKER_PACKING_SCALE,
    }
    boundaries = {}
    for first in (False, True):
        for second in (False, True):
            difference = (shapes[second][:, None] - shapes[first][None, :]).reshape(-1, 2)
            hull = difference[ConvexHull(difference).vertices]
            padded = (hull[:, None] + unit_circle[None, ::6] * MARKER_CLEARANCE).reshape(-1, 2)
            boundaries[first, second] = padded[ConvexHull(padded).vertices]
    novel = points.new_to_og.to_numpy(dtype=bool)
    gaps = np.zeros((len(points), len(points)))
    for i in range(len(points)):
        for j in range(i):
            dy = (screen[i, 1] - screen[j, 1]) * 72 / dpi
            boundary = boundaries[bool(novel[i]), bool(novel[j])]
            intersections = []
            for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
                if min(a[1], b[1]) <= dy <= max(a[1], b[1]) and abs(b[1] - a[1]) > 1e-12:
                    intersections.append(a[0] + (dy - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
            if intersections:
                gaps[i, j] = gaps[j, i] = max(abs(value) for value in intersections) * dpi / 72
    return gaps


def pack_points(fig, ax, points, labels):
    """Horizontal packing in physical units; all scores remain unmodified."""
    fig.canvas.draw()
    centers = np.array([labels.index(label) for label in points.superclass])
    screen = ax.transData.transform(np.column_stack([centers, points.platt_probability]))
    preferred = screen[:, 0].copy()
    # Keep full marker sizes for frame bounds; relax only pairwise spacing.
    radii = np.where(points.new_to_og,
                     np.sqrt(TRIANGLE_AREA) / 2, np.sqrt(CIRCLE_AREA) / 2) * fig.dpi / 72
    required = horizontal_clearances(points, screen, fig.dpi)
    # Explore several left/right arrangements instead of preserving the first
    # greedy arrangement, which can force labels far from their own violin.
    spacing = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    rng = np.random.default_rng(6)
    orders = [np.argsort(-screen[:, 1], kind="stable"),
              np.argsort(screen[:, 1], kind="stable"),
              np.lexsort((screen[:, 1], centers))]
    orders.extend(rng.permutation(len(points)) for _ in range(21))
    best = None
    for limit in (.95, 1.15, 1.40):
        lower = np.maximum(ax.bbox.x0 + radii + 1, preferred - spacing * limit)
        upper_bound = np.minimum(ax.bbox.x1 - radii - 1, preferred + spacing * limit)
        for order in orders:
            trial = screen.copy()
            placed = []
            for i in order:
                candidates = [np.clip(preferred[i], lower[i], upper_bound[i]), lower[i], upper_bound[i]]
                for j in placed:
                    if required[i, j] > 0:
                        gap = required[i, j] + 1e-7
                        candidates.extend([trial[j, 0] - gap, trial[j, 0] + gap])
                for px in sorted(candidates, key=lambda value: abs(value - preferred[i])):
                    p = np.array([px, trial[i, 1]])
                    if not lower[i] <= p[0] <= upper_bound[i]:
                        continue
                    if all(abs(p[0] - trial[j, 0]) >= required[i, j] - 1e-8 for j in placed):
                        trial[i] = p
                        placed.append(i)
                        break
                else:
                    break
            if len(placed) != len(points):
                continue
            rows, gaps = [], []
            for i in range(len(points)):
                for j in range(i):
                    distance = required[i, j]
                    if distance == 0:
                        continue
                    direction = 1 if trial[i, 0] >= trial[j, 0] else -1
                    row = np.zeros(len(points))
                    row[i], row[j] = direction, -direction
                    rows.append(row)
                    gaps.append(distance)
            result = minimize(lambda xs: np.sum((xs - preferred) ** 2), trial[:, 0],
                              jac=lambda xs: 2 * (xs - preferred), method="SLSQP",
                              constraints=[LinearConstraint(np.array(rows), gaps, np.inf)],
                              bounds=Bounds(lower, upper_bound),
                              options={"ftol": 1e-8, "maxiter": 500})
            if result.success and (best is None or result.fun < best.fun):
                best = result
        if best is not None:
            break
    if best is None:
        raise ValueError("Cannot place Figure 7 markers near their violins.")
    screen[:, 0] = best.x
    distances = np.linalg.norm(screen[:, None] - screen[None, :], axis=2)
    upper = np.triu_indices(len(points), 1)
    if np.any(np.abs(screen[:, None, 0] - screen[None, :, 0])[upper] < required[upper] - 1e-5):
        raise ValueError("Figure 7 markers exceed the permitted overlap")
    plotted = ax.transData.inverted().transform(screen)
    np.testing.assert_allclose(plotted[:, 1], points.platt_probability, atol=1e-12)
    points["plot_x"] = plotted[:, 0]
    points["horizontal_offset"] = points.plot_x - centers
    return float(distances[np.triu_indices(len(points), 1)].min() * 72 / fig.dpi)


def violins(ax, matrix, stats, norm, *, half_width=.40, left_padding=.65):
    for j, values in enumerate(matrix.T):
        grid = np.linspace(values.min(), values.max(), 350)
        kde = gaussian_kde(values, bw_method="scott")
        density = kde(grid) + kde(-grid) + kde(2 - grid)
        width = half_width * density / density.max()
        ax.fill_betweenx(grid, j - width, j + width,
                         color=plt.get_cmap("plasma")(norm(stats.training_positive_enzymes.iloc[j])),
                         edgecolor="black", linewidth=.65, zorder=2)
    ax.set(xlim=(-left_padding, len(stats) - .35), ylim=(0, 1))
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.grid(axis="y", color="#e9e9e9", lw=.4, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=2, width=.6)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(.65)


def display_superclass(label):
    return label.replace("Fatty Acids and Conjugates", "Fatty acids & conjugates")



def draw_top(matrix, stats, points, donors, donor_matrix, donor_stats, calibration_data):
    fig = plt.figure(figsize=(8.5, 11))
    legend = axes(fig, *MARKER_LEGEND_RECT)
    legend.axis("off")
    legend.add_patch(Rectangle((0, 0), 1, 1, transform=legend.transAxes,
                               facecolor="white", edgecolor="black", linewidth=.65,
                               clip_on=False, gid="marker-legend-box"))
    marker_x, label_x = .09, .195
    rows = np.linspace(.86, .14, 6)
    label_style = dict(va="center", transform=legend.transAxes, fontsize=MARKER_LEGEND_FONT_SIZE)
    # Separate the fill-color key from the independent circle/triangle key.
    for y, (supported, label) in zip(rows[:2], [(False, "No supported product"),
                                              (True, "Supported product")]):
        legend.scatter([marker_x], [y], s=CIRCLE_AREA, marker="s",
                       c="black" if supported else "#d0d0d0",
                       edgecolors="white", linewidths=.35, clip_on=False,
                       transform=legend.transAxes)
        legend.text(label_x, y, label, gid=f"embedded-marker-legend-{y:.3f}", **label_style)
    for y, (novel, label) in zip(rows[2:4], [(False, "Activity known to OG"),
                                           (True, "Activity new to OG")]):
        legend.scatter([marker_x], [y], s=TRIANGLE_AREA if novel else CIRCLE_AREA,
                       marker="^" if novel else "o", facecolors="none",
                       edgecolors="black", linewidths=.6, clip_on=False,
                       transform=legend.transAxes)
        offset = TRIANGLE_TEXT_OFFSET if novel else CIRCLE_TEXT_OFFSET
        numeral_transform = legend.transAxes + ScaledTranslation(0, offset / 72, fig.dpi_scale_trans)
        legend.text(marker_x, y, "n", ha="center", va="center", fontsize=NUMBER_SIZE,
                    fontweight="bold", color="black", transform=numeral_transform,
                    gid=f"embedded-marker-key-{y:.3f}")
        legend.text(label_x, y, label, gid=f"embedded-marker-legend-{y:.3f}", **label_style)
    for y, label in zip(rows[4:], ["1–5: uncharacterized OG", "6–8: characterized OG"]):
        legend.text(label_x, y, label, gid=f"embedded-marker-legend-{y:.3f}", **label_style)
    text(fig, .19, 10.86, "A", fontsize=16, fontweight="bold", fontstyle="italic", va="top")
    text(fig, DONOR_RECT[0] - .62, 10.86, "B", fontsize=16, fontweight="bold", fontstyle="italic", va="top")
    text(fig, .19, 8.00, "C", fontsize=16, fontweight="bold", fontstyle="italic", va="top")
    maps = calibration(fig, CALIBRATION_RECT, colorbar_x=3.60,
                       legend_position=None, data=calibration_data, decision_scores=True,
                       display_probabilities=True,
                       label_positions={"donor::aromatic": (.848, .711),
                                        "donor::aliphatic": (.363, .528),
                                        "superclass::Phenolic acids (C6-C1)": (.74, .94),
                                        "superclass::Flavonoids": (.845, .414),
                                        "superclass::Fatty acyls": (.75, .341),
                                        "superclass::Isoflavonoids": (.53, .28)},
                       label_anchors={"donor::aromatic": .765, "donor::aliphatic": .357,
                                      "superclass::Phenolic acids (C6-C1)": .74,
                                      "superclass::Flavonoids": .89, "superclass::Fatty acyls": .77,
                                      "superclass::Isoflavonoids": .55})
    norm = Normalize(0, 188)
    ax = axes(fig, *ACCEPTOR_RECT)
    dax = axes(fig, *DONOR_RECT)
    violins(ax, matrix, stats, norm, left_padding=ACCEPTOR_LEFT_PADDING)
    ax.set_yticks(SCORE_TICKS, SCORE_TICK_LABELS)
    violins(dax, donor_matrix, donor_stats, norm, half_width=.14)
    labels = stats.superclass.tolist()
    display = [display_superclass(label) for label in labels]
    ax.set_xticks(np.arange(len(labels)), display, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_ylabel("Platt calibrated score", fontsize=7, labelpad=4)
    ax.set_xlabel("Acceptor superclass", fontsize=7, labelpad=5)
    donor_labels = donor_stats.superclass.tolist()
    dax.set_xticks([0, 1], [f"{label.capitalize()} donor" for label in donor_labels])
    dax.set_ylabel("Platt calibrated score", fontsize=7, labelpad=4)
    dax.tick_params(axis="x", pad=7)
    dax.tick_params(axis="y", labelsize=5.7, pad=2)
    minima = {"acceptor": pack_points(fig, ax, points, labels),
              "donor": pack_points(fig, dax, donors, donor_labels)}
    for number, group in donors.groupby("enzyme_number", sort=True):
        ordered = group.sort_values("superclass", key=lambda col: col.map({"aliphatic": 0, "aromatic": 1}))
        dax.plot(ordered.plot_x, ordered.platt_probability, color="#8c8c8c", alpha=.65, lw=.65, zorder=3)
    for target, frame, categories in ((ax, points, labels), (dax, donors, donor_labels)):
        for row in frame.itertuples():
            # Short horizontal leaders retain class attribution after packing.
            if abs(row.horizontal_offset) > .16:
                target.plot([categories.index(row.superclass), row.plot_x],
                            [row.platt_probability] * 2, color="#777777", lw=.45, zorder=4)
            marker(target, row.plot_x, row.platt_probability, row.enzyme_number,
                   row.counts_as_confirmed_or_probable,
                   row.new_to_og, caption_symbol=getattr(row, "caption_symbol", ""))
    return fig, minima, maps


def prefix_ids(root, prefix):
    replacements = {element.attrib["id"]: prefix + element.attrib["id"]
                    for element in root.iter() if "id" in element.attrib}
    for element in root.iter():
        for key, value in list(element.attrib.items()):
            if key == "id":
                element.set(key, replacements[value])
            else:
                for old, new in replacements.items():
                    value = value.replace("url(#" + old + ")", "url(#" + new + ")")
                if value.startswith("#") and value[1:] in replacements:
                    value = "#" + replacements[value[1:]]
                element.set(key, value)


def render(svg_path, fonts):
    # This host's librsvg defaults to 90 dpi even for PDF output. Explicit
    # 72 dpi maps SVG points to PDF points and preserves US Letter dimensions.
    # Matplotlib's in-process font registration does not reach librsvg. Give
    # Fontconfig the same actual Arial files so the print PDF cannot silently
    # substitute Liberation Sans even though the SVG requests Arial.
    with tempfile.TemporaryDirectory(prefix="manuscript-fontconfig-") as temp:
        config = ET.Element("fontconfig")
        ET.SubElement(config, "include", {"ignore_missing": "yes"}).text = "/etc/fonts/fonts.conf"
        for directory in sorted({str(Path(path).parent) for path in fonts.values()}):
            ET.SubElement(config, "dir").text = directory
        ET.SubElement(config, "cachedir").text = str(Path(temp) / "cache")
        conf = Path(temp) / "fonts.conf"
        ET.ElementTree(config).write(conf, encoding="utf-8", xml_declaration=True)
        env = dict(os.environ, FONTCONFIG_FILE=str(conf))
        for extension, dpi in (("pdf", 72), ("png", 144)):
            subprocess.run(["rsvg-convert", f"--format={extension}", f"--dpi-x={dpi}", f"--dpi-y={dpi}",
                            "--output", str(svg_path.with_suffix("." + extension)),
                            str(svg_path)], check=True, env=env)


def style_chromatograms(source):
    """Restyle PDF artwork without resampling traces or changing their geometry.

    Poppler encodes source text as glyph-use groups. Keep the numeric tick
    groups and image/mask groups; replace headings and rotated trace labels
    with editable Arial text. Spectrum images and all path coordinates survive.
    """
    surface = source.find(f"{{{SVG}}}g")
    if surface is None:
        raise ValueError("Missing assay PDF artwork group")
    numeric_ticks = []
    digits = {1: "0", 2: ".", 3: "2", 4: "8", 5: "4", 6: "1", 7: "3", 8: "6", 9: "5", 10: "7"}
    for group in list(surface):
        uses = list(group) if group.tag == f"{{{SVG}}}g" else []
        glyphs = [u.get(f"{{{XLINK}}}href", "") for u in uses]
        if glyphs and all("glyph" in h for h in glyphs):
            # Recreate numeric ticks at the same print size as external labels.
            if all(re.fullmatch(r"#assay-glyph0-(?:[1-9]|10)", h) for h in glyphs):
                value = "".join(digits[int(h.rsplit("-", 1)[1])] for h in glyphs)
                last = uses[-1]
                numeric_ticks.append((float(last.get("x")) + (4.7 if len(value) > 1 else 2.4),
                                      float(last.get("y")), value, "end" if len(value) > 1 else "middle"))
            surface.remove(group)
    red = "rgb(92.939758%,10.978699%,14.118958%)"
    cyan = "rgb(0%,67.83905%,93.728638%)"
    guide_color = CHROMATOGRAM_STYLE["guide_color"]
    dash = ",".join(str(value) for value in CHROMATOGRAM_STYLE["guide_dash_source_pt"])
    axis_width = CHROMATOGRAM_STYLE["axis_width_source_pt"]
    trace_width = CHROMATOGRAM_STYLE["trace_width_source_pt"]
    trace_count = 0
    for path in surface.iter(f"{{{SVG}}}path"):
        style = path.get("style", "")
        is_trace = (red in style or cyan in style) and "stroke-width:2;" in style
        if is_trace:
            trace_count += 1
        style = style.replace(red, CHROMATOGRAM_STYLE["enzyme_color"])
        style = style.replace(cyan, CHROMATOGRAM_STYLE["ev_color"])
        if is_trace:
            style = style.replace("stroke-width:2;", f"stroke-width:{trace_width};")
        elif "stroke-dasharray" in style:
            style = re.sub(r"stroke:rgb\([^)]*\)", f"stroke:{guide_color}", style)
            style = re.sub(r"stroke-dasharray:[^;]+", f"stroke-dasharray:{dash}", style)
            style = style.replace("stroke-width:1.5;", f"stroke-width:{axis_width};")
        elif "stroke-width:2;" in style or "stroke-width:1.5;" in style:
            style = re.sub(r"stroke-width:[^;]+", f"stroke-width:{axis_width}", style)
            style = re.sub(r"stroke:rgb\([^)]*\)", "stroke:#000000", style)
        path.set("style", style)
    if trace_count != 12:
        raise ValueError(f"Expected 12 enzyme/EV traces, found {trace_count}")

    active_letter = None

    def label(x, y, value, rotate=False, anchor="middle"):
        attrs = {"x": str(x), "y": str(y), "font-family": "Arial",
                 "font-size": str(CHROMATOGRAM_STYLE["label_size_source_pt"]),
                 "fill": "#232323", "text-anchor": anchor}
        if active_letter:
            attrs["data-assay-panel"] = active_letter
        if rotate:
            attrs["transform"] = f"rotate(-90 {x} {y})"
        node = ET.SubElement(surface, f"{{{SVG}}}text", attrs)
        exponent = re.search("[⁶⁷]", value)
        if exponent:
            # The cached Arial predates Unicode superscript 6/7. Typeset the
            # exponent from an Arial digit to avoid a hidden fallback font.
            node.text = value[:exponent.start()]
            script = ET.SubElement(node, f"{{{SVG}}}tspan", {"baseline-shift": "super", "font-size": "75%"})
            script.text = {"⁶": "6", "⁷": "7"}[exponent.group()]
            script.tail = value[exponent.end():]
        else:
            node.text = value

    for x, y, value, anchor in numeric_ticks:
        row = 0 if y < 265 else 1 if y < 462 else 2
        active_letter = ("DEF" if x < 300 else "GHI")[row]
        label(x, y, value, anchor=anchor)
    for assay, (x, bottom, exponent) in zip(ASSAYS, ASSAY_AXES):
        active_letter = assay[0]
        _, number, _, _, acceptor, donor, _ = assay
        label(x + 104, bottom - 126, f"{acceptor}+{donor}")
        label(x + 104, bottom + 29, "Retention Time (min)")
        label(x - 49, bottom - 57, "Relative", rotate=True)
        label(x - 34, bottom - 57, "intensity (×10" + {6: "⁶", 7: "⁷"}[exponent] + ")", rotate=True)
        enzyme_offset, ev_offset = (64, 85) if active_letter == "I" else (19, 47)
        label(x + enzyme_offset, bottom - 10, f"G{number}", anchor="start")
        label(x + ev_offset, bottom - 32, "EV", anchor="start")


def assay_placement(index):
    row, column = divmod(index, ASSAY_GRID["columns"])
    return (ASSAY_GRID["left"] + column * ASSAY_GRID["column_step"],
            ASSAY_GRID["top"] - row * ASSAY_GRID["row_step"],
            ASSAY_GRID["width"], ASSAY_GRID["height"])


def build_figure7(args, data):
    fonts = MS.configure(getattr(args, "font_dir", None))
    ids, _, matrix, stats, panel, _, audit, background = data
    points, donors, donor_matrix, donor_stats, sources = prepare(args, data)
    calibration_data, calibration_sources = production_calibration_data()
    positive_slopes = calibration_data.loc[
        calibration_data.task.eq("acceptor") & calibration_data.level.eq("superclass")
        & calibration_data.positive_slope_rankable.eq(1), "node"
    ].str.split("::", n=1).str[1]
    keep = stats.superclass.isin(positive_slopes).to_numpy()
    matrix, stats = matrix[:, keep], stats.loc[keep].reset_index(drop=True)
    points = points.loc[points.superclass.isin(stats.superclass)].copy()
    calibration_source = SUPPORT_REFERENCE
    sources += calibration_sources
    sources += [ Path(__file__).with_name("plot_main_figure5.py"), Path(MS.__file__)]
    fig, minima, maps = draw_top(matrix, stats, points, donors, donor_matrix, donor_stats, calibration_data)
    MS.normalize(fig)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="figure7-") as temp:
        temp = Path(temp)
        top = temp / "top.svg"
        fig.savefig(top, facecolor="white")
        # Predictions-only export retains the letter page, including the
        # calibration and blank space below B/C, at the final scale.
        root = ET.parse(top).getroot()
        a_svg = args.output_prefix.with_suffix(".svg")
        ET.ElementTree(root).write(a_svg, encoding="utf-8", xml_declaration=True)
        render(a_svg, fonts)
        # Add panel letters and the same caption treatment as other figures.
        for i, (letter, *_rest) in enumerate(ASSAYS):
            x, y, width, height = assay_placement(i)
            text(fig, x - .25, y, letter, fontsize=16, fontweight="bold", fontstyle="italic", va="top")
        print_caption = MS.caption(fig, 7, "Predicted substrate activities and experimental validation",
            "(A) Calibration of donor and acceptor scores. Platt curves map sigmoid-transformed, held-out logistic regression scores to calibrated scores for the layer 33 ESMC-600M model used to score uncharacterized BAHDs. Color gives the number of positive enzymes per label. The diagonal marks equal scores and dotted curves have negative slopes. "
            f"(B) Donor-type scores and (C) acceptor scores for the {len(stats)} superclasses with positive calibration slopes across {len(ids):,} BAHDs passing the candidate-review filters. Lines join separately calibrated donor scores. Numbers identify assayed enzymes. "
            "Black symbols indicate donor types or acceptor superclasses supported by triplicate assays. Gray symbols indicate tested categories without a confirmed product. "
            "Circles mark activities recorded in the orthogroup and triangles mark new activities. "
            "Product chromatograms show (D) G2 acetylation of isoquercetin, (E) G4 isobutyrylation of daidzin, (F) G6 benzoylation of daidzin, (G) G7 isobutyrylation of desoxycortone, (H) G8 palmitoylation of glycine and (I) G8 acetylation of spermidine. Pink and cyan traces show enzyme and empty-vector assays, respectively. Insets show product spectra. In C, † and * identify the G4 isoflavonoid and G8 small-peptide follow-ups outside the three highest-ranked predictions.", top=1.30)
        MS.normalize(fig)
        MS.validate(fig)
        full_base = temp / "base.svg"
        fig.savefig(full_base, facecolor="white")
        plt.close(fig)
        full = ET.parse(full_base).getroot()
        source_svg = temp / "assays.svg"
        subprocess.run(["pdftocairo", "-svg", str(ASSAY_PDF), str(source_svg)], check=True)
        source = ET.parse(source_svg).getroot()
        prefix_ids(source, "assay-")
        style_chromatograms(source)
        defs = source.find(f"{{{SVG}}}defs")
        full.append(copy.deepcopy(defs))
        for i, (letter, number, superclass, donor, acceptor, compound, crop) in enumerate(ASSAYS):
            x, y_top, width, height = assay_placement(i)
            left, top_y, right, bottom = crop
            scale = min(width * 72 / (right - left), height * 72 / (bottom - top_y))
            baseline_offset = (ASSAY_AXES[i][1] - top_y - 151) * scale
            nested = ET.SubElement(full, f"{{{SVG}}}svg", {
                "id": "assay-panel-" + letter, "x": str(x * 72), "y": str((11 - y_top) * 72 - baseline_offset),
                "width": str(width * 72), "height": str(height * 72),
                "viewBox": f"{left} {top_y} {right-left} {bottom-top_y}",
                "preserveAspectRatio": "xMidYMin meet", "overflow": "hidden",
            })
            for element in source:
                if element.tag != f"{{{SVG}}}defs":
                    artwork = copy.deepcopy(element)
                    # Replaced labels are panel-specific; a neighbor's enlarged
                    # y-axis label must never enter this panel's crop.
                    for parent in artwork.iter():
                        for child in list(parent):
                            owner = child.get("data-assay-panel")
                            if owner and owner != letter:
                                parent.remove(child)
                            elif child.tag == f"{{{SVG}}}path":
                                transform = re.fullmatch(r"matrix\(1,0,0,-1,([^,]+),([^,]+)\)", child.get("transform", ""))
                                if transform and (float(transform[1]) >= 300) != (letter in "GHI"):
                                    parent.remove(child)
                    # Definition IDs are shared; artwork IDs must be unique
                    # when the page group is reused in six clipped viewports.
                    for node in artwork.iter():
                        if "id" in node.attrib:
                            node.set("id", letter + "-" + node.attrib["id"])
                    nested.append(artwork)
        ET.ElementTree(full).write(FIGURE.with_suffix(".svg"), encoding="utf-8", xml_declaration=True)
        render(FIGURE.with_suffix(".svg"), fonts)
    points.to_csv(str(args.output_prefix) + ".points.tsv", sep="\t", index=False)
    stats.to_csv(str(args.output_prefix) + ".classes.tsv", sep="\t", index=False)
    audit.to_csv(str(args.output_prefix) + ".background.tsv", sep="\t", index=False)
    points.to_csv(str(FIGURE) + ".acceptor_points.tsv", sep="\t", index=False)
    donors.to_csv(str(FIGURE) + ".donor_points.tsv", sep="\t", index=False)
    panel[["global_order", "fasta_id", "orthogroup", "candidate_panel"]].to_csv(
        str(FIGURE) + ".enzyme_key.tsv", sep="\t", index=False)
    assay_records = [{"panel": a[0], "enzyme": f"G{a[1]}", "acceptor_superclass": a[2],
                      "donor_type": a[3], "acceptor": a[4], "donor": a[5], "source_crop_pt": a[6],
                      "gene_id": ASSAY_QUANTIFIERS[a[0]][0],
                      "quantifier_mz": ASSAY_QUANTIFIERS[a[0]][1],
                      "follow_up_assay": a[0] in FOLLOW_UP_ASSAYS,
                      "follow_up_reason": FOLLOW_UP_ASSAYS.get(a[0], {}).get("reason", "")}
                     for a in ASSAYS]
    pd.DataFrame(assay_records).to_csv(str(FIGURE) + ".assays.tsv", sep="\t", index=False)
    manifest = {
        "figure": 7, "page_inches": [8.5, 11], "predictions_page_inches": [8.5, 11],
        "font_family": "Arial", "external_font_size_pt": MS.FONT_SIZE, "font_files": fonts,
        "print_caption": print_caption,
        "prediction_panels": {"A": "Platt calibration maps (top left)",
                              "B": "Donor-type (top right)",
                              "C": "Acceptor superclass (second row)"},
        "platt_calibration": {"source": str(calibration_source.relative_to(ROOT)),
                              "model": "ESMC-600M layer 33, C=0.1",
                              "sources": [str(p.relative_to(ROOT)) for p in calibration_sources],
                              "score_input": "decision_function",
                              "x_axis": SIGMOID_SCORE_LABEL,
                              "x_axis_transform": "Sigmoid of the LR decision score",
                              "y_axis": "Platt calibrated score",
                              "reference_line": "Gray y = x diagonal",
                              "method": "platt_smoothed_targets_unpenalized",
                              "nodes": maps, "n_nodes": len(maps),
                              "color_normalization": "Shared training-positive support scale across acceptor levels and donors",
                              "negative_slopes": "dotted curves", "domains": "observed matched layer-33 OOF score intervals"},
        "loocv_heatmap_location": "Figure 6H",
        "support_colorbar": {"label": "Positives per label", "ticks": SUPPORT_TICKS,
                             "normalization": [0, 188], "panel": "A", "shared_by": ["A", "B", "C"],
                             "matches": str(SUPPORT_REFERENCE.relative_to(ROOT))},
        "acceptor_x_tick_rotation_degrees": 45,
        "violin_half_widths": {"donor": .14, "acceptor": .40},
        "left_axis_padding_categories": {"donor": .65, "acceptor": ACCEPTOR_LEFT_PADDING},
        "prediction_height_inches": {"donor": DONOR_RECT[3], "acceptor": ACCEPTOR_RECT[3]},
        "panel_rectangles_inches": {"A": CALIBRATION_RECT, "B": DONOR_RECT, "C": ACCEPTOR_RECT},
        "prediction_y_limits": [0, 1],
        "shared_score_ticks": {"axes": ["A x", "A y", "C y"], "values": SCORE_TICKS.tolist()},
        "legend_placement": {"slope": "Upper left inside panel A",
                             "stacked_markers_right_of_B_inches": MARKER_LEGEND_RECT,
                             "marker_legend_frame": True,
                             "marker_legend_label_size_pt": MARKER_LEGEND_FONT_SIZE},
        "violin_border": {"color": "black", "linewidth_pt": .65},
        "panel_frame": {"color": "black", "linewidth_pt": .65, "sides": "all"},
        "number_size_pt": NUMBER_SIZE,
        "marker_area_pt2": {"triangle": TRIANGLE_AREA, "circle": CIRCLE_AREA},
        "legend_encoding": {"squares": "Black: supported product; gray: no supported product",
                            "circle": "Activity known to OG", "triangle": "Activity new to OG"},
        "numeral_vertical_offset_pt": {"triangle": TRIANGLE_TEXT_OFFSET, "circle": CIRCLE_TEXT_OFFSET},
        "marker_clearance_pt": MARKER_CLEARANCE,
        "marker_packing_scale": MARKER_PACKING_SCALE,
        "marker_draw_order": "Gray marker bodies/numerals at layers 6/7; black bodies/numerals at 9/10; caption symbols at 20 with a white outline",
        "caption_symbol_style": {"size_pt": 8.5, "offset_pt": [6, 6], "white_outline_pt": 1.5},
        "packing_rule": "Minimum horizontal displacement using triangle/circle collision silhouettes at 88% of displayed linear size, with no added gap; modest edge overlap is allowed, black markers stay above gray markers, and scores are unchanged.",
        "maximum_horizontal_offset_categories": {"acceptor": float(points.horizontal_offset.abs().max()),
                                                  "donor": float(donors.horizontal_offset.abs().max())},
        "reference_enzymes": len(ids), "background": background,
        "acceptor_superclasses": len(stats), "assay_points": len(points), "donor_points": len(donors),
        "supported_acceptor_points": int(points.counts_as_confirmed_or_probable.sum()),
        "supported_donor_points": int(donors.counts_as_confirmed_or_probable.sum()),
        "new_to_og_acceptor_points": int(points.new_to_og.sum()),
        "new_to_og_donor_points": int(donors.new_to_og.sum()),
        "minimum_marker_separation_pt": minima,
        "novelty_rule": "New to OG: numbered triangle denotes a label absent from the OG's recorded activities, for both characterized and uncharacterized OGs. All predictions for uncharacterized OGs (1–5) receive triangles because their recorded label sets are empty. Black/gray fill independently denotes product support.",
        "outcome_rule": "Union of prior curated confirmed/probable calls and the six curated positive assays in Fig_EnzyAssay.pdf, including the correction that G6 has no aliphatic activity.",
        "support_corrections": [{"enzyme": "G6", "donor_type": "aliphatic", "supported": False,
                                 "source": "User correction during figure review"}],
        "donor_lines": "Each line joins the two separately calibrated scores of one enzyme; scores are neither normalized nor complementary. Lines do not demonstrate statistical independence.",
        "acceptor_scope": "Superclasses with positive fitted Platt slopes. Markers show frozen top-three predictions and successful G4 isoflavonoid and G8 Small peptides (glycine) follow-ups within those superclasses at their actual calibrated scores.",
        "glycine_classification": json.loads(GLYCINE_CLASSIFICATION.read_text()),
        "probability": "calibrated_probability; fixed-L33 conventional Platt",
        "violin": "Same eligible IDs in both tasks. Scott KDE reflected at 0/1, clipped to observed range; donor half-width 0.14, acceptor half-width 0.40 category units. Shared training-positive count scale across donor/acceptor violins, matching Figure 7B/C (0–188).",
        "chromatogram_source": str(ASSAY_PDF.relative_to(ROOT)), "assay_panels": assay_records,
        "chromatogram_style": CHROMATOGRAM_STYLE,
        "assay_grid_inches": ASSAY_GRID,
        "follow_up_assay_rule": "Symbols appear beside the numbered points in panel C only: * marks G8 Small peptides (glycine); † marks G4 isoflavonoids. Both are supported follow-up assays outside the frozen top three. G8's third-ranked ornithine-alkaloid point has no symbol. Chromatograms have no added symbols.",
        "point_caption_notes": POINT_NOTES,
        "source_artwork": "Original trace coordinates and spectrum insets retained. Figure 4D–G trace colors, relative line weights and gray offset guides are used with editable 8 pt Arial labels. Gene IDs and quantifier m/z are retained in the assay table.",
        "sources": {str(path.relative_to(ROOT)): sha256(path) for path in [
            args.predictions, args.training, args.panel, args.characterized_review, args.charless_review,
            args.reference_fasta, args.qc_baseline, args.fold_manifest, ASSAY_PDF, ASSAY_STYLE_REFERENCE, SUPPORT_REFERENCE,
            Path(__file__), Path(__file__).with_name("plot_assay_prediction_violins.py"), *sources]},
    }
    for prefix in (FIGURE, args.output_prefix):
        Path(str(prefix) + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    key = "\n".join(f"{int(row.global_order)}: {row.fasta_id} ({row.orthogroup})" for row in panel.itertuples())
    Path(str(FIGURE) + ".caption.txt").write_text(textwrap.fill(print_caption, width=100) + "\n\nEnzyme key\n" + key + "\n")
    print(json.dumps({"figure": str(FIGURE.with_suffix(".pdf")), "predictions_page": str(args.output_prefix.with_suffix(".pdf")),
                      "acceptor_points": len(points), "donor_points": len(donors), "minimum_separation_pt": minima}, indent=2))


if __name__ == "__main__":
    args = parse_args(["--production", *sys.argv[1:]])
    if args.background != "eligible":
        raise SystemExit("Figure 7 uses --background eligible.")
    build_figure7(args, load_data(args))
