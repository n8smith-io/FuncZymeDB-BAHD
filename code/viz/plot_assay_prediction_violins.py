#!/usr/bin/env python3
"""Plot reference Platt probabilities and the frozen eight-enzyme assay panel.

Run from the project root:
python code/viz/plot_assay_prediction_violins.py
python code/viz/plot_assay_prediction_violins.py --background 100
python code/viz/plot_assay_prediction_violins.py --background eligible --production

The default review background matches the frozen core-95% sequence/structure
QC rule; production defaults to the documented eligible pool. The 100% alternative uses the full characterized-reference QC envelope;
--background all restores the original unfiltered reference population.
--background eligible reproduces the documented review pool: membership in
either original review table, core_95pct_qc_pass = 1, and og_lineage_depth >= 0 under current reference taxonomy.
The review layout includes all acceptor superclass heads. Eligible production
restricts panel C to fitted positive-slope heads. Outcome rings are curated
enzyme/superclass calls, not automatic target-match calls or donor validation.
The --production layout uses black markers for supported calls
and light-gray markers for all remaining calls. Detailed evidence is retained
in the points table and manifest; the review layout remains the default.
Eligible production delegates to plot_main_figure7.py: a letter-size page
with Platt calibration maps in A, donor panel B, and acceptor panel C,
plus a complete page incorporating the six
successful assays supplied in Fig_EnzyAssay.pdf. Its support markers combine
the prior curated calls with those supplied assays; see the figure manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.stats import gaussian_kde
from scipy.optimize import Bounds, LinearConstraint, minimize

from palette import FONT_FAMILY


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
PANEL = ROOT / "results/candidate_sets/characterized_og_donor_superclass_expansion"
OUT = ROOT / "results/figures/assay/acceptor_prediction_violins"
sys.path.insert(0, str(ROOT / "code/ml"))
from bahd_reference_qc import load_population_metrics, read_fasta  # noqa: E402
from orthogroup_lineage import ORTHOLOGY_DB, lineage_metadata  # noqa: E402
from candidate_review_workbook import candidate_is_common_review_option  # noqa: E402

SPECIES = {
    "Zmay": "Maize", "Taes": "Wheat", "Ptri": "Poplar",
    "Ccle": "Citrus", "Atha": "Arabidopsis", "Cmel": "Melon",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_background(args, ids):
    """Reproduce the frozen QC gates from full-precision structure records."""
    baseline = json.loads(args.qc_baseline.read_text())
    thresholds = {
        "95": baseline["core_95pct_thresholds"],
        "100": baseline["reference"]["derived_thresholds"],
    }
    sequences = read_fasta(args.reference_fasta)
    metrics, missing = load_population_metrics(
        sequences, json.loads(args.fold_manifest.read_text()), args.structures
    )
    audit = pd.DataFrame([
        {"fasta_id": name, **metrics[name],
         "HxxxD_motif_pass": bool(re.search(r"H...D", sequences[name]))}
        for name in ids
    ])
    for envelope, bounds in thresholds.items():
        audit[f"length_pass_{envelope}"] = audit.sequence_length.between(
            bounds["min_length"], bounds["max_length"]
        )
        audit[f"structure_pass_{envelope}"] = (
            audit.mean_plddt.ge(bounds["min_plddt"])
            & audit.low_plddt_fraction.le(bounds["max_low_plddt_fraction"])
        )
        audit[f"qc_pass_{envelope}"] = (
            audit[f"length_pass_{envelope}"]
            & audit[f"structure_pass_{envelope}"]
            & audit.HxxxD_motif_pass
        )
    if (audit.qc_pass_95 & ~audit.qc_pass_100).any():
        raise ValueError("The 95% QC background must be nested within the 100% background.")
    eligibility_info = {}
    if args.background == "eligible":
        tables = []
        for cohort, path in [
            ("charless_og", args.charless_review),
            ("characterized_og", args.characterized_review),
        ]:
            table = pd.read_csv(path, sep="\t")
            table["review_cohort"] = cohort
            tables.append(table)
        review = pd.concat(tables, ignore_index=True)
        if review.fasta_id.duplicated().any():
            raise ValueError("Review tables must contain unique, nonoverlapping enzyme IDs.")
        if not set(review.fasta_id).issubset(set(ids)):
            raise ValueError("A documented review enzyme is missing from the predictions.")
        _, groups = lineage_metadata(json.loads(ORTHOLOGY_DB.read_text()))
        review["og_lineage_depth"] = [groups[og]["og_lineage_depth"] for og in review.orthogroup]
        review["documented_eligible"] = [
            candidate_is_common_review_option(row) for row in review.to_dict("records")
        ]
        indexed = review.set_index("fasta_id")
        audit["in_review_tables"] = audit.fasta_id.isin(indexed.index)
        audit["review_cohort"] = audit.fasta_id.map(indexed.review_cohort)
        audit["og_lineage_depth"] = audit.fasta_id.map(indexed.og_lineage_depth)
        audit["recorded_core_95pct_qc_pass"] = audit.fasta_id.map(indexed.core_95pct_qc_pass)
        reviewed = audit.in_review_tables
        if not np.array_equal(
            audit.loc[reviewed, "qc_pass_95"].to_numpy(),
            audit.loc[reviewed, "recorded_core_95pct_qc_pass"].eq(1).to_numpy(),
        ):
            raise ValueError("Recomputed QC disagrees with the original review flags.")
        audit["included"] = audit.fasta_id.map(indexed.documented_eligible).eq(True)
        expected = set(review.loc[review.documented_eligible, "fasta_id"])
        if set(audit.loc[audit.included, "fasta_id"]) != expected:
            raise ValueError("Background IDs differ from the documented eligible pool.")
        eligibility_info = {
            "required_filters": {"core_95pct_qc_pass": 1, "og_lineage_depth_min_inclusive": 0},
            "membership": "Union of the two original review tables; no other reference sequences.",
            "review_rows": len(review),
            "eligible_by_cohort": review.loc[review.documented_eligible, "review_cohort"].value_counts().to_dict(),
            "review_qc_flags_match_recomputed": True,
            "exact_eligible_id_set_match": True,
            "scope_note": "Original review criteria reapplied using current reference taxonomy.",
            "orthology_database_sha256": sha256(ORTHOLOGY_DB),
        }
    else:
        audit["included"] = (
            True if args.background == "all" else audit[f"qc_pass_{args.background}"]
        )
    info = {
        "mode": args.background,
        "unfiltered_reference_enzymes": len(ids),
        "thresholds": thresholds,
        "qc_counts": {key: int(audit[f"qc_pass_{key}"].sum()) for key in thresholds},
        "missing_structure_ids": missing,
        "motif_required": args.background != "all",
        "length_convention": "Original candidate-review FASTA string length, including terminal stop marker.",
        "scope": ("Documented eligible candidate-review pool across both OG types."
                  if args.background == "eligible" else
                  "All uncharacterized reference BAHDs passing sequence/structure QC, across both OG types; no score, species, or lineage filter."),
        **eligibility_info,
        "percentile_definition": "95: central 2.5–97.5% length range, lower 2.5% mean pLDDT, upper 97.5% low-confidence fraction; 100: full characterized-reference bounds.",
    }
    return audit, info


def load_data(args):
    with np.load(args.predictions, allow_pickle=False) as a:
        ids = a["reference_ids"].astype(str)
        names = a["node_names"].astype(str)
        probabilities = a["calibrated_probability"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate reference enzyme IDs.")
    fasta_ids = {
        line[1:].split()[0]
        for line in args.reference_fasta.read_text().splitlines()
        if line.startswith(">")
    }
    if set(ids) != fasta_ids:
        raise ValueError("Prediction IDs and reference FASTA do not match.")
    if probabilities.shape != (len(ids), len(names)):
        raise ValueError("Prediction matrix dimensions do not match IDs/nodes.")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Probabilities must be finite and in [0, 1].")

    with np.load(args.training, allow_pickle=True) as a:
        train_ids = a["enzyme_ids"].astype(str)
        train_names = a["node_names"].astype(str)
        truth = a["y_true"]
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("Training rows must be unique enzymes.")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("Training labels must be binary.")
    support = dict(zip(train_names, truth.sum(axis=0).astype(int)))
    classes = sorted(
        [n for n in names if n.startswith("superclass::")],
        key=lambda n: (-support[n], n),
    )
    matrix = probabilities[:, [list(names).index(n) for n in classes]]
    labels = [n.split("::", 1)[1] for n in classes]
    stats = pd.DataFrame({
        "superclass": labels,
        "training_positive_enzymes": [support[n] for n in classes],
        "reference_enzymes": len(ids),
        "minimum": matrix.min(axis=0),
        "q25": np.quantile(matrix, .25, axis=0),
        "median": np.median(matrix, axis=0),
        "q75": np.quantile(matrix, .75, axis=0),
        "maximum": matrix.max(axis=0),
    })
    panel = pd.read_csv(args.panel, sep="\t")
    if sorted(panel.global_order) != list(range(1, 9)):
        raise ValueError("Expected frozen global order 1 through 8.")
    id_index = {name: i for i, name in enumerate(ids)}
    assay_evidence = pd.read_csv(args.assay_evidence, sep="\t").fillna("")
    records = []
    for row in panel.to_dict("records"):
        enzyme = int(row["global_order"])
        for rank in (1, 2, 3):
            label = row[f"acceptor_superclass_{rank}"]
            matched = assay_evidence[(assay_evidence.enzyme_number == enzyme)
                                     & (assay_evidence.acceptor_superclass == label)]
            statuses = set(matched.status.str.lower())
            status = ("strong" if "confirmed" in statuses else "probable"
                      if "probable" in statuses else "tentative" if len(matched)
                      else "no_clear_hit")
            evidence = " | ".join(matched.activity.astype(str)) or "No supported activity in evidence table"
            review = " | ".join(matched.source.astype(str))
            records.append({
                "enzyme_number": enzyme, "fasta_id": row["fasta_id"],
                "orthogroup": row["orthogroup"],
                "candidate_panel": row["candidate_panel"],
                "superclass": label, "frozen_acceptor_rank": rank,
                "platt_probability": matrix[id_index[row["fasta_id"]], labels.index(label)],
                "outcome": status, "evidence": evidence,
                "review_evidence": review,
                "counts_as_confirmed_or_probable": status in {"strong", "probable"},
            })
    points = pd.DataFrame(records)
    assert len(points) == 24 and points.groupby("enzyme_number").size().eq(3).all()
    audit, background = select_background(args, ids)
    points["in_background"] = points.fasta_id.map(audit.set_index("fasta_id").included)
    if not points.in_background.all():
        raise ValueError("An assayed enzyme falls outside the requested comparison background.")
    keep = audit.included.to_numpy(dtype=bool)
    ids, matrix = ids[keep], matrix[keep]
    if len(ids) < 2:
        raise ValueError("At least two background enzymes are required.")
    stats["reference_enzymes"] = len(ids)
    for column, values in {
        "minimum": matrix.min(axis=0), "q25": np.quantile(matrix, .25, axis=0),
        "median": np.median(matrix, axis=0), "q75": np.quantile(matrix, .75, axis=0),
        "maximum": matrix.max(axis=0),
    }.items():
        stats[column] = values
    return ids, train_ids, matrix, stats, panel, points, audit, background


def numbered_point(ax, x, y, enzyme, status, *, coordinates=None, size=10):
    """Gray fill identifies unvalidated review signals; rings retain adjudication."""
    coordinates = coordinates or ax.transData
    if status in {"strong", "probable"}:
        ax.text(
            x, y, str(enzyme), transform=coordinates, ha="center", va="center",
            fontsize=size, color="none", zorder=6,
            bbox=dict(
                boxstyle="circle,pad=0.39", facecolor="white", edgecolor="black",
                linewidth=1.4, linestyle="-" if status == "strong" else "--",
            ),
        )
    ax.text(
        x, y, str(enzyme), transform=coordinates, ha="center", va="center",
        fontsize=size, fontweight="bold",
        color="#454545" if status == "tentative" else "white", zorder=7,
        bbox=dict(boxstyle="circle,pad=0.20",
                  facecolor="#d0d0d0" if status == "tentative" else "#50545c",
                  edgecolor="none"),
    )


def production_point(ax, x, y, enzyme, detected, *, coordinates=None, size=13):
    """Fixed 20-point circles; detailed adjudications remain in the source table."""
    coordinates = coordinates or ax.transData
    ax.scatter(
        [x], [y], s=400, transform=coordinates, marker="o",
        facecolor="#000000" if detected else "#d0d0d0",
        edgecolor="none", zorder=6, clip_on=False,
    )
    ax.text(
        x, y, str(enzyme), transform=coordinates, ha="center", va="center",
        fontsize=size, fontweight="bold",
        color="white" if detected else "#454545", zorder=7, clip_on=False,
    )


def production_legend(fig, panel):
    """Compact sequence key with a vertical bracket for each OG cohort."""
    legend = fig.add_axes([.055, .195, .83, .035])
    legend.axis("off")
    for x, detected, label in [
        (.015, False, "No product detected"),
        (.285, True, "Product detected"),
    ]:
        production_point(legend, x, .5, "n", detected,
                         coordinates=legend.transAxes)
        legend.text(x + .023, .5, label, va="center", fontsize=11,
                    transform=legend.transAxes)

    # Each cohort gets its own compact column, preserving frozen numbering.
    key = fig.add_axes([.055, .035, .83, .14])
    key.axis("off")
    for x, candidate_panel, label in [
        (.0, "charless_og", "Uncharacterized OG"),
        (.52, "characterized_og", "Characterized OG"),
    ]:
        rows = panel[panel.candidate_panel == candidate_panel].sort_values("global_order")
        ys = [.90 - .20 * i for i in range(len(rows))]
        bx = x + .123
        key.plot([bx + .008, bx, bx, bx + .008],
                 [ys[0] + .075, ys[0] + .075, ys[-1] - .075, ys[-1] - .075],
                 color="black", linewidth=1, transform=key.transAxes, clip_on=False)
        key.text(bx - .012, (ys[0] + ys[-1]) / 2,
                 label.replace(" OG", "\nOG"), ha="right", va="center",
                 fontsize=10, fontweight="bold", transform=key.transAxes)
        for y, row in zip(ys, rows.to_dict("records")):
            species, gene = row["fasta_id"].split("_", 1)
            key.text(bx + .018, y,
                     f"{int(row['global_order'])}  {SPECIES[species]} · {gene}  ·  {row['orthogroup']}",
                     va="center", fontsize=9, color="#34363d", transform=key.transAxes)


def draw(args, ids, train_ids, matrix, stats, panel, points):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
        "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(23.75 if args.production else 19, 11))
    ax = fig.add_axes([.055, .38, .83, .46])
    cmap = plt.get_cmap("plasma")
    counts = stats.training_positive_enzymes.to_numpy()
    norm = Normalize(vmin=counts.min(), vmax=counts.max())
    labels = stats.superclass.tolist()
    class_spacing = 1.25 if args.production else 1
    centers = np.arange(len(labels)) * class_spacing
    for j, values in enumerate(matrix.T):
        grid = np.linspace(values.min(), values.max(), 350)
        # Reflect the Gaussian KDE at probability boundaries; never draw
        # beyond either the observed range or [0, 1]. Equal maximum widths.
        kde = gaussian_kde(values, bw_method="scott")
        density = kde(grid) + kde(-grid) + kde(2 - grid)
        width = .42 * density / density.max()
        ax.fill_betweenx(
            grid, centers[j] - width, centers[j] + width, color=cmap(norm(counts[j])),
            linewidth=.45, edgecolor="#555555", zorder=2,
        )
        if not args.production:
            ax.text(j, 1.025, str(counts[j]), ha="center", va="bottom",
                    fontsize=9, color="#565960", clip_on=False)

    ax.set_xlim(-.65, centers[-1] + .65)
    ax.set_ylim(0 if args.production else -.015, 1.015)
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.set_ylabel("Platt calibrated score" if args.production else "Platt probability",
                  fontsize=12, labelpad=12)
    display_labels = [
        x.replace("Fatty Acids and Conjugates", "Fatty acids & conjugates")
        for x in labels
    ]
    ax.set_xticks(centers, display_labels, rotation=48, ha="right",
                  rotation_mode="anchor", fontsize=10)
    ax.tick_params(axis="x", length=0, pad=9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(args.production)
    ax.spines["bottom"].set_color("black" if args.production else "#bbbbbb")
    if args.production:
        ax.spines["left"].set_color("black")
        ax.spines["left"].set_linewidth(1)
        ax.spines["bottom"].set_linewidth(1)
        ax.spines["bottom"].set_position(("data", 0))
        ax.tick_params(axis="y", length=3, color="black")
    ax.grid(axis="y", color="#e8e8ec", linewidth=.65, zorder=0)
    fig.canvas.draw()

    # Deterministic horizontal-only packing; preserve every probability exactly.
    # Pack in display coordinates to avoid overlaps between numbered circles.
    min_distance = (23 if args.production else 19) * fig.dpi / 72
    points["plot_x"] = np.nan
    prior_screens = []
    for label, group in points.groupby("superclass", sort=False):
        x = centers[labels.index(label)]
        ordered = list(group.sort_values(
            ["platt_probability", "enzyme_number"], ascending=[False, True]
        ).iterrows())

        def pack(index, placed):
            if index == len(ordered):
                return placed
            y = ordered[index][1].platt_probability
            for shift in ([0, -.28, .28, -.56, .56, -.70, .70] if args.production
                          else [0, -.23, .23, -.40, .40]):
                px = x + shift
                screen = ax.transData.transform((px, y))
                if args.production and not (
                    ax.bbox.x0 + min_distance / 2 <= screen[0]
                    <= ax.bbox.x1 - min_distance / 2
                ):
                    continue
                if all(np.linalg.norm(screen - other[1]) >= min_distance
                       for other in placed) and (
                           not args.production or all(
                               np.linalg.norm(screen - prior) >= min_distance
                               for prior in prior_screens
                           )
                       ):
                    result = pack(index + 1, [*placed, (px, screen)])
                    if result is not None:
                        return result
            return None

        placement = pack(0, [])
        if placement is None:
            raise ValueError(f"Cannot place points without overlap: {label}")
        prior_screens.extend(screen for _, screen in placement)
        for (index, row), (px, _) in zip(ordered, placement):
            points.loc[index, "plot_x"] = px

    if args.production:
        # Minimize horizontal displacement jointly, preserving every score and
        # the feasible left/right ordering established by the packing pass.
        # Pair constraints are linear once this ordering has been chosen.
        screen = ax.transData.transform(points[["plot_x", "platt_probability"]].to_numpy())
        center_x = ax.transData.transform(np.column_stack([
            [centers[labels.index(label)] for label in points.superclass],
            points.platt_probability,
        ]))[:, 0]
        rows, gaps = [], []
        for i in range(len(points)):
            for j in range(i):
                dy = abs(screen[i, 1] - screen[j, 1])
                if dy >= min_distance:
                    continue
                direction = 1 if screen[i, 0] >= screen[j, 0] else -1
                row = np.zeros(len(points))
                row[i], row[j] = direction, -direction
                rows.append(row)
                gaps.append(np.sqrt(min_distance ** 2 - dy ** 2))
        result = minimize(
            lambda xs: np.sum((xs - center_x) ** 2), screen[:, 0],
            jac=lambda xs: 2 * (xs - center_x), method="SLSQP",
            constraints=[LinearConstraint(np.array(rows), gaps, np.inf)],
            bounds=Bounds(ax.bbox.x0 + min_distance / 2,
                          ax.bbox.x1 - min_distance / 2),
            options={"ftol": 1e-8, "maxiter": 500},
        )
        if not result.success:
            raise ValueError(f"Cannot center production markers: {result.message}")
        screen[:, 0] = result.x
        distances = np.linalg.norm(screen[:, None] - screen[None, :], axis=2)
        if np.any(distances[np.triu_indices(len(points), 1)] < min_distance - 1e-5):
            raise ValueError("Centered production markers overlap.")
        points["plot_x"] = ax.transData.inverted().transform(screen)[:, 0]

    for row in points.itertuples():
        if args.production:
            production_point(ax, row.plot_x, row.platt_probability,
                             row.enzyme_number, row.counts_as_confirmed_or_probable)
        else:
            numbered_point(ax, row.plot_x, row.platt_probability,
                           row.enzyme_number, row.outcome)

    title = {
        "eligible": "Acceptor predictions across the eligible candidate pool",
        "all": "Acceptor predictions across the uncharacterized BAHD reference set",
        "95": "Acceptor predictions within the selected 95% BAHD QC envelope",
        "100": "Acceptor predictions within the full 100% BAHD QC envelope",
    }[args.background]
    if args.production and args.background == "eligible":
        fig.text(.015, .955, "A", fontsize=24, fontweight="bold", color="black")
    fig.text(.055, .955, title,
             fontsize=20, fontweight="bold", color="#23242a")
    fig.text(.055, .918,
             f"{len(ids):,} {'eligible BAHDs' if args.background == 'eligible' else 'reference enzymes'}"
             f"  ·  {len(labels)} acceptor superclasses"
             "  ·  8 assayed enzymes × 3 tested predictions",
             fontsize=12, color="#595b63")
    if args.background != "all":
        baseline = json.loads(args.qc_baseline.read_text())
        bounds = (baseline["core_95pct_thresholds"] if args.background in {"95", "eligible"}
                  else baseline["reference"]["derived_thresholds"])
        fig.text(
            .055, .892,
            f"Length {bounds['min_length']}–{bounds['max_length']} · "
            f"mean pLDDT ≥ {100 * bounds['min_plddt']:.2f} · "
            f"residues below pLDDT 70 ≤ {100 * bounds['max_low_plddt_fraction']:.2f}% · "
            "HxxxD required"
            + (" · OG lineage depth ≥ 0 · original review tables" if args.background == "eligible" else ""),
            fontsize=10, color="#595b63",
        )
    if not args.production:
        fig.text(.055, .875, "Training enzymes positive for each class",
                 fontsize=9, color="#565960")
    cax = fig.add_axes([.915, .38, .012, .46] if args.production
                       else [.915, .48, .012, .27])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Training enzymes\nwith class label", fontsize=10, labelpad=10)
    cb.set_ticks([2, 20, 40, 60, 73])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)

    if args.production:
        production_legend(fig, panel)
    else:
        legend = fig.add_axes([.055, .19, .89, .045])
        legend.axis("off")
        for x, status, text in [
            (.015, "no_clear_hit", "No clear hit"),
            (.225, "tentative", "Tentative / review only"),
            (.505, "strong", "Strong preliminary hit"),
            (.795, "probable", "Probable hit"),
        ]:
            numbered_point(legend, x, .45, "n", status,
                           coordinates=legend.transAxes)
            legend.text(x + .023, .45, text, va="center", fontsize=11)

        for row in panel.sort_values("global_order").to_dict("records"):
            n = int(row["global_order"])
            x = .055 + ((n - 1) % 4) * .235
            y = .155 - ((n - 1) // 4) * .056
            species, gene = row["fasta_id"].split("_", 1)
            fig.text(x, y, f"{n}  {SPECIES[species]} · {gene}", fontsize=10,
                     fontweight="bold", color="#34363d")
            group_type = "Uncharacterized OG" if row["candidate_panel"] == "charless_og" else "Characterized OG"
            fig.text(x + .011, y - .019, f"{row['orthogroup']} · {group_type}",
                     fontsize=9, color="#62656c")
        fig.text(
            .055, .013,
            "Light gray = tentative Summary signals or audit-flagged mass matches; not validated activity. Missing MS/MS, shared/blank signals, carryover,\n"
            "near-threshold areas and ambiguous identities may explain them. Original chromatograms/raw spectra were unavailable; one injection per sample.\n"
            "Gray candidates are excluded from confirmed/probable scoring: acceptor Hit@3 = 4/8 (confirmed only: 2/8). Additional products do not add enzyme hits.\n"
            "Each point shows the strongest class evidence; weaker features in an already supported class are listed in the reaction-figure review appendix.\n"
            "Exact probabilities retained; x offsets prevent overlap. Rings do not validate donors. Independent Platt probabilities do not establish cross-class calibration.",
            fontsize=8.5, color="#62656c", linespacing=1.45,
        )
    # Scatter can cause Matplotlib to refresh ticks; apply label styling last.
    plt.setp(ax.get_xticklabels(), rotation=48, ha="right", rotation_mode="anchor")
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf", "png"):
        fig.savefig(args.output_prefix.with_suffix(f".{extension}"),
                    dpi=180, facecolor="white")
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=REFERENCE / "predictions_acceptor.npz")
    parser.add_argument("--training", type=Path, default=ROOT / "data/ml/results/42b4df69afe1/predictions_acceptor.npz")
    parser.add_argument("--reference-fasta", type=Path, default=ROOT / "data/orthology/unchar_BAHD.fa")
    parser.add_argument("--panel", type=Path, default=PANEL / "frozen_8_candidate_assay_design.tsv")
    parser.add_argument("--assay-evidence", type=Path, default=ROOT / "results/assay/BAHD_assay_ranked_donor_acceptor_activities_evidence.tsv")
    parser.add_argument("--assay-workbook", type=Path, default=ROOT / "results/assay/BAHD_assay_results_combined.xlsx")
    parser.add_argument("--background", choices=("95", "100", "all", "eligible"),
                        help="Default: eligible for production, 95 for review.")
    parser.add_argument("--charless-review", type=Path,
                        default=REFERENCE / "charless_og_candidate_review.tsv")
    parser.add_argument("--characterized-review", type=Path,
                        default=PANEL / "characterized_og_candidate_review.tsv")
    parser.add_argument("--qc-baseline", type=Path, default=REFERENCE / "charless_og_candidate_review.qc_baseline.json")
    parser.add_argument("--fold-manifest", type=Path, default=ROOT / "data/structure/fold_manifest.json")
    parser.add_argument("--structures", type=Path, default=ROOT / "data/structure/returned_esmfold2_20260806")
    parser.add_argument("--production", action="store_true",
                        help="Use publication layout and binary product-detection markers.")
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument("--font-dir", type=Path, help="Arial TTF directory for the assembled manuscript figure.")
    args = parser.parse_args(argv)
    if args.background is None:
        args.background = "eligible" if args.production else "95"
    if args.output_prefix is None:
        args.output_prefix = OUT if args.background == "95" else Path(
            str(OUT) + {"100": "_qc100", "all": "_all", "eligible": "_eligible"}[args.background]
        )
        if args.production:
            args.output_prefix = Path(str(args.output_prefix) + "_production")
    return args


def main():
    args = parse_args()
    data = load_data(args)
    if args.production and args.background == "eligible":
        from plot_main_figure7 import build_figure7
        build_figure7(args, data)
        return
    ids, train_ids, matrix, stats, panel, points, audit, background = data
    if args.production:
        points["display_outcome"] = np.where(
            points.counts_as_confirmed_or_probable, "Product detected", "No product detected"
        )
    draw(args, ids, train_ids, matrix, stats, panel, points)
    points.to_csv(str(args.output_prefix) + ".points.tsv", sep="\t", index=False)
    stats.to_csv(str(args.output_prefix) + ".classes.tsv", sep="\t", index=False)
    audit_path = Path(str(args.output_prefix) + ".background.tsv")
    audit.to_csv(audit_path, sep="\t", index=False)
    manifest = {
        "layout": "production" if args.production else "review",
        "display_outcome_rule": (
            "Black: strong/probable; gray: tentative/no_clear_hit; original adjudications retained."
            if args.production else "Four detailed outcome categories with strong/probable rings."
        ),
        "reference_enzymes": len(ids), "training_enzymes_total": len(train_ids),
        "acceptor_superclasses": len(stats), "assay_points": len(points),
        "outcomes": points.outcome.value_counts().to_dict(),
        "numbering": "G1-G8 interpreted as frozen panel global_order 1-8",
        "requested_reference_count": 8911,
        "reference_count_note": "Available matched prediction archive and FASTA contain 8897, not 8911.",
        "background": background,
        "background_audit_sha256": sha256(audit_path),
        "structure_store": str(args.structures),
        "probability": "calibrated_probability, matched fixed-L33 conventional Platt",
        "training_support": "Sum of binary y_true per superclass over 337 unique training enzymes; not reaction counts.",
        "violin": "Scott Gaussian KDE reflected at 0 and 1, clipped to observed range; equal maximum widths.",
        "class_order": "Descending positive training-enzyme support; alphabetical ties",
        "outcome_source": "Summary / Enzyme overview plus missing_hit_audit/findings.tsv. Strong = workbook Confirmed; tentative includes unvalidated review mass matches.",
        "review_audit_sha256": sha256(ROOT / "results/assay/missing_hit_audit/findings.tsv"),
        "scoring": {"confirmed_or_probable_hit_at_3": "4/8", "confirmed_only_hit_at_3": "2/8",
                    "tentative_candidates_counted": False},
        "sources": {
            name: {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                   "sha256": sha256(path)}
            for name, path in vars(args).items()
            if isinstance(path, Path) and name != "output_prefix" and path.is_file()
        },
    }
    Path(str(args.output_prefix) + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in [
        "reference_enzymes", "acceptor_superclasses", "assay_points", "outcomes"
    ]}, indent=2))
    print(args.output_prefix.with_suffix(".svg"))


if __name__ == "__main__":
    main()
