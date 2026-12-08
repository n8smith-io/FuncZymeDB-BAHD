#!/usr/bin/env python3
"""Render the separate preliminary species-score analysis (S12 and File 9).

Read the saved numeric logistic deployment and curated taxonomic topology to
produce the species-level report and accompanying workbook. This analysis is
not included in the primary eleven-supplement submission bundle.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path

from Bio import Phylo
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from manuscript_supplements import finish_analysis_book
import manuscript_style as style
import palette
import plot_taxonomic_coverage_tree as taxonomy
import plot_unchar_species_prediction_coverage as coverage


ROOT = style.ROOT
DB = ROOT / "data/database/BAHDv8.pfam.og.json"
TRAIN_FASTA = ROOT / "data/database/BAHDv8.pfam.fa"
REFERENCE = ROOT / "data/orthology/unchar_BAHD.fa"
LINEAGES = ROOT / "data/orthology/BAHDv8_species_lineages.tsv"
DEPLOYMENT = ROOT / coverage.DEPLOYMENT_DIR
TREE_SOURCE = style.INPUTS / "species_activation_phylogeny.json"
TASKS = ("donor", "acceptor")
QUANTILES = (.1, .5, .9)
DRAWS = 9999
SEED = 104
COLORS = palette.plasma_middle_colors(2)
SCORE_FIELDS = {"raw": "raw_probability", "calibrated": "calibrated_probability"}


def read_json(path):
    return json.loads(path.read_text())


def validate_hash(path, expected):
    if coverage.source_record(path)["sha256"] != expected:
        raise ValueError(f"Unexpected checksum for {path}")


def load_inputs():
    manifest = read_json(DEPLOYMENT / "deployment_manifest.json")
    hashes = manifest["training_data"]
    validate_hash(DB, hashes["database_sha256"])
    validate_hash(TRAIN_FASTA, hashes["fasta_sha256"])
    db = read_json(DB)["enzymes"]
    train_sequences = coverage.read_fasta(TRAIN_FASTA)
    train_ids = set(train_sequences) & db.keys()
    source_run = ROOT / "data/ml/eval/bounded_global_lr" / manifest["source_run"]["config_hash"]
    validate_hash(source_run / "manifest.json", manifest["source_run"]["manifest_sha256"])
    for task in TASKS:
        with np.load(source_run / f"predictions_{task}.npz", allow_pickle=True) as artifact:
            fit_ids = artifact["enzyme_ids"].tolist()
        if set(fit_ids) != train_ids or len(fit_ids) != hashes["n_characterized"]:
            raise ValueError(f"Unexpected training roster for {task}")

    code_to_name, _ = coverage.load_species_mappings(LINEAGES)
    characterized = coverage.load_characterized_sequences(DB, TRAIN_FASTA)
    train_names = Counter(coverage.canonical_species(db[key]["organism"]) for key in train_ids)
    sequences = coverage.read_fasta(REFERENCE)
    reference = manifest["reference_scoring"]
    validate_hash(REFERENCE, reference["cache_provenance"]["shared_shard_provenance"]["source_fasta_sha256"])
    _, _, codes = coverage.load_unchar_sequences(sequences, code_to_name)

    # Collapse exact duplicates within species. A characterized match takes precedence.
    retained = {}
    for fasta_id in sorted(sequences):
        species = code_to_name[fasta_id.split("_", 1)[0]]
        sequence = sequences[fasta_id]
        if sequence not in characterized.get(species, ()):
            retained.setdefault((species, sequence), fasta_id)
    ids_by_species = {}
    for (species, _), fasta_id in retained.items():
        ids_by_species.setdefault(species, []).append(fasta_id)
    names = sorted(ids_by_species)
    lineages = taxonomy.load_lineages(LINEAGES)
    lineage_by_name = {coverage.canonical_species(n): row for n, row in lineages.items()}
    species = pd.DataFrame({
        "species": names,
        "species_code": [codes[n] for n in names],
        "order": [lineage_by_name[n]["ORDER"] for n in names],
        "family": [lineage_by_name[n]["FAMILY"] for n in names],
        "n_reference_sequences": [len(ids_by_species[n]) for n in names],
        "n_training_enzymes": [train_names[n] for n in names],
    })
    species["in_training"] = species["n_training_enzymes"] > 0

    labels, scores = {}, {}
    for task in TASKS:
        record = reference["predictions"][task]
        path = DEPLOYMENT / record["path"]
        validate_hash(path, record["sha256"])
        with np.load(path, allow_pickle=False) as data:
            rows = {name: i for i, name in enumerate(data["reference_ids"])}
            if set(rows) != sequences.keys() or len(rows) != len(data["reference_ids"]):
                raise ValueError(f"Unexpected reference score roster for {task}")
            labels[task] = data["node_names"].tolist()
            indices = [[rows[key] for key in ids_by_species[n]] for n in names]
            for kind, field in SCORE_FIELDS.items():
                matrix = data[field]
                if not (np.isfinite(matrix).all() and ((0 <= matrix) & (matrix <= 1)).all()):
                    raise ValueError(f"Invalid {kind} scores for {task}")
                scores[task, kind] = [matrix[index] for index in indices]

    stats, paths, unresolved = taxonomy.summarise(taxonomy.load_enzyme_counts(DB), lineages)
    if unresolved:
        raise ValueError(f"Unresolved database organisms: {unresolved}")
    return species, labels, scores, stats, paths, lineages


def phylogenetic_distances(species, topology):
    matches = topology["species_ott"]
    tree = Phylo.read(io.StringIO(topology["newick"]), "newick")
    leaves = {tip.name: tip for tip in tree.get_terminals()}
    expected = {f"ott{i}" for name, i in matches.items() if name not in topology["excluded"]}
    if set(leaves) != expected or set(matches) != set(species.species):
        raise ValueError("Unexpected terms in the induced species tree")
    leaves_by_species = {name: leaves[f"ott{i}"] for name, i in matches.items() if f"ott{i}" in leaves}
    indices = np.flatnonzero(species.species.isin(leaves_by_species))
    tips = [leaves_by_species[species.species.iat[i]] for i in indices]
    if len(tips) != len(leaves):
        raise ValueError("Tree tips differ from prediction cohort")
    heights = {}

    def count_tips(node):
        n = sum(map(count_tips, node.clades)) if node.clades else 1
        heights[node] = (n - 1) / (len(tips) - 1)
        return n

    count_tips(tree.root)
    parent = {child: node for node in tree.find_clades() for child in node.clades}
    paths = [{ancestor for ancestor in tree.get_path(tip)} | {tree.root} for tip in tips]
    matrix = np.zeros((len(tips), len(tips)))
    for i in range(len(tips)):
        for j in range(i):
            ancestor = tips[j]
            while ancestor not in paths[i]:
                ancestor = parent[ancestor]
            matrix[i, j] = matrix[j, i] = heights[ancestor]
    species["open_tree_ott_id"] = species.species.map(matches).astype("Int64")
    species["in_phylogenetic_test"] = species.species.isin(leaves_by_species)
    return indices, matrix


def shuffle_indices(block_values):
    groups = {}
    for i, block in enumerate(block_values):
        groups.setdefault(block, []).append(i)
    rng = np.random.default_rng(SEED)
    indices = np.tile(np.arange(len(block_values)), (DRAWS, 1))
    for group in groups.values():
        if len(group) > 1:
            order = rng.random((DRAWS, len(group))).argsort(axis=1)
            indices[:, group] = np.asarray(group)[order]
    return indices


def permutation_p(observed, null, *, two_sided=False):
    if two_sided:
        observed, null = abs(observed), abs(null)
    return (1 + np.count_nonzero(null >= observed - 1e-12)) / (len(null) + 1)


def activation_contrast(means, status, groups, adjusted):
    blocks = list(pd.unique(groups))
    centered_status = status.astype(float)
    mixed_groups = 0
    mixed_species = 0
    for block in blocks:
        mask = groups == block
        mixed = np.unique(status[mask]).size > 1
        if mixed:
            mixed_groups += 1
            mixed_species += mask.sum()
        centered_status[mask] -= status[mask].mean()
    weights = centered_status / (centered_status @ centered_status)
    observed = weights @ means
    null = means[adjusted] @ weights
    return observed, permutation_p(observed, null, two_sided=True), mixed_groups, mixed_species


def profile_signal(profiles, tree_distances, permutations):
    # Rank each label–quantile feature so rare-label scales do not dominate.
    score_distances = squareform(pdist(rankdata(profiles, axis=0), metric="euclidean"))
    triangular = np.triu_indices_from(score_distances, 1)
    phylo = rankdata(tree_distances[triangular])
    signal = rankdata(score_distances[triangular])
    phylo -= phylo.mean()
    signal -= signal.mean()
    denominator = np.linalg.norm(phylo) * np.linalg.norm(signal)
    rank_matrix = np.zeros_like(score_distances)
    rank_matrix[triangular] = signal
    rank_matrix += rank_matrix.T.copy()
    observed = phylo @ signal / denominator
    null = np.concatenate([
        (rank_matrix[block[:, triangular[0]], block[:, triangular[1]]] @ phylo) / denominator
        for block in np.array_split(permutations, 20)
    ])
    return observed, permutation_p(observed, null)


def holm_adjust(p_values):
    values = np.asarray(p_values)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def analyze(species, labels, scores, phylo_indices, tree_distances):
    status = species.in_training.to_numpy()
    # Use the same randomizations for both tasks and both score conventions.
    orders = species.order.where(species.order != "NA", species.species).to_numpy()
    adjusted = shuffle_indices(orders)
    unrestricted = shuffle_indices(np.zeros(len(species)))
    phylo_permutations = shuffle_indices(status[phylo_indices])
    profile_rows, tests, curves = [], [], []
    grid = np.unique(np.r_[0, np.logspace(-6, -1, 181), np.linspace(.1, .9, 181),
                           1 - np.logspace(-6, -1, 181), 1])
    for (task, kind), matrices in scores.items():
        means = np.array([matrix.mean() for matrix in matrices])
        species[f"{task}_{kind}_mean"] = means
        species[f"{task}_{kind}_median"] = [np.median(matrix) for matrix in matrices]
        profiles = np.array([np.quantile(matrix, QUANTILES, axis=0).T for matrix in matrices])
        for name, matrix, quantiles in zip(species.species, matrices, profiles):
            for label, mean, (q10, q50, q90) in zip(labels[task], matrix.mean(axis=0), quantiles):
                profile_rows.append((task, kind, name, label, mean, q10, q50, q90))

        unadjusted = means[status].mean() - means[~status].mean()
        randomized = means[unrestricted]
        global_null = randomized[:, status].mean(axis=1) - randomized[:, ~status].mean(axis=1)
        estimate, p_order, n_orders, n_mixed = activation_contrast(means, status, orders, adjusted)
        rho, p_phylo = profile_signal(profiles[phylo_indices].reshape(len(phylo_indices), -1),
                                      tree_distances, phylo_permutations)
        for test, stat, p, n in [
            ("Training status, unadjusted", unadjusted,
             permutation_p(unadjusted, global_null, two_sided=True), len(means)),
            ("Training status, within orders", estimate, p_order, n_mixed),
            ("Phylogenetic score-profile similarity", rho, p_phylo, len(phylo_indices)),
        ]:
            tests.append(dict(task=task, score=kind, test=test, statistic=stat,
                              nominal_p=p, species_tested=n,
                              mixed_orders=n_orders if test.endswith("within orders") else None,
                              mean_with_training=means[status].mean(),
                              mean_without_training=means[~status].mean(),
                              n_labels=len(labels[task])))
        for in_training in (False, True):
            selected = [np.sort(matrix.ravel()) for matrix, present in zip(matrices, status)
                        if present == in_training]
            cdf = np.mean([np.searchsorted(x, grid, side="right") / x.size for x in selected], axis=0)
            curves.extend((task, kind, in_training, x, y) for x, y in zip(grid, cdf))
    tests = pd.DataFrame(tests)
    primary = (tests.score == "raw") & (tests.test != "Training status, unadjusted")
    tests.loc[primary, "holm_p"] = holm_adjust(tests.loc[primary, "nominal_p"])
    profile = pd.DataFrame(profile_rows, columns=["task", "score", "species", "label", "mean", "q10", "median", "q90"])
    cdf = pd.DataFrame(curves, columns=["task", "score", "in_training", "activation", "fraction_at_or_below"])
    return tests, profile, cdf


def clade_counts(stats, paths):
    root = taxonomy.build_tree(paths)
    tips = taxonomy.assign_positions(root)
    rows = []
    for tip in tips:
        row = stats[tip.name]
        rows.append({
            "terminal_clade": tip.name,
            "lineage": " > ".join(next(path for path in paths if path[-1] == tip.name)),
            "species_listed": row["available"],
            "species_with_curated_entry": row["sampled"],
            "curated_bahd_entries": row["enzymes"],
            "solanaceae_entries": row["families"]["Solanaceae"],
        })
    return root, tips, pd.DataFrame(rows)


def add_axes(fig, left, bottom, width, height):
    return fig.add_axes([left / style.PAGE[0], bottom / style.PAGE[1],
                         width / style.PAGE[0], height / style.PAGE[1]])


def figure_text(fig, left, bottom, value, **kwargs):
    return fig.text(left / style.PAGE[0], bottom / style.PAGE[1], value, **kwargs)


def panel_heading(fig, letter, x, y, heading):
    figure_text(fig, x, y, letter, gid=f"panel-{letter}",
                fontweight="bold", fontstyle="italic", va="baseline")
    figure_text(fig, x + .35, y + .015, heading, fontweight="bold", va="baseline")


def draw_cladogram(ax, root, tips, labels_x):
    # Align the terminal names with both count tracks and show the major forks.
    names = {"Dicots": "Eudicots", "Dicots (unplaced)": "Eudicots, unplaced",
             "Chlorophyta": "Chlorophyta (green algae)",
             "Charophyta": "Charophyta (green algae)", "Polypodiophyta": "Polypodiophyta (ferns)"}
    internal_labels = {"Viridiplantae", "Embryophytes", "Tracheophytes",
                       "Angiosperms", "Monocots", "Dicots", "Asterids", "Rosids"}

    def draw_node(node):
        if node.is_tip:
            ax.plot([node.depth, labels_x - .16], [node.y, node.y], color="#909090",
                    lw=.55, ls=(0, (1, 2)))
            ax.text(labels_x, node.y, names.get(node.name, taxonomy.display(node.name)), va="center")
            return
        children = node.ordered_children()
        ax.plot([node.depth, node.depth], [children[0].y, children[-1].y],
                color=palette.MUTED_INK, lw=.7)
        for child in children:
            ax.plot([node.depth, child.depth], [child.y, child.y], color=palette.MUTED_INK, lw=.7)
            draw_node(child)
        if node.name in internal_labels:
            ax.text(node.depth - .30, node.y, names.get(node.name, node.name),
                    ha="center", va="center", rotation=90, color=palette.MUTED_INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.06))

    draw_node(root)
    ax.set(xlim=(-.2, labels_x + 5.5), ylim=(len(tips) - .35, -.65))
    ax.axis("off")


def draw_counts(ax, totals, ticks, *, characterized=None):
    rows = np.arange(len(totals))
    color = palette.NEUTRAL_GREY if characterized is not None else palette.MUTED_INK
    ax.barh(rows, totals, color=color, height=.55)
    if characterized is not None:
        ax.barh(rows, characterized, color=COLORS[0], height=.55)
    for i, n in enumerate(totals):
        value = f"{characterized[i]}/{n}" if characterized is not None else str(n)
        ax.text(1.035, i, value, transform=ax.get_yaxis_transform(), va="center")
    ax.set(xlim=(0, max(totals) * 1.025), ylim=(len(totals) - .35, -.65),
           xticks=ticks, yticks=[])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E6E6E6", linewidth=.6)


def draw_activation(fig, x, task, tests, cdf):
    raw = tests[(tests.task == task) & (tests.score == "raw")].set_index("test")
    n_labels = raw.n_labels.iloc[0]
    letter = "B" if task == "donor" else "C"
    panel_heading(fig, letter, x, 5.15, f"{task.capitalize()} activations ({n_labels} labels)")
    ax = add_axes(fig, x + .42, 2.88, 3.06, 1.98)
    for present, color, linestyle in zip((True, False), COLORS, ("-", "--")):
        curve = cdf[(cdf.task == task) & (cdf.score == "raw") & (cdf.in_training == present)]
        curve = curve[(curve.activation > 0) & (curve.activation < 1)]
        ax.plot(curve.activation, curve.fraction_at_or_below, lw=1.2, color=color, ls=linestyle)
    ticks = [.001, .01, .1, .5, .9, .99, .999]
    ax.set_xscale("logit")
    ax.set(xlim=(.0007, .9994), ylim=(0, 1.01), yticks=[0, .25, .5, .75, 1],
           xlabel="Raw logistic score", ylabel="Cumulative fraction")
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.minorticks_off()
    ax.tick_params(length=2, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E6E6E6", linewidth=.6)
    contrast = raw.loc["Training status, within orders"]
    phylo = raw.loc["Phylogenetic score-profile similarity"]
    figure_text(fig, x + .42, 2.35,
                f"Within-order difference {contrast.statistic:+.4f}  (P = {contrast.holm_p:.2f})")
    figure_text(fig, x + .42, 2.17,
                f"Phylogenetic ρ = {phylo.statistic:.2f}  (P = {phylo.holm_p:.4f})")


def representation_summary(lineages, clades):
    n_species = len(lineages)
    eudicots = sum(row["CLADE3"] == "Dicots" for row in lineages.values())
    asterids = sum(row["CLADE2"] == "Asterids" for row in lineages.values())
    sol_species = sum(row["FAMILY"] == "Solanaceae" for row in lineages.values())
    sol_entries = clades.solanaceae_entries.sum()
    n_entries = clades.curated_bahd_entries.sum()
    return (f"Eudicots comprise {eudicots}/{n_species} species ({eudicots/n_species:.0%}), including {asterids} asterids. "
            f"Solanaceae comprise {sol_species}/{n_species} species ({sol_species/n_species:.0%}) "
            f"and {sol_entries}/{n_entries} curated entries ({sol_entries/n_entries:.0%}).")


def render(path, root, tips, clades, species, cdf, tests, topology, representation):
    style.configure()
    fig = style.plt.figure(figsize=style.PAGE)
    panel_heading(fig, "A", .35, 10.48, "Taxonomic representation and BAHD characterization")
    figure_text(fig, .70, 10.30, style.wrap_text(fig, representation, 7.12),
                va="top", linespacing=1.18)
    tree = add_axes(fig, .68, 5.69, 3.16, 4.11)
    sp = add_axes(fig, 4.06, 5.69, 1.54, 4.11)
    enzymes = add_axes(fig, 6.33, 5.69, 1.44, 4.11)
    figure_text(fig, .68, 9.92, "Plant taxonomy", fontweight="bold")
    figure_text(fig, 4.06, 9.92, "Species with entry / listed", fontweight="bold")
    figure_text(fig, 6.33, 9.92, "Curated BAHD entries", fontweight="bold")
    max_depth = max(p.count(" > ") for p in clades.lineage)
    draw_cladogram(tree, root, tips, labels_x=max_depth + .18)
    draw_counts(sp, clades.species_listed, [0, 20, 40, 60],
                characterized=clades.species_with_curated_entry)
    draw_counts(enzymes, clades.curated_bahd_entries, [0, 50, 100, 150])

    counts = species.in_training.value_counts()
    fig.legend(handles=[
        Line2D([0], [0], color=color, ls=ls, lw=1.3, label=label)
        for color, ls, label in [
            (COLORS[0], "-", f"With a training enzyme ({counts[True]} species)"),
            (COLORS[1], "--", f"Without a training enzyme ({counts[False]} species)"),
        ]
    ], loc="center", bbox_to_anchor=(.5, 5.39 / 11), ncol=2, frameon=False,
       handlelength=2.4, columnspacing=2.4)
    for x, task in zip((.35, 4.31), TASKS):
        draw_activation(fig, x, task, tests, cdf)

    adjusted = tests.loc[tests.test == "Training status, within orders"].iloc[0]
    phylo = tests.loc[tests.test == "Phylogenetic score-profile similarity"].iloc[0]
    caption = style.caption(
        fig, "S12", "Taxonomic coverage and FuncPred-AI score distributions across plant species",
        "(A) The cladogram follows Supplementary File 4B. Tips are the deepest resolved clades. "
        "Purple bars show species with curated BAHD entries and the full bars show all listed species. "
        "(B, C) Raw logistic scores are pooled across exported labels and uncharacterized reference sequences. "
        f"The {species.n_reference_sequences.sum():,} unique within-species sequences contribute to species-weighted cumulative distributions. "
        "The training-status difference is the mean-score coefficient for training presence with order fixed effects "
        f"and permutations within orders ({adjusted.species_tested} species in {int(adjusted.mixed_orders)} mixed orders). "
        "Phylogenetic ρ is a Spearman Mantel correlation between species-tree distances and distances between label-wise "
        f"score quantile profiles, with permutations within training-status groups ({phylo.species_tested} species). "
        f"The species tree uses Open Tree of Life {topology['synth_id']} topology with Grafen heights. "
        "Shown P values are Holm-adjusted across both tests and both tasks. Supplementary File 9 gives the score summaries and test details.",
        top=1.84,
    )
    metadata = {"figure": 11, "n_reference_species": len(species),
                "n_reference_sequences": int(species.n_reference_sequences.sum()),
                "n_training_species": int(counts[True]),
                "phylogeny": topology["synth_id"], "permutations": DRAWS, "seed": SEED}
    sources = [Path(__file__), Path(style.__file__), Path(palette.__file__), Path(taxonomy.__file__),
               Path(coverage.__file__), DB, TRAIN_FASTA, REFERENCE, LINEAGES, TREE_SOURCE,
               DEPLOYMENT / "deployment_manifest.json",
               *(DEPLOYMENT / f"predictions_{task}.npz" for task in TASKS)]
    style.save(fig, path, metadata, caption, sources=sources)


def write_workbook(path, clades, species, tests, profile, cdf, topology):
    frame = profile.merge(species[["species", "in_training"]], on="species", validate="many_to_one")
    label_effects = (frame.groupby(["task", "score", "label", "in_training"])["mean"].mean()
                     .unstack().rename(columns={False: "mean_without_training", True: "mean_with_training"})
                     .reset_index())
    label_effects["difference"] = label_effects.mean_with_training - label_effects.mean_without_training

    sheets = {
        "9A_Taxonomic_coverage": clades,
        "9B_Reference_species": species,
        "9C_Permutation_tests": tests,
        "9D_Label_profiles": profile,
        "9E_Label_differences": label_effects,
        "9F_Cumulative_curves": cdf,
    }
    calculations = [
        ("Deployment", "ESMC-600M layer 33 logistic regression, C = 0.1. Corrected Platt release 56f957c2c612_corrected_platt_42b4df69afe1."),
        ("Training status", "Presence of at least one enzyme from the 337-sequence final LR fit, matched to its curated organism."),
        ("Reference set", "All 8,897 scored uncharacterized reference IDs before deduplication. Exact amino acid sequences were collapsed within species, with characterized matches taking precedence."),
        ("Activation", "Raw activation is the sigmoid of the LR decision function. The 2 donor and 55 acceptor nodes are all labels exported by the pinned deployment. Calibrated scores are included as a sensitivity check."),
        ("Pooled mean", "Mean across sequences and exported labels within each species. The unadjusted coefficient is the difference of species means between statuses. The adjusted coefficient comes from order fixed effects, using only mixed-status orders."),
        ("Phylogenetic profile", "Rank each label × quantile feature across species, then use Euclidean distance between profiles. Compare to species cophenetic distances using a Spearman Mantel correlation."),
        ("Permutation inference", f"{DRAWS:,} randomizations (PCG64 seed {SEED}) with a plus-one P value. Training-status mean tests are two-sided and randomize species scores globally or within each taxonomic order. Species with unknown order receive singleton strata. The positive phylogenetic test permutes species profiles within training-status groups."),
        ("Species tree", f"Open Tree of Life {topology['synth_id']} in Open Tree Taxonomy {topology['taxonomy_version']}. Internal-node height equals (number of descendant analysis tips − 1) / (total analysis tips − 1). Distance is the height of the last common ancestor, equivalent to half the Grafen patristic distance."),
        ("Tree interpretation", "Node heights are based on topology. Results measure phylogenetic structure in model scores. Experimental validation would be needed to assess prediction reliability across lineages."),
        ("Synthesis reference", topology["synthesis_reference"]),
        ("Subtree API", topology["tree_documentation"]),
        ("Tree Newick (OTT IDs)", topology["newick"]),
    ]
    for name, reason in topology["excluded"].items():
        calculations.append((f"Tree exclusion: {name}", reason + " Retained in the training-status comparison."))
    calculations.extend((f"Tree match: {name}", reason) for name, reason in topology["reconciliation"].items())
    sheets["9G_Calculations"] = pd.DataFrame(calculations, columns=["item", "detail"])

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, data in sheets.items():
            data.to_excel(writer, sheet_name=name, index=False)
        finish_analysis_book(writer.book, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    preliminary = ROOT / "scratch/preliminary_species_activation"
    parser.add_argument("--figure", type=Path, default=preliminary / "supplementary_figure12.pdf")
    parser.add_argument("--workbook", type=Path,
                        default=preliminary / "Supp_File_9_species_and_activations.xlsx")
    args = parser.parse_args()
    species, labels, scores, stats, paths, lineages = load_inputs()
    topology = read_json(TREE_SOURCE)
    indices, distances = phylogenetic_distances(species, topology)
    tests, profile, cdf = analyze(species, labels, scores, indices, distances)
    root, tips, clades = clade_counts(stats, paths)
    representation = representation_summary(lineages, clades)
    render(args.figure, root, tips, clades, species, cdf, tests, topology, representation)
    write_workbook(args.workbook, clades, species, tests, profile, cdf, topology)
    print(f"Wrote {style.source_name(args.workbook)}")


if __name__ == "__main__":
    main()
