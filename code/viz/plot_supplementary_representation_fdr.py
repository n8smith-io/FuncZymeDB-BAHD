#!/usr/bin/env python3
"""Calculate representation FDR from feature caches and database annotations.

conda run -n fz python code/viz/plot_supplementary_representation_fdr.py

Every invocation recomputes all statistics. Figures and saved figure values
are never inputs. Feature layers and caches come from the active model configs;
no classifier is fitted. Full-space FDR is invariant to a full PCA rotation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, normalize
import yaml

import manuscript_style as MS
import palette as P

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/ml"))
from data import assert_file_sha256, load_dataset, load_orthogroup_map
from summary_figure_stats import RES, REFERENCE
from transfer_ladder_panel import load_groups
from data import apply_group_support_floor
from features import EmbeddingCache, LayerSelector
from hierarchy import DEFAULT_SCHEMA_PATH
from structure_matrix import DETERMINISTIC_SELECTION_CONFIGS

REPRESENTATIONS = {
    "esmc600m": "ESMC-600M",
    "esmc6b": "ESMC-6B",
    "esm3_e": "ESM3 embedding",
    "esm3_fl": "ESM3 function-logit",
    "esm3_e_fl": "ESM3 embedding + function-logit",
}
# Five equally spaced plasma colors, as requested for this figure.
COLORS = dict(zip(REPRESENTATIONS,
                  P.plasma_middle_colors(len(REPRESENTATIONS), allow_unsafe=True)[::-1]))
MARKERS = {"raw": "o", "normalized": "s"}


def one_vs_rest_fdr(X, positives):
    """Squared centroid distance / summed sample-variance traces (ddof=1)."""
    X = np.asarray(X, dtype=np.float64)
    positives = np.asarray(positives, dtype=bool)
    if X.ndim != 2 or positives.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("Expected finite feature rows and an aligned binary label vector")
    n_positive = int(positives.sum())
    if min(n_positive, len(X) - n_positive) < 2:
        return np.nan
    a, b = X[positives], X[~positives]
    between = np.square(a.mean(axis=0) - b.mean(axis=0)).sum()
    within = a.var(axis=0, ddof=1).sum() + b.var(axis=0, ddof=1).sum()
    return float(between / max(float(within), 1e-12))


def summarize_labels(X, Y, names, endpoint):
    """Preserve multilabel membership; each column is independently contrasted."""
    Y = np.asarray(Y)
    if Y.shape != (len(X), len(names)) or not np.isin(Y, [0, 1]).all():
        raise ValueError("Label matrix must be binary and aligned to feature rows")
    rows = []
    for name, positive in zip(names, Y.T):
        value = one_vs_rest_fdr(X, positive)
        rows.append(dict(endpoint=endpoint, label=name, n_positive=int(positive.sum()),
                         n_negative=int(len(X) - positive.sum()), included=bool(np.isfinite(value)),
                         fdr=value))
    included = [row["fdr"] for row in rows if row["included"]]
    if not included:
        raise ValueError(f"No estimable categories for {endpoint}")
    return float(np.mean(included)), rows


def align_cache(cache, enzyme_ids, layer=None):
    if len(cache.ids) != len(set(cache.ids)):
        raise ValueError(f"Duplicate enzyme IDs in {cache.plm} cache")
    X = cache.matrix_for(enzyme_ids)
    if X.ndim == 3:
        if layer is None:
            raise ValueError(f"Layer must be declared for {cache.plm}")
        X = LayerSelector(layer).transform(X)
    elif layer is not None:
        raise ValueError(f"Layer declared for a cache without a layer axis: {cache.plm}")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError(f"Invalid features for {cache.plm}")
    return X


def load_inputs():
    """Use one pinned database and one enzyme order for every representation."""
    configs = {key: yaml.safe_load(DETERMINISTIC_SELECTION_CONFIGS[key].read_text())
               for key in REPRESENTATIONS}
    reference = configs["esmc600m"]["data"]
    for config in configs.values():
        if config["data"] != reference:
            raise ValueError("Representation configs disagree about the scientific population")
    db_path, fasta, og_path = [ROOT / reference[k] for k in ("db", "fasta", "og_db")]
    assert_file_sha256(db_path, reference["db_sha256"], label="FDR database")
    dataset = load_dataset(db_path, fasta, apply_floor=False,
                           orthogroup_map=load_orthogroup_map(og_path))
    sources = {db_path, fasta, og_path, *(DETERMINISTIC_SELECTION_CONFIGS[key] for key in configs)}
    features, provenance = {}, {}
    # Load each cache once, selecting/aligning rows before discarding its layer stack.
    selected = {}
    for key, config in configs.items():
        feature_config = config["features"]
        components = feature_config.get("components") or [feature_config]
        matrices, component_provenance = [], []
        for component in components:
            path = ROOT / component["cache"]
            layer = component.get("layer") if "components" in feature_config else config["model"]["params"].get("layer__layer")
            cache_key = (path, layer)
            if cache_key not in selected:
                print(f"Loading {path.name}, layer={layer}", flush=True)
                cache = EmbeddingCache.load(path)
                X = align_cache(cache, dataset.enzyme_ids, layer)
                selected[cache_key] = (X, cache.provenance())
                del cache
            X, cache_provenance = selected[cache_key]
            matrices.append(X)
            component_provenance.append(dict(cache=str(path.relative_to(ROOT)), selected_layer=layer,
                                             **cache_provenance))
            sources.add(path)
        features[key] = np.concatenate(matrices, axis=1) if len(matrices) > 1 else matrices[0]
        provenance[key] = dict(n_features=features[key].shape[1], components=component_provenance)
    return dataset, features, provenance, sources


def endpoint_labels(dataset, groups):
    """Donor categories are exclusive; superclass memberships may overlap."""
    donor = np.asarray(dataset.donor.Y)
    donor_names = [name.split("::", 1)[1] for name in dataset.donor.node_names]
    categories = np.array([" + ".join(name for name, present in zip(donor_names, row) if present)
                           for row in donor])
    donor_mask = donor.any(axis=1)
    category_names = sorted(set(categories[donor_mask]))
    og = np.asarray(dataset.orthogroups)
    og_mask = ~np.isin(og, ["", "NA"])
    og_names = sorted(set(og[og_mask]))
    acceptor, _ = apply_group_support_floor(dataset.acceptor, groups, min_positive_groups=2, min_negative_groups=2)
    superclass_cols = acceptor.level_mask("superclass")
    superclass = acceptor.Y[:, superclass_cols]
    superclass_mask = superclass.any(axis=1)
    superclass_names = np.array(acceptor.node_names)[superclass_cols].tolist()
    return {
        "donor": (donor_mask, np.column_stack([categories == name for name in category_names]), category_names),
        "superclass": (superclass_mask, superclass, superclass_names),
        "orthogroup": (og_mask, np.column_stack([og == name for name in og_names]), og_names),
    }


def calculate(dataset, features, groups):
    labels = endpoint_labels(dataset, groups)
    summaries, details = [], []
    for key, X in features.items():
        for scaling in MARKERS:
            # Normalize the complete concatenated E+FL vector, then standardize.
            X_input = normalize(X, norm="l2", axis=1) if scaling == "normalized" else X
            standardized = StandardScaler().fit_transform(X_input)
            for endpoint, (mask, Y, names) in labels.items():
                mean, rows = summarize_labels(standardized[mask], Y[mask], names, endpoint)
                context = dict(representation_key=key, representation=REPRESENTATIONS[key], normalization=scaling)
                summaries.append(dict(**context, endpoint=endpoint, mean_fdr=mean,
                                      n_enzymes=int(mask.sum()), n_features=X.shape[1],
                                      n_labels_total=len(names), n_labels_used=sum(r["included"] for r in rows)))
                details.extend(dict(**context, **row) for row in rows)
    return pd.DataFrame(summaries), pd.DataFrame(details), labels


def series_handle(key, marker, label=None):
    return Line2D([], [], marker=marker, ls="none", color=COLORS[key],
                  markeredgecolor="black", markeredgewidth=.6, ms=7, label=label)


def render(df, provenance, figure_number, font_dir, counts):
    MS.configure(font_dir)
    fig = plt.figure(figsize=MS.PAGE)
    for panel, (endpoint, xlabel, bottom) in enumerate([
        ("donor", "Donor-type FDR", .575), ("superclass", "Acceptor-superclass FDR", .235)
    ]):
        ax = fig.add_axes([.15, bottom, .74, .265])
        fig.text(.065, bottom + .265, "AB"[panel], fontweight="bold", fontstyle="italic", gid=f"panel-{panel}")
        for key in REPRESENTATIONS:
            for scaling, marker in MARKERS.items():
                sub = df[(df.representation_key == key) & (df.normalization == scaling)].set_index("endpoint")
                x, y = sub.loc[endpoint, "mean_fdr"], sub.loc["orthogroup", "mean_fdr"]
                ax.scatter(x, y, c=COLORS[key], marker=marker, s=65,
                           edgecolor="black", linewidth=.6, zorder=3)
        ax.set(xlabel=xlabel, ylabel="Orthogroup FDR")
        # Autoscale from computed values; never clip to the former figure limits.
        ax.margins(.13)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(color=".88", linewidth=.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [series_handle(key, "o") for key in REPRESENTATIONS]
    labels = list(REPRESENTATIONS.values())
    # Three columns: three representations, two representations plus a spacer,
    # then the two scaling keys directly alongside the representation colors.
    handles.append(Line2D([], [], ls="none", marker="none"))
    labels.append("")
    for norm, marker in MARKERS.items():
        handles.append(Line2D([], [], marker=marker, ls="none", color="white",
                              markeredgecolor="black", ms=6))
        labels.append("Raw" if norm == "raw" else "L2-normalized")
    fig.legend(handles, labels,
               loc="upper center", bbox_to_anchor=(.52, .97), ncol=3,
               frameon=False, columnspacing=1.6, handletextpad=.6)
    body = (
        f"Five representations of {counts['population']} characterized BAHD enzymes are compared using "
        "mean one-vs-rest Fisher discriminant ratios (FDR). (A) Donor-type versus orthogroup separation. "
        "(B) Acceptor-superclass versus orthogroup separation. Donor categories are aromatic only, "
        "aliphatic only, or both; superclass memberships may overlap. Enzymes without annotations "
        f"for an endpoint are excluded from its FDR calculation ({counts['donor']} donor-annotated and "
        f"{counts['superclass']} superclass-annotated enzymes). "
        f"The comparison includes {counts['donor_labels']} donor categories, {counts['superclass_labels']} "
        f"superclasses represented by positive and negative examples in at least two union groups each, and {counts['orthogroup_labels']} orthogroups. Circles show raw inputs; squares show "
        "per-enzyme L2 normalization before feature standardization. Colors identify representations. "
        "ESMC-600M and ESMC-6B use layers "
        f"{provenance['esmc600m']['components'][0]['selected_layer']} and "
        f"{provenance['esmc6b']['components'][0]['selected_layer']}, respectively. "
        "ESM3 uses final embeddings and function logits conditioned on sequence and structure; "
        "the combined representation concatenates both before normalization. Higher FDR indicates "
        "greater separation; these descriptive values do not measure classifier performance."
    )
    caption = MS.caption(fig, figure_number, "Feature separation by donor type, acceptor superclass, and orthogroup", body, top=1.85)
    return fig, caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/manuscript_figures/supplementary_figure2.pdf")
    parser.add_argument("--figure-number", default="S2")
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()
    dataset, features, provenance, sources = load_inputs()
    groups = load_groups(RES / REFERENCE / "groups.tsv", dataset.enzyme_ids)
    df, details, labels = calculate(dataset, features, groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, table in (("_values.tsv", df), ("_per_label.tsv", details)):
        table.to_csv(args.output.with_name(args.output.stem + suffix), sep="\t", index=False)
    membership = pd.DataFrame(dict(enzyme_id=dataset.enzyme_ids, orthogroup=dataset.orthogroups))
    for endpoint, (mask, Y, names) in labels.items():
        membership[endpoint + "_annotated"] = mask
        for j, name in enumerate(names):
            membership[endpoint + "::" + name] = Y[:, j]
    membership.to_csv(args.output.with_name(args.output.stem + "_membership.tsv"), sep="\t", index=False)
    counts = {"population": dataset.n}
    for endpoint in labels:
        row = df[df.endpoint == endpoint].iloc[0]
        counts[endpoint] = int(row.n_enzymes)
        counts[endpoint + "_labels"] = int(row.n_labels_used)
    metadata = dict(value_origin="Recomputed from feature caches and database annotations on every invocation",
                    dataset=dataset.provenance(), representations=provenance, counts=counts,
                    representation_colors=COLORS, color_sampling="Five equally spaced interior plasma positions, reversed",
                    definition="Squared centroid distance / sum of within-group sample variance traces (ddof=1)",
                    aggregation="Unweighted mean over categories with >=2 positives and >=2 negatives",
                    preprocessing="Per-row L2 when indicated, then per-feature StandardScaler on the common enzyme population",
                    pca="Not needed: a complete orthogonal PCA rotation preserves centroid distances and covariance traces",
                    missing_annotations="Exclude unannotated enzymes separately for each endpoint",
                    classifier_fitting=False)
    fig, caption = render(df, provenance, args.figure_number, args.font_dir, counts)
    sources.update([RES / REFERENCE / "groups.tsv", Path(__file__), ROOT / "code/viz/manuscript_style.py", ROOT / "code/viz/palette.py",
                    ROOT / "code/ml/data.py", ROOT / "code/ml/features.py", ROOT / "code/ml/hierarchy.py",
                    ROOT / "code/ml/structure_matrix.py", Path(DEFAULT_SCHEMA_PATH)])
    MS.save(fig, args.output, metadata, caption, sources=sorted(sources))


if __name__ == "__main__":
    main()
