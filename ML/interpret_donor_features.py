#!/usr/bin/env python3
"""
interpret_donor_features.py

Given cached mean‐pooled embeddings (260‐dim) and labels,
this script performs PCA, computes feature‐importance, and outputs:

  1) PCA PC1 vs PC2 scatter colored by donor category and orthologous group.
  2) Top‐10 hidden‐feature indices from PC1 loadings.
  3) Permutation feature importance on the L1 and L2 logistic models.
  4) JSON summary of ranking (PCA, L1 and L2 permutation, L1 and L2 coefficients).
  5) (Optionally) per‐residue salience for selected features & enzymes.

Usage:
    python ML/interpret_donor_features.py \
        --cache_file ML/cache.pt \
        --model_dir ML/training_results \
        --results_dir ML/interpret_results \
        --db BAHDv5.pfam.og.structure.json \
        --structures_dir structure/structures/

    Note: model_dir must contain the following models:
        mp_logistic_l2_model_aromatic.pkl
        mp_logistic_l2_model_aliphatic.pkl
        mp_logistic_l1_model_aromatic.pkl
        mp_logistic_l1_model_aliphatic.pkl

Models should be named:
  mp_logistic_l2_model_aromatic.pkl
  mp_logistic_l2_model_aliphatic.pkl
  mp_logistic_l1_model_aromatic.pkl
  mp_logistic_l1_model_aliphatic.pkl
"""

import os
import json
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
# Additional analysis imports
from scipy.stats import pearsonr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_curve, auc, precision_recall_curve

# ===== Plot styling configuration =====
PCA_FIGSIZE = (7, 6)
PCA_ALPHA = 0.75
PCA_EDGECOLOR = "k"
PCA_LINEWIDTHS = 0.3
PCA_LEGEND_KWARGS = dict(title="Donor Type", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small", ncol=1)
OG_LEGEND_KWARGS = dict(title="OG",       bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small", ncol=1)

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler


####### Argument parsing #######

def parse_args():
    p = argparse.ArgumentParser(
        description="Interpretability analysis on mean‐pooled donor‐classifier embeddings."
    )
    p.add_argument(
        "--cache_file",
        required=True,
        help="Path to cached tensors (X_mean [N×260], X_lc, y_arom, y_alip, fasta_list)."
    )
    p.add_argument(
        "--model_dir",
        required=True,
        help="Directory containing trained mp_logistic_model_aromatic.pkl and mp_logistic_model_aliphatic.pkl"
    )
    p.add_argument(
        "--db",
        required=True,
        help="Path to combined JSON (for per‐residue salience, if used)."
    )
    p.add_argument(
        "--structures_dir",
        required=True,
        help="Top‐level 'structure/structures' folder (for loading raw logits, if per‐residue)."
    )
    p.add_argument(
        "--results_dir",
        required=True,
        help="Where to save PCA plots, JSON summary, and any residue‐level data."
    )
    return p.parse_args()


####### 1) Load cache & models #######

def load_cached_tensors(cache_file):
    """
    Expecting torch.save with keys: 'X_mean', 'X_lc', 'y_arom', 'y_alip', 'fasta_list', 'og_labels'.
    Returns X_mean_np [N×260], y_ar_np [N], y_al_np [N], fasta_list, og_labels.
    """
    cached = torch.load(cache_file)
    required = {"X_mean", "y_arom", "y_alip", "fasta_list", "og_labels"}
    if not required.issubset(cached.keys()):
        missing = required - set(cached.keys())
        raise KeyError(f"Cache missing keys: {missing}")
    X_mean = cached["X_mean"].cpu().numpy()     # shape [N, 260]
    y_ar = cached["y_arom"].cpu().numpy().astype(int)   # [N]
    y_al = cached["y_alip"].cpu().numpy().astype(int)   # [N]
    fasta_list = cached["fasta_list"]
    og_labels = cached["og_labels"]
    return X_mean, y_ar, y_al, fasta_list, og_labels


def load_trained_models(model_dir):
    """
    Load the final MP‐Logistic (L2) and L1 models for aromatic & aliphatic tasks.
    Returns four sklearn logistic objects: lr_ar_l2, lr_al_l2, lr_ar_l1, lr_al_l1.
    """
    import pickle

    path_ar_l2 = os.path.join(model_dir, "mp_logistic_l2_model_aromatic.pkl")
    path_al_l2 = os.path.join(model_dir, "mp_logistic_l2_model_aliphatic.pkl")
    path_ar_l1 = os.path.join(model_dir, "mp_logistic_l1_model_aromatic.pkl")
    path_al_l1 = os.path.join(model_dir, "mp_logistic_l1_model_aliphatic.pkl")
    for path in [path_ar_l2, path_al_l2, path_ar_l1, path_al_l1]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Expected model file {path} in model_dir")
    with open(path_ar_l2, "rb") as f:
        lr_ar_l2 = pickle.load(f)
    with open(path_al_l2, "rb") as f:
        lr_al_l2 = pickle.load(f)
    with open(path_ar_l1, "rb") as f:
        lr_ar_l1 = pickle.load(f)
    with open(path_al_l1, "rb") as f:
        lr_al_l1 = pickle.load(f)
    return lr_ar_l2, lr_al_l2, lr_ar_l1, lr_al_l1


####### 2) PCA on mean‐pooled embeddings #######

def run_pca_and_plot(X_mean, y_ar, y_al, results_dir, model_dir):
    """
    - Standardize X_mean
    - Fit PCA (keep first 10 components)
    - Plot PC1 vs PC2 colored by "category"
    - Return pca object (with components_ and explained_variance_).
    """
    os.makedirs(results_dir, exist_ok=True)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_mean)  # zero‐mean, unit‐variance before PCA

    pca = PCA(n_components=10, random_state=42)
    X_pca = pca.fit_transform(X_std)      # [N, 10]

    # Build "category" strings
    categories = []
    for a, b in zip(y_ar, y_al):
        if a == 1 and b == 1:
            categories.append("both")
        elif a == 1:
            categories.append("aromatic")
        elif b == 1:
            categories.append("aliphatic")
        else:
            categories.append("none")
    df = pd.DataFrame({
        "pc1": X_pca[:, 0],
        "pc2": X_pca[:, 1],
        "category": categories
    })

    # Exclude 'none' in the original PCA plot
    df = df[df["category"] != "none"]

    # Scatter plot PC1 vs PC2
    color_map = {"aromatic": "magenta", "aliphatic": "cyan", "both": "yellow", "none": "gray"}
    plt.figure(figsize=PCA_FIGSIZE)
    for cat, color in color_map.items():
        mask = df["category"] == cat
        plt.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            label=cat, c=color, alpha=PCA_ALPHA, edgecolor=PCA_EDGECOLOR, linewidths=PCA_LINEWIDTHS
        )

    # Draw decision boundaries for L2 models (corrected for standardization)
    lr_ar_l2, lr_al_l2, *_ = load_trained_models(model_dir)
    # Get raw weights and intercepts
    w_ar_raw = lr_ar_l2.coef_.flatten()
    w_al_raw = lr_al_l2.coef_.flatten()
    b_ar_raw = lr_ar_l2.intercept_[0]
    b_al_raw = lr_al_l2.intercept_[0]
    # Adjust weights and intercept for standardized space: X_std = (X - mean)/scale
    scale = scaler.scale_
    mean = scaler.mean_
    w_ar = w_ar_raw * scale
    w_al = w_al_raw * scale
    b_ar = b_ar_raw + np.dot(w_ar_raw, mean)
    b_al = b_al_raw + np.dot(w_al_raw, mean)
    # Project corrected weights into PC1/PC2 space
    w2d_ar = pca.components_[:2].dot(w_ar)
    w2d_al = pca.components_[:2].dot(w_al)
    # Get axis limits and plot lines
    x_min, x_max = plt.xlim()
    xs = np.linspace(x_min, x_max, 100)
    ys_ar = (-b_ar - w2d_ar[0]*xs) / w2d_ar[1]
    ys_al = (-b_al - w2d_al[0]*xs) / w2d_al[1]
    plt.plot(xs, ys_ar, '--', color='magenta')
    plt.plot(xs, ys_al, '--', color='cyan')

    # Rescale y-axis to tightly fit the data's PC2 range with padding
    ymin, ymax = df["pc2"].min(), df["pc2"].max()
    pad = (ymax - ymin) * 0.05
    plt.ylim(ymin - pad, ymax + pad)

    # Force PC1 axis from -30 to +40 with specific ticks
    plt.xlim(-30, 40)
    plt.xticks([-20, 0, 20, 40])

    plt.title("Donor Type PCA of BAHD Function Embeddings")
    plt.xlabel("PC 1 (%.1f%% var)" % (100 * pca.explained_variance_ratio_[0]))
    plt.ylabel("PC 2 (%.1f%% var)" % (100 * pca.explained_variance_ratio_[1]))
    plt.legend(**PCA_LEGEND_KWARGS)
    plt.tight_layout()
    out_png = os.path.join(results_dir, "pca_donor_type.png")
    plt.savefig(out_png, dpi=120)
    plt.close()
    print(f"[INFO] Saved PCA plot to {out_png}")

    return pca, scaler


def extract_top_pca_features(pca, top_k=10):
    """
    Look at pca.components_[0] (PC1 loadings).
    Return the indices of the top_k largest absolute loadings.
    """
    pc1_loadings = pca.components_[0]  # shape [260]
    abs_load = np.abs(pc1_loadings)
    top_idx = np.argsort(abs_load)[-top_k:][::-1]  # descending by magnitude
    return top_idx, pc1_loadings[top_idx]


####### 3) Permutation Importance on final logistic models #######

def compute_permutation_importance(lr_model, X_train, y_train, results_dir, label_name="aromatic"):
    """
    Given a trained LogisticRegression (sklearn) on X_train→y_train,
    compute permutation importance on X_train (or you could pass X_test).
    Returns an array of feature_importances (length 260), and saves a barplot of top‐10.
    """
    # We’ll use sklearn.inspection.permutation_importance
    perm = permutation_importance(
        lr_model, X_train, y_train,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
        scoring="roc_auc"
    )
    importances = perm.importances_mean  # shape [260]
    # Sort by descending importance
    idx_sorted = np.argsort(importances)[::-1]
    top_idx = idx_sorted[:10]
    top_scores = importances[top_idx]

    # Barplot of top 10
    plt.figure(figsize=(6, 4))
    feat_names = [f"f{j}" for j in top_idx]
    plt.barh(range(len(feat_names)), top_scores[::-1], align="center")
    plt.yticks(range(len(feat_names)), [feat_names[::-1][i] for i in range(len(feat_names))])
    plt.xlabel("Permutation importance (Δ AUC)")
    plt.title(f"Top-10 features by Permutation Importance ({label_name})")
    plt.tight_layout()
    out_png = os.path.join(results_dir, f"perm_importance_{label_name}.png")
    plt.savefig(out_png, dpi=120)
    plt.close()
    print(f"[INFO] Saved permutation importance plot for {label_name} to {out_png}")

    return importances


# ---- Additional analysis functions ----

def correlation_analysis(pc1_loadings, weights, perm_imp, results_dir, label):
    """
    Compute and print Pearson correlations between |PC1 loadings| and
    |weights| and between |PC1 loadings| and permutation importance.
    """
    abs_pc1 = np.abs(pc1_loadings)
    abs_w   = np.abs(weights)
    r_w, p_w = pearsonr(abs_pc1, abs_w)
    r_p, p_p = pearsonr(abs_pc1, perm_imp)
    print(f"[INFO] Corr(|PC1|, |{label} weights|): r={r_w:.2f}, p={p_w:.1e}")
    print(f"[INFO] Corr(|PC1|, perm importance {label}): r={r_p:.2f}, p={p_p:.1e}")


def plot_lda(X_std, y, results_dir, fname="lda_aromatic.png"):
    """
    Plot LDA projection (1 component) and 1D decision boundary for y.
    """
    lda = LinearDiscriminantAnalysis(n_components=1)
    X_lda = lda.fit_transform(X_std, y)
    X_lda1 = X_lda.flatten()
    plt.figure(figsize=PCA_FIGSIZE)
    for cls, color in zip([0,1], ["gray","magenta"]):
        mask = (y==cls)
        plt.scatter(X_lda1[mask], np.full(mask.sum(), cls), c=color,
                    alpha=PCA_ALPHA, label=f"{fname.split('_')[0]}={cls}")
    # 1D boundary on LD1
    coef = lda.coef_[0,0]
    intercept = lda.intercept_[0]
    x0 = -intercept/coef
    plt.axvline(x0, color="black", linestyle="--", label="Boundary")
    plt.xlabel("LD1")
    plt.ylabel("Class")
    plt.yticks([0,1])
    plt.title(f"LDA of embeddings ({fname.split('_')[0]})")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(results_dir, fname)
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[INFO] Saved LDA plot to {out}")


def plot_roc_pr(X_std, y, model, results_dir, prefix="aromatic"):
    """
    Plot ROC and PR curves for model on X_std→y.
    """
    probs = model.predict_proba(X_std)[:,1]
    fpr, tpr, _ = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
    plt.plot([0,1],[0,1],"k--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC ({prefix})")
    plt.legend()
    plt.tight_layout()
    out_roc = os.path.join(results_dir, f"roc_{prefix}.png")
    plt.savefig(out_roc, dpi=120)
    plt.close()
    print(f"[INFO] Saved ROC plot to {out_roc}")
    precision, recall, _ = precision_recall_curve(y, probs)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(5,4))
    plt.plot(recall, precision, label=f"AP={pr_auc:.2f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR ({prefix})")
    plt.legend()
    plt.tight_layout()
    out_pr = os.path.join(results_dir, f"pr_{prefix}.png")
    plt.savefig(out_pr, dpi=120)
    plt.close()
    print(f"[INFO] Saved PR plot to {out_pr}")


####### 4) (Optional) Per-Residue Salience for a Given Feature Index #######
def compute_per_residue_salience(structures_dir, fasta_ids, feature_idx):
    """
    For a given hidden‐feature index `feature_idx` in [0..259], compute
    a per‐residue score = average activation of that feature across the 8 layers,
    separately for each `fasta_id` in the provided list. Return a dict:
       fasta_id → (list of scores length = seq_len).
    You can then write those lists out or visualize as a heatmap or PyMOL‐friendly JSON.
    """
    per_residue = {}
    for fasta in fasta_ids:
        emb_folder = os.path.join(structures_dir, fasta, "embeddings")
        path = os.path.join(emb_folder, f"{fasta}_function_logits.pt")
        raw = torch.load(path)  # shape [1, seq_len, 8, 260]
        arr = raw.squeeze(0).numpy()  # shape [seq_len, 8, 260]
        # Slice out [:, :, feature_idx] → shape [seq_len, 8], then average over 8
        scores = arr[:, :, feature_idx].mean(axis=1)  # shape [seq_len]
        per_residue[fasta] = scores.tolist()
    return per_residue


####### 5) Main() – glue everything together #######

def main():
    args = parse_args()

    # 1) Load cached embeddings + labels
    print(f"[INFO] Loading cached embeddings from {args.cache_file} …")
    X_mean, y_ar, y_al, fasta_list, og_labels = load_cached_tensors(args.cache_file)
    N = X_mean.shape[0]
    print(f"[INFO] Loaded {N} enzymes; embedding‐dim = {X_mean.shape[1]}")

    # Build “category” array for later (a single string per enzyme)
    categories = np.empty(N, dtype=object)
    for i in range(N):
        if y_ar[i] == 1 and y_al[i] == 1:
            categories[i] = "both"
        elif y_ar[i] == 1:
            categories[i] = "aromatic"
        elif y_al[i] == 1:
            categories[i] = "aliphatic"
        else:
            categories[i] = "none"

    # TODO: Incorporate orthologous group (OG) labels.
    # Pseudocode:
    # og_labels = load_og_labels_from_cache(args.cache_file)
    # This will allow PCA scatter colored by OG group.

    os.makedirs(args.results_dir, exist_ok=True)

    # 2a) Run PCA + plot
    pca, scaler = run_pca_and_plot(X_mean, y_ar, y_al, args.results_dir, args.model_dir)

    # Identify PC1 outliers > 60
    X_std_all = scaler.transform(X_mean)
    X_pca_all = pca.transform(X_std_all)
    threshold = 60.0
    out_idxs = np.where(X_pca_all[:, 0] > threshold)[0]
    if out_idxs.size:
        print(f"[INFO] PC1 outliers (PC1 > {threshold}):")
        for idx in out_idxs:
            print(f"  {fasta_list[idx]}: PC1 = {X_pca_all[idx,0]:.2f}")

    # 2b) PCA plot colored by orthologous group
    print("[INFO] Plotting PCA colored by orthologous group …")
    # Recompute standardized & PCA projection
    X_std2 = scaler.transform(X_mean)
    X_pca2 = pca.transform(X_std2)
    df_og = pd.DataFrame({"pc1": X_pca2[:, 0], "pc2": X_pca2[:, 1], "og": og_labels})
    unique_ogs = sorted(set(og_labels))
    cmap = plt.get_cmap("tab20")
    plt.figure(figsize=PCA_FIGSIZE)
    for i, og in enumerate(unique_ogs):
        mask = df_og["og"] == og
        plt.scatter(
            df_og.loc[mask, "pc1"],
            df_og.loc[mask, "pc2"],
            # label=og,  # No legend label needed since legend will not be shown
            color=cmap(i % 20),
            alpha=PCA_ALPHA,
            edgecolor=PCA_EDGECOLOR,
            linewidths=PCA_LINEWIDTHS,
        )
    plt.title("Donor Type PCA of BAHD Function Embeddings (color by OG)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    # Add empty legend box to reserve space
    plt.legend([], **OG_LEGEND_KWARGS)
    plt.tight_layout()
    out_png_og = os.path.join(args.results_dir, "pca_og.png")
    plt.savefig(out_png_og, dpi=120)
    plt.close()
    print(f"[INFO] Saved PCA OG plot to {out_png_og}")

    # 2c) PCA: donor type by shape, OG by color (no 'none' category)
    print("[INFO] Plotting PCA with donor-type shapes and OG colors …")
    X_std3 = scaler.transform(X_mean)
    X_pca3 = pca.transform(X_std3)
    df_plot = pd.DataFrame({
        "pc1": X_pca3[:, 0],
        "pc2": X_pca3[:, 1],
        "category": categories,
        "og": og_labels
    })
    # Exclude 'none'
    df_plot = df_plot[df_plot["category"] != "none"]
    unique_ogs = sorted(set(df_plot["og"]))
    cmap = plt.get_cmap("tab20")
    og_to_color = {og: cmap(i % 20) for i, og in enumerate(unique_ogs)}
    shape_map = {"aromatic": "o", "aliphatic": "^", "both": "s"}
    plt.figure(figsize=PCA_FIGSIZE)
    for cat, marker in shape_map.items():
        sub_cat = df_plot[df_plot["category"] == cat]
        for og in unique_ogs:
            sub = sub_cat[sub_cat["og"] == og]
            plt.scatter(
                sub["pc1"], sub["pc2"],
                marker=marker,
                c=[og_to_color[og]],
                alpha=PCA_ALPHA,
                edgecolor=PCA_EDGECOLOR,
                linewidths=PCA_LINEWIDTHS,
            )
    # Create legend for donor-type shapes only
    handles = [
        Line2D([0], [0], marker=shape_map[cat], color="w", label=cat,
               markerfacecolor="gray", markersize=8)
        for cat in shape_map
    ]
    plt.legend(handles=handles, **PCA_LEGEND_KWARGS)
    plt.title("Donor Type PCA of BAHD Function Embeddings (color by OG)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.tight_layout()
    out_png_shape = os.path.join(args.results_dir, "pca_donor_type_og.png")
    plt.savefig(out_png_shape, dpi=120)
    plt.close()
    print(f"[INFO] Saved PCA donor-shape OG-color plot to {out_png_shape}")

    # 2d) Combined PCA OG-color and donor-type plots (SVG, no legends)
    print("[INFO] Saving combined PCA figure as SVG...")
    # Reuse X_pca2 (OG) and df_plot (donor-type) from above
    # If not in scope, recompute:
    X_std = scaler.transform(X_mean)
    X_pca = pca.transform(X_std)
    df_og_all = pd.DataFrame({"pc1": X_pca[:, 0], "pc2": X_pca[:, 1], "og": og_labels})
    df_dt = pd.DataFrame({
        "pc1": X_pca[:, 0], "pc2": X_pca[:, 1],
        "category": categories, "og": og_labels
    })
    df_dt = df_dt[df_dt["category"] != "none"]

    # Determine common axis limits
    pc1_min, pc1_max = df_og_all["pc1"].min(), df_og_all["pc1"].max()
    pc2_min, pc2_max = df_og_all["pc2"].min(), df_og_all["pc2"].max()
    pad1 = (pc1_max - pc1_min) * 0.05
    pad2 = (pc2_max - pc2_min) * 0.05
    xlim = (pc1_min - pad1, pc1_max + pad1)
    ylim = (pc2_min - pad2, pc2_max + pad2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    # Left: colored by OG
    cmap = plt.get_cmap("tab20")
    unique_ogs = sorted(set(og_labels))
    for i, og in enumerate(unique_ogs):
        mask = df_og_all["og"] == og
        axes[0].scatter(
            df_og_all.loc[mask, "pc1"], df_og_all.loc[mask, "pc2"],
            c=[cmap(i % 20)], alpha=PCA_ALPHA, edgecolor=PCA_EDGECOLOR, linewidths=PCA_LINEWIDTHS
        )
    axes[0].set_title("PCA colored by OG")
    # Right: colored by donor type
    color_map = {"aromatic": "magenta", "aliphatic": "cyan", "both": "yellow"}
    for cat, color in color_map.items():
        mask = df_dt["category"] == cat
        axes[1].scatter(
            df_dt.loc[mask, "pc1"], df_dt.loc[mask, "pc2"],
            c=color, alpha=PCA_ALPHA, edgecolor=PCA_EDGECOLOR, linewidths=PCA_LINEWIDTHS
        )
    # --- Overlay L2 model decision boundaries on donor-type panel ---
    # Load L2 models (if not already in scope)
    lr_ar_l2, lr_al_l2, *_ = load_trained_models(args.model_dir)
    # Compute adjusted weights for standardized space
    w_ar_raw = lr_ar_l2.coef_.flatten()
    w_al_raw = lr_al_l2.coef_.flatten()
    b_ar_raw = lr_ar_l2.intercept_[0]
    b_al_raw = lr_al_l2.intercept_[0]
    mean = scaler.mean_
    scale = scaler.scale_
    w_ar = w_ar_raw * scale
    w_al = w_al_raw * scale
    b_ar = b_ar_raw + np.dot(w_ar_raw, mean)
    b_al = b_al_raw + np.dot(w_al_raw, mean)
    # Project into PC1/PC2
    w2d_ar = pca.components_[:2].dot(w_ar)
    w2d_al = pca.components_[:2].dot(w_al)
    # Plot lines over the donor-type axes[1]
    xs_line = np.linspace(xlim[0], xlim[1], 200)
    ys_ar_line = (-b_ar - w2d_ar[0]*xs_line) / w2d_ar[1]
    ys_al_line = (-b_al - w2d_al[0]*xs_line) / w2d_al[1]
    axes[1].plot(xs_line, ys_ar_line, linestyle='--', color='magenta', linewidth=1)
    axes[1].plot(xs_line, ys_al_line, linestyle='--', color='cyan', linewidth=1)
    axes[1].set_title("PCA colored by Donor Type")

    # Set common labels and limits
    xlabel = f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% var)"
    ylabel = f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% var)"
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    # Force PC1 axis from -30 to +40 with specific ticks for combined plot
    for ax in axes:
        ax.set_xlim(-30, 40)
        ax.set_xticks([-20, 0, 20, 40])

    plt.tight_layout()
    out_svg = os.path.join(args.results_dir, "pca_combined.svg")
    plt.savefig(out_svg, format="svg", dpi=120)
    plt.close()
    print(f"[INFO] Saved combined PCA SVG to {out_svg}")

    # 3) Extract top‐10 PCA features from PC1
    top10_idx, top10_loadings = extract_top_pca_features(pca, top_k=10)
    print("[INFO] Top-10 features by |PC1 loading| (index, loading):")
    for idx, loadval in zip(top10_idx, top10_loadings):
        print(f"  Feature {idx:3d}: loading = {loadval:.3f}")

    # 4) Load trained logistic models (L2 and L1)
    lr_ar_l2, lr_al_l2, lr_ar_l1, lr_al_l1 = load_trained_models(args.model_dir)

    # 5) Compute permutation importance on training set (we’ll need to standardize X_mean first!)
    X_std = scaler.transform(X_mean)  # same scaling used for PCA

    print("[INFO] Computing permutation importance for L2 'aromatic' model …")
    perm_ar_l2 = compute_permutation_importance(lr_ar_l2, X_std, y_ar, args.results_dir, label_name="aromatic_l2")

    print("[INFO] Computing permutation importance for L2 'aliphatic' model …")
    perm_al_l2 = compute_permutation_importance(lr_al_l2, X_std, y_al, args.results_dir, label_name="aliphatic_l2")

    print("[INFO] Computing permutation importance for L1 'aromatic' model …")
    perm_ar_l1 = compute_permutation_importance(lr_ar_l1, X_std, y_ar, args.results_dir, label_name="aromatic_l1")

    print("[INFO] Computing permutation importance for L1 'aliphatic' model …")
    perm_al_l1 = compute_permutation_importance(lr_al_l1, X_std, y_al, args.results_dir, label_name="aliphatic_l1")

    # 6) Extract L2 coefficients (already loaded earlier)
    l2_coef_ar = lr_ar_l2.coef_.flatten()  # shape [260]
    l2_coef_al = lr_al_l2.coef_.flatten()
    print("[INFO] Extracted L2 coefficient vector for 'aromatic' (length 260).")
    print("[INFO] Extracted L2 coefficient vector for 'aliphatic' (length 260).")

    # Extract L1 coefficients
    l1_coef_ar = lr_ar_l1.coef_.flatten()
    l1_coef_al = lr_al_l1.coef_.flatten()
    print("[INFO] Extracted L1 coefficient vector for 'aromatic' (length 260).")
    print("[INFO] Extracted L1 coefficient vector for 'aliphatic' (length 260).")

    # 7) Create a JSON summary of all rankings:
    #      - PCA(PC1) loadings      → absolute value
    #      - Permutation importance → perm_ar, perm_al, perm_ar_l1, perm_al_l1
    #      - L2 coefficients
    #      - L1 coefficients
    summary = {
        "pca_pc1_loadings":          {f"{i}": float(pca.components_[0][i]) for i in range(260)},
        "perm_importance_l2_aromatic":  {f"{i}": float(perm_ar_l2[i]) for i in range(260)},
        "perm_importance_l2_aliphatic": {f"{i}": float(perm_al_l2[i]) for i in range(260)},
        "perm_importance_l1_aromatic":  {f"{i}": float(perm_ar_l1[i]) for i in range(260)},
        "perm_importance_l1_aliphatic": {f"{i}": float(perm_al_l1[i]) for i in range(260)},
        "l2_coef_aromatic":          {f"{i}": float(l2_coef_ar[i]) for i in range(260)},
        "l2_coef_aliphatic":         {f"{i}": float(l2_coef_al[i]) for i in range(260)},
        "l1_coef_aromatic":          {f"{i}": float(l1_coef_ar[i]) for i in range(260)},
        "l1_coef_aliphatic":         {f"{i}": float(l1_coef_al[i]) for i in range(260)},
    }

    out_json = os.path.join(args.results_dir, "feature_importance_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Saved feature‐importance summary to {out_json}")

    # 8) Additional diagnostics
    pc1_loadings = pca.components_[0]
    correlation_analysis(pc1_loadings, l2_coef_ar, perm_ar_l2, args.results_dir, "aromatic_l2")
    correlation_analysis(pc1_loadings, l2_coef_al, perm_al_l2, args.results_dir, "aliphatic_l2")
    # LDA (aromatic)
    plot_lda(scaler.transform(X_mean), y_ar, args.results_dir, fname="lda_aromatic.png")
    # ROC/PR (aromatic)
    plot_roc_pr(scaler.transform(X_mean), y_ar, lr_ar_l2, args.results_dir, prefix="aromatic_l2")

    # 9) (Optional) Per-residue salience for top PCA features
    # Suppose we want to see residue‐level activation of the single most important feature (PC1 top)
    top_feature = int(top10_idx[0])
    print(f"[INFO] Computing per-residue salience for feature #{top_feature} …")
    per_residue = compute_per_residue_salience(
        args.structures_dir, fasta_list, feature_idx=top_feature
    )
    out_res = os.path.join(args.results_dir, f"residue_salience_feat_{top_feature}.json")
    with open(out_res, "w") as f:
        json.dump(per_residue, f, indent=2)
    print(f"[INFO] Saved per-residue salience for feature {top_feature} to {out_res}")

    print("[INFO] Interpretability analysis complete.")


if __name__ == "__main__":
    main()
