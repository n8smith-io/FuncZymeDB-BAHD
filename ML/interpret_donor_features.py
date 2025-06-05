#!/usr/bin/env python3
"""
interpret_donor_features.py

Given cached mean‐pooled embeddings (260‐dim) and labels,
this script performs PCA, computes feature‐importance, and outputs:

  1) PCA PC1 vs PC2 scatter (colored by category).
  2) Top‐10 hidden‐feature indices from PC1 loadings.
  3) Permutation feature importance on the final L2 logistic model.
  4) JSON summary of ranking (PCA, permutation, L1 coefficients).
  5) (Optionally) per‐residue salience for selected features & enzymes.

Usage:
    python ML/interpret_donor_features.py \
        --cache_file ML/cache.pt \
        --model_dir ML/results \
        --results_dir ML/interpret_results \
        --db BAHDv5.pfam.og.structure.json \
        --structures_dir structure/structures/
"""

import os
import json
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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
    Expecting torch.save with keys: 'X_mean', 'X_lc', 'y_arom', 'y_alip', 'fasta_list'.
    Returns X_mean_np [N×260], y_ar_np [N], y_al_np [N], fasta_list.
    """
    cached = torch.load(cache_file)
    required = {"X_mean", "y_arom", "y_alip", "fasta_list"}
    if not required.issubset(cached.keys()):
        missing = required - set(cached.keys())
        raise KeyError(f"Cache missing keys: {missing}")
    X_mean = cached["X_mean"].cpu().numpy()     # shape [N, 260]
    y_ar = cached["y_arom"].cpu().numpy().astype(int)   # [N]
    y_al = cached["y_alip"].cpu().numpy().astype(int)   # [N]
    fasta_list = cached["fasta_list"]
    return X_mean, y_ar, y_al, fasta_list


def load_trained_models(model_dir):
    """
    Load the final MP‐Logistic (L2) models for aromatic & aliphatic tasks.
    Returns two sklearn logistic objects: lr_ar_l2, lr_al_l2.
    """
    import pickle

    path_ar = os.path.join(model_dir, "mp_logistic_model_aromatic.pkl")
    path_al = os.path.join(model_dir, "mp_logistic_model_aliphatic.pkl")
    if not os.path.isfile(path_ar) or not os.path.isfile(path_al):
        raise FileNotFoundError("Expected mp_logistic_model_aromatic.pkl & mp_logistic_model_aliphatic.pkl in model_dir")
    with open(path_ar, "rb") as f:
        lr_ar = pickle.load(f)
    with open(path_al, "rb") as f:
        lr_al = pickle.load(f)
    return lr_ar, lr_al


####### 2) PCA on mean‐pooled embeddings #######

def run_pca_and_plot(X_mean, y_ar, y_al, results_dir):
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

    # Scatter plot PC1 vs PC2
    color_map = {"aromatic": "red", "aliphatic": "blue", "both": "green", "none": "gray"}
    plt.figure(figsize=(7, 6))
    for cat, color in color_map.items():
        mask = df["category"] == cat
        plt.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            label=cat, c=color, alpha=0.75, edgecolor="k", linewidths=0.3
        )
    plt.title("PCA (260-dim) of Enzyme Embeddings (colored by Category)")
    plt.xlabel("PC 1 (%.1f%% var)" % (100 * pca.explained_variance_ratio_[0]))
    plt.ylabel("PC 2 (%.1f%% var)" % (100 * pca.explained_variance_ratio_[1]))
    plt.legend(title="Category")
    plt.tight_layout()
    out_png = os.path.join(results_dir, "pca_category.png")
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
    X_mean, y_ar, y_al, fasta_list = load_cached_tensors(args.cache_file)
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

    os.makedirs(args.results_dir, exist_ok=True)

    # 2) Run PCA + plot
    pca, scaler = run_pca_and_plot(X_mean, y_ar, y_al, args.results_dir)

    # 3) Extract top‐10 PCA features from PC1
    top10_idx, top10_loadings = extract_top_pca_features(pca, top_k=10)
    print("[INFO] Top-10 features by |PC1 loading| (index, loading):")
    for idx, loadval in zip(top10_idx, top10_loadings):
        print(f"  Feature {idx:3d}: loading = {loadval:.3f}")

    # 4) Load trained logistic models (L2)
    lr_ar_l2, lr_al_l2 = load_trained_models(args.model_dir)

    # 5) Compute permutation importance on training set (we’ll need to standardize X_mean first!)
    X_std = scaler.transform(X_mean)  # same scaling used for PCA

    print("[INFO] Computing permutation importance for 'aromatic' model …")
    perm_ar = compute_permutation_importance(lr_ar_l2, X_std, y_ar, args.results_dir, label_name="aromatic")

    print("[INFO] Computing permutation importance for 'aliphatic' model …")
    perm_al = compute_permutation_importance(lr_al_l2, X_std, y_al, args.results_dir, label_name="aliphatic")

    # 6) Extract L1 coefficients if available (we can also load the mp_logistic_l1 model)
    #    (Assumes you have an L1‐trained model saved at mp_logistic_l1_model_aromatic.pkl, etc.)
    import pickle
    l1_ar_path = os.path.join(args.model_dir, "mp_logistic_l1_model_aromatic.pkl")
    l1_al_path = os.path.join(args.model_dir, "mp_logistic_l1_model_aliphatic.pkl")
    l1_coef_ar = None
    l1_coef_al = None
    if os.path.isfile(l1_ar_path):
        with open(l1_ar_path, "rb") as f:
            l1_ar = pickle.load(f)
        l1_coef_ar = l1_ar.coef_.flatten()  # shape [260]
        print("[INFO] Loaded L1‐penalized coefficient vector for 'aromatic' (length 260).")
    if os.path.isfile(l1_al_path):
        with open(l1_al_path, "rb") as f:
            l1_al = pickle.load(f)
        l1_coef_al = l1_al.coef_.flatten()
        print("[INFO] Loaded L1‐penalized coefficient vector for 'aliphatic' (length 260).")

    # 7) Create a JSON summary of all three rankings:
    #      - PCA(PC1) loadings      → absolute value
    #      - Permutation importance → perm_ar, perm_al
    #      - L1 coefficients (if present)
    summary = {
        "pca_pc1_loadings":    {f"{i}": float(pca.components_[0][i]) for i in range(260)},
        "perm_importance_ar":  {f"{i}": float(perm_ar[i]) for i in range(260)},
        "perm_importance_al":  {f"{i}": float(perm_al[i]) for i in range(260)},
    }
    if l1_coef_ar is not None:
        summary["l1_coef_aromatic"] = {f"{i}": float(l1_coef_ar[i]) for i in range(260)}
    if l1_coef_al is not None:
        summary["l1_coef_aliphatic"] = {f"{i}": float(l1_coef_al[i]) for i in range(260)}

    out_json = os.path.join(args.results_dir, "feature_importance_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Saved feature‐importance summary to {out_json}")

    # 8) (Optional) Per-residue salience for top PCA features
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
