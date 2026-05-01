#!/usr/bin/env python3
"""
train_donor_classifier_v6.py

v4 - mean-pooled logistic regression only, metric and plot generation.

Fetch embeddings for each enzyme (by fasta_id), build binary labels for "aromatic donor" and "aliphatic donor",
and perform 5-fold stratified cross-validation using mean-pooled ESM function embeddings and logistic regression (L2 and L1).

We compute AUC, precision, recall, and F1 for both “aromatic” and “aliphatic” heads in each fold.

Usage:
    python ML/train_donor_classifier_v6.py \
        --db BAHDv6.pfam.og.structure.json \
        --structures_dir structure/structures/ \
        --cache_file ML/cache.pt \
        --fasta_file BAHDv6.pfam.fasta \
        --results_dir ML/results \
        --device cpu

If --cache_file exists, the script will load cached tensors (X_mean, X_layerconcat, y_arom, y_alip, fasta_list).
Otherwise it will build them from scratch (loading each `_function_logits.pt`), then save to cache_file.
All t-SNE and UMAP plots and JSON summaries go under `--results_dir`.
"""

import os
import re
import json
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict
import pandas as pd
import umap
import pickle
import subprocess
import random, time, gzip
from Bio import SeqIO
#from rdkit import Chem, DataStructs
#from rdkit.Chem import AllChem
from os.path import join, exists

# -------------------------------------------------------------------------
# Helper functions for logistic regression evaluation and ROC plotting
def evaluate_logistic_head(X_train, y_train, X_test, y_test, penalty, solver, cs=[0.01,0.1,1,10]):
    """
    Fits a LogisticRegressionCV with given penalty/solver, returns:
      model, dict of metrics: {
        'auc', 'precision', 'recall', 'f1',
        'opt_thresh', 'fpr', 'fnr',
        'fpr_curve', 'tpr_curve', 'opt_ix'
      }
    """
    lr = LogisticRegressionCV(
        Cs=cs, cv=3, penalty=penalty, solver=solver,
        scoring='roc_auc', max_iter=10000, n_jobs=-1
    )
    lr.fit(X_train, y_train)
    probs = lr.predict_proba(X_test)[:,1]
    fpr, tpr, thr = roc_curve(y_test, probs)
    j = tpr - fpr
    ix = np.argmax(j)
    opt = thr[ix]
    preds = (probs >= opt).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    auc = roc_auc_score(y_test, probs)
    prec = precision_score(y_test, preds, zero_division=0)
    rec  = recall_score(y_test, preds, zero_division=0)
    f1   = f1_score(y_test, preds, zero_division=0)
    fpr_opt = fp/(fp+tn) if (fp+tn)>0 else 0.0
    fnr_opt = fn/(fn+tp) if (fn+tp)>0 else 0.0
    return lr, {
        'auc': auc, 'precision': prec, 'recall': rec, 'f1': f1,
        'opt_thresh': opt, 'fpr': fpr_opt, 'fnr': fnr_opt,
        'fpr_curve': fpr, 'tpr_curve': tpr, 'opt_ix': ix
    }

def plot_and_save_roc(fpr_curve, tpr_curve, opt_ix, auc, opt_thresh, results_dir, prefix):
    """
    Plots ROC curve and marks optimal point, saves to results_dir/roc_{prefix}.png.
    """
    plt.figure()
    plt.plot(fpr_curve, tpr_curve, label=f"AUC={auc:.2f}, thresh={opt_thresh:.2f}")
    plt.scatter(fpr_curve[opt_ix], tpr_curve[opt_ix], color='red', label='Optimal')
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(f"ROC {prefix.replace('_',' ').title()}")
    plt.legend()
    plt.savefig(os.path.join(results_dir, f"roc_{prefix}.png"), dpi=120)
    plt.close()
# -----------------------------------------------------------------------------

####### 1) Argument parsing #######

def parse_args():
    p = argparse.ArgumentParser(
        description="5-fold CV for aromatic & aliphatic donor classifier on ESM function embeddings using mean-pooled logistic regression."
    )
    p.add_argument(
        "--db",
        required=True,
        help="Path to combined JSON containing both 'enzymes' and 'compounds' sections."
    )
    p.add_argument(
        "--structures_dir",
        required=True,
        help="Top-level 'structure/structures' folder (each fasta_id has subfolder)."
    )
    p.add_argument(
        "--cache_file",
        default=None,
        help="(Optional) Path to save/load cached tensors (X_mean, X_lc, y_arom, y_alip, fasta_list)."
    )
    p.add_argument(
        "--results_dir",
        required=True,
        help="Directory where t-SNE and UMAP plots and JSON summary will be saved."
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Torch device to use (e.g. 'cpu', 'cuda', or 'mps')."
    )
    p.add_argument(
        "--fasta_file",
        required=True,
        help="Path to the FASTA file listing all enzyme sequences (IDs must match structure subfolders)."
    )
    return p.parse_args()


####### 2) Loading the combined DB (enzymes + compounds) #######

def load_combined_db(db_path):
    """
    Load the JSON file with both 'enzymes' and 'compounds'.
    Returns:
      - fasta_to_compounds: dict[fasta_id] -> set of associated_compound names
      - compound_flags: dict[compound_name] -> {"donor": bool, "aromatic": bool, "aliphatic": bool}
    """
    with open(db_path, "r") as f:
        data = json.load(f)

    fasta_to_compounds = defaultdict(set)
    for enz_obj in data.get("enzymes", {}).values():
        fasta_id = enz_obj.get("fasta_id")
        if not fasta_id:
            continue
        for c in enz_obj.get("associated_compounds", []):
            fasta_to_compounds[fasta_id].add(c)

    compound_flags = {}
    for cname, cobj in data.get("compounds", {}).items():
        compound_flags[cname] = {
            "donor": cobj.get("is_donor", False),
            "aromatic": cobj.get("aromatic", False),
            "aliphatic": cobj.get("aliphatic", False),
        }

    return fasta_to_compounds, compound_flags


####### 3) Finding which fasta_ids have function_logits #######

def find_fasta_with_function_logits(structures_dir):
    """
    Scan subfolders under structures_dir for those that contain a file ending in
    '_function_logits.pt' under its 'embeddings/' subfolder.
    Return a sorted list of all such fasta_ids.
    """
    fasta_ids = []
    for entry in os.listdir(structures_dir):
        subpath = os.path.join(structures_dir, entry)
        if not os.path.isdir(subpath):
            continue
        emb_folder = os.path.join(subpath, "embeddings")
        if not os.path.isdir(emb_folder):
            continue
        logits_file = f"{entry}_function_logits.pt"
        if logits_file in os.listdir(emb_folder):
            fasta_ids.append(entry)
    return sorted(fasta_ids)


####### 4) Loading embeddings: both mean-pooled (260-dim) and layer-concatenated (2080-dim) #######

def load_embedding_for_fasta(structures_dir, fasta_id):
    """
    Given structures_dir and a fasta_id, load '{fasta_id}_function_logits.pt' from 'embeddings/'.
    The loaded tensor has shape [1, seq_len, depth, hidden_size] (depth=8, hidden_size=260).
    We produce two feature vectors:
      (a) mean-pooled over sequence & depth → shape [260]
      (b) mean-pooled only over sequence (depth×hidden) → shape [8, 260], then flatten → [8*260 = 2080]
    Returns: (feat_mean, feat_lc), each a 1D torch.Tensor.
    """
    emb_folder = os.path.join(structures_dir, fasta_id, "embeddings")
    logits_name = f"{fasta_id}_function_logits.pt"
    logits_path = os.path.join(emb_folder, logits_name)

    if not os.path.isfile(logits_path):
        raise FileNotFoundError(f"No function_logits found for {fasta_id} in {emb_folder}")

    # Load raw logits: shape [1, seq_len, depth=8, hidden_size=260]
    raw = torch.load(logits_path)

    # 1) mean over sequence & depth → [1, hidden_size] → squeeze → [hidden_size]
    mean_over_seq_depth = raw.mean(dim=(1, 2)).squeeze(0)  # [260]

    # 2) mean over sequence only → [1, depth, hidden_size] → squeeze → [8, 260] → flatten → [2080]
    mean_over_seq = raw.mean(dim=1).squeeze(0)             # [8, 260]
    layer_concat = mean_over_seq.view(-1)                  # [8 * 260 = 2080]

    return mean_over_seq_depth, layer_concat


####### 5) Building feature tensors & labels, with caching #######

def build_feature_and_labels(db_path, structures_dir, cache_file=None):
    """
    Builds:
      - X_mean: [N, 260]  (mean-pooled over sequence&depth)
      - X_lc:   [N, 2080] (mean-pooled over sequence, then concat depth×hidden)
      - y_arom: [N] (0/1)
      - y_alip: [N] (0/1)
      - fasta_list: length-N list of fasta_ids in the same order as rows of X_*
    If cache_file exists, load and return from it. Otherwise compute from scratch and save.
    """
    if cache_file and os.path.isfile(cache_file):
        try:
            print(f"[INFO] Loading cached tensors from {cache_file}")
            cached = torch.load(cache_file)
            # Ensure all required keys are present
            required_keys = {"X_mean", "X_lc", "y_arom", "y_alip", "fasta_list"}
            if not required_keys.issubset(cached.keys()):
                raise KeyError(f"Cache missing keys: {required_keys - set(cached.keys())}")
            return (
                cached["X_mean"],
                cached["X_lc"],
                cached["y_arom"],
                cached["y_alip"],
                cached["fasta_list"]
            )
        except Exception as e:
            print(f"[WARNING] Failed to load complete cache ({e}). Recomputing features.")

    # Load full DB JSON to extract orthologous group labels
    with open(db_path, "r") as _f:
        _db_data = json.load(_f)
    enzymes_meta = _db_data.get("enzymes", {})

    # 1) Load combined DB
    fasta_to_compounds, compound_flags = load_combined_db(db_path)

    # 2) Find fasta_ids with embeddings
    fasta_list = find_fasta_with_function_logits(structures_dir)
    if not fasta_list:
        raise RuntimeError(f"No function_logits found under {structures_dir}")

    # Extract orthologous group labels parallel to fasta_list
    og_list = []
    for fasta_id in fasta_list:
        meta = enzymes_meta.get(fasta_id, {})
        og = meta.get("orthology_data", {}).get("orthologous_group", "NA")
        og_list.append(og)

    # 3) Build labels for each fasta_id
    y_arom_list = []
    y_alip_list = []
    for fasta_id in fasta_list:
        comp_set = fasta_to_compounds.get(fasta_id, set())
        n_arom = 0
        n_alip = 0
        for cname in comp_set:
            cinfo = compound_flags.get(cname)
            if cinfo is None:
                continue
            if not cinfo.get("donor", False):
                continue
            if cinfo.get("aromatic", False):
                n_arom += 1
            if cinfo.get("aliphatic", False):
                n_alip += 1
        y_arom_list.append(1 if n_arom > 0 else 0)
        y_alip_list.append(1 if n_alip > 0 else 0)

    # 4) Load embeddings for each fasta_id
    emb_mean_list = []
    emb_lc_list   = []
    for fasta_id in fasta_list:
        m, l = load_embedding_for_fasta(structures_dir, fasta_id)
        emb_mean_list.append(m.unsqueeze(0))  # [1, 260]
        emb_lc_list.append(l.unsqueeze(0))    # [1, 2080]

    X_mean = torch.cat(emb_mean_list, dim=0).float()  # [N, 260]
    X_lc   = torch.cat(emb_lc_list,   dim=0).float()  # [N, 2080]
    y_arom = torch.tensor(y_arom_list, dtype=torch.float32)  # [N]
    y_alip = torch.tensor(y_alip_list, dtype=torch.float32)  # [N]

    if cache_file:
        print(f"[INFO] Saving cached tensors to {cache_file}")
        torch.save({
            "X_mean": X_mean,
            "X_lc": X_lc,
            "y_arom": y_arom,
            "y_alip": y_alip,
            "fasta_list": fasta_list,
            "og_labels": og_list
        }, cache_file)

    return X_mean, X_lc, y_arom, y_alip, fasta_list


####### 6) Logistic Regression Helper Functions #######

def train_and_eval_logistic_l2(
    X_train_np, y_train_np, X_val_np, y_val_np,
    pos_label=1
):
    """
    Train an L2-regularized logistic regression (with C tuned via 3-fold CV) for a single head.
    Returns (auc, prec, rec, f1).
    """
    lr = LogisticRegressionCV(
        Cs=[0.01, 0.1, 1, 10],
        cv=3,
        penalty='l2',
        solver='lbfgs',
        scoring='roc_auc',
        max_iter=10000,
        n_jobs=-1
    )
    lr.fit(X_train_np, y_train_np)
    probs = lr.predict_proba(X_val_np)[:, 1]
    auc = roc_auc_score(y_val_np, probs)
    preds = (probs >= 0.5).astype(int)
    prec = precision_score(y_val_np, preds, zero_division=0)
    rec  = recall_score(y_val_np, preds, zero_division=0)
    f1   = f1_score(y_val_np, preds, zero_division=0)
    return (auc, prec, rec, f1)


def train_and_eval_logistic_l1(
    X_train_np, y_train_np, X_val_np, y_val_np,
    pos_label=1
):
    """
    Train a logistic regression with L1 penalty.
    """
    lr = LogisticRegressionCV(
        Cs=[0.01, 0.1, 1, 10],
        cv=3,
        penalty='l1',
        solver='saga',
        scoring='roc_auc',
        max_iter=10000,
        n_jobs=-1
    )
    lr.fit(X_train_np, y_train_np)
    probs = lr.predict_proba(X_val_np)[:, 1]
    auc = roc_auc_score(y_val_np, probs)
    preds = (probs >= 0.5).astype(int)
    prec = precision_score(y_val_np, preds, zero_division=0)
    rec  = recall_score(y_val_np, preds, zero_division=0)
    f1   = f1_score(y_val_np, preds, zero_division=0)
    return (auc, prec, rec, f1)


def evaluate_logistic_pair(
    X_train_np, y_ar_train_np, y_al_train_np,
    X_val_np, y_ar_val_np, y_al_val_np
):
    """
    Wrapper that runs train_and_eval_logistic_l2 for both heads, returning:
        (auc_ar, prec_ar, rec_ar, f1_ar, auc_al, prec_al, rec_al, f1_al)
    """
    # Head A: aromatic
    auc_ar, prec_ar, rec_ar, f1_ar = train_and_eval_logistic_l2(
        X_train_np, y_ar_train_np, X_val_np, y_ar_val_np
    )
    # Head B: aliphatic
    auc_al, prec_al, rec_al, f1_al = train_and_eval_logistic_l2(
        X_train_np, y_al_train_np, X_val_np, y_al_val_np
    )

    return (auc_ar, prec_ar, rec_ar, f1_ar,
            auc_al, prec_al, rec_al, f1_al)


def evaluate_logistic_pair_l1(
    X_train_np, y_ar_train_np, y_al_train_np,
    X_val_np, y_ar_val_np, y_al_val_np
):
    """
    Wrapper that runs train_and_eval_logistic_l1 for both heads, returning:
        (auc_ar, prec_ar, rec_ar, f1_ar, auc_al, prec_al, rec_al, f1_al)
    """
    auc_ar, prec_ar, rec_ar, f1_ar = train_and_eval_logistic_l1(
        X_train_np, y_ar_train_np, X_val_np, y_ar_val_np
    )
    auc_al, prec_al, rec_al, f1_al = train_and_eval_logistic_l1(
        X_train_np, y_al_train_np, X_val_np, y_al_val_np
    )
    return (auc_ar, prec_ar, rec_ar, f1_ar,
            auc_al, prec_al, rec_al, f1_al)


####### 9) Main cross-validation loop #######

def cross_validate_meanpooled(
    X_mean, y_arom, y_alip, fasta_list, results_dir
):
    """
    Perform 5-fold stratified CV on mean-pooled logistic regression (L2 and L1).
    Save t-SNE and UMAP plots and a JSON summary in results_dir.
    """
    os.makedirs(results_dir, exist_ok=True)

    N = X_mean.size(0)
    y_class = (y_arom.long() * 2 + y_alip.long()).numpy()  # shape [N]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {
        "mp_logistic_l2":  {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                            "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
        "mp_logistic_l1":  {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                            "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
    }
    fold_idx = 0
    for train_idx, val_idx in skf.split(np.zeros(N), y_class):
        fold_idx += 1
        print(f"\n[INFO] Starting fold {fold_idx}/5 ...")
        X_tr_mean = X_mean[train_idx]
        X_va_mean = X_mean[val_idx]
        y_ar_tr = y_arom[train_idx]
        y_ar_va = y_arom[val_idx]
        y_al_tr = y_alip[train_idx]
        y_al_va = y_alip[val_idx]
        X_tr_mean_np = X_tr_mean.cpu().numpy()
        X_va_mean_np = X_va_mean.cpu().numpy()
        y_ar_tr_np = y_ar_tr.cpu().numpy()
        y_ar_va_np = y_ar_va.cpu().numpy()
        y_al_tr_np = y_al_tr.cpu().numpy()
        y_al_va_np = y_al_va.cpu().numpy()

        # L2 Logistic
        auc_ar_mp, prec_ar_mp, rec_ar_mp, f1_ar_mp, \
        auc_al_mp, prec_al_mp, rec_al_mp, f1_al_mp = evaluate_logistic_pair(
            X_tr_mean_np, y_ar_tr_np, y_al_tr_np,
            X_va_mean_np, y_ar_va_np, y_al_va_np
        )
        results["mp_logistic_l2"]["arom_auc"].append(auc_ar_mp)
        results["mp_logistic_l2"]["arom_prec"].append(prec_ar_mp)
        results["mp_logistic_l2"]["arom_rec"].append(rec_ar_mp)
        results["mp_logistic_l2"]["arom_f1"].append(f1_ar_mp)
        results["mp_logistic_l2"]["alip_auc"].append(auc_al_mp)
        results["mp_logistic_l2"]["alip_prec"].append(prec_al_mp)
        results["mp_logistic_l2"]["alip_rec"].append(rec_al_mp)
        results["mp_logistic_l2"]["alip_f1"].append(f1_al_mp)
        print(f"  [Fold {fold_idx}] MP-Logistic L2 → Arom: AUC={auc_ar_mp:.3f}, Prec={prec_ar_mp:.3f}, "
              f"Rec={rec_ar_mp:.3f}, F1={f1_ar_mp:.3f} | "
              f"Alip: AUC={auc_al_mp:.3f}, Prec={prec_al_mp:.3f}, "
              f"Rec={rec_al_mp:.3f}, F1={f1_al_mp:.3f}")

        # L1 Logistic
        auc_ar_l1, prec_ar_l1, rec_ar_l1, f1_ar_l1, \
        auc_al_l1, prec_al_l1, rec_al_l1, f1_al_l1 = evaluate_logistic_pair_l1(
            X_tr_mean_np, y_ar_tr_np, y_al_tr_np,
            X_va_mean_np, y_ar_va_np, y_al_va_np
        )
        results["mp_logistic_l1"]["arom_auc"].append(auc_ar_l1)
        results["mp_logistic_l1"]["arom_prec"].append(prec_ar_l1)
        results["mp_logistic_l1"]["arom_rec"].append(rec_ar_l1)
        results["mp_logistic_l1"]["arom_f1"].append(f1_ar_l1)
        results["mp_logistic_l1"]["alip_auc"].append(auc_al_l1)
        results["mp_logistic_l1"]["alip_prec"].append(prec_al_l1)
        results["mp_logistic_l1"]["alip_rec"].append(rec_al_l1)
        results["mp_logistic_l1"]["alip_f1"].append(f1_al_l1)
        print(f"  [Fold {fold_idx}] MP-Logistic L1 → Arom: AUC={auc_ar_l1:.3f}, Prec={prec_ar_l1:.3f}, "
              f"Rec={rec_ar_l1:.3f}, F1={f1_ar_l1:.3f} | "
              f"Alip: AUC={auc_al_l1:.3f}, Prec={prec_al_l1:.3f}, "
              f"Rec={rec_al_l1:.3f}, F1={f1_al_l1:.3f}")

    # After CV: average and save JSON summary
    summary = {}
    for model_name, metrics in results.items():
        summary[model_name] = {}
        for key, values in metrics.items():
            arr = np.array(values)
            summary[model_name][key] = {
                "mean": float(np.mean(arr)),
                "std":  float(np.std(arr))
            }
    # Save JSON summary
    out_json = os.path.join(results_dir, "cv_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[INFO] Saved cross-validation summary to {out_json}")

    # t-SNE on all embeddings (both mean-pooled and layer-concat) colored by category
    print("[INFO] Running t-SNE on all embeddings (260-dim and 2080-dim) for visualization...")
    X_mean_np = X_mean.cpu().numpy()
    # For layer-concat, use all available data (assume X_lc_all is accessible here; if not, pass as arg)
    # We want to visualize the same data as in X_mean, i.e., the current train set.
    # Here, we assume X_lc is available in this scope as X_lc_all (the full set); if not, adjust to pass as arg.
    # For compatibility, let's assume X_lc is available as X_lc in the same order.
    # Since this function takes X_mean, y_arom, y_alip, fasta_list, but not X_lc, let's get X_lc from the cache file if needed.
    # Instead, for this patch, keep the block as if X_lc is available as X_lc in the same order as X_mean.
    # If needed, user can adjust to pass X_lc as an argument.
    import inspect
    frame = inspect.currentframe()
    outer = frame.f_back
    X_lc = None
    if "X_lc_all" in outer.f_locals:
        # Select only rows corresponding to fasta_list from X_lc_all
        X_lc_all = outer.f_locals["X_lc_all"]
        fasta_list_all = outer.f_locals["fasta_list_all"]
        if fasta_list_all == fasta_list:
            X_lc = X_lc_all
        else:
            # Map fasta_list indices
            idx_map = [fasta_list_all.index(f) for f in fasta_list]
            X_lc = X_lc_all[idx_map]
    if X_lc is None:
        print("[WARNING] X_lc not found for t-SNE/UMAP visualization, skipping 2080-dim plots.")
    else:
        X_lc_np = X_lc.cpu().numpy()
    y_ar_all = y_arom.cpu().numpy()
    y_al_all = y_alip.cpu().numpy()

    # Create category labels
    categories = []
    for a, b in zip(y_ar_all, y_al_all):
        if a == 1 and b == 1:
            categories.append("both")
        elif a == 1:
            categories.append("aromatic")
        elif b == 1:
            categories.append("aliphatic")
        else:
            categories.append("none")
    df_info = pd.DataFrame({"category": categories})

    # t-SNE on 260-dim mean-pooled
    tsne_mean = TSNE(n_components=2, perplexity=10, random_state=42)
    X_tsne_mean = tsne_mean.fit_transform(X_mean_np)
    df_info["tsne_mean_1"] = X_tsne_mean[:, 0]
    df_info["tsne_mean_2"] = X_tsne_mean[:, 1]

    plt.figure(figsize=(7, 6))
    color_map = {"aromatic": "red", "aliphatic": "blue", "both": "green", "none": "gray"}
    for cat, color in color_map.items():
        mask = df_info["category"] == cat
        plt.scatter(df_info.loc[mask, "tsne_mean_1"], df_info.loc[mask, "tsne_mean_2"],
                    label=cat, c=color, alpha=0.7, edgecolor='k', linewidths=0.2)
    plt.title("t-SNE (260-dim) of Enzyme Embeddings (colored by Category)")
    plt.xlabel("t-SNE 1"); plt.ylabel("t-SNE 2")
    plt.legend(title="Category")
    plt.tight_layout()
    out_tsne_mean_cat = os.path.join(results_dir, "tsne_mean_category.png")
    plt.savefig(out_tsne_mean_cat, dpi=120)
    plt.close()

    # t-SNE on 2080-dim layer-concat
    if X_lc is not None:
        tsne_lc = TSNE(n_components=2, perplexity=30, random_state=42)
        X_tsne_lc = tsne_lc.fit_transform(X_lc_np)
        df_info["tsne_lc_1"] = X_tsne_lc[:, 0]
        df_info["tsne_lc_2"] = X_tsne_lc[:, 1]

        plt.figure(figsize=(7, 6))
        for cat, color in color_map.items():
            mask = df_info["category"] == cat
            plt.scatter(df_info.loc[mask, "tsne_lc_1"], df_info.loc[mask, "tsne_lc_2"],
                        label=cat, c=color, alpha=0.7, edgecolor='k', linewidths=0.2)
        plt.title("t-SNE (2080-dim) of Enzyme Embeddings (colored by Category)")
        plt.xlabel("t-SNE 1"); plt.ylabel("t-SNE 2")
        plt.legend(title="Category")
        plt.tight_layout()
        out_tsne_lc_cat = os.path.join(results_dir, "tsne_lc_category.png")
        plt.savefig(out_tsne_lc_cat, dpi=120)
        plt.close()
        print(f"[INFO] Saved t-SNE category plots to:\n  {out_tsne_mean_cat}\n  {out_tsne_lc_cat}")
    else:
        out_tsne_lc_cat = None
        print(f"[INFO] Saved t-SNE category plot to:\n  {out_tsne_mean_cat}")

    # UMAP on 260-dim mean-pooled
    print("[INFO] Running UMAP on all embeddings (260-dim and 2080-dim) for visualization...")
    umap_model_mean = umap.UMAP(n_components=2, n_neighbors=5, min_dist=0.3, random_state=42)
    X_umap_mean = umap_model_mean.fit_transform(X_mean_np)
    df_info["umap_mean_1"] = X_umap_mean[:, 0]
    df_info["umap_mean_2"] = X_umap_mean[:, 1]

    plt.figure(figsize=(7, 6))
    for cat, color in color_map.items():
        mask = df_info["category"] == cat
        plt.scatter(df_info.loc[mask, "umap_mean_1"], df_info.loc[mask, "umap_mean_2"],
                    label=cat, c=color, alpha=0.7, edgecolor='k', linewidths=0.2)
    plt.title("UMAP (260-dim) of Enzyme Embeddings (colored by Category)")
    plt.xlabel("UMAP 1"); plt.ylabel("UMAP 2")
    plt.legend(title="Category")
    plt.tight_layout()
    out_umap_mean_cat = os.path.join(results_dir, "umap_mean_category.png")
    plt.savefig(out_umap_mean_cat, dpi=120)
    plt.close()

    # UMAP on 2080-dim layer-concat
    if X_lc is not None:
        umap_model_lc = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
        X_umap_lc = umap_model_lc.fit_transform(X_lc_np)
        df_info["umap_lc_1"] = X_umap_lc[:, 0]
        df_info["umap_lc_2"] = X_umap_lc[:, 1]

        plt.figure(figsize=(7, 6))
        for cat, color in color_map.items():
            mask = df_info["category"] == cat
            plt.scatter(df_info.loc[mask, "umap_lc_1"], df_info.loc[mask, "umap_lc_2"],
                        label=cat, c=color, alpha=0.7, edgecolor='k', linewidths=0.2)
        plt.title("UMAP (2080-dim) of Enzyme Embeddings (colored by Category)")
        plt.xlabel("UMAP 1"); plt.ylabel("UMAP 2")
        plt.legend(title="Category")
        plt.tight_layout()
        out_umap_lc_cat = os.path.join(results_dir, "umap_lc_category.png")
        plt.savefig(out_umap_lc_cat, dpi=120)
        plt.close()
        print(f"[INFO] Saved UMAP category plots to:\n  {out_umap_mean_cat}\n  {out_umap_lc_cat}")
    else:
        out_umap_lc_cat = None
        print(f"[INFO] Saved UMAP category plot to:\n  {out_umap_mean_cat}")


# Helper: Cluster-based train/test split at 80% ID (Kroll et al. 2023 ; 10.1038/s41467-023-38347-2)
def cluster_based_split(fasta_file, results_dir, fasta_list):
    """
    Perform 80% ID-based CD-HIT clustering (as per Kroll et al. 2023) 
    and split fasta_list into train and test indices.
    Returns (train_idx, test_idx).
    """
    fasta_dir = os.path.dirname(fasta_file)
    fasta_base = os.path.splitext(os.path.basename(fasta_file))[0]
    cluster_folder = os.path.join(results_dir, "clusters_80")
    os.makedirs(cluster_folder, exist_ok=True)
    # Run CD-HIT clustering
    cluster_all_levels_80(fasta_dir, cluster_folder, filename=fasta_base)
    df_80 = find_cluster_members_80(folder=cluster_folder, filename=fasta_base)
    # Assign clusters to each sequence
    UNIPROT_df = pd.DataFrame({"Uniprot ID": fasta_list})
    UNIPROT_df["cluster"] = np.nan
    for _, row in df_80.iterrows():
        member_id = row["member"]
        try:
            idx = fasta_list.index(member_id)
            UNIPROT_df.loc[idx, "cluster"] = row["cluster"]
        except ValueError:
            print(f"[WARN] Sequence {member_id} not found in fasta_list; skipping.")
    # Shuffle clusters and split
    clusters = UNIPROT_df["cluster"].dropna().unique().tolist()
    random.seed(42)
    random.shuffle(clusters)
    n_train = int(0.85 * len(clusters))
    train_clusters = set(clusters[:n_train])
    UNIPROT_df["split"] = UNIPROT_df["cluster"].apply(lambda c: "train" if c in train_clusters else "test")
    train_idx = UNIPROT_df.index[UNIPROT_df["split"] == "train"].tolist()
    test_idx  = UNIPROT_df.index[UNIPROT_df["split"] == "test"].tolist()
    print(f"[INFO] Cluster-based split: {len(train_idx)} train, {len(test_idx)} test enzymes.")
    return train_idx, test_idx

####### 11) Sequence Clustering Helper Functions #######
# ----- 80% ID CLUSTER‐BASED SPLIT (Kroll et al. 2023) -----
# All code from data_preprocessing.py from Kroll et al. 2023 (10.1038/s41467-023-38347-2)

def cluster_all_levels_80(start_folder, cluster_folder, filename):
    '''
    Run cd-hit on fasta file to cluster on all levels
    '''
    mem = 2000  # memory in mb

    cutoff = 1.0
    outfile = join(cluster_folder, '%s_clustered_sequences_%s.fasta' % (filename, str(int(cutoff * 100))))
    if not exists(outfile):
        run_cd_hit(infile=join(start_folder, '%s.fasta' % filename), outfile=outfile, cutoff=cutoff, memory=mem)

    cutoff = 0.9
    outfile = join(cluster_folder, '%s_clustered_sequences_%s.fasta' % (filename, str(int(cutoff * 100))))
    if not exists(outfile):
        run_cd_hit(infile=join(cluster_folder, '%s_clustered_sequences_100.fasta' % filename), outfile=outfile,
                   cutoff=cutoff, memory=mem)
        
    cutoff = 0.8
    outfile = join(cluster_folder, '%s_clustered_sequences_%s.fasta' % (filename, str(int(cutoff * 100))))
    if not exists(outfile):
        run_cd_hit(infile=join(cluster_folder, '%s_clustered_sequences_90.fasta' % filename), outfile=outfile,
                   cutoff=cutoff, memory=mem)

def find_cluster_members_80(folder, filename):
    '''
    Go through the cluster files and collect
    all the cluster members, while indicating
    which belongs where.
    '''
    # get a list of filenames
    CLUSTER_FILES = [
        join(folder, filename + f"_clustered_sequences_{sim}.fasta.clstr")
        for sim in [100, 90, 80]
    ]

    # collect all cluster members
    clusters = scale_up_cd_hit(CLUSTER_FILES)
    ind_clusters = {}
    i = 0
    for clus in clusters:
        ind_clusters[i] = [clus] + clusters[clus]
        i += 1

    # convert to format that is suitable for data frames
    clusters_for_df = {'cluster': [], 'member': []}
    for ind in ind_clusters:
        for member in ind_clusters[ind]:
            clusters_for_df['cluster'].append(ind)
            clusters_for_df['member'].append(member)

    df = pd.DataFrame.from_dict(clusters_for_df, orient='columns')

    return df

def run_cd_hit(infile, outfile, cutoff, memory):
    '''
    Run a specific cd-hit command
    '''
    # get the right word size for the cutoff
    if cutoff < 0.5:
        word = 2
    elif cutoff < 0.6:
        word = 3
    elif cutoff < 0.7:
        word = 4
    else:
        word = 5

    mycmd = '%s -i %s -o %s -c %s -n %s -T 1 -M %s -d 0' % ('cd-hit', infile, outfile, cutoff, word, memory)
    print(mycmd)
    process = subprocess.Popen(mycmd, shell=True, stdout=subprocess.PIPE)
    process.wait()

def scale_up_cd_hit(paths_to_clstr):
    '''
    Hierarchically expand CD-hit clusters.

    Parameters
    ----------
    paths_to_clstr: list[str]
        paths to rest of the cd-hit output files, sorted by
        decreasing similarity (first is 100).

    Output
    ------
    clust_now: dict
        id: ids

    '''
    clust_above = parse_cd_hit(paths_to_clstr[0])

    for path in paths_to_clstr[1:]:
        clust_now = parse_cd_hit(path)
        for center in clust_now:
            clust_now[center] += [
                seq
                for a_center in clust_now[center] + [center]
                for seq in clust_above[a_center]
            ]
        clust_above = clust_now

    return clust_above

def parse_cd_hit(path_to_clstr):
    '''
    Gather the clusters of CD-hit output `path_to_clust` into a dict.
    '''
    # setup regular expressions for parsing
    pat_id = re.compile(r">(.+?)\.\.\.")
    is_center = re.compile(r">(.+?)\.\.\. \*")

    with open(path_to_clstr) as f:
        clusters = {}
        cluster = []
        id_clust = None
        next(f)  # advance first cluster header
        for line in f:
            if line.startswith(">"):
                # if cluster ended, flush seq ids to it
                clusters[id_clust] = cluster
                cluster = []
                continue
            match = pat_id.search(line)
            if match:
                if is_center.search(line):
                    id_clust = match[1]
                else:
                    cluster.append(match[1])
        clusters[id_clust] = cluster
    return clusters

####### 12) Main() #######

def main():
    args = parse_args()
    # -------- Device setup (allowing 'mps', 'cuda', or fallback) --------
    device_str = args.device.lower()
    if device_str == "mps":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            print("[WARNING] MPS not available, falling back to CPU")
            device = torch.device("cpu")
    elif device_str == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            print("[WARNING] CUDA not available, falling back to CPU")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    print(f"[INFO] Using device: {device}")
    # -------- Build or load feature tensors + labels --------
    X_mean_all, X_lc_all, y_arom_all, y_alip_all, fasta_list_all = build_feature_and_labels(
        db_path=args.db,
        structures_dir=args.structures_dir,
        cache_file=args.cache_file
    )
    N = X_mean_all.size(0)
    print(f"[INFO] Loaded embeddings for {N} enzymes; "
          f"Mean-pooled dim = {X_mean_all.size(1)}")
    print("[INFO] Example labels (first 5):")
    for i in range(min(5, N)):
        print(f"  {fasta_list_all[i]} → aromatic={int(y_arom_all[i].item())}, aliphatic={int(y_alip_all[i].item())}")
    
    # Cluster-based train/test split (80% ID cutoff)
    train_idx, test_idx = cluster_based_split(
        args.fasta_file, args.results_dir, fasta_list_all
    )

    X_mean_train = X_mean_all[train_idx]
    y_ar_train   = y_arom_all[train_idx]
    y_al_train   = y_alip_all[train_idx]
    fasta_train  = [fasta_list_all[i] for i in train_idx]
    X_mean_test  = X_mean_all[test_idx]
    y_ar_test    = y_arom_all[test_idx]
    y_al_test    = y_alip_all[test_idx]
    fasta_test   = [fasta_list_all[i] for i in test_idx]
    print(f"[INFO] Cluster-based split: {len(train_idx)} train, {len(test_idx)} test enzymes.")
    
    # -------- Run 5-fold cross-validation on TRAIN set --------
    cross_validate_meanpooled(
        X_mean=X_mean_train,
        y_arom=y_ar_train,
        y_alip=y_al_train,
        fasta_list=fasta_train,
        results_dir=args.results_dir
    )
    
    # -------- Evaluate final performance on TEST set --------
    print("[INFO] Evaluating final models on hold-out TEST set...")
    # Prepare numpy arrays
    Xtr, ytr_ar, ytr_al = X_mean_train.cpu().numpy(), y_ar_train.cpu().numpy(), y_al_train.cpu().numpy()
    Xte, yte_ar, yte_al = X_mean_test.cpu().numpy(), y_ar_test.cpu().numpy(), y_al_test.cpu().numpy()

    test_results = {}
    # Prepare variables to hold trained models
    lr_ar_l2 = lr_al_l2 = lr_ar_l1 = lr_al_l1 = None
    for penalty, solver, label in [
        ('l2','lbfgs','l2'),
        ('l1','saga','l1')
    ]:
        # Evaluate aromatic head
        model_ar, metrics_ar = evaluate_logistic_head(Xtr, ytr_ar, Xte, yte_ar, penalty, solver)
        # Save metrics for ROC plotting
        test_results[f'mp_logistic_{label}'] = {
            'arom_auc':      round(metrics_ar['auc'],5),
            'arom_prec':     round(metrics_ar['precision'],5),
            'arom_rec':      round(metrics_ar['recall'],5),
            'arom_f1':       round(metrics_ar['f1'],5),
            'arom_opt_thresh': round(metrics_ar['opt_thresh'],5),
            'arom_fpr':      round(metrics_ar['fpr'],5),
            'arom_fnr':      round(metrics_ar['fnr'],5),
            # Save ROC curve arrays for plotting
            'arom_fpr_curve': metrics_ar['fpr_curve'].tolist(),
            'arom_tpr_curve': metrics_ar['tpr_curve'].tolist(),
            'arom_opt_ix': int(metrics_ar['opt_ix']),
        }
        # Evaluate aliphatic head
        model_al, metrics_al = evaluate_logistic_head(Xtr, ytr_al, Xte, yte_al, penalty, solver)
        test_results[f'mp_logistic_{label}'].update({
            'alip_auc':      round(metrics_al['auc'],5),
            'alip_prec':     round(metrics_al['precision'],5),
            'alip_rec':      round(metrics_al['recall'],5),
            'alip_f1':       round(metrics_al['f1'],5),
            'alip_opt_thresh': round(metrics_al['opt_thresh'],5),
            'alip_fpr':      round(metrics_al['fpr'],5),
            'alip_fnr':      round(metrics_al['fnr'],5),
            'alip_fpr_curve': metrics_al['fpr_curve'].tolist(),
            'alip_tpr_curve': metrics_al['tpr_curve'].tolist(),
            'alip_opt_ix': int(metrics_al['opt_ix']),
        })
        # Keep references to final models for saving
        if label == 'l2':
            lr_ar_l2 = model_ar
            lr_al_l2 = model_al
        else:
            lr_ar_l1 = model_ar
            lr_al_l1 = model_al
        # Plot both curves
        plot_and_save_roc(metrics_ar['fpr_curve'], metrics_ar['tpr_curve'], metrics_ar['opt_ix'],
                          metrics_ar['auc'], metrics_ar['opt_thresh'], args.results_dir, f"aromatic_{label}")
        plot_and_save_roc(metrics_al['fpr_curve'], metrics_al['tpr_curve'], metrics_al['opt_ix'],
                          metrics_al['auc'], metrics_al['opt_thresh'], args.results_dir, f"aliphatic_{label}")

    # Save test-summary JSON (remove curve arrays for brevity)
    for v in test_results.values():
        v.pop('arom_fpr_curve', None)
        v.pop('arom_tpr_curve', None)
        v.pop('alip_fpr_curve', None)
        v.pop('alip_tpr_curve', None)
        v.pop('arom_opt_ix', None)
        v.pop('alip_opt_ix', None)
    out_test_json = os.path.join(args.results_dir, "test_summary.json")
    with open(out_test_json, "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"[INFO] Saved TEST set summary to {out_test_json}")
    # Save trained models
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, "mp_logistic_l2_model_aromatic.pkl"), "wb") as f:
        pickle.dump(lr_ar_l2, f)
    with open(os.path.join(args.results_dir, "mp_logistic_l2_model_aliphatic.pkl"), "wb") as f:
        pickle.dump(lr_al_l2, f)
    with open(os.path.join(args.results_dir, "mp_logistic_l1_model_aromatic.pkl"), "wb") as f:
        pickle.dump(lr_ar_l1, f)
    with open(os.path.join(args.results_dir, "mp_logistic_l1_model_aliphatic.pkl"), "wb") as f:
        pickle.dump(lr_al_l1, f)
    print(f"[INFO] Saved trained logistic regression models to {args.results_dir}")


if __name__ == "__main__":
    main()
