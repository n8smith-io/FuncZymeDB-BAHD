#!/usr/bin/env python3
"""
train_donor_classifier.py

v2

Fetch embeddings for each enzyme (by fasta_id), build binary labels for "aromatic donor" and "aliphatic donor",
and perform 5-fold stratified cross-validation on four different models:
  1) Layer-concatenated logistic regression (2 080 dims)
  2) Layer-concatenated one-layer MLP (2 080 → 128 → 2)
  3) Mean-pooled logistic regression (260 dims)
  4) Mean-pooled one-layer MLP (260 → 128 → 2)

We compute AUC, precision, recall, and F1 for both “aromatic” and “aliphatic” heads in each fold.

Usage:
    python ML/train_donor_classifier.py \
        --db BAHDv5.pfam.og.structure.json \
        --structures_dir structure/structures/ \
        --cache_file ML/cache.pt \
        --results_dir ML/results \
        --device mps \
        [--epochs 50] \
        [--batch-size 16] \
        [--lr 1e-4]

If --cache_file exists, the script will load cached tensors (X_mean, X_layerconcat, y_arom, y_alip, fasta_list).
Otherwise it will build them from scratch (loading each `_function_logits.pt`), then save to cache_file.
All t-SNE plots and JSON summaries go under `--results_dir`.
"""

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd
#from umap import UMAP

####### 1) Argument parsing #######

def parse_args():
    p = argparse.ArgumentParser(
        description="5-fold CV for two-head BCE classifier (aromatic & aliphatic) on ESM function embeddings."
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
        help="Directory where t-SNE plots and JSON summary will be saved."
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Torch device to use (e.g. 'cpu', 'cuda', or 'mps')."
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs to train MLPs."
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for MLP training."
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for MLPs."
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

    # 1) Load combined DB
    fasta_to_compounds, compound_flags = load_combined_db(db_path)

    # 2) Find fasta_ids with embeddings
    fasta_list = find_fasta_with_function_logits(structures_dir)
    if not fasta_list:
        raise RuntimeError(f"No function_logits found under {structures_dir}")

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
            "fasta_list": fasta_list
        }, cache_file)

    return X_mean, X_lc, y_arom, y_alip, fasta_list


####### 6) PyTorch Dataset for MLP training #######

class EnzymeDataset(Dataset):
    """
    A simple torch Dataset holding:
      - X: [N, D] float32 tensor of embeddings
      - y_arom: [N] float32 tensor in {0,1}
      - y_alip: [N] float32 tensor in {0,1}
    """
    def __init__(self, X: torch.Tensor, y_arom: torch.Tensor, y_alip: torch.Tensor):
        super().__init__()
        assert X.size(0) == y_arom.size(0) == y_alip.size(0)
        self.X = X
        self.y_arom = y_arom
        self.y_alip = y_alip

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.y_arom[idx], self.y_alip[idx]


####### 7) Two-head MLP (“DonorNet”) #######

class DonorNet(nn.Module):
    """
    Simple two-head MLP to predict aromatic & aliphatic flags.
    Input_dim → hidden_dim (ReLU, Dropout) → 2 outputs (logits for each head).
    """
    def __init__(self, input_dim, hidden_dim=128, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x):
        return self.net(x)  # [B, 2]


####### 8) Logistic Regression and MLP Helper Functions #######

def train_and_eval_logistic(
    X_train_np, y_train_np, X_val_np, y_val_np,
    pos_label=1
):
    """
    Train a regularized logistic regression (with C tuned via 3-fold CV) for a single head.
    Returns (auc, prec, rec, f1).
    """
    # Use LogisticRegressionCV to tune C for regularization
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
    # Optionally, print chosen C:
    # print(f"[INFO] Chosen C for head: {lr.C_}")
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
    Wrapper that runs train_and_eval_logistic for both heads, returning:
        (auc_ar, prec_ar, rec_ar, f1_ar, auc_al, prec_al, rec_al, f1_al)
    """
    # Head A: aromatic
    auc_ar, prec_ar, rec_ar, f1_ar = train_and_eval_logistic(
        X_train_np, y_ar_train_np, X_val_np, y_ar_val_np
    )
    # Head B: aliphatic
    auc_al, prec_al, rec_al, f1_al = train_and_eval_logistic(
        X_train_np, y_al_train_np, X_val_np, y_al_val_np
    )

    return (auc_ar, prec_ar, rec_ar, f1_ar,
            auc_al, prec_al, rec_al, f1_al)


def train_and_eval_mlp(
    X_train, y_ar_train, y_al_train,
    X_val,   y_ar_val,   y_al_val,
    input_dim, hidden_dim, dropout_p,
    device, epochs=50, batch_size=16, lr=1e-4
):
    """
    Train a two‐head MLP (DonorNet) on the training split and evaluate on validation split.
    Returns: (auc_ar, prec_ar, rec_ar, f1_ar, auc_al, prec_al, rec_al, f1_al).
    """
    # Move all data to device
    X_tr = X_train.to(device)
    X_va = X_val.to(device)
    y_ar_tr = y_ar_train.to(device)
    y_al_tr = y_al_train.to(device)
    y_ar_va = y_ar_val.to(device)
    y_al_va = y_al_val.to(device)

    # Build Datasets + DataLoaders
    train_ds = EnzymeDataset(X_tr, y_ar_tr, y_al_tr)
    val_ds   = EnzymeDataset(X_va, y_ar_va, y_al_va)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    # Initialize model & optimizer
    model = DonorNet(input_dim=input_dim, hidden_dim=hidden_dim, dropout_p=dropout_p).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    # Training loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, y_ar, y_al in train_loader:
            xb = xb.to(device)
            y_ar = y_ar.to(device)
            y_al = y_al.to(device)

            logits = model(xb)            # [B, 2]
            log_ar = logits[:, 0]         # [B]
            log_al = logits[:, 1]         # [B]

            loss_ar = criterion(log_ar, y_ar)
            loss_al = criterion(log_al, y_al)
            loss = loss_ar + loss_al

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        # We do not print per-epoch metrics here (for cross-validation we just want final val metrics).
        # But you could keep a verbose flag if desired.

    # After training, evaluate on validation set
    model.eval()
    ar_logits_list = []
    al_logits_list = []
    truth_ar_list = []
    truth_al_list = []
    with torch.no_grad():
        for xb, y_ar, y_al in val_loader:
            xb = xb.to(device)
            y_ar = y_ar.to(device)
            y_al = y_al.to(device)
            logits = model(xb)
            ar_logits_list.append(logits[:, 0].cpu())
            al_logits_list.append(logits[:, 1].cpu())
            truth_ar_list.append(y_ar.cpu())
            truth_al_list.append(y_al.cpu())

    all_ar_logits = torch.cat(ar_logits_list).numpy()
    all_al_logits = torch.cat(al_logits_list).numpy()
    all_truth_ar = torch.cat(truth_ar_list).numpy()
    all_truth_al = torch.cat(truth_al_list).numpy()

    # AUC (raw logits can be passed directly)
    auc_ar = roc_auc_score(all_truth_ar, all_ar_logits)
    auc_al = roc_auc_score(all_truth_al, all_al_logits)

    # Convert logits → probabilities → binary preds at 0.5
    ar_probs = 1.0 / (1.0 + np.exp(-all_ar_logits))
    al_probs = 1.0 / (1.0 + np.exp(-all_al_logits))
    ar_preds = (ar_probs >= 0.5).astype(int)
    al_preds = (al_probs >= 0.5).astype(int)

    prec_ar = precision_score(all_truth_ar, ar_preds, zero_division=0)
    rec_ar  = recall_score(all_truth_ar, ar_preds, zero_division=0)
    f1_ar   = f1_score(all_truth_ar, ar_preds, zero_division=0)

    prec_al = precision_score(all_truth_al, al_preds, zero_division=0)
    rec_al  = recall_score(all_truth_al, al_preds, zero_division=0)
    f1_al   = f1_score(all_truth_al, al_preds, zero_division=0)

    return (auc_ar, prec_ar, rec_ar, f1_ar,
            auc_al, prec_al, rec_al, f1_al)


####### 9) Main cross-validation loop #######

def cross_validate(
    X_mean, X_lc, y_arom, y_alip, fasta_list,
    device, epochs, batch_size, lr,
    results_dir
):
    """
    Perform 5-fold stratified CV on four models:
      - 'lc_logistic'
      - 'lc_mlp'
      - 'mp_logistic'
      - 'mp_mlp'
    Save t-SNE plots and a JSON summary in results_dir.
    """
    os.makedirs(results_dir, exist_ok=True)

    N = X_mean.size(0)
    # Build 4-way class for stratification:
    y_class = (y_arom.long() * 2 + y_alip.long()).numpy()  # shape [N]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # We will collect results in a dict-of-lists, then average at the end
    results = {
        "lc_logistic":  {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                         "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
        "lc_logistic_l1":  {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                            "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
        "lc_mlp":       {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                         "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
        "mp_logistic":  {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                         "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
        "mp_mlp":       {"arom_auc": [], "arom_prec": [], "arom_rec": [], "arom_f1": [],
                         "alip_auc": [], "alip_prec": [], "alip_rec": [], "alip_f1": []},
    }

    fold_idx = 0
    for train_idx, val_idx in skf.split(np.zeros(N), y_class):
        fold_idx += 1
        print(f"\n[INFO] Starting fold {fold_idx}/5 ...")

        # Split features + labels
        X_tr_mean = X_mean[train_idx]  # [N_tr, 260]
        X_va_mean = X_mean[val_idx]    # [N_va, 260]
        X_tr_lc   = X_lc[train_idx]    # [N_tr, 2080]
        X_va_lc   = X_lc[val_idx]      # [N_va, 2080]

        y_ar_tr = y_arom[train_idx]
        y_ar_va = y_arom[val_idx]
        y_al_tr = y_alip[train_idx]
        y_al_va = y_alip[val_idx]

        # Convert training/validation splits to numpy for logistic
        X_tr_mean_np = X_tr_mean.cpu().numpy()
        X_va_mean_np = X_va_mean.cpu().numpy()
        X_tr_lc_np = X_tr_lc.cpu().numpy()
        X_va_lc_np = X_va_lc.cpu().numpy()

        y_ar_tr_np = y_ar_tr.cpu().numpy()
        y_ar_va_np = y_ar_va.cpu().numpy()
        y_al_tr_np = y_al_tr.cpu().numpy()
        y_al_va_np = y_al_va.cpu().numpy()

        #### 9.1) Layer-Concatenated Logistic Regression ####
        auc_ar_lc, prec_ar_lc, rec_ar_lc, f1_ar_lc, \
        auc_al_lc, prec_al_lc, rec_al_lc, f1_al_lc = evaluate_logistic_pair(
            X_tr_lc_np, y_ar_tr_np, y_al_tr_np, X_va_lc_np, y_ar_va_np, y_al_va_np
        )
        results["lc_logistic"]["arom_auc"].append(auc_ar_lc)
        results["lc_logistic"]["arom_prec"].append(prec_ar_lc)
        results["lc_logistic"]["arom_rec"].append(rec_ar_lc)
        results["lc_logistic"]["arom_f1"].append(f1_ar_lc)
        results["lc_logistic"]["alip_auc"].append(auc_al_lc)
        results["lc_logistic"]["alip_prec"].append(prec_al_lc)
        results["lc_logistic"]["alip_rec"].append(rec_al_lc)
        results["lc_logistic"]["alip_f1"].append(f1_al_lc)

        print(f"  [Fold {fold_idx}] LC-Logistic → Arom: AUC={auc_ar_lc:.3f}, Prec={prec_ar_lc:.3f}, Rec={rec_ar_lc:.3f}, F1={f1_ar_lc:.3f} | "
              f"Alip: AUC={auc_al_lc:.3f}, Prec={prec_al_lc:.3f}, Rec={rec_al_lc:.3f}, F1={f1_al_lc:.3f}")

        #### 9.1b) Layer-Concatenated Logistic Regression with L1 penalty ####
        # Use LogisticRegressionCV with penalty='l1', solver='saga'
        def train_and_eval_logistic_l1(X_train_np, y_train_np, X_val_np, y_val_np, pos_label=1):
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

        auc_ar_l1, prec_ar_l1, rec_ar_l1, f1_ar_l1 = train_and_eval_logistic_l1(
            X_tr_lc_np, y_ar_tr_np, X_va_lc_np, y_ar_va_np
        )
        auc_al_l1, prec_al_l1, rec_al_l1, f1_al_l1 = train_and_eval_logistic_l1(
            X_tr_lc_np, y_al_tr_np, X_va_lc_np, y_al_va_np
        )
        results["lc_logistic_l1"]["arom_auc"].append(auc_ar_l1)
        results["lc_logistic_l1"]["arom_prec"].append(prec_ar_l1)
        results["lc_logistic_l1"]["arom_rec"].append(rec_ar_l1)
        results["lc_logistic_l1"]["arom_f1"].append(f1_ar_l1)
        results["lc_logistic_l1"]["alip_auc"].append(auc_al_l1)
        results["lc_logistic_l1"]["alip_prec"].append(prec_al_l1)
        results["lc_logistic_l1"]["alip_rec"].append(rec_al_l1)
        results["lc_logistic_l1"]["alip_f1"].append(f1_al_l1)

        print(f"  [Fold {fold_idx}] LC-Logistic-L1 → Arom: AUC={auc_ar_l1:.3f}, Prec={prec_ar_l1:.3f}, Rec={rec_ar_l1:.3f}, F1={f1_ar_l1:.3f} | "
              f"Alip: AUC={auc_al_l1:.3f}, Prec={prec_al_l1:.3f}, Rec={rec_al_l1:.3f}, F1={f1_al_l1:.3f}")

        #### 9.2) Layer-Concatenated MLP (2 080 → 128 → 2) ####
        (auc_ar_lc_mlp, prec_ar_lc_mlp, rec_ar_lc_mlp, f1_ar_lc_mlp,
         auc_al_lc_mlp, prec_al_lc_mlp, rec_al_lc_mlp, f1_al_lc_mlp) = train_and_eval_mlp(
            X_tr_lc, y_ar_tr, y_al_tr,
            X_va_lc, y_ar_va, y_al_va,
            input_dim=2080, hidden_dim=128, dropout_p=0.2,
            device=device, epochs=epochs, batch_size=batch_size, lr=lr
        )
        results["lc_mlp"]["arom_auc"].append(auc_ar_lc_mlp)
        results["lc_mlp"]["arom_prec"].append(prec_ar_lc_mlp)
        results["lc_mlp"]["arom_rec"].append(rec_ar_lc_mlp)
        results["lc_mlp"]["arom_f1"].append(f1_ar_lc_mlp)
        results["lc_mlp"]["alip_auc"].append(auc_al_lc_mlp)
        results["lc_mlp"]["alip_prec"].append(prec_al_lc_mlp)
        results["lc_mlp"]["alip_rec"].append(rec_al_lc_mlp)
        results["lc_mlp"]["alip_f1"].append(f1_al_lc_mlp)

        print(f"  [Fold {fold_idx}] LC-MLP → Arom: AUC={auc_ar_lc_mlp:.3f}, Prec={prec_ar_lc_mlp:.3f}, "
              f"Rec={rec_ar_lc_mlp:.3f}, F1={f1_ar_lc_mlp:.3f} | "
              f"Alip: AUC={auc_al_lc_mlp:.3f}, Prec={prec_al_lc_mlp:.3f}, "
              f"Rec={rec_al_lc_mlp:.3f}, F1={f1_al_lc_mlp:.3f}")

        #### 9.3) Mean-Pooled Logistic Regression (260 dims) ####
        auc_ar_mp, prec_ar_mp, rec_ar_mp, f1_ar_mp, \
        auc_al_mp, prec_al_mp, rec_al_mp, f1_al_mp = evaluate_logistic_pair(
            X_tr_mean_np, y_ar_tr_np, y_al_tr_np,
            X_va_mean_np, y_ar_va_np, y_al_va_np
        )
        results["mp_logistic"]["arom_auc"].append(auc_ar_mp)
        results["mp_logistic"]["arom_prec"].append(prec_ar_mp)
        results["mp_logistic"]["arom_rec"].append(rec_ar_mp)
        results["mp_logistic"]["arom_f1"].append(f1_ar_mp)
        results["mp_logistic"]["alip_auc"].append(auc_al_mp)
        results["mp_logistic"]["alip_prec"].append(prec_al_mp)
        results["mp_logistic"]["alip_rec"].append(rec_al_mp)
        results["mp_logistic"]["alip_f1"].append(f1_al_mp)

        print(f"  [Fold {fold_idx}] MP-Logistic → Arom: AUC={auc_ar_mp:.3f}, Prec={prec_ar_mp:.3f}, "
              f"Rec={rec_ar_mp:.3f}, F1={f1_ar_mp:.3f} | "
              f"Alip: AUC={auc_al_mp:.3f}, Prec={prec_al_mp:.3f}, "
              f"Rec={rec_al_mp:.3f}, F1={f1_al_mp:.3f}")

        #### 9.4) Mean-Pooled MLP (260 → 128 → 2) ####
        (auc_ar_mp_mlp, prec_ar_mp_mlp, rec_ar_mp_mlp, f1_ar_mp_mlp,
         auc_al_mp_mlp, prec_al_mp_mlp, rec_al_mp_mlp, f1_al_mp_mlp) = train_and_eval_mlp(
            X_tr_mean, y_ar_tr, y_al_tr,
            X_va_mean, y_ar_va, y_al_va,
            input_dim=260, hidden_dim=128, dropout_p=0.2,
            device=device, epochs=epochs, batch_size=batch_size, lr=lr
        )
        results["mp_mlp"]["arom_auc"].append(auc_ar_mp_mlp)
        results["mp_mlp"]["arom_prec"].append(prec_ar_mp_mlp)
        results["mp_mlp"]["arom_rec"].append(rec_ar_mp_mlp)
        results["mp_mlp"]["arom_f1"].append(f1_ar_mp_mlp)
        results["mp_mlp"]["alip_auc"].append(auc_al_mp_mlp)
        results["mp_mlp"]["alip_prec"].append(prec_al_mp_mlp)
        results["mp_mlp"]["alip_rec"].append(rec_al_mp_mlp)
        results["mp_mlp"]["alip_f1"].append(f1_al_mp_mlp)

        print(f"  [Fold {fold_idx}] MP-MLP → Arom: AUC={auc_ar_mp_mlp:.3f}, Prec={prec_ar_mp_mlp:.3f}, "
              f"Rec={rec_ar_mp_mlp:.3f}, F1={f1_ar_mp_mlp:.3f} | "
              f"Alip: AUC={auc_al_mp_mlp:.3f}, Prec={prec_al_mp_mlp:.3f}, "
              f"Rec={rec_al_mp_mlp:.3f}, F1={f1_al_mp_mlp:.3f}")

    # End of 5 folds

    # 10) After CV: average and save JSON summary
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

    # 11) t-SNE on all embeddings (concatenate train+val) for visualization
    # We color by aromatic and by aliphatic separately
    print("[INFO] Running t-SNE on all mean-pooled embeddings for visualization...")
    X_all_np = X_mean.cpu().numpy()
    y_ar_all = y_arom.cpu().numpy()
    y_al_all = y_alip.cpu().numpy()
    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(X_all_np)

    # Plot 1: colored by aromatic label
    plt.figure(figsize=(7, 6))
    scatter1 = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_ar_all, cmap="coolwarm", alpha=0.7)
    plt.title("t-SNE of Enzyme Embeddings (colored by Aromatic Donor)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    cbar1 = plt.colorbar(scatter1, ticks=[0, 1])
    cbar1.set_label("Aromatic Donor")
    plt.tight_layout()
    out_tsne_ar = os.path.join(results_dir, "tsne_aromatic.png")
    plt.savefig(out_tsne_ar, dpi=120)
    plt.close()

    # Plot 2: colored by aliphatic label
    plt.figure(figsize=(7, 6))
    scatter2 = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_al_all, cmap="coolwarm", alpha=0.7)
    plt.title("t-SNE of Enzyme Embeddings (colored by Aliphatic Donor)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    cbar2 = plt.colorbar(scatter2, ticks=[0, 1])
    cbar2.set_label("Aliphatic Donor")
    plt.tight_layout()
    out_tsne_al = os.path.join(results_dir, "tsne_aliphatic.png")
    plt.savefig(out_tsne_al, dpi=120)
    plt.close()

    # Plot 3: colored by category (aromatic-only, aliphatic-only, both, none)
    # Build categories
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
    df_tsne = pd.DataFrame({
        "tsne1": X_tsne[:, 0],
        "tsne2": X_tsne[:, 1],
        "category": categories
    })
    color_map = {"aromatic": "red", "aliphatic": "blue", "both": "green", "none": "gray"}
    plt.figure(figsize=(7, 6))
    for cat, color in color_map.items():
        mask = df_tsne["category"] == cat
        plt.scatter(df_tsne.loc[mask, "tsne1"], df_tsne.loc[mask, "tsne2"], label=cat, c=color, alpha=0.7, edgecolor='k', linewidths=0.2)
    plt.title("t-SNE of Enzyme Embeddings (colored by Category)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title="Category")
    plt.tight_layout()
    out_tsne_cat = os.path.join(results_dir, "tsne_category.png")
    plt.savefig(out_tsne_cat, dpi=120)
    plt.close()

    print(f"[INFO] Saved t-SNE plots to:\n  {out_tsne_ar}\n  {out_tsne_al}\n  {out_tsne_cat}")

    """
    # 12) UMAP on all embeddings for visualization
    print("[INFO] Running UMAP on all mean-pooled embeddings for visualization...")
    umap_model = UMAP(n_components=2, random_state=42)
    X_umap = umap_model.fit_transform(X_all_np)

    # Plot 1: colored by aromatic label (UMAP)
    plt.figure(figsize=(7, 6))
    scatter_u1 = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y_ar_all, cmap="coolwarm", alpha=0.7)
    plt.title("UMAP of Enzyme Embeddings (colored by Aromatic Donor)")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    cbar_u1 = plt.colorbar(scatter_u1, ticks=[0, 1])
    cbar_u1.set_label("Aromatic Donor")
    plt.tight_layout()
    out_umap_ar = os.path.join(results_dir, "umap_aromatic.png")
    plt.savefig(out_umap_ar, dpi=120)
    plt.close()

    # Plot 2: colored by aliphatic label (UMAP)
    plt.figure(figsize=(7, 6))
    scatter_u2 = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y_al_all, cmap="coolwarm", alpha=0.7)
    plt.title("UMAP of Enzyme Embeddings (colored by Aliphatic Donor)")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    cbar_u2 = plt.colorbar(scatter_u2, ticks=[0, 1])
    cbar_u2.set_label("Aliphatic Donor")
    plt.tight_layout()
    out_umap_al = os.path.join(results_dir, "umap_aliphatic.png")
    plt.savefig(out_umap_al, dpi=120)
    plt.close()

    # Plot 3: colored by category (UMAP)
    plt.figure(figsize=(7, 6))
    for cat, color in color_map.items():
        mask = df_tsne["category"] == cat
        plt.scatter(X_umap[mask, 0], X_umap[mask, 1], label=cat, c=color, alpha=0.7, edgecolor='k', linewidths=0.2)
    plt.title("UMAP of Enzyme Embeddings (colored by Category)")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.legend(title="Category")
    plt.tight_layout()
    out_umap_cat = os.path.join(results_dir, "umap_category.png")
    plt.savefig(out_umap_cat, dpi=120)
    plt.close()

    print(f"[INFO] Saved UMAP plots to:\n  {out_umap_ar}\n  {out_umap_al}\n  {out_umap_cat}")
    """


####### 11) Main() #######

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
          f"Mean-pooled dim = {X_mean_all.size(1)}, Layer-concat dim = {X_lc_all.size(1)}")
    print("[INFO] Example labels (first 5):")
    for i in range(min(5, N)):
        print(f"  {fasta_list_all[i]} → aromatic={int(y_arom_all[i].item())}, aliphatic={int(y_alip_all[i].item())}")

    # -------- Split out 15% hold-out test set --------
    from sklearn.model_selection import train_test_split
    # Build 4-way class for stratification
    y_class = (y_arom_all.long() * 2 + y_alip_all.long()).numpy()
    all_indices = np.arange(N)
    train_idx, test_idx = train_test_split(
        all_indices, test_size=0.15, stratify=y_class, random_state=42
    )
    # Create train and test subsets
    X_mean_train = X_mean_all[train_idx]
    X_lc_train   = X_lc_all[train_idx]
    y_ar_train   = y_arom_all[train_idx]
    y_al_train   = y_alip_all[train_idx]
    fasta_train  = [fasta_list_all[i] for i in train_idx]

    X_mean_test = X_mean_all[test_idx]
    X_lc_test   = X_lc_all[test_idx]
    y_ar_test   = y_arom_all[test_idx]
    y_al_test   = y_alip_all[test_idx]
    fasta_test  = [fasta_list_all[i] for i in test_idx]
    print(f"[INFO] Split into {len(train_idx)} train and {len(test_idx)} test enzymes.")

    # -------- Run 5-fold cross-validation on TRAIN set --------
    cross_validate(
        X_mean=X_mean_train,
        X_lc=X_lc_train,
        y_arom=y_ar_train,
        y_alip=y_al_train,
        fasta_list=fasta_train,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        results_dir=args.results_dir
    )

    # -------- Evaluate final performance on TEST set --------
    print("[INFO] Evaluating final models on hold-out TEST set...")
    # Convert to numpy for logistic evaluation
    X_tr_mean_np = X_mean_train.cpu().numpy()
    X_tr_lc_np   = X_lc_train.cpu().numpy()
    y_ar_tr_np   = y_ar_train.cpu().numpy()
    y_al_tr_np   = y_al_train.cpu().numpy()
    X_te_mean_np = X_mean_test.cpu().numpy()
    X_te_lc_np   = X_lc_test.cpu().numpy()
    y_ar_te_np   = y_ar_test.cpu().numpy()
    y_al_te_np   = y_al_test.cpu().numpy()

    test_results = {}
    # Layer-Concatenated Logistic
    (auc_ar_lc, prec_ar_lc, rec_ar_lc, f1_ar_lc,
     auc_al_lc, prec_al_lc, rec_al_lc, f1_al_lc) = evaluate_logistic_pair(
        X_tr_lc_np, y_ar_tr_np, y_al_tr_np,
        X_te_lc_np, y_ar_te_np, y_al_te_np
    )
    test_results['lc_logistic'] = {
        'arom_auc':   auc_ar_lc,  'arom_prec': prec_ar_lc,  'arom_rec': rec_ar_lc,  'arom_f1': f1_ar_lc,
        'alip_auc':   auc_al_lc,  'alip_prec': prec_al_lc,  'alip_rec': rec_al_lc,  'alip_f1': f1_al_lc
    }

    # Layer-Concatenated Logistic L1
    def train_eval_l1(X_tr_np, y_tr_np, X_te_np, y_te_np):
        lr = LogisticRegressionCV(
            Cs=[0.01, 0.1, 1, 10], cv=3, penalty='l1', solver='saga', scoring='roc_auc', max_iter=10000, n_jobs=-1
        )
        lr.fit(X_tr_np, y_tr_np)
        probs = lr.predict_proba(X_te_np)[:, 1]
        auc = roc_auc_score(y_te_np, probs)
        preds = (probs >= 0.5).astype(int)
        prec = precision_score(y_te_np, preds, zero_division=0)
        rec  = recall_score(y_te_np, preds, zero_division=0)
        f1   = f1_score(y_te_np, preds, zero_division=0)
        return auc, prec, rec, f1

    auc_ar_l1, prec_ar_l1, rec_ar_l1, f1_ar_l1 = train_eval_l1(
        X_tr_lc_np, y_ar_tr_np, X_te_lc_np, y_ar_te_np
    )
    auc_al_l1, prec_al_l1, rec_al_l1, f1_al_l1 = train_eval_l1(
        X_tr_lc_np, y_al_tr_np, X_te_lc_np, y_al_te_np
    )
    test_results['lc_logistic_l1'] = {
        'arom_auc':   auc_ar_l1,  'arom_prec': prec_ar_l1,  'arom_rec': rec_ar_l1,  'arom_f1': f1_ar_l1,
        'alip_auc':   auc_al_l1,  'alip_prec': prec_al_l1,  'alip_rec': rec_al_l1,  'alip_f1': f1_al_l1
    }

    # Layer-Concatenated MLP
    (auc_ar_lc_mlp, prec_ar_lc_mlp, rec_ar_lc_mlp, f1_ar_lc_mlp,
     auc_al_lc_mlp, prec_al_lc_mlp, rec_al_lc_mlp, f1_al_lc_mlp) = train_and_eval_mlp(
        X_lc_train, y_ar_train, y_al_train,
        X_lc_test, y_ar_test, y_al_test,
        input_dim=2080, hidden_dim=128, dropout_p=0.2,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
    )
    test_results['lc_mlp'] = {
        'arom_auc':   auc_ar_lc_mlp,  'arom_prec': prec_ar_lc_mlp,  'arom_rec': rec_ar_lc_mlp,  'arom_f1': f1_ar_lc_mlp,
        'alip_auc':   auc_al_lc_mlp,  'alip_prec': prec_al_lc_mlp,  'alip_rec': rec_al_lc_mlp,  'alip_f1': f1_al_lc_mlp
    }

    # Mean-Pooled Logistic
    (auc_ar_mp, prec_ar_mp, rec_ar_mp, f1_ar_mp,
     auc_al_mp, prec_al_mp, rec_al_mp, f1_al_mp) = evaluate_logistic_pair(
        X_tr_mean_np, y_ar_tr_np, y_al_tr_np,
        X_te_mean_np, y_ar_te_np, y_al_te_np
    )
    test_results['mp_logistic'] = {
        'arom_auc':   auc_ar_mp,  'arom_prec': prec_ar_mp,  'arom_rec': rec_ar_mp,  'arom_f1': f1_ar_mp,
        'alip_auc':   auc_al_mp,  'alip_prec': prec_al_mp,  'alip_rec': rec_al_mp,  'alip_f1': f1_al_mp
    }

    # Mean-Pooled MLP
    (auc_ar_mp_mlp, prec_ar_mp_mlp, rec_ar_mp_mlp, f1_ar_mp_mlp,
     auc_al_mp_mlp, prec_al_mp_mlp, rec_al_mp_mlp, f1_al_mp_mlp) = train_and_eval_mlp(
        X_mean_train, y_ar_train, y_al_train,
        X_mean_test, y_ar_test, y_al_test,
        input_dim=260, hidden_dim=128, dropout_p=0.2,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
    )
    test_results['mp_mlp'] = {
        'arom_auc':   auc_ar_mp_mlp,  'arom_prec': prec_ar_mp_mlp,  'arom_rec': rec_ar_mp_mlp,  'arom_f1': f1_ar_mp_mlp,
        'alip_auc':   auc_al_mp_mlp,  'alip_prec': prec_al_mp_mlp,  'alip_rec': rec_al_mp_mlp,  'alip_f1': f1_al_mp_mlp
    }

    # Save test-set summary
    out_test_json = os.path.join(args.results_dir, "test_summary.json")
    with open(out_test_json, "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"[INFO] Saved TEST set summary to {out_test_json}")


if __name__ == "__main__":
    main()
