#!/usr/bin/env python3
"""
train_donor_classifier.py

Fetch embeddings for each enzyme (by fasta_id), build binary labels for "aromatic donor" and "aliphatic donor",
and train a two-head BCE classifier on top of your ESM‐derived embeddings.

Usage:
    python ML/train_donor_classifier.py \
        --db BAHDv5.pfam.og.structure.json \
        --structures_dir structure/structures/ \
        --cache_file ML/cache.pt \
        [--device cuda] \
        [--epochs 50] \
        [--batch-size 16] \
        [--lr 1e-4]

If --cache_file is provided and exists, the script will load prebuilt tensors (X, y_arom, y_alip) from it.
Otherwise it will compute them and save them to --cache_file (if given).
"""

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from sklearn.model_selection import StratifiedKFold
# t-SNE and plotting imports
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(
        description="Train two‐head BCE classifier to predict aromatic/aliphatic donor "
                    "status from ESM function embeddings."
    )
    p.add_argument(
        "--db",
        required=True,
        help="Path to combined JSON containing both 'enzymes' and 'compounds' sections.",
    )
    p.add_argument(
        "--structures_dir",
        required=True,
        help="Top‐level 'structure/structures' folder (each fasta_id has subfolder).",
    )
    p.add_argument(
        "--cache_file",
        default=None,
        help="(Optional) Path to save/load cached tensors (X, y_arom, y_alip).",
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Torch device to use (e.g. 'cpu' or 'cuda').",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for training.",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate.",
    )
    return p.parse_args()


def load_combined_db(db_path):
    """
    Load the JSON file with both 'enzymes' and 'compounds'.
    Returns:
      - fasta_to_compounds: dict[fasta_id] -> set of associated_compound names
      - compound_flags: dict[compound_name] -> {"donor": bool, "aromatic": bool, "aliphatic": bool}
    """
    with open(db_path, "r") as f:
        data = json.load(f)

    # Build fasta_to_compounds
    fasta_to_compounds = defaultdict(set)
    for enz_obj in data.get("enzymes", {}).values():
        fasta_id = enz_obj.get("fasta_id")
        if not fasta_id:
            continue
        for c in enz_obj.get("associated_compounds", []):
            fasta_to_compounds[fasta_id].add(c)

    # Build compound_flags
    compound_flags = {}
    for cname, cobj in data.get("compounds", {}).items():
        compound_flags[cname] = {
            "donor": cobj.get("is_donor", False),
            "aromatic": cobj.get("aromatic", False),
            "aliphatic": cobj.get("aliphatic", False),
        }

    return fasta_to_compounds, compound_flags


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


def load_embedding_for_fasta(structures_dir, fasta_id):
    """
    Given structures_dir and a fasta_id, load '{fasta_id}_function_logits.pt' from the 'embeddings' subfolder.
    The loaded tensor should have shape [1, seq_len, depth, hidden_size].
    Pool by averaging over sequence and depth dimensions to get a [1, hidden_size] vector,
    then squeeze to obtain a 1D vector of length hidden_size.
    Returns a torch.Tensor of shape [hidden_size] (1D).
    """
    emb_folder = os.path.join(structures_dir, fasta_id, "embeddings")
    logits_name = f"{fasta_id}_function_logits.pt"
    logits_path = os.path.join(emb_folder, logits_name)

    if os.path.isfile(logits_path):
        logits = torch.load(logits_path)  # shape [1, seq_len, depth, hidden_size]
        # Average over sequence and depth: mean over dims 1 and 2
        pooled = logits.mean(dim=(1,2))  # shape [1, hidden_size]
        return pooled.squeeze(0)  # shape [hidden_size]
    else:
        raise FileNotFoundError(
            f"No function_logits embedding found for {fasta_id} in {emb_folder}"
        )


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


class DonorNet(nn.Module):
    """
    Simple two‐head MLP to predict aromatic & aliphatic flags.
    Input: embedding vector of size D
    Output: logits for [aromatic, aliphatic]
    """
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x):
        return self.net(x)  # shape [B,2]


def build_feature_and_labels(db_path, structures_dir, cache_file=None):
    """
    Builds (X, y_arom, y_alip) tensors for all fasta_ids that have function_logits embeddings.

    - If cache_file exists, load and return (X, y_arom, y_alip) from it.
    - Else, compute from scratch and save to cache_file (if provided).

    Returns:
       X: torch.FloatTensor [N, D]
       y_arom: torch.FloatTensor [N]
       y_alip: torch.FloatTensor [N]
       fasta_list: list of fasta_ids in the same order as X, y
    """
    if cache_file and os.path.isfile(cache_file):
        print(f"[INFO] Loading cached tensors from {cache_file}")
        cached = torch.load(cache_file)
        return cached["X"], cached["y_arom"], cached["y_alip"], cached["fasta_list"]

    # 1) Load combined DB
    fasta_to_compounds, compound_flags = load_combined_db(db_path)

    # 2) Find fasta_ids that have function_logits embeddings
    fasta_list = find_fasta_with_function_logits(structures_dir)
    if not fasta_list:
        raise RuntimeError(f"No function_logits embeddings found under {structures_dir}")

    # 3) For each fasta_id, compute labels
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

    # 4) Load function_logits embeddings and stack into X
    emb_list = []
    for fasta_id in fasta_list:
        vec = load_embedding_for_fasta(structures_dir, fasta_id)  # shape [hidden_size]
        emb_list.append(vec.unsqueeze(0))  # shape [1, hidden_size]
    X = torch.cat(emb_list, dim=0).float()  # [N, hidden_size]

    y_arom = torch.tensor(y_arom_list, dtype=torch.float32)  # [N]
    y_alip = torch.tensor(y_alip_list, dtype=torch.float32)  # [N]

    if cache_file:
        print(f"[INFO] Saving cached tensors to {cache_file}")
        torch.save({"X": X, "y_arom": y_arom, "y_alip": y_alip, "fasta_list": fasta_list}, cache_file)

    return X, y_arom, y_alip, fasta_list


def stratified_split(X, y_class, val_fraction=0.2, seed=42):
    """
    Stratified train/val split on the 4‐way class label y_class ∈ {0,1,2,3},
    where class = 2*y_arom + y_alip.
    Returns (train_indices, val_indices).
    """
    skf = StratifiedKFold(n_splits=int(1/val_fraction), shuffle=True, random_state=seed)
    # We just take the first fold for train/val.
    for train_idx, val_idx in skf.split(X.numpy(), y_class.numpy()):
        return train_idx, val_idx
    # fallback (should not reach)
    n = X.size(0)
    split = int(n * (1 - val_fraction))
    perms = np.random.RandomState(seed).permutation(n)
    return perms[:split], perms[split:]


def train_and_evaluate(X, y_arom, y_alip, device, epochs=50, batch_size=16, lr=1e-4):
    """
    Given feature tensor X [N,D], binary labels y_arom [N], y_alip [N],
    split into train/val, train DonorNet, and print validation accuracies each epoch.
    """
    N, D = X.size()
    # Build 4‐way class for stratification
    y_class = (y_arom.long() * 2 + y_alip.long())  # 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)

    # Stratified split
    train_idx, val_idx = stratified_split(X, y_class, val_fraction=0.2, seed=42)
    X_train, X_val = X[train_idx], X[val_idx]
    y_ar_train, y_al_train = y_arom[train_idx], y_alip[train_idx]
    y_ar_val, y_al_val = y_arom[val_idx], y_alip[val_idx]

    # Baseline: LogisticRegression for each head
    X_train_np = X_train.cpu().numpy()
    X_val_np = X_val.cpu().numpy()
    y_ar_train_np = y_ar_train.cpu().numpy()
    y_al_train_np = y_al_train.cpu().numpy()
    y_ar_val_np = y_ar_val.cpu().numpy()
    y_al_val_np = y_al_val.cpu().numpy()

    # Fit LR for aromatic
    lr_ar = LogisticRegression(max_iter=1000)
    lr_ar.fit(X_train_np, y_ar_train_np)
    ar_probs = lr_ar.predict_proba(X_val_np)[:, 1]
    auc_ar_baseline = roc_auc_score(y_ar_val_np, ar_probs)

    # Fit LR for aliphatic
    lr_al = LogisticRegression(max_iter=1000)
    lr_al.fit(X_train_np, y_al_train_np)
    al_probs = lr_al.predict_proba(X_val_np)[:, 1]
    auc_al_baseline = roc_auc_score(y_al_val_np, al_probs)

    print(f"[INFO] Baseline LogisticRegression AUCs → Aromatic: {auc_ar_baseline:.3f}, Aliphatic: {auc_al_baseline:.3f}")

    # --- t-SNE visualization block ---
    # Concatenate train and val sets for t-SNE
    X_all = np.concatenate([X_train_np, X_val_np], axis=0)
    y_ar_all = np.concatenate([y_ar_train_np, y_ar_val_np], axis=0)
    y_al_all = np.concatenate([y_al_train_np, y_al_val_np], axis=0)

    print("[INFO] Running t-SNE on pooled embeddings for visualization...")
    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(X_all)

    # Plot 1: colored by aromatic label
    plt.figure(figsize=(7, 6))
    scatter1 = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_ar_all, cmap="coolwarm", alpha=0.7)
    plt.title("t-SNE of Enzyme Embeddings (colored by Aromatic Donor label)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    cbar1 = plt.colorbar(scatter1, ticks=[0, 1])
    cbar1.set_label("Aromatic Donor")
    plt.tight_layout()
    plt.savefig("aromatic_tsne.png", dpi=120)
    plt.close()

    # Plot 2: colored by aliphatic label
    plt.figure(figsize=(7, 6))
    scatter2 = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_al_all, cmap="coolwarm", alpha=0.7)
    plt.title("t-SNE of Enzyme Embeddings (colored by Aliphatic Donor label)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    cbar2 = plt.colorbar(scatter2, ticks=[0, 1])
    cbar2.set_label("Aliphatic Donor")
    plt.tight_layout()
    plt.savefig("aliphatic_tsne.png", dpi=120)
    plt.close()
    print("[INFO] Saved t-SNE plots as 'aromatic_tsne.png' and 'aliphatic_tsne.png'.")

    train_ds = EnzymeDataset(X_train, y_ar_train, y_al_train)
    val_ds = EnzymeDataset(X_val, y_ar_val, y_al_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    # Model, optimizer, loss
    model = DonorNet(input_dim=D).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    # Training loop
    for epoch in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        for xb, y_ar, y_al in train_loader:
            xb = xb.to(device)
            y_ar = y_ar.to(device)
            y_al = y_al.to(device)

            logits = model(xb)  # [B,2]
            log_ar = logits[:, 0]
            log_al = logits[:, 1]

            loss_ar = criterion(log_ar, y_ar)
            loss_al = criterion(log_al, y_al)
            loss = loss_ar + loss_al

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        avg_train_loss = total_loss / len(train_ds)

        # Validation: compute AUC‐ROC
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

        # Note: use raw logits with roc_auc_score (it applies sigmoid internally to rank)
        val_ar_auc = roc_auc_score(all_truth_ar, all_ar_logits)
        val_al_auc = roc_auc_score(all_truth_al, all_al_logits)

        print(
            f"Epoch {epoch:02d}/{epochs:02d}  "
            f"Train Loss={avg_train_loss:.4f}  "
            f"Val Aromatic AUC={val_ar_auc:.3f}  "
            f"Val Aliphatic AUC={val_al_auc:.3f}"
        )


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"[INFO] Using device: {device}")

    # 1) Build or load feature tensors + labels
    X, y_arom, y_alip, fasta_list = build_feature_and_labels(
        db_path=args.db,
        structures_dir=args.structures_dir,
        cache_file=args.cache_file
    )
    print(f"[INFO] Loaded embeddings for {len(fasta_list)} enzymes; embedding dim = {X.size(1)}")
    print(f"[INFO] Example labels (first 5):")
    for i in range(min(5, len(fasta_list))):
        print(f"  {fasta_list[i]} → aromatic={int(y_arom[i].item())}, aliphatic={int(y_alip[i].item())}")

    # 2) Train and evaluate the two‐head BCE classifier
    train_and_evaluate(
        X, y_arom, y_alip,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )


if __name__ == "__main__":
    main()
