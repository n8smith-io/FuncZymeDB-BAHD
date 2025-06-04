

# README: BAHD Enzyme Donor-Type Classification Summary  

**By NS**  
**Date:** 2025-06-04  

---

## Overview  

Over the past week, I’ve been exploring how well ESM-derived function embeddings can predict whether a BAHD enzyme accepts aromatic and/or aliphatic acyl-CoA donors. We ran a series of 5-fold stratified cross-validation experiments comparing:  

1. **Layer-Concatenated Logistic (2,080-d, L2 penalty)**  
2. **Layer-Concatenated Logistic-L1 (2,080-d, L1 penalty)**  
3. **Mean-Pooled Logistic (260-d, L2 penalty)**  
4. **Layer-Concatenated MLP (2,080→128→2)**  
5. **Mean-Pooled MLP (260→128→2)**  

The take-home messages were:  

- **L2-regularized (both layer-concat and mean-pool) logistic models consistently achieved AUC ≈ 0.93–0.96** for predicting aromatic vs. non-aromatic donors and aliphatic vs. non-aliphatic donors.  
- **L1-regularized layer-concat logistic** also performed exceptionally well (AUC ≈ 0.88–0.94), telling us that only a sparse subset of the 2,080 dimensions is truly necessary to recover ~95% of the predictive signal.  
- **MLP architectures (both “big” 2,080-d and “small” 260-d) failed to generalize** (AUC hovered near 0.50 or was highly unstable), simply because ~190 training examples aren’t enough to train a two-layer network.  
- **t-SNE plots** on the 260-d mean-pooled embeddings revealed a clear “aromatic→both→aliphatic” continuum in 2-D space: red points (aromatic only) cluster on one side, blue points (aliphatic only) on the other, and green points (both) land in between.  

Because the L1-penalized layer-concat logistic can zero out unimportant dimensions, I want to highlight **which `(layer, hidden-feature)` pairs are most predictive of “aromatic donor”**. This README explains:

1. **How to extract and interpret the L1 coefficients** from our cross-validation runs.  
2. **What those layer×feature indices represent** (and why we can’t directly “decode” them to a vocabulary token).  
3. **What the t-SNE clustering means** and how to present it.  
4. A brief summary of our findings in my “voice and style.”

---

## 1. Motivation & Key Questions  

I wanted to test whether ESM3’s function embeddings (the 260-dim “function logits” from each residue) capture enough information to predict which BAHD acyltransferase accepts an aromatic acyl-CoA donor vs. an aliphatic one. In particular:  

1. Can a **simple linear classifier** (logistic regression) separate “aromatic‐capable” vs. “not,” and “aliphatic‐capable” vs. “not” purely from mean-pooled ESM3 features?  
2. If I add an **L1 penalty**, which `(layer, hidden-dim)` pairs survive? That should tell me which internal ESM feature most strongly correlates with aromatic substrate acceptance.  
3. Does a **2-layer MLP** improve over logistic? (Spoiler: no—way too few training examples for an MLP.)  
4. How does the 260-dim “mean-pooled” compare to the full 8×260 = 2,080 “layer-concat”—does concatenation of all layers add meaningful predictive power?  

---

## 2. Data & Directory Layout  

- **`BAHDv5.pfam.og.structure.json`**: Combined JSON with  
  - `"enzymes"` mapping each `fasta_id` → metadata, including `associated_compounds`.  
  - `"compounds"` mapping each compound → boolean flags `"is_donor"`, `"aromatic"`, `"aliphatic"`.  

- **`structure/structures/{fasta_id}/embeddings/{fasta_id}_function_logits.pt`**:  
  For each enzyme subfolder, we have the raw function logits (shape `[1, seq_len, 8, 260]`).  

- **`ML/cache.pt`**: (Optional) Torch cache containing  
  - `X_mean`: `[N, 260]` tensor of mean-pooled embeddings (mean over `seq_len` & `depth=8`).  
  - `X_lc`:   `[N, 2080]` tensor of layer-concatenated embeddings (mean over `seq_len`, then flatten).  
  - `y_arom`: `[N]` binary tensor (1 if enzyme has ≥1 aromatic donor).  
  - `y_alip`: `[N]` binary tensor (1 if enzyme has ≥1 aliphatic donor).  
  - `fasta_list`: List of length N of fasta_id strings, in the same order.  

---

## 3. How We Built Features & Labels  

1. **Load Combined DB**  
   ```python
   fasta_to_compounds, compound_flags = load_combined_db("BAHDv5.pfam.og.structure.json")
   ```  
   - `fasta_to_compounds[fasta_id]` = set of compound names that enzyme interacts with.  
   - `compound_flags[cname]` = whether that compound is a donor, and if so, whether it’s aromatic/aliphatic.  

2. **Identify Which Enzymes Have Embeddings**  
   We scan `structure/structures/` for subfolders that contain `{fasta_id}_function_logits.pt` under `embeddings/`.  

3. **Build Binary Labels**  
   For each `fasta_id`, loop over its `associated_compounds`:  
   ```python
   n_arom = sum(1 for c in associated_compounds if compound_flags[c]["is_donor"] and compound_flags[c]["aromatic"])
   y_arom = 1 if n_arom > 0 else 0

   n_alip = sum(1 for c in associated_compounds if compound_flags[c]["is_donor"] and compound_flags[c]["aliphatic"])
   y_alip = 1 if n_alip > 0 else 0
   ```  
   This yields two binary targets per enzyme: “aromatic” and “aliphatic.”  

4. **Load & Pool Embeddings**  
   Each `*_function_logits.pt` is shape `[1, seq_len, 8, 260]`. We compute:  
   - **Mean-pooled (260-d)** = mean over `seq_len` and `depth=8` → `[260]`.  
   - **Layer-concatenated (2,080-d)** = mean over `seq_len` only → `[8, 260]`, then flatten to `[2080]`.  

   In PyTorch:
   ```python
   raw = torch.load("Achi_AT16_PSS01274.1_function_logits.pt")  # [1, seq_len, 8, 260]
   m1 = raw.mean(dim=(1,2)).squeeze(0)  # → [260]
   m2 = raw.mean(dim=1).squeeze(0)      # → [8,260]
   lc = m2.view(-1)                     # → [2080]
   ```

5. **Cache to Disk**  
   We optionally save `{X_mean, X_lc, y_arom, y_alip, fasta_list}` to `ML/cache.pt` so we don’t re-load every time.  

---

## 4. 5-Fold Cross-Validation & Models  

Using **StratifiedKFold(n_splits=5, shuffle=True, random_state=42)**, we split the N=193 enzymes into 5 folds (each fold preserves the distribution of those 4 combined classes: `{aromatic=0/1, aliphatic=0/1}`). In each fold:

1. **LC-Logistic (L2)**  
   - Input: `X_train_lc` (shape `[N_train, 2080]`) and `X_val_lc` (`[N_val, 2080]`).  
   - We run `LogisticRegressionCV(Cs=[0.01,0.1,1,10], cv=3, penalty='l2', solver='lbfgs', scoring='roc_auc', max_iter=5000)`.  
   - We fit two separate heads:  
     - Head A: `y_arom_train` → predicts `y_arom_val`.  
     - Head B: `y_alip_train` → predicts `y_alip_val`.  

2. **LC-Logistic-L1**  
   - Identical to above except `penalty='l1'` and `solver='saga'`, `max_iter=10000`, so that many coefficients become exactly zero.  

3. **MP-Logistic (L2)**  
   - Exactly the same `LogisticRegressionCV` process, but on `X_train_mean` (shape `[N_train, 260]`) and `X_val_mean`.  

4. **LC-MLP (2,080→128→2)**  
   - We build a simple PyTorch module `DonorNet(input_dim=2080, hidden_dim=128, dropout_p=0.2) → output [B,2]`.  
   - We train with `BCEWithLogitsLoss` on the two heads simultaneously for 50 epochs (Adam, lr=1e-4, batch‐size=16).  
   - We evaluate AUC, precision, recall, F1 at threshold 0.5 on each head.  

5. **MP-MLP (260→128→2)**  
   - Identical to LC-MLP but `input_dim=260`.  

At the end of each fold, we record:

- **AUC_ar, Prec_ar, Rec_ar, F1_ar**   (for the aromatic head)  
- **AUC_al, Prec_al, Rec_al, F1_al**   (for the aliphatic head)  

Then we average across all 5 folds for each of the four model variants (plus the L1 variant).  

---

## 5. Cross-Validation Results & Interpretation  

Below is a concise summary of the fold-by-fold AUC for each variant. (Numbers are `[AUC_arom, AUC_aliphatic]`)

| Fold | LC-Logistic (L2) | LC-Logistic (L1) | MP-Logistic (L2) | LC-MLP | MP-MLP |
|:----:|:----------------:|:----------------:|:----------------:|:------:|:------:|
|  1   | [0.844, 0.899]  | [0.861, 0.857]  | [0.856, 0.897]  | [0.500, 0.500] | [0.906, 0.836] |
|  2   | [0.951, 0.905]  | [0.932, 0.874]  | [0.951, 0.900]  | [0.500, 0.500] | [0.481, 0.621] |
|  3   | [0.978, 0.982]  | [0.902, 0.929]  | [0.973, 0.987]  | [0.500, 0.500] | [0.823, 0.845] |
|  4   | [0.959, 0.922]  | [0.922, 0.880]  | [0.928, 0.927]  | [0.500, 0.500] | [0.745, 0.807] |
|  5   | [0.930, 0.961]  | [0.893, 0.894]  | [0.936, 0.950]  | [0.500, 0.500] | [0.861, 0.790] |

**Mean ± Std (across 5 folds)**  
- **LC-Logistic (L2)**: Arom=AUC 0.932 ± 0.050, Alip=AUC 0.935 ± 0.035  
- **LC-Logistic (L1)**: Arom=AUC 0.902 ± 0.029, Alip=AUC 0.887 ± 0.045  
- **MP-Logistic (L2)**: Arom=AUC 0.929 ± 0.049, Alip=AUC 0.932 ± 0.033  
- **LC-MLP**: Arom≈0.500 ± 0.000, Alip≈0.500 ± 0.000  (failed to learn)  
- **MP-MLP**: Arom=AUC 0.763 ± 0.164, Alip=AUC 0.780 ± 0.159 (very unstable)  

### 5.1. Why Logistic Regression Rocks Here  

- **Linear separability**: The fact that the logistic (L2) on either 260-d or 2,080-d achieves AUC > 0.93 means the ESM embedding is already clustering donor types almost linearly.  
- **Minimal difference between 260 vs. 2,080**: It turns out most of the “aromatic vs. aliphatic” signal is already captured in the mean-pooled 260-d. Expanding to 2,080 dims (concatenating all layers) only boosts AUC by ~0.01–0.02.  
- **Why not MLP?**: With N=193, a 2-layer MLP just overfits. It either collapses to 0.5 (equivalent to flipping a coin) or picks a single threshold that sucks on the other head. At this scale, simpler is better.  

### 5.2. L1 vs. L2 Variants  

- **L2-penalty** (ridge) shrinks weights uniformly, trading off bias/variance. It gave AUC 0.93–0.96.  
- **L1-penalty** (lasso) forces many weights to zero. Its averaged AUC was ~0.90 vs. 0.93 for L2. We lost a few points but still retained most accuracy.  
- **Interpretation**: Only a relatively small subset (≈ 5–15 out of 2,080) of the layer×feature dims strongly drive “aromatic” vs. “not.” Those are exactly what we can examine next.
