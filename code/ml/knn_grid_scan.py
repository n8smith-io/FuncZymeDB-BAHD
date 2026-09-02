#!/usr/bin/env python3
"""
knn_grid_scan.py

Out-of-fold kNN scan over layer x k x metric x scaling, on the persisted
LOUGO@70 folds. kNN has no fit, so the whole grid costs what one harness run
costs; this is a screen, not a reportable arm. Points worth reporting get
promoted to real `run.py evaluate` configs afterwards, so that the numbers in
the paper come off the same code path as every other arm.

Validated against data/ml/results/8fb217da69cb (kNN L35 k=5 cosine): the
recomputed y_score matches the stored one on 334 of 337 enzymes to 6e-07, i.e.
float32 cache rounding. If that check ever fails, this file is wrong and the
harness is right.

The remaining three rows are exact distance ties at the k-th neighbour, which
this file and sklearn's argpartition break differently. They are real: the 337
enzymes contain only 326 unique embeddings, because eleven pairs are the same
GenBank accession filed under two species names. A tie broken the other way
moves macro AUPR by about 0.002, an order of magnitude inside the group
bootstrap interval, so it does not affect what this screen is for -- but it is
why a number here can disagree with the harness in the third decimal, and why
the harness stays the authority for anything reported.

Three scalings, because the shared pipeline's StandardScaler was chosen for a
linear model and silently defines the metric for a distance-based one:
  standard - fit on train, the current pipeline
  center   - subtract the train mean only, no variance scaling
  none     - raw embeddings

    python code/ml/knn_grid_scan.py --model esmc_600m --out data/ml/eval/knn_grid_esmc_600m.tsv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_RUN = REPO_ROOT / "data/ml/results/8fb217da69cb"

MODELS = {
    "esmc_600m": ("data/ml/embeddings/esmc_600m_all_layers.npz", 36),
    "esmc_6b": ("data/ml/embeddings/esmc_6b_all_layers.npz", 80),
}
KS = (1, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200)
SCALINGS = ("standard", "center", "none")
METRICS = ("cosine", "euclidean")
EPS = 1e-10


def load_task(task: str):
    d = np.load(REF_RUN / f"predictions_{task}.npz", allow_pickle=True)
    ids = [str(x) for x in d["enzyme_ids"]]
    names = [str(x) for x in d["node_names"]]
    return ids, names, d["y_true"], d["reportable_node_mask"]


def neighbour_order(X, grp, metric, scaling, kmax):
    """Out-of-fold neighbour indices and weights, shape (n, kmax)."""
    n = X.shape[0]
    idx = np.zeros((n, kmax), dtype=np.int32)
    wt = np.zeros((n, kmax), dtype=np.float64)
    for u in np.unique(grp):
        te = grp == u
        tr = np.where(~te)[0]
        A, B = X[te], X[tr]
        if scaling in ("standard", "center"):
            mu = B.mean(0)
            A, B = A - mu, B - mu
            if scaling == "standard":
                sd = X[tr].std(0) + 1e-8
                A, B = A / sd, B / sd
        if metric == "cosine":
            An = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
            Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + EPS)
            D = 1.0 - An @ Bn.T
        else:
            D = np.sqrt(np.maximum(
                (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T,
                0.0))
        k = min(kmax, D.shape[1])
        part = np.sort(np.argpartition(D, k - 1, axis=1)[:, :k], axis=1)
        rows = np.arange(D.shape[0])[:, None]
        # Stable sort on index-ordered candidates, so an exact distance tie at
        # the k-th neighbour resolves by enzyme order rather than by whatever
        # argpartition happened to do. Reproducibility, not correctness: see
        # the module docstring on the eleven duplicated accessions.
        order = part[rows, np.argsort(D[rows, part], axis=1, kind="stable")]
        idx[te, :k] = tr[order]
        wt[te, :k] = 1.0 / np.maximum(D[rows, order], EPS)
        if k < kmax:                      # only if a fold left <kmax in train
            idx[te, k:] = tr[order[:, -1:]]
    return idx, wt


def scores_for_k(y_col, idx, wt, k):
    lab = y_col[idx[:, :k]]
    w = wt[:, :k]
    return (lab * w).sum(1) / np.maximum(w.sum(1), EPS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=sorted(MODELS), default="esmc_600m")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cache, n_layers = MODELS[args.model]
    layers = ([int(x) for x in args.layers.split(",")] if args.layers
              else list(range(n_layers)))

    ids, _, _, _ = load_task("acceptor")
    g = pd.read_csv(REF_RUN / "groups.tsv", sep="\t")
    grp = np.array([dict(zip(g.enzyme_id, g.group))[i] for i in ids])

    emb = np.load(REPO_ROOT / cache, allow_pickle=True)
    pos = {str(e): i for i, e in enumerate(emb["ids"])}
    Xall = emb["array"][[pos[i] for i in ids]].astype(np.float64)

    tasks = {t: load_task(t) for t in ("acceptor", "donor")}
    kmax = max(KS)
    rows = []
    for layer in layers:
        X = Xall[:, layer, :]
        for scaling in SCALINGS:
            for metric in METRICS:
                idx, wt = neighbour_order(X, grp, metric, scaling, kmax)
                for task, (_, names, yt, rmask) in tasks.items():
                    levels = sorted({n.split("::")[0] for n in names})
                    for k in KS:
                        S = np.column_stack(
                            [scores_for_k(yt[:, j], idx, wt, k)
                             for j in range(yt.shape[1])])
                        for level in levels:
                            sel = [j for j, n in enumerate(names)
                                   if n.split("::")[0] == level and rmask[j]
                                   and 0 < yt[:, j].sum() < len(ids)]
                            if not sel:
                                continue
                            per = [average_precision_score(yt[:, j], S[:, j])
                                   for j in sel]
                            rows.append({
                                "model": args.model, "layer": layer,
                                "scaling": scaling, "metric": metric, "k": k,
                                "task": task, "level": level,
                                "n_nodes": len(sel),
                                "macro_aupr": float(np.mean(per)),
                                "micro_aupr": float(average_precision_score(
                                    yt[:, sel].ravel(), S[:, sel].ravel())),
                            })
        print(f"[layer {layer}] done ({len(rows)} rows)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
