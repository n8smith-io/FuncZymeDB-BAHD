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
import hashlib
import json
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
BENCHMARK_GRID = REPO_ROOT / "data/ml/eval/knn_neighborhood_benchmark.tsv"
BENCHMARK_KS = tuple(k for k in KS if k <= 100)
BENCHMARK_LAYER = 35


def benchmark_grid(out: Path, jobs: int) -> None:
    """Score the manuscript k range with the benchmark labels and core fit pipeline."""
    from data import LabelSpace
    from evaluation import evaluate
    from features import EmbeddingCache
    from metrics import score_matrix_metric_suite
    from sensitivity_map import cell_spec
    from splitters import FoldSet
    from summary_figure_stats import REFERENCE, RES, RUN_ARMS, load_arm, read_groups

    reference = RES / REFERENCE
    manifest = json.loads((reference / "manifest.json").read_text())
    db = REPO_ROOT / manifest["config"]["data"]["db"]
    folds = FoldSet.from_json(reference / "folds.json")
    cache = REPO_ROOT / MODELS["esmc_600m"][0]
    ids = load_arm(reference, "donor")["enzyme_ids"]
    if not np.array_equal(folds.groups, read_groups(reference / "groups.tsv", ids)):
        raise ValueError("kNN benchmark fold groups do not match prediction rows")
    sources = {db, cache, reference / "manifest.json", reference / "folds.json", reference / "groups.tsv",
               Path(__file__), *(REPO_ROOT / f"code/ml/{name}.py" for name in
                                 ("evaluation", "features", "models", "sensitivity_map", "metrics"))}
    X = np.ascontiguousarray(EmbeddingCache.load(cache).matrix_for(ids)[:, BENCHMARK_LAYER, :])
    arms = {label: RES / run for label, _, run in RUN_ARMS}
    rows = []
    for task, level in (("donor", "donor"), ("acceptor", "superclass")):
        sources.add(reference / f"predictions_{task}.npz")
        arm = load_arm(reference, task)
        if arm["enzyme_ids"] != ids:
            raise ValueError("kNN benchmark tasks have different enzyme orders")
        names = [n for n in arm["node_names"] if n.startswith(level + "::")]
        truth = arm["y_true"][:, [arm["node_names"].index(n) for n in names]]
        labels = LabelSpace(names, truth, [level] * len(names))
        for metric in METRICS:
            baseline = arms[f"ESMC-600M kNN ({metric.capitalize() if metric == 'euclidean' else metric}, k=5)"]
            sources.update((baseline / f"predictions_{task}.npz", baseline / "groups.tsv"))
            baseline_arm = load_arm(baseline, task)
            base_rows = [baseline_arm["enzyme_ids"].index(e) for e in ids]
            base_cols = [baseline_arm["node_names"].index(n) for n in names]
            if (not np.array_equal(read_groups(baseline / "groups.tsv", ids), folds.groups)
                    or not np.array_equal(baseline_arm["y_true"][np.ix_(base_rows, base_cols)], truth)):
                raise ValueError(f"k=5 model does not match the benchmark: {baseline}")
            for k in BENCHMARK_KS:
                if k == 5:
                    scores = baseline_arm["y_score"][np.ix_(base_rows, base_cols)]
                else:
                    result = evaluate(cell_spec("knn", k, knn_metric=metric), X, labels, folds,
                                      task=task, tune=False, n_jobs=jobs, require_complete_predictions=True)
                    scores = result.Y_score
                values = score_matrix_metric_suite(truth, scores, range(len(names)))
                rows.append(dict(model="esmc_600m", layer=BENCHMARK_LAYER, scaling="standard",
                                 metric=metric, k=k, task=task, level=level, n_nodes=len(names),
                                 macro_aupr=values["macro_aupr"], micro_aupr=values["micro_aupr"]))
                print(f"{level} {metric} k={k}: {values['macro_aupr']:.6f}", flush=True)

    def digest(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    hashes = {str(path.relative_to(REPO_ROOT)): digest(path) for path in sorted(sources)}
    if hashes[str(db.relative_to(REPO_ROOT))] != manifest["dataset"]["db_sha256"]:
        raise ValueError("kNN sensitivity labels do not match the current database")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    out.with_suffix(".json").write_text(json.dumps(dict(reference=REFERENCE, fold_hash=folds.hash(),
                                                        source_sha256=hashes, values_sha256=digest(out)),
                                                   indent=2) + "\n")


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
    ap.add_argument("--out", type=Path)
    ap.add_argument("--benchmark", action="store_true",
                    help="Use the current LOUGO@70 benchmark and the core kNN pipeline at layer 35.")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if args.benchmark:
        if args.model != "esmc_600m" or args.layers not in (None, str(BENCHMARK_LAYER)):
            ap.error("The benchmark neighbourhood comparison uses ESMC-600M layer 35.")
        benchmark_grid(args.out or BENCHMARK_GRID, args.jobs)
        return 0
    if args.out is None:
        ap.error("--out is required for the exploratory grid.")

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
