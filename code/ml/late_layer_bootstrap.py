#!/usr/bin/env python3
"""Fixed ESMC-600M layer/C evaluation on union groups, with shared bootstrap draws.

python code/ml/late_layer_bootstrap.py --n-jobs 2
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/viz"))
from plot_supplementary_performance import macro_draws
from data import LabelSpace
from evaluation import evaluate
from features import EmbeddingCache
from manuscript_bootstrap import N_BOOT, draw_path, manuscript_draws
from metrics import score_matrix_metric_suite
from run import load_config
from sensitivity_map import cell_spec
from splitters import FoldSet
from summary_figure_stats import REFERENCE, RES, load_arm, read_groups

OUT = ROOT / "data/ml/eval/late_layer_bootstrap_current"
CONFIG = ROOT / "code/ml/configs/logistic_esmc600m_loogo_final.yaml"
LAYERS = (31, 32, 33, 34, 35)
CS = (.01, .1, 1.)
PROFILE_C = .1
ENDPOINTS = ("donor", "superclass")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG)
    reference = RES / REFERENCE
    manifest = json.loads((reference / "manifest.json").read_text())
    db_path = ROOT / config["data"]["db"]
    if manifest["dataset"]["db_sha256"] != digest(db_path):
        raise ValueError("Reference labels do not match the configured snapshot")
    cache_path = ROOT / "data/ml/embeddings/esmc_600m_all_layers.npz"
    sources = [CONFIG, db_path, reference / "manifest.json", reference / "folds.json", reference / "groups.tsv",
               reference / "predictions_donor.npz", reference / "predictions_acceptor.npz", cache_path,
               Path(__file__), ROOT / "code/ml/evaluation.py", ROOT / "code/ml/models.py",
               ROOT / "code/ml/features.py", ROOT / "code/ml/sensitivity_map.py"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    libraries = dict(numpy=np.__version__, sklearn=sklearn.__version__)
    signature = hashlib.sha256(json.dumps(dict(hashes=hashes, libraries=libraries), sort_keys=True).encode()).hexdigest()
    ref = load_arm(reference, "donor")
    groups = read_groups(reference / "groups.tsv", ref["enzyme_ids"])
    folds = FoldSet.from_json(reference / "folds.json")
    if not np.array_equal(np.asarray(folds.groups, dtype=str), np.asarray(groups, dtype=str)):
        raise ValueError("Persisted fold groups and prediction row groups differ")
    seen = np.zeros(len(groups), dtype=int)
    for train, test in folds.as_cv():
        if set(groups[train]) & set(groups[test]) or len(set(groups[test])) != 1:
            raise ValueError("Folds are not leave-one-union-group-out")
        seen[test] += 1
    if not np.all(seen == 1):
        raise ValueError("Every enzyme must be held out exactly once")
    bootstrap = manuscript_draws(ref["enzyme_ids"])
    weights = np.vstack([np.ones(len(groups)), bootstrap.weights[:, bootstrap.group_index]])
    X = EmbeddingCache.load(cache_path).matrix_for(ref["enzyme_ids"])
    records, depth, validation, comparisons, draw_frames = [], [], [], [], []
    for endpoint in ENDPOINTS:
        task = "donor" if endpoint == "donor" else "acceptor"
        arm = load_arm(reference, task)
        if arm["enzyme_ids"] != ref["enzyme_ids"]:
            raise ValueError("Reference tasks have different row order")
        cols = [i for i, name in enumerate(arm["node_names"]) if name.startswith(endpoint + "::")]
        names = [arm["node_names"][i] for i in cols]
        truth = arm["y_true"][:, cols]
        space = LabelSpace(names, truth, [endpoint] * len(names))
        draws_by_cell = {}
        for layer in range(max(LAYERS) + 1):
            for c in CS if layer in LAYERS else (PROFILE_C,):
                key = f"{endpoint}_L{layer}_C{c:g}"
                path = OUT / f"{key}.npz"
                scores = None
                if path.exists():
                    with np.load(path, allow_pickle=True) as saved:
                        if str(saved["signature"].item()) == signature:
                            if (not np.array_equal(saved["y_true"], truth) or list(saved["node_names"]) != names
                                    or list(saved["enzyme_ids"]) != ref["enzyme_ids"]):
                                raise ValueError(f"Cached prediction label mismatch: {path}")
                            scores = saved["y_score"]
                if scores is None:
                    if layer == max(LAYERS) and c == PROFILE_C:
                        scores = arm["y_score"][:, cols]
                        print(f"REUSE reference {key}", flush=True)
                    else:
                        print(f"FIT {key}: {len(names)} nodes × {len(folds)} union folds", flush=True)
                        result = evaluate(cell_spec("logistic", c), np.ascontiguousarray(X[:, layer, :]),
                                          space, folds, task=task, tune=False,
                                          n_jobs=args.n_jobs, require_complete_predictions=True)
                        scores = result.Y_score
                    np.savez_compressed(path, signature=signature, y_true=truth, y_score=scores,
                                        node_names=np.asarray(names), enzyme_ids=np.asarray(ref["enzyme_ids"]))
                if not np.isfinite(scores).all():
                    raise ValueError(f"Incomplete OOF predictions for {key}")
                values, retained = macro_draws(truth, scores, weights)
                for draw in (0, 1, 7, 37, N_BOOT):
                    rows = np.repeat(np.arange(len(groups)), weights[draw].astype(int))
                    canonical = score_matrix_metric_suite(truth, scores, list(range(len(names))), rows=rows)["macro_aupr"]
                    error = abs(canonical - values[draw])
                    if error > 1e-12:
                        raise ValueError(f"Weighted bootstrap disagrees with canonical metrics: {key}, {draw}, {error}")
                    validation.append(dict(endpoint=endpoint, layer=layer, C=c, draw=draw, absolute_error=error))
                lower, upper = np.nanquantile(values[1:], [.025, .975])
                record = dict(endpoint=endpoint, layer=layer, C=c, macro_aupr=values[0],
                              lower=lower, upper=upper, n_nodes=len(names), n_boot=N_BOOT,
                              selected=(layer == 33 and c == .1), prediction_source=str(path.relative_to(ROOT)))
                if c == PROFILE_C:
                    depth.append(record)
                if layer in LAYERS:
                    records.append(record)
                    draws_by_cell[(layer, c)] = values
                    draw_frames.append(pd.DataFrame(dict(
                        endpoint=endpoint, layer=layer, C=c, draw=np.arange(N_BOOT),
                        macro_aupr=values[1:], n_nodes=retained[1:].sum(axis=1))))
                print(f"DONE {key}: {values[0]:.6f} [{lower:.6f}, {upper:.6f}]", flush=True)
        for (la, ca), (lb, cb) in combinations(draws_by_cell, 2):
            delta = draws_by_cell[(la, ca)] - draws_by_cell[(lb, cb)]
            lo, hi = np.nanquantile(delta[1:], [.025, .975])
            comparisons.append(dict(endpoint=endpoint, layer_a=la, C_a=ca, layer_b=lb, C_b=cb,
                                    difference=delta[0], lower=lo, upper=hi,
                                    ci_excludes_zero=bool(lo > 0 or hi < 0)))
    pd.DataFrame(records).to_csv(OUT / "values.tsv", sep="\t", index=False)
    pd.DataFrame(depth).to_csv(OUT / "depth_profile.tsv", sep="\t", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "paired_comparisons.tsv", sep="\t", index=False)
    pd.DataFrame(validation).to_csv(OUT / "validation.tsv", sep="\t", index=False)
    pd.concat(draw_frames, ignore_index=True).to_csv(OUT / "bootstrap_draws.tsv.gz", sep="\t", index=False)
    for path in (draw_path(), ROOT / "code/ml/manuscript_bootstrap.py", ROOT / "code/ml/metrics.py",
                 ROOT / "code/viz/plot_supplementary_performance.py"):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    metadata = dict(evaluation="LOUGO@70", n_enzymes=len(groups), n_groups=len(bootstrap.unique_groups),
                    n_folds=len(folds), fold_hash=folds.hash(), database_sha256=manifest["dataset"]["db_sha256"],
                    n_boot=N_BOOT, alpha=.05, bootstrap_provenance=bootstrap.provenance,
                    bootstrap_method="Paired union-group resampling of fixed OOF predictions; no bootstrap refitting",
                    intervals="95% percentile intervals", layers=LAYERS, C=CS,
                    endpoints=ENDPOINTS, reference_run=str(reference.relative_to(ROOT)),
                    signature=signature, source_sha256=hashes, libraries=libraries,
                    depth_profile_sha256=digest(OUT / "depth_profile.tsv"),
                    validation_max_absolute_error=max(r["absolute_error"] for r in validation),
                    configuration_marker="Previously used deployment configuration L33, C=0.1; not selected anew by this analysis")
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
