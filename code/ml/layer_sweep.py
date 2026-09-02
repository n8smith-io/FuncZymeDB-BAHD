#!/usr/bin/env python3
"""
layer_sweep.py

One transformer layer and one complete classifier operating point per config.
Each config trains the full model -- every node, every one of the 52 LOUGO@70
outer folds -- and returns one aggregate per endpoint.

Why this exists, and what it replaces. The retired nested all-layer arm put the
layer inside the inner-CV grid, and the harness tuned per (node, fold): one
GridSearchCV per node per fold in `evaluation._fit_one`. At 2-4 positives on a
third of the eligible class nodes, that argmax over 324 grid points is a
coin flip. Measured on the ESMC-600M run, it lands on the pinned specification
7.6% of the time, spreads across all 36 layers, and selects layer 0 -- the
least-processed representation in the cache -- 101 times out of 1,768. That arm
therefore estimates the behaviour of a noisy selection rule. It does not answer
"which layer", and nothing in it should be read as a depth result.

A layer is a property of the representation, not of an individual label node in
one fold. Fixing the complete operating point per config means each aggregate
rests on all 52 folds instead of tens of thousands of noisy local selections.

With `--grid`, the declared LR or kNN range is expanded into separate fixed
configs.  No hyperparameter is selected per node or per fold.  This makes the
comparison unit exactly one `(model, family, layer, params)` tuple and cuts out
the five inner-CV refits per candidate that drove the old compute estimate.

The same LR and kNN operating-point ranges are used at both model sizes.

Charter position. Reading a layer off these folds is selection on the
evaluation data, so every generated config is emitted with
`role: sensitivity` and `selection_eligible: false`, matching the existing
surface-maximum arm. The profile is reportable as a sensitivity result; a layer
*chosen* from it cannot re-enter selection without a design amendment. As
documented in ``code/ml/methods.md``, an arm may search the layer, but it may
not inherit one that was read off the folds it reports.

    python code/ml/layer_sweep.py --model esmc_600m --n-jobs 32
    python code/ml/layer_sweep.py --model esmc_6b --n-jobs 32 --collect-only
    python code/ml/layer_sweep.py --model esmc_6b --family logistic --grid --emit-only
    python code/ml/layer_sweep.py --model esmc_6b --family knn --grid --emit-only
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from provenance import config_hash, write_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "code/ml/configs"
RESULTS = REPO_ROOT / "data/ml/results"
GENERATED = REPO_ROOT / "data/ml/eval/generated_configs/layer_sweep"

MODELS = {
    "esmc_600m": {
        "base": {
            "logistic": CONFIG_ROOT / "logistic_esmc600m_loogo_final.yaml",
            "knn": CONFIG_ROOT / "knn_esmc600m_loogo.yaml",
        },
        "cache": "data/ml/embeddings/esmc_600m_all_layers.npz",
        "features": "esmc-600m-all-layers",
        "n_layers": 36,
        "declared_layer": 35,
    },
    "esmc_6b": {
        "base": {
            "logistic": CONFIG_ROOT / "logistic_esmc6b_loogo_final.yaml",
            "knn": CONFIG_ROOT / "knn_esmc6b_loogo.yaml",
        },
        "cache": "data/ml/embeddings/esmc_6b_all_layers.npz",
        "features": "esmc-6b-all-layers",
        "n_layers": 80,
        "declared_layer": 79,
    },
}

# Fixed operating points. Logistic mirrors the disclosed 2026-08-08 ranges;
# each Cartesian-product point is its own config rather than an inner-CV grid.
#
# kNN's k is its capacity parameter, the structural counterpart of C, so the
# families stay matched only if it is varied too. Each k/metric pair is fixed in
# its own config; PSC_FIXED_SWEEP submits the declared list below.
#
# Why widen at all: at the registered ceiling of k=10 the inner CV selects the
# largest available k in 38.6% of (node, fold) cells, so the ceiling binds and
# the arm is handicapped the way a badly pinned layer handicaps a
# representation. That evidence is an *inner-CV* selection frequency, taken
# wholly inside training partitions, so acting on it leaks nothing. The dense
# out-of-fold screen in data/ml/eval/knn_grid_esmc_600m.tsv agrees, but it reads
# the outer folds and is therefore not the justification of record.
#
# Why these values: the 1-2-5 decade series is log-uniform over 1..100, with a
# ratio between adjacent k of 2.0-2.5 throughout. An earlier 1,3,5,10,30,50,100
# draft jumped 3x from 10 to 30, straddling exactly the region where the
# ceiling currently binds, so an optimum at 15-20 could only be rounded to 10
# or 30 and would never be visible in the profile.
DEFAULT_KNN_K = (1, 2, 5, 10, 20, 50, 100)
KNN_METRICS = ("cosine", "euclidean")


def operating_points(family: str,
                     knn_ks: Sequence[int] = DEFAULT_KNN_K) -> List[Dict[str, Any]]:
    """Return complete, fixed classifier configurations for one family."""
    if family == "knn":
        return [
            {"clf__n_neighbors": int(k), "clf__metric": metric}
            for k in knn_ks for metric in KNN_METRICS
        ]
    return [
        {"clf__penalty": penalty, "clf__solver": solver, "clf__C": c}
        for penalty, solvers in (("l1", ("liblinear",)),
                                 ("l2", ("liblinear", "lbfgs")))
        for solver in solvers for c in (0.01, 0.1, 1.0)
    ]


PSC_FIXED_SWEEP = (
    {"model": "esmc_6b", "family": "logistic"},
    {"model": "esmc_6b", "family": "knn"},
    {"model": "esmc_600m", "family": "logistic"},
    {"model": "esmc_600m", "family": "knn"},
)

# The completed fixed-point profiles already locate the scientifically relevant
# late-layer regions. These sets cover the 600M plateau (including L33/L34/L35)
# and the 6B peak-to-final-layer cliff (L75-L79), with wider late-depth anchors.
# This conditioning is acceptable only because every generated arm is explicitly
# sensitivity-only; it must not be used to promote a model without confirmation.
PSC_LAYERS = {
    "esmc_600m": (30, 32, 33, 34, 35),
    "esmc_6b": (68, 72, 74, 75, 76, 77, 78, 79),
}


def sweep_tasks() -> List[Dict[str, Any]]:
    """One Slurm task per fixed (model, family, layer, params) tuple."""
    tasks: List[Dict[str, Any]] = []
    for sweep in PSC_FIXED_SWEEP:
        for layer in PSC_LAYERS[sweep["model"]]:
            for point_index, params in enumerate(operating_points(sweep["family"])):
                tasks.append({**sweep, "layer": layer,
                              "point_index": point_index, "params": params})
    return tasks


REQUIRED = ("summary.json", "metrics_donor.json", "metrics_acceptor.json",
            "predictions_donor.npz", "predictions_acceptor.npz", "manifest.json")


def build_config(model: str, layer: int, bootstrap: int, family: str = "logistic",
                 params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    spec = MODELS[model]
    config = yaml.safe_load(spec["base"][family].read_text(encoding="utf-8"))
    note = (
        "one fixed layer, full model, all 52 LOUGO@70 folds; a layer read "
        "off these folds is not selection-eligible"
    )
    if params:
        note = ("one fixed layer and one fixed classifier operating point, used "
                "unchanged for every label node and fold. This LOUGO surface may "
                "select operating parameters; its selected score is a development "
                "estimate and does not replace the pinned architecture-comparison "
                "reference.")
    config["evaluation"] = {
        **config.get("evaluation", {}),
        "role": "sensitivity",
        "selection_eligible": False,
        "note": note,
    }
    config["features"] = {"name": spec["features"], "cache": spec["cache"]}
    config.setdefault("splits", {}).pop("inner_splits", None)
    model_cfg = {k: v for k, v in config.get("model", {}).items()
                 if k not in ("params", "search_grid", "fallback_params", "tune")}
    model_cfg["family"] = family
    base_params = config.get("model", {}).get("params", {}) if params is None else params
    model_cfg["params"] = {**base_params, "layer__layer": int(layer)}
    config["model"] = model_cfg
    config.setdefault("reporting", {})["group_bootstrap_replicates"] = bootstrap
    return config


def endpoint_rows(run_dir: Path, model: str, layer: int, family: str = "logistic",
                  params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for task in ("donor", "acceptor"):
        path = run_dir / f"metrics_{task}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        endpoints = (payload.get("charter_report") or {}).get("endpoints") or {}
        for level, endpoint in endpoints.items():
            gb = ((endpoint.get("group_bootstrap") or {}).get("arm_a")
                  or {}).get("intervals") or {}
            row = {
                "model": model, "family": family,
                "params": json.dumps(params or {}, sort_keys=True),
                "layer": layer, "task": task, "level": level,
                "n_nodes": endpoint.get("n_nodes"),
                "macro_aupr": endpoint.get("macro_aupr"),
                "macro_aupr_baseline": endpoint.get("macro_aupr_baseline"),
                "macro_auroc": endpoint.get("macro_auroc"),
                "micro_aupr": endpoint.get("micro_aupr"),
                "hash": run_dir.name,
            }
            ranking = endpoint.get("ranking") or {}
            row["precision_at_1"] = ranking.get("precision_at_1")
            row["hit_rate_at_3"] = ranking.get("hit_rate_at_3")
            for key in ("macro_aupr", "micro_aupr", "precision_at_1",
                        "hit_rate_at_3"):
                iv = gb.get(key)
                row[f"{key}_lower"] = iv["lower"] if iv else None
                row[f"{key}_upper"] = iv["upper"] if iv else None
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-index", type=int, default=None,
                        help="run one entry of PSC_FIXED_SWEEP by flat index "
                             "(for a Slurm array); overrides --model/--family/"
                             "--grid/--knn-k/--layers")
    parser.add_argument("--print-tasks", action="store_true",
                        help="print the PSC_FIXED_SWEEP task table and exit")
    parser.add_argument("--model", choices=sorted(MODELS), required=False)
    parser.add_argument("--family", choices=("logistic", "knn"), default="logistic")
    parser.add_argument("--grid", action="store_true",
                        help="emit/run each fixed operating point separately")
    parser.add_argument("--knn-k", default=None,
                        help="comma list of k for --family knn --grid; default "
                             f"{','.join(str(k) for k in DEFAULT_KNN_K)}")
    parser.add_argument("--layers", default=None,
                        help="comma list or 'a-b' range; default every layer")
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="group-bootstrap replicates per config; default 0 "
                             "for the exploratory matrix")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--emit-only", action="store_true",
                        help="write the configs and their hashes, run nothing")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    tasks = sweep_tasks()
    if args.print_tasks:
        print(f"{'idx':>4} {'model':<10}{'family':<10}{'layer':>5}  params")
        for index, task in enumerate(tasks):
            print(f"{index:>4} {task['model']:<10}{task['family']:<10}"
                  f"{task['layer']:>5}  {json.dumps(task['params'], sort_keys=True)}")
        print(f"\n{len(tasks)} tasks -> --array=0-{len(tasks) - 1}")
        return 0

    if args.task_index is not None:
        if not 0 <= args.task_index < len(tasks):
            parser.error(f"--task-index must be in [0, {len(tasks) - 1}]")
        task = tasks[args.task_index]
        args.model, args.family, args.grid = task["model"], task["family"], True
        args.layers = str(task["layer"])
        points = [task["params"]]
        point_indices = [task["point_index"]]
    elif args.model is None:
        parser.error("--model is required unless --task-index or --print-tasks")

    spec = MODELS[args.model]
    knn_ks = (tuple(int(x) for x in args.knn_k.split(","))
              if args.knn_k else DEFAULT_KNN_K)
    if args.knn_k and not (args.family == "knn" and args.grid):
        parser.error("--knn-k applies only to --family knn --grid")
    # The untuned logistic profile keeps its original filename: layer_depth_test.py
    # and plot_layer_depth_profile.py already read it.
    tag = f"{args.family}{'_grid' if args.grid else ''}"
    default_out = (f"layer_sweep_{args.model}.tsv"
                   if (args.family, args.grid) == ("logistic", False)
                   else f"layer_sweep_{args.model}_{tag}.tsv")
    out = args.out or REPO_ROOT / "data/ml/eval" / default_out

    if args.layers is None:
        layers = list(range(spec["n_layers"]))
    elif "-" in args.layers and "," not in args.layers:
        lo, hi = args.layers.split("-")
        layers = list(range(int(lo), int(hi) + 1))
    else:
        layers = [int(x) for x in args.layers.split(",")]
    if args.task_index is None:
        points = operating_points(args.family, knn_ks) if args.grid else [None]
        point_indices = list(range(len(points)))

    GENERATED.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    emitted: List[Dict[str, Any]] = []
    for layer in layers:
      for point_index, params in zip(point_indices, points):
        config = build_config(args.model, layer, args.bootstrap,
                              family=args.family, params=params)
        run_hash = config_hash(config)
        run_dir = RESULTS / run_hash
        complete = all((run_dir / f).exists() and (run_dir / f).stat().st_size
                       for f in REQUIRED)
        point_tag = f"_p{point_index:02d}" if args.grid else ""
        stem = f"{args.model}_{tag}_layer{layer}{point_tag}"
        if args.emit_only:
            path = GENERATED / f"{stem}.json"
            write_json(config, path)
            emitted.append({"layer": layer, "params": params, "hash": run_hash,
                            "config": str(path.relative_to(REPO_ROOT)),
                            "complete": complete})
            print(f"[layer {layer}] {'done ' if complete else 'todo '} "
                  f"{run_hash}  {path.relative_to(REPO_ROOT)}", flush=True)
            continue
        if not complete and not args.collect_only:
            path = GENERATED / f"{stem}.json"
            write_json(config, path)
            print(f"[layer {layer}] running -> {run_hash}", flush=True)
            result = subprocess.run(
                [sys.executable, "code/ml/run.py", "evaluate",
                 "--config", str(path.relative_to(REPO_ROOT)),
                 "--n_jobs", str(args.n_jobs),
                 "--bootstrap-jobs", str(args.n_jobs)],
                cwd=REPO_ROOT, capture_output=True, text=True,
            )
            if result.returncode != 0:
                print(f"[layer {layer}] FAILED rc={result.returncode}\n"
                      f"{result.stderr[-1500:]}", flush=True)
                continue
        elif complete:
            print(f"[layer {layer}] reuse {run_hash}", flush=True)
        got = endpoint_rows(run_dir, args.model, layer, args.family, params)
        if not got:
            print(f"[layer {layer}] no metrics at {run_dir}", flush=True)
        rows.extend(got)

    if args.emit_only:
        manifest = GENERATED / f"{args.model}_{tag}_manifest.json"
        write_json({"model": args.model, "family": args.family,
                    "fixed_grid": bool(args.grid),
                    "knn_k": list(knn_ks) if args.family == "knn" else None,
                    "bootstrap": args.bootstrap, "runs": emitted}, manifest)
        todo = sum(1 for e in emitted if not e["complete"])
        print(f"\nwrote {len(emitted)} configs -> {manifest.relative_to(REPO_ROOT)}"
              f"  ({todo} still to run)")
        return 0

    if rows:
        import csv
        fields = list(rows[0])
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {out} ({len(rows)} rows, "
              f"{len({r['layer'] for r in rows})} layers)")
        for level in sorted({r["level"] for r in rows}):
            sub = [r for r in rows if r["level"] == level
                   and r["macro_aupr"] is not None]
            if not sub:
                continue
            best = max(sub, key=lambda r: r["macro_aupr"])
            worst = min(sub, key=lambda r: r["macro_aupr"])
            print(f"  {level:11} best L{best['layer']:<3} "
                  f"{best['macro_aupr']:.4f} | worst L{worst['layer']:<3} "
                  f"{worst['macro_aupr']:.4f} | spread "
                  f"{best['macro_aupr'] - worst['macro_aupr']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
