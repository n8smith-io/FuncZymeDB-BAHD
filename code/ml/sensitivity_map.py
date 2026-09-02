#!/usr/bin/env python3
"""
sensitivity_map.py

The (layer, C) response surface at fixed hyperparameters, on the reported folds.

Why this exists instead of a wider search
-----------------------------------------

The headline LOOGO run tuned ``layer`` and ``C`` inside every inner fold: 36 x 6
combinations, five inner splits, per node, per outer fold -- about 3.0M logistic
fits and 22 hours. The selections it recorded say that search was not measuring
much. Leave-one-group-out folds share ~98% of their training rows, so an
informative inner objective would pick nearly the same hyperparameters every
time. Instead a typical acceptor node used **five of the six** C values across
its 52 folds, its modal C held in 46% of them and its modal layer in 34%, and
43.5% of all picks landed on a grid boundary -- a U-shaped distribution, which
is what an argmax over noise looks like when ties break toward the extremes.

A search that unstable buys variance, not accuracy, and it costs 216x the
compute of a single fit. So this module asks the prior question directly: **how
much does (layer, C) actually matter here?** One fit per node per fold per cell,
no inner CV, on the same folds the paper reports:

    nested search   ~3.0M fits    22 h
    full 36 x 7 map  ~708k fits   ~2.5 h on 80 cores
    one fixed cell    ~2.8k fits   about a minute

That last line is the point. If the surface is flat, the headline evaluation
stops being an overnight job and every downstream arm -- the paired bootstrap,
the RF/SVM/MLP/kNN comparison, the six union thresholds, the ESM3 variants --
becomes affordable.

Using the result honestly
-------------------------

**Do not read the maximum of this map as a performance estimate, and do not pick
the operating point from it.** Both are selection on the same folds the number
is reported from, which is exactly the bias the group-aware folds exist to
prevent. The intended use is the opposite: declare the operating point *in
advance* from the published ESMC work -- ``C=0.1``, final layer, which is
directly comparable because the reference pipeline is also
``StandardScaler`` + ``lbfgs`` with no class weighting -- and use this map only
to show that the declared point sits on a plateau. A flat surface makes the
pre-declaration unimpeachable. A surface with a real peak elsewhere is a
finding to handle explicitly, not a value to quietly adopt.

Comparability across cells
--------------------------

Cells are aggregated over the nodes evaluable in **every** cell, not over each
cell's own evaluable set. A node whose folds fail at one C and not another
would otherwise move the denominator between cells and confound the surface
with a shifting node set -- the same trap ``viability.curve`` avoids for the
identity curve. Per-node AUPRs are written out so the common set can be
recomputed without refitting.

Per-node summaries are enough to re-derive a *macro* average but not a micro one
or an MCC, both of which need the scores themselves. Each cell therefore also
writes its out-of-fold score matrix to ``<out>_scores/``, and every aggregate on
the common node set is computed from those arrays. It costs about 70 KB per cell
and it means the next metric someone wants is a re-read of this directory rather
than another pass over the surface.

Usage::

    # coarse first pass (every 3rd layer, 7 C values)
    python code/ml/sensitivity_map.py --layer-stride 3

    # full surface
    python code/ml/sensitivity_map.py --layer-stride 1 --out data/ml/eval/sens_full

Long runs must be launched detached -- see CLAUDE.md::

    code/utils/run_detached.sh sensmap python code/ml/sensitivity_map.py --layer-stride 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from data import load_dataset, load_orthogroup_map  # noqa: E402
from evaluation import evaluate  # noqa: E402
from features import EmbeddingCache  # noqa: E402
from metrics import aggregate_over_columns  # noqa: E402
from models import assert_no_class_weight, build_model  # noqa: E402
from provenance import write_json, write_rows_tsv  # noqa: E402
from similarity import cluster_connected_components  # noqa: E402
from splitters import build_groups, make_folds  # noqa: E402

TASKS = ("donor", "acceptor")

#: The C grid, spanning the range the v7 stack searched. Wider than the nested
#: run's 1e-3..1e2, because that grid saturated at both boundaries -- but here
#: the extra breadth costs two cells, not a multiplier on every inner fit.
DEFAULT_C_VALUES = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)

#: Declared in advance, from the published ESMC layer sweep. Flagged in the
#: output so the plateau check has something to point at.
REFERENCE_C = 0.1

#: k values for the kNN depth profile. 100 is the ESMC paper's own setting and
#: is the declared replication point; the smaller values are context, because at
#: n=337 a 100-neighbour vote covers about a third of the training set and may
#: be degenerate here in a way it is not on their database.
DEFAULT_K_VALUES = (5.0, 25.0, 100.0)

#: The ESMC paper reports functional information peaking around three quarters
#: of the way through the stack. Recorded per cell as ``layer_fraction`` so the
#: claim can be checked directly against our own profile rather than by eye,
#: and so 36-layer and 80-layer models are comparable on one axis.
REFERENCE_DEPTH_FRACTION = 0.75


def build_folds(dataset, min_seq_id: float, max_component_fraction: Optional[float]):
    """The headline fold structure: leave-one-group-out on cluster ∪ orthogroup.

    Rebuilt here rather than read from the results directory so the map cannot
    silently drift onto a different split from the run it informs. The fold hash
    is printed and recorded; it must match the headline run's.
    """
    clustering = cluster_connected_components(
        dataset.sequences, min_seq_id, max_component_fraction=max_component_fraction
    )
    groups = build_groups(
        "cluster+orthogroup",
        dataset.enzyme_ids,
        cluster_of=clustering.cluster_of,
        orthogroups=dataset.orthogroups,
    )
    return make_folds("leave_one_group_out", groups)


def cell_spec(family: str, value: float, *, knn_metric: str = "euclidean"):
    """A pipeline pinned to one hyperparameter value, with no search grid.

    ``value`` is ``C`` for logistic and ``n_neighbors`` for knn. The kNN arm
    exists to replicate the ESMC paper's own depth protocol -- they profile
    layers by k-nearest-neighbour performance at k=100 -- so that our layer
    choice is anchored to where they started rather than asserted independently.
    Two deviations are unavoidable and are recorded rather than hidden: they
    score EC-class *accuracy* on a large database, whereas this is multi-label
    AUPR on 337 enzymes, where k=100 is a neighbourhood of roughly a third of
    the training set and will smooth heavily toward the prior. The comparable
    quantity is the *shape* of the profile, not its level.

    ``knn_metric`` defaults to Euclidean, which is what this function pinned
    before the option existed, so an old command reproduces its old surface.
    Pass ``cosine`` to profile the metric the declared arm actually uses
    (``knn_esmc600m_loogo.yaml``). The dense screen in
    ``data/ml/eval/knn_grid_esmc_600m.tsv`` puts cosine ahead of Euclidean at
    every level on a selection-free average over the whole layer x k surface,
    so a Euclidean profile understates the declared arm by a small margin.
    """
    spec = build_model(family)
    if family == "logistic":
        spec.pipeline.set_params(clf__C=float(value))
    elif family == "knn":
        spec.pipeline.set_params(clf__n_neighbors=int(value),
                                 clf__metric=str(knn_metric))
    else:
        raise SystemExit(f"--family {family!r} is not supported by the map.")
    spec.param_grid = []  # nothing to search; tune=False is belt and braces
    assert_no_class_weight(spec)
    return spec


def common_nodes(cells: Sequence[Dict[str, Any]], task: str) -> List[str]:
    """Nodes that returned an AUPR in every cell of the map for this task."""
    sets: List[Set[str]] = [
        {n for n, v in cell["per_node"].items() if v is not None}
        for cell in cells
        if cell["task"] == task
    ]
    if not sets:
        return []
    common = set.intersection(*sets)
    return sorted(common)


def cell_scores_path(scores_dir: Path, cell: Dict[str, Any]) -> Path:
    """One file per cell, named by the coordinates that identify it."""
    return scores_dir / (
        f"{cell['task']}_layer{int(cell['layer']):03d}_"
        f"{cell['param']}{cell['value']:g}.npz"
    )


def common_set_metrics(
    cell: Dict[str, Any], nodes: Sequence[str], scores_dir: Optional[Path]
) -> Dict[str, Any]:
    """Macro/micro AUPR and MCC for one cell, restricted to ``nodes``.

    Falls back to the macro-only path when the cell has no stored scores, which
    is what every map written before ``<out>_scores/`` existed looks like. The
    fallback is flagged rather than silently thinned, since a row whose micro
    columns are empty for that reason should not be mistaken for a cell where
    micro was genuinely unavailable.
    """
    if scores_dir is not None:
        path = cell_scores_path(scores_dir, cell)
        if path.exists():
            with np.load(path, allow_pickle=True) as data:
                node_names = [str(n) for n in data["node_names"]]
                index = {name: j for j, name in enumerate(node_names)}
                columns = [index[n] for n in nodes if n in index]
                return aggregate_over_columns(
                    data["y_true"], data["y_score"], node_names, columns
                )
    values = [cell["per_node"][n] for n in nodes if cell["per_node"].get(n) is not None]
    return {
        "macro_aupr": float(np.mean(values)) if values else None,
        "micro_reason": "scores_not_written",
    }


def summarise(
    cells: Sequence[Dict[str, Any]],
    task: str,
    scores_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Per-cell aggregates over the common node set, plus the surface's spread.

    Macro *and* micro AUPR, and MCC at the declared threshold: a surface can be
    flat under one average and not the other, and the plateau argument this map
    exists to make is only as good as the metric it is made in.
    """
    nodes = common_nodes(cells, task)
    rows: List[Dict[str, Any]] = []
    for cell in cells:
        if cell["task"] != task:
            continue
        common = common_set_metrics(cell, nodes, scores_dir)
        rows.append(
            {
                "task": task,
                "plm": cell["plm"],
                "family": cell["family"],
                "layer": cell["layer"],
                "layer_fraction": cell["layer_fraction"],
                "param": cell["param"],
                "value": cell["value"],
                "macro_aupr_common": common.get("macro_aupr"),
                "macro_aupr_baseline_common": common.get("macro_aupr_baseline"),
                "micro_aupr_common": common.get("micro_aupr"),
                "micro_aupr_baseline_common": common.get("micro_aupr_baseline"),
                "macro_mcc_common": common.get("macro_mcc"),
                "micro_mcc_common": common.get("micro_mcc"),
                "micro_reason": common.get("micro_reason"),
                "n_nodes_common": len(nodes),
                "macro_aupr_own": cell["macro_aupr_own"],
                "n_nodes_own": cell["n_nodes_own"],
                "skipped_fits": cell["skipped_fits"],
                "seconds": cell["seconds"],
                "is_reference": (
                    cell["family"] == "logistic" and cell["value"] == REFERENCE_C
                ),
            }
        )
    return {"task": task, "common_nodes": nodes, "rows": rows}


def backfill_baselines(
    targets: Sequence[Path],
    dataset,
    folds,
    X,
    tasks: Sequence[str],
    n_jobs: int,
    plm: str,
) -> int:
    """Add ``per_node_baseline`` to maps written before it was recorded.

    The baseline is the pooled out-of-fold prevalence of the node: it does not
    depend on the layer, on C, or on the model family, so re-fitting a whole
    surface to recover it would burn hours to learn a number that is already
    determined by the dataset and the folds. It does depend on *which* fits were
    skipped, which is why this runs one real cell per task through ``evaluate``
    rather than counting labels directly -- the value is produced by the same
    code path that produced the AUPRs it will sit beside.

    Refuses any target whose dataset digest or fold hash differs, since a
    baseline from a different split or a different database is not the baseline
    for those cells.
    """
    reference = {}
    for task in tasks:
        spec = cell_spec("logistic", REFERENCE_C)
        result = evaluate(
            spec,
            X[:, X.shape[1] - 1, :],
            dataset.task(task),
            folds,
            task=task,
            tune=False,
            n_jobs=n_jobs,
        )
        reference[task] = {
            n: m.get("aupr_baseline") for n, m in result.per_node.items()
        }
        print(f"  {task}: {len(reference[task])} node baseline(s)", flush=True)

    fold_hash = folds.hash()
    digest = dataset.provenance().get("db_sha256")
    patched = 0
    for path in targets:
        doc = json.loads(path.read_text())
        if doc["folds"]["fold_hash"] != fold_hash:
            raise SystemExit(f"{path}: fold hash differs; refusing to backfill.")
        if doc["dataset"].get("db_sha256") != digest:
            raise SystemExit(f"{path}: dataset digest differs; refusing to backfill.")
        if doc["grid"]["plm"] != plm:
            raise SystemExit(
                f"{path}: built from {doc['grid']['plm']}, not {plm}; "
                "backfill each model with its own --cache."
            )
        for cell in doc["cells"]:
            known = reference[cell["task"]]
            missing = set(cell["per_node"]) - set(known)
            if missing:
                raise SystemExit(f"{path}: no baseline for node(s) {sorted(missing)}")
            cell["per_node_baseline"] = {n: known[n] for n in cell["per_node"]}
        write_json(doc, path)
        print(f"  patched {len(doc['cells'])} cells in {path}", flush=True)
        patched += 1
    return patched


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="(layer, C) response surface at fixed hyperparameters."
    )
    parser.add_argument("--db", default="data/database/BAHDv8.pfam.json")
    parser.add_argument("--fasta", default="data/database/BAHDv8.pfam.fa")
    parser.add_argument("--og-db", default="data/database/BAHDv8.pfam.og.json")
    parser.add_argument("--cache", default="data/ml/embeddings/esmc_600m_all_layers.npz")
    parser.add_argument("--min-positives", type=int, default=5)
    parser.add_argument("--holdout", default="include")
    parser.add_argument("--min-seq-id", type=float, default=0.7)
    parser.add_argument("--max-component-fraction", type=float, default=0.5)
    parser.add_argument("--layer-stride", type=int, default=3)
    parser.add_argument(
        "--layers",
        default=None,
        help="explicit comma-separated layer indices; overrides --layer-stride",
    )
    parser.add_argument("--family", choices=("logistic", "knn"), default="logistic")
    parser.add_argument(
        "--knn-metric",
        choices=("euclidean", "cosine"),
        default="euclidean",
        help="distance for --family knn; default euclidean preserves the "
             "surface this script produced before the option existed, cosine "
             "matches the declared kNN arm",
    )
    parser.add_argument(
        "--values",
        default=None,
        help="C values (logistic) or k values (knn); defaults per family",
    )
    parser.add_argument("--task", choices=TASKS, default=None)
    parser.add_argument("--n-jobs", type=int, default=80)
    parser.add_argument("--out", default="data/ml/eval/sensitivity_map")
    parser.add_argument(
        "--backfill",
        default=None,
        help="comma-separated existing map JSONs to add per_node_baseline to, "
        "instead of computing a surface. All must come from --cache's model.",
    )
    args = parser.parse_args(argv)

    if args.values:
        values = [float(x) for x in str(args.values).split(",") if x.strip()]
    else:
        values = list(DEFAULT_C_VALUES if args.family == "logistic" else DEFAULT_K_VALUES)
    param_name = "C" if args.family == "logistic" else "n_neighbors"

    dataset = load_dataset(
        args.db,
        args.fasta,
        min_positives=args.min_positives,
        holdout=args.holdout,
        orthogroup_map=load_orthogroup_map(args.og_db),
    )
    cache = EmbeddingCache.load(args.cache)
    X = cache.matrix_for(dataset.enzyme_ids)
    if X.ndim != 3:
        raise SystemExit(f"{args.cache} has no layer axis (shape {X.shape}).")

    folds = build_folds(dataset, args.min_seq_id, args.max_component_fraction)
    n_layers = X.shape[1]
    if args.layers:
        layers = sorted({int(x) for x in str(args.layers).split(",") if x.strip()})
        bad = [l for l in layers if not 0 <= l < n_layers]
        if bad:
            raise SystemExit(f"layer(s) {bad} out of range for {n_layers} layers.")
    else:
        layers = list(range(0, n_layers, max(1, args.layer_stride)))
        if n_layers - 1 not in layers:
            layers.append(n_layers - 1)  # the final layer is a declared reference

    tasks = (args.task,) if args.task else TASKS
    n_cells = len(layers) * len(values) * len(tasks)
    three_quarters = int(round(REFERENCE_DEPTH_FRACTION * (n_layers - 1)))
    print(
        f"{dataset.n} enzymes | {cache.plm} {n_layers} layers d={X.shape[2]}\n"
        f"folds: {len(folds)} leave-one-group-out over {folds.n_groups} groups "
        f"(hash {folds.hash()[:16]})\n"
        f"family: {args.family} | {param_name} {values}\n"
        f"grid: layers {layers}\n"
        f"ESMC paper's ~3/4 depth for this model is layer {three_quarters}\n"
        f"{n_cells} cells, n_jobs={args.n_jobs}",
        flush=True,
    )

    if args.backfill:
        targets = [Path(p.strip()) for p in args.backfill.split(",") if p.strip()]
        missing = [p for p in targets if not p.exists()]
        if missing:
            raise SystemExit(f"no such map(s): {missing}")
        print(f"backfilling baselines into {len(targets)} map(s)", flush=True)
        backfill_baselines(targets, dataset, folds, X, tasks, args.n_jobs, cache.plm)
        return 0

    out = Path(args.out)
    scores_dir = out.with_name(out.name + "_scores")
    scores_dir.mkdir(parents=True, exist_ok=True)
    cells: List[Dict[str, Any]] = []
    started = time.perf_counter()

    for layer in layers:
        X_layer = X[:, layer, :]
        for value in values:
            spec = cell_spec(args.family, value, knn_metric=args.knn_metric)
            for task in tasks:
                t0 = time.perf_counter()
                result = evaluate(
                    spec,
                    X_layer,
                    dataset.task(task),
                    folds,
                    task=task,
                    tune=False,  # the whole point: no inner search
                    n_jobs=args.n_jobs,
                )
                elapsed = time.perf_counter() - t0
                cells.append(
                    {
                        "task": task,
                        "plm": cache.plm,
                        "family": args.family,
                        "layer": int(layer),
                        "layer_fraction": round(layer / max(n_layers - 1, 1), 4),
                        "param": param_name,
                        "value": float(value),
                        "per_node": {
                            n: m.get("aupr") for n, m in result.per_node.items()
                        },
                        # AUPR is never reported bare (metrics.py). The baseline
                        # is invariant to layer and C -- it is the pooled
                        # out-of-fold prevalence -- but it is written per cell
                        # anyway, because deriving it separately would depend on
                        # assuming which fits were skipped.
                        "per_node_baseline": {
                            n: m.get("aupr_baseline") for n, m in result.per_node.items()
                        },
                        "macro_aupr_own": result.aggregates.get("macro_aupr"),
                        "micro_aupr_own": result.aggregates.get("micro_aupr"),
                        "macro_mcc_own": result.aggregates.get("macro_mcc"),
                        "n_nodes_own": result.aggregates.get("n_nodes"),
                        "skipped_fits": len(result.skipped),
                        "seconds": round(elapsed, 1),
                    }
                )
                # The scores behind the cell, so micro and MCC on the common node
                # set are a re-read rather than a re-fit of the surface.
                np.savez_compressed(
                    cell_scores_path(scores_dir, cells[-1]),
                    enzyme_ids=np.asarray(dataset.enzyme_ids, dtype=object),
                    node_names=np.asarray(result.node_names, dtype=object),
                    y_true=result.Y_true,
                    y_score=result.Y_score,
                )
                print(
                    f"  layer {layer:2d} ({layer / max(n_layers - 1, 1):.2f})  "
                    f"{param_name}={value:<8g} {task:<8s} "
                    f"macro={_fmt(result.aggregates.get('macro_aupr'))} "
                    f"micro={_fmt(result.aggregates.get('micro_aupr'))} "
                    f"mcc={_fmt(result.aggregates.get('macro_mcc'))} "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )
            # Written after every value, not at the end: a map that dies partway
            # keeps what it finished, and progress is visible on disk even when
            # stdout is buffered.
            _write(
                out, cells, dataset, folds, layers, values, tasks, args, cache,
                scores_dir,
            )

    total = time.perf_counter() - started
    print(f"\n{n_cells} cells in {total / 60:.1f} min")
    for task in tasks:
        report = summarise(cells, task, scores_dir)
        rows = [r for r in report["rows"] if r["macro_aupr_common"] is not None]
        if not rows:
            continue
        values = [r["macro_aupr_common"] for r in rows]
        best = max(rows, key=lambda r: r["macro_aupr_common"])
        ref = [r for r in rows if r["is_reference"]]
        print(
            f"\n== {task}: {len(report['common_nodes'])} node(s) common to all "
            f"{len(rows)} cells"
        )
        print(
            f"   surface: min {min(values):.4f}  median {np.median(values):.4f}  "
            f"max {max(values):.4f}  (spread {max(values) - min(values):.4f})"
        )
        print(
            f"   best cell: layer {best['layer']} (depth {best['layer_fraction']:.2f}), "
            f"{best['param']}={best['value']:g} -> {best['macro_aupr_common']:.4f}"
            f"  [micro {_fmt(best.get('micro_aupr_common'))}, "
            f"MCC {_fmt(best.get('macro_mcc_common'))}]"
        )
        # The plateau claim has to hold in micro too, so the micro spread is
        # printed beside the macro one rather than left in the TSV.
        micro = [r["micro_aupr_common"] for r in rows if r.get("micro_aupr_common")]
        if micro:
            print(
                f"   micro surface: min {min(micro):.4f}  "
                f"median {np.median(micro):.4f}  max {max(micro):.4f}  "
                f"(spread {max(micro) - min(micro):.4f})"
            )
        at_three_quarters = [r for r in rows if r["layer"] == three_quarters]
        if at_three_quarters:
            best_tq = max(at_three_quarters, key=lambda r: r["macro_aupr_common"])
            print(
                f"   at the ESMC paper's ~3/4 depth (layer {three_quarters}): "
                f"best {best_tq['param']}={best_tq['value']:g} "
                f"-> {best_tq['macro_aupr_common']:.4f}"
            )
        if ref:
            best_ref = max(ref, key=lambda r: r["macro_aupr_common"])
            print(
                f"   at the declared C={REFERENCE_C:g}: best layer {best_ref['layer']} "
                f"-> {best_ref['macro_aupr_common']:.4f}, "
                f"final layer -> "
                f"{_fmt(next((r['macro_aupr_common'] for r in ref if r['layer'] == layers[-1]), None))}"
            )
    print(f"\nwrote {out.with_name(out.name + '.json')}")
    return 0


def _write(
    out, cells, dataset, folds, layers, values, tasks, args, cache, scores_dir=None
) -> None:
    rows: List[Dict[str, Any]] = []
    reports = {}
    for task in tasks:
        report = summarise(cells, task, scores_dir)
        reports[task] = report["common_nodes"]
        rows.extend(report["rows"])
    write_rows_tsv(rows, out.with_name(out.name + ".tsv"))
    write_json(
        {
            "grid": {
                "plm": cache.plm,
                "family": args.family,
                "layers": layers,
                "n_layers_total": int(cache.n_layers),
                "values": values,
                "tasks": list(tasks),
                # Recorded for knn only, so a surface cannot be compared against
                # one built on the other distance without the difference being
                # visible in the file.
                **({"knn_metric": args.knn_metric} if args.family == "knn" else {}),
            },
            "folds": folds.summary(),
            "dataset": dataset.provenance(),
            "embedding_provenance": cache.provenance(),
            "reference_C": REFERENCE_C,
            "reference_depth_fraction": REFERENCE_DEPTH_FRACTION,
            "scores_dir": str(scores_dir) if scores_dir else None,
            "common_nodes": reports,
            "cells": cells,
        },
        out.with_name(out.name + ".json"),
    )


def _fmt(value: Any) -> str:
    return "--" if value is None else f"{float(value):.4f}"


__all__ = [
    "build_folds",
    "cell_scores_path",
    "cell_spec",
    "common_nodes",
    "common_set_metrics",
    "summarise",
]


if __name__ == "__main__":
    sys.exit(main())
