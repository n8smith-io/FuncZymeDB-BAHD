#!/usr/bin/env python3
"""Label viability accounting, and aggregates restricted to the viable set.

Spec E8 requires that labels falling below the positive floor *inside* the folds
be recorded and reported rather than silently dropped. The harness already
records them: every fit that produced no prediction lands in ``result.skipped``
and is summarised by ``evaluation.skip_report``. What was missing is the other
half -- the reported aggregates do not respect that accounting.

The problem this module fixes
-----------------------------

``metrics.aggregate_node_metrics`` averages every node that produced *any*
AUPR value. Under leave-one-OG-out that mixes three different kinds of node:

``evaluable``     every fold produced a prediction; the node is scored on all n
``partial``       some folds were skipped; the node is scored on a subset of
                  rows, and which subset depends on the fold scheme
``unevaluable``   every fold was skipped; the node contributes nothing

A macro average over the union is not an average of comparable quantities. On
the LOOGO acceptor run (``580e73c8dd95``) it reports 0.1635 over the 44 nodes
that returned a value; over the 37 fully-evaluated nodes it is 0.1898 against a
0.0927 prevalence baseline. Neither is wrong as arithmetic, but only the second
is an estimate of the same thing for every node in it, and only the second comes
with a defensible statement of what was excluded and why.

Unevaluable nodes also silently destroy micro aggregation. ``micro_metrics``
pools over enzymes with a prediction at *every* node, so a single node that all
folds skipped drops the complete set to zero rows and micro AUPR to ``null``.
That is what happened on the LOOGO acceptor run. Restricting to the viable node
set restores it.

Why nodes go unevaluable here
-----------------------------

Almost always ``inner_fold_single_class``: a node at the >=5 floor has its
positives spread across groups, so an inner group-aware fold ends up with none
of them and cannot be tuned. This is the condition the revision plan predicted
("expect some labels to fall below viability under cluster-aware folds") and it
is a property of the *fold scheme*, not of the label -- the same node is fine
under a random split. That is exactly why it must be reported next to the
number rather than folded into it.

Comparing runs (the identity curve)
-----------------------------------

Viability is not constant across a threshold sweep: lower ``min_seq_id`` means
fewer, larger groups, so more inner folds lose the positive class. A macro AUPR
that falls as the threshold drops would then confound the effect the curve is
meant to measure with a shrinking, shifting denominator -- and that curve is the
answer to R2/R3 #2, so the confound is not survivable.

``curve`` mode therefore reports every threshold over the **intersection** of
nodes viable at all of them, alongside the per-threshold viability counts. The
common set is the comparable series; the counts are the caveat that goes with it.

Usage
-----

One run::

    python code/ml/viability.py report data/ml/results/580e73c8dd95

Several, as a comparable series (the identity curve)::

    python code/ml/viability.py curve data/ml/results/<hash> ... --out curve.tsv

Reads ``metrics_<task>.json``; also reads ``predictions_<task>.npz`` when it is
present, which is what allows micro to be recomputed on the restricted set.
Nothing is refit, so this cannot become a second selection step, and it can be
run against a job that is still writing other thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import aggregate_node_metrics, micro_metrics  # noqa: E402

TASKS = ("donor", "acceptor")

#: Node classes, in reporting order.
EVALUABLE = "evaluable"
PARTIAL = "partial"
UNEVALUABLE = "unevaluable"


def classify_node(node: Dict[str, Any], n_folds: int) -> str:
    """Which of the three viability classes a node falls into."""
    skipped = int(node.get("n_skipped_folds", 0) or 0)
    if skipped == 0:
        return EVALUABLE
    if skipped >= n_folds or node.get("aupr") is None:
        return UNEVALUABLE
    return PARTIAL


def load_task(run_dir: Path, task: str) -> Optional[Dict[str, Any]]:
    """The metrics payload for one task, or None when the task did not run."""
    path = run_dir / f"metrics_{task}.json"
    if not path.exists():
        return None
    with path.open() as handle:
        return json.load(handle)


def load_predictions(run_dir: Path, task: str) -> Optional[Dict[str, np.ndarray]]:
    """Raw out-of-fold arrays, when the run wrote them."""
    path = run_dir / f"predictions_{task}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def viability_table(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per node: its class, support, coverage and skip count."""
    n_folds = int(metrics.get("folds", {}).get("n_folds", 0))
    rows: List[Dict[str, Any]] = []
    for name, node in metrics["per_node"].items():
        n = int(node.get("n", 0) or 0)
        unevaluated = int(node.get("n_unevaluated", 0) or 0)
        rows.append(
            {
                "node": name,
                "class": classify_node(node, n_folds),
                "positives": int(node.get("positives", 0) or 0),
                "n_evaluated": n - unevaluated,
                "n_unevaluated": unevaluated,
                "n_skipped_folds": int(node.get("n_skipped_folds", 0) or 0),
                "n_folds": n_folds,
                "aupr": node.get("aupr"),
                "aupr_baseline": node.get("aupr_baseline"),
            }
        )
    order = {EVALUABLE: 0, PARTIAL: 1, UNEVALUABLE: 2}
    rows.sort(key=lambda r: (order[r["class"]], -r["n_skipped_folds"], r["node"]))
    return rows


def viable_nodes(metrics: Dict[str, Any]) -> List[str]:
    """Nodes every fold could evaluate, sorted."""
    return sorted(
        row["node"] for row in viability_table(metrics) if row["class"] == EVALUABLE
    )


def restricted_aggregates(
    metrics: Dict[str, Any],
    nodes: Sequence[str],
    predictions: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Macro/weighted aggregates over ``nodes``; micro too when arrays exist.

    ``nodes`` is taken as given rather than derived here, so ``curve`` can pass
    a common set that is narrower than any single run's viable set.
    """
    per_node = {
        name: node for name, node in metrics["per_node"].items() if name in set(nodes)
    }
    out: Dict[str, Any] = dict(aggregate_node_metrics(per_node))
    out["node_set_size"] = len(per_node)

    if predictions is None:
        out["micro_reason"] = "predictions_not_written"
        return out

    names = list(predictions["node_names"])
    keep = [i for i, name in enumerate(names) if name in set(nodes)]
    if not keep:
        out["micro_reason"] = "no_nodes_in_common"
        return out

    Y_true = predictions["y_true"][:, keep]
    Y_score = predictions["y_score"][:, keep]
    complete = ~np.isnan(Y_score).any(axis=1)
    out["n_enzymes_complete"] = int(complete.sum())
    out["n_enzymes_total"] = int(Y_score.shape[0])
    if not complete.any():
        out["micro_reason"] = "no_complete_enzymes"
        return out
    out.update(micro_metrics(Y_true[complete], Y_score[complete]))
    return out


def report_run(run_dir: Path, task: str) -> Optional[Dict[str, Any]]:
    """Viability accounting plus restricted aggregates for one run and task."""
    metrics = load_task(run_dir, task)
    if metrics is None:
        return None
    table = viability_table(metrics)
    counts = {cls: sum(1 for r in table if r["class"] == cls) for cls in
              (EVALUABLE, PARTIAL, UNEVALUABLE)}
    nodes = [r["node"] for r in table if r["class"] == EVALUABLE]
    predictions = load_predictions(run_dir, task)

    return {
        "run": run_dir.name,
        "task": task,
        "n_nodes_total": len(table),
        "counts": counts,
        "folds": metrics.get("folds", {}),
        "skip_report": metrics.get("skip_report", {}),
        "as_reported": metrics.get("aggregates", {}),
        "viable_only": restricted_aggregates(metrics, nodes, predictions),
        "viable_nodes": nodes,
        "excluded": [
            {k: r[k] for k in ("node", "class", "positives", "n_skipped_folds",
                               "n_folds", "n_evaluated")}
            for r in table
            if r["class"] != EVALUABLE
        ],
        "table": table,
    }


def _threshold_of(run_dir: Path) -> Optional[float]:
    """The run's ``min_seq_id``, read from its manifest."""
    path = run_dir / "manifest.json"
    if not path.exists():
        return None
    with path.open() as handle:
        manifest = json.load(handle)
    config = manifest.get("config", {})
    value = config.get("splits", {}).get("min_seq_id")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def curve(run_dirs: Sequence[Path], task: str) -> Dict[str, Any]:
    """Every run aggregated over the nodes viable in *all* of them."""
    reports: List[Dict[str, Any]] = []
    for run_dir in run_dirs:
        report = report_run(run_dir, task)
        if report is None:
            continue
        report["min_seq_id"] = _threshold_of(run_dir)
        reports.append(report)

    if not reports:
        return {"task": task, "runs": [], "common_nodes": []}

    common: Set[str] = set(reports[0]["viable_nodes"])
    for report in reports[1:]:
        common &= set(report["viable_nodes"])
    common_sorted = sorted(common)

    rows: List[Dict[str, Any]] = []
    for report in reports:
        run_dir = next(d for d in run_dirs if d.name == report["run"])
        metrics = load_task(run_dir, task)
        assert metrics is not None  # report_run already succeeded
        restricted = restricted_aggregates(
            metrics, common_sorted, load_predictions(run_dir, task)
        )
        rows.append(
            {
                "run": report["run"],
                "min_seq_id": report["min_seq_id"],
                "n_groups": report["folds"].get("n_groups"),
                "n_folds": report["folds"].get("n_folds"),
                "n_evaluable": report["counts"][EVALUABLE],
                "n_partial": report["counts"][PARTIAL],
                "n_unevaluable": report["counts"][UNEVALUABLE],
                "skipped_fits": report["skip_report"].get("total_skipped_fits"),
                "macro_aupr_as_reported": report["as_reported"].get("macro_aupr"),
                "macro_aupr_common": restricted.get("macro_aupr"),
                "macro_aupr_baseline_common": restricted.get("macro_aupr_baseline"),
                "micro_aupr_common": restricted.get("micro_aupr"),
                "macro_mcc_common": restricted.get("macro_mcc"),
                "micro_mcc_common": restricted.get("micro_mcc"),
                "n_nodes_common": restricted.get("node_set_size"),
            }
        )
    rows.sort(key=lambda r: (r["min_seq_id"] is None, -(r["min_seq_id"] or 0)))

    return {
        "task": task,
        "common_nodes": common_sorted,
        "n_common_nodes": len(common_sorted),
        "per_run_viable_counts": {r["run"]: r["counts"] for r in reports},
        "rows": rows,
    }


def _write_tsv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    columns = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write(
                "\t".join("" if row[c] is None else str(row[c]) for c in columns) + "\n"
            )


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    for task in (args.task,) if args.task else TASKS:
        report = report_run(run_dir, task)
        if report is None:
            continue
        counts = report["counts"]
        as_reported = report["as_reported"]
        viable = report["viable_only"]
        print(f"\n== {task}  ({report['run']})")
        print(
            f"   nodes: {counts[EVALUABLE]} evaluable, {counts[PARTIAL]} partial, "
            f"{counts[UNEVALUABLE]} unevaluable  of {report['n_nodes_total']}"
            f"   |  {report['skip_report'].get('total_skipped_fits', 0)} skipped fits"
        )
        print(
            f"   as reported : macro {_fmt(as_reported.get('macro_aupr'))} "
            f"vs baseline {_fmt(as_reported.get('macro_aupr_baseline'))} "
            f"over {as_reported.get('n_nodes')} nodes"
            f"  |  micro {_fmt(as_reported.get('micro_aupr'))}"
            f"  |  MCC@0.5 {_fmt(as_reported.get('macro_mcc'))}"
        )
        print(
            f"   viable only : macro {_fmt(viable.get('macro_aupr'))} "
            f"vs baseline {_fmt(viable.get('macro_aupr_baseline'))} "
            f"over {viable.get('node_set_size')} nodes"
            f"  |  micro {_fmt(viable.get('micro_aupr'))}"
            f"  |  MCC@0.5 {_fmt(viable.get('macro_mcc'))}"
            + (f"  [{viable['micro_reason']}]" if "micro_reason" in viable else "")
        )
        if report["excluded"]:
            print("   excluded:")
            for row in report["excluded"]:
                print(
                    f"     {row['node']:<45s} {row['class']:<12s} "
                    f"pos={row['positives']:<4d} "
                    f"skipped={row['n_skipped_folds']}/{row['n_folds']} folds"
                )
        if args.out:
            out = Path(args.out)
            _write_tsv(report["table"], out.with_name(f"{out.stem}_{task}.tsv"))
            with out.with_name(f"{out.stem}_{task}.json").open("w") as handle:
                json.dump(report, handle, indent=2)
            print(f"   wrote {out.with_name(f'{out.stem}_{task}.tsv')}")
    return 0


def cmd_curve(args: argparse.Namespace) -> int:
    run_dirs = [Path(d) for d in args.run_dirs]
    missing = [d for d in run_dirs if not d.exists()]
    if missing:
        raise SystemExit(f"no such results directory: {missing[0]}")

    for task in (args.task,) if args.task else TASKS:
        result = curve(run_dirs, task)
        if not result["rows"]:
            continue
        print(f"\n== {task}: {result['n_common_nodes']} node(s) viable at every "
              f"threshold, of {len(result['rows'])} run(s)")
        header = (
            f"   {'min_seq_id':>10s} {'groups':>7s} {'eval':>5s} {'unev':>5s} "
            f"{'macro(reported)':>16s} {'macro(common)':>14s} {'baseline':>9s} "
            f"{'micro(common)':>14s} {'MCC(common)':>12s}"
        )
        print(header)
        for row in result["rows"]:
            print(
                f"   {row['min_seq_id']:>10} {row['n_groups']:>7} "
                f"{row['n_evaluable']:>5} {row['n_unevaluable']:>5} "
                f"{_fmt(row['macro_aupr_as_reported']):>16} "
                f"{_fmt(row['macro_aupr_common']):>14} "
                f"{_fmt(row['macro_aupr_baseline_common']):>9} "
                f"{_fmt(row['micro_aupr_common']):>14} "
                f"{_fmt(row['macro_mcc_common']):>12}"
            )
        if args.out:
            out = Path(args.out)
            _write_tsv(result["rows"], out.with_name(f"{out.stem}_{task}.tsv"))
            with out.with_name(f"{out.stem}_{task}.json").open("w") as handle:
                json.dump(result, handle, indent=2)
            print(f"   wrote {out.with_name(f'{out.stem}_{task}.tsv')}")
    return 0


def _fmt(value: Any) -> str:
    return "--" if value is None else f"{float(value):.4f}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    rep = sub.add_parser("report", help="viability accounting for one run")
    rep.add_argument("run_dir")
    rep.add_argument("--task", choices=TASKS, default=None)
    rep.add_argument("--out", default=None, help="path stem for TSV/JSON output")
    rep.set_defaults(func=cmd_report)

    cur = sub.add_parser("curve", help="several runs over their common viable nodes")
    cur.add_argument("run_dirs", nargs="+")
    cur.add_argument("--task", choices=TASKS, default=None)
    cur.add_argument("--out", default=None, help="path stem for TSV/JSON output")
    cur.set_defaults(func=cmd_curve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
