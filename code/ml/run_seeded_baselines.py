#!/usr/bin/env python3
"""Run and summarize reproducible multi-seed model baselines.

Each (config, seed) is a normal hash-keyed ``run.py`` evaluation. Completed
runs are skipped, so an interrupted overnight sweep can simply be relaunched.
The index is rewritten after every seed and reports mean +/- sample SD rather
than selecting the luckiest initialization.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code" / "ml"))
sys.path.insert(0, str(REPO_ROOT / "code" / "utils"))

from provenance import config_hash, write_json  # noqa: E402
from run import load_config, validate_evaluation_contract  # noqa: E402


def complete_run(path: Path) -> bool:
    required = (
        "summary.json",
        "metrics_donor.json",
        "metrics_acceptor.json",
        "predictions_donor.npz",
        "predictions_acceptor.npz",
    )
    return all((path / name).is_file() for name in required)


def rebuild_index(
    configs: List[Path], seeds: List[int], results_dir: Path, output: Path
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    for path in configs:
        base = load_config(path)
        arm = base.get("features", {}).get("name", path.stem)
        for seed in seeds:
            config = copy.deepcopy(base)
            config.setdefault("model", {})["random_state"] = seed
            run_hash = config_hash(config)
            run_dir = results_dir / run_hash
            record: Dict[str, Any] = {
                "arm": arm,
                "config": str(path),
                "seed": seed,
                "config_hash": run_hash,
                "results_dir": str(run_dir),
                "complete": complete_run(run_dir),
            }
            if record["complete"]:
                record["summary"] = json.loads(
                    (run_dir / "summary.json").read_text(encoding="utf-8")
                )
            runs.append(record)

    aggregates: Dict[str, Any] = {}
    for path in configs:
        arm = load_config(path).get("features", {}).get("name", path.stem)
        arm_runs = [r for r in runs if r["arm"] == arm and r["complete"]]
        aggregates[arm] = {
            "n_complete": len(arm_runs),
            "n_planned": len(seeds),
            "tasks": {},
        }
        for task in ("donor", "acceptor"):
            endpoint_names = sorted(
                {
                    endpoint
                    for run in arm_runs
                    for endpoint in run["summary"].get(task, {}).get("endpoints", {})
                },
                key=lambda value: (
                    {"class": 0, "superclass": 1, "pathway": 2, "donor": 3}.get(
                        value, 99
                    ),
                    value,
                ),
            )
            task_summary: Dict[str, Any] = {"endpoints": {}}
            for endpoint in endpoint_names:
                endpoint_summary: Dict[str, Any] = {}
                for metric in (
                    "macro_aupr",
                    "macro_aupr_baseline",
                    "micro_aupr",
                    "micro_aupr_baseline",
                ):
                    values = [
                        run["summary"][task]["endpoints"][endpoint].get(metric)
                        for run in arm_runs
                        if run["summary"]
                        .get(task, {})
                        .get("endpoints", {})
                        .get(endpoint, {})
                        .get(metric)
                        is not None
                    ]
                    if values:
                        endpoint_summary[metric] = {
                            "mean": float(np.mean(values)),
                            "sd": (
                                float(np.std(values, ddof=1))
                                if len(values) > 1
                                else None
                            ),
                            "n": len(values),
                        }
                task_summary["endpoints"][endpoint] = endpoint_summary
            aggregates[arm]["tasks"][task] = task_summary

    payload = {
        "design": (
            "All seeds use identical LOUGO@70 data, features, nodes, union-group "
            "folds, and pinned hyperparameters. Class, superclass, pathway, and "
            "donor endpoints are aggregated separately. Report mean and sample "
            "SD; do not select the best seed."
        ),
        "selection_rule": (
            "Architecture selection may use the declared seed aggregate only; "
            "no individual seed is eligible for promotion."
        ),
        "seeds": seeds,
        "runs": runs,
        "aggregates": aggregates,
    }
    write_json(payload, output)
    return payload


def seeded_config(base: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """The exact run config for one seed.

    Factored out because the sharded and serial paths must agree on it to the
    byte: they address the same hash-keyed result directory, so any drift here
    would silently split one sweep across two directories, each looking like a
    half-finished run of the other.
    """
    config = copy.deepcopy(base)
    config.setdefault("model", {})["random_state"] = seed
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help=(
            "run only the (seed, config) units congruent to this index modulo "
            "--shard-count. For a scheduler array, where each task is a separate "
            "process on a separate node."
        ),
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=None,
        help="total number of shards; required with --shard-index",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help=(
            "rebuild the aggregate index from whatever runs are complete and "
            "exit. Run this once after a sharded array finishes."
        ),
    )
    parser.add_argument(
        "--bootstrap-jobs",
        type=int,
        default=1,
        help="parallel workers for each run's group bootstrap",
    )
    parser.add_argument(
        "--fit-jobs",
        type=int,
        default=None,
        help=(
            "override each run's model.n_jobs fitting workers. Scheduling only: "
            "model.n_jobs is excluded from the config hash, so a sweep run on a "
            "64-core allocation lands in the same result directories as one run "
            "on the 40-core default."
        ),
    )
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "data/ml/results")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "data/ml/eval/mlp_seed_sweep.json"
    )
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds contains duplicates")
    if args.bootstrap_jobs < 1:
        raise SystemExit("--bootstrap-jobs must be at least 1")

    sharded = args.shard_index is not None or args.shard_count is not None
    if sharded:
        if args.shard_index is None or args.shard_count is None:
            raise SystemExit("--shard-index and --shard-count must be given together")
        if args.shard_count < 1:
            raise SystemExit("--shard-count must be at least 1")
        if not 0 <= args.shard_index < args.shard_count:
            raise SystemExit(
                f"--shard-index must be in [0, {args.shard_count}); "
                f"got {args.shard_index}"
            )
    if sharded and args.index_only:
        raise SystemExit("--index-only rebuilds the whole index; it is not sharded")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # A complete regeneration and a priority seed sweep may legitimately reach
    # this command at the same time.  They share hash-keyed run directories, so
    # serialise writers on the aggregate output rather than allowing both to
    # start the same incomplete seed.  The descriptor stays open until main()
    # returns and the kernel releases the lock if a process exits unexpectedly.
    #
    # A shard must NOT take this lock: the whole point of an array is that the
    # units run concurrently, and they are already disjoint by construction.
    # Shards are protected per result directory inside the loop instead, and
    # they leave the index alone -- rebuild it once with --index-only afterwards.
    if not sharded:
        lock_path = args.output.with_name(args.output.name + ".lock")
        lock_handle = lock_path.open("w", encoding="utf-8")
        print(f"waiting for seed-sweep lock: {lock_path}", flush=True)
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        print(f"acquired seed-sweep lock: {lock_path}", flush=True)

    bases = [(config_path, load_config(config_path)) for config_path in args.configs]
    for config_path, base in bases:
        family = base.get("model", {}).get("family")
        if family not in {"mlp", "multitask_mlp", "random_forest"}:
            raise SystemExit(f"{config_path}: seeded sweep requires a stochastic family")
        contract = validate_evaluation_contract(base)
        required = contract.get("required_seeds")
        if contract.get("selection_unit") != "seed_aggregate":
            raise SystemExit(
                f"{config_path}: stochastic selection requires selection_unit=seed_aggregate"
            )
        if seeds != required:
            raise SystemExit(
                f"{config_path}: selection aggregate requires seeds {required}, got {seeds}"
            )

    if args.index_only:
        payload = rebuild_index(args.configs, seeds, args.results_dir, args.output)
        n_complete = sum(int(r["complete"]) for r in payload["runs"])
        print(f"complete: {n_complete}/{len(payload['runs'])}; index: {args.output}")
        return 0 if n_complete == len(payload["runs"]) else 1

    # Seed is the outer loop deliberately: an interrupted queue leaves matched
    # arms for several seeds, rather than all seeds for sequence and none for
    # structure. Partial overnight output is therefore still interpretable.
    # Sharding preserves that order and strides through it, so a partially
    # dispatched array is balanced across arms for the same reason.
    units = [(seed, config_path, base) for seed in seeds for config_path, base in bases]
    if sharded:
        units = units[args.shard_index :: args.shard_count]
        print(
            f"shard {args.shard_index}/{args.shard_count}: {len(units)} unit(s)",
            flush=True,
        )

    failures: List[str] = []
    for seed, config_path, base in units:
        config = seeded_config(base, seed)
        run_dir = args.results_dir / config_hash(config)
        if complete_run(run_dir):
            print(f"SKIP complete {config_path.stem} seed={seed} -> {run_dir.name}", flush=True)
            continue
        # Two shards can only collide if the same array is submitted twice. A
        # non-blocking per-result-directory lock turns that into a skip rather
        # than two processes writing one hash directory.
        unit_lock = None
        if sharded:
            lock_dir = args.results_dir / ".locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            unit_lock = (lock_dir / f"{run_dir.name}.lock").open("w", encoding="utf-8")
            try:
                fcntl.flock(unit_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                print(
                    f"SKIP running elsewhere {config_path.stem} seed={seed} "
                    f"-> {run_dir.name}",
                    flush=True,
                )
                unit_lock.close()
                continue
        try:
            generated = args.output.parent / "generated_configs"
            generated.mkdir(parents=True, exist_ok=True)
            generated_config = generated / f"{config_path.stem}.seed{seed}.json"
            write_json(config, generated_config)
            print(f"START {config_path.stem} seed={seed} -> {run_dir.name}", flush=True)
            # One arm's failure must not take the queue's remaining arms and
            # seeds with it: a bad config once cost an overnight sweep every run
            # queued behind it. Record it, keep going, and exit nonzero at the
            # end so the failure is still impossible to miss.
            command = [
                sys.executable,
                str(REPO_ROOT / "code/ml/run.py"),
                "evaluate",
                "--config",
                str(generated_config),
                "--results_dir",
                str(args.results_dir),
                "--bootstrap-jobs",
                str(args.bootstrap_jobs),
            ]
            if args.fit_jobs:
                command += ["--n_jobs", str(args.fit_jobs)]
            completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
            if completed.returncode != 0:
                failures.append(f"{config_path.stem} seed={seed}")
                print(
                    f"FAIL  {config_path.stem} seed={seed} "
                    f"(exit {completed.returncode}); continuing",
                    flush=True,
                )
                continue
            # A shard is one of many concurrent writers, so it must not rewrite
            # the shared aggregate; --index-only does that once at the end.
            if not sharded:
                rebuild_index(args.configs, seeds, args.results_dir, args.output)
            print(f"DONE  {config_path.stem} seed={seed}", flush=True)
        finally:
            if unit_lock is not None:
                unit_lock.close()

    if sharded:
        if failures:
            print(f"failed runs ({len(failures)}): {', '.join(failures)}")
            return 1
        print(f"shard {args.shard_index}/{args.shard_count} complete")
        return 0

    payload = rebuild_index(args.configs, seeds, args.results_dir, args.output)
    n_complete = sum(int(r["complete"]) for r in payload["runs"])
    print(f"complete: {n_complete}/{len(payload['runs'])}; index: {args.output}")
    if failures:
        print(f"failed runs ({len(failures)}): {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
