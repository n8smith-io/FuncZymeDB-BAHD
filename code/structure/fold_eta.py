#!/usr/bin/env python3
"""
fold_eta.py

"Is the fold working, how far through is it, and when should I come back?"

Run this from a Bridges-2 login node while a fold job is live. It reads the
store and the run records that `fold_esmfold2.py` refreshes every couple of
minutes.

This tool is written to be incapable of showing a healthy report over a failing
run. The version it replaces was not, and the cost was real: an array in which
every single fold threw an exception displayed as "19 finished", because
`complete_with_failures` starts with the word `complete`, the summary counted
statuses rather than structures, and no failure count was printed anywhere.
Hours passed before anyone read the store.

The rules here follow from that:

1. Structures are counted from the store, never from a job's opinion of itself.
2. Failures are printed at the top whenever there are any -- not buried in a
   table, and not deferred to `summarize_fold_runs.py`.
3. Every terminal status is named explicitly. An unrecognised status is shown
   verbatim as UNKNOWN rather than bucketed into a friendly-sounding one.
4. A record not touched recently is STALE regardless of how far into its run it
   got. The staleness check runs before the "warming up" case, because a job
   that died during model load is exactly the one that never wrote a projection.
5. The exit status is nonzero when the run needs attention, so this can be used
   in a watch loop or a hook.

Deliberately read-only and stdlib-only: safe to run repeatedly against a live
store from a second session, and needs no environment beyond python.

Usage:
    python fold_eta.py --store_dir folded_esmfold2 --queue_size 9055
    watch -n 300 python fold_eta.py --store_dir folded_esmfold2 --queue_size 9055
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

# A record older than this is not a live figure: the job is dead, descheduled,
# or stuck. fold_esmfold2.py rewrites at least every 120 s, and a single fold of
# the longest sequence in the queue is the only legitimate reason for a long
# gap, so this is a wide margin.
STALE_SECONDS = 1800

# Terminal statuses, and whether each is a problem. Anything not listed is
# reported as UNKNOWN rather than assumed benign.
TERMINAL_STATUS = {
    "complete":                     (False, "finished, no failures"),
    "complete_with_failures":       (True,  "finished, but some folds failed"),
    "probe_complete":               (False, "probe finished; submit the full run"),
    "nothing_to_do":                (False, "no unfolded sequences were left"),
    "stopped_at_deadline":          (False, "stopped cleanly before the wall clock"),
    "stopped_signal":               (False, "stopped cleanly on a signal"),
    "aborted_all_failing":          (True,  "ABORTED: nothing folded at all"),
    "aborted_low_plddt":            (True,  "ABORTED: output quality below the guard"),
    "aborted_cuda_fault":           (True,  "ABORTED: the CUDA context faulted"),
    "aborted_consecutive_failures": (True,  "ABORTED: too many failures in a row"),
    "aborted_model_load":           (True,  "ABORTED: the model would not load"),
    "aborted_import":               (True,  "ABORTED: transformers import failed"),
}


def human(seconds: float) -> str:
    if seconds < 0:
        return "0m"
    hours, rem = divmod(int(seconds), 3600)
    minutes = rem // 60
    if hours >= 24:
        return f"{hours // 24}d{hours % 24:02d}h"
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"


def local(dt: datetime) -> str:
    """UTC and local side by side. The scheduler and the records speak UTC; the
    person deciding when to come back does not."""
    return f"{dt.strftime('%Y-%m-%d %H:%M')}Z ({dt.astimezone().strftime('%a %H:%M %Z')})"


def count_folded(store_dir: Path) -> int:
    """Ground truth: an entry exists when its confidence file does."""
    return sum(1 for _ in store_dir.glob("*/*/confidence.json"))


def load_runs(run_dir: Path) -> list[tuple[Path, dict]]:
    runs = []
    for path in sorted(run_dir.glob("*.json")):
        try:
            runs.append((path, json.loads(path.read_text())))
        except (json.JSONDecodeError, OSError):
            # A record caught mid-rewrite is not an error worth stopping for;
            # write_run_record renames into place, so the next read gets it.
            continue
    return runs


def squeue_rows() -> list[str] | None:
    try:
        out = subprocess.run(
            ["squeue", "--me", "--noheader", "-o", "%.12i %.18j %.9T %.11M %.11L %R"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [line for line in out.stdout.splitlines() if line.strip()]


def scheduler_running(rows: list[str] | None) -> list[str]:
    """Job ids the scheduler says are RUNNING for this store's job names.

    Read so the report can reconcile the records against the queue. A job that
    Slurm calls RUNNING but that has not yet written a record is not "no live
    run" -- it is a job in `import torch` or the 330 s checkpoint load, and
    saying otherwise contradicts the queue listing printed directly above it.
    """
    found = []
    for row in rows or []:
        fields = row.split()
        if len(fields) >= 3 and fields[2] == "RUNNING" and "esmfold2" in fields[1]:
            found.append(fields[0])
    return found


def report_failures(runs: list[tuple[Path, dict]]) -> int:
    """Print every failure the run records know about. Returns the total."""
    errors: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    lengths: list[int] = []
    for _, run in runs:
        for f in run.get("folds", []):
            if f.get("status") != "failed":
                continue
            kinds[f.get("error_kind") or "error"] += 1
            errors[(f.get("error") or "unrecorded")[:160]] += 1
            lengths.append(f.get("length") or 0)
    if not errors:
        return 0

    total = sum(errors.values())
    print("!" * 68)
    print(f"!! {total} FOLD(S) FAILED")
    print("!" * 68)
    print("by kind : " + ", ".join(f"{k}={n}" for k, n in kinds.most_common()))
    if lengths:
        print(f"lengths : {min(lengths)}-{max(lengths)} aa")
    print("\ndistinct errors, most frequent first:")
    for message, n in errors.most_common(5):
        print(f"  {n:>5}x  {message}")
    if len(errors) > 5:
        print(f"  ... and {len(errors) - 5} more distinct message(s)")
    print()
    return total


def report_terminal(runs: list[tuple[Path, dict]]) -> int:
    """Print finished runs by status. Returns the number in a bad state."""
    finished = [(p, r) for p, r in runs if r.get("status") not in (None, "running")]
    if not finished:
        return 0
    bad = 0
    print("finished runs:")
    for path, run in finished:
        status = run.get("status", "")
        is_bad, description = TERMINAL_STATUS.get(status, (True, "UNKNOWN STATUS"))
        bad += int(is_bad)
        counts = run.get("counts", {})
        marker = "!!" if is_bad else "  "
        print(f" {marker} {path.stem:<30} {status:<30} "
              f"folded={counts.get('folded', 0):<6} failed={counts.get('failed', 0):<5} "
              f"{description}")
        for key in ("abort_reason", "stop_reason", "remaining_at_stop", "oom_min_length"):
            if run.get(key) is not None:
                print(f"      {key}: {run[key]}")
    print()
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description="Progress and finish time of a fold run.")
    parser.add_argument("--store_dir", default="folded_esmfold2",
                        help="Structure store being written into.")
    parser.add_argument("--queue_size", type=int, default=0,
                        help="Total sequences in the fold queue. Enables the global figures.")
    parser.add_argument("--run_dir", default="",
                        help="Read run records from here instead of <store_dir>/runs.")
    args = parser.parse_args()

    store_dir = Path(args.store_dir)
    run_dir = Path(args.run_dir) if args.run_dir else store_dir / "runs"
    if not run_dir.is_dir():
        print(f"ERROR: no run records at {run_dir} -- has a job started yet?",
              file=sys.stderr)
        return 1

    now = time.time()
    runs = load_runs(run_dir)
    running = [(p, r) for p, r in runs if r.get("status") == "running"]
    live = [(p, r) for p, r in running if now - p.stat().st_mtime <= STALE_SECONDS]
    stale = [(p, r) for p, r in running if now - p.stat().st_mtime > STALE_SECONDS]

    folded = count_folded(store_dir)
    attempted = sum(r.get("counts", {}).get("attempted", 0) for _, r in runs)
    failed = sum(r.get("counts", {}).get("failed", 0) for _, r in runs)

    # ---- headline, from the store ----------------------------------------
    print(f"store    : {store_dir}")
    if args.queue_size:
        pct = 100.0 * folded / args.queue_size
        print(f"progress : {folded:,} / {args.queue_size:,} folded ({pct:.1f}%), "
              f"{args.queue_size - folded:,} remaining")
    else:
        print(f"progress : {folded:,} folded (pass --queue_size for the percentage)")
    print(f"attempts : {attempted:,} attempted, {failed:,} failed")
    print(f"runs     : {len(live)} live, {len(stale)} stale, "
          f"{len(runs) - len(running)} finished, {len(runs)} records")
    print()

    # The check the old tool could not make: work attempted, nothing to show.
    if attempted and not folded:
        print("#" * 68)
        print("# NOTHING HAS BEEN FOLDED. Every attempt so far has failed.")
        print("# This is not a slow start -- it is a broken configuration.")
        print("#" * 68)
        print()

    problems = report_failures(runs)
    bad_runs = report_terminal(runs)

    if stale:
        print("!" * 68)
        print(f"!! {len(stale)} run record(s) not updated in over "
              f"{STALE_SECONDS // 60} minutes.")
        print("!! A job that died leaves its last record behind at status 'running'.")
        print("!! Its sequences are unfolded, not late. Cross-check `squeue --me`.")
        print("!" * 68)
        for path, run in stale:
            age = now - path.stat().st_mtime
            counts = run.get("counts", {})
            print(f"   {path.stem:<30} last write {human(age)} ago, "
                  f"folded={counts.get('folded', 0)}")
        print()

    rows = squeue_rows()
    if rows is not None:
        print("queue:")
        print(f"  {'JOBID':>12} {'NAME':>18} {'STATE':>9} {'ELAPSED':>11} "
              f"{'LEFT':>11} REASON/NODE")
        for row in rows[:15]:
            print(f"  {row}")
        if not rows:
            print("  (nothing queued or running for this user)")
        print()

    # ---- projection, from the live runs ----------------------------------
    if not live:
        starting = scheduler_running(rows)
        if starting:
            # Reconcile against the queue rather than contradicting it.
            print(f"Job(s) {', '.join(starting)} are RUNNING but have not written a "
                  f"record yet.")
            print("That is the startup window: `import torch` off a shared filesystem, "
                  "then the")
            print("~13 GB checkpoint load. The first record appears before the load, the "
                  "first")
            print("fold a few minutes after it. Check back shortly, or watch the log:")
            print(f"    tail -F logs/fold_{starting[0]}.out")
            return 2 if (problems or bad_runs or stale) else 0
        print("No live run, and the scheduler has nothing running either.")
        print("Either everything finished or nothing is scheduled -- `squeue --me`.")
        print("To summarise what exists:")
        print(f"    python summarize_fold_runs.py --store_dir {store_dir}"
              + (f" --queue_size {args.queue_size}" if args.queue_size else ""))
        return 2 if (problems or bad_runs or stale) else 0

    print("| run | hardware | folded/assigned | phase | s/seq | remaining | ETA |")
    print("|---|---|---|---|---|---|---|")
    etas: list[float] = []
    for path, run in sorted(live, key=lambda x: x[0].stem):
        counts = run.get("counts", {})
        gpu = (run.get("gpu") or {}).get("name") or "cpu"
        proj = run.get("projection")
        age = now - path.stat().st_mtime
        folds = run.get("folds", [])
        phase = folds[-1].get("phase", "-") if folds else "loading"
        cell = (f"| {path.stem[:22]} | {gpu} | "
                f"{counts.get('folded', 0)}/{counts.get('assigned', '?')} | {phase} |")
        if not proj:
            print(f"{cell} - | - | warming up ({human(age)} in) |")
            continue
        # The stored ETA was computed when the record was written; the clock has
        # moved since, so subtract the record's age rather than reporting a
        # finish time that is quietly in the past.
        remaining = max(proj["eta_seconds"] - age, 0.0)
        etas.append(remaining)
        print(f"{cell} {proj.get('seconds_per_sequence_recent', 0):.1f} | "
              f"{proj['remaining_sequences']:,} | {human(remaining)} |")
    print()

    if not etas:
        print("No run has folded enough sequences to project yet. Try again shortly.")
        return 2 if (problems or bad_runs or stale) else 0

    last = max(etas)
    finish = datetime.now(timezone.utc) + timedelta(seconds=last)
    print(f"work left on the live run(s) : {human(last)}")
    print(f"projected finish             : {local(finish)}")

    # The projection is per-run and does not know about the wall clock. If the
    # remaining work does not fit inside the allocation, say so here rather than
    # letting the finish time above imply one job will get there.
    for path, run in live:
        proj = run.get("projection")
        deadline = run.get("deadline_utc")
        if not (proj and deadline):
            continue
        try:
            end = datetime.fromisoformat(deadline)
        except ValueError:
            continue
        short_by = ((datetime.now(timezone.utc) + timedelta(seconds=proj["eta_seconds"]))
                    - end).total_seconds()
        if short_by > 0:
            print(f"\nNOTE: {path.stem} will hit its wall clock about {human(short_by)} "
                  f"short of finishing. It stops cleanly and the next job in the chain "
                  f"resumes from the store. If nothing is queued behind it, submit one:")
            print("    bash run.sh")

    print("\nWhen it is done, before pulling anything home:")
    print(f"    python summarize_fold_runs.py --store_dir {store_dir}"
          + (f" --queue_size {args.queue_size}" if args.queue_size else ""))
    print(f"    tar czf folded_results.tar.gz {store_dir}/")
    return 2 if (problems or bad_runs or stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
