#!/usr/bin/env python3
"""
summarize_fold_runs.py

Turn the fold run records into a table that can be cited.

`fold_esmfold2.py` writes one JSON per run into `<store_dir>/runs/`, holding the
hardware it ran on, the software versions, the settings, and every timing it
produced. The queue takes more than one 48-hour allocation, so a finished store
normally holds several records -- one per link of the job chain. This script
collapses those into the two things a methods section and a reviewer response
actually need:

1. What hardware produced the structures, stated as a fact of the run rather
   than as a recollection of what was requested. A link that landed on a
   V100-32 and a link that landed on an H100-80 are the same submission and
   very different seconds per residue; both are in the record, so both are in
   the table.
2. What it cost and how that scales -- seconds per sequence, seconds per
   residue, peak GPU memory against length, and the GPU-hours implied for the
   whole queue. Feasibility claims about folding at this scale should point at
   these numbers.

Stdlib only, so it runs in either `fz` or `esmfold2`, and can be run on the
remote host before the results are shipped back.

Usage:
python code/structure/summarize_fold_runs.py --store_dir data/structure/folded

python code/structure/summarize_fold_runs.py \
--store_dir data/structure/folded \
--markdown docs/fold_compute_record.md \
--csv data/structure/fold_timings.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Bin edges chosen against the BAHDv8 queue: median 442 aa, p95 508, a thin tail
# to 3,703. The tail is the part that decides GPU memory, so it gets its own
# bins rather than being averaged into the body of the distribution.
LENGTH_BINS = [(0, 200), (200, 400), (400, 600), (600, 800),
               (800, 1200), (1200, 2000), (2000, 10 ** 9)]


def bin_label(length: int) -> str:
    for low, high in LENGTH_BINS:
        if low <= length < high:
            return f"{low}-{high}" if high < 10 ** 9 else f"{low}+"
    return "?"


def load_runs(run_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(run_dir.glob("*.json")):
        try:
            runs.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            print(f"WARNING: unreadable run record {path}", file=sys.stderr)
    return runs


def hardware_label(run: dict) -> str:
    gpu = run.get("gpu")
    if not gpu:
        host = run.get("host", {})
        return f"CPU: {host.get('cpu_model', '?')}"
    return f"{gpu.get('name', '?')} ({gpu.get('memory_gb')} GB, sm_{gpu.get('compute_capability')})"


def fmt(value, spec: str = "") -> str:
    if value is None:
        return "-"
    return format(value, spec) if spec else str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize ESMFold2 run records.")
    parser.add_argument("--store_dir", default="data/structure/folded",
                        help="Structure store whose runs/ directory is read.")
    parser.add_argument("--run_dir", default="",
                        help="Read run records from here instead of <store_dir>/runs.")
    parser.add_argument("--queue_size", type=int, default=0,
                        help="Total sequences in the queue, for the projected-cost line.")
    parser.add_argument("--markdown", default="",
                        help="Write the report here as well as to stdout.")
    parser.add_argument("--csv", default="",
                        help="Write one row per fold here, for plotting time against length.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else Path(args.store_dir) / "runs"
    if not run_dir.is_dir():
        print(f"ERROR: no run records at {run_dir}", file=sys.stderr)
        return 1

    runs = load_runs(run_dir)
    if not runs:
        print(f"ERROR: {run_dir} holds no readable run records", file=sys.stderr)
        return 1

    lines: list[str] = ["# Fold compute record", ""]
    lines.append(f"{len(runs)} run record(s) from `{run_dir}`.")
    lines.append("")

    # --- per-run table -----------------------------------------------------
    lines.append("## Runs")
    lines.append("")
    lines.append("| run | hardware | settings | folded | failed | wall (h) | "
                 "load (s) | s/seq median | s/residue |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    all_folds: list[tuple[dict, dict]] = []
    total_wall = 0.0
    for run in runs:
        settings = run.get("settings", {})
        timings = run.get("timings", {})
        counts = run.get("counts", {})
        thr = run.get("throughput", {})
        ok = [f for f in run.get("folds", []) if f.get("status") == "ok"]
        all_folds.extend((run, f) for f in run.get("folds", []))
        wall_h = (timings.get("wall_seconds") or 0) / 3600.0
        total_wall += wall_h
        setting_str = (f"{settings.get('num_loops')}L/"
                       f"{settings.get('num_sampling_steps')}S/"
                       f"{settings.get('num_diffusion_samples')}x "
                       f"{settings.get('dtype')}")
        lines.append(
            f"| `{run.get('run_id', '?')}` | {hardware_label(run)} | {setting_str} | "
            f"{counts.get('folded', len(ok))} | {counts.get('failed', 0)} | "
            f"{wall_h:.2f} | {fmt(timings.get('model_load_seconds'), '.1f')} | "
            f"{fmt(thr.get('seconds_per_sequence_median'), '.1f')} | "
            f"{fmt(thr.get('seconds_per_residue'), '.4f')} |"
        )
    lines.append("")

    # --- environment -------------------------------------------------------
    # Printed once per distinct environment rather than per run: the links of
    # one chain are usually one environment, and repeating it per link hides the
    # case where they are not -- a resumed run can land on a different card.
    lines.append("## Environment")
    lines.append("")
    seen: dict[tuple, list[str]] = defaultdict(list)
    for run in runs:
        host = run.get("host", {})
        versions = run.get("versions", {})
        slurm = host.get("slurm", {})
        key = (hardware_label(run), host.get("cpu_model"), host.get("ram_gb"),
               host.get("cpu_logical_cores"), versions.get("torch"),
               versions.get("transformers"), host.get("python"),
               slurm.get("SLURM_JOB_PARTITION"), run.get("settings", {}).get("model"))
        seen[key].append(run.get("run_id", "?"))
    for key, run_ids in seen.items():
        (hw, cpu, ram, cores, torch_v, tf_v, py_v, partition, model) = key
        lines.append(f"- **{hw}** — {len(run_ids)} run(s)")
        lines.append(f"  - host: {cpu}, {cores} logical cores, {ram} GB RAM")
        if partition:
            lines.append(f"  - partition: `{partition}`")
        lines.append(f"  - model: `{model}`")
        lines.append(f"  - python {py_v}, torch {torch_v}, transformers {tf_v}")
    lines.append("")

    # --- timing against length --------------------------------------------
    ok_folds = [(r, f) for r, f in all_folds if f.get("status") == "ok"]
    failed_folds = [(r, f) for r, f in all_folds if f.get("status") == "failed"]

    if ok_folds:
        lines.append("## Fold time and memory against sequence length")
        lines.append("")
        lines.append("| length (aa) | n | median s | mean s | max s | median peak GPU (MiB) | "
                     "max peak GPU (MiB) | median pLDDT |")
        lines.append("|---|---|---|---|---|---|---|---|")
        by_bin: dict[str, list[dict]] = defaultdict(list)
        for _, f in ok_folds:
            by_bin[bin_label(f["length"])].append(f)
        for low, high in LENGTH_BINS:
            label = f"{low}-{high}" if high < 10 ** 9 else f"{low}+"
            group = by_bin.get(label)
            if not group:
                continue
            times = [f["seconds"] for f in group]
            mem = [f["peak_gpu_mib"] for f in group if f.get("peak_gpu_mib")]
            plddt = [f["plddt_mean"] for f in group if f.get("plddt_mean") is not None]
            mem_median = f"{statistics.median(mem):.0f}" if mem else "-"
            mem_max = f"{max(mem):.0f}" if mem else "-"
            plddt_median = f"{statistics.median(plddt):.3f}" if plddt else "-"
            lines.append(
                f"| {label} | {len(group)} | {statistics.median(times):.1f} | "
                f"{statistics.mean(times):.1f} | {max(times):.1f} | "
                f"{mem_median} | {mem_max} | {plddt_median} |"
            )
        lines.append("")

        # --- aggregate ------------------------------------------------------
        # Broken out by hardware. Pooling a V100 link and an H100 link into one
        # mean produces a seconds-per-sequence figure that describes no machine
        # that exists, and it is the figure a reviewer would quote.
        by_hardware: dict[str, list[dict]] = defaultdict(list)
        for run, f in ok_folds:
            by_hardware[hardware_label(run)].append(f)
        failed_by_hardware: dict[str, int] = defaultdict(int)
        for run, _ in failed_folds:
            failed_by_hardware[hardware_label(run)] += 1

        lines.append("## Cost and throughput")
        lines.append("")
        lines.append("Per-sequence figures are inference only. Model load is a per-job "
                     "cost, listed separately in the runs table above, and is what makes "
                     "many short jobs more expensive than a few long ones -- the reason "
                     "this queue is folded by one serial run rather than an array.")
        lines.append("")
        if len(by_hardware) > 1:
            lines.append("Reported per hardware type: these runs did not all land on the "
                         "same accelerator, and a pooled mean would describe no machine "
                         "that exists.")
            lines.append("")
        for hw, group in sorted(by_hardware.items()):
            times = [f["seconds"] for f in group]
            residues = sum(f["length"] for f in group)
            mean_s = statistics.mean(times)
            # A CPU run fills the same fields; billing them as GPU-hours would be
            # a quietly wrong unit on the one number most likely to be quoted.
            unit = "CPU-hours" if hw.startswith("CPU:") else "GPU-hours"
            rate_unit = "sequences/CPU-hour" if hw.startswith("CPU:") else "sequences/GPU-hour"
            lines.append(f"**{hw}**")
            lines.append("")
            lines.append(f"- structures folded: **{len(group)}** ({residues:,} residues), "
                         f"failed {failed_by_hardware.get(hw, 0)}")
            lines.append(f"- inference time: **{sum(times) / 3600.0:.2f} {unit}** "
                         f"({sum(times):,.0f} s)")
            lines.append(f"- seconds per sequence: median {statistics.median(times):.1f}, "
                         f"mean {mean_s:.1f}, max {max(times):.1f}")
            if residues:
                lines.append(f"- seconds per residue: {sum(times) / residues:.4f}")
            # Guarded rather than assumed positive: this is the report step, run
            # once at the end over everything, and a crash here after a
            # successful fold campaign would be an infuriating way to lose it.
            if mean_s > 0:
                lines.append(f"- throughput: {3600.0 / mean_s:.1f} {rate_unit}")
            if args.queue_size:
                lines.append(f"- the full {args.queue_size:,}-sequence queue at this rate: "
                             f"**{args.queue_size * mean_s / 3600.0:.1f} {unit}**")
            mem = [f["peak_gpu_mib"] for f in group if f.get("peak_gpu_mib")]
            if mem:
                lines.append(f"- peak GPU memory: median {statistics.median(mem):.0f} MiB, "
                             f"max {max(mem):.0f} MiB")
            lines.append("")
        lines.append(f"Across all runs: {len(ok_folds)} folded, {len(failed_folds)} failed, "
                     f"{total_wall:.2f} h of wall clock.")
        lines.append("")

    if failed_folds:
        lines.append("## Failures")
        lines.append("")
        lines.append("| hash | length | seconds | error |")
        lines.append("|---|---|---|---|")
        for _, f in sorted(failed_folds, key=lambda x: -x[1]["length"])[:25]:
            err = (f.get("error") or "").replace("|", "\\|")[:120]
            lines.append(f"| `{f['hash'][:12]}` | {f['length']} | "
                         f"{fmt(f.get('seconds'), '.1f')} | {err} |")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    if args.markdown:
        out = Path(args.markdown)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n")
        print(f"\nwrote {out}", file=sys.stderr)

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["run_id", "gpu", "hash", "length", "status", "seconds",
                             "infer_seconds", "pdb_seconds", "peak_gpu_mib", "plddt_mean",
                             "num_loops", "num_sampling_steps", "num_diffusion_samples"])
            for run, f in all_folds:
                settings = run.get("settings", {})
                writer.writerow([
                    run.get("run_id"), (run.get("gpu") or {}).get("name", "cpu"),
                    f.get("hash"), f.get("length"), f.get("status"), f.get("seconds"),
                    f.get("infer_seconds"), f.get("pdb_seconds"), f.get("peak_gpu_mib"),
                    f.get("plddt_mean"), settings.get("num_loops"),
                    settings.get("num_sampling_steps"), settings.get("num_diffusion_samples"),
                ])
        print(f"wrote {out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
