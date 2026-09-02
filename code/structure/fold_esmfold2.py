#!/usr/bin/env python3
"""
fold_esmfold2.py

Fold a queue of sequences with ESMFold2 into the content-addressed store, on one
GPU, serially.

Runs in the `esmfold2` env, not `fz` -- see `code/structure/esmfold2.yaml` for
why the two cannot be merged. This script travels to Bridges-2 inside the fold
bundle, so it imports only `seq_hash` from the repo and otherwise depends on
torch/transformers alone.

Three settings are load-bearing and were measured on CPU here before the job
moved to GPU (2026-08-03, ESMFold2-Fast):

- `--num_diffusion_samples` defaults to 32 in the model config, meaning 32
  structures per sequence. We keep one. Dropping 32 -> 1 took a 76 aa fold from
  82.8 s to 25.9 s *while simultaneously* raising loops 1 -> 3 and steps
  10 -> 50, so this is the single biggest lever available.
- `--num_loops` / `--num_sampling_steps` are the quality dial. At 1/10 a
  76 aa fold scored pLDDT 0.241; at the model card's 3/50 it scored 0.821.
  The cheap settings are not a cheaper version of the answer, they are a
  different and useless one.
- `--dtype float32`, on GPU as well as CPU. The checkpoint is *mixed* -- the
  language-model tower is bf16, the rest fp32 -- so any uniform cast fights it
  in one direction or the other. Casting up to fp32 works, because the tensors
  `infer_protein` builds internally come out at torch's default fp32 and agree.
  Casting down to bf16 does not: measured on an H100-80 (job 43011811,
  2026-08-05), 10 of 10 folds raised `mat1 and mat2 must have the same dtype,
  but got Float and BFloat16`, and an earlier 32-task array failed the same way
  on every sequence. fp32 costs ~26 GB of weights at 6.53 B parameters, which is
  comfortable on 80 GB. The untested third option, and the one to try if fp32 is
  too slow, is to not cast at all and let the checkpoint keep its native mix --
  the model card's `.cuda()` usage.


ORDER OF WORK
-------------
The queue is folded shortest-first, in two phases.

*Probe* (`--probe N`): N sequences sampled at length quantiles spanning the
whole range, including the longest one in the queue. They are folded first, at
production settings, into the production store -- not a throwaway smoke test but
the first N folds of the real run, chosen for what they tell us:

  1. They pin the cost curve across the full length range immediately. Folding
     is superlinear in length, so a rate measured only on 440 aa sequences
     underestimates a 3,700 aa one badly. With the range anchored from the
     start, the projection interpolates rather than extrapolates, and is worth
     believing within the first few minutes rather than the first few hours.
  2. They prove the longest sequence fits in VRAM before the run invests forty
     hours in the assumption. An OOM on the 3,703 aa outlier is worth
     discovering at minute five.
  3. They test quality across lengths, not just on whatever the head of the
     queue happens to be.

*Bulk*: everything else, ascending by length. Two reasons, and ETA precision is
not the main one -- the queue's interquartile range is 392-460 aa, so the bulk
is close to homogeneous and its rate would be steady in any order. The reasons
are that the 46 sequences over 1,000 aa carry all of the OOM risk and about 5%
of the total cost, so putting them last means a run that dies late has already
banked ~99% of the structures; and that a partially finished run is then a
complete set of short structures rather than a random half.


FAILURE HANDLING
----------------
The failure this version exists to prevent: a previous run reported 19 shards
"complete" having folded nothing at all, because the quality guard counted only
*successful* folds and so never fired when every fold failed. Guards here key on
attempts.

- Per-sequence exceptions are caught, classified and recorded; the run continues.
- CUDA OOM is retried once after emptying the cache, then recorded as `oom` and
  skipped. In ascending length order a run of OOMs is a length ceiling, which is
  reported as such.
- A CUDA fault (device-side assert, illegal access, unspecified launch failure)
  poisons the context -- every subsequent fold in this process would fail. The
  run stops with `aborted_cuda_fault` so the next job in the chain restarts with
  a fresh context.
- No successes in the first `--guard_after` *attempts* aborts the run.
- `--max_consecutive_failures` in a row anywhere aborts the run.
- Median pLDDT below `--min_plddt_guard` over the first `--guard_after`
  successes aborts the run: a wrong dtype produces confident-looking garbage at
  ~0.2 rather than crashing.
- SIGTERM (preemption, or Slurm's warning before the wall clock) writes a
  terminal record and exits cleanly.
- Any unhandled exception still writes a terminal record. A record left at
  status `running` forever is a bug, not a state.

Resumable by design: a sequence whose structure and confidence records both
exist is skipped, so a requeued or wall-clocked job costs only the folds it has
not done. Writes go to a temporary path and are renamed into place, so an
interrupted write never leaves a half-structure that a later run would trust.

The run stops itself before the wall clock (`--stop_before_deadline`, read from
`SLURM_JOB_END_TIME` when Slurm exports it) rather than being killed mid-fold,
so the last structure is complete and the record is final.

Every run writes a machine-readable record to `<store_dir>/runs/<run_id>.json`
holding the hardware it ran on, the software versions, the Slurm allocation, the
fold settings, and every timing the run produced. Each `confidence.json` carries
the `run_id`, so any single structure can be traced back to the machine and
settings that produced it.

Usage:
python code/structure/fold_esmfold2.py \
--fasta data/structure/fold_queue.fa \
--store_dir data/structure/folded_esmfold2 \
--device cuda \
--dtype float32 \
--num_loops 3 \
--num_sampling_steps 50 \
--num_diffusion_samples 1

Probe only, to get a measured price for the queue before committing the long
allocation:
python code/structure/fold_esmfold2.py ... --probe 12 --probe_only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seq_hash import (  # noqa: E402
    HASH_SCHEME,
    canonical_sequence,
    confidence_file,
    is_folded,
    read_fasta,
    sequence_hash,
    store_path,
    structure_file,
)


# Projection tuning. COST_MIN_FOLDS is the point at which a quadratic cost fit is
# worth trusting; below it, and whenever the fit is degenerate, the estimate
# falls back to a flat per-residue rate. CHECKPOINT_SECONDS bounds how stale the
# on-disk record can be, which is what `fold_eta.py` reads from a login session.
COST_MIN_FOLDS = 6
COST_MIN_RANGE_RATIO = 1.8
CHECKPOINT_SECONDS = 120

# Substrings that mean the CUDA context is unusable for the rest of the process.
# Distinguished from OOM, which is recoverable: an allocator OOM raises before
# the kernel is launched and leaves the context intact.
CUDA_FATAL_MARKERS = (
    "device-side assert",
    "illegal memory access",
    "unspecified launch failure",
    "misaligned address",
    "cuda error: unknown error",
    "no kernel image is available",
    # Observed on an H100 when a 1,820 aa full-model fold left too little GPU
    # workspace for cuSolver to create its handle.  This is not an ordinary,
    # sequence-level Python error: continuing in the same CUDA process cannot
    # repair the library/context resource failure.
    "cusolver_status_internal_error",
)

SLURM_KEYS = (
    "SLURM_CLUSTER_NAME", "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT", "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST", "SLURM_JOB_ACCOUNT", "SLURM_CPUS_PER_TASK",
    "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE", "SLURM_MEM_PER_NODE",
    "SLURM_SUBMIT_HOST", "SLURM_JOB_QOS", "SLURM_JOB_END_TIME",
)


# --------------------------------------------------------------------------
# Environment capture
# --------------------------------------------------------------------------

def _proc_field(path: str, prefix: str) -> str:
    """First line of a /proc file starting with `prefix`, or ''. Linux-only by
    design -- these paths do not exist elsewhere and the fallback is a null
    field in the record, not a failure."""
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(prefix):
                return line.split(":", 1)[-1].strip()
    except OSError:
        pass
    return ""


def host_environment() -> dict:
    """CPU, memory, OS and Slurm allocation for the node this run landed on."""
    mem = _proc_field("/proc/meminfo", "MemTotal")
    ram_gb = None
    if mem.endswith("kB"):
        ram_gb = round(int(mem.split()[0]) / (1024 * 1024), 1)
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": _proc_field("/proc/cpuinfo", "model name"),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "slurm": {k: os.environ[k] for k in SLURM_KEYS if k in os.environ},
    }


def gpu_environment(torch, device: str) -> dict | None:
    """GPU identity as torch sees it.

    `compute_capability` is the field that actually explains a timing: 7.0 is
    Volta with no bf16 and no TF32 path, 8.9 is Ada, 9.0 is Hopper. Reporting
    only the marketing name leaves that implicit.
    """
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    try:
        bf16 = bool(torch.cuda.is_bf16_supported())
    except Exception:
        bf16 = None
    return {
        "name": props.name,
        "memory_gb": round(props.total_memory / (1024 ** 3), 1),
        "compute_capability": f"{props.major}.{props.minor}",
        "multiprocessors": props.multi_processor_count,
        "visible_devices": torch.cuda.device_count(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "bf16_supported": bf16,
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def software_versions(torch) -> dict:
    versions = {"torch": torch.__version__}
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = None
    return versions


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------

def _solve3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting on a 3x3 system.

    Hand-rolled because this module is stdlib-only by contract -- see seq_hash.
    Returns None on a singular system rather than raising: a degenerate fit is
    an expected outcome early in a run, and the caller falls back.
    """
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(3):
            if r == col:
                continue
            factor = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= factor * m[col][c]
    return [m[i][3] / m[i][i] for i in range(3)]


def predict_seconds(coef: list[float], length: int) -> float:
    x = length / 1000.0
    return coef[0] + coef[1] * x + coef[2] * x * x


def fit_cost_model(folds: list[dict]) -> dict | None:
    """Least-squares `seconds ~ a + b*x + c*x^2` in x = length/1000.

    Quadratic because the pair-representation track of a folding trunk scales
    with the square of the sequence length, and this queue spans 100-3,703 aa.
    A flat per-residue rate is fine across the 392-460 aa interquartile band and
    wrong by a large factor at the top of the range, where 0.5% of the sequences
    carry roughly 5% of the total cost.

    Length is scaled to kilo-residues so the design matrix stays conditioned; at
    raw residue counts the x^4 term in the normal equations reaches 1e14 and the
    solve loses most of its precision.

    Returns None unless there are enough points spanning enough range for the
    quadratic term to mean anything. The caller falls back to a linear rate.
    """
    ok = [f for f in folds if f.get("status") == "ok" and f.get("seconds") is not None]
    if len(ok) < COST_MIN_FOLDS:
        return None
    lengths = [f["length"] for f in ok]
    if min(lengths) <= 0 or max(lengths) / min(lengths) < COST_MIN_RANGE_RATIO:
        return None

    sums = [0.0] * 5          # sum x^0 .. x^4
    rhs = [0.0] * 3           # sum y*x^0 .. y*x^2
    for f in ok:
        x = f["length"] / 1000.0
        y = float(f["seconds"])
        p = 1.0
        for k in range(5):
            sums[k] += p
            if k < 3:
                rhs[k] += y * p
            p *= x
    normal = [[sums[i + j] for j in range(3)] for i in range(3)]
    coef = _solve3(normal, rhs)
    if coef is None:
        return None

    # A fit that predicts a non-positive time anywhere in the observed range is
    # worse than no fit. Reject rather than emit a confident wrong ETA.
    lo, hi = min(lengths), max(lengths)
    for probe_len in (lo, (lo + hi) / 2, hi):
        if predict_seconds(coef, probe_len) <= 0:
            return None

    resid = [float(f["seconds"]) - predict_seconds(coef, f["length"]) for f in ok]
    mean_abs = sum(abs(r) for r in resid) / len(resid)
    mean_obs = sum(float(f["seconds"]) for f in ok) / len(ok)
    return {
        "coefficients": [round(c, 4) for c in coef],
        "basis_folds": len(ok),
        "length_range": [lo, hi],
        "mean_abs_error_seconds": round(mean_abs, 2),
        "mean_abs_error_fraction": round(mean_abs / mean_obs, 4) if mean_obs else None,
    }


def project_finish(folds: list[dict], remaining: list[tuple[str, str]],
                   now: float) -> dict | None:
    """Project the finish time over the exact list of sequences still to fold.

    The remaining lengths are known exactly, so the only estimated quantity is
    the per-sequence cost curve. Where the quadratic fit holds this sums a
    prediction per remaining sequence; where it does not yet, it falls back to a
    flat per-residue rate and says which it used, because a linear rate is
    honest about the bulk and optimistic about the tail.
    """
    ok = [f for f in folds if f.get("status") == "ok" and f.get("seconds") is not None]
    if not ok:
        return None

    model = fit_cost_model(folds)
    lengths = [len(s) for _, s in remaining]
    if model:
        eta_seconds = sum(predict_seconds(model["coefficients"], n) for n in lengths)
        basis = "quadratic_fit"
    else:
        seconds = sum(f["seconds"] for f in ok)
        residues = sum(f["length"] for f in ok)
        if not residues:
            return None
        eta_seconds = (seconds / residues) * sum(lengths)
        basis = "linear_per_residue"

    recent = ok[-25:]
    return {
        "basis": basis,
        "basis_folds": len(ok),
        "model": model,
        "seconds_per_residue_observed": round(
            sum(f["seconds"] for f in ok) / max(sum(f["length"] for f in ok), 1), 5),
        "seconds_per_sequence_recent": round(
            sum(f["seconds"] for f in recent) / len(recent), 2),
        "remaining_sequences": len(remaining),
        "remaining_residues": sum(lengths),
        "eta_seconds": round(eta_seconds, 1),
        "eta_utc": datetime.fromtimestamp(now + eta_seconds, timezone.utc)
                           .isoformat(timespec="seconds"),
        "computed_utc": datetime.fromtimestamp(now, timezone.utc)
                                .isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------
# Work selection
# --------------------------------------------------------------------------

def choose_probe(pending: list[tuple[str, str]], count: int) -> list[int]:
    """Indices into a length-sorted `pending` at quantiles spanning the range.

    Always includes the last element: the longest sequence in the queue is the
    one whose cost and memory footprint are least predictable from the rest, and
    the one whose absence would most distort a projection.
    """
    if count <= 0 or not pending:
        return []
    n = len(pending)
    if count >= n:
        return list(range(n))
    # Spaced by quantile, with the upper tail oversampled relative to its share
    # of the queue. Both halves are deliberate: most of the total cost is in the
    # 392-460 aa bulk, so the bulk rate has to be measured well, but the curve's
    # quadratic term is determined only by the handful of long sequences, and
    # without anchors up there the fit has no leverage at all.
    quantiles = [0.02, 0.10, 0.25, 0.40, 0.52, 0.65, 0.78, 0.88, 0.94,
                 0.97, 0.99, 0.995, 0.999, 1.0]
    picked: list[int] = []
    for q in quantiles:
        idx = min(int(round(q * (n - 1))), n - 1)
        if idx not in picked:
            picked.append(idx)
    picked.sort()

    # Trim from the middle, never the ends: the extremes are the anchors.
    while len(picked) > count:
        picked.pop(len(picked) // 2)

    # Top up by splitting the widest gap. Needed when the queue is short enough
    # that distinct quantiles collapse onto one index, and when more probe folds
    # are asked for than the table above names.
    while len(picked) < count:
        gap, at = max(((picked[i + 1] - picked[i], i) for i in range(len(picked) - 1)),
                      default=(0, 0))
        if gap < 2:
            break
        picked.insert(at + 1, picked[at] + gap // 2)
    return picked


def build_work_list(pending: list[tuple[str, str]], probe_count: int,
                    probe_only: bool) -> tuple[list[tuple[str, str]], int]:
    """(ordered work, number of leading items that are probe folds).

    `pending` arrives length-sorted. The probe items are lifted to the front in
    ascending length order; the rest follow, still ascending.
    """
    probe_idx = choose_probe(pending, probe_count)
    probe_set = set(probe_idx)
    probe_items = [pending[i] for i in probe_idx]
    if probe_only:
        return probe_items, len(probe_items)
    rest = [item for i, item in enumerate(pending) if i not in probe_set]
    return probe_items + rest, len(probe_items)


# --------------------------------------------------------------------------
# Record IO
# --------------------------------------------------------------------------

def write_run_record(path: Path, record: dict) -> None:
    """Atomic rewrite. Called repeatedly during the run, so a job that dies at
    the wall clock still leaves the timings it had already earned."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def classify_error(exc: BaseException, torch) -> tuple[str, bool]:
    """(kind, fatal). `fatal` means the CUDA context cannot be reused."""
    candidates = []
    for holder, name in ((torch.cuda, "OutOfMemoryError"), (torch, "OutOfMemoryError")):
        t = getattr(holder, name, None)
        if isinstance(t, type):
            candidates.append(t)
    if candidates and isinstance(exc, tuple(candidates)):
        return "oom", False
    text = f"{type(exc).__name__}: {exc}".lower()
    for marker in CUDA_FATAL_MARKERS:
        if marker in text:
            return "cuda_fault", True
    if "out of memory" in text:
        return "oom", False
    return "error", False


# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fold sequences with ESMFold2 on one GPU.")
    parser.add_argument("--fasta", required=True,
                        help="Fold queue from build_fold_manifest.py (headers are hashes).")
    parser.add_argument("--store_dir", required=True,
                        help="Content-addressed structure store to write into.")
    parser.add_argument("--model", default="biohub/ESMFold2",
                        help="HuggingFace model id (default: biohub/ESMFold2).")
    parser.add_argument("--device", default="cuda",
                        help="torch device: cuda or cpu (default: cuda).")
    parser.add_argument("--dtype", default="float32",
                        choices=["float32", "bfloat16"],
                        help="Uniform model dtype. bfloat16 is measured-broken with this "
                             "checkpoint on GPU as well as CPU; see docstring.")
    parser.add_argument("--num_loops", type=int, default=3,
                        help="Recycling loops (default: 3, the model card's value).")
    parser.add_argument("--num_sampling_steps", type=int, default=50,
                        help="Diffusion sampling steps (default: 50, the model card's value).")
    parser.add_argument("--num_diffusion_samples", type=int, default=1,
                        help="Structures sampled per sequence (config default is 32; we keep 1).")

    parser.add_argument("--probe", type=int, default=12,
                        help="Fold this many length-spanning sequences first, to pin the "
                             "cost curve and test the longest sequence early (default: 12). "
                             "0 disables.")
    parser.add_argument("--probe_only", action="store_true",
                        help="Stop after the probe. Prices the whole queue in minutes, "
                             "from a short allocation that schedules quickly, before "
                             "committing the long one.")
    parser.add_argument("--order", default="length", choices=["length", "queue"],
                        help="Bulk fold order: ascending length (default) or queue order.")

    parser.add_argument("--shard", type=int, default=0,
                        help="This shard's index, 0-based (default: 0). Sharding is kept "
                             "only for running two processes on one large card; the "
                             "default is a single serial run.")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Total shards; work is split round-robin over the ordered "
                             "list (default: 1).")

    parser.add_argument("--stop_before_deadline", type=float, default=900.0,
                        help="Stop this many seconds before the allocation ends rather "
                             "than being killed mid-fold (default: 900). The end time "
                             "comes from SLURM_JOB_END_TIME, or --max_hours.")
    parser.add_argument("--max_hours", type=float, default=0.0,
                        help="Hard cap on this process's wall clock. 0 uses the Slurm "
                             "allocation end time if available, else no cap.")

    parser.add_argument("--threads", type=int, default=0,
                        help="torch intra-op threads. 0 leaves the default. Relevant on CPU only.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Fold at most N sequences then stop. 0 disables.")
    parser.add_argument("--max_length", type=int, default=0,
                        help="Skip sequences longer than this. 0 disables.")
    parser.add_argument("--log", default="",
                        help="Append per-sequence timings here (default: <store_dir>/fold.log).")
    parser.add_argument("--run_dir", default="",
                        help="Where the hardware/timing run record goes (default: <store_dir>/runs).")
    parser.add_argument("--note", default="",
                        help="Free-text label stored in the run record, e.g. 'step sweep, 30'.")

    parser.add_argument("--min_plddt_guard", type=float, default=0.4,
                        help="Abort if median pLDDT over the first --guard_after successes "
                             "is below this. 0 disables. Catches a bad dtype in minutes.")
    parser.add_argument("--guard_after", type=int, default=10,
                        help="How many folds the guards wait for before judging (default: 10).")
    parser.add_argument("--max_consecutive_failures", type=int, default=20,
                        help="Abort after this many consecutive failures (default: 20). "
                             "0 disables.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    wall_start = time.time()
    started_utc = datetime.now(timezone.utc)

    t0 = time.time()
    import torch  # imported after argparse so --help stays instant
    torch_import_seconds = round(time.time() - t0, 2)

    if args.threads:
        torch.set_num_threads(args.threads)

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: --device cuda requested but torch reports no CUDA device. "
              "Refusing to silently fall back to CPU: a CPU run of this queue is "
              "a multi-month job, not a slow one.", file=sys.stderr)
        return 2

    store_dir = Path(args.store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else store_dir / "fold.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    job = os.environ.get("SLURM_JOB_ID") or "local"
    suffix = f"_shard{args.shard}" if args.num_shards > 1 else ""
    run_id = f"{job}{suffix}_{started_utc.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path(args.run_dir) if args.run_dir else store_dir / "runs"
    run_path = run_dir / f"{run_id}.json"

    # Deadline. Slurm exports SLURM_JOB_END_TIME as epoch seconds; --max_hours is
    # the fallback for a bare srun or a local run. Stopping short of the wall
    # clock is what makes the last structure complete and the record final,
    # instead of a SIGKILL halfway through a write.
    deadline = None
    if args.max_hours > 0:
        deadline = wall_start + args.max_hours * 3600.0
    slurm_end = os.environ.get("SLURM_JOB_END_TIME", "")
    if slurm_end.isdigit():
        slurm_deadline = float(slurm_end) - args.stop_before_deadline
        deadline = min(deadline, slurm_deadline) if deadline else slurm_deadline

    record = {
        "run_id": run_id,
        "status": "running",
        "note": args.note,
        "started_utc": started_utc.isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "store_dir": str(store_dir),
        "shard": args.shard,
        "num_shards": args.num_shards,
        "settings": {
            "model": args.model,
            "device": device,
            "dtype": args.dtype,
            "num_loops": args.num_loops,
            "num_sampling_steps": args.num_sampling_steps,
            "num_diffusion_samples": args.num_diffusion_samples,
            "order": args.order,
            "probe": args.probe,
            "probe_only": args.probe_only,
            "max_length": args.max_length or None,
            "limit": args.limit or None,
        },
        "deadline_utc": (datetime.fromtimestamp(deadline, timezone.utc)
                         .isoformat(timespec="seconds") if deadline else None),
        "host": host_environment(),
        "gpu": gpu_environment(torch, device),
        "versions": software_versions(torch),
        "timings": {"torch_import_seconds": torch_import_seconds},
        "counts": {"folded": 0, "failed": 0, "oom": 0, "attempted": 0, "assigned": 0},
        "folds": [],
    }
    # Written before any work: if the job dies on model load or is killed by the
    # scheduler, the hardware it was given is still on record.
    write_run_record(run_path, record)

    # SIGTERM is what Slurm sends before SIGKILL on preemption or at the wall
    # clock. Catching it turns a lost record into a clean stop.
    stopping = {"flag": False, "reason": ""}

    def _on_term(signum, _frame):
        stopping["flag"] = True
        stopping["reason"] = f"signal {signal.Signals(signum).name}"
        print(f"\n[signal] {stopping['reason']} received -- finishing the current "
              f"fold, then stopping cleanly.", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_term)
        except (ValueError, OSError):
            pass

    def finalize(status: str, exit_code: int, **extra) -> int:
        """Single exit path. Every terminal state comes through here, so a record
        cannot be left at `running` by a path that forgot to close it."""
        record["status"] = status
        record.update(extra)
        record["timings"]["wall_seconds"] = round(time.time() - wall_start, 2)
        record["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        # A finished run has no future. Leaving the last projection behind would
        # make fold_eta.py report it as still owing hours of work.
        record.pop("projection", None)
        write_run_record(run_path, record)
        c = record["counts"]
        print(f"\n=== {status}: folded {c['folded']}, failed {c['failed']} "
              f"(oom {c['oom']}) of {c['attempted']} attempted", flush=True)
        print(f"run record: {run_path}", flush=True)
        return exit_code

    # ----------------------------------------------------------------------
    # Assign work before loading the model, so a run with nothing to do exits
    # without paying the load.
    # ----------------------------------------------------------------------
    queue_start = time.time()
    pending: list[tuple[str, str]] = []
    skipped_long = 0
    for name, raw in read_fasta(args.fasta):
        seq = canonical_sequence(raw)
        if not seq:
            continue
        if args.max_length and len(seq) > args.max_length:
            skipped_long += 1
            continue
        h = (name if len(name) == 64 and all(c in "0123456789abcdef" for c in name)
             else sequence_hash(seq))
        if is_folded(store_dir, h):
            continue
        pending.append((h, seq))

    if args.order == "length":
        # Hash breaks ties so the order is deterministic across resumptions.
        pending.sort(key=lambda item: (len(item[1]), item[0]))

    work, probe_n = build_work_list(
        pending, args.probe if args.order == "length" else 0, args.probe_only)
    if args.num_shards > 1:
        kept_probe = sum(1 for i in range(probe_n) if i % args.num_shards == args.shard)
        work = [item for i, item in enumerate(work) if i % args.num_shards == args.shard]
        probe_n = kept_probe
    if args.limit:
        work = work[:args.limit]
        probe_n = min(probe_n, len(work))

    record["timings"]["queue_scan_seconds"] = round(time.time() - queue_start, 2)
    record["queue"] = {
        "fasta": str(args.fasta),
        "pending_total": len(pending),
        "assigned": len(work),
        "probe_folds": probe_n,
        "residues_assigned": sum(len(s) for _, s in work),
        "skipped_over_max_length": skipped_long,
        "length_min": min((len(s) for _, s in work), default=0),
        "length_max": max((len(s) for _, s in work), default=0),
    }
    record["counts"]["assigned"] = len(work)

    print(f"queue    : {len(pending)} pending, {len(work)} assigned to this run", flush=True)
    if work:
        print(f"lengths  : {record['queue']['length_min']}-"
              f"{record['queue']['length_max']} aa, "
              f"{record['queue']['residues_assigned']:,} residues", flush=True)
    if probe_n:
        probe_lengths = [len(s) for _, s in work[:probe_n]]
        print(f"probe    : {probe_n} folds spanning {min(probe_lengths)}-"
              f"{max(probe_lengths)} aa, then ascending length", flush=True)
    if deadline:
        print(f"deadline : {datetime.fromtimestamp(deadline, timezone.utc):%Y-%m-%d %H:%M}Z "
              f"({(deadline - wall_start) / 3600:.1f} h from now)", flush=True)

    if not work:
        return finalize("nothing_to_do", 0)

    # ----------------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------------
    t0 = time.time()
    try:
        from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
    except Exception:
        record["error"] = traceback.format_exc(limit=3).strip()
        print(record["error"], file=sys.stderr, flush=True)
        print("\nERROR: cannot import ESMFold2Model. transformers>=4.57.6 is "
              "required; rerun setup.sh.", file=sys.stderr, flush=True)
        return finalize("aborted_import", 4)
    record["timings"]["model_import_seconds"] = round(time.time() - t0, 2)

    t0 = time.time()
    try:
        model = (ESMFold2Model.from_pretrained(args.model, dtype=dtype)
                 .eval().to(dtype).to(device))
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    except Exception:
        record["error"] = traceback.format_exc(limit=3).strip()
        print(record["error"], file=sys.stderr, flush=True)
        print(f"\nERROR: could not load {args.model}. If this is a download failure, "
              f"check that HF_HOME has room and rerun setup.sh to prefetch.",
              file=sys.stderr, flush=True)
        return finalize("aborted_model_load", 4)
    load_seconds = round(time.time() - t0, 2)
    record["timings"]["model_load_seconds"] = load_seconds
    try:
        record["model_parameters"] = sum(p.numel() for p in model.parameters())
    except Exception:
        pass
    if device.startswith("cuda"):
        record["timings"]["model_gpu_mib"] = round(
            torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"model    : loaded in {load_seconds:.1f}s on {device} ({args.dtype})", flush=True)
    write_run_record(run_path, record)

    fold_kwargs = {
        "num_loops": args.num_loops,
        "num_sampling_steps": args.num_sampling_steps,
        "num_diffusion_samples": args.num_diffusion_samples,
    }

    on_gpu = device.startswith("cuda")
    gpu_name = (record["gpu"] or {}).get("name", device)

    done = failed = oom = attempted = consecutive_failures = 0
    fold_seconds_total = 0.0
    last_checkpoint = time.time()
    oom_min_length: int | None = None
    probe_reported = False
    total = len(work)

    def counts() -> dict:
        return {"folded": done, "failed": failed, "oom": oom,
                "attempted": attempted, "assigned": total}

    def finish_probe(n: int) -> int | None:
        """Report the probe once it is done, and return an exit code if the run
        should stop there.

        Called from the success path *and* the failure path. The probe's last
        fold is the longest sequence in the queue, which is the single most
        likely one to OOM -- so the boundary has to be recognised on the way out
        of a failure too, or `--probe_only` runs on into the bulk having printed
        nothing.
        """
        nonlocal probe_reported
        if not probe_n or n < probe_n or probe_reported:
            return None
        probe_reported = True
        report_probe(record, work[n:])
        if not args.probe_only:
            return None
        record["timings"]["fold_seconds_total"] = round(fold_seconds_total, 2)
        record["counts"] = counts()
        if done == 0:
            return finalize("aborted_all_failing", 5,
                            abort_reason=f"0 of {attempted} probe folds succeeded")
        return finalize("probe_complete", 0)

    # ----------------------------------------------------------------------
    # Fold
    # ----------------------------------------------------------------------
    with open(log_path, "a") as log:
        log.write(f"# run {run_id} {started_utc.isoformat(timespec='seconds')} "
                  f"host={platform.node()} gpu={gpu_name} model={args.model} "
                  f"load={load_seconds}s {fold_kwargs}\n")
        log.flush()

        for n, (h, seq) in enumerate(work, 1):
            phase = "probe" if n <= probe_n else "bulk"

            if stopping["flag"]:
                record["counts"] = counts()
                return finalize("stopped_signal", 0,
                                stop_reason=stopping["reason"],
                                remaining_at_stop=total - n + 1)

            # The deadline check prices the *next* fold rather than applying a
            # flat margin: in ascending length order the remaining folds are the
            # expensive ones, and a fixed margin would either stop too early or
            # be killed mid-write.
            if deadline:
                predicted = 0.0
                fit = fit_cost_model(record["folds"])
                if fit:
                    predicted = predict_seconds(fit["coefficients"], len(seq))
                elif done:
                    predicted = fold_seconds_total / done
                if time.time() + predicted >= deadline:
                    print(f"\n[deadline] stopping with {total - n + 1} sequences left; "
                          f"the next fold ({len(seq)} aa, ~{predicted / 60:.1f} min) "
                          f"would not finish inside this allocation.", flush=True)
                    record["counts"] = counts()
                    return finalize("stopped_at_deadline", 0,
                                    remaining_at_stop=total - n + 1)

            # Re-check: a second process may have folded this, and a requeued job
            # may be repeating work an earlier attempt finished.
            if is_folded(store_dir, h):
                continue

            if on_gpu:
                # Per-sequence rather than per-run: the peak is what decides
                # whether the long tail fits on a given card, and a run-level
                # maximum would only tell us the longest sequence's number.
                torch.cuda.reset_peak_memory_stats()

            attempted += 1
            t0 = time.time()
            out = pdb = None
            infer_seconds = pdb_seconds = 0.0
            error_kind = None
            error_text = ""
            fatal = False

            for attempt in (1, 2):
                try:
                    with torch.no_grad():
                        out = model.infer_protein(seq, **fold_kwargs)
                    if on_gpu:
                        torch.cuda.synchronize()
                    infer_seconds = time.time() - t0
                    t1 = time.time()
                    pdb = model.output_to_pdb(out)
                    pdb_seconds = time.time() - t1
                    error_kind = None
                    break
                except KeyboardInterrupt:
                    raise
                except BaseException as exc:  # noqa: BLE001 - classified, then recorded
                    error_kind, fatal = classify_error(exc, torch)
                    error_text = traceback.format_exc(limit=2).strip()
                    out = None
                    # One retry for OOM only, after releasing the cache. Anything
                    # else is deterministic in this context, and retrying it just
                    # spends the time twice.
                    if error_kind == "oom" and attempt == 1 and not fatal:
                        if on_gpu:
                            torch.cuda.empty_cache()
                        print(f"[{n}/{total}] OOM on {h[:12]} len={len(seq)}; "
                              f"retrying once after empty_cache()", flush=True)
                        t0 = time.time()
                        continue
                    break

            if error_kind:
                dt = time.time() - t0
                failed += 1
                consecutive_failures += 1
                if error_kind == "oom":
                    oom += 1
                    oom_min_length = (len(seq) if oom_min_length is None
                                      else min(oom_min_length, len(seq)))
                    if on_gpu:
                        torch.cuda.empty_cache()
                last_line = error_text.splitlines()[-1][:300] if error_text else ""
                log.write(f"{error_kind.upper()}\t{h}\t{len(seq)}\t{last_line}\n")
                log.flush()
                record["folds"].append({
                    "hash": h, "length": len(seq), "status": "failed",
                    "phase": phase, "error_kind": error_kind,
                    "seconds": round(dt, 2),
                    "peak_gpu_mib": (round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                                     if on_gpu else None),
                    "error": last_line,
                })
                record["counts"] = counts()
                print(f"[{n}/{total}] {error_kind.upper()} {h[:12]} len={len(seq)}: "
                      f"{last_line}", flush=True)
                write_run_record(run_path, record)

                if fatal:
                    print("\nABORT: the CUDA context is not reusable after this error, so "
                          "every later fold in this process would fail the same way. The "
                          "next job in the chain restarts with a fresh context and resumes "
                          "from the store.", file=sys.stderr, flush=True)
                    return finalize("aborted_cuda_fault", 4, abort_reason=last_line)

                # The guard the previous version lacked: judged on attempts, so a
                # run in which everything fails stops here rather than reporting
                # "complete" over an empty store.
                if done == 0 and attempted >= args.guard_after:
                    print(f"\nABORT: {attempted} sequences attempted, none folded. That is "
                          f"a configuration or environment failure, not a hard queue. "
                          f"Last error:\n  {last_line}", file=sys.stderr, flush=True)
                    return finalize("aborted_all_failing", 5,
                                    abort_reason=f"0 of {attempted} folds succeeded")

                if (args.max_consecutive_failures
                        and consecutive_failures >= args.max_consecutive_failures):
                    # In ascending length order a run of OOMs is a length
                    # ceiling: the sequences above it will not fold on this card
                    # either, so continuing spends the allocation on failures.
                    print(f"\nABORT: {consecutive_failures} consecutive failures. "
                          f"Last error:\n  {last_line}", file=sys.stderr, flush=True)
                    return finalize("aborted_consecutive_failures", 5,
                                    abort_reason=(f"{consecutive_failures} consecutive "
                                                  f"failures, last kind {error_kind}"),
                                    oom_min_length=oom_min_length)

                stop = finish_probe(n)
                if stop is not None:
                    return stop
                continue

            consecutive_failures = 0
            dt = infer_seconds + pdb_seconds
            fold_seconds_total += dt
            peak_gpu_mib = (round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                            if on_gpu else None)

            # plddt is [samples, L]; keep the best sample's mean as the headline
            # number so a confidence filter downstream has one value per sequence.
            per_sample = out["plddt"].mean(dim=-1)
            best = int(per_sample.argmax())
            confidence = {
                "hash": h,
                "hash_scheme": HASH_SCHEME,
                "length": len(seq),
                "model": args.model,
                "plddt_mean": float(per_sample[best]),
                "plddt_per_residue": [round(float(v), 4) for v in out["plddt"][best]],
                "ptm": float(out["ptm"][best]) if "ptm" in out else None,
                "best_sample": best,
                "num_samples": int(per_sample.shape[0]),
                "seconds": round(dt, 2),
                "infer_seconds": round(infer_seconds, 2),
                "pdb_seconds": round(pdb_seconds, 2),
                "peak_gpu_mib": peak_gpu_mib,
                "settings": fold_kwargs,
                # Provenance handle. The hardware, software versions and
                # allocation live once in <store_dir>/runs/<run_id>.json rather
                # than being copied into 9,055 confidence files.
                "run_id": run_id,
                "device": device,
                "gpu": gpu_name if on_gpu else None,
                "folded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }

            target = store_path(store_dir, h)
            target.mkdir(parents=True, exist_ok=True)
            tmp_pdb = structure_file(store_dir, h).with_suffix(".pdb.tmp")
            tmp_json = confidence_file(store_dir, h).with_suffix(".json.tmp")
            tmp_pdb.write_text(pdb)
            tmp_json.write_text(json.dumps(confidence, indent=2))
            # Structure first, confidence last: is_folded() requires both, so the
            # rename of the confidence file is what publishes the entry.
            tmp_pdb.replace(structure_file(store_dir, h))
            tmp_json.replace(confidence_file(store_dir, h))

            done += 1
            record["counts"] = counts()
            record["folds"].append({
                "hash": h,
                "length": len(seq),
                "status": "ok",
                "phase": phase,
                "seconds": round(dt, 2),
                "infer_seconds": round(infer_seconds, 2),
                "pdb_seconds": round(pdb_seconds, 2),
                "peak_gpu_mib": peak_gpu_mib,
                "plddt_mean": round(confidence["plddt_mean"], 4),
            })
            log.write(f"OK\t{h}\t{len(seq)}\t{dt:.1f}\t{confidence['plddt_mean']:.4f}\t"
                      f"{peak_gpu_mib if peak_gpu_mib is not None else ''}\n")
            log.flush()

            # Quality guard. A wrong dtype or a settings mistake does not crash --
            # it produces confident-looking garbage at pLDDT ~0.2 instead of ~0.8.
            # Judged on the median so a single hard target cannot trip it. The
            # structures already written stay: they are correctly recorded as what
            # they are, and whether they are good enough to keep is a decision for
            # the operator, not for here.
            if args.min_plddt_guard and done == args.guard_after:
                seen = sorted(f["plddt_mean"] for f in record["folds"]
                              if f["status"] == "ok")
                median_plddt = seen[len(seen) // 2]
                if median_plddt < args.min_plddt_guard:
                    print(f"\nABORT: median pLDDT {median_plddt:.3f} over the first {done} "
                          f"folds is below --min_plddt_guard {args.min_plddt_guard}. "
                          f"Expected ~0.8 at the model card settings. Check --dtype and "
                          f"the loops/steps/samples values; the {done} structures written "
                          f"so far are in {store_dir} and should be deleted if this was a "
                          f"misconfiguration.", file=sys.stderr, flush=True)
                    return finalize(
                        "aborted_low_plddt", 3,
                        abort_reason=(f"median pLDDT {median_plddt:.3f} over the first "
                                      f"{done} folds is below {args.min_plddt_guard}"))

            now = time.time()
            projection = project_finish(record["folds"], work[n:], now)
            if projection:
                record["projection"] = projection
            eta_note = ""
            if projection:
                hours = projection["eta_seconds"] / 3600.0
                eta_note = (f" | {projection['remaining_sequences']} left, "
                            f"~{hours:.1f}h, done ~{projection['eta_utc'][:16]}Z")
            print(f"[{n}/{total}] {phase} {h[:12]} len={len(seq)} {dt:.1f}s "
                  f"pLDDT={confidence['plddt_mean']:.3f}{eta_note}", flush=True)

            # Checkpoint on folds *or* elapsed time, whichever comes first. The
            # fold count alone is the wrong trigger: this record is what the ETA
            # tool reads from another session while the run is live, and a long
            # sequence would leave it stale for the better part of an hour.
            if done % 25 == 0 or now - last_checkpoint >= CHECKPOINT_SECONDS:
                record["timings"]["fold_seconds_total"] = round(fold_seconds_total, 2)
                record["timings"]["wall_seconds_so_far"] = round(now - wall_start, 2)
                write_run_record(run_path, record)
                last_checkpoint = now

            # End of the probe is the moment the estimate becomes worth acting
            # on: the cost curve is anchored across the full length range and the
            # whole queue can be priced.
            stop = finish_probe(n)
            if stop is not None:
                return stop

    # ----------------------------------------------------------------------
    # Teardown
    # ----------------------------------------------------------------------
    t0 = time.time()
    if on_gpu:
        record["timings"]["peak_gpu_mib_run"] = round(
            torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    del model
    if on_gpu:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    record["timings"]["model_unload_seconds"] = round(time.time() - t0, 2)

    lengths = [f["length"] for f in record["folds"] if f["status"] == "ok"]
    times = [f["seconds"] for f in record["folds"] if f["status"] == "ok"]
    record["counts"] = counts()
    record["timings"]["fold_seconds_total"] = round(fold_seconds_total, 2)
    if times:
        mean_seconds = sum(times) / len(times)
        record["throughput"] = {
            "residues_folded": sum(lengths),
            "seconds_per_sequence_mean": round(mean_seconds, 2),
            "seconds_per_sequence_median": round(sorted(times)[len(times) // 2], 2),
            "seconds_per_residue": (round(sum(times) / sum(lengths), 4)
                                    if sum(lengths) else None),
            # Device-neutral on purpose: the same field is filled by a CPU run,
            # and calling it GPU-hours there would be a quietly wrong unit.
            "sequences_per_device_hour": (round(3600.0 / mean_seconds, 1)
                                          if mean_seconds > 0 else None),
        }
    if oom_min_length is not None:
        record["oom_min_length"] = oom_min_length

    if done == 0:
        return finalize("aborted_all_failing", 5,
                        abort_reason=f"0 of {attempted} folds succeeded")
    return finalize("complete" if not failed else "complete_with_failures", 0)


def report_probe(record: dict, remaining: list[tuple[str, str]]) -> None:
    """Price the whole queue from the probe, in plain terms, on stdout.

    This is the number the probe exists to produce: it decides whether the long
    allocation is worth requesting and how many links the job chain needs.
    """
    ok = [f for f in record["folds"] if f["status"] == "ok"]
    bad = [f for f in record["folds"] if f["status"] == "failed"]
    print("\n" + "=" * 68)
    print(f"PROBE COMPLETE -- {len(ok)} folded, {len(bad)} failed")
    print("=" * 68)
    if ok:
        print(f"{'length':>8} {'seconds':>9} {'pLDDT':>7} {'peak MiB':>10}")
        for f in sorted(ok, key=lambda x: x["length"]):
            print(f"{f['length']:>8} {f['seconds']:>9.1f} {f['plddt_mean']:>7.3f} "
                  f"{f.get('peak_gpu_mib') or 0:>10.0f}")
        plddts = sorted(f["plddt_mean"] for f in ok)
        print(f"\nmedian pLDDT : {plddts[len(plddts) // 2]:.3f} "
              f"(expected ~0.8 at 3 loops / 50 steps)")
        peaks = [f.get("peak_gpu_mib") or 0 for f in ok]
        print(f"peak VRAM    : {max(peaks):,.0f} MiB, on the longest probe fold")
    for f in bad:
        print(f"  FAILED {f['length']:>6} aa  {f.get('error_kind')}: "
              f"{(f.get('error') or '')[:80]}")

    proj = record.get("projection")
    if proj:
        hours = proj["eta_seconds"] / 3600.0
        fit = proj.get("model")
        detail = ""
        if fit and fit.get("mean_abs_error_fraction") is not None:
            detail = f" (mean abs error {fit['mean_abs_error_fraction']:.1%})"
        print(f"\nprojection basis : {proj['basis']}{detail}")
        print(f"remaining        : {proj['remaining_sequences']:,} sequences, "
              f"{proj['remaining_residues']:,} residues")
        print(f"projected        : {hours:.1f} h on this card")
        finish = datetime.now(timezone.utc) + timedelta(seconds=proj["eta_seconds"])
        print(f"finish if serial : {finish:%Y-%m-%d %H:%M}Z "
              f"({finish.astimezone():%a %H:%M %Z})")
        links = max(1, -(-int(hours * 100) // int(47 * 100)))
        print(f"\nchain links needed at 48 h each : {links}")
        print(f"    FOLD_LINKS={links} bash run.sh")
    else:
        print("\nNo projection: too few successful folds to fit a cost curve.")
    print("=" * 68 + "\n", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        # Last resort. Anything reaching here escaped the per-sequence handler,
        # so the record on disk still says "running" -- which fold_eta.py would
        # otherwise report as a live run forever.
        traceback.print_exc()
        print("\nERROR: unhandled exception; see the traceback above.",
              file=sys.stderr, flush=True)
        raise SystemExit(6)
