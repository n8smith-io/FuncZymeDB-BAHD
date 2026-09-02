#!/usr/bin/env python3
"""
Tests for the fold run's ordering, cost projection, and failure reporting.

These exist because of a specific incident. A 32-shard array folded nothing at
all for hours while the monitoring tool reported "19 finished": the quality
guard counted only *successful* folds and so never fired when every fold failed,
and `fold_eta.py` bucketed `complete_with_failures` as complete and printed no
failure count anywhere. Both halves of that are pinned here:

- the projection has to stay honest across the length range, because a rate
  fitted only to the 392-460 aa bulk understates the 3,703 aa outlier badly;
- the reporting has to be *incapable* of looking healthy over an empty store.

Run:
python -m pytest code/tests/test_fold_scheduling.py -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from fold_esmfold2 import (  # noqa: E402
    build_work_list,
    choose_probe,
    classify_error,
    fit_cost_model,
    predict_seconds,
    project_finish,
)

ETA_SCRIPT = STRUCTURE_DIR / "fold_eta.py"


def fold(length: int, seconds: float, status: str = "ok", **extra) -> dict:
    record = {"length": length, "seconds": seconds, "status": status,
              "plddt_mean": 0.82}
    record.update(extra)
    return record


def seqs(*lengths: int) -> list[tuple[str, str]]:
    return [(f"{i:064x}", "A" * n) for i, n in enumerate(lengths)]


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------

def test_probe_always_includes_the_longest_sequence():
    """The longest fold is the one least predictable from the others, and the
    one whose VRAM footprint decides whether the tail is foldable at all."""
    pending = seqs(*range(100, 1100, 10))
    picked = choose_probe(pending, 12)
    assert picked[-1] == len(pending) - 1
    assert picked[0] < len(pending) // 4


def test_probe_spans_the_range_rather_than_clustering():
    pending = seqs(*sorted([120] * 50 + [440] * 800 + [900] * 20 + [3703]))
    picked = choose_probe(pending, 12)
    lengths = sorted(len(pending[i][1]) for i in picked)
    assert lengths[0] <= 440
    assert lengths[-1] == 3703
    assert len(set(lengths)) >= 3, "probe collapsed onto one length"


def test_probe_respects_the_requested_count():
    pending = seqs(*range(100, 2000, 7))
    for count in (4, 8, 12, 14):
        assert len(choose_probe(pending, count)) == count


def test_probe_of_zero_is_empty_and_probe_larger_than_queue_is_everything():
    pending = seqs(100, 200, 300)
    assert choose_probe(pending, 0) == []
    assert choose_probe(pending, 99) == [0, 1, 2]


def test_work_list_puts_probe_first_then_ascending_length():
    pending = sorted(seqs(100, 200, 300, 400, 500, 600), key=lambda x: len(x[1]))
    work, probe_n = build_work_list(pending, probe_count=2, probe_only=False)
    assert probe_n == 2
    assert len(work) == len(pending), "a sequence was dropped or duplicated"
    assert {h for h, _ in work} == {h for h, _ in pending}
    bulk = [len(s) for _, s in work[probe_n:]]
    assert bulk == sorted(bulk), "bulk phase is not ascending by length"


def test_probe_only_folds_nothing_but_the_probe():
    pending = sorted(seqs(*range(100, 900, 10)), key=lambda x: len(x[1]))
    work, probe_n = build_work_list(pending, probe_count=6, probe_only=True)
    assert len(work) == probe_n == 6


def test_long_tail_lands_at_the_end_of_the_bulk():
    """The 46 sequences over 1,000 aa carry the OOM risk. A run that dies late
    should already hold everything below them."""
    pending = sorted(seqs(*([440] * 200 + [1200, 1500, 3703])), key=lambda x: len(x[1]))
    work, probe_n = build_work_list(pending, probe_count=0, probe_only=False)
    assert [len(s) for _, s in work[-3:]] == [1200, 1500, 3703]


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

def test_quadratic_cost_is_recovered_from_clean_observations():
    truth = [2.0, 10.0, 6.0]          # seconds = 2 + 10x + 6x^2, x = L/1000
    folds = [fold(n, predict_seconds(truth, n)) for n in
             (120, 250, 400, 450, 700, 1100, 1800, 3703)]
    model = fit_cost_model(folds)
    assert model is not None
    for n in (300, 900, 2500):
        assert predict_seconds(model["coefficients"], n) == pytest.approx(
            predict_seconds(truth, n), rel=1e-3)


def test_fit_is_refused_when_the_lengths_do_not_span_a_range():
    """Everything at 440 aa cannot determine a curvature term. Refusing is the
    point: the caller falls back to a linear rate instead of extrapolating a
    fitted quadratic out to 3,703 aa on no evidence."""
    folds = [fold(n, 20.0 + 0.01 * n) for n in (440, 441, 442, 445, 448, 450, 455)]
    assert fit_cost_model(folds) is None


def test_fit_is_refused_below_the_minimum_fold_count():
    folds = [fold(n, 0.02 * n) for n in (120, 900, 3703)]
    assert fit_cost_model(folds) is None


def test_failed_folds_do_not_enter_the_cost_model():
    good = [fold(n, predict_seconds([2.0, 10.0, 6.0], n)) for n in
            (120, 400, 450, 700, 1100, 3703)]
    poisoned = good + [fold(3703, 0.5, status="failed", error_kind="oom")]
    assert fit_cost_model(poisoned) == fit_cost_model(good)


def test_linear_rate_understates_the_tail_and_the_quadratic_fit_does_not():
    """The reason the probe exists. A rate measured only on the bulk prices the
    3,703 aa outlier as if it were eight 440 aa folds; it is far more."""
    truth = [2.0, 10.0, 6.0]
    bulk_only = [fold(n, predict_seconds(truth, n)) for n in
                 (400, 420, 440, 450, 460, 470, 480)]
    spanning = [fold(n, predict_seconds(truth, n)) for n in
                (120, 400, 450, 700, 1100, 1800, 3703)]
    remaining = seqs(3703)

    naive = project_finish(bulk_only, remaining, now=0.0)
    informed = project_finish(spanning, remaining, now=0.0)
    actual = predict_seconds(truth, 3703)

    assert naive["basis"] == "linear_per_residue"
    assert informed["basis"] == "quadratic_fit"
    # ~1.9x optimistic on these coefficients. The bound is loose because the
    # claim under test is the direction and the order of magnitude of the error,
    # not the particular curve the fixture happens to use.
    assert naive["eta_seconds"] < 0.6 * actual, "linear rate was not the optimistic one"
    assert informed["eta_seconds"] == pytest.approx(actual, rel=0.05)


def test_projection_prices_the_exact_remaining_sequences():
    truth = [2.0, 10.0, 6.0]
    folds = [fold(n, predict_seconds(truth, n)) for n in
             (120, 400, 450, 700, 1100, 1800, 3703)]
    remaining = seqs(400, 400, 1000)
    proj = project_finish(folds, remaining, now=0.0)
    expected = sum(predict_seconds(truth, n) for n in (400, 400, 1000))
    assert proj["eta_seconds"] == pytest.approx(expected, rel=0.05)
    assert proj["remaining_sequences"] == 3
    assert proj["remaining_residues"] == 1800


def test_no_projection_before_any_fold_succeeds():
    assert project_finish([], seqs(440), now=0.0) is None
    assert project_finish([fold(440, 20.0, status="failed")], seqs(440), now=0.0) is None


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

class _FakeCuda:
    class OutOfMemoryError(RuntimeError):
        pass


class _FakeTorch:
    cuda = _FakeCuda
    OutOfMemoryError = _FakeCuda.OutOfMemoryError


def test_oom_is_recoverable_and_a_cuda_fault_is_not():
    oom = _FakeTorch.OutOfMemoryError("CUDA out of memory. Tried to allocate 40 GiB")
    assert classify_error(oom, _FakeTorch) == ("oom", False)

    fault = RuntimeError("CUDA error: device-side assert triggered")
    assert classify_error(fault, _FakeTorch) == ("cuda_fault", True)


def test_an_oom_message_without_the_typed_exception_is_still_an_oom():
    assert classify_error(RuntimeError("... out of memory ..."), _FakeTorch) == ("oom", False)


def test_an_ordinary_exception_is_neither():
    assert classify_error(ValueError("bad residue X"), _FakeTorch) == ("error", False)


def test_a_fault_disguised_as_an_allocation_message_is_still_fatal():
    """An illegal access often surfaces on the next allocation. Treating it as a
    recoverable OOM would spend the rest of the allocation on a dead context."""
    exc = RuntimeError("CUDA error: an illegal memory access was encountered "
                       "while trying to allocate memory")
    assert classify_error(exc, _FakeTorch) == ("cuda_fault", True)


def test_cusolver_internal_error_is_a_fatal_cuda_resource_failure():
    """cuSolver can fail to create its handle when a large fold leaves too
    little GPU workspace.  A fresh process or a different memory strategy is
    required; treating this as an ordinary sequence error would keep using a
    CUDA context whose library initialization already failed."""
    exc = RuntimeError(
        "cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling "
        "cusolverDnCreate(handle)"
    )
    assert classify_error(exc, _FakeTorch) == ("cuda_fault", True)


# ---------------------------------------------------------------------------
# Reporting: the incident this rewrite exists for
# ---------------------------------------------------------------------------

def write_store(tmp_path: Path, runs: list[dict], folded: int = 0) -> Path:
    store = tmp_path / "folded_esmfold2"
    (store / "runs").mkdir(parents=True)
    for i, run in enumerate(runs):
        (store / "runs" / f"job{i}.json").write_text(json.dumps(run))
    for i in range(folded):
        entry = store / f"{i:02x}" / (f"{i:064x}")
        entry.mkdir(parents=True)
        (entry / "structure.pdb").write_text("ATOM\n")
        (entry / "confidence.json").write_text("{}")
    return store


def run_eta(store: Path, queue_size: int = 9055) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ETA_SCRIPT), "--store_dir", str(store),
         "--queue_size", str(queue_size)],
        capture_output=True, text=True, timeout=60,
    )


def test_eta_cannot_report_a_failing_run_as_finished(tmp_path):
    """The exact shape of the incident: every fold failed, the run recorded
    `complete_with_failures`, and the old tool printed "finished"."""
    runs = [{
        "run_id": "j1", "status": "complete_with_failures",
        "counts": {"folded": 0, "failed": 283, "oom": 0, "attempted": 283,
                   "assigned": 283},
        "folds": [{"length": 440, "status": "failed", "error_kind": "error",
                   "error": "RuntimeError: expected m1 and m2 to have the same dtype"}] * 283,
    }]
    result = run_eta(write_store(tmp_path, runs, folded=0))
    out = result.stdout

    assert "NOTHING HAS BEEN FOLDED" in out
    assert "283 FOLD(S) FAILED" in out
    assert "expected m1 and m2 to have the same dtype" in out
    assert "0 / 9,055 folded" in out
    assert result.returncode != 0, "a wholly failed run must not exit 0"


def test_eta_flags_a_dead_run_that_never_wrote_a_projection(tmp_path):
    """A job killed during model load leaves status 'running' with no
    projection. The old tool showed that as "warming up" indefinitely, because
    it checked for a projection before it checked the record's age."""
    runs = [{"run_id": "j1", "status": "running",
             "counts": {"folded": 0, "failed": 0, "oom": 0, "attempted": 0,
                        "assigned": 9055},
             "folds": []}]
    store = write_store(tmp_path, runs, folded=0)
    import os
    stale = __import__("time").time() - 4 * 3600
    os.utime(store / "runs" / "job0.json", (stale, stale))

    result = run_eta(store)
    assert "not updated in over" in result.stdout
    assert "warming up" not in result.stdout
    assert result.returncode != 0


def test_eta_reports_an_unknown_status_as_a_problem(tmp_path):
    """A status the tool does not recognise is a problem by default. Assuming
    otherwise is how `complete_with_failures` passed for success."""
    runs = [{"run_id": "j1", "status": "some_new_state_nobody_added_here",
             "counts": {"folded": 5, "failed": 0, "oom": 0, "attempted": 5,
                        "assigned": 100},
             "folds": []}]
    result = run_eta(write_store(tmp_path, runs, folded=5))
    assert "UNKNOWN STATUS" in result.stdout
    assert result.returncode != 0


def test_eta_does_not_contradict_the_queue_listing(tmp_path, monkeypatch):
    """A job Slurm calls RUNNING that has not written a record yet is starting
    up, not absent. Printing "no live run" directly under a queue listing that
    shows it RUNNING is the same class of mistake as the old tool's."""
    import fold_eta

    rows = ["    43012474 probe-esmfold2-fast   RUNNING        1:16     1:58:44 w004"]
    assert fold_eta.scheduler_running(rows) == ["43012474"]
    # Only ours, and only when actually running.
    assert fold_eta.scheduler_running(
        ["    43012475 probe-esmfold2   PENDING  0:00  2:00:00 (Dependency)"]) == []
    assert fold_eta.scheduler_running(
        ["    99999999 someone-else-job RUNNING  1:00  1:00:00 w001"]) == []
    assert fold_eta.scheduler_running(None) == []


def test_eta_is_quiet_and_exits_zero_on_a_clean_finish(tmp_path):
    runs = [{"run_id": "j1", "status": "complete",
             "counts": {"folded": 9055, "failed": 0, "oom": 0, "attempted": 9055,
                        "assigned": 9055},
             "folds": []}]
    result = run_eta(write_store(tmp_path, runs, folded=9055))
    assert "9,055 / 9,055 folded (100.0%)" in result.stdout
    assert "FAILED" not in result.stdout
    assert result.returncode == 0


def test_eta_counts_structures_from_the_store_not_from_the_record(tmp_path):
    """A run record claiming a number the store does not have is the record's
    problem. The store is the only thing that ships home."""
    runs = [{"run_id": "j1", "status": "complete",
             "counts": {"folded": 9055, "failed": 0, "oom": 0, "attempted": 9055,
                        "assigned": 9055},
             "folds": []}]
    result = run_eta(write_store(tmp_path, runs, folded=3))
    assert "3 / 9,055 folded" in result.stdout
