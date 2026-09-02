#!/usr/bin/env python3
"""
End-to-end tests of the fold loop, against a stubbed model.

The pure ordering and projection functions are covered in
`test_fold_scheduling.py`. What is tested here is the loop that actually spends
the allocation: what it writes, when it stops, and -- the part that failed in
production -- whether it can run to a successful-looking end while folding
nothing.

`torch` and `transformers` are replaced with stubs, so this runs in `fz` without
the `esmfold2` env and without a GPU. The stub folds on the CPU path, which is
the same code with the CUDA bookkeeping switched off.

Run:
python -m pytest code/tests/test_fold_loop.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from seq_hash import sequence_hash, write_fasta  # noqa: E402


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class FakeRow(list):
    pass


class FakeMatrix:
    """Stands in for a [samples, L] plddt tensor."""

    def __init__(self, rows):
        self.rows = [FakeRow(r) for r in rows]

    def mean(self, dim=-1):
        return FakeVector([sum(r) / len(r) for r in self.rows])

    def __getitem__(self, i):
        return self.rows[i]


class FakeVector:
    def __init__(self, values):
        self.values = values
        self.shape = (len(values),)

    def argmax(self):
        return max(range(len(self.values)), key=self.values.__getitem__)

    def __getitem__(self, i):
        return self.values[i]


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeCuda:
    class OutOfMemoryError(RuntimeError):
        pass

    @staticmethod
    def is_available():
        return False


class FakeTorch:
    __version__ = "2.13.0+stub"
    float32 = "float32"
    bfloat16 = "bfloat16"
    cuda = FakeCuda
    OutOfMemoryError = FakeCuda.OutOfMemoryError

    @staticmethod
    def set_num_threads(_n):
        pass

    @staticmethod
    def no_grad():
        return _NoGrad()


class FakeParameter:
    def numel(self):
        return 6_530_000_000


class FakeModel:
    """Folds instantly. `behaviour` maps sequence length to what should happen:
    a float pLDDT, or an exception instance to raise."""

    def __init__(self, behaviour, default_plddt=0.82, seconds_per_fold=0.0):
        self.behaviour = behaviour
        self.default_plddt = default_plddt
        self.seconds_per_fold = seconds_per_fold
        self.seen: list[int] = []

    # from_pretrained(...).eval().to(dtype).to(device)
    def eval(self):
        return self

    def to(self, _x):
        return self

    def parameters(self):
        return [FakeParameter()]

    def infer_protein(self, seq, **_kwargs):
        self.seen.append(len(seq))
        if self.seconds_per_fold:
            import time
            time.sleep(self.seconds_per_fold)
        outcome = self.behaviour.get(len(seq), self.default_plddt)
        if isinstance(outcome, BaseException):
            raise outcome
        return {"plddt": FakeMatrix([[outcome] * len(seq)]), "ptm": FakeVector([0.7])}

    @staticmethod
    def output_to_pdb(_out):
        return "ATOM      1  N   MET A   1       0.000   0.000   0.000\n"


def install_stubs(monkeypatch, model: FakeModel) -> None:
    import types

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)

    holder = types.ModuleType("transformers.models.esmfold2.modeling_esmfold2")

    class ESMFold2Model:
        @staticmethod
        def from_pretrained(_name, dtype=None):
            return model

    holder.ESMFold2Model = ESMFold2Model
    for name in ("transformers", "transformers.models", "transformers.models.esmfold2",
                 "transformers.models.esmfold2.modeling_esmfold2"):
        module = holder if name.endswith("modeling_esmfold2") else types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["transformers"].__version__ = "4.57.6"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


def make_queue(tmp_path: Path, lengths: list[int]) -> Path:
    """A FASTA whose headers are the hashes, as build_fold_manifest.py writes.

    The index is encoded into the head of each sequence in base 20. Sequences
    that merely differ in their last residue would collide once the queue is
    longer than the alphabet, and the store is content-addressed: identical
    sequences are one entry, so the loop would silently fold far fewer than the
    test asked for.
    """
    records = []
    for i, n in enumerate(lengths):
        assert n >= 8, "the index prefix needs room"
        body = (RESIDUES * (n // len(RESIDUES) + 1))[:n]
        prefix, k = "", i
        for _ in range(8):
            prefix += RESIDUES[k % 20]
            k //= 20
        seq = prefix + body[8:]
        records.append((sequence_hash(seq), seq))
    path = tmp_path / "queue.fa"
    write_fasta(path, records)
    assert len({h for h, _ in records}) == len(lengths), "queue has duplicate sequences"
    return path


def run_fold(monkeypatch, tmp_path, lengths, model, extra_args=()):
    import importlib
    import fold_esmfold2

    install_stubs(monkeypatch, model)
    importlib.reload(fold_esmfold2)

    queue = make_queue(tmp_path, lengths)
    store = tmp_path / "folded_esmfold2"
    argv = ["fold_esmfold2.py", "--fasta", str(queue), "--store_dir", str(store),
            "--device", "cpu", "--dtype", "float32", *extra_args]
    monkeypatch.setattr(sys, "argv", argv)
    code = fold_esmfold2.main()

    records = sorted((store / "runs").glob("*.json"))
    record = json.loads(records[-1].read_text()) if records else {}
    folded = sorted(p for p in store.glob("*/*/confidence.json"))
    return code, record, folded, store


# ---------------------------------------------------------------------------
# The incident: a run that folds nothing must not end well
# ---------------------------------------------------------------------------

def test_a_run_where_every_fold_fails_aborts_instead_of_completing(monkeypatch, tmp_path):
    """The production failure. Every fold threw; the old code ran the whole
    shard and recorded `complete_with_failures` over an empty store."""
    boom = RuntimeError("expected m1 and m2 to have the same dtype")
    model = FakeModel(behaviour={}, default_plddt=0.82)
    model.behaviour = {n: boom for n in range(50, 600)}

    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [200] * 60, model, ["--probe", "0"])

    assert record["status"] == "aborted_all_failing"
    assert code == 5
    assert folded == []
    assert record["counts"]["attempted"] == 10, "guard should fire at --guard_after"
    assert len(model.seen) == 10, "it kept folding after it was hopeless"
    assert "same dtype" in record["folds"][0]["error"]


def test_a_cuda_fault_stops_the_run_at_once(monkeypatch, tmp_path):
    """A poisoned context fails every later fold, so continuing spends the
    allocation on guaranteed failures."""
    model = FakeModel(behaviour={})
    model.behaviour = {300: RuntimeError("CUDA error: device-side assert triggered")}

    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [200, 250, 300, 350, 400], model, ["--probe", "0"])

    assert record["status"] == "aborted_cuda_fault"
    assert code == 4
    assert len(folded) == 2, "it should keep what it folded before the fault"
    assert model.seen == [200, 250, 300], "it kept going after the context died"


def test_garbage_output_aborts_on_the_quality_guard(monkeypatch, tmp_path):
    model = FakeModel(behaviour={}, default_plddt=0.21)
    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [200] * 40, model, ["--probe", "0"])

    assert record["status"] == "aborted_low_plddt"
    assert code == 3
    assert len(folded) == 10, "the structures already written are kept and recorded"
    assert "0.21" in record["abort_reason"]


def test_a_healthy_run_completes_and_records_throughput(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    code, record, folded, store = run_fold(
        monkeypatch, tmp_path, [150, 200, 250, 300], model, ["--probe", "0"])

    assert record["status"] == "complete"
    assert code == 0
    assert len(folded) == 4
    assert record["counts"] == {"folded": 4, "failed": 0, "oom": 0,
                                "attempted": 4, "assigned": 4}
    assert record["throughput"]["residues_folded"] == 900
    assert "projection" not in record, "a finished run must not leave an ETA behind"


# ---------------------------------------------------------------------------
# Ordering and resumption
# ---------------------------------------------------------------------------

def test_the_probe_runs_first_and_spans_the_range_then_bulk_ascends(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    lengths = [100 + 3 * i for i in range(200)] + [2400]
    _, record, _, _ = run_fold(monkeypatch, tmp_path, lengths, model, ["--probe", "6"])

    probe_seen = model.seen[:6]
    bulk_seen = model.seen[6:]
    assert max(probe_seen) == 2400, "the longest sequence is not in the probe"
    assert min(probe_seen) < 400
    assert bulk_seen == sorted(bulk_seen), "bulk did not ascend by length"
    assert record["queue"]["probe_folds"] == 6
    assert [f["phase"] for f in record["folds"][:6]] == ["probe"] * 6
    assert record["folds"][6]["phase"] == "bulk"


def test_probe_only_stops_even_when_the_last_probe_fold_fails(monkeypatch, tmp_path):
    """The probe's last fold is the longest sequence in the queue, which is the
    one most likely to OOM. If the boundary is only recognised on the success
    path, --probe_only runs on into the bulk having reported nothing."""
    model = FakeModel(behaviour={})
    lengths = [100 + 5 * i for i in range(80)] + [2400]
    model.behaviour = {2400: FakeCuda.OutOfMemoryError("CUDA out of memory")}

    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, lengths, model, ["--probe", "8", "--probe_only"])

    assert record["status"] == "probe_complete"
    assert code == 0
    assert len(model.seen) == 9, "OOM retry aside, it folded past the probe"
    assert model.seen[-1] == 2400
    assert len(folded) == 7
    assert record["counts"]["oom"] == 1


def test_probe_only_with_every_probe_fold_failing_is_an_abort(monkeypatch, tmp_path):
    """`probe_complete` over an empty store would be the old bug in miniature."""
    model = FakeModel(behaviour={})
    model.behaviour = {n: RuntimeError("boom") for n in range(50, 3000)}

    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [100 + 5 * i for i in range(80)], model,
        ["--probe", "6", "--probe_only"])

    assert record["status"] == "aborted_all_failing"
    assert code == 5
    assert folded == []


def test_probe_only_stops_after_the_probe(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    _, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [100 + 5 * i for i in range(80)], model,
        ["--probe", "8", "--probe_only"])

    assert record["status"] == "probe_complete"
    assert len(folded) == 8
    assert len(model.seen) == 8


def test_a_resumed_run_skips_what_is_already_in_the_store(monkeypatch, tmp_path):
    lengths = [150, 200, 250, 300]
    first = FakeModel(behaviour={})
    run_fold(monkeypatch, tmp_path, lengths, first, ["--probe", "0", "--limit", "2"])
    assert len(first.seen) == 2

    second = FakeModel(behaviour={})
    _, record, folded, _ = run_fold(monkeypatch, tmp_path, lengths, second, ["--probe", "0"])

    assert len(second.seen) == 2, "it refolded work already in the store"
    assert len(folded) == 4
    assert record["queue"]["pending_total"] == 2


def test_a_run_with_nothing_left_exits_without_loading_the_model(monkeypatch, tmp_path):
    lengths = [150, 200]
    first = FakeModel(behaviour={})
    run_fold(monkeypatch, tmp_path, lengths, first, ["--probe", "0"])

    second = FakeModel(behaviour={})
    code, record, _, _ = run_fold(monkeypatch, tmp_path, lengths, second, ["--probe", "0"])

    assert record["status"] == "nothing_to_do"
    assert code == 0
    assert second.seen == [], "it loaded the model to do nothing"
    assert "model_load_seconds" not in record["timings"]


# ---------------------------------------------------------------------------
# Failure accounting that does not stop the run
# ---------------------------------------------------------------------------

def test_an_oom_is_retried_once_then_skipped_and_counted(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    model.behaviour = {400: FakeCuda.OutOfMemoryError("CUDA out of memory")}

    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [200, 250, 300, 400, 450], model, ["--probe", "0"])

    assert model.seen.count(400) == 2, "OOM was not retried exactly once"
    assert record["status"] == "complete_with_failures"
    assert record["counts"] == {"folded": 4, "failed": 1, "oom": 1,
                                "attempted": 5, "assigned": 5}
    assert record["oom_min_length"] == 400
    assert len(folded) == 4
    # A failure at one length must not stop the ones above it from being tried:
    # the operator decides whether the tail goes to a bigger card.
    assert 450 in model.seen


def test_consecutive_failures_stop_a_run_that_has_hit_a_length_ceiling(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    model.behaviour = {n: FakeCuda.OutOfMemoryError("CUDA out of memory")
                       for n in range(500, 900)}

    _, record, folded, _ = run_fold(
        monkeypatch, tmp_path,
        [200] * 15 + list(range(500, 900, 10)), model,
        ["--probe", "0", "--max_consecutive_failures", "5"])

    assert record["status"] == "aborted_consecutive_failures"
    assert len(folded) == 15, "the short sequences were folded and kept"
    assert record["oom_min_length"] == 500


# ---------------------------------------------------------------------------
# Deadline
# ---------------------------------------------------------------------------

def test_the_run_stops_before_its_deadline_rather_than_being_killed(monkeypatch, tmp_path):
    """Stopping between folds is what keeps the last structure complete and the
    record final. A hard kill at the wall clock leaves neither."""
    import time
    # 5 ms a fold over 300 sequences is 1.5 s of work in a 1 s allocation, so
    # the run has to stop part-way through.
    model = FakeModel(behaviour={}, seconds_per_fold=0.005)
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(int(time.time()) + 1))

    code, record, folded, _ = run_fold(
        monkeypatch, tmp_path, [200] * 300, model,
        ["--probe", "0", "--stop_before_deadline", "0"])

    assert record["status"] == "stopped_at_deadline"
    assert code == 0
    assert 0 < record["counts"]["folded"] < 300, "it did not stop part-way"
    assert record["remaining_at_stop"] > 0
    assert len(folded) == record["counts"]["folded"]
    assert "finished_utc" in record, "the record was not closed"
    assert "projection" not in record, "a stopped run must not leave an ETA behind"


def test_the_deadline_is_read_from_max_hours_when_slurm_is_absent(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    _, record, _, _ = run_fold(
        monkeypatch, tmp_path, [200] * 5, model, ["--probe", "0", "--max_hours", "4"])

    assert record["deadline_utc"] is not None
    assert record["status"] == "complete"


def test_no_deadline_is_recorded_when_neither_is_given(monkeypatch, tmp_path):
    model = FakeModel(behaviour={})
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    _, record, _, _ = run_fold(monkeypatch, tmp_path, [200] * 3, model, ["--probe", "0"])
    assert record["deadline_utc"] is None
