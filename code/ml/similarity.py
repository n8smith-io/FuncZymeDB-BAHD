#!/usr/bin/env python3
"""
similarity.py

The single definition of percent identity for the whole project (spec D6).

Percent identity is load-bearing in at least five places -- the clustering
threshold, the 70% wet-lab candidate ceiling, the held-out-vs-training identity
distribution, the identity-vs-class-agreement curve, and the sequence
nearest-neighbour baseline. They are only comparable if computed identically, so
every one of them calls into this module and no other code path computes
identity.

Parameters are pinned in :data:`PID_PARAMS` and reported once in Methods. The
coverage floor matters and is not a default: without one, a short local match at
70% identity can hide a protein that is a close homolog over the catalytic core.

CD-HIT is deliberately absent. It seeds clusters from the longest sequences and
grows them greedily, so the singletons left over skew toward short sequences
that happen not to match a long seed -- which made the previous
evaluate-on-singletons scheme length-confounded as well as residually leaky
(R2/R3 comment 2). Connected-component clustering replaces it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UTILS_DIR = REPO_ROOT / "code" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from env import get as env_get  # noqa: E402

# Cluster-maintained BioHPC builds, per code/conventions.md. These are preferred
# over anything on PATH: the conda env also ships an mmseqs2, and silently using
# it would mean the reported identity numbers came from a different binary than
# the one named in Methods.
#
# BioHPC guidance: AVX2 on generation-2 machines, SSE4 elsewhere. The GPU build
# is not auto-selected -- it does not run on gen-1 GPU servers, and this project
# has no GPU host. Set FZ_MMSEQS_BIN in .env to use it deliberately.
MMSEQS_AVX2 = Path("/programs/mmseqs-avx2-18/bin/mmseqs")
MMSEQS_SSE4 = Path("/programs/mmseqs-sse4-18/bin/mmseqs")


def _cpu_supports_avx2() -> bool:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("flags"):
                    return "avx2" in line.split()
    except OSError:
        pass
    return False

# THE pinned identity definition. Changing any value here changes every identity
# number in the paper, so it changes in one place and is reported in Methods.
# MMseqs2's user guide recommends bidirectional ``--cov-mode 0`` for full-length
# proteins (section "How to set the right alignment coverage to cluster": "This
# coverage mode should be used to cluster full length protein sequences") and
# recommends coverage >80% to preserve multi-domain structure. ``--cluster-mode
# 1`` below is the separate connected-component choice requested by the reviewer.
# Source: https://www.mmseqs.com/latest/userguide.pdf
PID_PARAMS: Dict[str, Any] = {
    "tool": "mmseqs2",
    "cov_mode": 0,       # bidirectional coverage of query and target
    "coverage": 0.8,     # -c: the coverage floor; see module docstring
    "sensitivity": 7.5,  # -s: defaults are speed-tuned and under-recover vs BLAST
    "alignment_mode": 3, # score, seq id, coverage and E-value
    "max_seqs": 1000,
}


class MMseqsNotFound(RuntimeError):
    pass


class DegenerateClustering(RuntimeError):
    """Raised when connected components collapse into one giant component.

    Connected components chain transitively. Within a single enzyme family a low
    threshold can merge everything into one component, which silently produces a
    degenerate single-fold split rather than group-aware CV. Fail loudly (spec
    S3) so the threshold is chosen deliberately.
    """


def resolve_mmseqs_binary() -> str:
    """Resolve the mmseqs binary: .env override, then BioHPC, then PATH.

    PATH is last on purpose. The `fz` env also provides an mmseqs2, so a
    PATH-first order would quietly pick whichever build happened to be earlier
    and the recorded provenance would not match the binary that ran.
    """
    override = env_get("FZ_MMSEQS_BIN")
    if override:
        if not Path(override).exists():
            raise MMseqsNotFound(
                f"FZ_MMSEQS_BIN points at {override}, which does not exist. Fix the "
                "path in .env or unset it to fall back to auto-detection."
            )
        return override

    preferred = MMSEQS_AVX2 if _cpu_supports_avx2() else MMSEQS_SSE4
    for candidate in (preferred, MMSEQS_SSE4, MMSEQS_AVX2):
        if candidate.exists():
            return str(candidate)

    found = shutil.which("mmseqs")
    if found:
        return found

    raise MMseqsNotFound(
        "mmseqs was not found via FZ_MMSEQS_BIN in .env, in "
        "/programs/mmseqs-{avx2,sse4}-18/bin, or on PATH. See code/conventions.md "
        "-- cluster-maintained tools are invoked by pinned path."
    )


def mmseqs_version(binary: Optional[str] = None) -> str:
    binary = binary or resolve_mmseqs_binary()
    try:
        out = subprocess.run(
            [binary, "version"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:  # pragma: no cover - version probe must never be fatal
        return "unknown"


def write_fasta(sequences: Dict[str, str], path: Path | str) -> Path:
    path = Path(path)
    with open(path, "w", encoding="utf-8") as handle:
        for name, seq in sequences.items():
            handle.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                handle.write(seq[i : i + 60] + "\n")
    return path


# -- clustering ----------------------------------------------------------


@dataclass
class ClusteringResult:
    """Connected-component clustering at one identity threshold."""

    min_seq_id: float
    cluster_of: Dict[str, str]
    params: Dict[str, Any] = field(default_factory=lambda: dict(PID_PARAMS))

    @property
    def n_components(self) -> int:
        return len(set(self.cluster_of.values()))

    @property
    def sizes(self) -> List[int]:
        counts: Dict[str, int] = {}
        for cluster in self.cluster_of.values():
            counts[cluster] = counts.get(cluster, 0) + 1
        return sorted(counts.values(), reverse=True)

    def summary(self) -> Dict[str, Any]:
        sizes = self.sizes
        n = len(self.cluster_of)
        return {
            "min_seq_id": self.min_seq_id,
            "n_sequences": n,
            "n_components": self.n_components,
            "largest_component": sizes[0] if sizes else 0,
            "largest_fraction": round(sizes[0] / n, 4) if n else 0.0,
            "singletons": sum(1 for s in sizes if s == 1),
            "size_distribution": {
                str(size): sizes.count(size) for size in sorted(set(sizes))
            },
        }


def cluster_connected_components(
    sequences: Dict[str, str],
    min_seq_id: float,
    *,
    workdir: Optional[Path | str] = None,
    max_component_fraction: Optional[float] = 0.5,
    binary: Optional[str] = None,
) -> ClusteringResult:
    """Cluster with ``mmseqs easy-cluster --cluster-mode 1`` (connected components).

    Components have no cross-component edge above the threshold, which is the
    bounded guarantee the reviewers asked for and CD-HIT could not give.

    ``max_component_fraction`` is the S3 guard: if the largest component exceeds
    that fraction of the input, raise rather than return a split that cannot
    support group-aware CV. Pass ``None`` to scan thresholds without the guard.
    """
    binary = binary or resolve_mmseqs_binary()
    tmp_parent = Path(workdir) if workdir else None
    if tmp_parent:
        tmp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        tmp_path = Path(tmp)
        fasta = write_fasta(sequences, tmp_path / "input.fasta")
        prefix = tmp_path / "clust"
        cmd = [
            binary,
            "easy-cluster",
            str(fasta),
            str(prefix),
            str(tmp_path / "tmp"),
            "--cluster-mode", "1",              # connected component
            "--min-seq-id", f"{min_seq_id:.4f}",
            "-c", str(PID_PARAMS["coverage"]),
            "--cov-mode", str(PID_PARAMS["cov_mode"]),
            "-s", str(PID_PARAMS["sensitivity"]),
            "--alignment-mode", str(PID_PARAMS["alignment_mode"]),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        tsv = prefix.with_name(prefix.name + "_cluster.tsv")
        if not tsv.exists():
            raise RuntimeError(f"mmseqs produced no cluster table at {tsv}")
        cluster_of: Dict[str, str] = {}
        with open(tsv, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                representative, member = parts[0], parts[1]
                cluster_of[member] = representative

    missing = set(sequences) - set(cluster_of)
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise RuntimeError(
            f"mmseqs clustering omitted {len(missing)} sequence(s): {preview}"
        )

    result = ClusteringResult(min_seq_id=min_seq_id, cluster_of=cluster_of)
    if max_component_fraction is not None:
        summary = result.summary()
        if summary["largest_fraction"] > max_component_fraction:
            raise DegenerateClustering(
                f"At --min-seq-id {min_seq_id}, the largest connected component holds "
                f"{summary['largest_component']}/{summary['n_sequences']} sequences "
                f"({summary['largest_fraction']:.1%} > {max_component_fraction:.0%}). "
                "Connected components chain transitively, so within one enzyme family a "
                "low threshold can collapse everything into one group and make "
                "group-aware CV impossible. Raise the threshold or relax the guard "
                "deliberately -- do not proceed with a degenerate split."
            )
    return result


def threshold_scan(
    sequences: Dict[str, str],
    thresholds: Sequence[float] = (0.9, 0.8, 0.7, 0.6, 0.5),
    *,
    workdir: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Report component count and size distribution across thresholds (plan 2.1).

    Run before building the harness: this is the check that can invalidate the
    whole group-aware approach, and it is cheap.
    """
    binary = resolve_mmseqs_binary()
    rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        result = cluster_connected_components(
            sequences,
            threshold,
            workdir=workdir,
            max_component_fraction=None,  # scanning: report, do not raise
            binary=binary,
        )
        rows.append(result.summary())
    return rows


# -- pairwise identity ---------------------------------------------------


def pairwise_identity(
    query: Dict[str, str],
    target: Dict[str, str],
    *,
    workdir: Optional[Path | str] = None,
    binary: Optional[str] = None,
    max_seqs: Optional[int] = None,
    coverage: Optional[float] = None,
    threads: Optional[int] = None,
) -> Dict[Tuple[str, str], float]:
    """All-vs-all identity under :data:`PID_PARAMS`, as {(query, target): pid}.

    Identity is a fraction in [0, 1]. Pairs with no alignment passing the
    coverage floor are simply absent -- callers treat absence as "below the
    detection floor", which is what the coverage floor is for.

    ``max_seqs`` overrides how many hits per query are retained. It is search
    *depth*, not part of the identity definition -- the four parameters that
    define identity (``cov_mode``, ``coverage``, ``sensitivity``,
    ``alignment_mode``) are untouched by it, so raising it does not put a caller
    on a different definition from the rest of the project. The pinned default
    of 1000 is sized for nearest-neighbour queries; an exhaustive all-vs-all
    over a set larger than that must silently drop real pairs otherwise, which
    looks identical to pairs falling below the coverage floor.

    ``coverage`` **does** change the definition, so it is the one override that
    needs justifying at each call site. It exists for descriptive statistics
    that want a value for as many pairs as possible -- a per-group mean, say --
    where an absent pair is more damaging to the summary than a short local
    alignment is. It must not be used for any of the five load-bearing identity
    numbers (clustering threshold, wet-lab identity ceiling,
    held-out-vs-training distribution, identity/agreement curve, sequence NN
    baseline), which are only comparable to each other at the pinned floor.
    Callers that override it are expected to record the value they used.

    Note that ``coverage=0.0`` does not guarantee a value for every pair. It
    removes the coverage *threshold*, but a pair still has to survive the
    prefilter and the E-value cutoff, so genuinely divergent pairs remain
    absent. Callers must still handle missing pairs.
    """
    evidence = pairwise_alignment_evidence(
        query,
        target,
        workdir=workdir,
        binary=binary,
        max_seqs=max_seqs,
        coverage=coverage,
        threads=threads,
    )
    return {pair: row["identity"] for pair, row in evidence.items()}


def pairwise_alignment_evidence(
    query: Dict[str, str],
    target: Dict[str, str],
    *,
    workdir: Optional[Path | str] = None,
    binary: Optional[str] = None,
    max_seqs: Optional[int] = None,
    coverage: Optional[float] = None,
    threads: Optional[int] = None,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Return pinned identity plus alignment evidence for each recovered pair.

    This is the evidence-preserving companion to :func:`pairwise_identity`.
    It executes the same command and identity definition while retaining query
    and target coverage, alignment length, and bitscore for audit tables.
    Fractions (identity and coverage) remain in [0, 1].
    """

    binary = binary or resolve_mmseqs_binary()
    if coverage is None:
        coverage = float(PID_PARAMS["coverage"])
    tmp_parent = Path(workdir) if workdir else None
    if tmp_parent:
        tmp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        tmp_path = Path(tmp)
        query_fa = write_fasta(query, tmp_path / "query.fasta")
        target_fa = write_fasta(target, tmp_path / "target.fasta")
        out_tsv = tmp_path / "hits.tsv"
        cmd = [
            binary,
            "easy-search",
            str(query_fa),
            str(target_fa),
            str(out_tsv),
            str(tmp_path / "tmp"),
            "--format-output", "query,target,fident,qcov,tcov,alnlen,bits",
            "-c", str(coverage),
            "--cov-mode", str(PID_PARAMS["cov_mode"]),
            "-s", str(PID_PARAMS["sensitivity"]),
            "--alignment-mode", str(PID_PARAMS["alignment_mode"]),
            "--max-seqs", str(max_seqs or PID_PARAMS["max_seqs"]),
        ]
        if threads is not None:
            if int(threads) < 1:
                raise ValueError("threads must be at least 1")
            cmd.extend(["--threads", str(int(threads))])
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        evidence: Dict[Tuple[str, str], Dict[str, float]] = {}
        with open(out_tsv, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7:
                    continue
                q, t = parts[0], parts[1]
                row = {
                    "identity": float(parts[2]),
                    "query_coverage": float(parts[3]),
                    "target_coverage": float(parts[4]),
                    "alignment_length": float(parts[5]),
                    "bitscore": float(parts[6]),
                }
                key = (q, t)
                previous = evidence.get(key)
                if previous is None or (
                    row["identity"], row["bitscore"]
                ) > (previous["identity"], previous["bitscore"]):
                    evidence[key] = row
    return evidence


def max_identity_to_set(
    query: Dict[str, str],
    reference: Dict[str, str],
    *,
    exclude_self: bool = True,
    workdir: Optional[Path | str] = None,
) -> Dict[str, float]:
    """Highest identity from each query to any reference sequence.

    Used by the 70% wet-lab candidate ceiling and by the held-out-vs-training
    identity distribution, so both are on the one definition.
    """
    identities = pairwise_identity(query, reference, workdir=workdir)
    best: Dict[str, float] = {name: 0.0 for name in query}
    for (q, t), value in identities.items():
        if exclude_self and q == t:
            continue
        if value > best.get(q, 0.0):
            best[q] = value
    return best


def provenance(binary: Optional[str] = None) -> Dict[str, Any]:
    """Identity-definition provenance for the run manifest.

    Records the resolved path, not just the version: several MMseqs2 18 builds
    exist on this host and Methods must name the one that ran.
    """
    resolved = binary or _safe_resolve()
    return {
        "mmseqs_binary": resolved,
        "mmseqs_version": mmseqs_version(binary),
        "mmseqs_build": (
            "biohpc-avx2" if "avx2" in resolved
            else "biohpc-sse4" if "sse4" in resolved
            else "biohpc-gpu" if "gpu" in resolved
            else "path"
        ),
        "pid_params": dict(PID_PARAMS),
    }


def _safe_resolve() -> str:
    try:
        return resolve_mmseqs_binary()
    except MMseqsNotFound:
        return "unresolved"


__all__ = [
    "ClusteringResult",
    "DegenerateClustering",
    "MMseqsNotFound",
    "PID_PARAMS",
    "pairwise_alignment_evidence",
    "cluster_connected_components",
    "max_identity_to_set",
    "pairwise_identity",
    "provenance",
    "resolve_mmseqs_binary",
    "threshold_scan",
    "write_fasta",
]
