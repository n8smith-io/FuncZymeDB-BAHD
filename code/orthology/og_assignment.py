#!/usr/bin/env python3
"""
og_assignment.py

Best-hit orthogroup transfer -- the one place a sequence gets mapped onto an
OrthoFinder orthogroup.

OrthoFinder assigns orthogroups over the 85 proteomes offline. Nothing in this
repo re-runs it. What this module does is the *other* half: taking a sequence
that is not in those proteomes (a characterized enzyme, or a user query) and
deciding which orthogroup it belongs to, by searching it against the proteome
set and inheriting the orthogroup of its best hit. That single step is what
FuncPred-OG rests on, so it is factored out here and shared by the database
build, the BLAST/MMseqs2 concordance check (plan 0.5), the bootstrap support
analysis (plan 6.1), and FuncPred-OG itself.

Two backends, deliberately, and for one revision cycle only. BLAST is what the
submitted manuscript used; MMseqs2 is what the revision moves to so that every
percent identity in the paper comes from one tool (plan 0.6). They coexist
solely so `concordance.py` can measure the difference before the switch is made
-- plan 0.5 gates the change on that measurement rather than assuming it.

Search parameters come from `code/ml/similarity.py`, which owns the pinned
identity definition. This module does not define its own.

The coverage floor is exposed rather than hardcoded because it does something
different here than it does in clustering. For an identity *measurement* a
coverage floor is protective: without it a short local match at 70% identity can
hide a protein that is a close homolog over the catalytic core. For an
*assignment* the same floor is a rejection criterion -- a query that aligns to
its true orthogroup over only half its length gets no orthogroup at all rather
than a slightly-wrong one. Both behaviours are defensible; which one is wanted
depends on whether coverage-failing assignments are more costly than missing
ones. `concordance.py` runs it both ways so the choice is made on numbers.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from similarity import (  # noqa: E402
    PID_PARAMS,
    MMseqsNotFound,
    mmseqs_version,
    resolve_mmseqs_binary,
    write_fasta,
)

NA = "NA"


class BackendNotFound(RuntimeError):
    pass


# -- search parameters ---------------------------------------------------


@dataclass(frozen=True)
class SearchParams:
    """Parameters for a best-hit search, defaulting to the pinned definition.

    ``sensitivity`` is not a default worth inheriting from the tool: MMseqs2
    ships speed-tuned defaults that under-recover relative to BLAST, which would
    manufacture disagreement in the concordance check that is an artifact of
    tuning rather than of the tool (plan 0.5).
    """

    backend: str = "mmseqs"
    sensitivity: float = float(PID_PARAMS["sensitivity"])
    coverage: Optional[float] = float(PID_PARAMS["coverage"])
    cov_mode: int = int(PID_PARAMS["cov_mode"])
    alignment_mode: int = int(PID_PARAMS["alignment_mode"])
    max_seqs: int = 300
    evalue: float = 1e-3
    threads: int = 8

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "sensitivity": self.sensitivity,
            "coverage": self.coverage,
            "cov_mode": self.cov_mode,
            "alignment_mode": self.alignment_mode,
            "max_seqs": self.max_seqs,
            "evalue": self.evalue,
        }

    def without_coverage_floor(self) -> "SearchParams":
        return SearchParams(**{**self.__dict__, "coverage": None})


@dataclass
class Hit:
    query: str
    target: str
    fident: float
    evalue: float
    bits: float
    qcov: Optional[float] = None
    tcov: Optional[float] = None


@dataclass
class Assignment:
    """One query's orthogroup call, with the evidence that produced it."""

    query: str
    orthogroup: str = NA
    best_hit: str = NA
    fident: Optional[float] = None
    evalue: Optional[float] = None
    bits: Optional[float] = None
    qcov: Optional[float] = None
    tcov: Optional[float] = None
    status: str = "no_hit"
    # Distance in bitscore from the best hit to the best hit carrying a
    # *different* orthogroup. Small margins are the assignments a reviewer
    # should be told about, and they are invisible in a bare best-hit table.
    og_margin: Optional[float] = None
    n_competing_ogs: int = 0

    def to_row(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "orthogroup": self.orthogroup,
            "best_hit": self.best_hit,
            "fident": self.fident,
            "evalue": self.evalue,
            "bits": self.bits,
            "qcov": self.qcov,
            "tcov": self.tcov,
            "og_margin": self.og_margin,
            "n_competing_ogs": self.n_competing_ogs,
            "status": self.status,
        }


# -- orthogroup table ----------------------------------------------------


@dataclass
class OrthogroupTable:
    """The OrthoFinder assignment over the reference proteomes."""

    og_of: Dict[str, str]
    members: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def n_orthogroups(self) -> int:
        return len(self.members)

    @property
    def n_proteins(self) -> int:
        return len(self.og_of)

    def summary(self) -> Dict[str, Any]:
        sizes = sorted((len(v) for v in self.members.values()), reverse=True)
        return {
            "n_orthogroups": self.n_orthogroups,
            "n_proteins": self.n_proteins,
            "largest_orthogroup": sizes[0] if sizes else 0,
            "singleton_orthogroups": sum(1 for s in sizes if s == 1),
        }


def load_orthogroup_table(path: Path | str) -> OrthogroupTable:
    """Read the OrthoFinder wide table: one row per OG, one column per proteome.

    Cells hold comma-separated protein IDs and are frequently empty. A protein
    appearing in two orthogroups would mean the upstream OrthoFinder run is
    broken, so it raises rather than picking one.
    """
    og_of: Dict[str, str] = {}
    members: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)  # header: Orthogroup, then one column per proteome
        for row in reader:
            if not row:
                continue
            og_id = row[0].strip()
            if not og_id:
                continue
            bucket = members.setdefault(og_id, [])
            for cell in row[1:]:
                for protein in (p.strip() for p in cell.split(",")):
                    if not protein:
                        continue
                    previous = og_of.get(protein)
                    if previous is not None and previous != og_id:
                        raise ValueError(
                            f"Protein {protein} appears in both {previous} and {og_id}. "
                            "The orthogroup table must be a partition; re-export it "
                            "from OrthoFinder."
                        )
                    og_of[protein] = og_id
                    bucket.append(protein)
    return OrthogroupTable(og_of=og_of, members=members)


# -- FASTA ---------------------------------------------------------------


def read_fasta(path: Path | str) -> Dict[str, str]:
    """Read a FASTA into {id: sequence}, keyed on the first whitespace token."""
    sequences: Dict[str, str] = {}
    name: Optional[str] = None
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    sequences[name] = "".join(chunks)
                name = line[1:].split()[0] if line[1:].split() else ""
                chunks = []
            else:
                chunks.append(line.strip())
    if name is not None:
        sequences[name] = "".join(chunks)
    return sequences


# -- backends ------------------------------------------------------------


def _run_mmseqs_search(
    query_fasta: Path,
    target_fasta: Path,
    out_tsv: Path,
    params: SearchParams,
    binary: str,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            binary,
            "easy-search",
            str(query_fasta),
            str(target_fasta),
            str(out_tsv),
            str(Path(tmp) / "tmp"),
            "--format-output", "query,target,fident,evalue,bits,qcov,tcov",
            "-s", str(params.sensitivity),
            "--cov-mode", str(params.cov_mode),
            "--alignment-mode", str(params.alignment_mode),
            "--max-seqs", str(params.max_seqs),
            "-e", str(params.evalue),
            "--threads", str(params.threads),
        ]
        if params.coverage is not None:
            cmd += ["-c", str(params.coverage)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)


def _run_blast_search(
    query_fasta: Path,
    target_fasta: Path,
    out_tsv: Path,
    params: SearchParams,
) -> None:
    # BLAST is resolved from PATH, unlike MMseqs2 which `similarity.py` pins by
    # absolute path for exactly this reason: PATH resolution depends on which
    # environment is active. This host carries blastp 2.2.29 (2013) in
    # ~/.local/bin and 2.17.0 in the `fz` env, and running the concordance
    # check against the former rather than the latter moved the measured
    # BLAST/MMseqs2 agreement from 98.5% to 88%. Nothing in the output looked
    # wrong -- it was simply a different tool. The version is captured in
    # `provenance()` and must be read off the manifest, not assumed.
    blastp = shutil.which("blastp")
    makeblastdb = shutil.which("makeblastdb")
    if not blastp or not makeblastdb:
        raise BackendNotFound(
            "blastp/makeblastdb were not found on PATH. The BLAST backend exists "
            "only for the plan 0.5 concordance check; use backend='mmseqs' "
            "otherwise. Run inside the `fz` environment."
        )
    with tempfile.TemporaryDirectory() as tmp:
        db_prefix = Path(tmp) / "target"
        subprocess.run(
            [makeblastdb, "-in", str(target_fasta), "-dbtype", "prot",
             "-out", str(db_prefix)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [
                blastp,
                "-query", str(query_fasta),
                "-db", str(db_prefix),
                "-out", str(out_tsv),
                # pident is a percentage in BLAST and a fraction in MMseqs2;
                # normalised to a fraction in _parse_hits so the two backends
                # are directly comparable.
                "-outfmt", "6 qseqid sseqid pident evalue bitscore",
                "-max_target_seqs", str(params.max_seqs),
                "-max_hsps", "1",
                "-evalue", str(params.evalue),
                "-num_threads", str(params.threads),
            ],
            check=True, capture_output=True, text=True,
        )


def _parse_hits(path: Path, scale_identity: bool) -> Dict[str, List[Hit]]:
    hits: Dict[str, List[Hit]] = {}
    if not path.exists():
        return hits
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            fident = float(parts[2])
            if scale_identity:
                fident /= 100.0
            hits.setdefault(parts[0], []).append(
                Hit(
                    query=parts[0],
                    target=parts[1],
                    fident=fident,
                    evalue=float(parts[3]),
                    bits=float(parts[4]),
                    qcov=float(parts[5]) if len(parts) > 5 and parts[5] else None,
                    tcov=float(parts[6]) if len(parts) > 6 and parts[6] else None,
                )
            )
    return hits


def search(
    queries: Dict[str, str],
    targets: Dict[str, str],
    params: SearchParams = SearchParams(),
    *,
    workdir: Optional[Path | str] = None,
    exclude_self: bool = True,
) -> Dict[str, List[Hit]]:
    """All hits per query, best-first, from whichever backend ``params`` names.

    ``exclude_self`` drops query==target, which matters whenever the query set
    is a subset of the target set -- as it is in the bootstrap, where a
    characterized enzyme must not be allowed to recover its own annotation.
    """
    tmp_parent = Path(workdir) if workdir else None
    if tmp_parent:
        tmp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        tmp_path = Path(tmp)
        query_fa = write_fasta(queries, tmp_path / "query.fasta")
        target_fa = write_fasta(targets, tmp_path / "target.fasta")
        out_tsv = tmp_path / "hits.tsv"

        if params.backend == "mmseqs":
            _run_mmseqs_search(query_fa, target_fa, out_tsv, params,
                               resolve_mmseqs_binary())
            hits = _parse_hits(out_tsv, scale_identity=False)
        elif params.backend == "blast":
            _run_blast_search(query_fa, target_fa, out_tsv, params)
            hits = _parse_hits(out_tsv, scale_identity=True)
        else:
            raise ValueError(
                f"Unknown backend {params.backend!r}; expected 'mmseqs' or 'blast'."
            )

    for query, query_hits in hits.items():
        if exclude_self:
            query_hits = [h for h in query_hits if h.target != query]
        # Bitscore, then E-value, is the ordering both backends agree on.
        query_hits.sort(key=lambda h: (-h.bits, h.evalue))
        hits[query] = query_hits
    return {q: h for q, h in hits.items() if h}


# -- assignment ----------------------------------------------------------


def assign_from_hits(
    hits: Dict[str, List[Hit]],
    og_of: Dict[str, str],
    query_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Assignment]:
    """Turn ranked hits into one orthogroup call per query.

    A query whose best hit is a protein OrthoFinder left unassigned does not
    fall through to the second-best hit. Walking down the list until something
    has an orthogroup would silently trade the best available evidence for a
    weaker hit that happens to be annotated, and the resulting assignment would
    look identical to a real one in the output table. It is recorded as
    ``best_hit_unassigned`` instead.
    """
    assignments: Dict[str, Assignment] = {}
    for query in (list(query_ids) if query_ids is not None else list(hits)):
        query_hits = hits.get(query) or []
        if not query_hits:
            assignments[query] = Assignment(query=query, status="no_hit")
            continue

        best = query_hits[0]
        og_id = og_of.get(best.target)
        if og_id is None:
            assignments[query] = Assignment(
                query=query,
                best_hit=best.target,
                fident=best.fident,
                evalue=best.evalue,
                bits=best.bits,
                qcov=best.qcov,
                tcov=best.tcov,
                status="best_hit_unassigned",
            )
            continue

        competing = {
            og_of[h.target]
            for h in query_hits
            if h.target in og_of and og_of[h.target] != og_id
        }
        runner_up = next(
            (h for h in query_hits if og_of.get(h.target) not in (None, og_id)),
            None,
        )
        assignments[query] = Assignment(
            query=query,
            orthogroup=og_id,
            best_hit=best.target,
            fident=best.fident,
            evalue=best.evalue,
            bits=best.bits,
            qcov=best.qcov,
            tcov=best.tcov,
            status="ok",
            og_margin=(best.bits - runner_up.bits) if runner_up else None,
            n_competing_ogs=len(competing),
        )
    return assignments


def assign_orthogroups(
    queries: Dict[str, str],
    targets: Dict[str, str],
    og_of: Dict[str, str],
    params: SearchParams = SearchParams(),
    *,
    workdir: Optional[Path | str] = None,
    exclude_self: bool = True,
) -> Dict[str, Assignment]:
    """Search then assign. The whole of FuncPred-OG's first step."""
    hits = search(queries, targets, params, workdir=workdir,
                  exclude_self=exclude_self)
    return assign_from_hits(hits, og_of, query_ids=queries.keys())


def assignment_summary(assignments: Dict[str, Assignment]) -> Dict[str, Any]:
    by_status: Dict[str, int] = {}
    margins: List[float] = []
    for assignment in assignments.values():
        by_status[assignment.status] = by_status.get(assignment.status, 0) + 1
        if assignment.og_margin is not None:
            margins.append(assignment.og_margin)
    assigned = by_status.get("ok", 0)
    total = len(assignments) or 1
    return {
        "n_queries": len(assignments),
        "n_assigned": assigned,
        "assignment_rate": round(assigned / total, 4),
        "by_status": by_status,
        "n_with_competing_og": sum(
            1 for a in assignments.values() if a.n_competing_ogs > 0
        ),
        "median_og_margin_bits": (
            round(sorted(margins)[len(margins) // 2], 2) if margins else None
        ),
    }


def provenance(params: SearchParams) -> Dict[str, Any]:
    """What ran, for the manifest. Records the resolved binary, not just a name."""
    record: Dict[str, Any] = {"search_params": params.to_dict()}
    if params.backend == "mmseqs":
        try:
            binary = resolve_mmseqs_binary()
            record["mmseqs_binary"] = binary
            record["mmseqs_version"] = mmseqs_version(binary)
        except MMseqsNotFound:
            record["mmseqs_binary"] = "unresolved"
    elif params.backend == "blast":
        blastp = shutil.which("blastp")
        record["blastp_binary"] = blastp or "unresolved"
        if blastp:
            try:
                out = subprocess.run(
                    [blastp, "-version"], capture_output=True, text=True, check=True
                )
                record["blast_version"] = out.stdout.strip().splitlines()[0]
            except Exception:
                record["blast_version"] = "unknown"
    return record


__all__ = [
    "Assignment",
    "BackendNotFound",
    "Hit",
    "OrthogroupTable",
    "SearchParams",
    "assign_from_hits",
    "assign_orthogroups",
    "assignment_summary",
    "load_orthogroup_table",
    "provenance",
    "read_fasta",
    "search",
]
