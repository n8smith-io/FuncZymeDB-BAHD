#!/usr/bin/env python3
"""Sparse-annotation evaluation of similarity transfer.

This is the executable design documented in ``code/orthology/methods.md``. One
MMseqs2 query-to-characterized hit table feeds both transfer arms.  The arms
differ only in donor eligibility:

``unbounded``
    every surviving characterized donor is eligible;

``og_bounded``
    only surviving donors in the query's reference-anchored OG are eligible.

``relay_og_bounded``
    only surviving donors in the reference-anchored OG of the query's nearest
    surviving characterized hit are eligible.  This diagnostic arm differs
    from ``og_bounded`` only in the route that supplies the query OG.

For each query the query's own enzyme annotation is masked in every scenario.
Finite occupancy scenarios retain exactly k same-OG donors where possible;
outside-OG donors remain available to the unbounded arm.  The full truth matrix,
continuous labelwise nearest-positive scores, best-enzyme and union readouts,
coverage, mapping route, and donor identities are persisted per event.

Annotation masking and uncertainty remain distinct.  Repeated retained-donor
sets define the sparsity simulation.  Group-bootstrap intervals then resample
reference-anchored OGs and recompute the metrics, keeping both arms paired on
the same rows, nodes, and retained-donor replicate.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
ORTHOLOGY_DIR = Path(__file__).resolve().parent
for _path in (str(ML_DIR), str(ORTHOLOGY_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import og_assignment as oa  # noqa: E402
from data import Dataset, LabelSpace, load_dataset, sha256_file  # noqa: E402
from metrics import (  # noqa: E402
    group_bootstrap_metrics,
    node_metrics,
    score_matrix_metric_suite,
)
from provenance import Manifest, write_json, write_rows_tsv  # noqa: E402

LEVELS = ("pathway", "superclass", "class")
DEFAULT_OCCUPANCIES = ("0", "1", "2", "3", "5", "all")
PRIMARY_ARMS = ("unbounded", "og_bounded")
ARMS = (*PRIMARY_ARMS, "relay_og_bounded")
OPERATIONAL_RULES = ("best", "union")


def parse_occupancies(text: str) -> List[str]:
    values: List[str] = []
    for raw in text.split(","):
        value = raw.strip().lower()
        if not value:
            continue
        if value != "all":
            try:
                if int(value) < 0:
                    raise ValueError
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    f"invalid occupancy {raw!r}; use non-negative integers or all"
                ) from exc
            value = str(int(value))
        if value not in values:
            values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("at least one occupancy is required")
    return values


def parse_fractions(text: str) -> List[float]:
    values: List[float] = []
    for raw in text.split(","):
        if not raw.strip():
            continue
        try:
            value = float(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid retained fraction {raw!r}"
            ) from exc
        if not 0 < value <= 1:
            raise argparse.ArgumentTypeError(
                f"retained fractions must be in (0,1], received {value}"
            )
        if value not in values:
            values.append(value)
    return values


def _optional_float(value: Any) -> Optional[float]:
    if value in (None, "", "None", "NA", "nan"):
        return None
    return float(value)


def load_assignment_tsv(
    path: Path | str, query_ids: Iterable[str]
) -> Dict[str, oa.Assignment]:
    """Load the auditable q->R assignment table written by the orthology stage."""
    wanted = set(query_ids)
    assignments: Dict[str, oa.Assignment] = {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required_evidence = {"qcov", "tcov"}
        missing_evidence = required_evidence - set(reader.fieldnames or [])
        if missing_evidence:
            raise ValueError(
                f"{path} predates alignment-coverage reporting and lacks "
                f"{sorted(missing_evidence)}. Rerun build_orthology_database.py "
                "with --assignment_tsv, or omit --assignment-tsv here to "
                "recompute q->reference assignments."
            )
        for row in reader:
            query = row.get("query") or row.get("enzyme_id") or ""
            if query not in wanted:
                continue
            assignments[query] = oa.Assignment(
                query=query,
                orthogroup=row.get("orthogroup") or row.get("OG") or oa.NA,
                best_hit=row.get("best_hit") or oa.NA,
                fident=_optional_float(row.get("fident")),
                evalue=_optional_float(row.get("evalue")),
                bits=_optional_float(row.get("bits")),
                qcov=_optional_float(row.get("qcov")),
                tcov=_optional_float(row.get("tcov")),
                status=row.get("status") or "ok",
                og_margin=_optional_float(row.get("og_margin")),
                n_competing_ogs=int(float(row.get("n_competing_ogs") or 0)),
            )
    for query in wanted - set(assignments):
        assignments[query] = oa.Assignment(query=query, status="absent_from_table")
    return assignments


def write_hit_table(
    hits: Mapping[str, Sequence[oa.Hit]], path: Path | str
) -> Path:
    rows = [
        {
            "query": query,
            "rank": rank,
            "target": hit.target,
            "fident": hit.fident,
            "evalue": hit.evalue,
            "bits": hit.bits,
            "qcov": hit.qcov,
            "tcov": hit.tcov,
        }
        for query, query_hits in sorted(hits.items())
        for rank, hit in enumerate(query_hits, start=1)
    ]
    return write_rows_tsv(rows, path)


def _groups_from_ogs(
    enzyme_ids: Sequence[str], og_of: Mapping[str, str]
) -> np.ndarray:
    return np.asarray(
        [
            f"OG::{og_of[eid]}"
            if og_of.get(eid, oa.NA) != oa.NA
            else f"UNASSIGNED::{eid}"
            for eid in enzyme_ids
        ]
    )


def _level_columns(space: LabelSpace, task: str) -> Dict[str, List[int]]:
    if task == "donor":
        return {"donor": list(range(space.n_nodes))}
    return {
        level: [j for j, value in enumerate(space.levels) if value == level]
        for level in LEVELS
    }


def _node_sets(space: LabelSpace) -> List[List[int]]:
    return [np.flatnonzero(row).astype(int).tolist() for row in space.Y]


def _json_nodes(indices: Iterable[int], names: Sequence[str]) -> str:
    return json.dumps([names[j] for j in sorted(set(indices))], separators=(",", ":"))


@dataclass
class ScenarioResult:
    occupancy: str
    n_replicates: int
    events: List[Dict[str, Any]]
    scores: Dict[str, Dict[str, np.ndarray]]
    coverage: Dict[str, np.ndarray]
    operational: Dict[str, Dict[str, Dict[str, np.ndarray]]]


@dataclass
class SequenceUnitDataset:
    """Exact-sequence masking units with labels unioned over enzyme aliases."""

    enzyme_ids: List[str]
    sequences: Dict[str, str]
    spaces: Dict[str, LabelSpace]
    aliases: Dict[str, List[str]]

    @property
    def n(self) -> int:
        return len(self.enzyme_ids)


def collapse_sequence_units(dataset: Dataset) -> SequenceUnitDataset:
    """Collapse exact sequence aliases before any annotation is masked.

    Every reaction, publication-derived label, and donor flag associated with
    any alias is unioned onto the sequence unit.  One alias can therefore never
    donate labels while another alias of the same protein is the query.
    """
    aliases_by_sequence: Dict[str, List[str]] = defaultdict(list)
    for enzyme in dataset.enzyme_ids:
        aliases_by_sequence[dataset.sequences[enzyme]].append(enzyme)

    position = {enzyme: i for i, enzyme in enumerate(dataset.enzyme_ids)}
    aliases: Dict[str, List[str]] = {}
    sequences: Dict[str, str] = {}
    unit_rows: List[List[int]] = []
    for sequence, members in sorted(
        aliases_by_sequence.items(), key=lambda item: sorted(item[1])[0]
    ):
        ordered = sorted(members)
        representative = ordered[0]
        aliases[representative] = ordered
        sequences[representative] = sequence
        unit_rows.append([position[enzyme] for enzyme in ordered])

    unit_ids = list(aliases)
    spaces: Dict[str, LabelSpace] = {}
    for task in ("acceptor", "donor"):
        source = dataset.task(task)
        Y = np.vstack(
            [np.max(source.Y[rows], axis=0) for rows in unit_rows]
        ).astype(np.uint8)
        spaces[task] = LabelSpace(
            node_names=list(source.node_names),
            Y=Y,
            levels=list(source.levels),
            descendants={key: set(value) for key, value in source.descendants.items()},
        )
    return SequenceUnitDataset(
        enzyme_ids=unit_ids,
        sequences=sequences,
        spaces=spaces,
        aliases=aliases,
    )


def collapse_assignments(
    units: SequenceUnitDataset,
    assignments: Mapping[str, oa.Assignment],
) -> Dict[str, oa.Assignment]:
    """Collapse alias assignments, failing if identical sequences map differently."""
    out: Dict[str, oa.Assignment] = {}
    for representative, aliases in units.aliases.items():
        candidates = [assignments[alias] for alias in aliases if alias in assignments]
        assigned_ogs = {
            assignment.orthogroup
            for assignment in candidates
            if assignment.status == "ok"
        }
        if len(assigned_ogs) > 1:
            raise ValueError(
                f"Exact sequence aliases {aliases} map to different OGs: "
                f"{sorted(assigned_ogs)}. Resolve assignment nondeterminism before "
                "running the masking simulation."
            )
        if not candidates:
            out[representative] = oa.Assignment(
                query=representative, status="absent_from_table"
            )
            continue
        # Prefer a successful assignment, then the highest-bitscore evidence.
        chosen = max(
            candidates,
            key=lambda assignment: (
                assignment.status == "ok",
                assignment.bits if assignment.bits is not None else -np.inf,
            ),
        )
        out[representative] = oa.Assignment(
            **{**chosen.__dict__, "query": representative}
        )
    return out


def _eligible_hits(
    query_hits: Sequence[oa.Hit], eligible: set[str]
) -> List[oa.Hit]:
    return [hit for hit in query_hits if hit.target in eligible]


def _score_from_hits(
    eligible_hits: Sequence[oa.Hit],
    donor_index: Mapping[str, int],
    positive_columns: Sequence[Sequence[int]],
    n_nodes: int,
) -> np.ndarray:
    scores = np.zeros(n_nodes, dtype=np.float32)
    for hit in eligible_hits:
        index = donor_index.get(hit.target)
        if index is None:
            continue
        for column in positive_columns[index]:
            if hit.fident > scores[column]:
                scores[column] = hit.fident
    return scores


def _binary_readouts(
    donors: Sequence[str],
    best_hit: Optional[oa.Hit],
    donor_index: Mapping[str, int],
    positive_columns: Sequence[Sequence[int]],
    n_nodes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    best = np.zeros(n_nodes, dtype=np.uint8)
    union = np.zeros(n_nodes, dtype=np.uint8)
    if best_hit is not None and best_hit.target in donor_index:
        best[positive_columns[donor_index[best_hit.target]]] = 1
    for donor in donors:
        if donor in donor_index:
            union[positive_columns[donor_index[donor]]] = 1
    return best, union


def simulate_occupancy(
    occupancy: str,
    enzyme_ids: Sequence[str],
    og_of: Mapping[str, str],
    assignments: Mapping[str, oa.Assignment],
    hits: Mapping[str, Sequence[oa.Hit]],
    spaces: Mapping[str, LabelSpace],
    *,
    n_replicates: int,
    seed: int,
    global_fraction: Optional[float] = None,
    aliases: Optional[Mapping[str, Sequence[str]]] = None,
) -> ScenarioResult:
    """Simulate controlled occupancy or deployment-like global thinning.

    Under global thinning, one retained characterized library is drawn per
    replicate and shared by every query and both arms.  Under controlled
    occupancy, outside-OG donors remain fixed and only same-OG occupancy varies.
    """
    ids = list(enzyme_ids)
    index = {enzyme: i for i, enzyme in enumerate(ids)}
    og_members: Dict[str, List[str]] = defaultdict(list)
    for enzyme in ids:
        og_id = og_of.get(enzyme, oa.NA)
        if og_id != oa.NA:
            og_members[og_id].append(enzyme)

    global_mode = global_fraction is not None
    # Both edge cases are deterministic: ``all`` samples nothing, and zero
    # occupancy always retains an empty same-OG set.  Repeating either one only
    # recomputes identical metric matrices and must not multiply bootstrap cost.
    reps = (
        1
        if occupancy in ("0", "all") and not global_mode
        else int(n_replicates)
    )
    requested = (
        None if occupancy == "all" or global_mode else int(occupancy)
    )
    # The scenario-specific offset makes results stable when scenarios are added
    # or reordered on the command line.
    offset = (
        int(round(1_000_000 * float(global_fraction)))
        if global_mode
        else 100_003
        if occupancy == "all"
        else 1_009 * int(occupancy)
    )
    rng = np.random.default_rng(seed + offset)

    positive = {task: _node_sets(space) for task, space in spaces.items()}
    scores = {
        task: {
            arm: np.zeros((reps, len(ids), space.n_nodes), dtype=np.float32)
            for arm in ARMS
        }
        for task, space in spaces.items()
    }
    coverage = {
        arm: np.zeros((reps, len(ids)), dtype=bool) for arm in ARMS
    }
    operational = {
        task: {
            arm: {
                rule: np.zeros(
                    (reps, len(ids), space.n_nodes), dtype=np.uint8
                )
                for rule in OPERATIONAL_RULES
            }
            for arm in ARMS
        }
        for task, space in spaces.items()
    }
    events: List[Dict[str, Any]] = []

    for replicate in range(reps):
        retained_global: Optional[set[str]] = None
        if global_mode:
            n_keep = max(1, int(round(float(global_fraction) * len(ids))))
            retained_global = set(
                rng.choice(np.asarray(ids), size=n_keep, replace=False)
                .astype(str)
                .tolist()
            )
        for query_index, query in enumerate(ids):
            query_og = og_of.get(query, oa.NA)
            same_available = (
                [member for member in og_members.get(query_og, []) if member != query]
                if query_og != oa.NA
                else []
            )
            if global_mode:
                retained_same = [
                    member for member in same_available if member in retained_global
                ]
            elif requested is None:
                retained_same = list(same_available)
            elif requested == 0 or not same_available:
                retained_same = []
            else:
                keep = min(requested, len(same_available))
                retained_same = sorted(
                    rng.choice(np.asarray(same_available), size=keep, replace=False)
                    .astype(str)
                    .tolist()
                )

            retained_same_set = set(retained_same)
            if global_mode:
                unbounded_donors = [
                    donor
                    for donor in ids
                    if donor != query and donor in retained_global
                ]
            else:
                unbounded_donors = [
                    donor
                    for donor in ids
                    if donor != query
                    and (
                        og_of.get(donor, oa.NA) != query_og
                        or donor in retained_same_set
                        or query_og == oa.NA
                    )
                ]
            query_hits = list(hits.get(query, []))
            unbounded_hits = _eligible_hits(query_hits, set(unbounded_donors))
            relay_hit = unbounded_hits[0] if unbounded_hits else None
            relay_og = (
                og_of.get(relay_hit.target, oa.NA) if relay_hit is not None else oa.NA
            )
            relay_donors = (
                [
                    donor
                    for donor in unbounded_donors
                    if og_of.get(donor, oa.NA) == relay_og
                ]
                if relay_og != oa.NA
                else []
            )
            arm_donors = {
                "unbounded": unbounded_donors,
                "og_bounded": retained_same,
                "relay_og_bounded": relay_donors,
            }
            arm_hits = {
                arm: _eligible_hits(query_hits, set(donors))
                for arm, donors in arm_donors.items()
            }
            best_hits = {
                arm: (eligible[0] if eligible else None)
                for arm, eligible in arm_hits.items()
            }
            for arm in ARMS:
                coverage[arm][replicate, query_index] = bool(arm_hits[arm])
                for task, space in spaces.items():
                    scores[task][arm][replicate, query_index] = _score_from_hits(
                        arm_hits[arm], index, positive[task], space.n_nodes
                    )
                    best, union = _binary_readouts(
                        arm_donors[arm],
                        best_hits[arm],
                        index,
                        positive[task],
                        space.n_nodes,
                    )
                    operational[task][arm]["best"][replicate, query_index] = best
                    operational[task][arm]["union"][replicate, query_index] = union

            q_to_r = assignments.get(query, oa.Assignment(query=query))
            global_best = best_hits["unbounded"]
            bounded_best = best_hits["og_bounded"]
            relay_bounded_best = best_hits["relay_og_bounded"]
            event: Dict[str, Any] = {
                "occupancy": occupancy,
                "replicate": replicate,
                "enzyme_id": query,
                "sequence_aliases": json.dumps(
                    list((aliases or {}).get(query, [query])), separators=(",", ":")
                ),
                "n_sequence_aliases": len((aliases or {}).get(query, [query])),
                "reference_og": query_og,
                "reference_status": q_to_r.status,
                "q_to_r_best_hit": q_to_r.best_hit,
                "q_to_r_pid": q_to_r.fident,
                "q_to_r_bits": q_to_r.bits,
                "q_to_r_og_margin": q_to_r.og_margin,
                "q_to_r_qcov": q_to_r.qcov,
                "q_to_r_tcov": q_to_r.tcov,
                "same_og_available_after_query_mask": len(same_available),
                "same_og_retained": len(retained_same),
                "occupancy_shortfall": (
                    int(
                        not global_mode
                        and requested is not None
                        and len(retained_same) < requested
                    )
                ),
                "global_retained_fraction": global_fraction,
                "global_retained_library_size": (
                    len(retained_global) if retained_global is not None else None
                ),
                "unbounded_library_size": len(unbounded_donors),
                "relay_og": relay_og,
                "mapping_concordant": int(relay_og == query_og and query_og != oa.NA),
                "unbounded_abstained": int(not arm_hits["unbounded"]),
                "bounded_abstained": int(not arm_hits["og_bounded"]),
                "relay_bounded_abstained": int(
                    not arm_hits["relay_og_bounded"]
                ),
                "unbounded_best_donor": global_best.target if global_best else "",
                "unbounded_best_pid": global_best.fident if global_best else None,
                "unbounded_best_bits": global_best.bits if global_best else None,
                "bounded_best_donor": bounded_best.target if bounded_best else "",
                "bounded_best_pid": bounded_best.fident if bounded_best else None,
                "bounded_best_bits": bounded_best.bits if bounded_best else None,
                "relay_bounded_best_donor": (
                    relay_bounded_best.target if relay_bounded_best else ""
                ),
                "relay_bounded_best_pid": (
                    relay_bounded_best.fident if relay_bounded_best else None
                ),
                "relay_bounded_best_bits": (
                    relay_bounded_best.bits if relay_bounded_best else None
                ),
                "decisive_outside_global_best": int(
                    bounded_best is not None
                    and global_best is not None
                    and og_of.get(global_best.target, oa.NA) != query_og
                ),
            }
            for task, space in spaces.items():
                event[f"truth_{task}"] = _json_nodes(
                    positive[task][query_index], space.node_names
                )
                for arm in ARMS:
                    for rule in OPERATIONAL_RULES:
                        predicted = np.flatnonzero(
                            operational[task][arm][rule][replicate, query_index]
                        )
                        event[f"{arm}_{rule}_prediction_{task}"] = _json_nodes(
                            predicted.tolist(), space.node_names
                        )
            events.append(event)

    return ScenarioResult(
        occupancy=occupancy,
        n_replicates=reps,
        events=events,
        scores=scores,
        coverage=coverage,
        operational=operational,
    )


def _annotation_variation(
    Y_true: np.ndarray,
    scores: np.ndarray,
    columns: Sequence[int],
    coverage: np.ndarray,
    *,
    node_names: Sequence[str],
    include_hierarchical: bool = False,
    rows: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    reports = [
        score_matrix_metric_suite(
            Y_true,
            scores[r],
            columns,
            rows=rows,
            coverage=coverage[r],
            node_names=node_names,
            include_resolution_metrics=not include_hierarchical,
            include_hierarchical=include_hierarchical,
        )
        for r in range(scores.shape[0])
    ]
    return _summarize_variation(reports)


def _conditional_annotation_variation(
    Y_true: np.ndarray,
    scores: np.ndarray,
    columns: Sequence[int],
    coverage: np.ndarray,
    *,
    node_names: Sequence[str],
) -> Dict[str, Any]:
    """Metric variation among calls, keeping abstention as a separate coverage."""
    reports: List[Dict[str, float]] = []
    n_covered: List[int] = []
    for replicate in range(scores.shape[0]):
        rows = np.flatnonzero(coverage[replicate])
        n_covered.append(int(rows.size))
        if rows.size == 0:
            continue
        reports.append(
            score_matrix_metric_suite(
                Y_true,
                scores[replicate],
                columns,
                rows=rows,
                coverage=coverage[replicate],
                node_names=node_names,
            )
        )
    summary = _summarize_variation(reports)
    summary["conditioning"] = "rows with at least one aligned eligible donor"
    summary["n_covered_per_replicate"] = {
        "min": min(n_covered) if n_covered else 0,
        "max": max(n_covered) if n_covered else 0,
        "mean": float(np.mean(n_covered)) if n_covered else 0.0,
    }
    return summary


def _summarize_variation(
    reports: Sequence[Dict[str, float]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_replicates": len(reports), "metrics": {}}
    for key in sorted({key for report in reports for key in report}):
        values = np.asarray(
            [report.get(key, np.nan) for report in reports], dtype=float
        )
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        out["metrics"][key] = {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
            "p025": float(np.percentile(values, 2.5)),
            "p975": float(np.percentile(values, 97.5)),
        }
    return out


def _per_node_variation(
    Y_true: np.ndarray,
    scores: np.ndarray,
    columns: Sequence[int],
    node_names: Sequence[str],
) -> Dict[str, Any]:
    """Per-node AP/prevalence and supplemental AUROC across mask replicates."""
    out: Dict[str, Any] = {}
    for column in columns:
        reports = [
            node_metrics(Y_true[:, column], scores[r, :, column])
            for r in range(scores.shape[0])
        ]
        node: Dict[str, Any] = {
            "positives": reports[0]["positives"],
            "negatives": reports[0]["negatives"],
            "prevalence": reports[0]["prevalence"],
            "aupr_baseline": reports[0]["aupr_baseline"],
            "n_sparsity_replicates": len(reports),
        }
        for metric in ("aupr", "auroc"):
            values = np.asarray(
                [report.get(metric, np.nan) for report in reports], dtype=float
            )
            values = values[np.isfinite(values)]
            node[metric] = (
                {
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
                if values.size
                else None
            )
        out[node_names[column]] = node
    return out


def functional_mapping_recovery(
    mapping_rows: Sequence[Dict[str, Any]],
    scenario: ScenarioResult,
    spaces: Mapping[str, LabelSpace],
) -> Dict[str, Any]:
    """Functional recovery in reference/relay concordance strata.

    The full-library scenario is used so the mapping comparison is not
    confounded by an arbitrary finite retained donor set.  Continuous transfer
    remains the primary readout; bounded and unbounded arms use the same hit
    table as everywhere else.
    """
    both_assigned = np.asarray(
        [
            row["reference_og"] != oa.NA and row["relay_og"] != oa.NA
            for row in mapping_rows
        ],
        dtype=bool,
    )
    concordant = np.asarray(
        [bool(row["route_concordant"]) for row in mapping_rows], dtype=bool
    )
    strata = {
        "both_routes_assigned": both_assigned,
        "mapping_concordant": both_assigned & concordant,
        "mapping_discordant": both_assigned & ~concordant,
    }
    out: Dict[str, Any] = {}
    for stratum, mask in strata.items():
        rows = np.flatnonzero(mask)
        stratum_report: Dict[str, Any] = {"n_queries": int(rows.size), "tasks": {}}
        for task, space in spaces.items():
            endpoints: Dict[str, Any] = {}
            for level, columns in _level_columns(space, task).items():
                if not columns or not rows.size:
                    endpoints[level] = {"n_queries": int(rows.size)}
                    continue
                endpoints[level] = {
                    arm: _annotation_variation(
                        space.Y,
                        scenario.scores[task][arm],
                        columns,
                        scenario.coverage[arm],
                        node_names=space.node_names,
                        rows=rows,
                    )
                    for arm in PRIMARY_ARMS
                }
            stratum_report["tasks"][task] = {"endpoints": endpoints}
        out[stratum] = stratum_report
    return out


def _name_bootstrap_columns(
    report: Dict[str, Any], node_names: Sequence[str]
) -> Dict[str, Any]:
    """Replace internal column indices with stable, readable node names."""
    report["observed_nodes"] = [
        node_names[j] for j in report.pop("observed_columns")
    ]
    report["excluded_incomplete_nodes"] = [
        node_names[j] for j in report.pop("excluded_incomplete_columns")
    ]
    if "macro_degeneracy" in report:
        report["macro_degeneracy"]["node_retention"] = {
            node_names[int(j)]: value
            for j, value in report["macro_degeneracy"]["node_retention"].items()
        }
    return report


def evaluate_mapping_route_contrast(
    scenario: ScenarioResult,
    spaces: Mapping[str, LabelSpace],
    groups: np.ndarray,
    *,
    n_group_boot: int,
    alpha: float,
    seed: int,
    k_values: Sequence[int],
    bootstrap_jobs: int = 1,
) -> Dict[str, Any]:
    """Direct paired reference-anchored versus characterized-relay contrast.

    Both arms use the full surviving characterized library and the identical
    q-to-C hit table.  They differ only in whether the reference-anchored query
    OG or the nearest characterized donor's reference-anchored OG bounds donor
    eligibility.  Results are given over all queries and over the common-call
    subset so coverage and conditional routing quality remain distinguishable.
    """
    if scenario.occupancy != "all" or scenario.n_replicates != 1:
        raise ValueError("mapping-route contrast requires deterministic occupancy=all")

    ref_arm = "og_bounded"
    relay_arm = "relay_og_bounded"
    common = scenario.coverage[ref_arm][0] & scenario.coverage[relay_arm][0]
    strata = {
        "all_queries": np.ones(common.shape[0], dtype=bool),
        "both_routes_covered": common,
    }
    out: Dict[str, Any] = {
        "arm_a": ref_arm,
        "arm_b": relay_arm,
        "matched_design": (
            "same query masks, retained characterized library, q-to-C hit table, "
            "label scoring, rows, and truth; only the query-OG route differs"
        ),
        "coverage": {
            ref_arm: float(np.mean(scenario.coverage[ref_arm][0])),
            relay_arm: float(np.mean(scenario.coverage[relay_arm][0])),
            "difference_reference_minus_relay": float(
                np.mean(scenario.coverage[ref_arm][0])
                - np.mean(scenario.coverage[relay_arm][0])
            ),
            "n_both_covered": int(np.sum(common)),
        },
        "strata": {},
    }
    for stratum, mask in strata.items():
        rows = np.flatnonzero(mask)
        stratum_report: Dict[str, Any] = {
            "n_queries": int(rows.size),
            "tasks": {},
        }
        for task, space in spaces.items():
            endpoints: Dict[str, Any] = {}
            for level, columns in _level_columns(space, task).items():
                if not columns or not rows.size:
                    endpoints[level] = {"n_queries": int(rows.size)}
                    continue
                bootstrap = group_bootstrap_metrics(
                    space.Y[rows],
                    scenario.scores[task][ref_arm][:, rows, :],
                    groups[rows],
                    columns,
                    Y_score_b=scenario.scores[task][relay_arm][:, rows, :],
                    coverage_a=scenario.coverage[ref_arm][:, rows],
                    coverage_b=scenario.coverage[relay_arm][:, rows],
                    node_names=space.node_names,
                    k_values=k_values,
                    n_boot=n_group_boot,
                    alpha=alpha,
                    random_state=seed,
                    n_jobs=bootstrap_jobs,
                )
                endpoints[level] = _name_bootstrap_columns(
                    bootstrap, space.node_names
                )
            stratum_report["tasks"][task] = {"endpoints": endpoints}
        out["strata"][stratum] = stratum_report
    return out


def evaluate_scenario(
    scenario: ScenarioResult,
    spaces: Mapping[str, LabelSpace],
    groups: np.ndarray,
    *,
    n_group_boot: int,
    alpha: float,
    seed: int,
    k_values: Sequence[int],
    bootstrap_jobs: int = 1,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "occupancy": scenario.occupancy,
        "n_sparsity_replicates": scenario.n_replicates,
        "arm_a": "og_bounded",
        "arm_b": "unbounded",
        "tasks": {},
    }
    for task, space in spaces.items():
        task_report: Dict[str, Any] = {"endpoints": {}}
        for level, columns in _level_columns(space, task).items():
            if not columns:
                continue
            bootstrap = group_bootstrap_metrics(
                space.Y,
                scenario.scores[task]["og_bounded"],
                groups,
                columns,
                Y_score_b=scenario.scores[task]["unbounded"],
                coverage_a=scenario.coverage["og_bounded"],
                coverage_b=scenario.coverage["unbounded"],
                node_names=space.node_names,
                k_values=k_values,
                n_boot=n_group_boot,
                alpha=alpha,
                random_state=seed,
                n_jobs=bootstrap_jobs,
            )
            bootstrap["observed_nodes"] = [
                space.node_names[j] for j in bootstrap.pop("observed_columns")
            ]
            bootstrap["excluded_incomplete_nodes"] = [
                space.node_names[j]
                for j in bootstrap.pop("excluded_incomplete_columns")
            ]
            if "macro_degeneracy" in bootstrap:
                bootstrap["macro_degeneracy"]["node_retention"] = {
                    space.node_names[int(j)]: value
                    for j, value in bootstrap["macro_degeneracy"]
                    ["node_retention"].items()
                }
            conditional_bootstrap: Dict[str, Any] = {}
            for arm in PRIMARY_ARMS:
                conditional = group_bootstrap_metrics(
                    space.Y,
                    scenario.scores[task][arm],
                    groups,
                    columns,
                    coverage_a=scenario.coverage[arm],
                    node_names=space.node_names,
                    k_values=k_values,
                    condition_on_coverage=True,
                    n_boot=n_group_boot,
                    alpha=alpha,
                    random_state=seed,
                    n_jobs=bootstrap_jobs,
                )
                conditional["observed_nodes"] = [
                    space.node_names[j]
                    for j in conditional.pop("observed_columns")
                ]
                conditional["excluded_incomplete_nodes"] = [
                    space.node_names[j]
                    for j in conditional.pop("excluded_incomplete_columns")
                ]
                if "macro_degeneracy" in conditional:
                    conditional["macro_degeneracy"]["node_retention"] = {
                        space.node_names[int(j)]: value
                        for j, value in conditional["macro_degeneracy"]
                        ["node_retention"].items()
                    }
                conditional_bootstrap[arm] = conditional
            task_report["endpoints"][level] = {
                "status": (
                    "co_primary"
                    if task == "acceptor" and level in ("class", "superclass")
                    else "secondary"
                    if task == "acceptor"
                    else "separate_task"
                ),
                "annotation_variation": {
                    arm: _annotation_variation(
                        space.Y,
                        scenario.scores[task][arm],
                        columns,
                        scenario.coverage[arm],
                        node_names=space.node_names,
                    )
                    for arm in PRIMARY_ARMS
                },
                "per_node": {
                    arm: _per_node_variation(
                        space.Y,
                        scenario.scores[task][arm],
                        columns,
                        space.node_names,
                    )
                    for arm in PRIMARY_ARMS
                },
                "conditional_on_aligned_donor": {
                    arm: _conditional_annotation_variation(
                        space.Y,
                        scenario.scores[task][arm],
                        columns,
                        scenario.coverage[arm],
                        node_names=space.node_names,
                    )
                    for arm in PRIMARY_ARMS
                },
                "conditional_group_bootstrap": conditional_bootstrap,
                "group_bootstrap": bootstrap,
                "operational": {
                    arm: {
                        rule: _annotation_variation(
                            space.Y,
                            scenario.operational[task][arm][rule].astype(float),
                            columns,
                            scenario.coverage[arm],
                            node_names=space.node_names,
                        )
                        for rule in OPERATIONAL_RULES
                    }
                    for arm in PRIMARY_ARMS
                },
            }

        if task == "acceptor":
            columns = list(range(space.n_nodes))
            hierarchy = group_bootstrap_metrics(
                space.Y,
                scenario.scores[task]["og_bounded"],
                groups,
                columns,
                Y_score_b=scenario.scores[task]["unbounded"],
                coverage_a=scenario.coverage["og_bounded"],
                coverage_b=scenario.coverage["unbounded"],
                node_names=space.node_names,
                include_resolution_metrics=False,
                include_hierarchical=True,
                n_boot=n_group_boot,
                alpha=alpha,
                random_state=seed,
                n_jobs=bootstrap_jobs,
            )
            hierarchy["observed_nodes"] = [
                space.node_names[j] for j in hierarchy.pop("observed_columns")
            ]
            hierarchy["excluded_incomplete_nodes"] = [
                space.node_names[j]
                for j in hierarchy.pop("excluded_incomplete_columns")
            ]
            task_report["hierarchical"] = hierarchy
            task_report["hierarchy_policy"] = {
                "metric": "Kiritchenko-style hierarchical precision/recall/F1",
                "threshold": 0.5,
                "aggregation": "micro over enzyme-node set membership",
                "root_handling": "no synthetic root node added",
                "ambiguous_edge_policy": (
                    "no propagation across conditional multi-parent edges"
                ),
                "ontology": {
                    "path": "data/reference/npclassifier_schema.json",
                    "sha256": sha256_file(
                        REPO_ROOT / "data/reference/npclassifier_schema.json"
                    ),
                },
            }
        report["tasks"][task] = task_report
    return report


def _write_events(rows: Sequence[Dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with gzip.open(path, "wt", encoding="utf-8"):
            pass
        return path
    fieldnames = list(rows[0])
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def mapping_report(
    enzyme_ids: Sequence[str],
    assignments: Mapping[str, oa.Assignment],
    og_of: Mapping[str, str],
    hits: Mapping[str, Sequence[oa.Hit]],
    snapshot_og: Optional[Mapping[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for query in enzyme_ids:
        assignment = assignments.get(query, oa.Assignment(query=query))
        best_c = next(iter(hits.get(query, [])), None)
        relay_og = og_of.get(best_c.target, oa.NA) if best_c else oa.NA
        reference_og = og_of.get(query, oa.NA)
        rows.append(
            {
                "enzyme_id": query,
                "reference_og": reference_og,
                "reference_status": assignment.status,
                "q_to_r_best_hit": assignment.best_hit,
                "q_to_r_pid": assignment.fident,
                "q_to_r_bits": assignment.bits,
                "q_to_r_og_margin": assignment.og_margin,
                "q_to_r_qcov": assignment.qcov,
                "q_to_r_tcov": assignment.tcov,
                "q_to_c_best_hit": best_c.target if best_c else "",
                "q_to_c_pid": best_c.fident if best_c else None,
                "q_to_c_bits": best_c.bits if best_c else None,
                "q_to_c_qcov": best_c.qcov if best_c else None,
                "q_to_c_tcov": best_c.tcov if best_c else None,
                "relay_og": relay_og,
                "route_concordant": int(
                    reference_og != oa.NA and relay_og == reference_og
                ),
                "snapshot_og": (
                    snapshot_og.get(query, oa.NA) if snapshot_og is not None else ""
                ),
                "snapshot_concordant": (
                    int(snapshot_og.get(query, oa.NA) == reference_og)
                    if snapshot_og is not None
                    else ""
                ),
            }
        )

    assigned = [row for row in rows if row["reference_og"] != oa.NA]
    relay_scored = [row for row in assigned if row["relay_og"] != oa.NA]
    summary = {
        "n_queries": len(rows),
        "reference_assignment_coverage": len(assigned) / len(rows) if rows else 0.0,
        "relay_assignment_coverage": len(relay_scored) / len(rows) if rows else 0.0,
        "route_concordance_where_both_assigned": (
            sum(row["route_concordant"] for row in relay_scored) / len(relay_scored)
            if relay_scored
            else None
        ),
        "n_route_discordant": sum(
            not bool(row["route_concordant"]) for row in relay_scored
        ),
        "reference_status_counts": dict(
            sorted(
                {
                    status: sum(row["reference_status"] == status for row in rows)
                    for status in {row["reference_status"] for row in rows}
                }.items()
            )
        ),
        "n_best_reference_hit_unassigned": sum(
            row["reference_status"] == "best_hit_unassigned" for row in rows
        ),
    }
    for field, bands in (
        ("q_to_r_pid", ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))),
        ("q_to_c_pid", ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))),
        ("q_to_r_qcov", ((0.0, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01))),
        ("q_to_r_tcov", ((0.0, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01))),
        ("q_to_c_qcov", ((0.0, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01))),
        ("q_to_c_tcov", ((0.0, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01))),
        ("q_to_r_og_margin", ((-np.inf, 10), (10, 50), (50, 200), (200, np.inf))),
    ):
        summary[f"route_concordance_by_{field}"] = {}
        for low, high in bands:
            members = [
                row
                for row in relay_scored
                if row[field] is not None and low <= float(row[field]) < high
            ]
            label = f"[{low},{high})"
            summary[f"route_concordance_by_{field}"][label] = {
                "n": len(members),
                "concordance": (
                    sum(row["route_concordant"] for row in members) / len(members)
                    if members
                    else None
                ),
            }
    return rows, summary


def _snapshot_og_map(path: Optional[Path]) -> Optional[Dict[str, str]]:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {
        enzyme: str(record.get("OG") or oa.NA)
        for enzyme, record in payload.get("og_map", {}).items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched OG-bounded versus unbounded sparsity evaluation."
    )
    parser.add_argument("--enz-db", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--reference-fasta", type=Path, required=True)
    parser.add_argument("--orthogroups", type=Path, required=True)
    parser.add_argument(
        "--assignment-tsv",
        type=Path,
        help="Reuse q->R assignments with evidence; otherwise rerun the search.",
    )
    parser.add_argument(
        "--og-json",
        type=Path,
        help="Optional historical snapshot used only for a concordance check.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--occupancies",
        type=parse_occupancies,
        default=list(DEFAULT_OCCUPANCIES),
        help="Comma-separated same-OG donor counts (default: 0,1,2,3,5,all).",
    )
    parser.add_argument("--n-replicates", type=int, default=100)
    parser.add_argument(
        "--global-fractions",
        type=parse_fractions,
        default=[0.25, 0.5, 0.75],
        help=(
            "Comma-separated deployment-like retained library fractions; "
            "pass an empty string to disable."
        ),
    )
    parser.add_argument("--n-group-boot", type=int, default=1000)
    parser.add_argument(
        "--route-contrast-only",
        action="store_true",
        help=(
            "Compute only the deterministic full-library reference-versus-relay "
            "routing contrast; requires --occupancies all and no global fractions."
        ),
    )
    parser.add_argument(
        "--bootstrap-jobs",
        type=int,
        default=1,
        help="parallel workers for independent group-bootstrap draws",
    )
    parser.add_argument("--bootstrap-alpha", type=float, default=0.05)
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--person", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_replicates < 1 or args.n_group_boot < 1:
        raise SystemExit("replicate and group-bootstrap counts must be positive")
    if args.route_contrast_only and (
        args.occupancies != ["all"] or args.global_fractions
    ):
        raise SystemExit(
            "--route-contrast-only requires --occupancies all "
            "--global-fractions ''"
        )

    dataset = load_dataset(args.enz_db, args.fasta, apply_floor=False)
    units = collapse_sequence_units(dataset)
    spaces = units.spaces
    print(
        f"collapsed {dataset.n} enzyme records to {units.n} exact-sequence "
        "masking units",
        flush=True,
    )
    table = oa.load_orthogroup_table(args.orthogroups)
    reference_params = oa.SearchParams(
        backend="mmseqs",
        threads=args.threads,
    )
    transfer_params = oa.SearchParams(
        backend="mmseqs",
        max_seqs=max(1000, units.n + 1),
        threads=args.threads,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.assignment_tsv:
        alias_assignments = load_assignment_tsv(
            args.assignment_tsv, dataset.enzyme_ids
        )
        assignments = collapse_assignments(units, alias_assignments)
        assignment_source = str(args.assignment_tsv)
    else:
        references = oa.read_fasta(args.reference_fasta)
        assignments = oa.assign_orthogroups(
            units.sequences,
            references,
            table.og_of,
            reference_params,
            exclude_self=True,
        )
        assignment_source = "recomputed_q_to_reference"
    write_rows_tsv(
        [
            {
                **assignments[eid].to_row(),
                "sequence_aliases": json.dumps(units.aliases[eid], separators=(",", ":")),
                "n_sequence_aliases": len(units.aliases[eid]),
            }
            for eid in units.enzyme_ids
        ],
        args.output_dir / "reference_assignments.tsv",
    )
    og_of = {
        eid: (
            assignments[eid].orthogroup
            if assignments[eid].status == "ok"
            else oa.NA
        )
        for eid in units.enzyme_ids
    }

    print("building the single matched q->C MMseqs2 hit table", flush=True)
    hits = oa.search(
        units.sequences,
        units.sequences,
        transfer_params,
        exclude_self=True,
    )
    write_hit_table(hits, args.output_dir / "characterized_hits.tsv")

    snapshot = _snapshot_og_map(args.og_json)
    map_rows, map_summary = mapping_report(
        units.enzyme_ids, assignments, og_of, hits, snapshot
    )
    write_rows_tsv(map_rows, args.output_dir / "mapping_routes.tsv")
    write_json(map_summary, args.output_dir / "mapping_summary.json")

    groups = _groups_from_ogs(units.enzyme_ids, og_of)
    scenarios: List[ScenarioResult] = []
    reports: Dict[str, Any] = {}
    for occupancy in args.occupancies:
        print(f"simulating occupancy={occupancy}", flush=True)
        scenario = simulate_occupancy(
            occupancy,
            units.enzyme_ids,
            og_of,
            assignments,
            hits,
            spaces,
            n_replicates=args.n_replicates,
            seed=args.seed,
            aliases=units.aliases,
        )
        scenarios.append(scenario)
        if not args.route_contrast_only:
            reports[occupancy] = evaluate_scenario(
                scenario,
                spaces,
                groups,
                n_group_boot=args.n_group_boot,
                alpha=args.bootstrap_alpha,
                seed=args.seed,
                k_values=args.k_values,
                bootstrap_jobs=args.bootstrap_jobs,
            )
    for fraction in args.global_fractions:
        name = f"global_{fraction:g}"
        print(f"simulating retained library fraction={fraction:g}", flush=True)
        scenario = simulate_occupancy(
            name,
            units.enzyme_ids,
            og_of,
            assignments,
            hits,
            spaces,
            n_replicates=args.n_replicates,
            seed=args.seed,
            global_fraction=float(fraction),
            aliases=units.aliases,
        )
        scenarios.append(scenario)
        reports[name] = evaluate_scenario(
            scenario,
            spaces,
            groups,
            n_group_boot=args.n_group_boot,
            alpha=args.bootstrap_alpha,
            seed=args.seed,
            k_values=args.k_values,
            bootstrap_jobs=args.bootstrap_jobs,
        )

    full_scenario = next(
        (scenario for scenario in scenarios if scenario.occupancy == "all"), None
    )
    if full_scenario is None:
        full_scenario = simulate_occupancy(
            "all",
            units.enzyme_ids,
            og_of,
            assignments,
            hits,
            spaces,
            n_replicates=1,
            seed=args.seed,
            aliases=units.aliases,
        )
    map_summary["functional_recovery"] = functional_mapping_recovery(
        map_rows, full_scenario, spaces
    )
    map_summary["direct_functional_route_contrast"] = (
        evaluate_mapping_route_contrast(
            full_scenario,
            spaces,
            groups,
            n_group_boot=args.n_group_boot,
            alpha=args.bootstrap_alpha,
            seed=args.seed,
            k_values=args.k_values,
            bootstrap_jobs=args.bootstrap_jobs,
        )
    )
    write_json(map_summary, args.output_dir / "mapping_summary.json")

    all_events = [event for scenario in scenarios for event in scenario.events]
    _write_events(all_events, args.output_dir / "sparsity_events.tsv.gz")

    event_query_index: List[int] = []
    event_scenario: List[str] = []
    event_replicate: List[int] = []
    for scenario in scenarios:
        for replicate in range(scenario.n_replicates):
            for query_index in range(units.n):
                event_query_index.append(query_index)
                event_scenario.append(scenario.occupancy)
                event_replicate.append(replicate)
    arrays: Dict[str, Any] = {
        # Keep metadata as ordinary Unicode arrays so consumers can load the
        # archive with allow_pickle=False.
        "enzyme_ids": np.asarray(units.enzyme_ids, dtype=str),
        "sequence_aliases": np.asarray(
            [json.dumps(units.aliases[e], separators=(",", ":")) for e in units.enzyme_ids],
            dtype=str,
        ),
        "reference_og": np.asarray([og_of[e] for e in units.enzyme_ids], dtype=str),
        "event_query_index": np.asarray(event_query_index, dtype=np.int32),
        "event_scenario": np.asarray(event_scenario, dtype=str),
        "event_replicate": np.asarray(event_replicate, dtype=np.int32),
    }
    for task, space in spaces.items():
        arrays[f"{task}_node_names"] = np.asarray(space.node_names, dtype=str)
        arrays[f"{task}_y_true"] = space.Y.astype(np.uint8)
        for arm in ARMS:
            arrays[f"{task}_{arm}_score"] = np.concatenate(
                [scenario.scores[task][arm] for scenario in scenarios], axis=0
            ).reshape(-1, space.n_nodes)
            for rule in OPERATIONAL_RULES:
                arrays[f"{task}_{arm}_{rule}"] = np.concatenate(
                    [scenario.operational[task][arm][rule] for scenario in scenarios],
                    axis=0,
                ).reshape(-1, space.n_nodes)
    for arm in ARMS:
        arrays[f"{arm}_coverage"] = np.concatenate(
            [scenario.coverage[arm] for scenario in scenarios], axis=0
        ).reshape(-1)
    np.savez_compressed(args.output_dir / "sparsity_predictions.npz", **arrays)

    report_payload = {
        "charter": "code/orthology/methods.md and code/ml/methods.md",
        "matched_contrast": (
            "one q-to-C hit table and one labelwise nearest-positive rule; arms "
            "differ only in OG donor eligibility"
        ),
        "matched_mapping_route_contrast": (
            "reference-anchored and characterized-relay OG-bounded arms share "
            "the full masked characterized library and differ only in which "
            "route supplies the query OG"
        ),
        "co_primary_acceptor_levels": ["class", "superclass"],
        "secondary_acceptor_levels": ["pathway"],
        "donor": "separate task",
        "assignment_source": assignment_source,
        "mapping": map_summary,
        "scenarios": reports,
    }
    write_json(report_payload, args.output_dir / "sparsity_report.json")

    manifest = Manifest(
        config={
            "analysis": "charter_sparse_annotation_transfer",
            "enz_db": str(args.enz_db),
            "fasta": str(args.fasta),
            "reference_fasta": str(args.reference_fasta),
            "orthogroups": str(args.orthogroups),
            "assignment_tsv": str(args.assignment_tsv) if args.assignment_tsv else None,
            "og_json": str(args.og_json) if args.og_json else None,
            "occupancies": args.occupancies,
            "global_fractions": args.global_fractions,
            "n_replicates": args.n_replicates,
            "n_group_boot": args.n_group_boot,
            "route_contrast_only": args.route_contrast_only,
            "bootstrap_alpha": args.bootstrap_alpha,
            "k_values": args.k_values,
            "seed": args.seed,
            "reference_assignment_search": reference_params.to_dict(),
            "matched_transfer_search": transfer_params.to_dict(),
        },
        extra={
            "person": args.person,
            "dataset": dataset.provenance(),
            "sequence_units": {
                "n_enzyme_records": dataset.n,
                "n_unique_sequences": units.n,
                "n_multi_alias_units": sum(
                    len(aliases) > 1 for aliases in units.aliases.values()
                ),
                "masking_rule": (
                    "all enzyme aliases and their unioned labels are removed "
                    "together for an exact sequence query"
                ),
            },
            "assignment": oa.assignment_summary(assignments),
            "reference_search_provenance": oa.provenance(reference_params),
            "transfer_search_provenance": oa.provenance(transfer_params),
            "mapping_summary": map_summary,
        },
    )
    write_json(manifest.to_dict(), args.output_dir / "manifest.json")
    print(f"wrote charter sparsity evaluation to {args.output_dir}")


if __name__ == "__main__":
    main()
