#!/usr/bin/env python3
"""
data.py

Database load and label-space construction for the FuncPred-AI classifier.

Design points that the evaluation depends on (documented in
``code/ml/methods.md``):

- D1  The DB is loaded from a pinned, versioned snapshot and its content hash is
      recorded. An unpinned load is refused.
- D2  No label merging. The label space comes from NPClassifier directly.
- D3  One multi-label indicator matrix spanning all three ontology levels at
      once, not three per-level matrices.
- D7  Two declared tasks -- donor type and acceptor class -- built separately and
      never aggregated.

The acceptor label space is ancestor-closed: an enzyme positive for a node is
positive for every ancestor of that node. On v8 this holds already in the source
annotations, so it is enforced as an assertion rather than applied as a
transform (see hierarchy.py).

The configurable positive-count floor remains for legacy and exploratory paths.
Primary grouped evaluation builds the complete observed label space and instead
applies the minimum trainability rule in :func:`apply_group_support_floor`:
positive and negative examples must each span at least two evaluation groups.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from hierarchy import (
    LEVEL_ORDER,
    LEVELS,
    RESULT_KEYS,
    ClosureReport,
    NPClassifierHierarchy,
    node_key,
    split_node_key,
)

import holdout as holdout_module  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIN_POSITIVES = 5

# Donor type is a binary task over these two compound flags.
DONOR_LABELS = ("aromatic", "aliphatic")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_file_sha256(
    path: Path | str,
    expected_sha256: str,
    *,
    label: str = "input",
) -> str:
    """Require a scientific input to match its config-pinned content hash."""
    path = Path(path)
    expected = str(expected_sha256 or "").strip().lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError(f"{label} requires a full lowercase SHA256 pin; got {expected!r}.")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(
            f"{label} snapshot mismatch for {path}: observed {observed}, "
            f"expected {expected}. Regenerate the artifact from the corrected "
            "database; do not reuse persisted labels from another snapshot."
        )
    return observed


@dataclass
class LabelSpace:
    """A multi-label indicator matrix plus the ontology structure over its columns.

    ``Y[i, j]`` is 1 when enzyme ``i`` is annotated for node ``j``.

    ``descendants`` is restricted to unambiguous ontology edges and is used for
    hierarchy-coherence diagnostics and metric-only ancestor expansion.
    Hierarchical metrics use ``Y`` itself for truth -- the true label set is
    already ancestor-closed, so a conditional edge can never award credit.
    """

    node_names: List[str]
    Y: np.ndarray
    levels: List[str]
    descendants: Dict[str, Set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.Y.shape[1] != len(self.node_names):
            raise ValueError("Y width does not match node_names.")
        if len(self.levels) != len(self.node_names):
            raise ValueError("levels length does not match node_names.")

    @property
    def n_samples(self) -> int:
        return int(self.Y.shape[0])

    @property
    def n_nodes(self) -> int:
        return len(self.node_names)

    def positives(self) -> np.ndarray:
        return self.Y.sum(axis=0).astype(int)

    def index_of(self, name: str) -> int:
        return self.node_names.index(name)

    def subset_rows(self, indices: Sequence[int]) -> "LabelSpace":
        return LabelSpace(
            node_names=list(self.node_names),
            Y=self.Y[np.asarray(indices, dtype=int)],
            levels=list(self.levels),
            descendants=dict(self.descendants),
        )

    def level_mask(self, level: str) -> np.ndarray:
        return np.array([lv == level for lv in self.levels], dtype=bool)

    def true_sets(self) -> List[Set[str]]:
        """Ancestor-closed true label set per enzyme, for hierarchical metrics."""
        return [
            {self.node_names[j] for j in np.flatnonzero(row)} for row in self.Y
        ]


@dataclass
class FloorReport:
    """Which nodes survived the positive-example floor, and why the rest did not."""

    min_positives: int
    kept: List[Dict[str, Any]] = field(default_factory=list)
    dropped: List[Dict[str, Any]] = field(default_factory=list)

    def to_rows(self) -> List[Dict[str, Any]]:
        return [*self.kept, *self.dropped]

    def summary(self) -> Dict[str, Any]:
        by_level: Dict[str, Dict[str, int]] = {}
        for row in self.to_rows():
            entry = by_level.setdefault(row["level"], {"kept": 0, "dropped": 0})
            entry["kept" if row["kept"] else "dropped"] += 1
        return {"min_positives": self.min_positives, "by_level": by_level}


@dataclass
class GroupSupportReport:
    """A pre-fit declaration of which nodes are estimable on grouped folds.

    A positive-example count is not enough for leave-one-group-out evaluation:
    ten positives confined to one biological group still leave a single-class
    training set when that group is held out.  This report therefore counts the
    independent evaluation groups supporting each class and fixes the node set
    before any model is fitted.
    """

    min_positive_groups: int
    min_negative_groups: int
    kept: List[Dict[str, Any]] = field(default_factory=list)
    dropped: List[Dict[str, Any]] = field(default_factory=list)

    def to_rows(self) -> List[Dict[str, Any]]:
        return [*self.kept, *self.dropped]

    def summary(self) -> Dict[str, Any]:
        by_level: Dict[str, Dict[str, int]] = {}
        for row in self.to_rows():
            entry = by_level.setdefault(row["level"], {"kept": 0, "dropped": 0})
            entry["kept" if row["kept"] else "dropped"] += 1
        return {
            "min_positive_groups": self.min_positive_groups,
            "min_negative_groups": self.min_negative_groups,
            "n_kept": len(self.kept),
            "n_dropped": len(self.dropped),
            "by_level": by_level,
            "dropped_nodes": [row["node"] for row in self.dropped],
        }


@dataclass
class Dataset:
    """Everything downstream needs, with provenance attached."""

    enzyme_ids: List[str]
    sequences: Dict[str, str]
    acceptor: LabelSpace
    donor: LabelSpace
    db_path: str
    db_sha256: str
    db_version: str
    closure: ClosureReport
    acceptor_floor: Optional[FloorReport] = None
    donor_floor: Optional[FloorReport] = None
    orthogroups: Optional[List[str]] = None
    holdout_mode: str = "exclude"
    holdout_ids: List[str] = field(default_factory=list)
    holdout_sequences: Dict[str, str] = field(default_factory=dict)
    holdout_acceptor: Optional[LabelSpace] = None
    holdout_donor: Optional[LabelSpace] = None
    holdout_ambiguous_ids: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.enzyme_ids)

    @property
    def n_holdout(self) -> int:
        return len(self.holdout_ids)

    def holdout_task(self, name: str) -> LabelSpace:
        space = self.holdout_acceptor if name == "acceptor" else self.holdout_donor
        if space is None:
            raise ValueError(
                f"No held-out partition for task {name!r}. This dataset was loaded "
                f"with holdout={self.holdout_mode!r}."
            )
        return space

    def task(self, name: str) -> LabelSpace:
        if name == "acceptor":
            return self.acceptor
        if name == "donor":
            return self.donor
        raise ValueError(
            f"Unknown task {name!r}. The two declared tasks are 'donor' and "
            "'acceptor'; they are reported separately and never aggregated."
        )

    def provenance(self) -> Dict[str, Any]:
        return {
            "db_path": self.db_path,
            "db_sha256": self.db_sha256,
            "db_version": self.db_version,
            "n_enzymes": self.n,
            "closure": self.closure.summary(),
            "acceptor_nodes": self.acceptor.n_nodes,
            "donor_nodes": self.donor.n_nodes,
            "acceptor_floor": (
                self.acceptor_floor.summary() if self.acceptor_floor else None
            ),
            "holdout": {
                "mode": self.holdout_mode,
                "n_holdout": self.n_holdout,
                "holdout_ids": list(self.holdout_ids),
                "train_mixed_ids": list(self.holdout_ambiguous_ids),
                "rule": (
                    "every publication reporting any activity of the enzyme "
                    "appeared on or after the Crossref-verified literature "
                    "cutoff; see data/ml/holdout_partition.json (same artifact "
                    "as FP_OG)"
                ),
            },
        }


# -- loading -------------------------------------------------------------


def load_database(path: Path | str) -> Tuple[Dict[str, Any], str]:
    """Load a pinned FuncZymeDB JSON snapshot and return it with its content hash.

    D1: an unpinned path is refused. The version must be legible from the
    filename so every run manifest names the snapshot it used.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Database snapshot not found: {path}")
    if "v" not in path.stem.lower():
        raise ValueError(
            f"Refusing to load an unversioned database snapshot: {path.name}. "
            "Every reported number must name the DB version it came from."
        )
    with open(path, "r", encoding="utf-8") as handle:
        db = json.load(handle)
    for key in ("enzymes", "compounds", "reactions"):
        if key not in db:
            raise ValueError(f"Database snapshot missing required section {key!r}.")
    return db, sha256_file(path)


def parse_db_version(path: Path | str) -> str:
    stem = Path(path).stem
    token = stem.split(".")[0]
    return token


def load_fasta(path: Path | str) -> Dict[str, str]:
    """Minimal FASTA reader keyed on the first whitespace-delimited header token."""
    sequences: Dict[str, str] = {}
    current: Optional[str] = None
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if current is not None:
                    sequences[current] = "".join(chunks)
                current = line[1:].split()[0]
                chunks = []
            elif current is not None:
                chunks.append(line.strip())
    if current is not None:
        sequences[current] = "".join(chunks)
    return sequences


# -- label construction --------------------------------------------------


def _acceptor_annotations(
    db: Dict[str, Any], enzyme_ids: Sequence[str]
) -> Dict[str, Set[str]]:
    """Map enzyme id -> set of NPClassifier node keys across all three levels.

    Union over every acceptor compound of every reaction the enzyme catalyses.
    The annotations are taken as NPClassifier assigned them; no expansion.
    """
    wanted = set(enzyme_ids)
    compounds = db["compounds"]
    out: Dict[str, Set[str]] = {eid: set() for eid in wanted}
    for reaction in db["reactions"].values():
        enzyme_id = reaction.get("enzyme_id")
        if enzyme_id not in wanted:
            continue
        for acceptor in reaction.get("acceptors", []) or []:
            compound = compounds.get(acceptor)
            if not compound:
                continue
            npc = compound.get("npclassifier") or {}
            for level, result_key in RESULT_KEYS.items():
                for term in npc.get(result_key) or []:
                    out[enzyme_id].add(node_key(level, term))
    return out


def build_acceptor_label_space(
    db: Dict[str, Any],
    enzyme_ids: Sequence[str],
    hierarchy: NPClassifierHierarchy,
) -> LabelSpace:
    """Build the ancestor-closed acceptor label matrix over all three levels."""
    annotations = _acceptor_annotations(db, enzyme_ids)

    present: Set[str] = set()
    for nodes in annotations.values():
        present |= nodes
    # Order: coarse to fine, then alphabetical -- stable and readable in reports.
    node_names = sorted(
        present, key=lambda k: (-LEVEL_ORDER[split_node_key(k)[0]], k)
    )
    index = {name: i for i, name in enumerate(node_names)}

    Y = np.zeros((len(enzyme_ids), len(node_names)), dtype=np.int8)
    for row, enzyme_id in enumerate(enzyme_ids):
        for name in annotations.get(enzyme_id, ()):  # already closed; see hierarchy
            Y[row, index[name]] = 1

    return LabelSpace(
        node_names=node_names,
        Y=Y,
        levels=[split_node_key(name)[0] for name in node_names],
        descendants=hierarchy.descendant_map(node_names),
    )


def build_donor_label_space(
    db: Dict[str, Any], enzyme_ids: Sequence[str]
) -> LabelSpace:
    """Binary donor-type labels (aromatic / aliphatic) as a two-column matrix.

    Kept in the same container as the acceptor task so one harness can run both,
    but the two are never aggregated into a single metric (D7).
    """
    wanted = set(enzyme_ids)
    compounds = db["compounds"]
    flags: Dict[str, Set[str]] = {eid: set() for eid in wanted}
    for reaction in db["reactions"].values():
        enzyme_id = reaction.get("enzyme_id")
        if enzyme_id not in wanted:
            continue
        for donor in reaction.get("donors", []) or []:
            compound = compounds.get(donor)
            if not compound or not compound.get("is_donor"):
                continue
            if compound.get("aromatic"):
                flags[enzyme_id].add("aromatic")
            if compound.get("aliphatic"):
                flags[enzyme_id].add("aliphatic")

    node_names = [f"donor::{name}" for name in DONOR_LABELS]
    Y = np.zeros((len(enzyme_ids), len(node_names)), dtype=np.int8)
    for row, enzyme_id in enumerate(enzyme_ids):
        for col, name in enumerate(DONOR_LABELS):
            if name in flags.get(enzyme_id, ()):
                Y[row, col] = 1
    return LabelSpace(
        node_names=node_names, Y=Y, levels=["donor"] * len(node_names)
    )


def select_nodes(space: LabelSpace, kept_names: Sequence[str]) -> LabelSpace:
    """Restrict a label space to a given node list, preserving their order.

    The held-out partition must carry exactly the columns the training partition
    kept, or the fitted models and the scored matrix disagree on what column j
    means. The floor is computed on training rows only, so the holdout cannot
    choose its own node list.
    """
    index = {name: j for j, name in enumerate(space.node_names)}
    missing = [name for name in kept_names if name not in index]
    if missing:
        raise ValueError(f"Nodes absent from the label space: {missing[:5]}")
    keep = [index[name] for name in kept_names]
    kept_set = set(kept_names)
    return LabelSpace(
        node_names=list(kept_names),
        Y=space.Y[:, keep],
        levels=[space.levels[j] for j in keep],
        descendants={
            name: {d for d in space.descendants.get(name, set()) if d in kept_set}
            for name in kept_names
        },
    )


def apply_group_support_floor(
    space: LabelSpace,
    groups: Sequence[str],
    *,
    min_positive_groups: int = 2,
    min_negative_groups: int = 2,
) -> Tuple[LabelSpace, GroupSupportReport]:
    """Restrict ``space`` to nodes estimable under leave-one-group-out.

    With at least two positive and two negative groups, holding out any one
    group leaves both classes in the outer training data.  Nodes that fail this
    rule are not model failures and must not become partially scored columns;
    they are declared *not estimable* before fitting and reported separately.
    """
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.shape[0] != space.n_samples:
        raise ValueError(
            f"groups has shape {groups.shape}; expected ({space.n_samples},)."
        )
    if min_positive_groups < 1 or min_negative_groups < 1:
        raise ValueError("group-support minima must both be positive integers.")

    report = GroupSupportReport(min_positive_groups, min_negative_groups)
    kept_names: List[str] = []
    for j, (name, level) in enumerate(zip(space.node_names, space.levels)):
        positive = space.Y[:, j].astype(bool)
        n_positive_groups = int(np.unique(groups[positive]).size)
        n_negative_groups = int(np.unique(groups[~positive]).size)
        reasons: List[str] = []
        if n_positive_groups < min_positive_groups:
            reasons.append(
                f"positive_groups<{min_positive_groups}"
            )
        if n_negative_groups < min_negative_groups:
            reasons.append(
                f"negative_groups<{min_negative_groups}"
            )
        row = {
            "node": name,
            "level": level,
            "positives": int(positive.sum()),
            "negatives": int((~positive).sum()),
            "positive_groups": n_positive_groups,
            "negative_groups": n_negative_groups,
            "kept": not reasons,
            "reason": ";".join(reasons),
        }
        if reasons:
            report.dropped.append(row)
        else:
            report.kept.append(row)
            kept_names.append(name)

    return select_nodes(space, kept_names), report


def load_orthogroup_map(path: Path | str) -> Dict[str, str]:
    """Enzyme -> orthogroup, from the OG-annotated database snapshot.

    Read from the ``.og.json`` snapshot rather than recomputed, so the groups
    used for evaluation are the same assignment FuncPred-OG serves from. An
    enzyme whose OG is absent or 'NA' is returned as ``"NA"``; the splitter turns
    those into singleton groups rather than pooling them (see
    ``groups_from_orthogroups``).
    """
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mapping: Dict[str, str] = {}
    for enzyme_id, info in payload.get("enzymes", {}).items():
        orthology = info.get("orthology_data") or {}
        og = orthology.get("orthologous_group")
        mapping[enzyme_id] = str(og) if og and str(og) != "NA" else "NA"
    return mapping


def og_orphan_mask(
    enzyme_ids: Sequence[str], orthogroups: Sequence[str]
) -> np.ndarray:
    """Enzymes that are the only characterized member of their orthogroup.

    Defined against the characterized set, not against a fold: these enzymes have
    no characterized ortholog *in the database*, so FuncPred-OG has nothing to
    transfer for them in production. Leave-one-OG-out puts every enzyme into the
    OG-unseen regime, but for this subset the regime is real rather than
    simulated, which makes it the honest headline subset.

    Enzymes with no orthogroup assignment count as orphans -- an unassigned
    enzyme has no characterized ortholog by any reading.
    """
    if len(enzyme_ids) != len(orthogroups):
        raise ValueError("enzyme_ids and orthogroups differ in length.")
    counts: Dict[str, int] = {}
    for og in orthogroups:
        if og and og != "NA":
            counts[og] = counts.get(og, 0) + 1
    return np.asarray(
        [not og or og == "NA" or counts.get(og, 0) == 1 for og in orthogroups],
        dtype=bool,
    )


def resolve_holdout_ids(db: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """``(holdout_ids, train_mixed_ids)`` from the locked, date-verified partition.

    Delegates to :mod:`holdout`, the single definition of the temporal split for
    the whole project -- ``FP_OG`` reads the same artifact, so the two arms
    cannot drift onto different exclusion rules and start measuring that
    difference instead of the methods.

    Fails loudly when the artifact is missing or stale. A quiet fallback to the
    structural rule is precisely the failure this module exists to prevent: it
    would look like a working run while holding out five enzymes published
    before the cutoff.
    """
    try:
        return holdout_module.partition_ids(db)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "No temporal partition at "
            f"{holdout_module.PARTITION_PATH}. Build it with:\n\n"
            "    python code/ml/holdout.py --db data/database/BAHDv8.pfam.json\n"
        ) from exc


def collect_holdout_ids(db: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """**Superseded.** The structural pre/post-cutoff rule, kept for comparison.

    An enzyme was held out when every non-NA ``row_index`` it carried started
    with ``3`` -- the bucket for records manually gathered after the original
    FuncFetch retrieval, which mirrored what ``FP_OG.collect_test_set_ids``
    did. That source-provenance bucket is not a date. Resolving all
    242 BAHDv8 citation DOIs through Crossref found five publications sitting in
    the post-cutoff bucket that predate the cutoff, one of them by fourteen
    years, so the rule placed five non-prospective enzymes in the holdout.

    Retained so the size of that correction stays measurable, and because the
    test pinning it documents exactly what changed. Anything reported uses
    :func:`resolve_holdout_ids`.
    """
    holdout: List[str] = []
    ambiguous: List[str] = []
    for enzyme_id, enzyme_info in db["enzymes"].items():
        row_index = enzyme_info.get("row_index") or []
        if isinstance(row_index, str):
            row_index = [row_index]
        prefixes = {
            str(value).strip()[0]
            for value in row_index
            if str(value).strip() and str(value).strip() != "NA"
        }
        if prefixes == {"3"}:
            holdout.append(enzyme_id)
        elif "3" in prefixes:
            ambiguous.append(enzyme_id)
    return sorted(holdout), sorted(ambiguous)


def apply_positive_floor(
    space: LabelSpace, min_positives: int = DEFAULT_MIN_POSITIVES
) -> Tuple[LabelSpace, FloorReport]:
    """Drop nodes below the positive floor, recording what went and why.

    The floor applies per node. Because ancestor nodes carry all descendant
    positives, a well-populated superclass survives even when each of its
    children is rare -- which is the point of the closed label space.
    """
    counts = space.positives()
    n = space.n_samples
    report = FloorReport(min_positives=min_positives)
    keep: List[int] = []

    for j, name in enumerate(space.node_names):
        positives = int(counts[j])
        row = {
            "node": name,
            "level": space.levels[j],
            "positives": positives,
            "prevalence": round(positives / n, 4) if n else 0.0,
            "kept": True,
            "reason": "",
        }
        if positives < min_positives:
            row["kept"] = False
            row["reason"] = f"below_positive_floor(<{min_positives})"
        elif positives == n:
            row["kept"] = False
            row["reason"] = "no_negatives"
        if row["kept"]:
            keep.append(j)
            report.kept.append(row)
        else:
            report.dropped.append(row)

    kept_names = [space.node_names[j] for j in keep]
    kept_set = set(kept_names)
    descendants = {
        name: {d for d in space.descendants.get(name, set()) if d in kept_set}
        for name in kept_names
    }
    reduced = LabelSpace(
        node_names=kept_names,
        Y=space.Y[:, keep],
        levels=[space.levels[j] for j in keep],
        descendants=descendants,
    )
    return reduced, report


# -- assembly ------------------------------------------------------------


def load_dataset(
    db_path: Path | str,
    fasta_path: Path | str,
    *,
    schema_path: Optional[Path | str] = None,
    min_positives: int = DEFAULT_MIN_POSITIVES,
    apply_floor: bool = True,
    orthogroup_map: Optional[Dict[str, str]] = None,
    holdout: str = "include",
) -> Dataset:
    """Load the pinned DB and build both task label spaces.

    Enzymes are those present in **both** the DB and the FASTA -- a label with no
    sequence cannot be featurised, and a sequence with no labels cannot be
    scored, so the intersection is the honest population.

    ``holdout`` selects which of the two evaluations this run is (see
    :func:`resolve_holdout_ids` for how the partition is built):

    - ``"include"`` -- **the primary evaluation.** Every characterized enzyme is
      in one pool. Homology control comes from the grouped folds, not from the
      temporal partition: each enzyme is predicted by a model that never saw its
      orthogroup or its identity cluster. Nothing is withheld, so the label space
      keeps the two nodes that fall below the positive floor when the post-cutoff
      enzymes are removed.
    - ``"exclude"`` -- **the supplemental temporal evaluation.** The post-cutoff
      enzymes are partitioned out of ``enzyme_ids``, ``sequences`` and both label
      spaces, so CV, tuning, the floor and the refit never see them, and they are
      scored once through ``evaluate_holdout``, which has no tuning path.

    These answer different questions and produce **different fitted models**. The
    temporal run asks whether activities reported after a date are predictable
    from a model fitted only on what came before it. It is not the model behind
    the primary numbers, and its metrics are reported as supplemental.

    Whichever mode is used, FuncPred-OG must run on the matching exclusion, or a
    head-to-head measures the difference between the two arms' data rather than
    the difference between the methods.
    """
    db, db_hash = load_database(db_path)
    sequences = load_fasta(fasta_path)
    hierarchy = (
        NPClassifierHierarchy.from_path(schema_path)
        if schema_path
        else NPClassifierHierarchy.from_path()
    )

    # Fatal if the DB drifts from the ontology. See hierarchy.assert_closure.
    closure = hierarchy.assert_closure(db["compounds"].values())

    enzyme_ids = sorted(set(db["enzymes"]) & set(sequences))
    if not enzyme_ids:
        raise ValueError(
            "No enzymes shared between the database and the FASTA. Check that the "
            "FASTA headers use enzyme_id as their first token."
        )

    if holdout not in ("exclude", "include"):
        raise ValueError(f"holdout must be 'exclude' or 'include', got {holdout!r}.")

    holdout_all, ambiguous_all = resolve_holdout_ids(db)
    present = set(enzyme_ids)
    holdout_ids = [eid for eid in holdout_all if eid in present]
    ambiguous_ids = [eid for eid in ambiguous_all if eid in present]

    if holdout == "exclude":
        excluded = set(holdout_ids)
        train_ids = [eid for eid in enzyme_ids if eid not in excluded]
        if not train_ids:
            raise ValueError("Excluding the held-out set left no training enzymes.")
    else:
        train_ids = list(enzyme_ids)
        holdout_ids = []

    # Label spaces are built over the full population and then split by row, so
    # the two partitions are guaranteed to share a column definition.
    acceptor_all = build_acceptor_label_space(db, enzyme_ids, hierarchy)
    donor_all = build_donor_label_space(db, enzyme_ids)

    position = {eid: i for i, eid in enumerate(enzyme_ids)}
    train_rows = [position[eid] for eid in train_ids]
    holdout_rows = [position[eid] for eid in holdout_ids]

    acceptor = acceptor_all.subset_rows(train_rows)
    donor = donor_all.subset_rows(train_rows)

    acceptor_floor = donor_floor = None
    if apply_floor:
        # Counted on training rows only. A node that clears the floor purely on
        # held-out positives is not trainable, and letting the holdout vote on
        # the label space is itself a form of test-set-informed selection.
        acceptor, acceptor_floor = apply_positive_floor(acceptor, min_positives)
        donor, donor_floor = apply_positive_floor(donor, min_positives)

    holdout_acceptor = holdout_donor = None
    if holdout_rows:
        holdout_acceptor = select_nodes(
            acceptor_all.subset_rows(holdout_rows), acceptor.node_names
        )
        holdout_donor = select_nodes(
            donor_all.subset_rows(holdout_rows), donor.node_names
        )

    orthogroups = (
        [orthogroup_map.get(eid, "NA") for eid in train_ids]
        if orthogroup_map
        else None
    )

    return Dataset(
        enzyme_ids=train_ids,
        sequences={eid: sequences[eid] for eid in train_ids},
        acceptor=acceptor,
        donor=donor,
        holdout_mode=holdout,
        holdout_ids=holdout_ids,
        holdout_sequences={eid: sequences[eid] for eid in holdout_ids},
        holdout_acceptor=holdout_acceptor,
        holdout_donor=holdout_donor,
        holdout_ambiguous_ids=ambiguous_ids,
        db_path=str(db_path),
        db_sha256=db_hash,
        db_version=parse_db_version(db_path),
        closure=closure,
        acceptor_floor=acceptor_floor,
        donor_floor=donor_floor,
        orthogroups=orthogroups,
    )


__all__ = [
    "DEFAULT_MIN_POSITIVES",
    "Dataset",
    "FloorReport",
    "GroupSupportReport",
    "LabelSpace",
    "assert_file_sha256",
    "apply_group_support_floor",
    "apply_positive_floor",
    "build_acceptor_label_space",
    "build_donor_label_space",
    "collect_holdout_ids",
    "resolve_holdout_ids",
    "load_database",
    "load_dataset",
    "load_fasta",
    "load_orthogroup_map",
    "og_orphan_mask",
    "select_nodes",
    "sha256_file",
]
