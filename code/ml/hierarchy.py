#!/usr/bin/env python3
"""
hierarchy.py

The NPClassifier ontology as a DAG, plus the ancestor-closure invariant that the
acceptor label space depends on.

NPClassifier is a DAG, not a tree. In data/reference/npclassifier_schema.json,
35/687 classes map to more than one pathway, 17/77 superclasses map to more than
one pathway, and 6/687 classes map to more than one superclass. Those edges are
real but conditional: `Aminoacids` maps to both `Amino acids and Peptides` and
`Shikimates and Phenylpropanoids` because phenylalanine and tyrosine are
shikimate-derived, not because every Aminoacids-class compound is.

Two consequences drive this module:

1. Closure propagates across **unambiguous (single-parent) edges only**. Blind
   closure over the full DAG would mark 1-aminocyclopropanecarboxylic acid as a
   shikimate. Where a node has several parents, NPClassifier's own per-compound
   call is authoritative and is never expanded.

2. On FuncZymeDB v8 the closure is a **no-op** -- NPClassifier's annotations are
   already ancestor-closed wherever closure is unambiguous (0 omissions across
   single-parent edges; 79 absences across multi-parent edges, all deliberate).
   So closure is implemented as an assertion that fails loudly if a future DB
   version violates it, not as a transform that silently repairs labels. That is
   what makes "the hierarchy is pre-specified from the published ontology" a
   checkable claim rather than a sentence in Methods.

See the hierarchy and metrics sections of ``code/ml/methods.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "data" / "reference" / "npclassifier_schema.json"

LEVELS = ("class", "superclass", "pathway")
LEVEL_ORDER = {"class": 0, "superclass": 1, "pathway": 2}

# NPClassifier result keys, in the compound records of the FuncZymeDB JSON.
RESULT_KEYS = {
    "class": "class_results",
    "superclass": "superclass_results",
    "pathway": "pathway_results",
}


def node_key(level: str, name: str) -> str:
    """Canonical node identifier, e.g. 'superclass::Flavonoids'."""
    if level not in LEVELS:
        raise ValueError(f"Unknown ontology level: {level!r}")
    return f"{level}::{name}"


def split_node_key(key: str) -> Tuple[str, str]:
    level, _, name = key.partition("::")
    if level not in LEVELS:
        raise ValueError(f"Malformed node key: {key!r}")
    return level, name


class ClosureViolation(Exception):
    """Raised when DB annotations are not ancestor-closed over unambiguous edges.

    This is deliberately fatal. A silent repair would mean the reported hierarchy
    is the pipeline's rather than the published ontology's, which is exactly the
    circularity the label-merging removal exists to eliminate.
    """


@dataclass(frozen=True)
class ClosureReport:
    """Outcome of checking DB annotations against the ontology."""

    compounds_checked: int
    class_annotations_checked: int
    unambiguous_omissions: List[Dict[str, Any]] = field(default_factory=list)
    multiparent_absences: List[Dict[str, Any]] = field(default_factory=list)
    unknown_terms: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unambiguous_omissions and not self.unknown_terms

    def summary(self) -> Dict[str, Any]:
        return {
            "compounds_checked": self.compounds_checked,
            "class_annotations_checked": self.class_annotations_checked,
            "unambiguous_omissions": len(self.unambiguous_omissions),
            "multiparent_absences": len(self.multiparent_absences),
            "unknown_terms": len(self.unknown_terms),
            "ok": self.ok,
        }


class NPClassifierHierarchy:
    """The NPClassifier ontology, indexed for closure and coherence auditing.

    Exposes two distinct parent relations, and the distinction matters:

    - ``parents(node)``           -- all schema parents, including ambiguous ones.
                                     Used for validation and reporting only.
    - ``unambiguous_parents(node)`` -- parents only where the node has exactly one
                                     parent at that level. This is the relation used
                                     for closure checks and hierarchy diagnostics,
                                     so conditional edges are excluded from score
                                     comparisons.
    """

    def __init__(self, schema: Dict[str, Any]) -> None:
        self._schema = schema
        self._class_idx: Dict[str, int] = dict(schema["Class"])
        self._super_idx: Dict[str, int] = dict(schema["Superclass"])
        self._path_idx: Dict[str, int] = dict(schema["Pathway"])
        inv_super = {v: k for k, v in self._super_idx.items()}
        inv_path = {v: k for k, v in self._path_idx.items()}

        class_hier = schema["Class_hierarchy"]
        super_hier = schema["Super_hierarchy"]

        # node key -> set of parent node keys (all schema edges)
        self._parents: Dict[str, Set[str]] = {}

        for name, idx in self._class_idx.items():
            entry = class_hier.get(str(idx)) or class_hier.get(idx) or {}
            parents: Set[str] = set()
            for j in entry.get("Superclass", []) or []:
                parents.add(node_key("superclass", inv_super[j]))
            for j in entry.get("Pathway", []) or []:
                parents.add(node_key("pathway", inv_path[j]))
            self._parents[node_key("class", name)] = parents

        for name, idx in self._super_idx.items():
            entry = super_hier.get(str(idx)) or super_hier.get(idx) or {}
            parents = {
                node_key("pathway", inv_path[j]) for j in (entry.get("Pathway", []) or [])
            }
            self._parents[node_key("superclass", name)] = parents

        for name in self._path_idx:
            self._parents[node_key("pathway", name)] = set()

    # -- construction ----------------------------------------------------

    @classmethod
    def from_path(cls, path: Path | str = DEFAULT_SCHEMA_PATH) -> "NPClassifierHierarchy":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    # -- lookups ---------------------------------------------------------

    def known(self, level: str, name: str) -> bool:
        return node_key(level, name) in self._parents

    def nodes(self, level: str) -> List[str]:
        return sorted(k for k in self._parents if split_node_key(k)[0] == level)

    def parents(self, key: str) -> Set[str]:
        return set(self._parents.get(key, set()))

    def unambiguous_parents(self, key: str) -> Set[str]:
        """Parents reached by an edge that is the node's only edge to that level.

        A class with one superclass and two pathways yields the superclass only.
        """
        out: Set[str] = set()
        by_level: Dict[str, List[str]] = {}
        for parent in self._parents.get(key, set()):
            by_level.setdefault(split_node_key(parent)[0], []).append(parent)
        for candidates in by_level.values():
            if len(candidates) == 1:
                out.add(candidates[0])
        return out

    def ancestors(self, key: str, *, unambiguous_only: bool = True) -> Set[str]:
        """Transitive closure of the parent relation."""
        step = self.unambiguous_parents if unambiguous_only else self.parents
        seen: Set[str] = set()
        stack = list(step(key))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(step(node))
        return seen

    def descendant_map(self, keys: Sequence[str]) -> Dict[str, Set[str]]:
        """For the given node keys, map each to its descendants **within that set**.

        Restricted to unambiguous edges, so coherence diagnostics and
        metric-only ancestor expansion never cross a conditional edge.
        """
        key_set = set(keys)
        out: Dict[str, Set[str]] = {k: set() for k in key_set}
        for key in key_set:
            for ancestor in self.ancestors(key, unambiguous_only=True):
                if ancestor in out:
                    out[ancestor].add(key)
        return out

    # -- the invariant ---------------------------------------------------

    def check_closure(self, compounds: Iterable[Dict[str, Any]]) -> ClosureReport:
        """Verify DB annotations are ancestor-closed over unambiguous edges.

        Returns a report; call :func:`assert_closure` to make it fatal.
        """
        unambiguous_omissions: List[Dict[str, Any]] = []
        multiparent_absences: List[Dict[str, Any]] = []
        unknown_terms: List[Dict[str, Any]] = []
        n_compounds = 0
        n_class_annotations = 0

        for compound in compounds:
            npc = compound.get("npclassifier") or {}
            if not any(npc.get(k) for k in RESULT_KEYS.values()):
                continue
            n_compounds += 1
            name = compound.get("canonical_name", "<unnamed>")

            annotated: Dict[str, Set[str]] = {}
            for level, result_key in RESULT_KEYS.items():
                terms = set(npc.get(result_key) or [])
                for term in terms:
                    if not self.known(level, term):
                        unknown_terms.append(
                            {"compound": name, "level": level, "term": term}
                        )
                annotated[level] = terms
            n_class_annotations += len(annotated["class"])

            present = {
                node_key(level, term)
                for level, terms in annotated.items()
                for term in terms
                if self.known(level, term)
            }

            for key in sorted(present):
                for parent in sorted(self.parents(key)):
                    if parent in present:
                        continue
                    record = {
                        "compound": name,
                        "node": key,
                        "missing_ancestor": parent,
                    }
                    if parent in self.unambiguous_parents(key):
                        unambiguous_omissions.append(record)
                    else:
                        multiparent_absences.append(record)

        return ClosureReport(
            compounds_checked=n_compounds,
            class_annotations_checked=n_class_annotations,
            unambiguous_omissions=unambiguous_omissions,
            multiparent_absences=multiparent_absences,
            unknown_terms=unknown_terms,
        )

    def assert_closure(self, compounds: Iterable[Dict[str, Any]]) -> ClosureReport:
        """Check the invariant and raise :class:`ClosureViolation` if it fails."""
        report = self.check_closure(compounds)
        if report.ok:
            return report

        lines: List[str] = [
            "NPClassifier annotations are not ancestor-closed over unambiguous edges.",
            "",
            "The label space is only defensible as 'pre-specified from the published",
            "ontology' if the database agrees with the schema. Fix the database or the",
            "schema version -- do not repair the labels in code.",
            "",
        ]
        if report.unknown_terms:
            lines.append(f"{len(report.unknown_terms)} term(s) absent from the schema:")
            for item in report.unknown_terms[:10]:
                lines.append(
                    f"  {item['compound']}: {item['level']} = {item['term']!r}"
                )
            if len(report.unknown_terms) > 10:
                lines.append(f"  ... and {len(report.unknown_terms) - 10} more")
            lines.append("")
        if report.unambiguous_omissions:
            lines.append(
                f"{len(report.unambiguous_omissions)} single-parent ancestor(s) omitted:"
            )
            for item in report.unambiguous_omissions[:10]:
                lines.append(
                    f"  {item['compound']}: {item['node']} lacks {item['missing_ancestor']}"
                )
            if len(report.unambiguous_omissions) > 10:
                lines.append(
                    f"  ... and {len(report.unambiguous_omissions) - 10} more"
                )
        raise ClosureViolation("\n".join(lines))


__all__ = [
    "LEVELS",
    "LEVEL_ORDER",
    "RESULT_KEYS",
    "ClosureReport",
    "ClosureViolation",
    "NPClassifierHierarchy",
    "node_key",
    "split_node_key",
]
