#!/usr/bin/env python3
"""
calibration_source.py

Reconstructs a run's calibration stage from persisted out-of-fold scores.

The Platt calibration panel uses the independent calibrated arrays that support
the metrics. The optional roll-up network is explicitly counterfactual: it
shows where a hypothetical max correction *would* change scores, and is not a
primary reporting or deployment surface.

Why reconstruct instead of read `metrics_<task>.json`: the metrics file carries
the *scalars* (ECE, violation rate, per-node Platt coefficients) but not the
calibrated score matrices, and both figures need the matrices -- the Platt panel
needs each node's observed raw-score range, and the counterfactual network
needs to know which descendant would be binding on each enzyme.
`predictions_*.npz` plus `folds.json` is all that is required. The independent
calibration and observed violation diagnostic are checked against the run's own
metrics file by :func:`verify_against_metrics`.

The primary stage order in `code/ml/run.py` and the charter is:

    direct out-of-fold scores -> cross-fitted per-node Platt -> observed audit

The counterfactual roll-up is calculated only inside this visualization helper.

Nothing here re-fits a model or re-derives a fold; a run directory is read-only
input.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code" / "ml"))

import calibration as calib  # noqa: E402
from hierarchy import NPClassifierHierarchy, split_node_key  # noqa: E402
from splitters import FoldSet  # noqa: E402

EPS = 1e-12


@dataclass
class NodeMap:
    """One node's deployment Platt map and the raw scores it was fit on."""

    name: str
    level: str
    coef: float
    intercept: float
    fitted: bool
    n_positives: int
    raw_min: float
    raw_max: float

    @property
    def decreasing(self) -> bool:
        """A negative slope reverses this node's raw ranking.

        Not a numerical artefact: it is the honest fit when a node's out-of-fold
        scores are anti-correlated with truth. It is reported rather than
        clipped, because it is exactly what disqualifies the calibrated branch
        from carrying rank metrics.
        """
        return self.fitted and self.coef < 0.0

    def transform(self, raw: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.asarray(raw, dtype=float)
        return 1.0 / (1.0 + np.exp(-(self.coef * np.asarray(raw, float) + self.intercept)))


@dataclass
class RollupEdge:
    """A descendant->ancestor edge that actually raised a score, and by how much."""

    child: str
    parent: str
    n_enzymes: int
    mean_raise: float
    max_raise: float


@dataclass
class CalibrationStage:
    """Everything the calibration figures draw."""

    task: str
    run_dir: Path
    enzyme_ids: List[str]
    node_names: List[str]
    levels: List[str]
    Y_true: np.ndarray
    Y_raw: np.ndarray
    Y_platt: np.ndarray
    Y_rollup: np.ndarray
    maps: Dict[str, NodeMap]
    descendants: Dict[str, Set[str]]
    skeleton: List[Tuple[str, str]]
    binding_edges: List[RollupEdge]
    node_rollup: Dict[str, Dict[str, float]]
    ece: Dict[str, float]
    violations: Dict[str, Any]
    n_folds: int

    @property
    def decreasing_nodes(self) -> List[str]:
        return sorted(n for n, m in self.maps.items() if m.decreasing)

    def summary(self) -> Dict[str, Any]:
        changed = self.Y_rollup - self.Y_platt > EPS
        return {
            "task": self.task,
            "run": self.run_dir.name,
            "n_enzymes": len(self.enzyme_ids),
            "n_nodes": len(self.node_names),
            "n_folds": self.n_folds,
            "n_decreasing": len(self.decreasing_nodes),
            "ece": self.ece,
            "violations": self.violations,
            "cells_raised_by_rollup": int(changed.sum()),
            "enzymes_touched_by_rollup": int(changed.any(axis=1).sum()),
            "binding_edges": len(self.binding_edges),
        }


def _report_columns(Y_score: np.ndarray) -> np.ndarray:
    """Columns with no missing out-of-fold score.

    Partial columns stay in the raw artefact as diagnostics but never enter a
    reported endpoint, so they are excluded here too -- otherwise the figure
    would show a calibration map that no reported number rests on.
    """
    return np.flatnonzero(~np.isnan(Y_score).any(axis=0))


def load_stage(run_dir: Path | str, task: str = "acceptor") -> CalibrationStage:
    """Rebuild the calibration stage of ``run_dir`` for ``task``."""
    run_dir = Path(run_dir)
    npz = np.load(run_dir / f"predictions_{task}.npz", allow_pickle=True)
    all_names = [str(n) for n in npz["node_names"]]
    cols = _report_columns(npz["y_score"])
    names = [all_names[j] for j in cols]
    Y_true = np.asarray(npz["y_true"], dtype=int)[:, cols]
    Y_raw = np.asarray(npz["y_score"], dtype=float)[:, cols]
    enzyme_ids = [str(e) for e in npz["enzyme_ids"]]

    folds = FoldSet.from_json(run_dir / "folds.json")

    if task == "acceptor":
        hierarchy = NPClassifierHierarchy.from_path()
        descendants = hierarchy.descendant_map(names)
        levels = [split_node_key(n)[0] for n in names]
        name_set = set(names)
        skeleton = sorted(
            (child, parent)
            for child in names
            for parent in hierarchy.unambiguous_parents(child)
            if parent in name_set
        )
    else:
        descendants = {n: set() for n in names}
        levels = ["donor"] * len(names)
        skeleton = []

    result = calib.calibrate_cross_fitted(Y_true, Y_raw, names, folds.as_cv())
    Y_platt = result.Y_calibrated
    violations = calib.rollup_violation_rate(Y_platt, names, descendants)
    Y_rollup = calib.enforce_rollup(Y_platt, names, descendants)
    deployment = calib.deployment_calibration(Y_true, Y_raw, names, result.calibrators)

    maps: Dict[str, NodeMap] = {}
    for j, name in enumerate(names):
        entry = deployment["per_node"][name]
        maps[name] = NodeMap(
            name=name,
            level=levels[j],
            coef=float(entry["coef"]),
            intercept=float(entry["intercept"]),
            fitted=bool(entry["fitted"]),
            n_positives=int(entry["n_positives"]),
            raw_min=float(np.nanmin(Y_raw[:, j])),
            raw_max=float(np.nanmax(Y_raw[:, j])),
        )

    ece = {
        "raw": calib.expected_calibration_error(Y_true, Y_raw)["ece"],
        "cross_fitted_platt": calib.expected_calibration_error(Y_true, Y_platt)["ece"],
        "after_rollup": calib.expected_calibration_error(Y_true, Y_rollup)["ece"],
        "deployment_on_fitting_rows": float(deployment["ece_on_fitting_rows"]),
    }

    binding_edges, node_rollup = _rollup_attribution(
        Y_platt, Y_rollup, names, descendants
    )

    return CalibrationStage(
        task=task,
        run_dir=run_dir,
        enzyme_ids=enzyme_ids,
        node_names=names,
        levels=levels,
        Y_true=Y_true,
        Y_raw=Y_raw,
        Y_platt=Y_platt,
        Y_rollup=Y_rollup,
        maps=maps,
        descendants=descendants,
        skeleton=skeleton,
        binding_edges=binding_edges,
        node_rollup=node_rollup,
        ece=ece,
        violations=violations,
        n_folds=len(folds.folds),
    )


def restrict_stage(
    stage: CalibrationStage, keep_names: Sequence[str]
) -> CalibrationStage:
    """Recompute calibration/closure summaries on an induced node subset.

    The per-node maps and cross-fitted probabilities are not refit.  Only the
    ontology graph and upward max closure are rebuilt, which is the relevant
    sensitivity when deployment policy disables particular calibration maps.
    """
    keep_set = set(keep_names)
    names = [name for name in stage.node_names if name in keep_set]
    if not names:
        raise ValueError("Cannot restrict a calibration stage to zero nodes.")
    source_index = {name: index for index, name in enumerate(stage.node_names)}
    columns = [source_index[name] for name in names]
    Y_true = stage.Y_true[:, columns]
    Y_raw = stage.Y_raw[:, columns]
    Y_platt = stage.Y_platt[:, columns]
    descendants = {
        name: {
            child
            for child in stage.descendants.get(name, set())
            if child in keep_set
        }
        for name in names
    }
    skeleton = [
        (child, parent)
        for child, parent in stage.skeleton
        if child in keep_set and parent in keep_set
    ]
    Y_rollup = calib.enforce_rollup(Y_platt, names, descendants)
    violations = calib.rollup_violation_rate(Y_platt, names, descendants)
    maps = {name: stage.maps[name] for name in names}
    Y_deployment = np.column_stack(
        [maps[name].transform(Y_raw[:, index]) for index, name in enumerate(names)]
    )
    binding_edges, node_rollup = _rollup_attribution(
        Y_platt, Y_rollup, names, descendants
    )
    return CalibrationStage(
        task=stage.task,
        run_dir=stage.run_dir,
        enzyme_ids=stage.enzyme_ids,
        node_names=names,
        levels=[stage.levels[index] for index in columns],
        Y_true=Y_true,
        Y_raw=Y_raw,
        Y_platt=Y_platt,
        Y_rollup=Y_rollup,
        maps=maps,
        descendants=descendants,
        skeleton=skeleton,
        binding_edges=binding_edges,
        node_rollup=node_rollup,
        ece={
            "raw": calib.expected_calibration_error(Y_true, Y_raw)["ece"],
            "cross_fitted_platt": calib.expected_calibration_error(Y_true, Y_platt)[
                "ece"
            ],
            "after_rollup": calib.expected_calibration_error(Y_true, Y_rollup)["ece"],
            "deployment_on_fitting_rows": calib.expected_calibration_error(
                Y_true, Y_deployment
            )["ece"],
        },
        violations=violations,
        n_folds=stage.n_folds,
    )


def positive_slope_stage(stage: CalibrationStage) -> CalibrationStage:
    """Return the induced stage containing only fitted positive-slope maps."""
    return restrict_stage(
        stage,
        [
            name
            for name, mapping in stage.maps.items()
            if mapping.fitted and mapping.coef > 0.0
        ],
    )


def _rollup_attribution(
    Y_platt: np.ndarray,
    Y_rollup: np.ndarray,
    names: Sequence[str],
    descendants: Dict[str, Set[str]],
) -> Tuple[List[RollupEdge], Dict[str, Dict[str, float]]]:
    """Attribute each raised ancestor score to the descendant that caused it.

    ``enforce_rollup`` takes a max, so for a raised ancestor exactly one
    descendant is responsible on each enzyme -- the argmax. Recovering it is
    what turns "3% of ancestor/descendant pairs were inconsistent" into a
    statement about *which* ontology edges the per-node models disagreed across,
    which is the thing worth drawing.

    The descendant relation is the transitive one the roll-up itself uses, so a
    binding edge may skip a level (a class raising a pathway directly). Those
    are kept as they are, not collapsed onto the intervening superclass, because
    the intervening superclass is not what raised the score.
    """
    index = {name: j for j, name in enumerate(names)}
    counts: Dict[Tuple[str, str], List[float]] = {}
    node_rollup: Dict[str, Dict[str, float]] = {}

    for ancestor in names:
        children = sorted(c for c in descendants.get(ancestor, set()) if c in index)
        j = index[ancestor]
        raised = Y_rollup[:, j] - Y_platt[:, j]
        hit = raised > EPS
        node_rollup[ancestor] = {
            "n_raised": int(hit.sum()),
            "fraction_raised": float(hit.mean()) if hit.size else 0.0,
            "mean_raise": float(raised[hit].mean()) if hit.any() else 0.0,
            "max_raise": float(raised.max()) if raised.size else 0.0,
            "n_descendants": len(children),
        }
        if not children:
            continue
        block = Y_platt[:, [index[c] for c in children]]
        winner = block.argmax(axis=1)
        for row in np.flatnonzero(hit):
            counts.setdefault((children[winner[row]], ancestor), []).append(
                float(raised[row])
            )

    edges = [
        RollupEdge(
            child=child,
            parent=parent,
            n_enzymes=len(deltas),
            mean_raise=float(np.mean(deltas)),
            max_raise=float(np.max(deltas)),
        )
        for (child, parent), deltas in counts.items()
    ]
    edges.sort(key=lambda e: (-e.n_enzymes, e.child, e.parent))
    return edges, node_rollup


def verify_against_metrics(stage: CalibrationStage, tol: float = 1e-9) -> Dict[str, Any]:
    """Check the reconstruction against the run's own metrics file.

    A silent drift between this module and `code/ml/run.py` would produce a
    figure that disagrees with the manuscript's numbers, so the comparison runs
    every time a figure is drawn and is reported in the caller's stdout.
    Older runs predate the deployment-calibration block; their absence is
    reported, not treated as a mismatch.
    """
    path = stage.run_dir / f"metrics_{stage.task}.json"
    if not path.is_file():
        return {"checked": False, "reason": f"{path.name} absent"}
    with open(path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    block = metrics.get("calibration")
    if not block:
        return {"checked": False, "reason": "no calibration block"}

    checks: Dict[str, Any] = {"checked": True, "mismatches": []}
    if "hierarchy_score_violations" in block:
        # Current policy: independent calibrated scores plus an observed
        # pre-enforcement diagnostic. ``stage.Y_rollup`` is counterfactual.
        pairs = [
            ("cross_fitted_ece", block.get("cross_fitted_ece"), stage.ece["cross_fitted_platt"]),
            ("n_nodes", block.get("n_nodes"), len(stage.node_names)),
            (
                "violations",
                (block.get("hierarchy_score_violations") or {}).get("violations"),
                stage.violations["violations"],
            ),
        ]
    else:
        # Backward-compatible check for roll-up-era artifacts.
        pairs = [
            ("ece_before_rollup", block.get("ece_before_rollup"), stage.ece["cross_fitted_platt"]),
            ("ece_after_rollup", block.get("ece_after_rollup"), stage.ece["after_rollup"]),
            ("n_nodes", block.get("n_nodes"), len(stage.node_names)),
            (
                "violations",
                (block.get("rollup_violations") or {}).get("violations"),
                stage.violations["violations"],
            ),
        ]
    deployment = metrics.get("deployment_calibration")
    if deployment:
        pairs.append(
            ("n_decreasing", len(deployment["decreasing_nodes"]), len(stage.decreasing_nodes))
        )
        pairs.append(
            (
                "ece_on_fitting_rows",
                deployment.get("ece_on_fitting_rows"),
                stage.ece["deployment_on_fitting_rows"],
            )
        )
    else:
        checks["deployment_block"] = "absent from metrics; reconstructed here"

    for label, published, rebuilt in pairs:
        if published is None:
            continue
        if isinstance(published, (int, np.integer)) and isinstance(rebuilt, (int, np.integer)):
            ok = int(published) == int(rebuilt)
        else:
            ok = abs(float(published) - float(rebuilt)) <= max(tol, 1e-6 * abs(float(published)))
        if not ok:
            checks["mismatches"].append(
                {"field": label, "published": published, "rebuilt": rebuilt}
            )
    checks["ok"] = not checks["mismatches"]
    return checks


__all__ = [
    "CalibrationStage",
    "NodeMap",
    "RollupEdge",
    "load_stage",
    "positive_slope_stage",
    "restrict_stage",
    "verify_against_metrics",
]
