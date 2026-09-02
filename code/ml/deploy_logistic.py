#!/usr/bin/env python3
"""Fit and export a selected sklearn logistic model for batched inference.

The fitted sklearn pipelines are the source of truth.  Their scaler and binary
logistic parameters are exported as numeric arrays, together with an algebraic
collapse of the scaler into one weight matrix and bias vector:

    W = coef / scale
    b = intercept - W @ mean
    raw_probability = sigmoid(X @ W.T + b)

The full-OOF conventional Platt maps from an explicitly matched fixed-model
evaluation are then applied to the LR decision scores. They use Platt's
count-smoothed targets and an unpenalized two-parameter sigmoid. Historical
bounded-probability/hard-target/L2 maps remain readable through explicit score-
input metadata, but are not the default for corrected artifacts. Only nodes
with fitted, positive-slope maps are exported. Acceptor scores remain
independent model outputs. The hypothesis release emits neither a confidence-
threshold call nor a hierarchy-corrected annotation.

This command deliberately refuses to run until the method-selection record is
complete and names the source run hash.  Building the tool is pre-selection
work; fitting an official all-data deployment model is not.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from data import (
    LabelSpace,
    apply_group_support_floor,
    assert_file_sha256,
    load_dataset,
    load_orthogroup_map,
    select_nodes,
    sha256_file,
)
from evaluation import fit_final_models, materialize_fixed_representation
from features import EmbeddingCache, LayerSelector, feature_set_from_config
from models import assert_no_class_weight, build_model
from provenance import git_sha, write_json
from splitters import FoldSet

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTION_RECORD = REPO_ROOT / "code/ml/methods.md"
DEFAULT_DEPLOYMENTS = REPO_ROOT / "data/ml/deployments"
DEFAULT_SCHEMA = REPO_ROOT / "data/reference/npclassifier_schema.json"
TASKS = ("donor", "acceptor")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise sigmoid in float64."""
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def hierarchy_consistent_calls(
    probabilities: np.ndarray,
    node_names: Sequence[str],
    descendants: Mapping[str, Sequence[str]],
    *,
    threshold: Union[float, Mapping[str, float]],
) -> np.ndarray:
    """Flag calls whose unambiguous ancestors independently clear ``threshold``.

    The result is a conservative deployment filter, not an ontology repair:
    probabilities are left untouched and an inconsistent child call is marked
    false rather than propagated upward to its parent.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(node_names):
        raise ValueError("probability matrix does not match node names")
    index = {name: j for j, name in enumerate(node_names)}
    ancestors = {
        child: [ancestor for ancestor, children in descendants.items() if child in children]
        for child in node_names
    }
    if isinstance(threshold, Mapping):
        missing = [name for name in node_names if name not in threshold]
        if missing:
            raise ValueError(f"thresholds missing node(s), e.g. {missing[:3]}")
        thresholds = np.asarray([threshold[name] for name in node_names], dtype=float)
    else:
        thresholds = float(threshold)
    calls = probabilities >= thresholds
    consistent = calls.copy()
    for child, parent_names in ancestors.items():
        child_col = index[child]
        parent_cols = [index[parent] for parent in parent_names if parent in index]
        if parent_cols:
            consistent[:, child_col] &= calls[:, parent_cols].all(axis=1)
    return consistent


def _json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def enabled_tasks_from_manifest(manifest: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return the explicitly enabled modules, preserving legacy manifests.

    Older complete evaluation manifests predate partial-module deployment and
    therefore imply both tasks.  Once ``enabled_tasks`` is present, however,
    an empty, duplicated, or unknown task list is an error rather than a reason
    to silently restore disabled outputs.
    """
    raw = manifest["enabled_tasks"] if "enabled_tasks" in manifest else TASKS
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Invalid enabled_tasks in source manifest: {raw!r}")
    enabled = tuple(str(task) for task in raw)
    if (
        not enabled
        or len(set(enabled)) != len(enabled)
        or any(task not in TASKS for task in enabled)
    ):
        raise ValueError(f"Invalid enabled_tasks in source manifest: {enabled}")
    return enabled


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def validate_frozen_selection(record: Path, run_hash: str) -> None:
    """Require a completed selection record that explicitly names ``run_hash``."""
    if not record.is_file():
        raise ValueError(f"Method-selection record not found: {record}")
    text = record.read_text(encoding="utf-8")
    status = re.search(r"\*\*Status:\*\*\s*([^\n]+)", text, flags=re.IGNORECASE)
    if status is None or not status.group(1).strip().lower().startswith(
        ("frozen", "complete")
    ):
        raise ValueError(
            "Method selection is not marked frozen or complete; deployment fitting is "
            "forbidden until code/ml/methods.md records a complete selection."
        )
    unresolved = (
        "[define]",
        "[numeric or categorical rule]",
        "[rule]",
        "[record]",
        "[results table or links to frozen artifacts]",
        "[yes/no and evidence]",
        "[selected method or none]",
    )
    present = [token for token in unresolved if token in text]
    if present:
        raise ValueError(
            "Method-selection record still contains unresolved fields: "
            + ", ".join(present)
        )
    selected = re.search(
        r"Selected deployment artifact hash:\s*`?([0-9a-f]{12,64})`?",
        text,
        flags=re.IGNORECASE,
    )
    if selected is None:
        raise ValueError(
            "Method-selection record has no machine-readable 'Selected deployment "
            "artifact hash:' field."
        )
    if selected.group(1) != run_hash:
        raise ValueError(
            f"Method-selection record selects {selected.group(1)}, not source run "
            f"{run_hash}."
        )


def _single_layer(spec) -> int:
    raw = spec.pipeline.get_params()["layer__layer"]
    if isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError(
            "GPU logistic export currently requires one fixed transformer layer, "
            f"not the concatenated representation {raw!r}."
        )
    return int(raw)


def materialize_bundle_features(
    X: np.ndarray,
    *,
    layer: int,
    expected_dim: int,
    cache_metadata: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Return the bundle's 2-D representation from a full or selected cache."""
    X = np.asarray(X)
    if X.ndim == 2:
        selected = X
    elif X.ndim == 3 and X.shape[1] == 1:
        recorded = (cache_metadata or {}).get("layer")
        if recorded is not None and int(recorded) != layer:
            raise ValueError(
                f"Reference cache records layer {recorded}, bundle needs layer {layer}."
            )
        selected = X[:, 0, :]
    elif X.ndim == 3:
        selected = LayerSelector(layer=layer).fit_transform(X)
    else:
        raise ValueError(f"Expected a 2-D or 3-D feature cache, got {X.shape}.")
    if selected.shape[1] != expected_dim:
        raise ValueError(
            f"Feature dimension {selected.shape[1]} does not match bundle "
            f"dimension {expected_dim}."
        )
    return np.ascontiguousarray(selected)


@dataclass
class LogisticWeightBundle:
    """Portable numeric form of same-feature binary sklearn LR pipelines."""

    node_names: Sequence[str]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    platt_coef: np.ndarray
    platt_intercept: np.ndarray
    platt_fitted: np.ndarray
    platt_uses_decision: np.ndarray

    def __post_init__(self) -> None:
        self.node_names = [str(name) for name in self.node_names]
        self.scaler_mean = np.asarray(self.scaler_mean, dtype=np.float64)
        self.scaler_scale = np.asarray(self.scaler_scale, dtype=np.float64)
        self.coef = np.asarray(self.coef, dtype=np.float64)
        self.intercept = np.asarray(self.intercept, dtype=np.float64)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.bias = np.asarray(self.bias, dtype=np.float64)
        self.platt_coef = np.asarray(self.platt_coef, dtype=np.float64)
        self.platt_intercept = np.asarray(self.platt_intercept, dtype=np.float64)
        self.platt_fitted = np.asarray(self.platt_fitted, dtype=bool)
        self.platt_uses_decision = np.asarray(self.platt_uses_decision, dtype=bool)
        n_nodes = len(self.node_names)
        if self.weights.ndim != 2 or self.weights.shape[0] != n_nodes:
            raise ValueError("weights must have shape (n_nodes, feature_dim).")
        expected_matrix = (n_nodes, self.weights.shape[1])
        for name, value in (
            ("scaler_mean", self.scaler_mean),
            ("scaler_scale", self.scaler_scale),
            ("coef", self.coef),
        ):
            if value.shape != expected_matrix:
                raise ValueError(f"{name} has shape {value.shape}, expected {expected_matrix}.")
        for name, value in (
            ("intercept", self.intercept),
            ("bias", self.bias),
            ("platt_coef", self.platt_coef),
            ("platt_intercept", self.platt_intercept),
            ("platt_fitted", self.platt_fitted),
            ("platt_uses_decision", self.platt_uses_decision),
        ):
            if value.shape != (n_nodes,):
                raise ValueError(f"{name} has shape {value.shape}, expected {(n_nodes,)}.")
        if not np.all(np.isfinite(self.weights)) or not np.all(np.isfinite(self.bias)):
            raise ValueError("Collapsed logistic weights contain non-finite values.")

    @property
    def feature_dim(self) -> int:
        return int(self.weights.shape[1])

    @classmethod
    def from_estimators(
        cls,
        estimators: Mapping[str, Any],
        node_names: Sequence[str],
        calibrators: Mapping[str, Mapping[str, Any]],
        *,
        calibration_score_input: str = "raw_probability",
    ) -> Tuple["LogisticWeightBundle", Dict[str, Any]]:
        """Extract scaler/LR state and the equivalent collapsed affine map."""
        if calibration_score_input not in {"raw_probability", "decision_function"}:
            raise ValueError(
                f"Unsupported calibration score input: {calibration_score_input!r}"
            )
        means = []
        scales = []
        coefficients = []
        intercepts = []
        platt_coef = []
        platt_intercept = []
        platt_fitted = []
        model_metadata: Dict[str, Any] = {}

        for node in node_names:
            if node not in estimators:
                raise ValueError(f"No fitted estimator for deployment node {node!r}.")
            estimator = estimators[node]
            try:
                scaler = estimator.named_steps["scaler"]
                clf = estimator.named_steps["clf"]
            except (AttributeError, KeyError) as exc:
                raise TypeError(
                    f"{node}: expected a sklearn pipeline with scaler and clf steps."
                ) from exc
            if clf.__class__.__name__ != "LogisticRegression":
                raise TypeError(f"{node}: expected LogisticRegression, got {type(clf).__name__}.")
            classes = np.asarray(clf.classes_)
            if classes.shape != (2,) or list(classes) != [0, 1]:
                raise ValueError(f"{node}: expected binary classes [0, 1], got {classes.tolist()}.")
            coef = np.asarray(clf.coef_, dtype=np.float64)
            intercept = np.asarray(clf.intercept_, dtype=np.float64)
            if coef.shape[0] != 1 or intercept.shape != (1,):
                raise ValueError(f"{node}: only binary logistic estimators are exportable.")
            mean = (
                np.asarray(scaler.mean_, dtype=np.float64)
                if getattr(scaler, "with_mean", True)
                else np.zeros(coef.shape[1], dtype=np.float64)
            )
            scale = (
                np.asarray(scaler.scale_, dtype=np.float64)
                if getattr(scaler, "with_std", True)
                else np.ones(coef.shape[1], dtype=np.float64)
            )
            scale = np.where(scale == 0, 1.0, scale)
            means.append(mean)
            scales.append(scale)
            coefficients.append(coef[0])
            intercepts.append(intercept[0])

            if node not in calibrators:
                raise ValueError(f"No full-OOF Platt map for deployment node {node!r}.")
            mapping = calibrators[node]
            platt_coef.append(float(mapping.get("coef", 1.0)))
            platt_intercept.append(float(mapping.get("intercept", 0.0)))
            platt_fitted.append(bool(mapping.get("fitted", False)))
            model_metadata[node] = {
                "classes": [int(value) for value in classes],
                "penalty": clf.penalty,
                "solver": clf.solver,
                "C": float(clf.C),
                "max_iter": int(clf.max_iter),
                "n_iter": [int(value) for value in np.asarray(clf.n_iter_).ravel()],
            }

        mean_matrix = np.stack(means)
        scale_matrix = np.stack(scales)
        coef_matrix = np.stack(coefficients)
        intercept_vector = np.asarray(intercepts, dtype=np.float64)
        weights = coef_matrix / scale_matrix
        bias = intercept_vector - np.sum(weights * mean_matrix, axis=1)
        return (
            cls(
                node_names=node_names,
                scaler_mean=mean_matrix,
                scaler_scale=scale_matrix,
                coef=coef_matrix,
                intercept=intercept_vector,
                weights=weights,
                bias=bias,
                platt_coef=np.asarray(platt_coef),
                platt_intercept=np.asarray(platt_intercept),
                platt_fitted=np.asarray(platt_fitted),
                platt_uses_decision=np.full(
                    len(node_names),
                    calibration_score_input == "decision_function",
                    dtype=bool,
                ),
            ),
            model_metadata,
        )

    def decision_scores(self, X: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        """Score the collapsed affine LR margin using NumPy float64."""
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected X shape (n, {self.feature_dim}), got {X.shape}."
            )
        blocks = []
        for start in range(0, X.shape[0], batch_size):
            block = np.asarray(X[start : start + batch_size], dtype=np.float64)
            blocks.append(block @ self.weights.T + self.bias)
        return np.vstack(blocks) if blocks else np.empty((0, len(self.node_names)))

    def raw_probabilities(self, X: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        """Return uncalibrated LR probabilities from the collapsed affine map."""
        return _sigmoid(self.decision_scores(X, batch_size=batch_size))

    def calibrated_probabilities(
        self, raw: np.ndarray, *, decision: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Apply full-OOF maps on their declared score scale."""
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != len(self.node_names):
            raise ValueError("raw probability matrix does not match bundle nodes.")
        if decision is None:
            bounded = np.clip(
                raw, np.finfo(np.float64).eps, 1.0 - np.finfo(np.float64).eps
            )
            decision = np.log(bounded) - np.log1p(-bounded)
        decision = np.asarray(decision, dtype=np.float64)
        if decision.shape != raw.shape:
            raise ValueError("decision score matrix does not match raw probabilities.")
        calibration_score = np.where(
            self.platt_uses_decision[None, :], decision, raw
        )
        mapped = _sigmoid(
            calibration_score * self.platt_coef + self.platt_intercept
        )
        return np.where(self.platt_fitted[None, :], mapped, raw)

    def torch_probabilities(
        self,
        X: np.ndarray,
        *,
        device: str,
        dtype: str = "float32",
        batch_size: int = 4096,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batched torch scoring on CPU or GPU, returning raw and calibrated."""
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("torch is required for --device cpu/cuda scoring.") from exc
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64.")
        torch_dtype = torch.float32 if dtype == "float32" else torch.float64
        target = torch.device(device)
        weights = torch.as_tensor(self.weights, dtype=torch_dtype, device=target)
        bias = torch.as_tensor(self.bias, dtype=torch_dtype, device=target)
        cal_coef = torch.as_tensor(self.platt_coef, dtype=torch_dtype, device=target)
        cal_intercept = torch.as_tensor(
            self.platt_intercept, dtype=torch_dtype, device=target
        )
        cal_fitted = torch.as_tensor(self.platt_fitted, dtype=torch.bool, device=target)
        cal_uses_decision = torch.as_tensor(
            self.platt_uses_decision, dtype=torch.bool, device=target
        )
        raw_blocks = []
        calibrated_blocks = []
        with torch.inference_mode():
            for start in range(0, len(X), batch_size):
                block = torch.as_tensor(
                    np.asarray(X[start : start + batch_size]),
                    dtype=torch_dtype,
                    device=target,
                )
                decision = block @ weights.T + bias
                raw = torch.sigmoid(decision)
                calibration_score = torch.where(
                    cal_uses_decision[None, :], decision, raw
                )
                mapped = torch.sigmoid(
                    calibration_score * cal_coef + cal_intercept
                )
                calibrated = torch.where(cal_fitted[None, :], mapped, raw)
                raw_blocks.append(raw.cpu().numpy())
                calibrated_blocks.append(calibrated.cpu().numpy())
        shape = (0, len(self.node_names))
        raw_out = np.vstack(raw_blocks) if raw_blocks else np.empty(shape)
        cal_out = np.vstack(calibrated_blocks) if calibrated_blocks else np.empty(shape)
        return raw_out, cal_out

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            node_names=np.asarray(self.node_names, dtype=np.str_),
            scaler_mean=self.scaler_mean,
            scaler_scale=self.scaler_scale,
            coef=self.coef,
            intercept=self.intercept,
            weights=self.weights,
            bias=self.bias,
            platt_coef=self.platt_coef,
            platt_intercept=self.platt_intercept,
            platt_fitted=self.platt_fitted.astype(np.uint8),
            platt_uses_decision=self.platt_uses_decision.astype(np.uint8),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "LogisticWeightBundle":
        with np.load(path, allow_pickle=False) as payload:
            return cls(
                node_names=[str(value) for value in payload["node_names"]],
                scaler_mean=payload["scaler_mean"],
                scaler_scale=payload["scaler_scale"],
                coef=payload["coef"],
                intercept=payload["intercept"],
                weights=payload["weights"],
                bias=payload["bias"],
                platt_coef=payload["platt_coef"],
                platt_intercept=payload["platt_intercept"],
                platt_fitted=payload["platt_fitted"].astype(bool),
                platt_uses_decision=(
                    payload["platt_uses_decision"].astype(bool)
                    if "platt_uses_decision" in payload.files
                    else np.zeros(len(payload["node_names"]), dtype=bool)
                ),
            )


def _fixed_logistic_spec(config: Mapping[str, Any]):
    model_cfg = config.get("model") or {}
    if model_cfg.get("family", "logistic") != "logistic":
        raise ValueError("This exporter accepts only the logistic model family.")
    if model_cfg.get("search_grid") is not None:
        raise ValueError(
            "Deployment requires a selected fixed operating point, not a search grid."
        )
    params = model_cfg.get("params")
    if not isinstance(params, dict) or not params:
        raise ValueError("Deployment requires a complete fixed model.params mapping.")
    spec = build_model("logistic", random_state=int(model_cfg.get("random_state", 0)))
    spec.pipeline.set_params(**params)
    spec.param_grid = []
    assert_no_class_weight(spec)
    _single_layer(spec)
    return spec


def _model_fit_signature(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return fit-affecting fixed-LR settings after sklearn defaults resolve."""
    spec = _fixed_logistic_spec(config)
    params = spec.pipeline.get_params()
    keys = (
        "layer__layer",
        "clf__C",
        "clf__penalty",
        "clf__solver",
        "clf__class_weight",
        "clf__dual",
        "clf__fit_intercept",
        "clf__intercept_scaling",
        "clf__l1_ratio",
        "clf__max_iter",
        "clf__tol",
        "clf__warm_start",
        "clf__random_state",
    )
    return {key: params[key] for key in keys}


def _rank_preserving_calibrator_nodes(
    payload: Mapping[str, Any], source_nodes: Sequence[str]
) -> Tuple[Sequence[str], Dict[str, Any]]:
    """Select fitted positive-slope maps in source label order."""
    source_index = {name: index for index, name in enumerate(source_nodes)}
    declared = [str(name) for name in payload.get("node_names", [])]
    if not declared or len(set(declared)) != len(declared):
        raise ValueError("Calibration artifact has an empty or duplicated node list.")
    unknown = [name for name in declared if name not in source_index]
    if unknown:
        raise ValueError(f"Calibration artifact contains unknown node(s): {unknown[:3]}")
    calibrators = payload.get("calibrators")
    if not isinstance(calibrators, Mapping):
        raise ValueError("Calibration artifact has no calibrators mapping.")

    eligible = []
    excluded: Dict[str, str] = {}
    for node in sorted(declared, key=source_index.__getitem__):
        mapping = calibrators.get(node)
        if not isinstance(mapping, Mapping):
            raise ValueError(f"Calibration artifact has no map for {node!r}.")
        coef = float(mapping.get("coef", float("nan")))
        if not bool(mapping.get("fitted", False)):
            excluded[node] = "unfitted"
        elif not np.isfinite(coef):
            excluded[node] = "nonfinite_slope"
        elif coef <= 0:
            excluded[node] = "nonpositive_slope"
        else:
            eligible.append(node)
    if not eligible:
        raise ValueError("Calibration artifact has no fitted positive-slope nodes.")
    return eligible, {
        "policy": "fitted full-OOF Platt slope > 0",
        "n_declared": len(declared),
        "n_exported": len(eligible),
        "n_excluded": len(excluded),
        "excluded_nodes": excluded,
    }


def _validate_calibration_source(
    source_config: Mapping[str, Any],
    calibration_manifest: Mapping[str, Any],
    source_folds: FoldSet,
) -> Dict[str, Any]:
    """Require OOF calibration from the exact deployed fixed representation."""
    calibration_config = calibration_manifest.get("config") or {}
    source_signature = _model_fit_signature(source_config)
    calibration_signature = _model_fit_signature(calibration_config)
    if calibration_signature != source_signature:
        raise ValueError(
            "Calibration OOF model does not match the selected deployment model: "
            f"{calibration_signature!r} != {source_signature!r}."
        )
    source_cache = _repo_path((source_config.get("features") or {})["cache"])
    calibration_cache = _repo_path(
        (calibration_config.get("features") or {})["cache"]
    )
    source_cache_sha = sha256_file(source_cache)
    calibration_cache_sha = sha256_file(calibration_cache)
    if calibration_cache_sha != source_cache_sha:
        raise ValueError("Calibration OOF features differ from deployment features.")
    recorded_fold_hash = (calibration_manifest.get("folds") or {}).get("fold_hash")
    if recorded_fold_hash not in (None, source_folds.hash()):
        raise ValueError("Calibration OOF fold hash differs from deployment folds.")
    return {
        "model_fit_signature": source_signature,
        "feature_cache": str(calibration_cache),
        "feature_cache_sha256": calibration_cache_sha,
        "fold_hash": source_folds.hash(),
    }


def _training_context(
    config: Mapping[str, Any],
    run_dir: Path,
    calibration_run_dir: Path,
    calibrator_dir: Optional[Path] = None,
    enabled_tasks: Sequence[str] = TASKS,
) -> Tuple[Any, np.ndarray, FoldSet, Dict[str, LabelSpace], Dict[str, Any]]:
    calibrator_dir = calibration_run_dir if calibrator_dir is None else calibrator_dir
    data_cfg = config["data"]
    assert_file_sha256(
        _repo_path(data_cfg["db"]),
        data_cfg.get("db_sha256", ""),
        label="deployment database",
    )
    split_cfg = config.get("splits") or {}
    needs_og = split_cfg.get("grouping") in ("orthogroup", "cluster+orthogroup")
    og_db = data_cfg.get("og_db")
    if needs_og and not og_db:
        raise ValueError("Selected config needs data.og_db to reconstruct its labels.")
    support_floor = (
        split_cfg.get("min_positive_groups") is not None
        or split_cfg.get("min_negative_groups") is not None
    )
    dataset = load_dataset(
        _repo_path(data_cfg["db"]),
        _repo_path(data_cfg["fasta"]),
        min_positives=int(data_cfg.get("min_positives", 5)),
        apply_floor=not support_floor,
        holdout=str(data_cfg.get("holdout", "include")),
        orthogroup_map=(
            load_orthogroup_map(_repo_path(og_db)) if needs_og else None
        ),
    )
    if dataset.holdout_mode != "include":
        raise ValueError("Deployment must refit on the full characterized population.")
    feature_cfg = copy.deepcopy(config["features"])
    if feature_cfg.get("cache"):
        feature_cfg["cache"] = str(_repo_path(feature_cfg["cache"]))
    features = feature_set_from_config(feature_cfg, dataset.enzyme_ids)
    folds = FoldSet.from_json(run_dir / "folds.json")
    if folds.groups.shape[0] != dataset.n:
        raise ValueError("Persisted folds and reconstructed characterized data differ in rows.")

    spaces: Dict[str, LabelSpace] = {}
    reports: Dict[str, Any] = {}
    for task in enabled_tasks:
        unfiltered_space = dataset.task(task)
        with np.load(run_dir / f"predictions_{task}.npz", allow_pickle=True) as payload:
            source_ids = [str(value) for value in payload["enzyme_ids"]]
            source_nodes = [str(value) for value in payload["node_names"]]
            source_truth = np.asarray(payload["y_true"], dtype=int)
        if source_ids != list(dataset.enzyme_ids):
            raise ValueError(f"{task}: source prediction rows differ from the reconstructed data.")
        if source_truth.shape != (dataset.n, len(source_nodes)):
            raise ValueError(f"{task}: saved truth matrix does not match persisted rows/nodes.")
        if not np.isin(source_truth, (0, 1)).all():
            raise ValueError(f"{task}: saved truth matrix is not binary.")

        space = unfiltered_space
        if support_floor:
            filtered_space, report = apply_group_support_floor(
                unfiltered_space,
                folds.groups,
                min_positive_groups=int(split_cfg.get("min_positive_groups", 2)),
                min_negative_groups=int(split_cfg.get("min_negative_groups", 2)),
            )
            if source_nodes == list(filtered_space.node_names):
                space = filtered_space
                reports[task] = {
                    "support_floor_scope": "outer_model_estimation",
                    "support_floor_report": report,
                }
            elif source_nodes == list(unfiltered_space.node_names):
                # The global-configuration LR procedure applies its
                # group-support condition to *inner-CV objective eligibility*,
                # while retaining direct outer scores for every reportable
                # node.  Its deployment artifact therefore legitimately has
                # the unfiltered node list.  The saved prediction file is the
                # authority for that distinction; the subsequent calibrator
                # list narrows the exported modules when required.
                reports[task] = {
                    "support_floor_scope": "inner_cv_only",
                    "support_floor_report": report,
                }
            else:
                raise ValueError(
                    f"{task}: source prediction nodes match neither the "
                    "unfiltered nor group-support-filtered reconstructed label space."
                )
        if source_nodes != list(space.node_names):
            raise ValueError(f"{task}: source prediction nodes differ from reconstructed eligibility.")
        if not np.array_equal(source_truth, space.Y):
            mismatch_count = int(np.count_nonzero(source_truth != space.Y))
            raise ValueError(
                f"{task}: source artifact truth differs from the pinned database "
                f"at {mismatch_count} cells. Regenerate evaluation from the "
                "corrected database before deployment."
            )
        reports.setdefault(task, {})["training_label_matrix"] = {
            "source": f"{run_dir / f'predictions_{task}.npz'}:y_true",
            "sha256": hashlib.sha256(source_truth.tobytes()).hexdigest(),
            "matches_pinned_database": True,
        }
        calibration_prediction_path = calibration_run_dir / f"predictions_{task}.npz"
        with np.load(calibration_prediction_path, allow_pickle=True) as payload:
            calibration_ids = [str(value) for value in payload["enzyme_ids"]]
            calibration_nodes = [str(value) for value in payload["node_names"]]
            calibration_truth = np.asarray(payload["y_true"], dtype=int)
        if calibration_ids != source_ids:
            raise ValueError(f"{task}: calibration OOF rows differ from source rows.")
        if calibration_nodes != source_nodes:
            raise ValueError(f"{task}: calibration OOF nodes differ from source nodes.")
        if not np.array_equal(calibration_truth, source_truth):
            raise ValueError(f"{task}: calibration OOF truth differs from source truth.")

        calibrator_payload = _json(
            calibrator_dir / f"calibrators_{task}.json"
        )
        report_nodes, calibration_filter = _rank_preserving_calibrator_nodes(
            calibrator_payload, source_nodes
        )
        reports[task]["calibration_oof"] = {
            "predictions_source": str(calibration_prediction_path),
            "predictions_source_sha256": sha256_file(calibration_prediction_path),
            "truth_sha256": hashlib.sha256(calibration_truth.tobytes()).hexdigest(),
            "matches_source_truth": True,
            "calibrators_source": str(
                calibrator_dir / f"calibrators_{task}.json"
            ),
            "score_input": calibrator_payload.get(
                "score_input", "raw_probability"
            ),
            **calibration_filter,
        }
        spaces[task] = select_nodes(space, report_nodes)
    return dataset, features.X, folds, spaces, reports


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "numpy"
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_deployment(
    run_dir: Path,
    out_dir: Path,
    *,
    selection_record: Path = DEFAULT_SELECTION_RECORD,
    calibration_run_dir: Optional[Path] = None,
    calibrator_dir: Optional[Path] = None,
    n_jobs: int = 1,
    reference_cache: Optional[Path] = None,
    device: str = "auto",
    dtype: str = "float32",
    batch_size: int = 4096,
    allow_dirty: bool = False,
) -> Path:
    """Fit, export, optionally score, and atomically publish one deployment."""
    run_dir = run_dir.resolve()
    calibration_run_dir = (
        run_dir if calibration_run_dir is None else calibration_run_dir.resolve()
    )
    calibrator_dir = (
        calibration_run_dir if calibrator_dir is None else calibrator_dir.resolve()
    )
    if out_dir.exists():
        raise FileExistsError(f"Deployment output already exists: {out_dir}")
    if not (run_dir / "manifest.json").is_file():
        raise ValueError("Source evaluation is incomplete; missing manifest.json.")
    source_manifest = _json(run_dir / "manifest.json")
    if source_manifest.get("promotion_status") not in (None, "frozen"):
        raise ValueError(
            "Source evaluation has no frozen promotion decision: "
            f"{source_manifest.get('promotion_status')}"
        )
    enabled_tasks = enabled_tasks_from_manifest(source_manifest)
    required = [
        "manifest.json",
        "folds.json",
        *(f"predictions_{task}.npz" for task in enabled_tasks),
    ]
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"Source evaluation is incomplete; missing {missing}.")
    calibration_required = [
        "manifest.json",
        "folds.json",
        *(f"predictions_{task}.npz" for task in enabled_tasks),
    ]
    calibration_missing = [
        name for name in calibration_required
        if not (calibration_run_dir / name).is_file()
    ]
    if calibration_missing:
        raise ValueError(
            f"Calibration evaluation is incomplete; missing {calibration_missing}."
        )
    calibrator_required = [
        "manifest.json",
        *(f"calibrators_{task}.json" for task in enabled_tasks),
    ]
    calibrator_missing = [
        name for name in calibrator_required if not (calibrator_dir / name).is_file()
    ]
    if calibrator_missing:
        raise ValueError(
            f"Calibrator artifact is incomplete; missing {calibrator_missing}."
        )
    run_hash = str(source_manifest.get("config_hash") or run_dir.name)
    if run_dir.name != run_hash:
        raise ValueError(f"Run directory {run_dir.name} does not match manifest hash {run_hash}.")
    config = source_manifest.get("config") or {}
    evaluation = config.get("evaluation") or {}
    if not evaluation.get("selection_eligible", False):
        raise ValueError(
            f"Source run {run_hash} is not selection-eligible; a sensitivity-surface "
            "winner cannot be promoted post hoc."
        )
    validate_frozen_selection(selection_record, run_hash)
    current_git = git_sha()
    if (current_git == "unknown" or current_git.endswith("-dirty")) and not allow_dirty:
        raise ValueError(
            f"Official deployment requires a clean identifiable commit; got {current_git}."
        )

    spec = _fixed_logistic_spec(config)
    if not (config.get("features") or {}).get("cache"):
        raise ValueError(
            "GPU logistic export currently requires one features.cache input."
        )
    layer = _single_layer(spec)
    folds = FoldSet.from_json(run_dir / "folds.json")
    calibration_manifest = _json(calibration_run_dir / "manifest.json")
    calibration_contract = _validate_calibration_source(
        config, calibration_manifest, folds
    )
    calibration_folds = FoldSet.from_json(calibration_run_dir / "folds.json")
    if calibration_folds.hash() != folds.hash():
        raise ValueError("Calibration folds.json differs from deployment folds.json.")
    calibrator_manifest = _json(calibrator_dir / "manifest.json")
    if calibrator_dir != calibration_run_dir:
        recorded_source = calibrator_manifest.get("source_run")
        if recorded_source is None or Path(recorded_source).resolve() != calibration_run_dir:
            raise ValueError(
                "Corrected calibrator artifact does not name the matched OOF source run."
            )
        recorded_source_sha = calibrator_manifest.get("source_manifest_sha256")
        actual_source_sha = sha256_file(calibration_run_dir / "manifest.json")
        if recorded_source_sha != actual_source_sha:
            raise ValueError(
                "Corrected calibrator artifact source-manifest hash does not match."
            )
    dataset, X, folds, spaces, context_reports = _training_context(
        config,
        run_dir,
        calibration_run_dir,
        calibrator_dir,
        enabled_tasks,
    )
    if source_manifest.get("folds", {}).get("fold_hash") not in (None, folds.hash()):
        raise ValueError("folds.json hash differs from the source manifest.")
    X_fixed = materialize_fixed_representation(
        spec.with_layers(X.shape[1] if X.ndim == 3 else 1), X
    )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as tmp:
        staging = Path(tmp)
        task_manifest: Dict[str, Any] = {}
        bundles: Dict[str, LogisticWeightBundle] = {}
        for task in enabled_tasks:
            space = spaces[task]
            calibrator_path = calibrator_dir / f"calibrators_{task}.json"
            calibrator_payload = _json(calibrator_path)
            fitted = fit_final_models(
                spec, X_fixed, space, folds, n_jobs=n_jobs
            )
            bundle, model_metadata = LogisticWeightBundle.from_estimators(
                fitted,
                space.node_names,
                calibrator_payload["calibrators"],
                calibration_score_input=str(
                    calibrator_payload.get("score_input", "raw_probability")
                ),
            )
            # The portable bundle deliberately scores in float64.  sklearn
            # otherwise preserves a float32 input through the scaler and can
            # differ by a few 1e-8 solely because of arithmetic precision.
            # Compare both implementations under the bundle's declared
            # float64 semantics so this remains an algebraic parity check.
            X_parity = np.asarray(X_fixed, dtype=np.float64)
            expected = np.column_stack(
                [fitted[node].predict_proba(X_parity)[:, 1] for node in space.node_names]
            )
            collapsed = bundle.raw_probabilities(X_fixed, batch_size=batch_size)
            parity = float(np.max(np.abs(expected - collapsed)))
            if parity > 5e-12:
                raise RuntimeError(
                    f"{task}: collapsed weights differ from sklearn by {parity:.3g}."
                )
            weight_path = staging / f"weights_{task}.npz"
            metadata_path = staging / f"models_{task}.json"
            bundle.save(weight_path)
            descendants = {
                node: sorted(space.descendants.get(node, set()))
                for node in space.node_names
                if space.descendants.get(node)
            }
            write_json(
                {
                    "format_version": 1,
                    "task": task,
                    "node_names": list(space.node_names),
                    "feature_dim": bundle.feature_dim,
                    "representation": {"layer": layer},
                    "raw_score": "sigmoid(X @ weights.T + bias)",
                    "collapsed_from": {
                        "weights": "coef / scaler_scale",
                        "bias": "intercept - sum(weights * scaler_mean)",
                    },
                    "calibration": {
                        "method": calibrator_payload.get(
                            "method", "legacy_probability_l2_sigmoid"
                        ),
                        "score_input": calibrator_payload.get(
                            "score_input", "raw_probability"
                        ),
                        "target_encoding": calibrator_payload.get(
                            "target_encoding", "hard binary 0/1 (legacy)"
                        ),
                        "penalty": calibrator_payload.get(
                            "penalty", "L2 C=1 (legacy)"
                        ),
                    },
                    "hierarchy_policy": (
                        "scores are never modified for hierarchy closure and the "
                        "hypothesis release emits no thresholded calls"
                    ),
                    "descendants": descendants,
                    "models": model_metadata,
                    "training_parity_max_abs": parity,
                },
                metadata_path,
            )
            bundles[task] = bundle
            eligibility_path = calibration_run_dir / f"label_eligibility_{task}.tsv"
            task_manifest[task] = {
                "n_nodes": len(space.node_names),
                "weights": weight_path.name,
                "weights_sha256": sha256_file(weight_path),
                "model_metadata": metadata_path.name,
                "model_metadata_sha256": sha256_file(metadata_path),
                "calibrators_source": str(calibrator_path),
                "calibrators_source_sha256": sha256_file(calibrator_path),
                "eligibility_source": (
                    str(eligibility_path) if eligibility_path.is_file() else None
                ),
                "eligibility_source_sha256": (
                    sha256_file(eligibility_path) if eligibility_path.is_file() else None
                ),
                "training_parity_max_abs": parity,
                "training_label_matrix": context_reports[task]["training_label_matrix"],
                "calibration_oof": context_reports[task]["calibration_oof"],
            }

        reference_manifest: Optional[Dict[str, Any]] = None
        if reference_cache is not None:
            reference_cache = reference_cache.resolve()
            cache = EmbeddingCache.load(reference_cache)
            selected_device = _resolve_device(device)
            prediction_files: Dict[str, Any] = {}
            ids_array = np.asarray(cache.ids, dtype=np.str_)
            ids_hash = hashlib.sha256(
                "\n".join(cache.ids).encode("utf-8")
            ).hexdigest()
            for task, bundle in bundles.items():
                X_reference = materialize_bundle_features(
                    cache.array,
                    layer=layer,
                    expected_dim=bundle.feature_dim,
                    cache_metadata=cache.metadata,
                )
                if selected_device == "numpy":
                    decision = bundle.decision_scores(
                        X_reference, batch_size=batch_size
                    )
                    raw = _sigmoid(decision)
                    calibrated = bundle.calibrated_probabilities(
                        raw, decision=decision
                    )
                    parity = 0.0
                else:
                    raw, calibrated = bundle.torch_probabilities(
                        X_reference,
                        device=selected_device,
                        dtype=dtype,
                        batch_size=batch_size,
                    )
                    check_rows = min(512, X_reference.shape[0])
                    expected = bundle.raw_probabilities(
                        X_reference[:check_rows], batch_size=batch_size
                    )
                    parity = float(np.max(np.abs(expected - raw[:check_rows])))
                    tolerance = 2e-5 if dtype == "float32" else 1e-10
                    if parity > tolerance:
                        raise RuntimeError(
                            f"{task}: {selected_device}/{dtype} inference differs "
                            f"from NumPy float64 by {parity:.3g} (limit {tolerance})."
                        )
                prediction_path = staging / f"predictions_{task}.npz"
                np.savez_compressed(
                    prediction_path,
                    reference_ids=ids_array,
                    node_names=np.asarray(bundle.node_names, dtype=np.str_),
                    raw_probability=raw,
                    calibrated_probability=calibrated,
                    prediction_status=np.asarray(
                        ["unvalidated_FuncPred_AI_hypothesis"], dtype=np.str_
                    ),
                )
                prediction_files[task] = {
                    "path": prediction_path.name,
                    "sha256": sha256_file(prediction_path),
                    "backend_parity_max_abs": parity,
                }
            reference_manifest = {
                "cache": str(reference_cache),
                "cache_sha256": sha256_file(reference_cache),
                "cache_provenance": cache.provenance(),
                "n_reference_ids": len(cache.ids),
                "reference_id_order_sha256": ids_hash,
                "reference_id_order_stored_in": [
                    f"predictions_{task}.npz:reference_ids" for task in enabled_tasks
                ],
                "backend": selected_device,
                "dtype": dtype if selected_device != "numpy" else "float64",
                "predictions": prediction_files,
            }

        data_cfg = config["data"]
        feature_cfg = config["features"]
        source_feature_cache = _repo_path(feature_cfg["cache"])
        manifest_path = staging / "deployment_manifest.json"
        write_json(
            {
                "format_version": 1,
                "source_run": {
                    "path": str(run_dir),
                    "config_hash": run_hash,
                    "manifest_sha256": sha256_file(run_dir / "manifest.json"),
                    "evaluation_git_sha": source_manifest.get("git_sha"),
                    "fold_hash": folds.hash(),
                    "score_semantics": (
                        "sklearn binary logistic decision score -> matched full-OOF "
                        "calibration map; no thresholded annotation call"
                    ),
                },
                "calibration_run": {
                    "path": str(calibration_run_dir),
                    "config_hash": calibration_manifest.get("config_hash"),
                    "manifest_sha256": sha256_file(
                        calibration_run_dir / "manifest.json"
                    ),
                    **calibration_contract,
                },
                "calibrator_artifact": {
                    "path": str(calibrator_dir),
                    "manifest_sha256": sha256_file(
                        calibrator_dir / "manifest.json"
                    ),
                    "status": calibrator_manifest.get("status"),
                    "selected_method": calibrator_manifest.get(
                        "selected_method"
                    ),
                },
                "selection_record": {
                    "path": str(selection_record.resolve()),
                    "sha256": sha256_file(selection_record),
                },
                "training_data": {
                    "database": str(_repo_path(data_cfg["db"])),
                    "database_sha256": sha256_file(_repo_path(data_cfg["db"])),
                    "fasta": str(_repo_path(data_cfg["fasta"])),
                    "fasta_sha256": sha256_file(_repo_path(data_cfg["fasta"])),
                    "n_characterized": dataset.n,
                },
                "features": {
                    "name": feature_cfg.get("name"),
                    "cache": str(source_feature_cache),
                    "cache_sha256": sha256_file(source_feature_cache),
                    "layer": layer,
                    "feature_dim": int(X_fixed.shape[1]),
                },
                "ontology": {
                    "schema": str(DEFAULT_SCHEMA),
                    "schema_sha256": sha256_file(DEFAULT_SCHEMA),
                    "hierarchy_policy": "diagnostic only; no score closure or thresholded call",
                },
                "software": {
                    "deployment_git_sha": current_git,
                    "dirty_allowed": bool(allow_dirty),
                },
                "tasks": task_manifest,
                "reference_scoring": reference_manifest,
            },
            manifest_path,
        )
        # Publish only after every file and parity check succeeds. The rename is
        # atomic at the directory-entry level on the same filesystem.
        os.replace(staging, out_dir)
    return out_dir / "deployment_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--selection-record", type=Path, default=DEFAULT_SELECTION_RECORD)
    parser.add_argument(
        "--calibration-run-dir",
        type=Path,
        default=None,
        help=(
            "Fixed-model OOF artifact supplying matched full-OOF Platt maps; "
            "defaults to --run-dir."
        ),
    )
    parser.add_argument(
        "--calibrator-dir",
        type=Path,
        default=None,
        help=(
            "Versioned calibrator artifact derived from --calibration-run-dir; "
            "defaults to the calibration run itself for legacy compatibility."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-jobs", type=int, default=min(40, os.cpu_count() or 1))
    parser.add_argument("--reference-cache", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "numpy", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="development only: record and permit a dirty deployment implementation",
    )
    args = parser.parse_args()
    if args.n_jobs == 0 or args.n_jobs < -1:
        parser.error("--n-jobs must be >= 1 or -1.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir or DEFAULT_DEPLOYMENTS / run_dir.name
    manifest = build_deployment(
        run_dir,
        out_dir,
        selection_record=args.selection_record,
        calibration_run_dir=args.calibration_run_dir,
        calibrator_dir=args.calibrator_dir,
        n_jobs=args.n_jobs,
        reference_cache=args.reference_cache,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        allow_dirty=args.allow_dirty,
    )
    print(f"deployment: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
