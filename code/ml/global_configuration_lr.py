#!/usr/bin/env python3
"""Nested selection of one complete LR configuration across all label nodes.

This module implements the estimand registered in ``code/ml/methods.md``.
It deliberately does not use :func:`evaluation.evaluate`: that function tunes
one classifier independently for every (node, outer-fold) cell, while this
procedure must select one ESMC size/layer/C tuple for the complete label panel.

The expensive run is shardable by outer fold.  Each shard performs a common
group-aware inner CV, selects one complete configuration, refits that
configuration on the outer-training rows, and predicts the untouched outer
group.  A separate all-data shard selects the configuration to refit for
deployment.  ``assemble`` refuses partial or mismatched shards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "code" / "ml") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code" / "ml"))

from data import (  # noqa: E402
    LabelSpace,
    apply_group_support_floor,
    assert_file_sha256,
    load_dataset,
    load_orthogroup_map,
)
from features import EmbeddingCache  # noqa: E402
from metrics import score_matrix_metric_suite  # noqa: E402
from provenance import config_hash, git_sha, write_json  # noqa: E402
from splitters import Fold, FoldSet, check_fold_integrity  # noqa: E402

REQUIRED_GATE_SECTIONS = {
    "evaluation_reporting",
    "historical_selection_procedure",
    "deployment_hypothesis_release",
    "assay_validation",
}


@dataclass(frozen=True, order=True)
class CompleteConfig:
    """One representation and LR operating point shared by every node."""

    model_size: str
    cache: str
    layer: int
    C: float
    solver: str = "lbfgs"
    penalty: str = "l2"

    @property
    def key(self) -> str:
        return f"{self.model_size}:L{self.layer}:{self.penalty}:{self.solver}:C{self.C:g}"


def load_config(path: Path | str) -> Dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("PyYAML is required for the global-configuration LR config") from exc
        return yaml.safe_load(text)
    return json.loads(text)


def sha256_path(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_acceptance_gate(config: Mapping[str, Any]) -> Dict[str, Any]:
    declaration = config.get("acceptance_gate")
    if not isinstance(declaration, Mapping):
        raise ValueError("acceptance_gate path and sha256 are required")
    path = Path(str(declaration.get("path", "")))
    expected = str(declaration.get("sha256", ""))
    if not path.is_file() or len(expected) != 64:
        raise ValueError("acceptance_gate must name an existing file and full SHA256")
    observed = sha256_path(path)
    if observed != expected:
        raise ValueError(f"acceptance gate hash mismatch: {observed} != {expected}")
    gate = load_config(path)
    if gate.get("status") != "frozen":
        raise ValueError("acceptance gate status must be frozen")
    missing = sorted(REQUIRED_GATE_SECTIONS - set(gate))
    if missing:
        raise ValueError(f"acceptance gate is incomplete: {missing}")
    configured = config["selection"]
    # This validates the archived nested-selection procedure only.  The policy
    # explicitly prohibits reopening it to tune a deployment or assay model.
    frozen = gate["historical_selection_procedure"]
    if float(configured["donor_noninferiority_margin"]) != float(
        frozen["donor_noninferiority_margin"]
    ):
        raise ValueError("selector donor margin differs from the frozen gate")
    if float(configured["practical_tolerance"]) != float(
        frozen["acceptor_stage_practical_tolerance"]
    ):
        raise ValueError("selector practical tolerance differs from the frozen gate")
    if list(configured["objective_order"]) != list(frozen["objective_order"]):
        raise ValueError("selector objective order differs from the frozen gate")
    return {"path": str(path), "sha256": observed, "gate": gate}


def complete_configurations(config: Mapping[str, Any]) -> List[CompleteConfig]:
    """Expand the matched representation grid and reject unequal opportunity."""

    representations = config.get("representations")
    C_values = config.get("classifier", {}).get("C")
    if not isinstance(representations, list) or len(representations) != 2:
        raise ValueError("representations must declare exactly 600M and 6B")
    if not isinstance(C_values, list) or not C_values:
        raise ValueError("classifier.C must be a non-empty list")

    layer_counts = []
    out: List[CompleteConfig] = []
    names = []
    for item in representations:
        name = str(item.get("model_size", ""))
        cache = str(item.get("cache", ""))
        layers = item.get("layers")
        if not name or not cache or not isinstance(layers, list) or not layers:
            raise ValueError("each representation needs model_size, cache, and layers")
        if len(set(int(v) for v in layers)) != len(layers):
            raise ValueError(f"duplicate layer in {name}")
        names.append(name)
        layer_counts.append(len(layers))
        for layer in layers:
            for C in C_values:
                out.append(
                    CompleteConfig(
                        model_size=name,
                        cache=cache,
                        layer=int(layer),
                        C=float(C),
                        solver=str(config.get("classifier", {}).get("solver", "lbfgs")),
                        penalty=str(config.get("classifier", {}).get("penalty", "l2")),
                    )
                )
    if set(names) != {"ESMC-600M", "ESMC-6B"}:
        raise ValueError("model_size values must be ESMC-600M and ESMC-6B")
    if len(set(layer_counts)) != 1:
        raise ValueError("600M and 6B must receive the same number of layer candidates")
    keys = [candidate.key for candidate in out]
    if len(set(keys)) != len(keys):
        raise ValueError("complete configuration grid contains duplicates")
    return out


def common_inner_folds(
    train_idx: np.ndarray, groups: np.ndarray, *, n_splits: int
) -> List[Fold]:
    """Deterministic group-balanced folds common to every label and candidate."""

    train_idx = np.asarray(train_idx, dtype=int)
    local_groups = np.asarray(groups)[train_idx]
    unique, inverse = np.unique(local_groups, return_inverse=True)
    if len(unique) < n_splits:
        raise ValueError(
            f"inner CV requires {n_splits} groups, found {len(unique)}"
        )

    # Greedily balance group row counts.  Stable string ordering resolves equal
    # sizes, and the least-populated fold index resolves placement ties.
    sizes = np.bincount(inverse)
    ordered = sorted(range(len(unique)), key=lambda i: (-int(sizes[i]), str(unique[i])))
    allocation: Dict[Any, int] = {}
    fold_sizes = [0] * n_splits
    for group_i in ordered:
        fold_i = min(range(n_splits), key=lambda i: (fold_sizes[i], i))
        allocation[unique[group_i]] = fold_i
        fold_sizes[fold_i] += int(sizes[group_i])

    folds: List[Fold] = []
    all_local = np.arange(train_idx.size, dtype=int)
    for fold_i in range(n_splits):
        test = np.asarray(
            [i for i, group in enumerate(local_groups) if allocation[group] == fold_i],
            dtype=int,
        )
        train = np.setdiff1d(all_local, test, assume_unique=True)
        folds.append((train, test))
    check_fold_integrity(folds, local_groups)
    return folds


def fold_hash(folds: Sequence[Fold]) -> str:
    digest = hashlib.sha256()
    for train, test in folds:
        digest.update(np.asarray(train, dtype=np.int64).tobytes())
        digest.update(b"|")
        digest.update(np.asarray(test, dtype=np.int64).tobytes())
    return digest.hexdigest()


def viable_columns(space: LabelSpace, folds: Sequence[Fold]) -> np.ndarray:
    """Nodes whose classifier is two-class in every common inner training fold."""

    viable = np.ones(space.n_nodes, dtype=bool)
    for train, _ in folds:
        positives = space.Y[train].sum(axis=0)
        viable &= (positives > 0) & (positives < len(train))
    return viable


def endpoint_columns(spaces: Mapping[str, LabelSpace]) -> Dict[str, Tuple[str, np.ndarray]]:
    acceptor = spaces["acceptor"]
    out: Dict[str, Tuple[str, np.ndarray]] = {}
    for endpoint in ("class", "superclass", "pathway"):
        out[endpoint] = (
            "acceptor",
            np.asarray([level == endpoint for level in acceptor.levels], dtype=bool),
        )
    out["donor"] = ("donor", np.ones(spaces["donor"].n_nodes, dtype=bool))
    return out


def direct_endpoint_metrics(
    Y_true: np.ndarray,
    Y_score: np.ndarray,
    columns: Sequence[int],
    *,
    k_values: Sequence[int],
) -> Dict[str, float]:
    """Threshold-free discrimination and ranking metrics from direct scores."""

    metrics = score_matrix_metric_suite(
        Y_true, Y_score, columns, k_values=k_values
    )
    # Direct scores govern discrimination/ranking only. Coverage at a 0.5
    # operating point belongs to the independently calibrated decision branch.
    metrics.pop("coverage", None)
    return metrics


def _pipeline(candidate: CompleteConfig) -> Pipeline:
    if candidate.penalty != "l2" or candidate.solver != "lbfgs":
        raise ValueError(
            "the frozen global-configuration LR procedure permits only L2/lbfgs"
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=candidate.C,
                    penalty=candidate.penalty,
                    solver=candidate.solver,
                    max_iter=5000,
                    random_state=0,
                ),
            ),
        ]
    )


def _fit_score(
    candidate: CompleteConfig,
    X: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
) -> np.ndarray:
    model = _pipeline(candidate)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X[train], y[train])
    return np.asarray(model.predict_proba(X[test])[:, 1], dtype=float)


def score_complete_config(
    candidate: CompleteConfig,
    X: np.ndarray,
    spaces: Mapping[str, LabelSpace],
    folds: Sequence[Fold],
    viability: Mapping[str, np.ndarray],
    *,
    n_jobs: int,
) -> Dict[str, float]:
    """Return common-inner-OOF macro-AUPR at each registered endpoint."""

    scores: Dict[str, np.ndarray] = {
        task: np.full(space.Y.shape, np.nan, dtype=float)
        for task, space in spaces.items()
    }
    units = [
        (task, col, fold_i)
        for task, space in spaces.items()
        for col in np.flatnonzero(viability[task])
        for fold_i in range(len(folds))
    ]
    fitted = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_score)(
            candidate,
            X,
            spaces[task].Y[:, col],
            folds[fold_i][0],
            folds[fold_i][1],
        )
        for task, col, fold_i in units
    )
    for (task, col, fold_i), values in zip(units, fitted):
        scores[task][folds[fold_i][1], col] = values

    metrics: Dict[str, float] = {}
    for endpoint, (task, mask) in endpoint_columns(spaces).items():
        columns = np.flatnonzero(mask & viability[task])
        if not len(columns):
            raise RuntimeError(f"no inner-viable nodes for {endpoint}")
        values = [
            average_precision_score(spaces[task].Y[:, col], scores[task][:, col])
            for col in columns
        ]
        metrics[endpoint] = float(np.mean(values))
        metrics[f"{endpoint}_n_nodes"] = int(len(columns))
    return metrics


def choose_configuration(
    rows: Sequence[Mapping[str, Any]],
    *,
    donor_noninferiority_margin: float,
    practical_tolerance: float,
    model_preference: Sequence[str],
) -> Mapping[str, Any]:
    """Apply the frozen donor-first filter and deterministic practical ties."""

    active = list(rows)
    if not active:
        raise ValueError("cannot select from an empty result table")
    best_donor = max(float(row["donor"]) for row in active)
    active = [
        row
        for row in active
        if float(row["donor"]) >= best_donor - donor_noninferiority_margin
    ]
    stages = (
        lambda row: min(float(row["class"]), float(row["superclass"])),
        lambda row: (float(row["class"]) + float(row["superclass"])) / 2.0,
        lambda row: float(row["pathway"]),
    )
    for value in stages:
        best = max(value(row) for row in active)
        active = [row for row in active if value(row) >= best - practical_tolerance]

    preference = {name: i for i, name in enumerate(model_preference)}
    active.sort(
        key=lambda row: (
            preference.get(str(row["model_size"]), len(preference)),
            int(row["distance_from_final"]),
            abs(np.log10(float(row["C"])) - np.log10(0.1)),
            str(row["candidate_key"]),
        )
    )
    return active[0]


def _load_spaces_and_folds(config: Mapping[str, Any]) -> Tuple[Any, Dict[str, LabelSpace], FoldSet]:
    data_cfg = config["data"]
    assert_file_sha256(
        data_cfg["db"],
        data_cfg.get("db_sha256", ""),
        label="global-configuration LR database",
    )
    dataset = load_dataset(
        data_cfg["db"],
        data_cfg["fasta"],
        apply_floor=False,
        holdout="include",
        orthogroup_map=load_orthogroup_map(data_cfg["og_db"]),
    )
    source = Path(config["outer_folds"]["source"])
    folds = FoldSet.from_json(source)
    if len(folds.groups) != dataset.n:
        raise ValueError("source fold rows do not match the characterized dataset")
    id_source = config["outer_folds"].get("enzyme_ids_source")
    if id_source:
        with np.load(id_source, allow_pickle=True) as payload:
            source_ids = [str(value) for value in payload["enzyme_ids"]]
        if source_ids != dataset.enzyme_ids:
            raise ValueError("source fold row order does not match the characterized IDs")
    expected = config["outer_folds"].get("fold_hash")
    if expected and folds.hash() != expected:
        raise ValueError(f"outer fold hash mismatch: {folds.hash()} != {expected}")
    spaces: Dict[str, LabelSpace] = {}
    for task in ("acceptor", "donor"):
        spaces[task], _ = apply_group_support_floor(
            dataset.task(task), folds.groups, min_positive_groups=2, min_negative_groups=2
        )
    return dataset, spaces, folds


def _load_matrices(
    config: Mapping[str, Any], enzyme_ids: Sequence[str]
) -> Tuple[Dict[Tuple[str, int], np.ndarray], Dict[str, int]]:
    matrices: Dict[Tuple[str, int], np.ndarray] = {}
    final_layers: Dict[str, int] = {}
    for representation in config["representations"]:
        name = str(representation["model_size"])
        cache = EmbeddingCache.load(representation["cache"])
        rows = cache.matrix_for(enzyme_ids)
        final_layers[name] = cache.n_layers - 1
        for layer in representation["layers"]:
            layer = int(layer)
            if rows.ndim != 3 or not 0 <= layer < rows.shape[1]:
                raise ValueError(f"invalid {name} layer {layer} for {rows.shape}")
            matrices[(name, layer)] = np.ascontiguousarray(rows[:, layer, :])
    return matrices, final_layers


def _selection_rows(
    candidates: Sequence[CompleteConfig],
    matrices: Mapping[Tuple[str, int], np.ndarray],
    spaces: Mapping[str, LabelSpace],
    inner: Sequence[Fold],
    viability: Mapping[str, np.ndarray],
    final_layers: Mapping[str, int],
    *,
    n_jobs: int,
) -> List[Dict[str, Any]]:
    rows = []
    for index, candidate in enumerate(candidates, start=1):
        print(f"candidate {index}/{len(candidates)} {candidate.key}", flush=True)
        metrics = score_complete_config(
            candidate,
            matrices[(candidate.model_size, candidate.layer)],
            spaces,
            inner,
            viability,
            n_jobs=n_jobs,
        )
        rows.append(
            {
                **asdict(candidate),
                "candidate_key": candidate.key,
                "distance_from_final": final_layers[candidate.model_size] - candidate.layer,
                **metrics,
            }
        )
    return rows


def _refit_outer(
    selected: CompleteConfig,
    X: np.ndarray,
    spaces: Mapping[str, LabelSpace],
    train: np.ndarray,
    test: np.ndarray,
    *,
    n_jobs: int,
) -> Dict[str, np.ndarray]:
    units = [
        (task, col)
        for task, space in spaces.items()
        for col in range(space.n_nodes)
    ]
    values = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_score)(selected, X, space.Y[:, col], train, test)
        for task, col in units
        for space in (spaces[task],)
    )
    out = {
        task: np.full((len(test), space.n_nodes), np.nan, dtype=float)
        for task, space in spaces.items()
    }
    for (task, col), score in zip(units, values):
        out[task][:, col] = score
    return out


def run_selection(config: Mapping[str, Any], *, outer_fold: int | None, n_jobs: int) -> Path:
    acceptance = validate_acceptance_gate(config)
    candidates = complete_configurations(config)
    dataset, full_spaces, outer = _load_spaces_and_folds(config)
    matrices, final_layers = _load_matrices(config, dataset.enzyme_ids)
    result_dir = Path(config.get("output_dir", "data/ml/eval/global_configuration_lr")) / config_hash(dict(config))
    result_dir.mkdir(parents=True, exist_ok=True)
    technical = config["selection"]

    if outer_fold is None:
        train_global = np.arange(dataset.n, dtype=int)
        shard_name = "final_selection"
    else:
        if not 0 <= outer_fold < len(outer):
            raise ValueError(f"outer fold must be in [0, {len(outer) - 1}]")
        train_global, test_global = outer.folds[outer_fold]
        shard_name = f"outer_{outer_fold:02d}"

    inner = common_inner_folds(
        train_global, outer.groups, n_splits=int(config["inner_cv"]["n_splits"])
    )
    spaces = {
        task: LabelSpace(
            node_names=space.node_names,
            Y=space.Y[train_global],
            levels=space.levels,
            descendants=space.descendants,
        )
        for task, space in full_spaces.items()
    }
    viability = {task: viable_columns(space, inner) for task, space in spaces.items()}
    local_matrices = {key: value[train_global] for key, value in matrices.items()}
    rows = _selection_rows(
        candidates,
        local_matrices,
        spaces,
        inner,
        viability,
        final_layers,
        n_jobs=n_jobs,
    )
    selected_row = choose_configuration(
        rows,
        donor_noninferiority_margin=float(technical["donor_noninferiority_margin"]),
        practical_tolerance=float(technical["practical_tolerance"]),
        model_preference=technical["model_preference"],
    )
    selected = next(c for c in candidates if c.key == selected_row["candidate_key"])
    payload = {
        "procedure_config_hash": config_hash(dict(config)),
        "acceptance_gate": {key: acceptance[key] for key in ("path", "sha256")},
        "git_sha": git_sha(),
        "outer_fold": outer_fold,
        "outer_fold_hash": outer.hash(),
        "inner_fold_hash": fold_hash(inner),
        "inner_n_splits": len(inner),
        "viable_nodes": {task: int(mask.sum()) for task, mask in viability.items()},
        "selected": selected_row,
        "candidate_results": rows,
    }
    write_json(payload, result_dir / f"{shard_name}.json")
    if outer_fold is not None:
        scores = _refit_outer(
            selected,
            matrices[(selected.model_size, selected.layer)],
            full_spaces,
            train_global,
            test_global,
            n_jobs=n_jobs,
        )
        np.savez_compressed(
            result_dir / f"{shard_name}.npz",
            test_indices=test_global,
            acceptor=scores["acceptor"],
            donor=scores["donor"],
            acceptor_node_names=np.asarray(full_spaces["acceptor"].node_names, dtype=object),
            donor_node_names=np.asarray(full_spaces["donor"].node_names, dtype=object),
        )
    return result_dir


def assemble(config: Mapping[str, Any]) -> Path:
    acceptance = validate_acceptance_gate(config)
    dataset, spaces, outer = _load_spaces_and_folds(config)
    result_dir = Path(config.get("output_dir", "data/ml/eval/global_configuration_lr")) / config_hash(dict(config))
    Y_score = {
        task: np.full(space.Y.shape, np.nan, dtype=float) for task, space in spaces.items()
    }
    final_path = result_dir / "final_selection.json"
    if not final_path.exists():
        raise FileNotFoundError("missing all-data final_selection.json")
    final_selection = json.loads(final_path.read_text(encoding="utf-8"))
    if final_selection["procedure_config_hash"] != config_hash(dict(config)):
        raise ValueError("config hash mismatch in final_selection.json")
    selections = []
    for fold_i, (_, expected_test) in enumerate(outer):
        stem = result_dir / f"outer_{fold_i:02d}"
        if not stem.with_suffix(".json").exists() or not stem.with_suffix(".npz").exists():
            raise FileNotFoundError(f"missing global-configuration LR shard {stem.name}")
        doc = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        if doc["procedure_config_hash"] != config_hash(dict(config)):
            raise ValueError(f"config hash mismatch in {stem.name}")
        with np.load(stem.with_suffix(".npz"), allow_pickle=True) as shard:
            test = shard["test_indices"].astype(int)
            if not np.array_equal(test, expected_test):
                raise ValueError(f"outer test rows mismatch in {stem.name}")
            for task in spaces:
                Y_score[task][test] = shard[task]
        selections.append(doc["selected"])
    for task, scores in Y_score.items():
        if np.isnan(scores).any():
            raise RuntimeError(f"assembled {task} OOF matrix is incomplete")
        np.savez_compressed(
            result_dir / f"predictions_{task}.npz",
            enzyme_ids=np.asarray(dataset.enzyme_ids, dtype=object),
            node_names=np.asarray(spaces[task].node_names, dtype=object),
            y_true=spaces[task].Y,
            y_score=scores,
        )
        endpoint_metrics: Dict[str, Dict[str, float]] = {}
        if task == "donor":
            endpoint_metrics["donor"] = direct_endpoint_metrics(
                spaces[task].Y,
                scores,
                list(range(spaces[task].n_nodes)),
                k_values=(1,),
            )
        else:
            for endpoint in ("class", "superclass", "pathway"):
                columns = [
                    index
                    for index, level in enumerate(spaces[task].levels)
                    if level == endpoint
                ]
                endpoint_metrics[endpoint] = direct_endpoint_metrics(
                    spaces[task].Y,
                    scores,
                    columns,
                    k_values=(1, 3),
                )
        write_json(
            {
                "task": task,
                "procedure": "global_complete_configuration_lr",
                "evaluation_contract": {
                    "regime": "lougo_70_pid",
                    "role": "candidate_procedure",
                    "selection_eligible": True,
                    "selection_unit": "complete_configuration",
                },
                "folds": outer.summary(),
                "endpoints": endpoint_metrics,
                "score_semantics": (
                    "direct outer OOF probability-like LR score before calibration"
                ),
            },
            result_dir / f"metrics_{task}.json",
        )
    outer.to_json(result_dir / "folds.json")
    with open(result_dir / "groups.tsv", "w", encoding="utf-8") as handle:
        handle.write("enzyme_id\tgroup\n")
        for enzyme_id, group in zip(dataset.enzyme_ids, outer.groups):
            handle.write(f"{enzyme_id}\t{group}\n")
    write_json(
        {
            "procedure_config_hash": config_hash(dict(config)),
            "acceptance_gate": {key: acceptance[key] for key in ("path", "sha256")},
            "outer_fold_hash": outer.hash(),
            "n_outer_folds": len(outer),
            "selected_configuration_by_outer_fold": selections,
            "deployment_configuration": final_selection["selected"],
        },
        result_dir / "assembled.json",
    )
    return result_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one outer shard or the final selection")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--outer-fold", type=int)
    run.add_argument("--n-jobs", type=int, default=min(40, os.cpu_count() or 1))
    assembly = sub.add_parser("assemble", help="assemble all completed outer shards")
    assembly.add_argument("--config", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "run":
        path = run_selection(config, outer_fold=args.outer_fold, n_jobs=args.n_jobs)
    else:
        path = assemble(config)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
