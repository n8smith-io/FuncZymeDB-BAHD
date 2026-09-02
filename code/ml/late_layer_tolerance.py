#!/usr/bin/env python3
"""Paired late-layer tolerance study for fixed LR and cosine-kNN heads.

Every layer is compared with the final layer of the same ESMC model and head,
using the common LOUGO@70 OOF rows and union-group bootstrap.  This isolates
representation depth from head/hyperparameter search.  The analysis is a
sensitivity interpretation and cannot select a deployment configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from metrics import paired_group_bootstrap_macro_aupr  # noqa: E402

FINAL_LAYER = {"esmc_600m": 35, "esmc_6b": 79}
ENDPOINTS = ("class", "superclass", "pathway", "donor")


def fixed_head(row: pd.Series) -> bool:
    params = json.loads(row["params"])
    if row["family"] == "logistic":
        return params == {
            "clf__C": 0.1,
            "clf__penalty": "l2",
            "clf__solver": "lbfgs",
        }
    if row["family"] == "knn":
        return params == {"clf__metric": "cosine", "clf__n_neighbors": 5}
    return False


def load_groups(path: Path, enzyme_ids: Sequence[str]) -> np.ndarray:
    table = pd.read_csv(path, sep="\t", dtype=str)
    mapping = dict(zip(table["enzyme_id"], table["group"]))
    missing = [enzyme_id for enzyme_id in enzyme_ids if enzyme_id not in mapping]
    if missing:
        raise ValueError(f"{len(missing)} enzyme IDs missing from {path}")
    return np.asarray([mapping[enzyme_id] for enzyme_id in enzyme_ids])


def load_prediction(results_dir: Path, config_hash: str, task: str) -> Dict[str, Any]:
    path = results_dir / config_hash / f"predictions_{task}.npz"
    with np.load(path, allow_pickle=True) as payload:
        return {
            "enzyme_ids": [str(value) for value in payload["enzyme_ids"]],
            "node_names": [str(value) for value in payload["node_names"]],
            "y_true": np.asarray(payload["y_true"], dtype=int),
            "y_score": np.asarray(payload["y_score"], dtype=float),
        }


def endpoint_columns(node_names: Sequence[str], endpoint: str) -> List[int]:
    if endpoint == "donor":
        return list(range(len(node_names)))
    return [
        index
        for index, name in enumerate(node_names)
        if name.startswith(endpoint + "::")
    ]


def one_comparison(
    row: Dict[str, Any],
    final_row: Dict[str, Any],
    endpoint: str,
    *,
    results_dir: Path,
    groups_path: Path,
    n_boot: int,
) -> Dict[str, Any]:
    task = "donor" if endpoint == "donor" else "acceptor"
    arm = load_prediction(results_dir, str(row["config_hash"]), task)
    final = load_prediction(results_dir, str(final_row["config_hash"]), task)
    if arm["enzyme_ids"] != final["enzyme_ids"] or arm["node_names"] != final["node_names"]:
        raise ValueError("late-layer comparison artifacts do not share rows/nodes")
    if not np.array_equal(arm["y_true"], final["y_true"]):
        raise ValueError("late-layer comparison artifacts do not share truth")
    groups = load_groups(groups_path, arm["enzyme_ids"])
    columns = endpoint_columns(arm["node_names"], endpoint)
    report = paired_group_bootstrap_macro_aupr(
        arm["y_true"],
        arm["y_score"],
        final["y_score"],
        groups,
        columns,
        n_boot=n_boot,
        random_state=0,
    )
    point = float(row[f"{endpoint}_macro_aupr"])
    final_point = float(final_row[f"{endpoint}_macro_aupr"])
    return {
        "model": row["model"],
        "family": row["family"],
        "layer": int(row["layer"]),
        "final_layer": int(final_row["layer"]),
        "distance_from_final": int(final_row["layer"] - row["layer"]),
        "endpoint": endpoint,
        "config_hash": row["config_hash"],
        "final_config_hash": final_row["config_hash"],
        "macro_aupr": point,
        "final_macro_aupr": final_point,
        "delta_from_final": float(report["difference"]),
        "delta_lower": float(report.get("lower", np.nan)),
        "delta_upper": float(report.get("upper", np.nan)),
        "n_nodes": int(report["n_nodes_observed"]),
        "n_boot_used": int(report["n_boot_used"]),
        "paired_noninferior_to_final_margin_0.03": bool(
            float(report.get("lower", -np.inf)) > -0.03
        ),
    }


def build_tables(
    surface_path: Path,
    results_dir: Path,
    groups_path: Path,
    *,
    max_distance: int,
    n_boot: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    surface = pd.read_csv(surface_path, sep="\t")
    surface = surface[surface.apply(fixed_head, axis=1)].copy()
    surface["final_layer"] = surface["model"].map(FINAL_LAYER)
    surface = surface[
        (surface["layer"] <= surface["final_layer"])
        & (surface["layer"] >= surface["final_layer"] - max_distance)
    ]

    work = []
    for (model, family), frame in surface.groupby(["model", "family"]):
        final = frame[frame["layer"] == FINAL_LAYER[model]]
        if len(final) != 1:
            raise ValueError(f"expected one final-layer row for {model}/{family}")
        final_row = final.iloc[0].to_dict()
        for _, row in frame.iterrows():
            for endpoint in ENDPOINTS:
                work.append((row.to_dict(), final_row, endpoint))

    rows = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(one_comparison)(
            row,
            final,
            endpoint,
            results_dir=results_dir,
            groups_path=groups_path,
            n_boot=n_boot,
        )
        for row, final, endpoint in work
    )
    tolerance = pd.DataFrame(rows)
    best = tolerance.groupby(["model", "family", "endpoint"])["macro_aupr"].transform("max")
    tolerance["late_zone_best_macro_aupr"] = best
    tolerance["regret_from_late_zone_best"] = tolerance["macro_aupr"] - best
    for margin in (0.005, 0.01, 0.02, 0.03):
        label = str(margin).replace(".", "p")
        tolerance[f"within_late_best_{label}"] = (
            tolerance["regret_from_late_zone_best"] >= -margin
        )

    concordance = []
    for model, frame in tolerance.groupby("model"):
        for endpoint, endpoint_frame in frame.groupby("endpoint"):
            pivot = endpoint_frame.pivot(
                index="layer", columns="family", values="macro_aupr"
            ).dropna()
            if len(pivot) < 3:
                continue
            concordance.append(
                {
                    "model": model,
                    "endpoint": endpoint,
                    "n_common_layers": len(pivot),
                    "spearman_rho_lr_vs_knn": float(
                        spearmanr(pivot["logistic"], pivot["knn"]).statistic
                    ),
                    "pearson_r_lr_vs_knn": float(
                        pearsonr(pivot["logistic"], pivot["knn"]).statistic
                    ),
                    "lr_best_layer": int(pivot["logistic"].idxmax()),
                    "knn_best_layer": int(pivot["knn"].idxmax()),
                }
            )
    return tolerance, pd.DataFrame(concordance)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--surface",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/model_selection_parameter_surface.tsv",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=REPO_ROOT / "data/ml/results"
    )
    parser.add_argument(
        "--groups",
        type=Path,
        default=REPO_ROOT / "data/ml/results/3c69acd2cc96/groups.tsv",
    )
    parser.add_argument("--max-distance", type=int, default=7)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/ml/eval/late_layer_tolerance.tsv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tolerance, concordance = build_tables(
        args.surface,
        args.results_dir,
        args.groups,
        max_distance=args.max_distance,
        n_boot=args.n_boot,
        n_jobs=args.n_jobs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tolerance.sort_values(["endpoint", "model", "family", "layer"]).to_csv(
        args.output, sep="\t", index=False
    )
    concordance_path = args.output.with_name("late_layer_head_concordance.tsv")
    concordance.sort_values(["endpoint", "model"]).to_csv(
        concordance_path, sep="\t", index=False
    )
    print(f"wrote {args.output}")
    print(f"wrote {concordance_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
