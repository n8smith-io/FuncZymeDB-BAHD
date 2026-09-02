#!/usr/bin/env python3
"""Build point, paired-contrast, and parameter-surface result tables.

The inputs are completed LOUGO@70 artifacts.  This script does not refit a
model or resample predictions; it only normalizes already-computed summaries
and paired group-bootstrap reports into reviewer-facing TSV files. Eligibility
is carried by ``selection_status``: the point table also retains one retired
context row and the explicitly marked post-panel shared-trunk sensitivity.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data/ml/eval"
ENDPOINTS = ("class", "superclass", "pathway", "donor")
EXPLORATORY_ARM_KEY = "esmc600m-layer35-multitask-mlp-d1_w256_relu"
EXPLORATORY_ARM_LABEL = (
    "ESMC-600M shared-trunk MLP d1/w256/ReLU (10-seed exploratory)"
)


POINT_META: Mapping[str, Mapping[str, str]] = {
    "ESMC-600M logistic (L35, C=0.1)": {
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "L2 logistic regression, C=0.1",
        "selection_status": "selection-eligible pinned candidate",
    },
    "ESMC-600M kNN (cosine, k=5)": {
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "distance-weighted kNN, cosine, k=5",
        "selection_status": "selection-eligible registered baseline",
    },
    "ESMC-600M kNN (Euclidean, k=5)": {
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "distance-weighted kNN, Euclidean, k=5",
        "selection_status": "matched reviewer diagnostic",
    },
    "ESMC-600M SVM (RBF, tuned)": {
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "RBF SVM, group-aware tuned",
        "selection_status": "completed classifier-panel candidate",
    },
    "ESMC-600M nested all-layer LR": {
        "feature_input": "ESMC-600M all cached layers",
        "prediction_head": "per-node nested logistic regression",
        "selection_status": "retired unstable estimand; context only",
    },
    "ESMC-6B logistic (L79)": {
        "feature_input": "ESMC-6B final layer 79",
        "prediction_head": "L2 logistic regression, C=0.1",
        "selection_status": "selection-eligible pinned candidate",
    },
    "ESM3 structure embedding LR": {
        "feature_input": "ESM3 structure-conditioned embedding (E)",
        "prediction_head": "L2 logistic regression, C=0.1",
        "selection_status": "selection-eligible representation candidate",
    },
    "ESM3 function-logit LR": {
        "feature_input": "ESM3 function logits (FL)",
        "prediction_head": "L2 logistic regression, C=0.1",
        "selection_status": "selection-eligible representation candidate",
    },
    "ESM3 E + FL logistic": {
        "feature_input": "ESM3 concatenated E + FL",
        "prediction_head": "L2 logistic regression, C=0.1",
        "selection_status": "selection-eligible representation candidate",
    },
    "MMseqs2 sequence NN": {
        "feature_input": "pinned sequence alignments",
        "prediction_head": "nearest-positive label transfer",
        "selection_status": "selection-eligible transfer baseline",
    },
    "Foldseek structure NN (lDDT)": {
        "feature_input": "ESMFold2 structures and lDDT-ranked alignments",
        "prediction_head": "nearest-positive label transfer",
        "selection_status": "selection-eligible structure-transfer baseline",
    },
}


SEEDED_META: Mapping[str, Mapping[str, str]] = {
    "esmc-600m": {
        "row_label": "ESMC-600M random forest (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "random forest",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d1_w64_relu": {
        "row_label": "ESMC-600M MLP d1/w64/ReLU (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d1/w64/ReLU",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d1_w64_tanh": {
        "row_label": "ESMC-600M MLP d1/w64/tanh (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d1/w64/tanh",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d1_w256_relu": {
        "row_label": "ESMC-600M MLP d1/w256/ReLU (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d1/w256/ReLU",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d1_w256_tanh": {
        "row_label": "ESMC-600M MLP d1/w256/tanh (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d1/w256/tanh",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d2_w64_relu": {
        "row_label": "ESMC-600M MLP d2/w64/ReLU (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d2/w64/ReLU",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d2_w64_tanh": {
        "row_label": "ESMC-600M MLP d2/w64/tanh (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d2/w64/tanh",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d2_w256_relu": {
        "row_label": "ESMC-600M MLP d2/w256/ReLU (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d2/w256/ReLU",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
    "esmc600m-layer35-mlp-d2_w256_tanh": {
        "row_label": "ESMC-600M MLP d2/w256/tanh (10-seed aggregate)",
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": "MLP d2/w256/tanh",
        "selection_status": "selection-eligible 10-seed aggregate",
    },
}


CONTRASTS: Sequence[Mapping[str, Any]] = (
    {
        "alternative": "MMseqs2 sequence NN",
        "acceptor": "paired_raw_esmc600m_vs_mmseqs_acceptor.json",
        "donor": "paired_raw_esmc600m_vs_mmseqs_donor.json",
        "invert": False,
        "unit": "deterministic arm",
    },
    {
        "alternative": "Foldseek structure NN (lDDT)",
        "acceptor": "paired_raw_esmc600m_vs_foldseek_acceptor.json",
        "donor": "paired_raw_esmc600m_vs_foldseek_donor.json",
        "invert": False,
        "unit": "deterministic arm",
    },
    {
        "alternative": "ESMC-600M kNN cosine k=5",
        "stem": "paired_raw_embedding_knn_minus_esmc600m",
        "invert": True,
        "unit": "deterministic arm",
    },
    {
        "alternative": "ESMC-600M kNN Euclidean k=5",
        "stem": "paired_raw_knn_euclidean_minus_esmc600m",
        "invert": True,
        "unit": "deterministic diagnostic",
    },
    {
        "alternative": "ESMC-600M RBF SVM",
        "stem": "paired_raw_svm_minus_esmc600m",
        "invert": True,
        "unit": "deterministic arm",
    },
    {
        "alternative": "ESMC-600M random forest",
        "stem": "paired_raw_random_forest_seed0_minus_esmc600m",
        "invert": True,
        "unit": "predeclared deployment seed 0; architecture uses 10-seed mean/SD",
    },
    {
        "alternative": "ESMC-600M MLP d1/w256/ReLU",
        "stem": "paired_raw_mlp_d1_w256_relu_seed0_minus_esmc600m",
        "invert": True,
        "unit": "predeclared deployment seed 0; architecture uses 10-seed mean/SD",
    },
    {
        "alternative": "ESMC-600M retired per-node all-layer LR",
        "stem": "paired_raw_nested_600m_all_layers_minus_esmc600m",
        "invert": True,
        "unit": "retired estimand; context only",
    },
    {
        "alternative": "ESMC-6B final-layer LR",
        "stem": "paired_raw_esmc6b_minus_esmc600m",
        "invert": True,
        "unit": "deterministic arm",
    },
    {
        "alternative": "ESM3 structure embedding LR",
        "stem": "paired_raw_esm3_e_minus_esmc600m",
        "invert": True,
        "unit": "deterministic arm",
    },
    {
        "alternative": "ESM3 function-logit LR",
        "stem": "paired_raw_esm3_fl_minus_esmc600m",
        "invert": True,
        "unit": "deterministic arm",
    },
    {
        "alternative": "ESM3 E+FL LR",
        "stem": "paired_raw_esm3_e_fl_minus_esmc600m",
        "invert": True,
        "unit": "deterministic arm",
    },
)


SURFACE_INPUTS = (
    "layer_sweep_esmc_600m_logistic_grid.tsv",
    "layer_sweep_esmc_6b_logistic_grid.tsv",
    "layer_sweep_esmc_600m_knn_grid.tsv",
    "layer_sweep_esmc_6b_knn_grid.tsv",
)


SURFACE_CONTRASTS: Sequence[Mapping[str, str]] = (
    {
        "arm_a": "ESMC-600M L34 L2 LR C=0.1",
        "arm_b": "pinned ESMC-600M L35 L2 LR C=0.1",
        "stem": "paired_surface_raw_esmc600m_l34_lr",
        "rationale": "600M logistic surface maximin representative",
    },
    {
        "arm_a": "ESMC-6B L76 L2 LR C=0.1",
        "arm_b": "pinned ESMC-600M L35 L2 LR C=0.1",
        "stem": "paired_surface_raw_esmc6b_l76_lr",
        "rationale": "6B late-layer high-class representative",
    },
    {
        "arm_a": "ESMC-6B L76 L2 LR C=1.0",
        "arm_b": "pinned ESMC-600M L35 L2 LR C=0.1",
        "stem": "paired_surface_raw_esmc6b_l76_lr_c1",
        "rationale": "6B logistic surface maximin representative",
    },
    {
        "arm_a": "ESMC-6B L75 cosine kNN k=10",
        "arm_b": "pinned ESMC-600M L35 L2 LR C=0.1",
        "stem": "paired_surface_raw_esmc6b_l75_knn10",
        "rationale": "6B kNN balanced acceptor/donor representative",
    },
    {
        "arm_a": "ESMC-6B L75 cosine kNN k=10",
        "arm_b": "ESMC-6B L76 L2 LR C=0.1",
        "stem": "paired_surface_raw_esmc6b_l75_knn10_minus_esmc6b_l76_lr",
        "rationale": "direct late-layer kNN-versus-LR comparison",
    },
)


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def method_attributes(label: str, feature_input: str, prediction_head: str) -> Dict[str, str]:
    """Return auditable method attributes without collapsing them to a tier."""
    text = f"{label} {prediction_head}".lower()
    if "mmseqs2" in text:
        evidence = "aligned reference examples, PID/coverage, and transferred labels"
        differentiable = "no"
    elif "foldseek" in text:
        evidence = "aligned structures, lDDT/3Di evidence, and transferred labels"
        differentiable = "no"
    elif "knn" in text:
        evidence = "neighbor identities, distances, weights, and labels"
        differentiable = "no; neighbor membership is discrete"
    elif "random forest" in text:
        evidence = "tree paths or post-hoc attribution in latent dimensions"
        differentiable = "no"
    elif "mlp" in text:
        evidence = "gradient attribution in latent dimensions; seed-sensitive"
        differentiable = "yes"
    elif "svm" in text:
        evidence = "support-vector and kernel contributions in latent space"
        differentiable = "yes, locally with respect to the representation"
    else:
        evidence = "signed linear contributions in latent dimensions"
        differentiable = "yes"

    feature = feature_input.lower()
    deployment_text = f"{label} {feature_input}".lower()
    if "esm3" in deployment_text or "function logits" in feature:
        deployment = "precomputed ESMFold2 structures plus ESM3 inference or cached features"
    elif "esmfold2" in feature or "structure-conditioned" in feature:
        deployment = "precomputed structures plus structure search/inference software"
    elif "6b" in feature:
        deployment = "ESMC-6B inference or a compatible cached embedding store"
    elif "alignment" in feature:
        deployment = "pinned reference database and sequence-search software"
    else:
        deployment = "ESMC-600M inference or a compatible cached embedding store"
    return {
        "prediction_level_evidence": evidence,
        "differentiable_wrt_representation": differentiable,
        "deployment_requirements": deployment,
    }


def deterministic_points() -> List[Dict[str, Any]]:
    by_label: Dict[str, Dict[str, Dict[str, Dict[str, str]]]] = {}
    for endpoint in ENDPOINTS:
        rows = read_tsv(EVAL_DIR / f"summary_figure_points_{endpoint}.tsv")
        for row in rows:
            if row["panel"] != "arms" or row["metric"] not in {
                "macro_aupr", "micro_aupr"
            }:
                continue
            if row["row_label"] not in POINT_META:
                continue
            by_label.setdefault(row["row_label"], {}).setdefault(endpoint, {})[
                row["metric"]
            ] = row

    result: List[Dict[str, Any]] = []
    for label, meta in POINT_META.items():
        endpoints = by_label.get(label)
        source = "data/ml/eval/summary_figure_points_<endpoint>.tsv"
        if endpoints is None and label == "ESMC-600M nested all-layer LR":
            # This retired context row is deliberately absent from the endpoint
            # figure. Its already-computed arm-A marginal intervals live in the
            # paired report and keep the normalized result table reproducible.
            endpoints = {}
            for endpoint in ENDPOINTS:
                task = "donor" if endpoint == "donor" else "acceptor"
                key = "all" if endpoint == "donor" else endpoint
                payload = json.loads(
                    (EVAL_DIR / (
                        "paired_raw_nested_600m_all_layers_minus_esmc600m_"
                        f"{task}.json"
                    )).read_text()
                )
                intervals = payload["results"][key]["arm_a"]["intervals"]
                endpoints[endpoint] = {
                    metric: intervals[metric]
                    for metric in ("macro_aupr", "micro_aupr")
                }
            source = (
                "data/ml/eval/paired_raw_nested_600m_all_layers_minus_"
                "esmc600m_<task>.json"
            )
        if endpoints is None:
            raise KeyError(
                f"no endpoint summary source found for point-panel row {label!r}"
            )
        out: Dict[str, Any] = {
            "row_label": label,
            **meta,
            **method_attributes(label, meta["feature_input"], meta["prediction_head"]),
            "summary_unit": "point with absolute 95% union-group bootstrap interval",
            "source": source,
        }
        for endpoint in ENDPOINTS:
            for metric in ("macro_aupr", "micro_aupr"):
                row = endpoints[endpoint][metric]
                out[f"{endpoint}_{metric}"] = row["point"]
                out[f"{endpoint}_{metric}_lower"] = row["lower"]
                out[f"{endpoint}_{metric}_upper"] = row["upper"]
                out[f"{endpoint}_{metric}_seed_sd"] = ""
        result.append(out)
    return result


def exploratory_points() -> List[Dict[str, Any]]:
    """Post-panel shared-trunk sensitivity, kept outside candidate selection."""
    comparison = json.loads(
        (EVAL_DIR / "multitask_mlp_vs_independent_mlp.json").read_text()
    )
    sweep = json.loads(
        (EVAL_DIR / "multitask_mlp_seed_sweep.json").read_text()
    )
    aggregate = sweep["aggregates"][EXPLORATORY_ARM_KEY]
    out: Dict[str, Any] = {
        "row_label": EXPLORATORY_ARM_LABEL,
        "feature_input": "ESMC-600M layer 35",
        "prediction_head": (
            "shared-trunk multitask MLP d1/w256/ReLU; label-specific sigmoid outputs"
        ),
        "selection_status": (
            "post-panel exploratory sensitivity; not selection-eligible"
        ),
        **method_attributes(
            EXPLORATORY_ARM_LABEL,
            "ESMC-600M layer 35",
            "shared-trunk multitask MLP d1/w256/ReLU",
        ),
        "summary_unit": (
            "10-seed mean with absolute 95% union-group bootstrap interval and "
            "sample SD across seeds"
        ),
        "source": (
            "data/ml/eval/multitask_mlp_vs_independent_mlp.json; "
            "data/ml/eval/multitask_mlp_seed_sweep.json"
        ),
    }
    for endpoint in ENDPOINTS:
        task = "donor" if endpoint == "donor" else "acceptor"
        arm = comparison["tasks"][task]["endpoints"][endpoint][
            "paired_group_bootstrap"
        ]["arm_a"]
        seed_endpoint = aggregate["tasks"][task]["endpoints"][endpoint]
        for metric_name in ("macro_aupr", "micro_aupr"):
            metric = arm["intervals"][metric_name]
            out[f"{endpoint}_{metric_name}"] = metric["point"]
            out[f"{endpoint}_{metric_name}_lower"] = metric["lower"]
            out[f"{endpoint}_{metric_name}_upper"] = metric["upper"]
            out[f"{endpoint}_{metric_name}_seed_sd"] = seed_endpoint[metric_name]["sd"]
    return [out]


def seeded_points() -> List[Dict[str, Any]]:
    payload = json.loads((EVAL_DIR / "seeded_panel.json").read_text())
    result: List[Dict[str, Any]] = []
    for key, meta in SEEDED_META.items():
        aggregate = payload["aggregates"][key]
        out: Dict[str, Any] = {
            "row_label": meta["row_label"],
            "feature_input": meta["feature_input"],
            "prediction_head": meta["prediction_head"],
            "selection_status": meta["selection_status"],
            **method_attributes(
                meta["row_label"], meta["feature_input"], meta["prediction_head"]
            ),
            "summary_unit": f"mean and sample SD across {aggregate['n_complete']} declared seeds",
            "source": "data/ml/eval/seeded_panel.json",
        }
        for endpoint in ENDPOINTS:
            task = "donor" if endpoint == "donor" else "acceptor"
            for metric_name in ("macro_aupr", "micro_aupr"):
                metric = aggregate["tasks"][task]["endpoints"][endpoint][metric_name]
                out[f"{endpoint}_{metric_name}"] = metric["mean"]
                out[f"{endpoint}_{metric_name}_lower"] = ""
                out[f"{endpoint}_{metric_name}_upper"] = ""
                out[f"{endpoint}_{metric_name}_seed_sd"] = metric["sd"]
        result.append(out)
    return result


def interval_relation(lower: float, upper: float) -> str:
    if lower > 0:
        return "pinned LR higher"
    if upper < 0:
        return "alternative higher"
    return "no separation"


def read_delta(path: Path, endpoint: str, metric: str = "macro_aupr") -> Dict[str, float]:
    payload = json.loads(path.read_text())
    key = "all" if endpoint == "donor" else endpoint
    return payload["results"][key]["difference_a_minus_b"][metric]


def paired_contrasts() -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for spec in CONTRASTS:
        out: Dict[str, Any] = {
            "reference": "ESMC-600M pinned L35 L2 LR C=0.1",
            "alternative": spec["alternative"],
            "reported_difference": "reference minus alternative",
            "comparison_unit": spec["unit"],
            "interval_scope": "nominal paired 95% union-group bootstrap; no multiplicity adjustment",
        }
        relations = []
        for endpoint in ENDPOINTS:
            task = "donor" if endpoint == "donor" else "acceptor"
            if "stem" in spec:
                path = EVAL_DIR / f"{spec['stem']}_{task}.json"
            else:
                path = EVAL_DIR / str(spec[task])
            interval = read_delta(path, endpoint, "macro_aupr")
            if spec["invert"]:
                point = -float(interval["point"])
                lower = -float(interval["upper"])
                upper = -float(interval["lower"])
            else:
                point = float(interval["point"])
                lower = float(interval["lower"])
                upper = float(interval["upper"])
            relation = interval_relation(lower, upper)
            relations.append(relation)
            out[f"{endpoint}_delta"] = point
            out[f"{endpoint}_lower"] = lower
            out[f"{endpoint}_upper"] = upper
            out[f"{endpoint}_result"] = relation
            micro = read_delta(path, endpoint, "micro_aupr")
            if spec["invert"]:
                micro_point = -float(micro["point"])
                micro_lower = -float(micro["upper"])
                micro_upper = -float(micro["lower"])
            else:
                micro_point = float(micro["point"])
                micro_lower = float(micro["lower"])
                micro_upper = float(micro["upper"])
            out[f"{endpoint}_micro_delta"] = micro_point
            out[f"{endpoint}_micro_lower"] = micro_lower
            out[f"{endpoint}_micro_upper"] = micro_upper
            out[f"{endpoint}_micro_result"] = interval_relation(
                micro_lower, micro_upper
            )
        if relations[0] == relations[1] == "pinned LR higher":
            out["co_primary_result"] = "pinned LR separates on class and superclass"
        elif relations[0] == relations[1] == "alternative higher":
            out["co_primary_result"] = "alternative separates on class and superclass"
        else:
            out["co_primary_result"] = "no two-endpoint co-primary separation"
        result.append(out)
    return result


def surface_paired_contrasts() -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for spec in SURFACE_CONTRASTS:
        out: Dict[str, Any] = {
            "arm_a": spec["arm_a"],
            "arm_b": spec["arm_b"],
            "reported_difference": "arm A minus arm B",
            "rationale": spec["rationale"],
            "selection_status": "exploratory LOUGO@70 surface; not selection-eligible",
            "interval_scope": "nominal paired 95% union-group bootstrap; no multiplicity adjustment",
        }
        relations = []
        for endpoint in ENDPOINTS:
            task = "donor" if endpoint == "donor" else "acceptor"
            interval = read_delta(EVAL_DIR / f"{spec['stem']}_{task}.json", endpoint)
            point = float(interval["point"])
            lower = float(interval["lower"])
            upper = float(interval["upper"])
            relation = (
                "arm A higher"
                if lower > 0
                else "arm B higher"
                if upper < 0
                else "no separation"
            )
            relations.append(relation)
            out[f"{endpoint}_delta"] = point
            out[f"{endpoint}_lower"] = lower
            out[f"{endpoint}_upper"] = upper
            out[f"{endpoint}_result"] = relation
        out["co_primary_result"] = (
            "arm A separates on class and superclass"
            if relations[0] == relations[1] == "arm A higher"
            else "arm B separates on class and superclass"
            if relations[0] == relations[1] == "arm B higher"
            else "no two-endpoint co-primary separation"
        )
        result.append(out)
    return result


def parameter_surface() -> List[Dict[str, Any]]:
    configs: Dict[str, Dict[str, Any]] = {}
    for filename in SURFACE_INPUTS:
        for row in read_tsv(EVAL_DIR / filename):
            entry = configs.setdefault(
                row["hash"],
                {
                    "config_hash": row["hash"],
                    "model": row["model"],
                    "family": row["family"],
                    "layer": row["layer"],
                    "params": row["params"],
                    "selection_eligible": "false",
                    "role": "LOUGO@70 sensitivity surface",
                    "source": f"data/ml/eval/{filename}",
                },
            )
            endpoint = row["level"]
            if endpoint not in ENDPOINTS:
                raise ValueError(f"unexpected endpoint {endpoint!r} in {filename}")
            entry[f"{endpoint}_macro_aupr"] = float(row["macro_aupr"])
            entry[f"{endpoint}_micro_aupr"] = float(row["micro_aupr"])

    result = []
    for entry in configs.values():
        missing = [e for e in ENDPOINTS if f"{e}_macro_aupr" not in entry]
        if missing:
            raise ValueError(f"surface config {entry['config_hash']} lacks {missing}")
        class_ap = entry["class_macro_aupr"]
        super_ap = entry["superclass_macro_aupr"]
        entry["co_primary_min_macro_aupr"] = min(class_ap, super_ap)
        entry["co_primary_mean_macro_aupr"] = (class_ap + super_ap) / 2.0
        result.append(entry)

    result.sort(key=lambda r: (r["model"], r["family"], int(r["layer"]), r["params"]))
    return result


def surface_representatives(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["model"]), str(row["family"])), []).append(row)
    result = []
    for (model, family), candidates in sorted(groups.items()):
        best = max(
            candidates,
            key=lambda r: (
                float(r["co_primary_min_macro_aupr"]),
                float(r["co_primary_mean_macro_aupr"]),
                float(r["pathway_macro_aupr"]),
                float(r["donor_macro_aupr"]),
            ),
        )
        out = dict(best)
        out["representative_rule"] = (
            "descriptive maximin over class/superclass macro-AUPR; post hoc and selection-ineligible"
        )
        result.append(out)
    return result


def main() -> None:
    point_fields = [
        "row_label",
        "feature_input",
        "prediction_head",
        "selection_status",
        "prediction_level_evidence",
        "differentiable_wrt_representation",
        "deployment_requirements",
        "summary_unit",
    ]
    for endpoint in ENDPOINTS:
        for metric in ("macro_aupr", "micro_aupr"):
            point_fields.extend(
                [
                    f"{endpoint}_{metric}",
                    f"{endpoint}_{metric}_lower",
                    f"{endpoint}_{metric}_upper",
                    f"{endpoint}_{metric}_seed_sd",
                ]
            )
    point_fields.append("source")
    point_rows = deterministic_points() + seeded_points() + exploratory_points()
    write_tsv(
        EVAL_DIR / "model_selection_point_panel.tsv",
        point_rows,
        point_fields,
    )

    contrast_fields = [
        "reference",
        "alternative",
        "reported_difference",
        "comparison_unit",
        "interval_scope",
    ]
    for endpoint in ENDPOINTS:
        contrast_fields.extend(
            [
                f"{endpoint}_delta",
                f"{endpoint}_lower",
                f"{endpoint}_upper",
                f"{endpoint}_result",
                f"{endpoint}_micro_delta",
                f"{endpoint}_micro_lower",
                f"{endpoint}_micro_upper",
                f"{endpoint}_micro_result",
            ]
        )
    contrast_fields.append("co_primary_result")
    write_tsv(
        EVAL_DIR / "model_selection_paired_contrasts.tsv",
        paired_contrasts(),
        contrast_fields,
    )

    surface_contrast_fields = [
        "arm_a",
        "arm_b",
        "reported_difference",
        "rationale",
        "selection_status",
        "interval_scope",
    ]
    for endpoint in ENDPOINTS:
        surface_contrast_fields.extend(
            [
                f"{endpoint}_delta",
                f"{endpoint}_lower",
                f"{endpoint}_upper",
                f"{endpoint}_result",
            ]
        )
    surface_contrast_fields.append("co_primary_result")
    write_tsv(
        EVAL_DIR / "model_selection_surface_paired_contrasts.tsv",
        surface_paired_contrasts(),
        surface_contrast_fields,
    )

    surface = parameter_surface()
    surface_fields = [
        "config_hash",
        "model",
        "family",
        "layer",
        "params",
        "selection_eligible",
        "role",
        "class_macro_aupr",
        "superclass_macro_aupr",
        "pathway_macro_aupr",
        "donor_macro_aupr",
        "class_micro_aupr",
        "superclass_micro_aupr",
        "pathway_micro_aupr",
        "donor_micro_aupr",
        "co_primary_min_macro_aupr",
        "co_primary_mean_macro_aupr",
        "source",
    ]
    write_tsv(EVAL_DIR / "model_selection_parameter_surface.tsv", surface, surface_fields)
    write_tsv(
        EVAL_DIR / "model_selection_parameter_surface_representatives.tsv",
        surface_representatives(surface),
        surface_fields + ["representative_rule"],
    )

    print(f"wrote {len(point_rows)} point-panel rows")
    print(f"wrote {len(paired_contrasts())} paired contrasts")
    print(f"wrote {len(surface_paired_contrasts())} paired surface contrasts")
    print(f"wrote {len(surface)} parameter-surface configurations")


if __name__ == "__main__":
    main()
