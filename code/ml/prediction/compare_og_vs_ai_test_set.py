#!/usr/bin/env python3
"""Compare saved OG and AI inference results for a held-out test set.

Compare OG-based and AI-based BAHD predictions on the held-out test set.

Inputs:
    1. AI test predictions TSV with y_true/y_score labels
    2. OG inference TSV produced by code/funcpred/FP_OG.py
    3. data/database/BAHDv8.pfam.og.struct.json for ground-truth compounds/classes

Outputs:
    - per-query comparison TSV
    - summary metrics TSV
    - per-label metrics TSV
    - acceptor query success-at-k TSV
    - PDF figures for summary and acceptor success-at-k

Usage example:
    python code/ml/prediction/compare_og_vs_ai_test_set.py \
        --og-tsv BAHDv8_FP_OG/results/test_inference.tsv

Optional:
    python code/ml/prediction/compare_og_vs_ai_test_set.py \
        --ai-tsv data/ml/results/v12/20260318_174804/results/run_0/predictions_v12_0.tsv \
        --og-tsv data/funcpred/og/work/outputs/BAHDv8_test_set_FP_OG.annotated.tsv \
        --db data/database/BAHDv8.pfam.og.struct.json \
        --output-dir data/ml/prediction/og_ai_test_set_compare/20260318_174804 \
        --merge-json-dir data/ml/results/v12/20260318_174804/results

Assay-set Supplement:
    python code/ml/prediction/compare_og_vs_ai_test_set.py \
        --ai-tsv data/ml/results/v12/20260318_174804/results/run_0/predictions_v12_0.tsv \
        --og-tsv data/funcpred/og/work/outputs/BAHDv8_test_set_FP_OG.annotated.tsv \
        --db data/database/BAHDv8.pfam.og.struct.json \
        --output-dir data/ml/prediction/og_ai_test_set_compare/20260318_174804 \
        --merge-json-dir data/ml/results/v12/20260318_174804/results \
        --pickled-models-dir data/ml/results/v12/20260318_174804/pickled_models \
        --assay-tsv data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.tsv \
        --assay-feature-cache data/phylo/BAHDv8_XYchar/assay_features.pt

"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import (
    feature_matrix_from_variant_vectors,
    load_model_bundle,
    pool_feature_tensor,
    resolve_mode_alias,
    tensor_matrix_to_numpy,
)


DEFAULT_AI_FEATURE_SETS = "concat,esmc_seq_embed"
DEFAULT_OUTPUT_DIR_NAME = "og_ai_testset_compare"
ACCEPTOR_TASKS = ("acceptor_class", "acceptor_superclass", "acceptor_pathway")
TASKS = (*ACCEPTOR_TASKS, "donor")
OG_METHOD = "OG"
DOI_CACHE_FILENAME = "doi_publication_dates.json"
DOI_LOOKUP_USER_AGENT = "FuncZymeDB/compare_og_vs_ai_test_set.py (mailto:unknown@example.com)"
FEATURE_SET_MERGE_TAGS = {
    "concat": "esm3_concat",
    "esm3_concat": "esm3_concat",
    "func_logit": "esm3_func_logit",
    "esm3_func_logit": "esm3_func_logit",
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}
METHOD_LABELS = {
    "OG": "FuncPred-OG",
    "AI_concat": "ESM3:FL-SE",
    "AI_esmc_seq_embed": "ESMC:SeqEmbed",
    "AI_esm3_concat": "ESM3:FL-SE",
    "AI_esm3_func_logit": "ESM3:FuncLogit",
    "AI_esm3_struc_embed": "ESM3:StrucEmbed",
}

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
ACCEPTOR_TASK_TO_DB_FIELD = {
    "acceptor_class": "class_results",
    "acceptor_superclass": "superclass_results",
    "acceptor_pathway": "pathway_results",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare OG-based and AI-based predictions on the held-out BAHD test set."
    )
    parser.add_argument(
        "--ai-tsv",
        default=None,
        help=(
            "AI predictions TSV. If omitted, auto-select the latest "
            "data/ml/results/v12/*/results/run_*/predictions_v12_*.tsv."
        ),
    )
    parser.add_argument("--og-tsv", required=True, help="OG predictions TSV from FP_OG.py.")
    parser.add_argument(
        "--db",
        default=None,
        help=(
            "BAHD database JSON. If omitted, use data/database/BAHDv8.pfam.og.struct.json from the repo root."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for comparison tables and PDF figures. "
            "Default: sibling folder next to --ai-tsv named og_ai_testset_compare."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help=(
            "Top-k boundary used for acceptor hit-rate summaries. "
            "All tied labels at the kth score are retained. Default: 5"
        ),
    )
    parser.add_argument(
        "--ai-feature-sets",
        default=DEFAULT_AI_FEATURE_SETS,
        help=(
            "Comma-separated AI feature_set values to compare. "
            f"Default: {DEFAULT_AI_FEATURE_SETS}"
        ),
    )
    parser.add_argument(
        "--ai-test-variant",
        default=None,
        help=(
            "Optional AI test_variant to use. Default: matched train/test "
            "primary variant in the predictions table."
        ),
    )
    parser.add_argument(
        "--merge-json-dir",
        default=None,
        help=(
            "Directory containing cross_label_merges_<feature-tag>.json files. "
            "Default: sibling results directory above --ai-tsv."
        ),
    )
    parser.add_argument(
        "--pickled-models-dir",
        default=None,
        help=(
            "Optional directory containing battery_<feature-tag>_trained_models.pkl bundles. "
            "If provided, acceptor-class predictions from missing TSV labels are supplemented "
            "from the pickles."
        ),
    )
    parser.add_argument(
        "--func-logit-cache",
        default=None,
        help="Optional function-logit cache PT used for pickle-backed scoring.",
    )
    parser.add_argument(
        "--struc-embed-cache",
        default=None,
        help="Optional structure-embedding cache PT used for pickle-backed scoring.",
    )
    parser.add_argument(
        "--assay-tsv",
        default=None,
        help=(
            "Optional one-off assay TSV with columns id_in_tree, donor_compounds, "
            "and acceptor_compounds. These rows are added only to this comparison."
        ),
    )
    parser.add_argument(
        "--assay-feature-cache",
        default=None,
        help=(
            "Optional pooled feature cache for the assay TSV sequences. Used with "
            "--pickled-models-dir to score assay-set AI predictions."
        ),
    )
    parser.add_argument(
        "--assay-og-tsv",
        default=None,
        help=(
            "Optional FP_OG annotated TSV for the assay sequences. If omitted and "
            "--assay-tsv is provided, use a sibling file named "
            "assay_sequences_FP_OG.annotated.tsv when present."
        ),
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _find_latest_ai_tsv(base_dir: Path) -> Path | None:
    if not base_dir.is_dir():
        return None
    candidates = sorted(base_dir.glob("*/results/run_*/predictions_v12_*.tsv"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_default_db_path() -> Path:
    return REPO_ROOT / "data/database/BAHDv8.pfam.og.struct.json"


def _infer_output_dir(ai_tsv: Path) -> Path:
    return ai_tsv.parent / DEFAULT_OUTPUT_DIR_NAME


def resolve_runtime_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path]:
    ai_tsv = Path(args.ai_tsv).resolve() if args.ai_tsv else None
    if ai_tsv is None:
        ai_tsv = _find_latest_ai_tsv((REPO_ROOT / "data" / "ml" / "results" / "v12").resolve())
        if ai_tsv is None:
            raise FileNotFoundError(
                "Could not resolve AI predictions TSV. Provide --ai-tsv or add predictions under data/ml/results/v12."
            )
    if not ai_tsv.is_file():
        raise FileNotFoundError(f"AI predictions TSV not found: {ai_tsv}")

    og_tsv = Path(args.og_tsv).resolve()
    if not og_tsv.is_file():
        raise FileNotFoundError(f"OG predictions TSV not found: {og_tsv}")

    db_path = Path(args.db).resolve() if args.db else _resolve_default_db_path().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Database JSON not found: {db_path}")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else _infer_output_dir(ai_tsv).resolve()

    merge_json_dir = Path(args.merge_json_dir).resolve() if args.merge_json_dir else ai_tsv.parent.parent.resolve()
    if not merge_json_dir.is_dir():
        raise FileNotFoundError(f"Merge JSON directory not found: {merge_json_dir}")

    return ai_tsv, og_tsv, db_path, output_dir, merge_json_dir


def _resolve_optional_path(path_text: str | None, *, base_dir: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path.resolve()


def _load_run_config(ai_tsv: Path) -> dict:
    config_candidates = sorted(ai_tsv.parent.glob("run_config_v12_*.json"))
    if not config_candidates:
        return {}
    with config_candidates[0].open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_pickle_paths(args: argparse.Namespace, ai_tsv: Path) -> tuple[Path | None, Path | None, Path | None]:
    run_config = _load_run_config(ai_tsv)
    config_base = REPO_ROOT

    pickled_models_dir = _resolve_optional_path(args.pickled_models_dir, base_dir=config_base)
    if pickled_models_dir is None:
        inferred = ai_tsv.parent.parent.parent / "pickled_models"
        if inferred.is_dir():
            pickled_models_dir = inferred.resolve()

    func_cache_path = _resolve_optional_path(args.func_logit_cache, base_dir=config_base)
    if func_cache_path is None and run_config.get("func_logit_cache"):
        func_cache_path = _resolve_optional_path(str(run_config["func_logit_cache"]), base_dir=config_base)

    struc_cache_path = _resolve_optional_path(args.struc_embed_cache, base_dir=config_base)
    if struc_cache_path is None and run_config.get("struc_embed_cache"):
        struc_cache_path = _resolve_optional_path(str(run_config["struc_embed_cache"]), base_dir=config_base)

    return pickled_models_dir, func_cache_path, struc_cache_path


def load_database(path: Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def collect_test_ids(db: dict) -> list[str]:
    test_ids = []
    for enzyme_id, enzyme_info in db["enzymes"].items():
        row_index = enzyme_info.get("row_index") or []
        if isinstance(row_index, str):
            row_index = [row_index]
        row_prefixes = {
            str(value).strip()[0]
            for value in row_index
            if str(value).strip() and str(value).strip() != "NA"
        }
        if row_prefixes == {"3"}:
            test_ids.append(enzyme_id)
    return sorted(test_ids)


def build_truth_labels(db: dict, test_ids: list[str]) -> dict[str, dict[str, set[str]]]:
    truth = {}
    compounds = db["compounds"]
    for enzyme_id in test_ids:
        enzyme = db["enzymes"].get(enzyme_id)
        if not enzyme:
            continue
        donor_labels = set()
        acceptor_labels = {task: set() for task in ACCEPTOR_TASKS}
        for compound_name in enzyme.get("associated_compounds", []):
            compound = compounds.get(compound_name, {})
            if compound.get("is_donor"):
                if compound.get("aromatic"):
                    donor_labels.add("aromatic")
                if compound.get("aliphatic"):
                    donor_labels.add("aliphatic")
            if compound.get("is_acceptor"):
                npclassifier = compound.get("npclassifier") or {}
                for task, field_name in ACCEPTOR_TASK_TO_DB_FIELD.items():
                    for label in npclassifier.get(field_name) or []:
                        if label:
                            acceptor_labels[task].add(label)
        truth[enzyme_id] = {"donor": donor_labels, **acceptor_labels}
    return truth


def labels_from_compounds(
    compound_names: list[str],
    compounds_db: dict,
) -> dict[str, set[str]]:
    donor_labels: set[str] = set()
    acceptor_labels = {task: set() for task in ACCEPTOR_TASKS}
    for compound_name in compound_names:
        compound = compounds_db.get(compound_name, {})
        if compound.get("is_donor"):
            if compound.get("aromatic"):
                donor_labels.add("aromatic")
            if compound.get("aliphatic"):
                donor_labels.add("aliphatic")
        if compound.get("is_acceptor"):
            npclassifier = compound.get("npclassifier") or {}
            for task, field_name in ACCEPTOR_TASK_TO_DB_FIELD.items():
                for label in npclassifier.get(field_name) or []:
                    if label:
                        acceptor_labels[task].add(label)
    return {"donor": donor_labels, **acceptor_labels}


def _split_compound_field(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    parts = []
    for raw in str(value).replace(";", "|").split("|"):
        cleaned = raw.strip()
        if cleaned:
            parts.append(cleaned)
    return parts


def load_assay_truth(path: Path, db: dict) -> dict[str, dict[str, set[str]]]:
    df = pd.read_csv(path, sep="\t")
    compounds_db = db["compounds"]
    truth: dict[str, dict[str, set[str]]] = {}
    for _, row in df.iterrows():
        query_id = str(row.get("id_in_tree", "")).strip()
        if not query_id:
            continue
        donor_compounds = _split_compound_field(row.get("donor_compounds"))
        acceptor_compounds = _split_compound_field(row.get("acceptor_compounds"))
        truth[query_id] = labels_from_compounds(donor_compounds + acceptor_compounds, compounds_db)
    return truth


def load_assay_annotations(path: Path) -> dict[str, dict[str, str]]:
    df = pd.read_csv(path, sep="\t")
    annotations: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        query_id = str(row.get("id_in_tree", "")).strip()
        if not query_id:
            continue
        annotations[query_id] = {
            "orthogroup": str(row.get("OG", "") or "").strip(),
        }
    return annotations


def build_acceptor_level_maps(db: dict) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    class_to_superclasses: dict[str, set[str]] = defaultdict(set)
    class_to_pathways: dict[str, set[str]] = defaultdict(set)
    for compound in db["compounds"].values():
        if not compound.get("is_acceptor"):
            continue
        npc = compound.get("npclassifier") or {}
        classes = [str(label) for label in (npc.get("class_results") or []) if label]
        superclasses = [str(label) for label in (npc.get("superclass_results") or []) if label]
        pathways = [str(label) for label in (npc.get("pathway_results") or []) if label]
        for class_label in classes:
            class_to_superclasses[class_label].update(superclasses)
            class_to_pathways[class_label].update(pathways)
    return dict(class_to_superclasses), dict(class_to_pathways)


def ai_method_name(feature_set: str) -> str:
    return f"AI_{feature_set}"


def canonical_feature_tag(feature_set: str) -> str:
    return FEATURE_SET_MERGE_TAGS.get(str(feature_set), str(feature_set))


def _plasma_middle_colors() -> list[str]:
    cmap = plt.colormaps["plasma"]
    rgba = [cmap(x) for x in np.linspace(0.0, 1.0, 6)]
    hexes = [
        "#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        for c in rgba
    ]
    return hexes[1:-1]


def battery_mode_color_map() -> dict[str, str]:
    target_modes = ["esmc_seq_embed", "esm3_struc_embed", "esm3_func_logit", "esm3_concat"]
    palette = list(reversed(_plasma_middle_colors()))
    return {mode: palette[i % len(palette)] for i, mode in enumerate(target_modes)}


def method_color_map() -> dict[str, str]:
    battery_colors = battery_mode_color_map()
    return {
        "OG": "#BDBDBD",
        "AI_concat": battery_colors["esm3_concat"],
        "AI_esmc_seq_embed": battery_colors["esmc_seq_embed"],
    }


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def parse_feature_sets(text: str) -> list[str]:
    values = [item.strip() for item in str(text).split(",")]
    return [value for value in values if value]


def load_feature_cache_payload(func_cache_path: Path, struc_cache_path: Path) -> dict[str, object]:
    func_cache = torch.load(func_cache_path, map_location="cpu")
    struc_cache = torch.load(struc_cache_path, map_location="cpu")
    master_fasta_ids = list(func_cache.get("fasta_ids") or struc_cache.get("fasta_ids") or [])

    def _coerce_variant_map(raw_map: dict[str, object]) -> dict[str, torch.Tensor]:
        coerced: dict[str, torch.Tensor] = {}
        for variant, values in raw_map.items():
            if isinstance(values, torch.Tensor):
                tensor = values.detach().cpu().float()
                if tensor.ndim == 2:
                    coerced[str(variant)] = tensor
                    continue
                rows = [pool_feature_tensor(tensor[i]) for i in range(tensor.shape[0])]
                coerced[str(variant)] = torch.stack(rows, dim=0)
                continue
            if isinstance(values, (list, tuple)):
                rows = []
                for value in values:
                    if isinstance(value, torch.Tensor):
                        rows.append(pool_feature_tensor(value))
                    else:
                        rows.append(torch.as_tensor(value).detach().cpu().float().reshape(-1))
                coerced[str(variant)] = torch.stack(rows, dim=0) if rows else torch.empty((0, 0), dtype=torch.float32)
                continue
            tensor = torch.as_tensor(values).detach().cpu().float()
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            coerced[str(variant)] = tensor
        return coerced

    function_vectors_by_variant = _coerce_variant_map(dict(func_cache.get("function_logits_by_variant") or {}))
    structure_vectors_by_variant = _coerce_variant_map(dict(struc_cache.get("structure_embeddings_by_variant") or {}))
    function_fasta_ids_by_variant = dict(func_cache.get("function_logit_fasta_ids_by_variant") or {})
    structure_fasta_ids_by_variant = dict(struc_cache.get("structure_embedding_fasta_ids_by_variant") or {})
    if not function_fasta_ids_by_variant:
        function_fasta_ids_by_variant = {
            variant: list(master_fasta_ids) for variant in function_vectors_by_variant
        }
    if not structure_fasta_ids_by_variant:
        structure_fasta_ids_by_variant = {
            variant: list(master_fasta_ids) for variant in structure_vectors_by_variant
        }
    return {
        "master_fasta_ids": master_fasta_ids,
        "function_vectors_by_variant": function_vectors_by_variant,
        "function_fasta_ids_by_variant": function_fasta_ids_by_variant,
        "structure_vectors_by_variant": structure_vectors_by_variant,
        "structure_fasta_ids_by_variant": structure_fasta_ids_by_variant,
        "test_fasta_ids": list(func_cache.get("test_fasta_ids") or struc_cache.get("test_fasta_ids") or []),
    }


def load_prediction_feature_cache(path: Path) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {path}, found {type(payload)}")
    return {
        "master_fasta_ids": list(payload.get("fasta_ids") or []),
        "function_vectors_by_variant": dict(payload.get("function_logit_vectors_by_variant") or {}),
        "function_fasta_ids_by_variant": dict(payload.get("function_logit_fasta_ids_by_variant") or {}),
        "structure_vectors_by_variant": dict(payload.get("structure_embedding_vectors_by_variant") or {}),
        "structure_fasta_ids_by_variant": dict(payload.get("structure_embedding_fasta_ids_by_variant") or {}),
        "test_fasta_ids": list(payload.get("fasta_ids") or []),
    }


def score_pickled_bundle(
    bundle_path: Path,
    feature_cache_payload: dict[str, object],
    *,
    target_ids: list[str],
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        payload = load_model_bundle(str(bundle_path))
    mode_alias = resolve_mode_alias(str(payload.get("mode_alias") or payload.get("mode") or ""))
    primary_variant = str(payload.get("primary_variant") or "")
    active_ids, feature_matrix = feature_matrix_from_variant_vectors(
        mode_alias=mode_alias,
        primary_variant=primary_variant,
        master_fasta_ids=feature_cache_payload["master_fasta_ids"],
        function_vectors_by_variant=feature_cache_payload["function_vectors_by_variant"],
        function_fasta_ids_by_variant=feature_cache_payload["function_fasta_ids_by_variant"],
        structure_vectors_by_variant=feature_cache_payload["structure_vectors_by_variant"],
        structure_fasta_ids_by_variant=feature_cache_payload["structure_fasta_ids_by_variant"],
    )
    active_index = {fasta_id: idx for idx, fasta_id in enumerate(active_ids)}
    scored_ids = [fasta_id for fasta_id in target_ids if fasta_id in active_index]
    if not scored_ids:
        return {}
    row_indices = [active_index[fasta_id] for fasta_id in scored_ids]
    X = tensor_matrix_to_numpy(feature_matrix[row_indices])

    predictions: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
    for task_name, family_key in (("donor", "donor_models"), ("acceptor_class", "acceptor_class_models")):
        family = payload.get(family_key) or {}
        for label, model_payload in family.items():
            scaler = model_payload.get("scaler")
            model = model_payload.get("model")
            if scaler is None or model is None:
                continue
            X_scaled = scaler.transform(X)
            probs = model.predict_proba(X_scaled)[:, 1]
            for fasta_id, score in zip(scored_ids, probs):
                predictions[fasta_id][task_name].append((str(label), float(score)))

    ranked_predictions: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for query_id, task_map in predictions.items():
        ranked_predictions[query_id] = {}
        for task, rows in task_map.items():
            label_scores: dict[str, float] = {}
            for label, score in rows:
                label_scores[label] = max(score, label_scores.get(label, float("-inf")))
            ranked_predictions[query_id][task] = sorted(
                label_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )
    return ranked_predictions


def merge_prediction_sources(
    base_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    supplemental_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    *,
    only_missing_labels: bool = True,
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    merged: dict[str, dict[str, list[tuple[str, float]]]] = {}
    all_queries = set(base_predictions) | set(supplemental_predictions)
    for query_id in all_queries:
        merged[query_id] = {}
        all_tasks = set(base_predictions.get(query_id, {})) | set(supplemental_predictions.get(query_id, {}))
        for task in all_tasks:
            label_scores: dict[str, float] = {
                label: float(score)
                for label, score in base_predictions.get(query_id, {}).get(task, [])
            }
            for label, score in supplemental_predictions.get(query_id, {}).get(task, []):
                if only_missing_labels and label in label_scores:
                    continue
                label_scores[label] = max(float(score), label_scores.get(label, float("-inf")))
            merged[query_id][task] = sorted(
                label_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )
    return merged


def derive_higher_acceptor_level_predictions(
    predictions: dict[str, dict[str, list[tuple[str, float]]]],
    *,
    class_to_superclasses: dict[str, set[str]],
    class_to_pathways: dict[str, set[str]],
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    out: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for query_id, task_map in predictions.items():
        out[query_id] = {task: list(ranked) for task, ranked in task_map.items()}
        class_ranked = task_map.get("acceptor_class", [])
        superclass_scores: dict[str, float] = {}
        pathway_scores: dict[str, float] = {}
        for label, score in class_ranked:
            for superclass in class_to_superclasses.get(label, set()):
                superclass_scores[superclass] = max(score, superclass_scores.get(superclass, float("-inf")))
            for pathway in class_to_pathways.get(label, set()):
                pathway_scores[pathway] = max(score, pathway_scores.get(pathway, float("-inf")))
        out[query_id]["acceptor_superclass"] = sorted(
            superclass_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
        out[query_id]["acceptor_pathway"] = sorted(
            pathway_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
    return out


def load_ai_predictions(
    path: Path,
    *,
    feature_set: str,
    test_variant: str | None,
    pickle_bundle_path: Path | None = None,
    feature_cache_payload: dict[str, object] | None = None,
    target_ids: list[str] | None = None,
) -> tuple[dict[str, dict[str, list[tuple[str, float]]]], dict[str, str]]:
    df = pd.read_csv(path, sep="\t")
    df = df[df["split"] == "test"].copy()
    if "threshold" in df.columns:
        threshold_mask = df["threshold"].astype(str) == "test_set"
        if threshold_mask.any():
            df = df[threshold_mask].copy()
    df = df[df["feature_set"].astype(str) == str(feature_set)].copy()
    if df.empty:
        raise ValueError(f"No AI test rows remain after filtering {path} to feature_set={feature_set!r}.")

    resolved_test_variant = test_variant
    if resolved_test_variant is None and {"train_variant", "test_variant"}.issubset(df.columns):
        matched = df.loc[df["train_variant"].astype(str) == df["test_variant"].astype(str), "test_variant"]
        if not matched.empty:
            resolved_test_variant = str(matched.iloc[0])
    if resolved_test_variant is not None:
        df = df[df["test_variant"].astype(str) == str(resolved_test_variant)].copy()
    if df.empty:
        raise ValueError(
            f"No AI test rows remain after applying test_variant={resolved_test_variant!r} "
            f"for feature_set={feature_set!r}."
        )

    grouped: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for (fasta_id, task), group in df.groupby(["fasta_id", "task"], sort=False):
        label_scores = (
            group.groupby("label", sort=False)["y_score"]
            .max()
            .reset_index()
            .sort_values(by=["y_score", "label"], ascending=[False, True], kind="stable")
        )
        grouped.setdefault(str(fasta_id), {})[str(task)] = [
            (str(row["label"]), float(row["y_score"])) for _, row in label_scores.iterrows()
        ]
    pickle_labels_added = 0
    if pickle_bundle_path is not None and feature_cache_payload is not None and target_ids:
        pickle_predictions = score_pickled_bundle(
            pickle_bundle_path,
            feature_cache_payload,
            target_ids=target_ids,
        )
        before_labels = sum(
            len(task_map.get("acceptor_class", [])) for task_map in grouped.values()
        )
        grouped = merge_prediction_sources(grouped, pickle_predictions, only_missing_labels=True)
        after_labels = sum(
            len(task_map.get("acceptor_class", [])) for task_map in grouped.values()
        )
        pickle_labels_added = after_labels - before_labels
    return grouped, {
        "run_id": str(df["run_id"].iloc[0]) if "run_id" in df.columns and not df.empty else "",
        "feature_set": str(feature_set),
        "train_variant": str(df["train_variant"].iloc[0]) if "train_variant" in df.columns and not df.empty else "",
        "test_variant": str(resolved_test_variant) if resolved_test_variant is not None else "",
        "acceptor_label_type": str(df["acceptor_label_type"].iloc[0]) if "acceptor_label_type" in df.columns and not df.empty else "",
        "split": "test",
        "threshold": "test_set" if "threshold" in df.columns else "",
        "pickle_bundle_path": str(pickle_bundle_path) if pickle_bundle_path is not None else "",
        "pickle_acceptor_labels_added": str(pickle_labels_added),
    }


def load_og_predictions(
    path: Path,
    db: dict,
) -> tuple[dict[str, dict[str, list[tuple[str, float]]]], dict[str, dict[str, str]]]:
    df = pd.read_csv(path, sep="\t")
    enzyme_db = db["enzymes"]
    compounds_db = db["compounds"]
    predictions: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    query_meta: dict[str, dict[str, str]] = {}

    for query_id, group in df.groupby("Query", sort=False):
        first_row = group.iloc[0]
        query_meta[str(query_id)] = {
            "og_assignment_hit": str(first_row.get("OG_Assignment_Hit", "") or ""),
            "orthogroup": str(first_row.get("Orthologous_Group", "") or ""),
            "inference_status": str(first_row.get("Inference_Status", "") or ""),
        }
        for _, row in group.iterrows():
            hit_id = str(row.get("Characterized_Hit", "") or "")
            pident_raw = row.get("Characterized_Hit_Pident", "")
            if not hit_id or pd.isna(pident_raw) or pident_raw == "":
                continue
            try:
                pident = float(pident_raw)
            except ValueError:
                continue

            enzyme = enzyme_db.get(hit_id)
            if not enzyme:
                continue

            for compound_name in enzyme.get("associated_compounds", []):
                compound = compounds_db.get(compound_name, {})
                if compound.get("is_donor"):
                    if compound.get("aromatic"):
                        predictions[str(query_id)]["donor"]["aromatic"] = max(
                            pident,
                            predictions[str(query_id)]["donor"].get("aromatic", float("-inf")),
                        )
                    if compound.get("aliphatic"):
                            predictions[str(query_id)]["donor"]["aliphatic"] = max(
                                pident,
                                predictions[str(query_id)]["donor"].get("aliphatic", float("-inf")),
                            )
                if compound.get("is_acceptor"):
                    npclassifier = compound.get("npclassifier") or {}
                    for task, field_name in ACCEPTOR_TASK_TO_DB_FIELD.items():
                        for label in npclassifier.get(field_name) or []:
                            if label:
                                predictions[str(query_id)][task][str(label)] = max(
                                    pident,
                                    predictions[str(query_id)][task].get(str(label), float("-inf")),
                                )

    ranked_predictions: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for query_id, task_map in predictions.items():
        ranked_predictions[query_id] = {}
        for task, label_scores in task_map.items():
            ranked_predictions[query_id][task] = sorted(
                label_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )
    return ranked_predictions, query_meta


def merge_og_prediction_sources(
    base_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    base_meta: dict[str, dict[str, str]],
    fallback_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    fallback_meta: dict[str, dict[str, str]],
) -> tuple[dict[str, dict[str, list[tuple[str, float]]]], dict[str, dict[str, str]]]:
    merged_predictions = {
        query_id: {task: list(rows) for task, rows in task_map.items()}
        for query_id, task_map in base_predictions.items()
    }
    merged_meta = {
        query_id: dict(meta)
        for query_id, meta in base_meta.items()
    }

    for query_id, task_map in fallback_predictions.items():
        if query_id not in merged_predictions:
            merged_predictions[query_id] = {task: list(rows) for task, rows in task_map.items()}
        else:
            for task, rows in task_map.items():
                merged_predictions[query_id].setdefault(task, list(rows))

    for query_id, meta in fallback_meta.items():
        existing = merged_meta.get(query_id, {})
        merged = dict(existing)
        for key, value in meta.items():
            if not merged.get(key) and value:
                merged[key] = value
        if query_id not in base_predictions and meta.get("inference_status"):
            merged["inference_status"] = meta["inference_status"]
        merged_meta[query_id] = merged
    return merged_predictions, merged_meta


def top_k_boundary_labels(ranked_labels: list[tuple[str, float]], top_k: int) -> list[str]:
    if top_k <= 0 or not ranked_labels:
        return []
    if len(ranked_labels) <= top_k:
        return [label for label, _ in ranked_labels]
    cutoff = ranked_labels[top_k - 1][1]
    return [label for label, score in ranked_labels if score >= cutoff]


def top_score_boundary_labels(ranked_labels: list[tuple[str, float]]) -> list[str]:
    if not ranked_labels:
        return []
    top_score = ranked_labels[0][1]
    return [label for label, score in ranked_labels if score == top_score]


def reciprocal_rank(
    ranked_labels: list[tuple[str, float]],
    truth_labels: set[str],
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> float:
    if not truth_labels:
        return math.nan
    for idx, (label, _) in enumerate(ranked_labels, start=1):
        if label_matches_truth(
            label,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ):
            return 1.0 / idx
    return 0.0


def first_true_rank(
    ranked_labels: list[tuple[str, float]],
    truth_labels: set[str],
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> float:
    if not truth_labels:
        return math.nan
    for idx, (label, _) in enumerate(ranked_labels, start=1):
        if label_matches_truth(
            label,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ):
            return float(idx)
    return math.inf


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return math.nan
    return len(a & b) / len(union)


def style_axis(ax: plt.Axes, *, y_grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if y_grid:
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    else:
        ax.grid(False)


def success_at_k(ranked_labels: list[tuple[str, float]], truth_labels: set[str], top_k: int) -> float:
    return float(bool(set(top_k_boundary_labels(ranked_labels, top_k)) & truth_labels))


def load_merge_map(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {str(src): str(dst) for src, dst in data.items()}


def merge_truth_labels(
    truth: dict[str, dict[str, set[str]]],
    label_to_group: dict[str, str],
) -> dict[str, dict[str, set[str]]]:
    merged_truth: dict[str, dict[str, set[str]]] = {}
    for query_id, task_map in truth.items():
        merged_truth[query_id] = {
            "donor": set(task_map.get("donor", set())),
            "acceptor_class": {label_to_group.get(label, label) for label in task_map.get("acceptor_class", set())},
        }
    return merged_truth


def merge_predictions(
    predictions: dict[str, dict[str, list[tuple[str, float]]]],
    label_to_group: dict[str, str],
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    merged_predictions: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for query_id, task_map in predictions.items():
        merged_predictions[query_id] = {}
        for task, ranked in task_map.items():
            if task != "acceptor_class":
                merged_predictions[query_id][task] = list(ranked)
                continue
            group_scores: dict[str, float] = {}
            for label, score in ranked:
                merged_label = label_to_group.get(label, label)
                group_scores[merged_label] = max(score, group_scores.get(merged_label, float("-inf")))
            merged_predictions[query_id][task] = sorted(
                group_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )
    return merged_predictions


def build_label_expansion_map(label_to_group: dict[str, str]) -> dict[str, set[str]]:
    group_to_labels: dict[str, set[str]] = defaultdict(set)
    for label, group in label_to_group.items():
        group_to_labels[group].add(label)
    return dict(group_to_labels)


def expand_label(
    label: str,
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> set[str]:
    if task != "acceptor_class":
        return {label}
    return set(label_expansions_by_method.get(method, {}).get(label, {label}))


def expanded_label_set(
    labels: set[str],
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> set[str]:
    expanded: set[str] = set()
    for label in labels:
        expanded |= expand_label(
            label,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        )
    return expanded


def label_matches_truth(
    label: str,
    truth_labels: set[str],
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> bool:
    return bool(
        expand_label(
            label,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        )
        & truth_labels
    )


def ranked_any_hit(
    ranked_labels: list[tuple[str, float]],
    truth_labels: set[str],
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> int:
    return int(
        any(
            label_matches_truth(
                label,
                truth_labels,
                method=method,
                task=task,
                label_expansions_by_method=label_expansions_by_method,
            )
            for label, _ in ranked_labels
        )
    )


def boundary_hit(
    labels: list[str],
    truth_labels: set[str],
    *,
    method: str,
    task: str,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> int:
    return int(
        any(
            label_matches_truth(
                label,
                truth_labels,
                method=method,
                task=task,
                label_expansions_by_method=label_expansions_by_method,
            )
            for label in labels
        )
    )


def build_per_query_table(
    common_queries: list[str],
    truth: dict[str, dict[str, set[str]]],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    og_meta: dict[str, dict[str, str]],
    top_k: int,
    methods: list[str],
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> pd.DataFrame:
    rows = []
    for query_id in common_queries:
        for task in TASKS:
            truth_labels = truth.get(query_id, {}).get(task, set())
            row = {
                "Query": query_id,
                "Task": task,
                "Truth_Labels": "; ".join(sorted(truth_labels)),
                "Truth_Label_Count": len(truth_labels),
                "OG_Assignment_Hit": og_meta.get(query_id, {}).get("og_assignment_hit", ""),
                "OG_Assignment_OG": og_meta.get(query_id, {}).get("orthogroup", ""),
                "OG_Inference_Status": og_meta.get(query_id, {}).get("inference_status", ""),
            }
            method_topk_sets: dict[str, set[str]] = {}
            method_top1_sets: dict[str, set[str]] = {}
            for method in methods:
                ranked = predictions_by_method.get(method, {}).get(query_id, {}).get(task, [])
                top1 = ranked[0][0] if ranked else ""
                topk = top_k_boundary_labels(ranked, top_k)
                top1_boundary = top_score_boundary_labels(ranked)
                topk_set = set(topk)
                top1_boundary_set = set(top1_boundary)
                method_topk_sets[method] = topk_set
                method_top1_sets[method] = top1_boundary_set

                row[f"{method}_Top1"] = top1
                row[f"{method}_Top1_Correct"] = int(
                    bool(top1)
                    and label_matches_truth(
                        top1,
                        truth_labels,
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    )
                )
                row[f"{method}_TopK"] = "; ".join(topk)
                row[f"{method}_TopK_Label_Count"] = len(topk)
                row[f"{method}_TopK_Hit"] = boundary_hit(
                    topk,
                    truth_labels,
                    method=method,
                    task=task,
                    label_expansions_by_method=label_expansions_by_method,
                )
                row[f"{method}_Any_Rank_Hit"] = ranked_any_hit(
                    ranked,
                    truth_labels,
                    method=method,
                    task=task,
                    label_expansions_by_method=label_expansions_by_method,
                )
                row[f"{method}_MRR"] = reciprocal_rank(
                    ranked,
                    truth_labels,
                    method=method,
                    task=task,
                    label_expansions_by_method=label_expansions_by_method,
                )
                row[f"{method}_First_True_Rank"] = first_true_rank(
                    ranked,
                    truth_labels,
                    method=method,
                    task=task,
                    label_expansions_by_method=label_expansions_by_method,
                )
                row[f"{method}_Top1_Boundary"] = "; ".join(top1_boundary)
                row[f"{method}_Top1_Boundary_Label_Count"] = len(top1_boundary)
                row[f"{method}_Top1_Strict_Correct"] = int(
                    len(top1_boundary_set) == 1
                    and boundary_hit(
                        top1_boundary,
                        truth_labels,
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    )
                )
                row[f"{method}_Top1_Lenient_Correct"] = boundary_hit(
                    top1_boundary,
                    truth_labels,
                    method=method,
                    task=task,
                    label_expansions_by_method=label_expansions_by_method,
                )

            for method in methods:
                if method == OG_METHOD:
                    continue
                row[f"{OG_METHOD}_vs_{method}_TopK_Jaccard"] = jaccard(
                    expanded_label_set(
                        method_topk_sets.get(OG_METHOD, set()),
                        method=OG_METHOD,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ),
                    expanded_label_set(
                        method_topk_sets.get(method, set()),
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ),
                )
                row[f"{OG_METHOD}_vs_{method}_Top1Boundary_Jaccard"] = jaccard(
                    expanded_label_set(
                        method_top1_sets.get(OG_METHOD, set()),
                        method=OG_METHOD,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ),
                    expanded_label_set(
                        method_top1_sets.get(method, set()),
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ),
                )
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_metrics(
    per_query_df: pd.DataFrame,
    methods: list[str],
    ai_meta_by_method: dict[str, dict[str, str]],
) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        task_df = per_query_df[per_query_df["Task"] == task].copy()
        for method in methods:
            top1_col = f"{method}_Top1_Correct"
            topk_col = f"{method}_TopK_Hit"
            any_col = f"{method}_Any_Rank_Hit"
            mrr_col = f"{method}_MRR"
            strict_col = f"{method}_Top1_Strict_Correct"
            lenient_col = f"{method}_Top1_Lenient_Correct"
            coverage = task_df[f"{method}_Top1"].fillna("").astype(str).ne("").mean()
            rows.append(
                {
                    "Task": task,
                    "Method": method,
                    "Method_Label": method_label(method),
                    "Queries": len(task_df),
                    "Coverage": float(coverage),
                    "Top1_Accuracy": float(task_df[top1_col].mean()),
                    "Top1_Strict_Accuracy": float(task_df[strict_col].mean()),
                    "Top1_Lenient_Accuracy": float(task_df[lenient_col].mean()),
                    "Success_at_K_Boundary": float(task_df[topk_col].mean()),
                    "Mean_TopK_Candidate_Count": float(task_df[f"{method}_TopK_Label_Count"].mean()),
                    "Any_Rank_Hit_Rate": float(task_df[any_col].mean()),
                    "Mean_MRR": float(task_df[mrr_col].dropna().mean()),
                    "Median_First_True_Rank": float(
                        task_df[f"{method}_First_True_Rank"]
                        .replace(math.inf, pd.NA)
                        .dropna()
                        .median()
                    ),
                    "AI_Feature_Set": ai_meta_by_method.get(method, {}).get("feature_set", ""),
                    "AI_Test_Variant": ai_meta_by_method.get(method, {}).get("test_variant", ""),
                }
            )
    return pd.DataFrame(rows)


def summarize_label_metrics(
    common_queries: list[str],
    truth: dict[str, dict[str, set[str]]],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    methods: list[str],
    top_k: int,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> pd.DataFrame:
    """Sensitivity among recorded positives for each label.

    The truth sets are literature annotations rather than exhaustive activity
    screens, so these columns must not be interpreted as biological recall.
    Their names make the observed-positive denominator explicit.
    """
    rows = []
    for task in TASKS:
        labels = sorted(
            {
                label
                for query_id in common_queries
                for label in truth.get(query_id, {}).get(task, set())
            }
        )
        for label in labels:
            positives = [query_id for query_id in common_queries if label in truth.get(query_id, {}).get(task, set())]
            support = len(positives)
            if support == 0:
                continue
            for method in methods:
                top1_hits = 0
                top1_strict_hits = 0
                top1_lenient_hits = 0
                topk_hits = 0
                any_hits = 0
                for query_id in positives:
                    ranked = predictions_by_method.get(method, {}).get(query_id, {}).get(task, [])
                    if ranked and label_matches_truth(
                        ranked[0][0],
                        {label},
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ):
                        top1_hits += 1
                    top1_boundary = top_score_boundary_labels(ranked)
                    if len(set(top1_boundary)) == 1 and boundary_hit(
                        top1_boundary,
                        {label},
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ):
                        top1_strict_hits += 1
                    if boundary_hit(
                        top1_boundary,
                        {label},
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ):
                        top1_lenient_hits += 1
                    if boundary_hit(
                        top_k_boundary_labels(ranked, top_k),
                        {label},
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ):
                        topk_hits += 1
                    if ranked_any_hit(
                        ranked,
                        {label},
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    ):
                        any_hits += 1
                rows.append(
                    {
                        "Task": task,
                        "Label": label,
                        "Method": method,
                        "Method_Label": method_label(method),
                        "Support": support,
                        "Recorded_Positive_Top1_Recall": top1_hits / support,
                        "Recorded_Positive_Top1_Strict_Recall": top1_strict_hits / support,
                        "Recorded_Positive_Top1_Lenient_Recall": top1_lenient_hits / support,
                        "Recorded_Positive_Success_at_K": topk_hits / support,
                        "Recorded_Positive_AnyRank_Recall": any_hits / support,
                }
            )
    return pd.DataFrame(rows)


def build_success_at_k_table(
    common_queries: list[str],
    truth: dict[str, dict[str, set[str]]],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    methods: list[str],
    max_k: int,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> pd.DataFrame:
    available_labels_by_method_task: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for method in methods:
        for query_id in common_queries:
            for task in ACCEPTOR_TASKS:
                for label, _ in predictions_by_method.get(method, {}).get(query_id, {}).get(task, []):
                    available_labels_by_method_task[method][task].update(
                        expand_label(
                            label,
                            method=method,
                            task=task,
                            label_expansions_by_method=label_expansions_by_method,
                        )
                    )
    rows = []
    for task in ACCEPTOR_TASKS:
        for method in methods:
            evaluable_queries = [
                query_id
                for query_id in common_queries
                if truth.get(query_id, {}).get(task, set())
                & available_labels_by_method_task[method].get(task, set())
            ]
            for k in range(1, max_k + 1):
                values_all = []
                values_evaluable = []
                for query_id in common_queries:
                    ranked = predictions_by_method.get(method, {}).get(query_id, {}).get(task, [])
                    truth_labels = truth.get(query_id, {}).get(task, set())
                    hit = boundary_hit(
                        top_k_boundary_labels(ranked, k),
                        truth_labels,
                        method=method,
                        task=task,
                        label_expansions_by_method=label_expansions_by_method,
                    )
                    values_all.append(hit)
                    if query_id in evaluable_queries:
                        values_evaluable.append(hit)
                rows.append(
                    {
                        "Task": task,
                        "Method": method,
                        "Method_Label": method_label(method),
                        "k": k,
                        "Query_Success_Rate_All": float(np.mean(values_all)) if values_all else math.nan,
                        "Query_Success_Rate_Evaluable": float(np.mean(values_evaluable)) if values_evaluable else math.nan,
                        "Evaluable_Query_Count": int(len(evaluable_queries)),
                        "Total_Query_Count": int(len(common_queries)),
                    }
                )
    return pd.DataFrame(rows)


def plot_summary(
    metrics_df: pd.DataFrame,
    success_df: pd.DataFrame,
    output_path: Path,
    methods: list[str],
    top_k: int,
) -> None:
    success_plot_width_in = 2.3
    success_plot_height_in = 1.1
    side_plot_width_in = 0.6
    side_plot_height_in = 1.4

    method_colors = method_color_map()
    fig = plt.figure(figsize=(7.4, 10.4))
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.0, 3.0, 1.0],
        height_ratios=[1.0, 1.0, 1.0],
        hspace=0.42,
        wspace=0.34,
    )
    axes = {
        "coverage": fig.add_subplot(gs[0, 0]),
        "class": fig.add_subplot(gs[0, 1]),
        "donor": fig.add_subplot(gs[0, 2]),
        "superclass": fig.add_subplot(gs[1, :]),
        "pathway": fig.add_subplot(gs[2, :]),
    }
    width = 0.22
    method_handles = []
    for method in methods:
        method_handles.append(Patch(facecolor=method_colors[method], edgecolor="black", label=method_label(method)))

    coverage_df = metrics_df.groupby("Method", as_index=False)["Coverage"].mean()
    coverage_positions = {
        "OG": -0.34,
        "AI_esmc_seq_embed": 0.02,
        "AI_concat": 0.28,
    }
    donor_positions = coverage_positions.copy()

    def _set_axes_size_inches(
        ax: plt.Axes,
        *,
        width_in: float | None = None,
        height_in: float | None = None,
        anchor_y: str = "center",
    ) -> None:
        pos = ax.get_position()
        fig_w, fig_h = fig.get_size_inches()
        new_w = pos.width if width_in is None else width_in / fig_w
        new_h = pos.height if height_in is None else height_in / fig_h
        center_x = pos.x0 + (pos.width / 2.0)
        if anchor_y == "top":
            new_y = pos.y1 - new_h
        elif anchor_y == "bottom":
            new_y = pos.y0
        else:
            new_y = (pos.y0 + (pos.height / 2.0)) - (new_h / 2.0)
        ax.set_position(
            [
                center_x - (new_w / 2.0),
                new_y,
                new_w,
                new_h,
            ]
        )
    for method in methods:
        value = float(coverage_df.loc[coverage_df["Method"] == method, "Coverage"].iloc[0])
        axes["coverage"].bar(
            [coverage_positions[method]],
            [value],
            width=width,
            color=method_colors[method],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.75,
        )
    axes["coverage"].set_xticks([])
    axes["coverage"].set_ylim(0, 1.05)
    axes["coverage"].set_yticks(np.arange(0.0, 1.01, 0.2))
    axes["coverage"].set_title("Coverage")
    axes["coverage"].set_ylabel("Fraction of Queries")
    axes["coverage"].set_xlim(-0.58, 0.48)
    style_axis(axes["coverage"])

    def _plot_success_panel(
        ax: plt.Axes,
        task: str,
        title: str,
        *,
        y_min: float = 0.4,
        y_max: float = 1.05,
        y_tick_step: float | None = None,
    ) -> None:
        task_df = success_df[success_df["Task"] == task].copy()
        x_vals = sorted(task_df["k"].unique().tolist())
        marker_rows = []
        for method in methods:
            sub = task_df[task_df["Method"] == method].sort_values("k")
            ax.plot(
                sub["k"].to_numpy(),
                sub["Query_Success_Rate_All"].to_numpy(),
                linewidth=1.8,
                color=method_colors[method],
                alpha=0.8,
                linestyle="--",
                label=method_label(method),
            )
            ax.plot(
                sub["k"].to_numpy(),
                sub["Query_Success_Rate_Evaluable"].to_numpy(),
                linewidth=2.0,
                color=method_colors[method],
                alpha=0.98,
                linestyle="-",
            )
            marker_rows.extend(
                {
                    "x": float(x),
                    "y": float(y),
                    "color": method_colors[method],
                    "alpha": alpha,
                    "size": size,
                    "zorder": 4 if series == "all" else 5,
                }
                for x, y, alpha, size, series in (
                    *[
                        (x, y, 0.82, 34.0, "all")
                        for x, y in zip(
                            sub["k"].to_numpy(),
                            sub["Query_Success_Rate_All"].to_numpy(),
                        )
                    ],
                    *[
                        (x, y, 0.98, 30.0, "evaluable")
                        for x, y in zip(
                            sub["k"].to_numpy(),
                            sub["Query_Success_Rate_Evaluable"].to_numpy(),
                        )
                    ],
                )
            )
        for row in sorted(marker_rows, key=lambda item: item["y"], reverse=True):
            ax.scatter(
                row["x"],
                row["y"],
                s=row["size"],
                color=row["color"],
                alpha=row["alpha"],
                edgecolors="white",
                linewidths=0.7,
                zorder=row["zorder"],
            )
        ax.set_xticks(x_vals)
        ax.set_ylim(y_min, y_max)
        if y_tick_step is not None:
            ax.set_yticks(np.arange(y_min, y_max + (y_tick_step * 0.5), y_tick_step))
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.set_ylabel("Fraction of Queries")
        style_axis(ax)

    _plot_success_panel(
        axes["class"],
        "acceptor_class",
        "Acceptor Class Prediction Success@k",
        y_min=0.5,
        y_max=0.8,
        y_tick_step=0.05,
    )
    _plot_success_panel(
        axes["superclass"],
        "acceptor_superclass",
        "Acceptor Superclass Prediction Success@k",
    )
    _plot_success_panel(
        axes["pathway"],
        "acceptor_pathway",
        "Acceptor Pathway Prediction Success@k",
    )

    donor_df = metrics_df[metrics_df["Task"] == "donor"].copy()
    for method in methods:
        strict = float(donor_df.loc[donor_df["Method"] == method, "Top1_Strict_Accuracy"].iloc[0])
        lenient = float(donor_df.loc[donor_df["Method"] == method, "Top1_Lenient_Accuracy"].iloc[0])
        increment = max(lenient - strict, 0.0)
        axes["donor"].bar(
            [donor_positions[method]],
            [strict],
            width=width,
            color=method_colors[method],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.75,
        )
        if increment > 0:
            axes["donor"].bar(
                [donor_positions[method]],
                [increment],
                width=width,
                bottom=[strict],
                color=method_colors[method],
                alpha=0.35,
                edgecolor="black",
                linewidth=1.0,
                linestyle="--",
            )
    axes["donor"].set_xticks([])
    axes["donor"].set_ylim(0, 1.05)
    axes["donor"].set_yticks(np.arange(0.0, 1.01, 0.2))
    axes["donor"].set_title("Donor Type Prediction Success@1")
    axes["donor"].set_xlim(-0.58, 0.48)
    style_axis(axes["donor"])

    donor_style_handles = [
        Patch(facecolor="#666666", edgecolor="black", label="Ties are False"),
        Patch(facecolor="#666666", edgecolor="black", alpha=0.35, linestyle="--", label="Ties are True"),
    ]
    success_style_handles = [
        plt.Line2D([0], [0], color="#555555", linestyle="--", linewidth=1.8, marker="o", markersize=5, label="Total Set"),
        plt.Line2D([0], [0], color="#555555", linestyle="-", linewidth=2.0, marker="o", markersize=5, label="Evaluable Only"),
    ]
    fig.legend(
        handles=method_handles,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.995),
        bbox_transform=fig.transFigure,
        ncol=len(methods),
        frameon=False,
    )
    fig.legend(
        handles=success_style_handles,
        loc="upper left",
        bbox_to_anchor=(0.48, 0.995),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
    )
    fig.legend(
        handles=donor_style_handles,
        loc="upper left",
        bbox_to_anchor=(0.77, 0.995),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.06, top=0.93)
    _set_axes_size_inches(
        axes["coverage"],
        width_in=side_plot_width_in,
        height_in=side_plot_height_in,
    )
    _set_axes_size_inches(
        axes["class"],
        width_in=success_plot_width_in,
        height_in=success_plot_height_in,
        anchor_y="top",
    )
    _set_axes_size_inches(
        axes["donor"],
        width_in=side_plot_width_in,
        height_in=side_plot_height_in,
    )
    _set_axes_size_inches(
        axes["superclass"],
        width_in=success_plot_width_in,
        height_in=success_plot_height_in,
    )
    _set_axes_size_inches(
        axes["pathway"],
        width_in=success_plot_width_in,
        height_in=success_plot_height_in,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_missing_report(
    output_path: Path,
    truth_ids: list[str],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    methods: list[str],
) -> None:
    rows = []
    for query_id in truth_ids:
        row = {"Query": query_id}
        for method in methods:
            row[f"In_{method}"] = int(query_id in predictions_by_method.get(method, {}))
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_path, sep="\t", index=False)


def evaluable_queries_for_methods(
    truth: dict[str, dict[str, set[str]]],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    ai_methods: list[str],
) -> list[str]:
    if not ai_methods:
        return sorted(truth.keys())
    ai_query_sets = [set(predictions_by_method.get(method, {})) for method in ai_methods]
    if not ai_query_sets:
        return sorted(truth.keys())
    return sorted(set(truth).intersection(*ai_query_sets))


def _clean_row_index_values(values: object) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    cleaned = []
    for value in values:
        text = str(value).strip()
        if text and text != "NA":
            cleaned.append(text)
    return cleaned


def _citation_dois_for_test_rows(citations: object) -> list[str]:
    dois: set[str] = set()
    for citation in citations or []:
        doi = str(citation.get("DOI", "") or "").strip()
        if not doi or doi == "NA":
            continue
        citation_rows = _clean_row_index_values(citation.get("row_index"))
        if not citation_rows or {row[0] for row in citation_rows} == {"3"}:
            dois.add(doi)
    return sorted(dois)


def _collect_query_dois(
    db: dict,
    *,
    truth: dict[str, dict[str, set[str]]],
    assay_truth: dict[str, dict[str, set[str]]],
) -> dict[str, list[str]]:
    query_dois: dict[str, list[str]] = {}
    enzymes = db["enzymes"]
    assay_ids = set(assay_truth)
    for query_id in truth:
        if query_id in assay_ids:
            query_dois[query_id] = []
            continue
        enzyme = enzymes.get(query_id, {})
        query_dois[query_id] = _citation_dois_for_test_rows(enzyme.get("citations"))
    return query_dois


def _normalize_crossref_date_parts(date_parts: object) -> str:
    if not isinstance(date_parts, list) or not date_parts:
        return ""
    first = date_parts[0]
    if not isinstance(first, list) or not first:
        return ""
    cleaned = []
    for value in first[:3]:
        try:
            cleaned.append(int(value))
        except (TypeError, ValueError):
            return ""
    if len(cleaned) == 1:
        return f"{cleaned[0]:04d}"
    if len(cleaned) == 2:
        return f"{cleaned[0]:04d}-{cleaned[1]:02d}"
    return f"{cleaned[0]:04d}-{cleaned[1]:02d}-{cleaned[2]:02d}"


def _extract_publication_date_from_crossref(message: object) -> str:
    if not isinstance(message, dict):
        return ""
    for key in ("published-print", "published-online", "issued", "created"):
        value = message.get(key)
        if not isinstance(value, dict):
            continue
        normalized = _normalize_crossref_date_parts(value.get("date-parts"))
        if normalized:
            return normalized
    return ""


def _load_doi_date_cache(cache_path: Path) -> dict[str, str]:
    if not cache_path.is_file():
        return {}
    try:
        with cache_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def _save_doi_date_cache(cache_path: Path, cache: dict[str, str]) -> None:
    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


def fetch_doi_publication_dates(dois: list[str], *, cache_path: Path) -> dict[str, str]:
    cache = _load_doi_date_cache(cache_path)
    resolved: dict[str, str] = {}
    updated = False
    for doi in sorted({str(value).strip() for value in dois if str(value).strip()}):
        if doi in cache:
            resolved[doi] = cache[doi]
            continue
        request = Request(
            f"https://api.crossref.org/works/{quote(doi, safe='')}",
            headers={
                "Accept": "application/json",
                "User-Agent": DOI_LOOKUP_USER_AGENT,
            },
        )
        publication_date = ""
        try:
            with urlopen(request, timeout=20) as response:
                payload = json.load(response)
            publication_date = _extract_publication_date_from_crossref(payload.get("message"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
            publication_date = ""
        cache[doi] = publication_date
        resolved[doi] = publication_date
        updated = True
        time.sleep(0.1)
    if updated:
        _save_doi_date_cache(cache_path, cache)
    return resolved


def build_query_provenance(
    db: dict,
    *,
    truth: dict[str, dict[str, set[str]]],
    assay_truth: dict[str, dict[str, set[str]]],
    assay_annotations: dict[str, dict[str, str]],
    doi_publication_dates: dict[str, str],
) -> dict[str, dict[str, str]]:
    provenance: dict[str, dict[str, str]] = {}
    enzymes = db["enzymes"]
    assay_ids = set(assay_truth)

    for query_id in truth:
        enzyme = enzymes.get(query_id, {})
        assay_annotation = assay_annotations.get(query_id, {})
        row_index = _clean_row_index_values(enzyme.get("row_index"))
        orthology = enzyme.get("orthology_data") or {}
        doi_list = [] if query_id in assay_ids else _citation_dois_for_test_rows(enzyme.get("citations"))
        doi_date_list = [doi_publication_dates.get(doi, "") for doi in doi_list]
        associated_compounds = [str(name).strip() for name in enzyme.get("associated_compounds") or [] if str(name).strip()]
        provenance[query_id] = {
            "query_source": "assayed_in_this_work" if query_id in assay_ids else "published_activity",
            "row_index": ";".join(row_index),
            "organism": str(enzyme.get("organism", "") or ""),
            "common_name": str(enzyme.get("common_name", "") or ""),
            "full_name": str(enzyme.get("full_name", "") or ""),
            "orthologous_group": str(
                orthology.get("orthologous_group", "")
                or assay_annotation.get("orthogroup", "")
                or ""
            ),
            "associated_compounds": "|".join(associated_compounds),
            "published_doi": ";".join(doi_list),
            "published_doi_date": ";".join(doi_date_list),
            "is_assayed_in_this_work": str(int(query_id in assay_ids)),
            "is_published_activity": str(int(query_id not in assay_ids and bool(doi_list))),
        }
    return provenance


def method_export_prefix(method: str) -> str:
    return method_label(method)


def summarize_ranked_predictions_for_export(
    ranked_labels: list[tuple[str, float]],
    truth_labels: set[str],
    *,
    method: str,
    task: str,
    top_k: int,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> dict[str, object]:
    top1 = ranked_labels[0][0] if ranked_labels else ""
    top1_score = ranked_labels[0][1] if ranked_labels else math.nan
    top1_boundary = top_score_boundary_labels(ranked_labels)
    topk = top_k_boundary_labels(ranked_labels, top_k)
    return {
        "top1": top1,
        "top1_score": top1_score,
        "top1_correct": int(
            bool(top1)
            and label_matches_truth(
                top1,
                truth_labels,
                method=method,
                task=task,
                label_expansions_by_method=label_expansions_by_method,
            )
        ),
        "top1_boundary": "; ".join(top1_boundary),
        "top1_boundary_label_count": len(top1_boundary),
        "top1_strict_correct": int(
            len(set(top1_boundary)) == 1
            and boundary_hit(
                top1_boundary,
                truth_labels,
                method=method,
                task=task,
                label_expansions_by_method=label_expansions_by_method,
            )
        ),
        "top1_lenient_correct": boundary_hit(
            top1_boundary,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ),
        "topk": "; ".join(topk),
        "topk_label_count": len(topk),
        "topk_hit": boundary_hit(
            topk,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ),
        "any_rank_hit": ranked_any_hit(
            ranked_labels,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ),
        "mrr": reciprocal_rank(
            ranked_labels,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ),
        "first_true_rank": first_true_rank(
            ranked_labels,
            truth_labels,
            method=method,
            task=task,
            label_expansions_by_method=label_expansions_by_method,
        ),
    }


def base_query_export_row(
    *,
    truth: dict[str, dict[str, set[str]]],
    query_provenance: dict[str, dict[str, str]],
    og_meta: dict[str, dict[str, str]],
    query_id: str,
    evaluable_set: set[str],
) -> dict[str, object]:
    query_truth = truth.get(query_id, {})
    query_meta = query_provenance.get(query_id, {})
    og_query_meta = og_meta.get(query_id, {})
    return {
        "fasta_id": query_id,
        "row_index": query_meta.get("row_index", ""),
        "organism": query_meta.get("organism", ""),
        "common_name": query_meta.get("common_name", ""),
        "full_name": query_meta.get("full_name", ""),
        "orthologous_group": query_meta.get("orthologous_group", ""),
        "query_source": query_meta.get("query_source", ""),
        "is_evaluable_only": int(query_id in evaluable_set),
        "is_full_set": 1,
        "is_assayed_in_this_work": int(query_meta.get("is_assayed_in_this_work", "0")),
        "is_published_activity": int(query_meta.get("is_published_activity", "0")),
        "published_doi": query_meta.get("published_doi", ""),
        "published_doi_date": query_meta.get("published_doi_date", ""),
        "associated_compounds": query_meta.get("associated_compounds", ""),
        "known_donor_labels": "; ".join(sorted(query_truth.get("donor", set()))),
        "known_acceptor_class_labels": "; ".join(sorted(query_truth.get("acceptor_class", set()))),
        "known_acceptor_superclass_labels": "; ".join(sorted(query_truth.get("acceptor_superclass", set()))),
        "known_acceptor_pathway_labels": "; ".join(sorted(query_truth.get("acceptor_pathway", set()))),
        "og_assignment_hit": og_query_meta.get("og_assignment_hit", ""),
        "og_assignment_og": og_query_meta.get("orthogroup", ""),
        "og_inference_status": og_query_meta.get("inference_status", ""),
    }


def ordered_export_query_ids(
    query_ids: list[str],
    query_provenance: dict[str, dict[str, str]],
) -> list[str]:
    return sorted(
        query_ids,
        key=lambda query_id: (
            -int(query_provenance.get(query_id, {}).get("is_assayed_in_this_work", "0")),
            query_id,
        ),
    )


def build_known_activity_export(
    *,
    truth: dict[str, dict[str, set[str]]],
    og_meta: dict[str, dict[str, str]],
    query_provenance: dict[str, dict[str, str]],
    evaluable_queries: list[str],
) -> pd.DataFrame:
    evaluable_set = set(evaluable_queries)
    export_query_ids = ordered_export_query_ids(sorted(evaluable_set), query_provenance)
    rows = [
        base_query_export_row(
            truth=truth,
            query_provenance=query_provenance,
            og_meta=og_meta,
            query_id=query_id,
            evaluable_set=evaluable_set,
        )
        for query_id in export_query_ids
    ]
    return pd.DataFrame(rows)


def build_donor_prediction_export(
    *,
    truth: dict[str, dict[str, set[str]]],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    methods: list[str],
    og_meta: dict[str, dict[str, str]],
    query_provenance: dict[str, dict[str, str]],
    evaluable_queries: list[str],
    top_k: int,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> pd.DataFrame:
    evaluable_set = set(evaluable_queries)
    export_query_ids = ordered_export_query_ids(sorted(evaluable_set), query_provenance)
    rows = []
    for query_id in export_query_ids:
        row = base_query_export_row(
            truth=truth,
            query_provenance=query_provenance,
            og_meta=og_meta,
            query_id=query_id,
            evaluable_set=evaluable_set,
        )
        truth_labels = truth.get(query_id, {}).get("donor", set())
        for method in methods:
            prefix = method_export_prefix(method)
            ranked_labels = predictions_by_method.get(method, {}).get(query_id, {}).get("donor", [])
            summary = summarize_ranked_predictions_for_export(
                ranked_labels,
                truth_labels,
                method=method,
                task="donor",
                top_k=top_k,
                label_expansions_by_method=label_expansions_by_method,
            )
            for key, value in summary.items():
                row[f"{prefix}_donor_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def build_acceptor_prediction_export(
    *,
    truth: dict[str, dict[str, set[str]]],
    predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    methods: list[str],
    og_meta: dict[str, dict[str, str]],
    query_provenance: dict[str, dict[str, str]],
    evaluable_queries: list[str],
    top_k: int,
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> pd.DataFrame:
    evaluable_set = set(evaluable_queries)
    export_query_ids = ordered_export_query_ids(sorted(evaluable_set), query_provenance)
    rows = []
    for query_id in export_query_ids:
        row = base_query_export_row(
            truth=truth,
            query_provenance=query_provenance,
            og_meta=og_meta,
            query_id=query_id,
            evaluable_set=evaluable_set,
        )
        for task in ACCEPTOR_TASKS:
            truth_labels = truth.get(query_id, {}).get(task, set())
            for method in methods:
                prefix = method_export_prefix(method)
                ranked_labels = predictions_by_method.get(method, {}).get(query_id, {}).get(task, [])
                summary = summarize_ranked_predictions_for_export(
                    ranked_labels,
                    truth_labels,
                    method=method,
                    task=task,
                    top_k=top_k,
                    label_expansions_by_method=label_expansions_by_method,
                )
                for key, value in summary.items():
                    row[f"{prefix}_{task}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def summary_pdf_path(output_dir: Path) -> Path:
    tag = output_dir.name
    if tag in {"pre_correction", "post_correction"}:
        return output_dir / f"og_vs_ai_summary_{tag}.pdf"
    parent_tag = output_dir.parent.name
    if parent_tag in {"pre_correction", "post_correction"}:
        return output_dir / f"og_vs_ai_summary_{parent_tag}.pdf"
    return output_dir / "og_vs_ai_summary.pdf"


def run_comparison(
    *,
    output_dir: Path,
    truth: dict[str, dict[str, set[str]]],
    og_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    og_meta: dict[str, dict[str, str]],
    ai_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    ai_meta: dict[str, str],
    ai_method: str,
    truth_ids: list[str],
    top_k: int,
    query_provenance: dict[str, dict[str, str]],
    label_expansions_by_method: dict[str, dict[str, set[str]]] | None = None,
) -> None:
    ensure_dir(output_dir)
    methods = [OG_METHOD, ai_method]
    predictions_by_method = {
        OG_METHOD: og_predictions,
        ai_method: ai_predictions,
    }
    if label_expansions_by_method is None:
        label_expansions_by_method = {}
    ai_meta_by_method = {
        OG_METHOD: {},
        ai_method: ai_meta,
    }
    common_queries = evaluable_queries_for_methods(truth, predictions_by_method, [ai_method])
    if not common_queries:
        raise SystemExit(f"No shared queries were found for {ai_method}.")

    write_missing_report(output_dir / "missing_query_report.tsv", truth_ids, predictions_by_method, methods)

    per_query_df = build_per_query_table(
        common_queries,
        truth,
        predictions_by_method,
        og_meta,
        top_k,
        methods,
        label_expansions_by_method,
    )
    metrics_df = summarize_metrics(per_query_df, methods, ai_meta_by_method)
    label_metrics_df = summarize_label_metrics(
        common_queries,
        truth,
        predictions_by_method,
        methods,
        top_k,
        label_expansions_by_method,
    )
    success_at_k_df = build_success_at_k_table(
        common_queries,
        truth,
        predictions_by_method,
        methods,
        max_k=max(top_k, 10),
        label_expansions_by_method=label_expansions_by_method,
    )

    per_query_df.to_csv(output_dir / "per_query_comparison.tsv", sep="\t", index=False)
    metrics_df.to_csv(output_dir / "summary_metrics.tsv", sep="\t", index=False)
    label_metrics_df.to_csv(output_dir / "label_metrics.tsv", sep="\t", index=False)
    success_at_k_df.to_csv(output_dir / "query_success_at_k.tsv", sep="\t", index=False)
    known_activity_df = build_known_activity_export(
        truth=truth,
        og_meta=og_meta,
        query_provenance=query_provenance,
        evaluable_queries=common_queries,
    )
    donor_predictions_df = build_donor_prediction_export(
        truth=truth,
        predictions_by_method=predictions_by_method,
        methods=methods,
        og_meta=og_meta,
        query_provenance=query_provenance,
        evaluable_queries=common_queries,
        top_k=top_k,
        label_expansions_by_method=label_expansions_by_method,
    )
    acceptor_predictions_df = build_acceptor_prediction_export(
        truth=truth,
        predictions_by_method=predictions_by_method,
        methods=methods,
        og_meta=og_meta,
        query_provenance=query_provenance,
        evaluable_queries=common_queries,
        top_k=top_k,
        label_expansions_by_method=label_expansions_by_method,
    )
    known_activity_df.to_csv(output_dir / "test_set_known_activity.tsv", sep="\t", index=False)
    donor_predictions_df.to_csv(output_dir / "test_set_donor_predictions.tsv", sep="\t", index=False)
    acceptor_predictions_df.to_csv(output_dir / "test_set_acceptor_predictions.tsv", sep="\t", index=False)
    plot_summary(metrics_df, success_at_k_df, summary_pdf_path(output_dir), methods, top_k)


def run_combined_comparison(
    *,
    output_dir: Path,
    truth: dict[str, dict[str, set[str]]],
    og_predictions: dict[str, dict[str, list[tuple[str, float]]]],
    og_meta: dict[str, dict[str, str]],
    ai_predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]],
    ai_meta_by_method: dict[str, dict[str, str]],
    truth_ids: list[str],
    top_k: int,
    query_provenance: dict[str, dict[str, str]],
    label_expansions_by_method: dict[str, dict[str, set[str]]],
) -> None:
    ensure_dir(output_dir)
    methods = [OG_METHOD] + [method for method in ai_predictions_by_method]
    preferred_order = [OG_METHOD, "AI_esmc_seq_embed", "AI_concat"]
    methods = [method for method in preferred_order if method in methods] + [method for method in methods if method not in preferred_order]
    predictions_by_method = {OG_METHOD: og_predictions, **ai_predictions_by_method}
    common_queries = evaluable_queries_for_methods(
        truth,
        predictions_by_method,
        list(ai_predictions_by_method),
    )
    if not common_queries:
        raise SystemExit(f"No shared queries were found for combined output {output_dir}.")

    write_missing_report(output_dir / "missing_query_report.tsv", truth_ids, predictions_by_method, methods)

    per_query_df = build_per_query_table(
        common_queries,
        truth,
        predictions_by_method,
        og_meta,
        top_k,
        methods,
        label_expansions_by_method,
    )
    metrics_df = summarize_metrics(per_query_df, methods, {OG_METHOD: {}, **ai_meta_by_method})
    label_metrics_df = summarize_label_metrics(
        common_queries,
        truth,
        predictions_by_method,
        methods,
        top_k,
        label_expansions_by_method,
    )
    success_at_k_df = build_success_at_k_table(
        common_queries,
        truth,
        predictions_by_method,
        methods,
        max_k=max(top_k, 10),
        label_expansions_by_method=label_expansions_by_method,
    )

    per_query_df.to_csv(output_dir / "per_query_comparison.tsv", sep="\t", index=False)
    metrics_df.to_csv(output_dir / "summary_metrics.tsv", sep="\t", index=False)
    label_metrics_df.to_csv(output_dir / "label_metrics.tsv", sep="\t", index=False)
    success_at_k_df.to_csv(output_dir / "query_success_at_k.tsv", sep="\t", index=False)
    known_activity_df = build_known_activity_export(
        truth=truth,
        og_meta=og_meta,
        query_provenance=query_provenance,
        evaluable_queries=common_queries,
    )
    donor_predictions_df = build_donor_prediction_export(
        truth=truth,
        predictions_by_method=predictions_by_method,
        methods=methods,
        og_meta=og_meta,
        query_provenance=query_provenance,
        evaluable_queries=common_queries,
        top_k=top_k,
        label_expansions_by_method=label_expansions_by_method,
    )
    acceptor_predictions_df = build_acceptor_prediction_export(
        truth=truth,
        predictions_by_method=predictions_by_method,
        methods=methods,
        og_meta=og_meta,
        query_provenance=query_provenance,
        evaluable_queries=common_queries,
        top_k=top_k,
        label_expansions_by_method=label_expansions_by_method,
    )
    known_activity_df.to_csv(output_dir / "test_set_known_activity.tsv", sep="\t", index=False)
    donor_predictions_df.to_csv(output_dir / "test_set_donor_predictions.tsv", sep="\t", index=False)
    acceptor_predictions_df.to_csv(output_dir / "test_set_acceptor_predictions.tsv", sep="\t", index=False)
    plot_summary(metrics_df, success_at_k_df, summary_pdf_path(output_dir), methods, top_k)


def main() -> None:
    args = parse_args()
    ai_tsv, og_tsv, db_path, output_dir, merge_json_dir = resolve_runtime_paths(args)
    pickled_models_dir, func_cache_path, struc_cache_path = resolve_pickle_paths(args, ai_tsv)
    ensure_dir(output_dir)

    feature_sets = parse_feature_sets(args.ai_feature_sets)
    if not feature_sets:
        raise SystemExit("No AI feature sets were provided.")

    db = load_database(db_path)
    truth_ids = collect_test_ids(db)
    truth = build_truth_labels(db, truth_ids)
    assay_truth: dict[str, dict[str, set[str]]] = {}
    assay_annotations: dict[str, dict[str, str]] = {}
    assay_og_tsv_path: Path | None = None
    assay_feature_cache_payload: dict[str, object] | None = None
    if args.assay_tsv:
        assay_tsv = Path(args.assay_tsv).resolve()
        if not assay_tsv.is_file():
            raise FileNotFoundError(f"Assay TSV not found: {assay_tsv}")
        assay_truth = load_assay_truth(assay_tsv, db)
        assay_annotations = load_assay_annotations(assay_tsv)
        truth.update(assay_truth)
        if args.assay_og_tsv:
            assay_og_tsv_path = Path(args.assay_og_tsv).resolve()
        else:
            candidate = assay_tsv.parent / "assay_sequences_FP_OG.annotated.tsv"
            if candidate.is_file():
                assay_og_tsv_path = candidate.resolve()
        if assay_og_tsv_path is not None and not assay_og_tsv_path.is_file():
            raise FileNotFoundError(f"Assay OG TSV not found: {assay_og_tsv_path}")
    query_dois = _collect_query_dois(db, truth=truth, assay_truth=assay_truth)
    all_dois = sorted({doi for doi_list in query_dois.values() for doi in doi_list})
    doi_publication_dates = fetch_doi_publication_dates(
        all_dois,
        cache_path=output_dir / DOI_CACHE_FILENAME,
    )
    query_provenance = build_query_provenance(
        db,
        truth=truth,
        assay_truth=assay_truth,
        assay_annotations=assay_annotations,
        doi_publication_dates=doi_publication_dates,
    )
    all_truth_ids = sorted(truth.keys())
    class_to_superclasses, class_to_pathways = build_acceptor_level_maps(db)
    feature_cache_payload = None
    if pickled_models_dir is not None:
        if not pickled_models_dir.is_dir():
            raise FileNotFoundError(f"Pickled model directory not found: {pickled_models_dir}")
        if func_cache_path is None or not func_cache_path.is_file():
            raise FileNotFoundError(
                "A valid function-logit cache is required for pickle-backed scoring. "
                f"Resolved path: {func_cache_path}"
            )
        if struc_cache_path is None or not struc_cache_path.is_file():
            raise FileNotFoundError(
                "A valid structure-embedding cache is required for pickle-backed scoring. "
                f"Resolved path: {struc_cache_path}"
            )
        feature_cache_payload = load_feature_cache_payload(func_cache_path, struc_cache_path)
        if args.assay_feature_cache:
            assay_feature_cache_path = Path(args.assay_feature_cache).resolve()
            if not assay_feature_cache_path.is_file():
                raise FileNotFoundError(f"Assay feature cache not found: {assay_feature_cache_path}")
            assay_feature_cache_payload = load_prediction_feature_cache(assay_feature_cache_path)

    og_predictions, og_meta = load_og_predictions(og_tsv, db)
    if assay_og_tsv_path is not None:
        assay_og_predictions, assay_og_meta = load_og_predictions(assay_og_tsv_path, db)
        og_predictions, og_meta = merge_og_prediction_sources(
            og_predictions,
            og_meta,
            assay_og_predictions,
            assay_og_meta,
        )
    pre_ai_predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]] = {}
    post_ai_predictions_by_method: dict[str, dict[str, dict[str, list[tuple[str, float]]]]] = {}
    pre_ai_meta_by_method: dict[str, dict[str, str]] = {}
    post_ai_meta_by_method: dict[str, dict[str, str]] = {}
    pre_label_expansions_by_method: dict[str, dict[str, set[str]]] = {}
    post_label_expansions_by_method: dict[str, dict[str, set[str]]] = {}

    for feature_set in feature_sets:
        method = ai_method_name(feature_set)
        feature_tag = canonical_feature_tag(feature_set)
        bundle_path = None
        if pickled_models_dir is not None:
            candidate = pickled_models_dir / f"battery_{feature_tag}_trained_models.pkl"
            if candidate.is_file():
                bundle_path = candidate
        ai_predictions, ai_meta = load_ai_predictions(
            ai_tsv,
            feature_set=feature_set,
            test_variant=args.ai_test_variant,
            pickle_bundle_path=bundle_path,
            feature_cache_payload=feature_cache_payload,
            target_ids=truth_ids,
        )
        if assay_truth and assay_feature_cache_payload is not None and bundle_path is not None:
            assay_ai_predictions = score_pickled_bundle(
                bundle_path,
                assay_feature_cache_payload,
                target_ids=sorted(assay_truth),
            )
            assay_ai_predictions = derive_higher_acceptor_level_predictions(
                assay_ai_predictions,
                class_to_superclasses=class_to_superclasses,
                class_to_pathways=class_to_pathways,
            )
            ai_predictions = merge_prediction_sources(
                ai_predictions,
                assay_ai_predictions,
                only_missing_labels=False,
            )

        run_comparison(
            output_dir=output_dir / "pre_correction" / feature_tag,
            truth=truth,
            og_predictions=og_predictions,
            og_meta=og_meta,
            ai_predictions=ai_predictions,
            ai_meta=ai_meta,
            ai_method=method,
            truth_ids=all_truth_ids,
            top_k=args.top_k,
            query_provenance=query_provenance,
            label_expansions_by_method={},
        )
        pre_ai_predictions_by_method[method] = ai_predictions
        pre_ai_meta_by_method[method] = ai_meta

        merge_path = merge_json_dir / f"cross_label_merges_{feature_tag}.json"
        if not merge_path.exists():
            raise SystemExit(f"Missing merge JSON for feature set {feature_set!r}: {merge_path}")
        label_to_group = load_merge_map(merge_path)
        merged_ai_predictions = merge_predictions(ai_predictions, label_to_group)
        label_expansion_map = build_label_expansion_map(label_to_group)

        run_comparison(
            output_dir=output_dir / "post_correction" / feature_tag,
            truth=truth,
            og_predictions=og_predictions,
            og_meta=og_meta,
            ai_predictions=merged_ai_predictions,
            ai_meta=ai_meta,
            ai_method=method,
            truth_ids=all_truth_ids,
            top_k=args.top_k,
            query_provenance=query_provenance,
            label_expansions_by_method={method: label_expansion_map},
        )
        post_ai_predictions_by_method[method] = merged_ai_predictions
        post_ai_meta_by_method[method] = ai_meta
        post_label_expansions_by_method[method] = label_expansion_map

        print(f"Processed feature set {feature_set} into {output_dir / 'pre_correction' / feature_tag} and {output_dir / 'post_correction' / feature_tag}")

    run_combined_comparison(
        output_dir=output_dir / "pre_correction",
        truth=truth,
        og_predictions=og_predictions,
        og_meta=og_meta,
        ai_predictions_by_method=pre_ai_predictions_by_method,
        ai_meta_by_method=pre_ai_meta_by_method,
        truth_ids=all_truth_ids,
        top_k=args.top_k,
        query_provenance=query_provenance,
        label_expansions_by_method=pre_label_expansions_by_method,
    )
    run_combined_comparison(
        output_dir=output_dir / "post_correction",
        truth=truth,
        og_predictions=og_predictions,
        og_meta=og_meta,
        ai_predictions_by_method=post_ai_predictions_by_method,
        ai_meta_by_method=post_ai_meta_by_method,
        truth_ids=all_truth_ids,
        top_k=args.top_k,
        query_provenance=query_provenance,
        label_expansions_by_method=post_label_expansions_by_method,
    )


if __name__ == "__main__":
    main()
