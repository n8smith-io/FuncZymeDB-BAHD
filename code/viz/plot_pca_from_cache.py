#!/usr/bin/env python3
"""
plot_pca_from_cache.py

Build PCA plots of BAHD function embeddings (donor-type + orthogroup) directly from the
raw function-logit cache produced by ``code/ml/cache_func_logits.py``.

Usage example:
    python code/viz/plot_pca_from_cache.py \
        --run_dir data/ml/results/v12/20260318_174804
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from typing import Any, Dict, Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(REPO_ROOT, "code", "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from utils import prepare_embeddings


DEFAULT_COLOR_CHOICES_PATH = os.path.join(
    REPO_ROOT, "data", "reference", "color", "color_choices.json"
)
DEFAULT_DATABASE_JSON_PATH = os.path.join(
    REPO_ROOT, "data", "database", "BAHDv8.pfam.og.struct.json"
)


PCA_FIGSIZE = (6, 6)
PCA_ALPHA = 0.75
PCA_EDGECOLOR = "k"
PCA_LINEWIDTHS = 0.3
PCA_LEGEND_KWARGS = dict(
    title="Donor Type",
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize="small",
    ncol=1,
)
OG_LEGEND_KWARGS = dict(
    title="OG",
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize="small",
    ncol=1,
)
MODE_COLOR_MAP = {
    "esmc_seq_embed": "#fca635",
    "esm3_struc_embed": "#e06461",
    "esm3_func_logit": "#b02a8f",
    "esm3_concat": "#6a00a7",
    "func_logit": "#b02a8f",
    "concat": "#6a00a7",
}
DONOR_COLOR_MAP = {
    "aromatic": "#5C00A5",
    "both": "#CB4777",
    "aliphatic": "#FDB32E",
}
MODE_ALIAS_MAP = {
    "func_logit": "esm3_func_logit",
    "concat": "esm3_concat",
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}
MODE_LABEL_MAP = {
    "esmc_seq_embed": "ESMC:SeqEmbed",
    "esm3_struc_embed": "ESM3:StrucEmbed",
    "esm3_func_logit": "ESM3:FuncLogit",
    "esm3_concat": "ESM3:FL-SE",
}
CLADE_PALETTE_DARK_TO_LIGHT = [
    "#0C0786",
    "#6A00A7",
    "#B02A8F",
    "#E06461",
    "#FCA635",
    "#EFF821",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Produce PCA plots from the mean-pooled function logits cache."
    )
    parser.add_argument(
        "--run_dir",
        default=None,
        help=(
            "Path to a v12 run directory (e.g. data/ml/results/v12/<run_name>). "
            "If omitted, the latest run under data/ml/results/v12 is used."
        ),
    )
    parser.add_argument(
        "--metrics_json",
        default=None,
        help=(
            "Path to metrics_v12_*.json. If omitted, auto-select latest under "
            "<run_dir>/results/run_*/metrics_v12_*.json."
        ),
    )
    parser.add_argument(
        "--cache_file",
        default=None,
        help=(
            "Override cache file path. If omitted, use metrics paths.func_logit_cache, "
            "then fallback to data/ml/cache_func_logits.pt."
        ),
    )
    parser.add_argument(
        "--variant",
        default=None,
        help=(
            "Function-logit variant key or alias to use from cache function_logits_by_variant. "
            "Default: metrics config.primary_variant, else first available variant."
        ),
    )
    parser.add_argument(
        "--results_dir",
        default=None,
        help=(
            "Destination folder for PCA figures. "
            "Default: <run_dir>/results/_from_cache."
        ),
    )
    parser.add_argument(
        "--pickled_models_dir",
        default=None,
        help=(
            "Directory containing pickled models. "
            "Default: metrics paths.pickled_models_dir or <run_dir>/pickled_models."
        ),
    )
    parser.add_argument(
        "--aromatic_model",
        default=None,
        help="Optional aromatic donor model payload (overrides auto-discovery).",
    )
    parser.add_argument(
        "--aliphatic_model",
        default=None,
        help="Optional aliphatic donor model payload (overrides auto-discovery).",
    )
    parser.add_argument(
        "--color_choices",
        default=DEFAULT_COLOR_CHOICES_PATH,
        help="Path to color_choices.json for picking distinct OG colors.",
    )
    parser.add_argument(
        "--database_json",
        default=DEFAULT_DATABASE_JSON_PATH,
        help=(
            "Path to BAHD database JSON used to map enzymes to acceptor superclasses. "
            "Default: repo-root data/database/BAHDv8.pfam.og.struct.json."
        ),
    )
    parser.add_argument(
        "--unchar_feature_cache",
        default=os.path.abspath(
            os.path.join(REPO_ROOT, "data", "ml", "prediction", "unchar_BAHD_features.pt")
        ),
        help="Path to uncharacterized BAHD feature cache.",
    )
    parser.add_argument(
        "--orthology_db",
        default=os.path.join(REPO_ROOT, "data", "orthology", "BAHDv8_OG.json"),
        help="Path to orthology database JSON used for uncharacterized OG membership.",
    )
    parser.add_argument(
        "--og_clade_labels_tsv",
        default=os.path.abspath(
            os.path.join(
                REPO_ROOT,
                "data",
                "phylo",
                "iTOL_tree_annotation",
                "BAHDv8_og_to_clade_labels.tsv",
            )
        ),
        help="TSV mapping OGs to clade labels for the uncharacterized ESMC PCA plot.",
    )
    return parser.parse_args()


def _infer_run_dir_from_metrics(metrics_path: Path) -> Path | None:
    # Expected: <run_dir>/results/run_<i>/metrics_v12_<i>.json
    parts = metrics_path.parts
    if len(parts) >= 4 and parts[-2].startswith("run_") and parts[-3] == "results":
        return metrics_path.parent.parent.parent
    return None


def _find_latest_run_dir(base_dir: Path) -> Path | None:
    if not base_dir.is_dir():
        return None
    candidates = [path for path in base_dir.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.name)[-1]


def _find_latest_metrics_json(run_dir: Path) -> Path | None:
    candidates = sorted((run_dir / "results").glob("run_*/metrics_v12_*.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_runtime_paths(args: argparse.Namespace) -> Dict[str, Any]:
    metrics_path = Path(args.metrics_json).resolve() if args.metrics_json else None
    run_dir = Path(args.run_dir).resolve() if args.run_dir else None
    if metrics_path is not None:
        if not metrics_path.is_file():
            raise FileNotFoundError(f"metrics_json not found: {metrics_path}")
        if run_dir is None:
            inferred = _infer_run_dir_from_metrics(metrics_path)
            if inferred is not None:
                run_dir = inferred.resolve()

    if run_dir is None:
        run_dir = _find_latest_run_dir(Path("data/ml/results/v12").resolve())
        if run_dir is None:
            raise FileNotFoundError(
                "Could not resolve run directory. Provide --run_dir or --metrics_json."
            )
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    if metrics_path is None:
        metrics_path = _find_latest_metrics_json(run_dir)
        if metrics_path is None:
            raise FileNotFoundError(
                f"No metrics_v12_*.json found under {run_dir / 'results' / 'run_*'}"
            )
    metrics_payload = _load_json(metrics_path)
    metrics_paths = metrics_payload.get("paths", {}) if isinstance(metrics_payload, dict) else {}

    cache_file = Path(
        args.cache_file
        or metrics_paths.get("func_logit_cache")
        or "data/ml/cache_func_logits.pt"
    ).resolve()
    struc_cache_file = Path(
        metrics_paths.get("struc_embed_cache") or "data/ml/cache_struc_embeddings.pt"
    ).resolve()

    results_dir = Path(
        args.results_dir
        or str(run_dir / "results" / "_from_cache")
    ).resolve()

    pickled_models_dir_raw = args.pickled_models_dir or metrics_paths.get("pickled_models_dir")
    pickled_models_dir = Path(pickled_models_dir_raw).resolve() if pickled_models_dir_raw else (run_dir / "pickled_models").resolve()

    return {
        "run_dir": run_dir,
        "metrics_json": metrics_path,
        "metrics_payload": metrics_payload,
        "cache_file": str(cache_file),
        "struc_cache_file": str(struc_cache_file),
        "results_dir": str(results_dir),
        "pickled_models_dir": str(pickled_models_dir),
    }


def load_cache(cache_file: str) -> Dict[str, Any]:
    if not os.path.isfile(cache_file):
        raise FileNotFoundError(f"Cache file not found: {cache_file}")
    cache = torch.load(cache_file, map_location="cpu")
    required = {
        "fasta_ids",
        "orthogroup_labels",
        "labels",
        "label_names",
    }
    missing = required - set(cache.keys())
    if missing:
        raise KeyError(f"Cache at {cache_file} is missing keys: {sorted(missing)}")
    return cache


def resolve_function_logits(
    cache: Dict[str, Any],
    preferred_variant: str | None = None,
) -> tuple[Sequence[Any], str]:
    if "function_logits" in cache:
        return cache["function_logits"], "function_logits"

    by_variant = cache.get("function_logits_by_variant")
    if not isinstance(by_variant, dict) or not by_variant:
        raise KeyError("Cache is missing both 'function_logits' and non-empty 'function_logits_by_variant'.")

    aliases = cache.get("function_logit_variant_aliases") or {}
    candidate = preferred_variant
    if candidate and candidate in aliases:
        candidate = aliases[candidate]
    if candidate and candidate in by_variant:
        return by_variant[candidate], candidate

    first_key = sorted(by_variant.keys())[0]
    if preferred_variant:
        print(
            "[INFO] Requested variant not found in cache: "
            f"{preferred_variant}. Falling back to {first_key}."
        )
    else:
        print(f"[INFO] No variant specified; using cache variant: {first_key}")
    return by_variant[first_key], first_key


def build_residue_mean_embeddings(logits_or_embeddings: Sequence[Any]) -> np.ndarray:
    if isinstance(logits_or_embeddings, torch.Tensor):
        tensor = torch.as_tensor(logits_or_embeddings)
        if tensor.ndim == 1:
            return tensor.unsqueeze(0).cpu().numpy().astype(np.float32, copy=False)
        if tensor.ndim == 2:
            return tensor.cpu().numpy().astype(np.float32, copy=False)
        tensors = [tensor[i] for i in range(tensor.shape[0])]
        return prepare_embeddings(tensors).astype(np.float32, copy=False)

    if not logits_or_embeddings:
        raise ValueError("Received empty tensor list.")
    tensors = [torch.as_tensor(x) for x in logits_or_embeddings]
    if all(t.ndim <= 1 for t in tensors):
        return torch.stack([t.reshape(-1) for t in tensors], dim=0).cpu().numpy().astype(np.float32, copy=False)
    return prepare_embeddings(tensors).astype(np.float32, copy=False)


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix for normalization, got shape {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (matrix / norms).astype(np.float32, copy=False)


def normalize_mode_name(mode_name: str) -> str:
    return MODE_ALIAS_MAP.get(str(mode_name), str(mode_name))


def _extract_donor_payloads(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    donor_models = payload.get("donor_models")
    if isinstance(donor_models, dict):
        extracted: Dict[str, Any] = {}
        for key in ("aromatic", "aliphatic"):
            item = donor_models.get(key)
            if isinstance(item, dict):
                extracted[key] = item
        if extracted:
            return extracted
    label_type = str(payload.get("label_type") or "").lower()
    label = str(payload.get("label") or "").lower()
    if label_type == "donor" and label in {"aromatic", "aliphatic"}:
        return {label: payload}
    extracted = {}
    for key in ("aromatic", "aliphatic"):
        item = payload.get(key)
        if isinstance(item, dict) and str(item.get("label_type") or "").lower() == "donor":
            extracted[key] = item
    return extracted


def _load_pickle_payload(path: str) -> Any:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _bundle_rank(path: Path) -> tuple[int, int, str]:
    stem_lower = path.stem.lower()
    concat_score = 0 if "concat" in stem_lower else 1
    donor_score = 0 if "donor" in stem_lower else 1
    return (concat_score, donor_score, stem_lower)


def _auto_discover_donor_models(pickled_models_dir: str) -> Dict[str, str]:
    base = Path(pickled_models_dir)
    if not base.is_dir():
        return {}
    discovered: Dict[str, str] = {}
    for path in sorted(base.glob("*.pkl"), key=_bundle_rank):
        stem_lower = path.stem.lower()
        if "donor" in stem_lower:
            if "aromatic" in stem_lower and "aromatic" not in discovered:
                discovered["aromatic"] = str(path)
            if "aliphatic" in stem_lower and "aliphatic" not in discovered:
                discovered["aliphatic"] = str(path)
            if len(discovered) == 2:
                return discovered
        try:
            payload = _load_pickle_payload(str(path))
        except Exception:
            continue
        donor_payloads = _extract_donor_payloads(payload)
        for key in ("aromatic", "aliphatic"):
            if key in donor_payloads and key not in discovered:
                discovered[key] = str(path)
    return discovered


def _load_model_payloads(
    *,
    aromatic_model: str | None,
    aliphatic_model: str | None,
    pickled_models_dir: str,
) -> Dict[str, Any]:
    explicit = {
        "aromatic": aromatic_model,
        "aliphatic": aliphatic_model,
    }
    autodetected = _auto_discover_donor_models(pickled_models_dir)
    resolved_paths: Dict[str, str] = {}
    for key in ("aromatic", "aliphatic"):
        path = explicit.get(key) or autodetected.get(key)
        if path:
            resolved_paths[key] = path

    payloads: Dict[str, Any] = {}
    for key, path in resolved_paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        payload = _load_pickle_payload(path)
        donor_payloads = _extract_donor_payloads(payload)
        if key in donor_payloads:
            payloads[key] = donor_payloads[key]
        elif explicit.get(key):
            raise KeyError(f"Explicit model file for '{key}' did not contain a donor payload: {path}")
        elif isinstance(payload, dict):
            payloads[key] = payload

    if not payloads and Path(pickled_models_dir).is_dir():
        print(
            "[INFO] No donor model pickles found in "
            f"{pickled_models_dir}; skipping decision-boundary overlays."
        )
    return payloads


def _load_mode_donor_payloads(pickled_models_dir: str) -> Dict[str, Dict[str, Any]]:
    base = Path(pickled_models_dir)
    if not base.is_dir():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(base.glob("*.pkl"), key=_bundle_rank):
        try:
            payload = _load_pickle_payload(str(path))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        donor_payloads = _extract_donor_payloads(payload)
        if not donor_payloads:
            continue
        mode_name = str(
            payload.get("mode")
            or payload.get("mode_alias")
            or payload.get("feature_set")
            or path.stem
        )
        out[normalize_mode_name(mode_name)] = donor_payloads
    return out


def resolve_structure_embeddings(
    cache: Dict[str, Any],
    preferred_variant: str,
) -> tuple[Sequence[Any], str]:
    by_variant = (
        cache.get("structure_embeddings_by_variant")
        or cache.get("function_logits_by_variant")
        or {}
    )
    if not isinstance(by_variant, dict) or not by_variant:
        raise KeyError("Structure cache missing structure embeddings by variant.")

    aliases = (
        cache.get("structure_embedding_variant_aliases")
        or cache.get("function_logit_variant_aliases")
        or {}
    )
    candidate = aliases.get(preferred_variant, preferred_variant)
    if candidate in by_variant:
        return by_variant[candidate], candidate
    if preferred_variant in by_variant:
        return by_variant[preferred_variant], preferred_variant
    raise KeyError(
        f"Requested structure variant '{preferred_variant}' not found. "
        f"Available: {sorted(by_variant.keys())}"
    )


def _reorder_rows_to_fasta_ids(
    source_fasta_ids: Sequence[str],
    target_fasta_ids: Sequence[str],
    matrix: np.ndarray,
) -> np.ndarray:
    if len(source_fasta_ids) != matrix.shape[0]:
        raise ValueError("Source fasta_ids length does not match matrix rows.")
    index_map = {str(fid): idx for idx, fid in enumerate(source_fasta_ids)}
    missing = [fid for fid in target_fasta_ids if str(fid) not in index_map]
    if missing:
        raise ValueError(f"Missing {len(missing)} fasta IDs in source cache; first few: {missing[:5]}")
    row_idx = [index_map[str(fid)] for fid in target_fasta_ids]
    return matrix[np.asarray(row_idx, dtype=int)]


def hex_to_rgb(hex_color: str) -> np.ndarray:
    hex_color = hex_color.strip().lstrip("#")
    if len(hex_color) != 6:
        raise ValueError(f"Unexpected hex color: {hex_color}")
    return np.array([int(hex_color[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)


def is_greyscale(hex_color: str, tolerance: float = 10.0) -> bool:
    rgb = hex_to_rgb(hex_color)
    return float(rgb.max() - rgb.min()) <= tolerance


def collect_color_options(path: str, disallowed: set[str]) -> list[str]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    colors: list[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "hex" in obj and isinstance(obj["hex"], str):
                colors.append(obj["hex"])
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(payload)
    unique_colors = []
    for color in colors:
        color = color.lower()
        if color in disallowed or is_greyscale(color):
            continue
        if color not in unique_colors:
            unique_colors.append(color)
    return unique_colors


def pick_distinct_colors(candidates: Iterable[str], needed: int) -> list[str]:
    candidate_list = list(candidates)
    if not candidate_list or needed <= 0:
        return []
    rgb_values = {c: hex_to_rgb(c) for c in candidate_list}
    chosen: list[str] = []
    # Start with the color that is farthest from grey to anchor the palette
    grey = np.array([128.0, 128.0, 128.0])
    first = max(candidate_list, key=lambda c: np.linalg.norm(rgb_values[c] - grey))
    chosen.append(first)
    while len(chosen) < needed and len(chosen) < len(candidate_list):
        best_color = None
        best_distance = -1.0
        for color in candidate_list:
            if color in chosen:
                continue
            distances = [
                np.linalg.norm(rgb_values[color] - rgb_values[other]) for other in chosen
            ]
            min_dist = min(distances) if distances else 0.0
            if min_dist > best_distance:
                best_distance = min_dist
                best_color = color
        if best_color is None:
            break
        chosen.append(best_color)
    return chosen


def build_og_color_map(og_labels: Sequence[str], color_choices_path: str) -> Dict[str, str]:
    """Assign colors: NA=#969696, singleton=#bdbdbd, others from distinct palette informed by color_choices.json."""
    series = pd.Series(og_labels, dtype=str)
    counts = series.value_counts()
    disallowed = {"#bdbdbd", "#969696"}
    candidate_hex = collect_color_options(color_choices_path, disallowed=disallowed)
    needed = int(((counts > 1) & (counts.index != "NA")).sum())
    distinct_colors = pick_distinct_colors(candidate_hex, needed)
    fallback_palette = (
        list(plt.get_cmap("tab20").colors)
        + list(plt.get_cmap("tab20b").colors)
        + list(plt.get_cmap("tab20c").colors)
    )
    color_map: Dict[str, str] = {}
    palette_idx = 0
    for og, cnt in counts.items():
        if og == "NA":
            color_map[og] = "#969696"
        elif cnt == 1:
            color_map[og] = "#bdbdbd"
        else:
            if palette_idx < len(distinct_colors):
                color_map[og] = distinct_colors[palette_idx]
            else:
                color_map[og] = fallback_palette[palette_idx % len(fallback_palette)]
            palette_idx += 1
    return color_map


def parse_extra_values(values: Any, delimiter: str = "|") -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        parts = values.split(delimiter)
    elif isinstance(values, (list, tuple, set)):
        parts = list(values)
    else:
        parts = [values]
    normalized: list[str] = []
    for item in parts:
        text = str(item).strip()
        if not text or text.upper() == "NA":
            continue
        normalized.append(text)
    return normalized


def load_acceptor_superclass_colors(color_choices_path: str) -> Dict[str, str]:
    with open(color_choices_path, "r", encoding="utf-8") as handle:
        color_choices = json.load(handle)
    superclass_colors = color_choices.get("superclasses") or {}
    pathway_colors = color_choices.get("pathways") or {}
    color_map: Dict[str, str] = {}
    for name, entry in superclass_colors.items():
        if isinstance(entry, dict):
            color_map[str(name)] = str(entry.get("hex") or "#636363")
    for name, entry in pathway_colors.items():
        if isinstance(entry, dict):
            color_map[f"{name} (p)"] = str(entry.get("hex") or "#636363")
    color_map.setdefault("Unclassified", "#636363")
    return color_map


def build_enzyme_superclasses_from_database(database_json_path: str) -> tuple[Dict[str, set[str]], Counter]:
    with open(database_json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    compounds = data.get("compounds", {})
    reactions = data.get("reactions", {})
    enzyme_acceptors: Dict[str, list[str]] = {}
    for rxn in reactions.values():
        if not isinstance(rxn, dict):
            continue
        enzyme_id = str(rxn.get("enzyme_id") or "").strip()
        if not enzyme_id:
            continue
        acceptors = [str(x) for x in (rxn.get("acceptors") or []) if str(x).strip()]
        if acceptors:
            enzyme_acceptors.setdefault(enzyme_id, []).extend(acceptors)

    enzyme_superclasses: Dict[str, set[str]] = {}
    superclass_counts: Counter = Counter()
    for enzyme_id, acceptors in enzyme_acceptors.items():
        superclasses: set[str] = set()
        for acceptor in acceptors:
            info = compounds.get(acceptor) or {}
            npclassifier = info.get("npclassifier") or {}
            superclass_candidates = parse_extra_values(npclassifier.get("superclass_results"))
            pathway_candidates = parse_extra_values(npclassifier.get("pathway_results"))
            if superclass_candidates:
                superclasses.update(superclass_candidates)
            elif pathway_candidates:
                superclasses.update(f"{name} (p)" for name in pathway_candidates)
            else:
                superclasses.add("Unclassified")
        if superclasses:
            enzyme_superclasses[enzyme_id] = superclasses
            superclass_counts.update(superclasses)
    return enzyme_superclasses, superclass_counts


def choose_plot_superclass(
    superclasses: set[str],
    superclass_counts: Counter,
) -> str:
    return sorted(superclasses, key=lambda name: (-superclass_counts.get(name, 0), name))[0]


def build_superclass_plot_dataframe(
    df: pd.DataFrame,
    fasta_ids: Sequence[str],
    enzyme_superclasses: Dict[str, set[str]],
    superclass_counts: Counter,
) -> pd.DataFrame:
    rows: list[Dict[str, Any]] = []
    for idx, fasta_id in enumerate(fasta_ids):
        superclasses = enzyme_superclasses.get(str(fasta_id))
        if not superclasses:
            continue
        chosen = choose_plot_superclass(superclasses, superclass_counts)
        rows.append(
            {
                "pc1": float(df.iloc[idx]["pc1"]),
                "pc2": float(df.iloc[idx]["pc2"]),
                "fasta_id": str(fasta_id),
                "superclass": chosen,
                "is_multi_superclass": len(superclasses) > 1,
            }
        )
    return pd.DataFrame(rows)


def plot_esmc_acceptor_superclass_pdf(
    *,
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    fasta_ids: Sequence[str],
    color_choices_path: str,
    database_json_path: str,
    out_path: str,
) -> None:
    enzyme_superclasses, superclass_counts = build_enzyme_superclasses_from_database(database_json_path)
    plot_df = build_superclass_plot_dataframe(df, fasta_ids, enzyme_superclasses, superclass_counts)
    if plot_df.empty:
        raise ValueError("No ESMC sequences could be mapped to acceptor superclasses.")

    color_map = load_acceptor_superclass_colors(color_choices_path)
    xlim, ylim = compute_axis_limits(df)
    ordered_superclasses = [
        name
        for name, _ in sorted(
            plot_df["superclass"].value_counts().to_dict().items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]

    fig = plt.figure(figsize=(12, 22))
    ax = fig.add_axes([0.10, 0.62, 0.36, 0.36])
    for superclass in ordered_superclasses:
        sub = plot_df[plot_df["superclass"] == superclass]
        single = sub[~sub["is_multi_superclass"]]
        multi = sub[sub["is_multi_superclass"]]
        color = color_map.get(superclass, "#636363")
        if not single.empty:
            ax.scatter(
                single["pc1"],
                single["pc2"],
                c=color,
                alpha=0.5,
                edgecolors="none",
                linewidths=0.0,
            )
        if not multi.empty:
            ax.scatter(
                multi["pc1"],
                multi["pc2"],
                c=color,
                alpha=0.5,
                edgecolors="black",
                linewidths=0.5,
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title("ESMC:SeqEmbed | Acceptor Superclass")
    ax.set_xlabel(f"PC1 ({100 * explained_variance[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100 * explained_variance[1]:.1f}% var)")
    ax.set_box_aspect(1)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color_map.get(superclass, "#636363"),
            markeredgecolor="black" if bool(plot_df.loc[plot_df["superclass"] == superclass, "is_multi_superclass"].any()) else "none",
            markeredgewidth=0.5,
            markersize=7,
            linestyle="None",
            label=superclass,
        )
        for superclass in ordered_superclasses
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.8,
            markersize=7,
            linestyle="None",
            label="Multiple utilized superclasses",
        )
    )
    ax.legend(
        handles=legend_handles,
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        fontsize="small",
        frameon=False,
    )
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved ESMC acceptor-superclass PCA PDF to {out_path}")


def load_unchar_feature_cache(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Uncharacterized feature cache not found: {path}")
    cache = torch.load(path, map_location="cpu")
    required = {
        "fasta_ids",
        "structure_embedding_vectors_by_variant",
        "structure_embedding_fasta_ids_by_variant",
    }
    missing = required - set(cache.keys())
    if missing:
        raise KeyError(f"Uncharacterized feature cache missing keys: {sorted(missing)}")
    return cache


def resolve_unchar_structure_embeddings(
    cache: Dict[str, Any],
    preferred_variant: str = "esmc_seq_embed",
) -> tuple[Sequence[Any], Sequence[str], str]:
    by_variant = cache.get("structure_embedding_vectors_by_variant") or {}
    fasta_ids_by_variant = cache.get("structure_embedding_fasta_ids_by_variant") or {}
    if preferred_variant in by_variant:
        values = by_variant[preferred_variant]
        fasta_ids = fasta_ids_by_variant.get(preferred_variant) or cache.get("fasta_ids") or []
        return values, fasta_ids, preferred_variant
    available = sorted(by_variant.keys())
    raise KeyError(
        f"Requested uncharacterized structure variant '{preferred_variant}' not found. Available: {available}"
    )


def load_og_to_clade_labels(path: str) -> Dict[str, str]:
    og_to_clade: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            og = str(row[0]).strip()
            clade = str(row[2]).strip()
            if og and clade:
                og_to_clade[og] = clade
    return og_to_clade


def build_unchar_seq_to_og_clade(
    *,
    orthology_db_path: str,
    og_clade_labels_tsv: str,
    allowed_ids: set[str] | None = None,
) -> Dict[str, Dict[str, str]]:
    with open(orthology_db_path, "r", encoding="utf-8") as handle:
        og_db = json.load(handle)
    orthogroups = og_db.get("orthogroups") or {}
    og_to_clade = load_og_to_clade_labels(og_clade_labels_tsv)
    seq_to_info: Dict[str, Dict[str, str]] = {}
    for og, clade in og_to_clade.items():
        entry = orthogroups.get(og) or {}
        for seq_id in entry.get("unchar_enz") or []:
            seq_id = str(seq_id)
            if allowed_ids is not None and seq_id not in allowed_ids:
                continue
            seq_to_info[seq_id] = {"og": og, "clade": clade}
    return seq_to_info


def build_unchar_clade_dataframe(
    *,
    df: pd.DataFrame,
    fasta_ids: Sequence[str],
    seq_to_clade_info: Dict[str, Dict[str, str]],
) -> pd.DataFrame:
    rows: list[Dict[str, Any]] = []
    for idx, fasta_id in enumerate(fasta_ids):
        info = seq_to_clade_info.get(str(fasta_id))
        if not info:
            continue
        rows.append(
            {
                "pc1": float(df.iloc[idx]["pc1"]),
                "pc2": float(df.iloc[idx]["pc2"]),
                "fasta_id": str(fasta_id),
                "og": str(info["og"]),
                "clade": str(info["clade"]),
            }
        )
    return pd.DataFrame(rows)


def build_characterized_clade_order_and_colors(
    *,
    og_labels: Sequence[str],
    categories: Sequence[Any],
    og_clade_labels_tsv: str,
) -> tuple[list[str], Dict[str, str], Dict[str, Dict[str, float]]]:
    og_to_clade = load_og_to_clade_labels(og_clade_labels_tsv)
    clades = sorted(set(og_to_clade.values()))
    stats: Dict[str, Dict[str, float]] = {
        clade: {"aromatic": 0.0, "aliphatic": 0.0, "total": 0.0, "aromatic_fraction": float("nan")}
        for clade in clades
    }
    for og, category in zip(og_labels, categories):
        clade = og_to_clade.get(str(og))
        if clade is None:
            continue
        if category == "aromatic":
            stats[clade]["aromatic"] += 1.0
            stats[clade]["total"] += 1.0
        elif category == "aliphatic":
            stats[clade]["aliphatic"] += 1.0
            stats[clade]["total"] += 1.0
    for clade, clade_stats in stats.items():
        total = clade_stats["total"]
        clade_stats["aromatic_fraction"] = (
            clade_stats["aromatic"] / total if total > 0 else float("-inf")
        )
    ordered_clades = sorted(
        clades,
        key=lambda clade: (
            -stats[clade]["aromatic_fraction"],
            -stats[clade]["total"],
            clade,
        ),
    )
    clade_color_map = {
        clade: CLADE_PALETTE_DARK_TO_LIGHT[idx]
        for idx, clade in enumerate(ordered_clades[: len(CLADE_PALETTE_DARK_TO_LIGHT)])
    }
    return ordered_clades, clade_color_map, stats


def plot_unchar_esmc_clade_pdf(
    *,
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    fasta_ids: Sequence[str],
    seq_to_clade_info: Dict[str, Dict[str, str]],
    clade_order: Sequence[str],
    clade_color_map: Dict[str, str],
    boundaries: Dict[str, Dict[str, Any]] | None,
    out_path: str,
) -> None:
    plot_df = build_unchar_clade_dataframe(
        df=df,
        fasta_ids=fasta_ids,
        seq_to_clade_info=seq_to_clade_info,
    )
    if plot_df.empty:
        raise ValueError("No uncharacterized ESMC sequences matched OGs with clade labels.")

    xlim, ylim = compute_axis_limits(df)
    fig = plt.figure(figsize=(15, 24))
    ax = fig.add_axes([0.08, 0.53, 0.50, 0.50])
    for clade in clade_order:
        sub = plot_df[plot_df["clade"] == clade]
        if sub.empty:
            continue
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            c=clade_color_map[clade],
            alpha=0.3,
            edgecolors="none",
            linewidths=0.0,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    def _boundary_anchor_and_normal(line: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        w2d = np.asarray(line.get("w2d"), dtype=float).reshape(-1)
        b_adj = float(line.get("b_adj"))
        if w2d.shape[0] != 2 or not np.all(np.isfinite(w2d)):
            return None
        norm = np.linalg.norm(w2d)
        if np.isclose(norm, 0.0):
            return None
        normal = w2d / norm
        x_min, x_max = xlim
        y_min, y_max = ylim
        x_span = x_max - x_min
        y_span = y_max - y_min
        y_target = y_min + 0.18 * y_span

        if not np.isclose(w2d[0], 0.0):
            x_on_line = (-b_adj - w2d[1] * y_target) / w2d[0]
            if x_min <= x_on_line <= x_max:
                return np.array([x_on_line, y_target], dtype=float), normal

        x_target = x_min + 0.18 * x_span
        if not np.isclose(w2d[1], 0.0):
            y_on_line = (-b_adj - w2d[0] * x_target) / w2d[1]
            y_on_line = float(np.clip(y_on_line, y_min + 0.08 * y_span, y_max - 0.08 * y_span))
            return np.array([x_target, y_on_line], dtype=float), normal
        return None

    def _draw_boundary(line: Dict[str, Any], color: str, label_base: str) -> None:
        xs = np.asarray(line["xs"], dtype=float)
        ys = np.asarray(line["ys"], dtype=float)
        finite = np.isfinite(xs) & np.isfinite(ys)
        if int(np.sum(finite)) < 2:
            return
        p0 = (float(xs[finite][0]), float(ys[finite][0]))
        p1 = (float(xs[finite][-1]), float(ys[finite][-1]))
        ax.axline(
            p0,
            p1,
            linestyle="--",
            color=color,
            linewidth=1.6,
            zorder=4,
        )
        anchor_payload = _boundary_anchor_and_normal(line)
        if anchor_payload is None:
            return
        anchor, normal = anchor_payload
        x_span = xlim[1] - xlim[0]
        y_span = ylim[1] - ylim[0]
        offset = 0.035 * min(x_span, y_span)
        pos_pt = anchor + offset * normal
        neg_pt = anchor - offset * normal
        text_kwargs = dict(
            fontsize=9,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=6,
        )
        ax.text(pos_pt[0], pos_pt[1], f"+ {label_base}", **text_kwargs)
        ax.text(neg_pt[0], neg_pt[1], f"- {label_base}", **text_kwargs)

    aromatic = (boundaries or {}).get("aromatic")
    if aromatic:
        _draw_boundary(aromatic, "#bdbdbd", "aromatic")

    aliphatic = (boundaries or {}).get("aliphatic")
    if aliphatic:
        _draw_boundary(aliphatic, "black", "aliphatic")

    ax.set_title("ESMC:SeqEmbed | Uncharacterized BAHD by Clade")
    ax.set_xlabel(f"PC1 ({100 * explained_variance[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100 * explained_variance[1]:.1f}% var)")
    ax.set_box_aspect(1)

    clade_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=clade_color_map[clade],
            markeredgecolor="none",
            markersize=7,
            linestyle="None",
            label=clade.replace("_", " "),
        )
        for clade in clade_order
        if clade in set(plot_df["clade"])
    ]
    boundary_handles: list[Line2D] = []
    if aromatic:
        boundary_handles.append(
            Line2D([0], [0], color="#bdbdbd", linestyle="--", linewidth=1.6, label="Aromatic boundary")
        )
    if aliphatic:
        boundary_handles.append(
            Line2D([0], [0], color="black", linestyle="--", linewidth=1.6, label="Aliphatic boundary")
        )
    legend_clades = ax.legend(
        handles=clade_handles,
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        fontsize="small",
        frameon=False,
    )
    ax.add_artist(legend_clades)
    if boundary_handles:
        ax.legend(
            handles=boundary_handles,
            bbox_to_anchor=(1.05, 0.64),
            loc="upper left",
            fontsize="small",
            frameon=False,
        )
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved uncharacterized ESMC clade PCA PDF to {out_path}")


def plot_unchar_esmc_clade_grid_pdf(
    *,
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    fasta_ids: Sequence[str],
    seq_to_clade_info: Dict[str, Dict[str, str]],
    clade_order: Sequence[str],
    clade_color_map: Dict[str, str],
    boundaries: Dict[str, Dict[str, Any]] | None,
    out_path: str,
) -> None:
    plot_df = build_unchar_clade_dataframe(
        df=df,
        fasta_ids=fasta_ids,
        seq_to_clade_info=seq_to_clade_info,
    )
    if plot_df.empty:
        raise ValueError("No uncharacterized ESMC sequences matched OGs with clade labels.")

    xlim, ylim = compute_axis_limits(df)
    xlabel = f"PC1 ({100 * explained_variance[0]:.1f}% var)"
    ylabel = f"PC2 ({100 * explained_variance[1]:.1f}% var)"
    present_clades = [clade for clade in clade_order if clade in set(plot_df["clade"])]

    def _boundary_anchor_and_normal(line: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        w2d = np.asarray(line.get("w2d"), dtype=float).reshape(-1)
        b_adj = float(line.get("b_adj"))
        if w2d.shape[0] != 2 or not np.all(np.isfinite(w2d)):
            return None
        norm = np.linalg.norm(w2d)
        if np.isclose(norm, 0.0):
            return None
        normal = w2d / norm
        x_min, x_max = xlim
        y_min, y_max = ylim
        x_span = x_max - x_min
        y_span = y_max - y_min
        y_target = y_min + 0.17 * y_span

        if not np.isclose(w2d[0], 0.0):
            x_on_line = (-b_adj - w2d[1] * y_target) / w2d[0]
            if x_min <= x_on_line <= x_max:
                return np.array([x_on_line, y_target], dtype=float), normal

        x_target = x_min + 0.17 * x_span
        if not np.isclose(w2d[1], 0.0):
            y_on_line = (-b_adj - w2d[0] * x_target) / w2d[1]
            y_on_line = float(np.clip(y_on_line, y_min + 0.08 * y_span, y_max - 0.08 * y_span))
            return np.array([x_target, y_on_line], dtype=float), normal
        return None

    def _draw_boundary(ax: Any, line: Dict[str, Any], color: str, label_base: str) -> None:
        xs = np.asarray(line["xs"], dtype=float)
        ys = np.asarray(line["ys"], dtype=float)
        finite = np.isfinite(xs) & np.isfinite(ys)
        if int(np.sum(finite)) < 2:
            return
        p0 = (float(xs[finite][0]), float(ys[finite][0]))
        p1 = (float(xs[finite][-1]), float(ys[finite][-1]))
        ax.axline(
            p0,
            p1,
            linestyle="--",
            color=color,
            linewidth=1.2,
            zorder=4,
        )
        anchor_payload = _boundary_anchor_and_normal(line)
        if anchor_payload is None:
            return
        anchor, normal = anchor_payload
        x_span = xlim[1] - xlim[0]
        y_span = ylim[1] - ylim[0]
        offset = 0.028 * min(x_span, y_span)
        pos_pt = anchor + offset * normal
        neg_pt = anchor - offset * normal
        text_kwargs = dict(
            fontsize=7,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=6,
        )
        ax.text(pos_pt[0], pos_pt[1], f"+ {label_base}", **text_kwargs)
        ax.text(neg_pt[0], neg_pt[1], f"- {label_base}", **text_kwargs)

    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(11, 14), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    aromatic = (boundaries or {}).get("aromatic")
    aliphatic = (boundaries or {}).get("aliphatic")

    for ax, clade in zip(axes_flat, present_clades):
        sub = plot_df[plot_df["clade"] == clade]
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            c=clade_color_map[clade],
            alpha=0.3,
            edgecolors="none",
            linewidths=0.0,
        )
        if aromatic:
            _draw_boundary(ax, aromatic, "#bdbdbd", "aromatic")
        if aliphatic:
            _draw_boundary(ax, aliphatic, "black", "aliphatic")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_box_aspect(1)
        ax.set_title(f"{clade.replace('_', ' ')} (n={len(sub)})", fontsize=11)

    for ax in axes_flat[len(present_clades):]:
        ax.axis("off")

    for idx, ax in enumerate(axes_flat):
        if not ax.axison:
            continue
        row = idx // 2
        col = idx % 2
        if row == 2:
            ax.set_xlabel(xlabel)
        if col == 0:
            ax.set_ylabel(ylabel)

    fig.suptitle("ESMC:SeqEmbed | Uncharacterized BAHD by Clade", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved uncharacterized ESMC clade grid PCA PDF to {out_path}")


def compute_decision_line(
    model: Any, pca: PCA, X_pca: np.ndarray, color: str, label: str
) -> Dict[str, Any]:
    """Project a linear decision boundary into PC1/PC2 space."""
    w = model.coef_.flatten()
    if w.shape[0] != pca.components_.shape[1]:
        raise ValueError(
            f"Model coefficients ({w.shape[0]}) do not match PCA input dimension ({pca.components_.shape[1]})."
        )
    b = float(model.intercept_[0])
    pca_mean = getattr(pca, "mean_", np.zeros_like(w))
    b_adj = b - np.dot(w, pca_mean)
    w2d = pca.components_[:2].dot(w)
    x_min, x_max = X_pca[:, 0].min(), X_pca[:, 0].max()
    xs = np.linspace(x_min, x_max, 200)
    denom = w2d[1]
    if np.isclose(denom, 0.0):
        ys = np.full_like(xs, np.nan)
    else:
        ys = (-b_adj - w2d[0] * xs) / denom
    return {
        "xs": xs,
        "ys": ys,
        "color": color,
        "label": label,
        "w2d": w2d.astype(np.float64, copy=False),
        "b_adj": float(b_adj),
    }


def _rescale_linear_model_for_plot_space(
    *,
    payload: Dict[str, Any],
    plot_scaler: StandardScaler,
) -> Any:
    train_scaler = payload.get("scaler")
    model = payload.get("model")
    if model is None or train_scaler is None:
        raise ValueError("Donor payload is missing model or scaler.")
    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        raise ValueError("Donor payload model is missing linear coefficients.")
    train_mean = np.asarray(getattr(train_scaler, "mean_", None), dtype=np.float64)
    train_scale = np.asarray(getattr(train_scaler, "scale_", None), dtype=np.float64)
    plot_mean = np.asarray(getattr(plot_scaler, "mean_", None), dtype=np.float64)
    plot_scale = np.asarray(getattr(plot_scaler, "scale_", None), dtype=np.float64)
    if train_mean.ndim != 1 or train_scale.ndim != 1 or plot_mean.ndim != 1 or plot_scale.ndim != 1:
        raise ValueError("Scaler statistics are missing from donor payload or PCA plot scaler.")
    w_train = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
    b_train = float(np.asarray(model.intercept_, dtype=np.float64).reshape(-1)[0])
    if not (
        w_train.shape[0] == train_mean.shape[0] == train_scale.shape[0] == plot_mean.shape[0] == plot_scale.shape[0]
    ):
        raise ValueError("Model/scaler dimensions do not match PCA feature space.")
    safe_train_scale = np.where(np.isclose(train_scale, 0.0), 1.0, train_scale)
    safe_plot_scale = np.where(np.isclose(plot_scale, 0.0), 1.0, plot_scale)
    w_plot = w_train * (safe_plot_scale / safe_train_scale)
    b_plot = b_train + float(np.sum(w_train * ((plot_mean - train_mean) / safe_train_scale)))
    return SimpleNamespace(coef_=w_plot.reshape(1, -1), intercept_=np.array([b_plot], dtype=np.float64))


def build_donor_boundaries_for_mode(
    *,
    mode_key: str,
    pca: PCA,
    X_pca: np.ndarray,
    plot_scaler: StandardScaler,
    mode_donor_payloads: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    donor_payloads = (
        mode_donor_payloads.get(normalize_mode_name(mode_key))
        or mode_donor_payloads.get(mode_key)
        or {}
    )
    boundaries: Dict[str, Dict[str, Any]] = {}
    for donor_name in ("aromatic", "aliphatic"):
        payload = donor_payloads.get(donor_name)
        if not isinstance(payload, dict):
            continue
        plot_model = _rescale_linear_model_for_plot_space(payload=payload, plot_scaler=plot_scaler)
        boundaries[donor_name] = compute_decision_line(
            plot_model,
            pca,
            X_pca,
            color=DONOR_COLOR_MAP[donor_name],
            label=donor_name,
        )
    return boundaries


def compute_axis_limits(df: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    pc1_min, pc1_max = df["pc1"].min(), df["pc1"].max()
    pc2_min, pc2_max = df["pc2"].min(), df["pc2"].max()
    pad1 = (pc1_max - pc1_min) * 0.05
    pad2 = (pc2_max - pc2_min) * 0.05
    return (pc1_min - pad1, pc1_max + pad1), (pc2_min - pad2, pc2_max + pad2)


def get_donor_targets(label_matrix: Any, label_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(label_matrix)
    donors = ["donor_aromatic", "donor_aliphatic"]
    indices = []
    for donor in donors:
        try:
            indices.append(label_names.index(donor))
        except ValueError as exc:
            raise ValueError(f"Required label '{donor}' missing from cache.") from exc
    ar_idx, al_idx = indices
    return matrix[:, ar_idx].astype(int), matrix[:, al_idx].astype(int)


def describe_categories(aromatic: np.ndarray, aliphatic: np.ndarray) -> np.ndarray:
    categories = np.empty(len(aromatic), dtype=object)
    for i, (a, b) in enumerate(zip(aromatic, aliphatic)):
        if a == 1 and b == 1:
            categories[i] = "both"
        elif a == 1:
            categories[i] = "aromatic"
        elif b == 1:
            categories[i] = "aliphatic"
        else:
            categories[i] = "none"
    return categories


def plot_donor_type(
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    results_dir: str,
    boundaries: Dict[str, Dict[str, float]] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    df_dt = df[df["category"] != "none"]
    color_map = DONOR_COLOR_MAP
    fig, ax = plt.subplots(figsize=PCA_FIGSIZE)
    for label, color in color_map.items():
        mask = df_dt["category"] == label
        ax.scatter(
            df_dt.loc[mask, "pc1"],
            df_dt.loc[mask, "pc2"],
            label=label,
            c=color,
            alpha=PCA_ALPHA,
            edgecolor=PCA_EDGECOLOR,
            linewidths=PCA_LINEWIDTHS,
            )
    ymin, ymax = df_dt["pc2"].min(), df_dt["pc2"].max()
    pad = (ymax - ymin) * 0.05
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(ymin - pad, ymax + pad)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_title("Donor Type PCA of BAHD Function Embeddings")
    xlabel = f"PC1 ({100 * explained_variance[0]:.1f}% var)"
    ylabel = f"PC2 ({100 * explained_variance[1]:.1f}% var)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if boundaries:
        for key, line in boundaries.items():
            ax.plot(
                line["xs"],
                line["ys"],
                linestyle="--",
                color=line["color"],
                linewidth=1,
                label=key,
            )
    ax.set_box_aspect(1)
    ax.legend(**PCA_LEGEND_KWARGS)
    fig.tight_layout()
    out_path = os.path.join(results_dir, "pca_donor_type.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[INFO] Saved PCA donor-type scatter to {out_path}")


def plot_og(
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    results_dir: str,
    og_to_color: Dict[str, Any],
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    unique_ogs = sorted(set(df["og"]))
    fig, ax = plt.subplots(figsize=PCA_FIGSIZE)
    for og in unique_ogs:
        mask = df["og"] == og
        ax.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            c=[og_to_color.get(og, "#969696")],
            alpha=PCA_ALPHA,
            edgecolor=PCA_EDGECOLOR,
            linewidths=PCA_LINEWIDTHS,
        )
    ax.set_title("Donor Type PCA of BAHD Function Embeddings (color by OG)")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    xlabel = f"PC1 ({100 * explained_variance[0]:.1f}% var)"
    ylabel = f"PC2 ({100 * explained_variance[1]:.1f}% var)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_box_aspect(1)
    fig.tight_layout()
    out_path = os.path.join(results_dir, "pca_og.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[INFO] Saved PCA OG scatter to {out_path}")


def plot_donor_type_og(
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    results_dir: str,
    og_to_color: Dict[str, Any],
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    df_dt = df[df["category"] != "none"]
    unique_ogs = sorted(set(df_dt["og"]))
    shape_map = {"aromatic": "o", "aliphatic": "^", "both": "s"}
    color_map = DONOR_COLOR_MAP
    fig, ax = plt.subplots(figsize=PCA_FIGSIZE)
    for label, marker in shape_map.items():
        sub_cat = df_dt[df_dt["category"] == label]
        for og in unique_ogs:
            sub = sub_cat[sub_cat["og"] == og]
            if sub.empty:
                continue
            ax.scatter(
                sub["pc1"],
                sub["pc2"],
                marker=marker,
                c=[og_to_color[og]],
                alpha=PCA_ALPHA,
                edgecolor=PCA_EDGECOLOR,
                linewidths=PCA_LINEWIDTHS,
            )
    handles = [
        Line2D(
            [0],
            [0],
            marker=shape_map[label],
            color="w",
            label=label,
            markerfacecolor=color_map[label],
            markersize=8,
        )
        for label in shape_map
    ]
    ax.legend(handles=handles, **PCA_LEGEND_KWARGS)
    ax.set_title("Donor Type PCA of BAHD Function Embeddings (color by OG)")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    xlabel = f"PC1 ({100 * explained_variance[0]:.1f}% var)"
    ylabel = f"PC2 ({100 * explained_variance[1]:.1f}% var)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_box_aspect(1)
    fig.tight_layout()
    out_path = os.path.join(results_dir, "pca_donor_type_og.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[INFO] Saved PCA donor-type/OG scatter to {out_path}")


def plot_combined(
    df: pd.DataFrame,
    explained_variance: Sequence[float],
    results_dir: str,
    boundaries: Dict[str, Dict[str, float]] | None = None,
    og_to_color: Dict[str, Any] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    unique_ogs = sorted(set(df["og"]))
    df_dt = df[df["category"] != "none"]

    pc1_min, pc1_max = df["pc1"].min(), df["pc1"].max()
    pc2_min, pc2_max = df["pc2"].min(), df["pc2"].max()
    pad1 = (pc1_max - pc1_min) * 0.05
    pad2 = (pc2_max - pc2_min) * 0.05
    ylim_default = (pc2_min - pad2, pc2_max + pad2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    for og in unique_ogs:
        mask = df["og"] == og
        axes[0].scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            c=[og_to_color.get(og, "#969696")] if og_to_color else ["#969696"],
            alpha=PCA_ALPHA,
            edgecolor=PCA_EDGECOLOR,
            linewidths=PCA_LINEWIDTHS,
        )
    color_map = DONOR_COLOR_MAP
    for label, color in color_map.items():
        mask = df_dt["category"] == label
        axes[1].scatter(
            df_dt.loc[mask, "pc1"],
            df_dt.loc[mask, "pc2"],
            c=color,
            alpha=PCA_ALPHA,
            edgecolor=PCA_EDGECOLOR,
            linewidths=PCA_LINEWIDTHS,
        )
    if boundaries:
        for key, line in boundaries.items():
            axes[1].plot(
                line["xs"],
                line["ys"],
                linestyle="--",
                color=line["color"],
                linewidth=1,
                label=key,
            )
    use_xlim = xlim if xlim else (pc1_min - pad1, pc1_max + pad1)
    use_ylim = ylim if ylim else ylim_default
    for ax in axes:
        ax.set_xlim(*use_xlim)
        ax.set_ylim(use_ylim)
    xlabel = f"PC1 ({100 * explained_variance[0]:.1f}% var)"
    ylabel = f"PC2 ({100 * explained_variance[1]:.1f}% var)"
    axes[0].set_title("PCA colored by OG")
    axes[1].set_title("PCA colored by Donor Type")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_box_aspect(1)
    if boundaries:
        axes[1].legend(**PCA_LEGEND_KWARGS)
    fig.tight_layout()
    out_path = os.path.join(results_dir, "pca_combined.svg")
    fig.savefig(out_path, format="svg", dpi=120)
    plt.close(fig)
    print(f"[INFO] Saved combined PCA figure to {out_path}")


def plot_multimode_combined_pdf(
    *,
    mode_frames: Dict[str, Dict[str, Any]],
    og_to_color: Dict[str, Any],
    out_path: str,
    mode_boundaries: Dict[str, Dict[str, Dict[str, Any]]] | None = None,
) -> None:
    mode_order = [
        ("esmc_seq_embed", MODE_LABEL_MAP["esmc_seq_embed"]),
        ("esm3_struc_embed", MODE_LABEL_MAP["esm3_struc_embed"]),
        ("func_logit", MODE_LABEL_MAP["esm3_func_logit"]),
        ("concat", MODE_LABEL_MAP["esm3_concat"]),
    ]
    fig, axes = plt.subplots(
        nrows=len(mode_order),
        ncols=2,
        figsize=(12, 22),
        squeeze=False,
    )
    donor_color_map = DONOR_COLOR_MAP

    for r, (mode_key, mode_label) in enumerate(mode_order):
        if mode_key not in mode_frames:
            raise KeyError(f"Missing mode frame for '{mode_key}'.")
        payload = mode_frames[mode_key]
        df = payload["df"]
        explained = payload["explained"]
        xlim, ylim = compute_axis_limits(df)
        ax_og = axes[r][0]
        ax_dt = axes[r][1]

        for og in sorted(set(df["og"])):
            mask = df["og"] == og
            ax_og.scatter(
                df.loc[mask, "pc1"],
                df.loc[mask, "pc2"],
                c=[og_to_color.get(og, "#969696")],
                alpha=PCA_ALPHA,
                edgecolor=PCA_EDGECOLOR,
                linewidths=PCA_LINEWIDTHS,
            )

        df_dt = df[df["category"] != "none"]
        for label, color in donor_color_map.items():
            mask = df_dt["category"] == label
            ax_dt.scatter(
                df_dt.loc[mask, "pc1"],
                df_dt.loc[mask, "pc2"],
                c=color,
                alpha=PCA_ALPHA,
                edgecolor=PCA_EDGECOLOR,
                linewidths=PCA_LINEWIDTHS,
            )
        boundaries = (mode_boundaries or {}).get(mode_key) or {}
        for line in boundaries.values():
            ax_dt.plot(
                line["xs"],
                line["ys"],
                linestyle="--",
                color=line["color"],
                linewidth=1,
            )

        for ax in (ax_og, ax_dt):
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_box_aspect(1)
            ax.set_xlabel(f"PC1 ({100 * explained[0]:.1f}% var)")
            ax.set_ylabel(f"PC2 ({100 * explained[1]:.1f}% var)")

        ax_og.set_title(f"{mode_label} | OG")
        ax_dt.set_title(f"{mode_label} | Donor Type")

    donor_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="black",
            markersize=8,
            label=label,
        )
        for label, color in donor_color_map.items()
    ]
    og_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#969696",
            markeredgecolor="black",
            markersize=8,
            label="OG = NA",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#bdbdbd",
            markeredgecolor="black",
            markersize=8,
            label="Singleton OG",
        ),
    ]
    fig.legend(handles=donor_handles, title="Donor Type", loc="upper center", ncol=3, bbox_to_anchor=(0.38, 1.01))
    fig.legend(handles=og_handles, title="OG Rules", loc="upper center", ncol=2, bbox_to_anchor=(0.77, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved combined multimode PCA PDF to {out_path}")


def fisher_discriminant_ratio_one_vs_rest(
    X: np.ndarray,
    labels: np.ndarray,
    target_label: str,
    eps: float = 1e-12,
) -> float | None:
    pos = labels == target_label
    neg = ~pos
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos < 2 or n_neg < 2:
        return None
    X_pos = X[pos]
    X_neg = X[neg]
    mu_pos = X_pos.mean(axis=0)
    mu_neg = X_neg.mean(axis=0)
    between = float(np.sum((mu_pos - mu_neg) ** 2))
    var_pos = float(np.sum(np.var(X_pos, axis=0, ddof=1)))
    var_neg = float(np.sum(np.var(X_neg, axis=0, ddof=1)))
    within = max(var_pos + var_neg, eps)
    return between / within


def mean_unweighted_fdr(
    X: np.ndarray,
    labels: Sequence[Any],
) -> Dict[str, Any]:
    y = np.asarray([str(v) for v in labels], dtype=object)
    ratios: Dict[str, float] = {}
    for lbl in sorted(set(y.tolist())):
        score = fisher_discriminant_ratio_one_vs_rest(X, y, lbl)
        if score is not None and np.isfinite(score):
            ratios[lbl] = float(score)
    mean_val = float(np.mean(list(ratios.values()))) if ratios else float("nan")
    return {
        "mean_unweighted_fdr": mean_val,
        "n_labels_used": int(len(ratios)),
        "per_label_fdr": ratios,
    }


def plot_fdr_architecture_scatter(
    *,
    rows: Sequence[Dict[str, Any]],
    out_path: str,
) -> None:
    mode_order = [
        ("esmc_seq_embed", MODE_LABEL_MAP["esmc_seq_embed"]),
        ("esm3_struc_embed", MODE_LABEL_MAP["esm3_struc_embed"]),
        ("esm3_func_logit", MODE_LABEL_MAP["esm3_func_logit"]),
        ("esm3_concat", MODE_LABEL_MAP["esm3_concat"]),
    ]
    norm_markers = {"raw": "o", "normalized": "s"}

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    xs: list[float] = []
    ys: list[float] = []
    for mode_key, _ in mode_order:
        for norm_name in ("raw", "normalized"):
            row = next(
                (
                    r
                    for r in rows
                    if normalize_mode_name(r.get("mode_key")) == mode_key and r.get("normalization") == norm_name
                ),
                None,
            )
            if row is None:
                continue
            x_val = float(row["donor_mean_fdr"])
            y_val = float(row["og_mean_fdr"])
            xs.append(x_val)
            ys.append(y_val)
            ax.scatter(
                x_val,
                y_val,
                s=150,
                marker=norm_markers[norm_name],
                c=MODE_COLOR_MAP[mode_key],
                edgecolor="k",
                linewidths=0.6,
                alpha=0.9,
            )

    ax.set_xlabel("Mean Unweighted FDR (Donor Type, one-vs-rest; full PC space)")
    ax.set_ylabel("Mean Unweighted FDR (OG, one-vs-rest; full PC space)")
    ax.set_title("Architecture Separation: Donor Type vs OG")
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.set_xlim(0.14, 0.61)
    ax.set_xticks(np.round(np.arange(0.15, 0.601, 0.05), 2))
    if xs and ys:
        y_min, y_max = min(ys), max(ys)
        y_span = y_max - y_min
        if y_span <= 0:
            y_span = 1.0
        y_pad = y_span * 0.10
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        y_start = np.floor((y_min - y_pad) / 0.05) * 0.05
        y_stop = np.ceil((y_max + y_pad) / 0.05) * 0.05
        ax.set_yticks(np.round(np.arange(y_start, y_stop + 0.001, 0.05), 2))
    architecture_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=MODE_COLOR_MAP[mode_key],
            markeredgecolor="black",
            markersize=9,
            linestyle="None",
            label=mode_label,
        )
        for mode_key, mode_label in mode_order
    ]
    normalization_handles = [
        Line2D(
            [0],
            [0],
            marker=norm_markers[norm_name],
            color="black",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=9,
            linestyle="None",
            label="Raw" if norm_name == "raw" else "Normalized",
        )
        for norm_name in ("raw", "normalized")
    ]
    legend_arch = ax.legend(
        handles=architecture_handles,
        title="Architecture",
        loc="upper left",
        frameon=False,
    )
    ax.add_artist(legend_arch)
    ax.legend(
        handles=normalization_handles,
        title="Scaling",
        loc="lower right",
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved FDR architecture scatter PDF to {out_path}")


def plot_fdr_architecture_scatter_compact(
    *,
    rows: Sequence[Dict[str, Any]],
    out_path: str,
) -> None:
    mode_order = [
        ("esmc_seq_embed", MODE_LABEL_MAP["esmc_seq_embed"]),
        ("esm3_struc_embed", MODE_LABEL_MAP["esm3_struc_embed"]),
        ("esm3_func_logit", MODE_LABEL_MAP["esm3_func_logit"]),
        ("esm3_concat", MODE_LABEL_MAP["esm3_concat"]),
    ]
    norm_markers = {"raw": "o", "normalized": "s"}

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    for mode_key, _ in mode_order:
        for norm_name in ("raw", "normalized"):
            row = next(
                (
                    r
                    for r in rows
                    if normalize_mode_name(r.get("mode_key")) == mode_key and r.get("normalization") == norm_name
                ),
                None,
            )
            if row is None:
                continue
            ax.scatter(
                float(row["donor_mean_fdr"]),
                float(row["og_mean_fdr"]),
                s=100,
                marker=norm_markers[norm_name],
                c=MODE_COLOR_MAP[mode_key],
                edgecolor="k",
                linewidths=0.6,
                alpha=0.9,
            )

    ax.set_xlim(0.1, 0.7)
    ax.set_ylim(0.4, 0.8)
    ax.set_xticks(np.round(np.arange(0.1, 0.701, 0.1), 2))
    ax.set_yticks(np.round(np.arange(0.4, 0.801, 0.1), 2))
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.tick_params(axis="both", labelsize=7, length=2.5, width=0.6, pad=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.17, top=0.98)
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved compact FDR architecture scatter PDF to {out_path}")


def main() -> None:
    args = parse_args()
    resolved = _resolve_runtime_paths(args)
    os.makedirs(resolved["results_dir"], exist_ok=True)
    print(f"[INFO] Using run_dir: {resolved['run_dir']}")
    print(f"[INFO] Using metrics_json: {resolved['metrics_json']}")
    print(f"[INFO] Using cache_file: {resolved['cache_file']}")
    print(f"[INFO] Using struc_cache_file: {resolved['struc_cache_file']}")
    print(f"[INFO] Using pickled_models_dir: {resolved['pickled_models_dir']}")
    print(f"[INFO] Writing plots to: {resolved['results_dir']}")

    cache = load_cache(resolved["cache_file"])
    struc_cache = load_cache(resolved["struc_cache_file"])
    metrics_config = resolved.get("metrics_payload", {}).get("config", {})
    preferred_variant = args.variant or metrics_config.get("primary_variant")
    preferred_structure_variant = metrics_config.get("primary_structure_embed", "esm3_struc_embed")
    function_logits, selected_variant = resolve_function_logits(
        cache,
        preferred_variant=str(preferred_variant) if preferred_variant else None,
    )
    structure_vals_esm3, selected_structure_variant = resolve_structure_embeddings(
        struc_cache,
        preferred_variant=str(preferred_structure_variant),
    )
    structure_vals_esmc, selected_seq_variant = resolve_structure_embeddings(
        struc_cache,
        preferred_variant="esmc_seq_embed",
    )
    print(f"[INFO] Using function-logit variant: {selected_variant}")
    print(f"[INFO] Using structure variant: {selected_structure_variant}")
    print(f"[INFO] Using sequence-embed variant: {selected_seq_variant}")

    fasta_ids = [str(x) for x in cache["fasta_ids"]]
    og_labels = [str(item) for item in cache["orthogroup_labels"]]
    og_to_color = build_og_color_map(og_labels, args.color_choices)

    X_func = build_residue_mean_embeddings(function_logits)
    X_esm3 = build_residue_mean_embeddings(structure_vals_esm3)
    X_esmc = build_residue_mean_embeddings(structure_vals_esmc)
    struc_fasta_ids = [str(x) for x in struc_cache["fasta_ids"]]
    X_esm3 = _reorder_rows_to_fasta_ids(struc_fasta_ids, fasta_ids, X_esm3)
    X_esmc = _reorder_rows_to_fasta_ids(struc_fasta_ids, fasta_ids, X_esmc)

    if X_func.shape[0] != len(fasta_ids):
        raise ValueError(
            "Mismatch between number of function embeddings and fasta IDs in cache."
        )
    if X_esm3.shape[0] != len(fasta_ids) or X_esmc.shape[0] != len(fasta_ids):
        raise ValueError("Mismatch between structure embeddings and main fasta IDs.")

    label_names = list(cache["label_names"])
    y_ar, y_al = get_donor_targets(cache["labels"], label_names)
    categories = describe_categories(y_ar, y_al)
    cat_counts = pd.Series(categories).value_counts()
    print(
        "[INFO] Donor category counts - aromatic only: "
        f"{cat_counts.get('aromatic', 0)}, "
        f"aliphatic only: {cat_counts.get('aliphatic', 0)}, "
        f"both: {cat_counts.get('both', 0)}, "
        f"none: {cat_counts.get('none', 0)}, "
        f"total: {len(categories)}"
    )

    model_payloads = _load_model_payloads(
        aromatic_model=args.aromatic_model,
        aliphatic_model=args.aliphatic_model,
        pickled_models_dir=resolved["pickled_models_dir"],
    )
    mode_donor_payloads = _load_mode_donor_payloads(resolved["pickled_models_dir"])
    if mode_donor_payloads:
        print(
            "[INFO] Donor model bundles detected for modes: "
            + ", ".join(sorted(mode_donor_payloads.keys()))
        )
    elif model_payloads:
        print("[INFO] Donor model pickles detected, but no per-mode bundles were available for overlays.")

    base_modes: Dict[str, np.ndarray] = {
        "esmc_seq_embed": X_esmc,
        "esm3_struc_embed": X_esm3,
        "func_logit": X_func,
        "concat": np.concatenate([X_func, X_esm3], axis=1).astype(np.float32, copy=False),
    }
    mode_labels = {
        "esmc_seq_embed": MODE_LABEL_MAP["esmc_seq_embed"],
        "esm3_struc_embed": MODE_LABEL_MAP["esm3_struc_embed"],
        "func_logit": MODE_LABEL_MAP["esm3_func_logit"],
        "concat": MODE_LABEL_MAP["esm3_concat"],
    }

    def build_mode_frames(apply_norm: bool) -> Dict[str, Dict[str, Any]]:
        frames: Dict[str, Dict[str, Any]] = {}
        for mode_key, X in base_modes.items():
            X_mode = l2_normalize_rows(X) if apply_norm else X
            plot_scaler = StandardScaler()
            X_std = plot_scaler.fit_transform(X_mode)
            n_components = int(min(X_std.shape[0], X_std.shape[1]))
            pca = PCA(n_components=n_components, random_state=42)
            X_pca = pca.fit_transform(X_std)
            df = pd.DataFrame(
                {
                    "pc1": X_pca[:, 0],
                    "pc2": X_pca[:, 1],
                    "category": categories,
                    "og": og_labels,
                }
            )
            og_fdr = mean_unweighted_fdr(X_pca, og_labels)
            donor_fdr = mean_unweighted_fdr(X_pca, categories)
            frames[mode_key] = {
                "df": df,
                "explained": pca.explained_variance_ratio_,
                "og_fdr": og_fdr,
                "donor_fdr": donor_fdr,
                "pca": pca,
                "X_pca": X_pca,
                "plot_scaler": plot_scaler,
            }
        return frames

    raw_frames = build_mode_frames(apply_norm=False)
    norm_frames = build_mode_frames(apply_norm=True)
    raw_boundaries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mode_key, payload in raw_frames.items():
        try:
            boundaries = build_donor_boundaries_for_mode(
                mode_key=mode_key,
                pca=payload["pca"],
                X_pca=payload["X_pca"],
                plot_scaler=payload["plot_scaler"],
                mode_donor_payloads=mode_donor_payloads,
            )
        except Exception as exc:
            print(f"[WARN] Failed to project donor boundaries for mode={mode_key}: {exc}")
            boundaries = {}
        if boundaries:
            raw_boundaries[mode_key] = boundaries

    plot_multimode_combined_pdf(
        mode_frames=raw_frames,
        og_to_color=og_to_color,
        out_path=os.path.join(resolved["results_dir"], "pca_combined_raw.pdf"),
        mode_boundaries=raw_boundaries,
    )
    plot_multimode_combined_pdf(
        mode_frames=norm_frames,
        og_to_color=og_to_color,
        out_path=os.path.join(resolved["results_dir"], "pca_combined_normalized.pdf"),
    )
    plot_esmc_acceptor_superclass_pdf(
        df=raw_frames["esmc_seq_embed"]["df"],
        explained_variance=raw_frames["esmc_seq_embed"]["explained"],
        fasta_ids=fasta_ids,
        color_choices_path=args.color_choices,
        database_json_path=args.database_json,
        out_path=os.path.join(resolved["results_dir"], "pca_esmc_acceptor_superclass.pdf"),
    )
    clade_order, clade_color_map, clade_stats = build_characterized_clade_order_and_colors(
        og_labels=og_labels,
        categories=categories,
        og_clade_labels_tsv=args.og_clade_labels_tsv,
    )
    print("[INFO] Clade color ordering by aromatic-only fraction among characterized enzymes:")
    for clade in clade_order:
        total = int(clade_stats[clade]["total"])
        aromatic = int(clade_stats[clade]["aromatic"])
        frac = clade_stats[clade]["aromatic_fraction"]
        frac_str = f"{100.0 * frac:.1f}%" if np.isfinite(frac) and frac >= 0 else "NA"
        color = clade_color_map.get(clade, "NA")
        print(
            f"[INFO]   {clade}: aromatic={aromatic}, total_nonboth={total}, "
            f"pct_aromatic={frac_str}, color={color}"
        )

    unchar_cache = load_unchar_feature_cache(args.unchar_feature_cache)
    unchar_esmc_vals, unchar_esmc_fasta_ids, unchar_esmc_variant = resolve_unchar_structure_embeddings(
        unchar_cache,
        preferred_variant="esmc_seq_embed",
    )
    unchar_fasta_ids = [str(x) for x in unchar_esmc_fasta_ids]
    seq_to_clade_info = build_unchar_seq_to_og_clade(
        orthology_db_path=args.orthology_db,
        og_clade_labels_tsv=args.og_clade_labels_tsv,
        allowed_ids=set(unchar_fasta_ids),
    )
    print(
        "[INFO] Uncharacterized ESMC clade filter retained "
        f"{len(seq_to_clade_info)} / {len(unchar_fasta_ids)} sequences "
        f"from variant {unchar_esmc_variant}."
    )
    X_unchar_esmc = build_residue_mean_embeddings(unchar_esmc_vals)
    if X_unchar_esmc.shape[0] != len(unchar_fasta_ids):
        raise ValueError("Mismatch between uncharacterized ESMC embeddings and fasta IDs.")
    unchar_plot_scaler = StandardScaler()
    X_unchar_std = unchar_plot_scaler.fit_transform(X_unchar_esmc)
    unchar_n_components = int(min(X_unchar_std.shape[0], X_unchar_std.shape[1]))
    unchar_pca = PCA(n_components=unchar_n_components, random_state=42)
    X_unchar_pca = unchar_pca.fit_transform(X_unchar_std)
    unchar_df = pd.DataFrame({"pc1": X_unchar_pca[:, 0], "pc2": X_unchar_pca[:, 1]})
    try:
        unchar_boundaries = build_donor_boundaries_for_mode(
            mode_key="esmc_seq_embed",
            pca=unchar_pca,
            X_pca=X_unchar_pca,
            plot_scaler=unchar_plot_scaler,
            mode_donor_payloads=mode_donor_payloads,
        )
    except Exception as exc:
        print(f"[WARN] Failed to project donor boundaries for uncharacterized ESMC plot: {exc}")
        unchar_boundaries = {}
    plot_unchar_esmc_clade_pdf(
        df=unchar_df,
        explained_variance=unchar_pca.explained_variance_ratio_,
        fasta_ids=unchar_fasta_ids,
        seq_to_clade_info=seq_to_clade_info,
        clade_order=clade_order,
        clade_color_map=clade_color_map,
        boundaries=unchar_boundaries,
        out_path=os.path.join(resolved["results_dir"], "pca_esmc_unchar_clades.pdf"),
    )
    plot_unchar_esmc_clade_grid_pdf(
        df=unchar_df,
        explained_variance=unchar_pca.explained_variance_ratio_,
        fasta_ids=unchar_fasta_ids,
        seq_to_clade_info=seq_to_clade_info,
        clade_order=clade_order,
        clade_color_map=clade_color_map,
        boundaries=unchar_boundaries,
        out_path=os.path.join(resolved["results_dir"], "pca_esmc_unchar_clades_grid.pdf"),
    )

    fdr_rows: list[Dict[str, Any]] = []
    for norm_name, frames in (("raw", raw_frames), ("normalized", norm_frames)):
        for mode_key in ("esmc_seq_embed", "esm3_struc_embed", "func_logit", "concat"):
            og_fdr = frames[mode_key]["og_fdr"]
            donor_fdr = frames[mode_key]["donor_fdr"]
            fdr_rows.append(
                {
                    "normalization": norm_name,
                    "mode_key": mode_key,
                    "mode_label": mode_labels[mode_key],
                    "og_mean_fdr": float(og_fdr["mean_unweighted_fdr"]),
                    "og_n_labels_used": int(og_fdr["n_labels_used"]),
                    "donor_mean_fdr": float(donor_fdr["mean_unweighted_fdr"]),
                    "donor_n_labels_used": int(donor_fdr["n_labels_used"]),
                }
            )
    fdr_df = pd.DataFrame(fdr_rows)
    fdr_tsv = os.path.join(resolved["results_dir"], "fdr_architecture_summary.tsv")
    fdr_df.to_csv(fdr_tsv, sep="\t", index=False)
    print(f"[INFO] Saved FDR summary TSV to {fdr_tsv}")
    plot_fdr_architecture_scatter(
        rows=fdr_rows,
        out_path=os.path.join(resolved["results_dir"], "fdr_architecture_scatter.pdf"),
    )
    plot_fdr_architecture_scatter_compact(
        rows=fdr_rows,
        out_path=os.path.join(resolved["results_dir"], "fdr_architecture_scatter_compact.pdf"),
    )


if __name__ == "__main__":
    main()
