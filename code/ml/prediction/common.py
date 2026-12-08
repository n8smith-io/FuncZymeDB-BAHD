"""Shared input, feature and output utilities for pickle-based inference.

The batch workflow and FuncPred-AI CLI use these helpers to read model bundles,
pool features and align prediction records. Load pickle bundles only from
trusted sources. The selected numeric deployment uses a separate format.
"""

from __future__ import annotations

import csv
import json
import os
import pickle
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch

FUNC_LOGIT_VARIANT_SPECS: Dict[str, Tuple[str, int]] = {
    "esm3_func_logit_struc_step1": ("structure", 1),
    "esm3_func_logit_struc_step10": ("structure", 10),
    "esm3_func_logit_seq_step1": ("sequence", 1),
    "esm3_func_logit_seq_step10": ("sequence", 10),
}

MODE_ALIAS_MAP: Dict[str, str] = {
    "concat": "esm3_concat",
    "esm3_concat": "esm3_concat",
    "func_logit": "esm3_func_logit",
    "esm3_func_logit": "esm3_func_logit",
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}

STRUCTURE_EMBED_DEFAULTS: Dict[str, str] = {
    "esm3_struc_embed": "esm3_struc_embed",
    "esmc_seq_embed": "esmc_seq_embed",
}


class _PickledStandardScaler:
    def __setstate__(self, state: object) -> None:
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], dict):
            self.__dict__.update(state[0])
            if isinstance(state[1], dict):
                self.__dict__.update(state[1])
            return
        if isinstance(state, dict):
            self.__dict__.update(state)
            return
        raise TypeError(f"Unsupported StandardScaler pickle state: {type(state)}")

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.asarray(X, dtype=np.float64)
        if getattr(self, "with_mean", True) and hasattr(self, "mean_"):
            out = out - np.asarray(self.mean_, dtype=np.float64)
        if getattr(self, "with_std", True) and hasattr(self, "scale_"):
            scale = np.asarray(self.scale_, dtype=np.float64)
            scale = np.where(scale == 0, 1.0, scale)
            out = out / scale
        return out


class _PickledLogisticRegression:
    def __setstate__(self, state: object) -> None:
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], dict):
            self.__dict__.update(state[0])
            if isinstance(state[1], dict):
                self.__dict__.update(state[1])
            return
        if isinstance(state, dict):
            self.__dict__.update(state)
            return
        raise TypeError(f"Unsupported LogisticRegression pickle state: {type(state)}")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        coef = np.asarray(self.coef_, dtype=np.float64)
        intercept = np.asarray(self.intercept_, dtype=np.float64)
        scores = np.asarray(X, dtype=np.float64) @ coef.T + intercept
        if scores.ndim == 2 and scores.shape[1] == 1:
            return scores[:, 0]
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        decision = self.decision_function(X)
        if np.ndim(decision) != 1:
            raise ValueError("Only binary logistic regression is supported for pickled bundle scoring.")
        positive = 1.0 / (1.0 + np.exp(-decision))
        negative = 1.0 - positive
        return np.column_stack([negative, positive])


class _BundleUnpickler(pickle.Unpickler):
    _CLASS_MAP = {
        ("sklearn.preprocessing._data", "StandardScaler"): _PickledStandardScaler,
        ("sklearn.linear_model._logistic", "LogisticRegression"): _PickledLogisticRegression,
    }

    def find_class(self, module: str, name: str):  # type: ignore[override]
        replacement = self._CLASS_MAP.get((module, name))
        if replacement is not None:
            return replacement
        return super().find_class(module, name)


def residue_mean_pool_embedding(logits: torch.Tensor) -> torch.Tensor:
    """Average the residue axis and flatten the remaining feature dimensions."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Expected tensor, got {type(logits)}")
    if logits.ndim == 4:
        if logits.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D logits, received {tuple(logits.shape)}")
        pooled = logits.squeeze(0).mean(dim=0)
    elif logits.ndim == 3:
        pooled = logits.mean(dim=0)
    else:
        raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")
    if pooled.ndim == 0:
        pooled = pooled.unsqueeze(0)
    return pooled.reshape(-1).float()


def append_prediction_log(log_path: str, section: str, payload: Mapping[str, object]) -> None:
    """Append a record to the named section of the prediction log."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    try:
        with open(log_path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}
    log_block = existing.setdefault("log", {})
    section_entries = log_block.setdefault(section, [])
    section_entries.append(dict(payload))
    with open(log_path, "w", encoding="utf-8") as handle:
        json.dump(existing, handle, indent=2)


def select_structure_file(struct_folder: str) -> Optional[str]:
    """Select the preferred available PDB file in a structure directory."""
    if not os.path.isdir(struct_folder):
        return None
    candidates = [name for name in os.listdir(struct_folder) if name.lower().endswith(".pdb")]
    if not candidates:
        return None

    def priority(name: str) -> Tuple[int, str]:
        lower = name.lower()
        if lower.startswith("af-"):
            return (0, name)
        if lower.startswith("swissmodel"):
            return (1, name)
        return (2, name)

    best = min(candidates, key=priority)
    return os.path.join(struct_folder, best)


def iter_fasta_directories(structures_root: str) -> Iterator[Tuple[str, str, Optional[str]]]:
    """Yield sequence IDs and directories from the supported structure layouts."""
    root = Path(structures_root)
    if not root.exists():
        return

    yielded: set[str] = set()
    direct_hits = False
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        struct_dir = child / "structure_file"
        if struct_dir.is_dir():
            direct_hits = True
            fasta_id = child.name
            yielded.add(fasta_id)
            yield fasta_id, str(child), None

    if direct_hits:
        return

    for species_dir in sorted(root.iterdir()):
        if not species_dir.is_dir():
            continue
        for child in sorted(species_dir.iterdir()):
            if not child.is_dir():
                continue
            struct_dir = child / "structure_file"
            if not struct_dir.is_dir():
                continue
            fasta_id = child.name
            if fasta_id in yielded:
                continue
            yielded.add(fasta_id)
            yield fasta_id, str(child), species_dir.name


def resolve_mode_alias(mode_name: str) -> str:
    """Normalize a requested feature-mode name to the bundle's feature representation."""
    key = str(mode_name).strip()
    return MODE_ALIAS_MAP.get(key, key)


def feature_matrix_from_variant_vectors(
    *,
    mode_alias: str,
    primary_variant: str,
    master_fasta_ids: Sequence[str],
    function_vectors_by_variant: Mapping[str, torch.Tensor],
    function_fasta_ids_by_variant: Mapping[str, Sequence[str]],
    structure_vectors_by_variant: Mapping[str, torch.Tensor],
    structure_fasta_ids_by_variant: Mapping[str, Sequence[str]],
) -> Tuple[List[str], torch.Tensor]:
    """Align the requested cached feature variants and return their common feature rows."""
    def _resolve_variant(
        variant: str,
        source_vectors: Mapping[str, torch.Tensor],
        source_ids: Mapping[str, Sequence[str]],
        kind: str,
    ) -> Tuple[List[str], torch.Tensor]:
        if variant not in source_vectors:
            raise KeyError(f"{kind} variant '{variant}' missing from feature cache.")
        ids = list(source_ids.get(variant) or [])
        if not ids:
            raise KeyError(f"{kind} variant '{variant}' is missing fasta-id coverage metadata.")
        return ids, source_vectors[variant]

    def _align_to_ids(
        ids: Sequence[str],
        matrix: torch.Tensor,
        target_ids: Sequence[str],
    ) -> torch.Tensor:
        index = {fasta_id: idx for idx, fasta_id in enumerate(ids)}
        rows = [matrix[index[fasta_id]] for fasta_id in target_ids]
        return torch.stack(rows, dim=0)

    canonical_mode = resolve_mode_alias(mode_alias)
    if canonical_mode == "esm3_func_logit":
        return _resolve_variant(
            primary_variant,
            function_vectors_by_variant,
            function_fasta_ids_by_variant,
            "Function-logit",
        )
    if canonical_mode == "esm3_concat":
        func_ids, func_matrix = _resolve_variant(
            primary_variant,
            function_vectors_by_variant,
            function_fasta_ids_by_variant,
            "Function-logit",
        )
        struct_ids, struct_matrix = _resolve_variant(
            "esm3_struc_embed",
            structure_vectors_by_variant,
            structure_fasta_ids_by_variant,
            "Structure-embedding",
        )
        shared_ids_set = set(func_ids) & set(struct_ids)
        shared_ids = [fasta_id for fasta_id in master_fasta_ids if fasta_id in shared_ids_set]
        if not shared_ids:
            raise KeyError("No shared fasta IDs between requested function-logit and structure variants.")
        aligned_func = _align_to_ids(func_ids, func_matrix, shared_ids)
        aligned_struct = _align_to_ids(struct_ids, struct_matrix, shared_ids)
        return shared_ids, torch.cat([aligned_func, aligned_struct], dim=1)
    if canonical_mode == "esm3_struc_embed":
        return _resolve_variant(
            "esm3_struc_embed",
            structure_vectors_by_variant,
            structure_fasta_ids_by_variant,
            "Structure-embedding",
        )
    if canonical_mode == "esmc_seq_embed":
        return _resolve_variant(
            "esmc_seq_embed",
            structure_vectors_by_variant,
            structure_fasta_ids_by_variant,
            "Structure-embedding",
        )
    raise KeyError(f"Unsupported battery mode '{mode_alias}'")


def pool_feature_tensor(raw_tensor: torch.Tensor) -> torch.Tensor:
    """Convert a raw model tensor into a pooled feature vector."""
    if not isinstance(raw_tensor, torch.Tensor):
        raise TypeError(f"Expected tensor, got {type(raw_tensor)}")
    tensor = raw_tensor.detach().cpu().float()
    if tensor.ndim == 2:
        pooled = tensor.mean(dim=0)
        if pooled.ndim == 0:
            pooled = pooled.unsqueeze(0)
        return pooled.reshape(-1).float()
    return residue_mean_pool_embedding(raw_tensor).detach().cpu().float()


def normalize_bool_string(value: object) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return ""


def parse_boolish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_species_code_to_name(species_lineages: Optional[str]) -> Dict[str, str]:
    """Read the species-code lookup used by prediction exports."""
    if not species_lineages:
        return {}
    mapping: Dict[str, str] = {}
    with open(species_lineages, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            code = (row.get("FOUR_LETTER_NAME") or "").strip()
            name = (row.get("BINOMIAL_NAME") or "").strip()
            if code and name and code not in mapping:
                mapping[code] = name
    return mapping


def load_selected_species(species_file: Optional[str]) -> List[str]:
    """Read the ordered species selection from an optional list file."""
    if not species_file:
        return []
    selected: List[str] = []
    with open(species_file, "r", encoding="utf-8") as handle:
        for line in handle:
            cleaned = line.strip()
            if cleaned:
                selected.append(cleaned)
    return selected


def discover_model_bundle_paths(items: Sequence[str]) -> List[str]:
    """Collect matching model-bundle paths from the provided files and directories."""
    discovered: List[str] = []
    seen: set[str] = set()
    for item in items:
        path = Path(item)
        if path.is_dir():
            for child in sorted(path.glob("*.pkl")):
                child_str = str(child)
                if child_str not in seen:
                    seen.add(child_str)
                    discovered.append(child_str)
            continue
        if path.is_file():
            item_str = str(path)
            if item_str not in seen:
                seen.add(item_str)
                discovered.append(item_str)
    return discovered


def load_model_bundle(path: str) -> Dict[str, object]:
    """Deserialize a bundle from a trusted source and validate its payload."""
    with open(path, "rb") as handle:
        payload = _BundleUnpickler(handle).load()
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {path}, found {type(payload)}")
    return payload


def summarize_selected_model_bundles(paths: Sequence[str]) -> List[Dict[str, str]]:
    """Return a summary of the selected bundle identities and metadata."""
    summary: List[Dict[str, str]] = []
    for path in paths:
        payload = load_model_bundle(path)
        summary.append(
            {
                "path": path,
                "mode": str(payload.get("mode") or ""),
                "mode_alias": resolve_mode_alias(str(payload.get("mode_alias") or payload.get("mode") or "")),
                "primary_variant": str(payload.get("primary_variant") or ""),
            }
        )
    return summary


def tensor_matrix_to_numpy(matrix: torch.Tensor) -> np.ndarray:
    """Convert a pooled Torch matrix to a CPU float32 NumPy array."""
    return matrix.detach().cpu().numpy().astype(np.float32, copy=False)
