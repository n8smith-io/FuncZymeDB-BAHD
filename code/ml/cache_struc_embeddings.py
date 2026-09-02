#!/usr/bin/env python3
"""
cache_struc_embeddings.py

Assemble per-enzyme structure-derived embedding tensors and supervised labels.

Usage:
python code/ml/cache_struc_embeddings.py \
    --db data/database/BAHDv8.pfam.og.struct.json \
    --structures_dir data/structure/BAHDv8_struct \
    --output data/ml/cache_struc_embeddings.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

CACHE_VERSION = 3
DEFAULT_OUTPUT = "data/ml/cache_struc_embeddings.pt"
DONOR_LABELS_BINARY = ["donor_aromatic", "donor_aliphatic"]
EMBEDDING_DIR_CANDIDATES = ("esm_out_embeddings",)
STRUCT_EMBED_VARIANT_ALIASES = {
    "esm3_embedding_structure_steps1": "esm3_struc_embed",
    "esmc_embedding_sequence_steps1": "esmc_seq_embed",
}


def build_cache_signature(cache: Dict[str, object]) -> Dict[str, object]:
    digest = hashlib.sha256()
    digest.update(f"cache_version={cache.get('cache_version')}".encode("utf-8"))
    digest.update("|fasta_ids|".encode("utf-8"))
    for fasta_id in cache.get("fasta_ids") or []:
        digest.update(str(fasta_id).encode("utf-8"))
        digest.update(b"\n")
    digest.update("|label_names|".encode("utf-8"))
    for label in cache.get("label_names") or []:
        digest.update(str(label).encode("utf-8"))
        digest.update(b"\n")
    embeddings_by_variant = cache.get("structure_embeddings_by_variant") or {}
    for variant in sorted(embeddings_by_variant.keys()):
        digest.update(f"|variant={variant}|".encode("utf-8"))
        for tensor in embeddings_by_variant[variant]:
            shape = tuple(int(dim) for dim in tensor.shape)
            digest.update(f"{shape}:{str(tensor.dtype)}".encode("utf-8"))
            digest.update(b"\n")
    return {
        "schema": "funczymedb_cache_signature_v1",
        "algorithm": "sha256",
        "digest": digest.hexdigest(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a cache containing structure-derived embeddings and training labels."
    )
    parser.add_argument(
        "--db",
        required=True,
        help="Path to combined JSON containing enzyme and compound metadata.",
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Directory with per-enzyme folders containing *_embedding_*.pt files.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Destination path for the cache (default: {DEFAULT_OUTPUT}).",
    )
    return parser.parse_args()


def load_database(db_path: str) -> Tuple[Dict, Dict]:
    with open(db_path, "r", encoding="utf-8") as handle:
        db_data = json.load(handle)
    enzymes = db_data.get("enzymes", {})
    compounds = db_data.get("compounds", {})
    return enzymes, compounds


def _select_embedding_dir(structures_dir: str, fasta_id: str) -> Optional[str]:
    base_dir = os.path.join(structures_dir, fasta_id)
    for subdir in EMBEDDING_DIR_CANDIDATES:
        candidate = os.path.join(base_dir, subdir)
        if os.path.isdir(candidate):
            return candidate
    return None


def _parse_embedding_variant(fasta_id: str, filename: str) -> Optional[str]:
    if not filename.endswith(".pt"):
        return None
    stem = filename[:-3]
    prefix = f"{fasta_id}_"
    if not stem.startswith(prefix):
        return None
    suffix = stem[len(prefix):]
    if "embedding" not in suffix:
        return None
    raw_variant = suffix or "default"
    return STRUCT_EMBED_VARIANT_ALIASES.get(raw_variant, raw_variant)


def index_structure_embeddings(structures_dir: str) -> Dict[str, Dict[str, str]]:
    index: Dict[str, Dict[str, str]] = {}
    for entry in os.listdir(structures_dir):
        entry_path = os.path.join(structures_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        embedding_dir = _select_embedding_dir(structures_dir, entry)
        if not embedding_dir:
            continue
        variants: Dict[str, str] = {}
        for fname in os.listdir(embedding_dir):
            variant = _parse_embedding_variant(entry, fname)
            if variant is None:
                continue
            variants[variant] = os.path.join(embedding_dir, fname)
        if variants:
            index[entry] = variants
    return index


def load_full_embedding(embedding_path: str) -> torch.Tensor:
    if not os.path.isfile(embedding_path):
        raise FileNotFoundError(f"Missing embedding tensor at {embedding_path}")
    embedding = torch.load(embedding_path, map_location="cpu")
    if not isinstance(embedding, torch.Tensor):
        raise TypeError(f"Unexpected object stored in {embedding_path}: {type(embedding)}")
    tensor = embedding.detach().cpu().float()
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError(
                f"Expected leading batch dim size 1 in {embedding_path}, got shape {tuple(tensor.shape)}"
            )
        tensor = tensor.squeeze(0)
    if tensor.ndim not in (2, 3):
        raise ValueError(
            f"Unsupported embedding tensor shape for {embedding_path}: {tuple(tensor.shape)}"
        )
    return tensor


def collect_metadata(
    enzymes: Dict,
) -> Tuple[Dict[str, Set[str]], Dict[str, str], Dict[str, List[str]]]:
    fasta_to_compounds: Dict[str, Set[str]] = defaultdict(set)
    fasta_to_orthogroup: Dict[str, str] = {}
    fasta_to_row_index: Dict[str, List[str]] = {}
    for record in enzymes.values():
        fasta_id = record.get("fasta_id")
        if not fasta_id:
            continue
        for cname in record.get("associated_compounds", []):
            fasta_to_compounds[fasta_id].add(cname)
        orthology = record.get("orthology_data") or {}
        orthogroup = orthology.get("orthologous_group")
        if orthogroup is None:
            orthogroup = "NA"
        fasta_to_orthogroup[fasta_id] = str(orthogroup)
        row_index = record.get("row_index") or []
        if isinstance(row_index, str):
            row_index = [row_index]
        fasta_to_row_index[fasta_id] = [str(item) for item in row_index]
    return fasta_to_compounds, fasta_to_orthogroup, fasta_to_row_index


def build_label_vectors(
    donor_flags: Dict[str, Sequence[bool]],
    donor_label_names: Sequence[str],
    label_groups: Sequence[Tuple[Sequence[str], Sequence[Set[str]]]],
) -> torch.Tensor:
    if not donor_label_names:
        raise ValueError("At least one donor label is required.")
    num_sequences = len(donor_flags[donor_label_names[0]])
    total_labels = len(donor_label_names) + sum(len(names) for names, _ in label_groups)
    labels = torch.zeros((num_sequences, total_labels), dtype=torch.uint8)

    for col_idx, donor_name in enumerate(donor_label_names):
        flags = donor_flags[donor_name]
        for row_idx, flag in enumerate(flags):
            if flag:
                labels[row_idx, col_idx] = 1

    offset = len(donor_label_names)
    for names, per_sequence_sets in label_groups:
        name_to_index = {name: offset + i for i, name in enumerate(names)}
        for seq_idx, name_set in enumerate(per_sequence_sets):
            for name in name_set:
                col = name_to_index.get(name)
                if col is not None:
                    labels[seq_idx, col] = 1
        offset += len(names)

    return labels


def build_label_names(
    donor_label_names: Sequence[str],
    acceptor_class_names: Sequence[str],
    acceptor_superclass_names: Sequence[str],
    acceptor_pathway_names: Sequence[str],
) -> List[str]:
    label_names = list(donor_label_names)
    label_names.extend(f"acceptor_class::{name}" for name in acceptor_class_names)
    label_names.extend(f"acceptor_superclass::{name}" for name in acceptor_superclass_names)
    label_names.extend(f"acceptor_pathway::{name}" for name in acceptor_pathway_names)
    return label_names


def _to_function_like_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Compatibility adapter for current training pipeline expecting 3D/4D tensors."""
    if tensor.ndim == 2:
        return tensor.unsqueeze(1)
    return tensor


def build_cache(
    db_path: str,
    structures_dir: str,
) -> Dict[str, object]:
    enzymes, compounds = load_database(db_path)
    fasta_to_compounds, fasta_to_orthogroup, fasta_to_row_index = collect_metadata(enzymes)

    embedding_index = index_structure_embeddings(structures_dir)
    if not embedding_index:
        raise RuntimeError(f"No structure embeddings found under {structures_dir}")

    fasta_ids = sorted(embedding_index)
    variant_signatures: Dict[Tuple[str, ...], int] = defaultdict(int)
    for variants in embedding_index.values():
        signature = tuple(sorted(variants))
        variant_signatures[signature] += 1
    if len(variant_signatures) != 1:
        summary = ", ".join(
            f"{list(signature)} x{count}" for signature, count in variant_signatures.items()
        )
        raise RuntimeError(
            "Inconsistent structure embedding variants across sequences. "
            f"Found: {summary}"
        )

    variant_names = list(next(iter(variant_signatures.keys())))
    embeddings_by_variant: Dict[str, List[torch.Tensor]] = {
        variant: [] for variant in variant_names
    }

    donor_aromatic_flags: List[bool] = []
    donor_aliphatic_flags: List[bool] = []
    acceptor_sets: List[Set[str]] = []
    acceptor_superclass_sets: List[Set[str]] = []
    acceptor_pathway_sets: List[Set[str]] = []
    orthogroup_labels: List[str] = []
    is_test_flags: List[bool] = []
    missing_compounds: Set[str] = set()
    mixed_row_index_ids: List[str] = []

    unique_acceptor_classes: Set[str] = set()
    unique_superclasses: Set[str] = set()
    unique_pathways: Set[str] = set()

    for fasta_id in fasta_ids:
        for variant in variant_names:
            emb_path = embedding_index[fasta_id][variant]
            embeddings_by_variant[variant].append(load_full_embedding(emb_path))

        donor_ar = False
        donor_al = False
        acceptor_classes: Set[str] = set()
        acceptor_superclasses: Set[str] = set()
        acceptor_pathways: Set[str] = set()

        for cname in fasta_to_compounds.get(fasta_id, []):
            compound = compounds.get(cname)
            if compound is None:
                missing_compounds.add(cname)
                continue
            if compound.get("is_donor"):
                is_aromatic = bool(compound.get("aromatic"))
                is_aliphatic = bool(compound.get("aliphatic"))
                if is_aromatic:
                    donor_ar = True
                if is_aliphatic:
                    donor_al = True
            if compound.get("is_acceptor"):
                np_info = compound.get("npclassifier") or {}
                for cls in np_info.get("class_results") or []:
                    if cls:
                        acceptor_classes.add(cls)
                for sup in np_info.get("superclass_results") or []:
                    if sup:
                        acceptor_superclasses.add(sup)
                for pathway in np_info.get("pathway_results") or []:
                    if pathway:
                        acceptor_pathways.add(pathway)

        donor_aromatic_flags.append(donor_ar)
        donor_aliphatic_flags.append(donor_al)
        acceptor_sets.append(acceptor_classes)
        acceptor_superclass_sets.append(acceptor_superclasses)
        acceptor_pathway_sets.append(acceptor_pathways)
        unique_acceptor_classes.update(acceptor_classes)
        unique_superclasses.update(acceptor_superclasses)
        unique_pathways.update(acceptor_pathways)
        orthogroup_labels.append(fasta_to_orthogroup.get(fasta_id, "NA"))

        row_values = fasta_to_row_index.get(fasta_id, [])
        row_prefixes = {
            str(val).strip()[0]
            for val in row_values
            if str(val).strip()
        }
        has_test_prefix = "3" in row_prefixes
        has_train_prefix = bool(row_prefixes.intersection({"1", "2"}))
        is_test_only = bool(row_prefixes) and row_prefixes == {"3"}
        if has_test_prefix and has_train_prefix:
            mixed_row_index_ids.append(fasta_id)
        is_test_flags.append(is_test_only)

    acceptor_class_names = sorted(unique_acceptor_classes)
    acceptor_superclass_names = sorted(unique_superclasses)
    acceptor_pathway_names = sorted(unique_pathways)

    label_groups = [
        (acceptor_class_names, acceptor_sets),
        (acceptor_superclass_names, acceptor_superclass_sets),
        (acceptor_pathway_names, acceptor_pathway_sets),
    ]

    donor_flags = {
        "donor_aromatic": donor_aromatic_flags,
        "donor_aliphatic": donor_aliphatic_flags,
    }

    labels_binary = build_label_vectors(
        donor_flags,
        DONOR_LABELS_BINARY,
        label_groups,
    )

    label_names_binary = build_label_names(
        DONOR_LABELS_BINARY,
        acceptor_class_names,
        acceptor_superclass_names,
        acceptor_pathway_names,
    )

    acceptor_classes_per_seq = [sorted(cls_set) for cls_set in acceptor_sets]
    acceptor_superclasses_per_seq = [sorted(sup_set) for sup_set in acceptor_superclass_sets]
    acceptor_pathways_per_seq = [sorted(path_set) for path_set in acceptor_pathway_sets]
    train_indices = [idx for idx, flag in enumerate(is_test_flags) if not flag]
    test_indices = [idx for idx, flag in enumerate(is_test_flags) if flag]
    train_fasta_ids = [fasta_ids[idx] for idx in train_indices]
    test_fasta_ids = [fasta_ids[idx] for idx in test_indices]

    # Compatibility aliases for current training pipeline expectations.
    function_like_by_variant: Dict[str, List[torch.Tensor]] = {
        variant: [_to_function_like_tensor(t) for t in tensors]
        for variant, tensors in embeddings_by_variant.items()
    }

    cache: Dict[str, object] = {
        "cache_version": CACHE_VERSION,
        "fasta_ids": fasta_ids,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "train_fasta_ids": train_fasta_ids,
        "test_fasta_ids": test_fasta_ids,
        "orthogroup_labels": orthogroup_labels,
        "label_names": label_names_binary,
        "labels": labels_binary,
        "structure_embeddings_by_variant": embeddings_by_variant,
        "structure_embedding_variants": variant_names,
        "structure_embedding_variant_aliases": dict(STRUCT_EMBED_VARIANT_ALIASES),
        # Compatibility fields for train_function_classifier_v11.py
        "function_logits_by_variant": function_like_by_variant,
        "function_logit_variants": variant_names,
        "acceptor_class_names": acceptor_class_names,
        "acceptor_superclass_names": acceptor_superclass_names,
        "acceptor_pathway_names": acceptor_pathway_names,
        "acceptor_classes_per_seq": acceptor_classes_per_seq,
        "acceptor_superclasses_per_seq": acceptor_superclasses_per_seq,
        "acceptor_pathways_per_seq": acceptor_pathways_per_seq,
    }
    cache["cache_signature"] = build_cache_signature(cache)

    metadata: Dict[str, object] = {
        "num_sequences": len(fasta_ids),
        "num_acceptor_classes": len(acceptor_class_names),
        "num_acceptor_superclasses": len(acceptor_superclass_names),
        "num_acceptor_pathways": len(acceptor_pathway_names),
        "donor_label_names": DONOR_LABELS_BINARY,
        "donor_label_default": "binary",
        "structure_embedding_variants": variant_names,
        "structure_embedding_variant_aliases": dict(STRUCT_EMBED_VARIANT_ALIASES),
        "function_logits_alias_from_structure_embeddings": True,
        "train_test_split_rule": "legacy_source_prefix_3_proxy",
        "num_train_sequences": len(train_indices),
        "num_test_sequences": len(test_indices),
        "cache_signature_schema": "funczymedb_cache_signature_v1",
    }
    if missing_compounds:
        metadata["missing_compounds"] = sorted(missing_compounds)
    cache["metadata"] = metadata

    if mixed_row_index_ids:
        preview = ", ".join(mixed_row_index_ids[:10])
        print(
            f"[WARN] Found {len(mixed_row_index_ids)} enzymes spanning source "
            f"prefix 3 and prefixes 1/2. Examples: {preview}"
        )

    return cache


def main() -> None:
    args = parse_args()
    cache = build_cache(args.db, args.structures_dir)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(cache, args.output)
    meta = cache["metadata"]
    print(
        f"[INFO] Saved structure-embedding cache with {meta['num_sequences']} sequences; "
        f"{meta.get('num_acceptor_classes', 0)} NP classes, "
        f"{meta.get('num_acceptor_superclasses', 0)} superclasses, "
        f"{meta.get('num_acceptor_pathways', 0)} pathways to {args.output}"
    )


if __name__ == "__main__":
    main()
