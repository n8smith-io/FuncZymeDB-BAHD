#!/usr/bin/env python3
"""
cache_func_logits.py

Assemble per-enzyme function logits tensors and supervised labels for downstream models.

Usage:
python code/ml/cache_func_logits.py \
    --db data/database/BAHDv8.pfam.og.struct.json \
    --structures_dir data/structure/BAHDv8_struct \
    --output data/ml/cache_func_logits.pt
"""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

CACHE_VERSION = 3
DEFAULT_OUTPUT = "data/ml/cache_func_logits.pt"
DONOR_LABELS_BINARY = ["donor_aromatic", "donor_aliphatic"]
DONOR_LABELS_MALONYL = [
    "donor_aromatic",
    "donor_aliphatic_not_malonyl",
    "donor_malonyl",
]
LOGIT_DIR_CANDIDATES = ("embeddings", "esm_out")
FUNC_LOGIT_VARIANT_ALIASES = {
    "structure_steps10": "esm3_func_logit_struc_step10",
    "structure_steps1": "esm3_func_logit_struc_step1",
    "sequence_steps10": "esm3_func_logit_seq_step10",
    "sequence_steps1": "esm3_func_logit_seq_step1",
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
    logits_by_variant = cache.get("function_logits_by_variant") or {}
    for variant in sorted(logits_by_variant.keys()):
        digest.update(f"|variant={variant}|".encode("utf-8"))
        for tensor in logits_by_variant[variant]:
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
        description="Build a cache containing raw function logits and training labels."
    )
    parser.add_argument(
        "--db",
        required=True,
        help="Path to the combined BAHD JSON containing enzyme and compound metadata.",
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Directory with per-enzyme folders containing *_function_logits*.pt files.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Destination path for the cache (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Retained for compatibility; logits are loaded onto CPU.",
    )
    return parser.parse_args()


def load_database(db_path: str) -> Tuple[Dict, Dict]:
    with open(db_path, "r") as handle:
        db_data = json.load(handle)
    enzymes = db_data.get("enzymes", {})
    compounds = db_data.get("compounds", {})
    return enzymes, compounds


def _normalize_compound_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def is_malonyl_compound(compound_name: str, compound: Dict) -> bool:
    if not compound:
        return False
    names = [compound_name]
    canonical = compound.get("canonical_name")
    if canonical:
        names.append(canonical)
    names.extend(compound.get("alternative_names") or [])
    for name in names:
        if "malonylcoa" in _normalize_compound_name(name):
            return True
    return False


def _select_logits_dir(structures_dir: str, fasta_id: str) -> Optional[str]:
    base_dir = os.path.join(structures_dir, fasta_id)
    for subdir in LOGIT_DIR_CANDIDATES:
        candidate = os.path.join(base_dir, subdir)
        if os.path.isdir(candidate):
            return candidate
    return None


def _parse_logit_variant(fasta_id: str, filename: str) -> Optional[str]:
    if not filename.endswith(".pt"):
        return None
    stem = filename[:-3]
    prefix = f"{fasta_id}_function_logits"
    if not stem.startswith(prefix):
        return None
    suffix = stem[len(prefix):]
    if suffix.startswith("_"):
        suffix = suffix[1:]
    raw_variant = suffix or "default"
    return FUNC_LOGIT_VARIANT_ALIASES.get(raw_variant, raw_variant)


def index_function_logits(structures_dir: str) -> Dict[str, Dict[str, str]]:
    index: Dict[str, Dict[str, str]] = {}
    for entry in os.listdir(structures_dir):
        entry_path = os.path.join(structures_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        logits_dir = _select_logits_dir(structures_dir, entry)
        if not logits_dir:
            continue
        variants: Dict[str, str] = {}
        for fname in os.listdir(logits_dir):
            variant = _parse_logit_variant(entry, fname)
            if variant is None:
                continue
            variants[variant] = os.path.join(logits_dir, fname)
        if variants:
            index[entry] = variants
    return index


def load_full_logits(logits_path: str) -> torch.Tensor:
    if not os.path.isfile(logits_path):
        raise FileNotFoundError(f"Missing logits tensor at {logits_path}")
    logits = torch.load(logits_path, map_location="cpu")
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Unexpected object stored in {logits_path}: {type(logits)}")
    return logits.detach().cpu().float()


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


def build_cache(
    db_path: str,
    structures_dir: str,
) -> Dict[str, object]:
    enzymes, compounds = load_database(db_path)
    fasta_to_compounds, fasta_to_orthogroup, fasta_to_row_index = collect_metadata(enzymes)
    logit_index = index_function_logits(structures_dir)
    if not logit_index:
        raise RuntimeError(f"No function logits found under {structures_dir}")
    fasta_ids = sorted(logit_index)
    variant_signatures: Dict[Tuple[str, ...], int] = defaultdict(int)
    for variants in logit_index.values():
        signature = tuple(sorted(variants))
        variant_signatures[signature] += 1
    if len(variant_signatures) != 1:
        summary = ", ".join(
            f"{list(signature)} x{count}" for signature, count in variant_signatures.items()
        )
        raise RuntimeError(
            "Inconsistent function logits variants across sequences. "
            f"Found: {summary}"
        )
    variant_names = list(next(iter(variant_signatures.keys())))
    logits_by_variant: Dict[str, List[torch.Tensor]] = {
        variant: [] for variant in variant_names
    }

    donor_aromatic_flags: List[bool] = []
    donor_aliphatic_flags: List[bool] = []
    donor_aliphatic_not_malonyl_flags: List[bool] = []
    donor_malonyl_flags: List[bool] = []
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
            logits_path = logit_index[fasta_id][variant]
            logits_by_variant[variant].append(load_full_logits(logits_path))

        donor_ar = False
        donor_al = False
        donor_al_non_malonyl = False
        donor_malonyl = False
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
                if is_aliphatic and is_malonyl_compound(cname, compound):
                    donor_malonyl = True
                elif is_aliphatic:
                    donor_al_non_malonyl = True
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
        donor_aliphatic_not_malonyl_flags.append(donor_al_non_malonyl)
        donor_malonyl_flags.append(donor_malonyl)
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
        "donor_aliphatic_not_malonyl": donor_aliphatic_not_malonyl_flags,
        "donor_malonyl": donor_malonyl_flags,
    }

    labels_binary = build_label_vectors(
        donor_flags,
        DONOR_LABELS_BINARY,
        label_groups,
    )
    labels_malonyl = build_label_vectors(
        donor_flags,
        DONOR_LABELS_MALONYL,
        label_groups,
    )

    label_names_binary = build_label_names(
        DONOR_LABELS_BINARY,
        acceptor_class_names,
        acceptor_superclass_names,
        acceptor_pathway_names,
    )
    label_names_malonyl = build_label_names(
        DONOR_LABELS_MALONYL,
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
        "label_names_malonyl_split": label_names_malonyl,
        "labels_malonyl_split": labels_malonyl,
        "function_logits_by_variant": logits_by_variant,
        "function_logit_variants": variant_names,
        "function_logit_variant_aliases": dict(FUNC_LOGIT_VARIANT_ALIASES),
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
        "donor_label_sets": {
            "binary": DONOR_LABELS_BINARY,
            "malonyl_split": DONOR_LABELS_MALONYL,
        },
        "donor_label_default": "binary",
        "function_logit_variants": variant_names,
        "function_logit_variant_aliases": dict(FUNC_LOGIT_VARIANT_ALIASES),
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
        f"[INFO] Saved cache with {meta['num_sequences']} sequences; "
        f"{meta.get('num_acceptor_classes', 0)} NP classes, "
        f"{meta.get('num_acceptor_superclasses', 0)} superclasses, "
        f"{meta.get('num_acceptor_pathways', 0)} pathways to {args.output}"
    )


if __name__ == "__main__":
    main()
