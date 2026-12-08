"""Resolve feature-variant combinations for the pickle-based benchmark workflow.

Parse lists and aliases, enumerate compatible training/test variants, and
construct stable run identifiers. Used by train_function_classifier.py;
the configuration-driven harness uses the YAML files in configs/ instead.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple


def parse_variant_options(
    raw: Optional[str],
    available_variants: Sequence[str],
    primary_variant: Optional[str],
) -> List[str]:
    if not available_variants:
        raise ValueError("No function-logit variants available in cache.")
    default_variant = primary_variant or available_variants[0]
    if not raw:
        return [default_variant]
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        return [default_variant]
    if any(part.lower() == "all" for part in parts):
        return list(available_variants)
    if any(part.lower() == "primary" for part in parts):
        return [default_variant]
    selected: List[str] = []
    missing: List[str] = []
    for part in parts:
        if part in available_variants:
            if part not in selected:
                selected.append(part)
        else:
            missing.append(part)
    if missing:
        raise ValueError(
            f"Unknown variants requested: {', '.join(missing)}. "
            f"Available: {', '.join(available_variants)}"
        )
    return selected


def resolve_test_variants(
    test_variant_options: Optional[str],
    available_variants: Sequence[str],
    primary_variant: Optional[str],
) -> List[str]:
    if not test_variant_options:
        return []
    return parse_variant_options(test_variant_options, available_variants, primary_variant)


def iter_variant_pairs(
    train_variants: Sequence[str],
    explicit_test_variants: Sequence[str],
    cross_variant_matrix: bool,
    eval_test_set: bool,
) -> List[Tuple[str, str]]:
    train_list = list(train_variants)
    if not train_list:
        return []
    if not eval_test_set:
        return [(variant, variant) for variant in train_list]
    if explicit_test_variants:
        test_list = list(explicit_test_variants)
    elif cross_variant_matrix:
        test_list = list(train_list)
    else:
        test_list = []
    if not test_list:
        return [(variant, variant) for variant in train_list]
    return [(train_variant, test_variant) for train_variant in train_list for test_variant in test_list]


def parse_feature_sets(raw: str) -> List[str]:
    valid = {"function", "concat"}
    parts = [part.strip().lower() for part in str(raw).split(",") if part.strip()]
    if not parts:
        return ["function"]
    selected: List[str] = []
    invalid: List[str] = []
    for part in parts:
        if part in valid:
            if part not in selected:
                selected.append(part)
        else:
            invalid.append(part)
    if invalid:
        raise ValueError(
            f"Invalid --feature_sets value(s): {', '.join(invalid)}. "
            "Choices: function,concat."
        )
    return selected


def should_run_concat_for_pair(
    train_variant: str,
    test_variant: str,
    primary_variant: Optional[str],
    concat_scope: str,
) -> bool:
    if concat_scope == "all_pairs":
        return True
    if concat_scope == "train_primary":
        return primary_variant is not None and train_variant == primary_variant
    if concat_scope == "primary_pair":
        return (
            primary_variant is not None
            and train_variant == primary_variant
            and test_variant == primary_variant
        )
    raise ValueError(f"Unsupported concat scope: {concat_scope}")


def sanitize_tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def build_run_id(
    *,
    feature_set: str,
    train_variant: str,
    test_variant: str,
    acceptor_label_type: str,
    structure_variant: Optional[str] = None,
) -> str:
    parts = [f"feat-{feature_set}", f"train-{train_variant}"]
    if test_variant != train_variant:
        parts.append(f"test-{test_variant}")
    if structure_variant:
        parts.append(f"struct-{structure_variant}")
    if acceptor_label_type != "class":
        parts.append(f"acceptor-{acceptor_label_type}")
    return sanitize_tag("__".join(parts))
