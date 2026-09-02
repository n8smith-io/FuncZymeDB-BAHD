"""Reference-derived sequence and structure QC for the BAHD collection.

The characterized BAHDs are the biological reference population for these
descriptive gates. The reference tail quantile defines a central empirical
length envelope, a lower global-confidence bound, and an upper local
low-confidence-burden bound without assuming a parametric distribution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


LOW_PLDDT_CUTOFF = 0.70
DEFAULT_TAIL_QUANTILE = 0.025
QUANTILES = (
    0.0,
    0.01,
    0.025,
    0.05,
    0.25,
    0.5,
    0.75,
    0.95,
    0.975,
    0.99,
    1.0,
)


def read_fasta(path: Path) -> dict[str, str]:
    """Read an ID-keyed FASTA and reject duplicate identifiers."""
    records: dict[str, str] = {}
    current = ""
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line.startswith(">"):
            current = line[1:].split()[0]
            if not current:
                raise ValueError(f"Empty FASTA identifier at {path}:{line_number}")
            if current in records:
                raise ValueError(f"Duplicate FASTA identifier {current!r} in {path}")
            records[current] = ""
        elif current:
            records[current] += line.strip().upper()
    return records


def confidence_record(structures: Path, digest: str) -> dict:
    """Load a folded-sequence confidence record from either returned store."""
    if not digest:
        return {}
    for store in ("folded_esmfold2", "folded_esmfold2-fast"):
        path = structures / store / digest[:2] / digest / "confidence.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def finite_float(value: object) -> float | None:
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def sequence_qc_metrics(
    sequence: str,
    confidence: Mapping[str, object],
    *,
    low_plddt_cutoff: float = LOW_PLDDT_CUTOFF,
) -> dict[str, float | int | None]:
    """Return length, mean pLDDT, and the low-confidence residue fraction."""
    per_residue = np.asarray(confidence.get("plddt_per_residue", []), dtype=float)
    per_residue = per_residue[np.isfinite(per_residue)]
    mean_plddt = finite_float(confidence.get("plddt_mean"))
    low_fraction = (
        float(np.mean(per_residue < low_plddt_cutoff)) if per_residue.size else None
    )
    return {
        "sequence_length": len(sequence),
        "mean_plddt": mean_plddt,
        "low_plddt_fraction": low_fraction,
    }


def load_population_metrics(
    sequences: Mapping[str, str],
    manifest: Mapping[str, object],
    structures: Path,
    *,
    low_plddt_cutoff: float = LOW_PLDDT_CUTOFF,
) -> tuple[dict[str, dict[str, float | int | None]], list[str]]:
    """Join sequences to the structure store and report missing confidence IDs."""
    id_to_hash = manifest.get("id_to_hash") or {}
    if not isinstance(id_to_hash, Mapping):
        raise ValueError("Fold manifest id_to_hash must be a mapping.")
    rows: dict[str, dict[str, float | int | None]] = {}
    missing: list[str] = []
    for fasta_id, sequence in sequences.items():
        digest = str(id_to_hash.get(fasta_id, ""))
        confidence = confidence_record(structures, digest)
        metrics = sequence_qc_metrics(
            sequence, confidence, low_plddt_cutoff=low_plddt_cutoff
        )
        rows[fasta_id] = metrics
        if metrics["mean_plddt"] is None or metrics["low_plddt_fraction"] is None:
            missing.append(fasta_id)
    return rows, missing


def metric_values(
    rows: Mapping[str, Mapping[str, float | int | None]], key: str
) -> np.ndarray:
    values = [row.get(key) for row in rows.values()]
    return np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(value)],
        dtype=float,
    )


def quantile_summary(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        raise ValueError("Cannot summarize an empty metric.")
    quantiles = np.quantile(array, QUANTILES)
    result: dict[str, float | int] = {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
    }
    for q, value in zip(QUANTILES, quantiles, strict=True):
        label = "min" if q == 0 else "max" if q == 1 else f"q{q:g}"
        result[label] = float(value)
    return result


def derive_reference_thresholds(
    rows: Mapping[str, Mapping[str, float | int | None]],
    *,
    tail_quantile: float = DEFAULT_TAIL_QUANTILE,
) -> dict[str, float | int]:
    """Derive empirical QC bounds from characterized BAHDs.

    Length uses the central empirical interval. Mean pLDDT uses only its lower
    bound because unusually high confidence is not a QC failure; local
    low-confidence burden analogously uses only its upper bound. Length
    boundaries are rounded outwards so an integer sequence exactly at a
    reference quantile is not lost to interpolation. At ``tail_quantile=0``
    these reduce to the complete observed characterized ranges.
    """
    if not 0 <= tail_quantile < 0.5:
        raise ValueError("tail_quantile must be in [0, 0.5).")
    lengths = metric_values(rows, "sequence_length")
    means = metric_values(rows, "mean_plddt")
    low_fractions = metric_values(rows, "low_plddt_fraction")
    if not lengths.size or not means.size or not low_fractions.size:
        raise ValueError("Reference thresholds require length and structure metrics.")
    return {
        "min_length": int(math.floor(np.quantile(lengths, tail_quantile))),
        "max_length": int(math.ceil(np.quantile(lengths, 1 - tail_quantile))),
        "min_plddt": float(np.quantile(means, tail_quantile)),
        "max_low_plddt_fraction": float(
            np.quantile(low_fractions, 1 - tail_quantile)
        ),
        "tail_quantile": float(tail_quantile),
    }


def population_summary(
    rows: Mapping[str, Mapping[str, float | int | None]],
) -> dict[str, object]:
    """Summarize the three descriptive QC metrics for a population."""
    return {
        "n_sequences": len(rows),
        "n_with_structure": int(metric_values(rows, "mean_plddt").size),
        "metrics": {
            key: quantile_summary(metric_values(rows, key))
            for key in ("sequence_length", "mean_plddt", "low_plddt_fraction")
        },
    }
