#!/usr/bin/env python3
"""Rank high-confidence predictions from the selected method in charless OGs.

Purpose: select uncharacterized BAHD sequences to put forward for experimental
assay. The selected prediction method may be a learned model or an accepted
baseline. Its input must expose a declared confidence scale; probability
thresholds are valid only for cross-fitted calibrated probabilities.

The default workflow:

1. Retains uncharacterized BAHDs assigned to an orthogroup with no
   characterized members.
2. Retains top acceptor-class and top donor confidence strictly greater than
   their independently configurable thresholds (both default to 0.9).
3. Searches every retained sequence against all characterized BAHDs with
   MMseqs2.
4. Applies the pinned project-wide MMseqs2 <70%-PID novelty gate.
5. Ranks one representative per OG first, prioritizing deeper/broader narrowest
   common lineage, then joint prediction confidence, acceptor margin, OG species
   breadth, and novelty. Lineage depth is a conservation/portfolio criterion,
   not independent evidence that the predicted function is correct.
6. Writes a compact ranked candidate TSV and a separate, deduplicated
   acceptor-class chemistry TSV.

Example:
    conda run -n fz python code/ml/prediction/filter_unchar_funcpred_candidates.py \
      --mode selected_method \
      --prediction-method esmc600m-logistic \
      --prediction-artifact-hash SHA256 \
      --score-semantics calibrated_probability
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from Bio import SeqIO

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from similarity import PID_PARAMS, pairwise_alignment_evidence  # noqa: E402


DEFAULT_PREDICTIONS = Path(
    "data/ml/prediction/selected_method_reference.sequence_summary.tsv"
)
DEFAULT_ORTHOLOGY_DB = Path("data/orthology/BAHDv8_OG.json")
DEFAULT_DATABASE = Path("data/database/BAHDv8.pfam.og.struct.json")
DEFAULT_UNCHAR_FASTA = Path("data/orthology/blast_db_all_bahd/unchar_BAHD.fa")
DEFAULT_CHARACTERIZED_FASTA = Path("data/database/BAHDv8.pfam.fa")
DEFAULT_OUTPUT = Path(
    "assay_candidates/unchar_BAHD_charless_og_selected_method_candidates.tsv"
)
DEFAULT_CHEMISTRY_OUTPUT = Path(
    "assay_candidates/unchar_BAHD_acceptor_class_chemistry.tsv"
)
DEFAULT_IDENTITY_CACHE = Path(
    "assay_candidates/cache/"
    "unchar_BAHD_nearest_characterized_pinned_mmseqs_identity.tsv"
)

MISSING_TEXT = {"", "NA", "N/A", "NAN", "NONE", "NULL"}
REQUIRED_PREDICTION_COLUMNS = {
    "fasta_id",
    "mode_alias",
    "species",
    "species_code",
    "top1_acceptor_class",
    "top1_acceptor_class_probability",
    "top3_acceptor_classes",
    "top3_acceptor_class_probabilities",
    "top1_donor",
    "top1_donor_probability",
}
IDENTITY_CACHE_COLUMNS = {
    "fasta_id",
    "query_sequence_sha256",
    "characterized_fasta_sha256",
    "identity_method",
    "closest_characterized_bahd",
    "closest_characterized_percent_identity",
    "closest_characterized_query_coverage",
    "closest_characterized_target_coverage",
    "closest_characterized_bitscore",
    "pairwise_alignment_length",
}
# Preserve the project's existing cladeN -> taxonomy Level N convention while
# extending the ordered integer scale to the classical ranks below clade1.
LINEAGE_LEVEL_TO_INT = {
    "species": -3,
    "genus": -2,
    "family": -1,
    "order": 0,
    **{f"clade{level}": level for level in range(1, 9)},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
        help=(
            "Normalized selected-method sequence-summary TSV; learned and "
            f"baseline outputs use the same schema (default: {DEFAULT_PREDICTIONS})."
        ),
    )
    parser.add_argument(
        "--orthology-db",
        type=Path,
        default=DEFAULT_ORTHOLOGY_DB,
        help=f"Orthology JSON (default: {DEFAULT_ORTHOLOGY_DB}).",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE,
        help=f"FuncZymeDB JSON with compound annotations (default: {DEFAULT_DATABASE}).",
    )
    parser.add_argument(
        "--unchar-fasta",
        type=Path,
        default=DEFAULT_UNCHAR_FASTA,
        help=f"Uncharacterized BAHD FASTA (default: {DEFAULT_UNCHAR_FASTA}).",
    )
    parser.add_argument(
        "--characterized-fasta",
        type=Path,
        default=DEFAULT_CHARACTERIZED_FASTA,
        help=f"Characterized BAHD FASTA (default: {DEFAULT_CHARACTERIZED_FASTA}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Compact ranked candidate TSV (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--chemistry-output",
        type=Path,
        default=DEFAULT_CHEMISTRY_OUTPUT,
        help=f"One-row-per-acceptor-class chemistry TSV (default: {DEFAULT_CHEMISTRY_OUTPUT}).",
    )
    parser.add_argument(
        "--identity-cache",
        type=Path,
        default=DEFAULT_IDENTITY_CACHE,
        help=(
            "Reusable nearest-characterized pinned-MMseqs2 identity cache "
            f"(default: {DEFAULT_IDENTITY_CACHE})."
        ),
    )
    parser.add_argument(
        "--mode",
        required=True,
        help=(
            "Required mode_alias in the normalized selected-method prediction "
            "table."
        ),
    )
    parser.add_argument(
        "--prediction-method",
        required=True,
        help=(
            "Human-readable selected method written to every output row; may "
            "name a learned model or baseline."
        ),
    )
    parser.add_argument(
        "--prediction-artifact-hash",
        required=True,
        help="Hash of the locked prediction artifact or method specification.",
    )
    parser.add_argument(
        "--method-complexity-tier",
        type=int,
        default=None,
        help=(
            "Deprecated provenance field for pre-amendment outputs; it has no "
            "selection or candidate-ranking authority."
        ),
    )
    parser.add_argument(
        "--score-semantics",
        required=True,
        choices=(
            "calibrated_probability",
            "similarity_fraction",
            "neighbor_vote_fraction",
            "other_declared_0_1_confidence",
        ),
        help="Meaning of the 0-1 confidence values used for ranking.",
    )
    parser.add_argument(
        "--acceptor-probability-threshold",
        "--acceptor-confidence-threshold",
        dest="acceptor_probability_threshold",
        type=float,
        default=0.9,
        help=(
            "Retain acceptor confidence strictly greater than this value unless "
            "--include-below-threshold is set (default: 0.9)."
        ),
    )
    parser.add_argument(
        "--donor-probability-threshold",
        "--donor-confidence-threshold",
        dest="donor_probability_threshold",
        type=float,
        default=0.9,
        help=(
            "Retain top donor confidence strictly greater than this value "
            "(default: 0.9)."
        ),
    )
    parser.add_argument(
        "--include-below-threshold",
        action="store_true",
        help=(
            "Bypass the acceptor probability threshold. The independent donor "
            "threshold and all other filters still apply."
        ),
    )
    parser.add_argument(
        "--min-unique-acceptor-compounds",
        type=int,
        default=0,
        help=(
            "Optionally require this many unique acceptors in the predicted "
            "class (default: 0, no chemistry filter)."
        ),
    )
    parser.add_argument(
        "--min-og-lineage-depth",
        type=int,
        default=1,
        help=(
            "Minimum narrowest-common-lineage depth on the ordered scale "
            "species=-3, genus=-2, family=-1, order=0, clade1=1 ... clade8=8. "
            "The default retains clade-level OGs; ranking favors greater depth."
        ),
    )
    parser.add_argument(
        "--max-characterized-pid",
        type=float,
        default=70.0,
        help=(
            "Strict upper PID ceiling to every characterized BAHD under the "
            "pinned MMseqs2 definition (default: 70.0)."
        ),
    )
    parser.add_argument(
        "--nearest-hit-candidates",
        type=int,
        default=1000,
        help=(
            "Deprecated compatibility option. Candidate novelty always uses an "
            "exhaustive-enough pinned MMseqs2 search."
        ),
    )
    parser.add_argument(
        "--mmseqs-sensitivity",
        type=float,
        default=7.5,
        help="Must match the pinned project sensitivity of 7.5.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="MMseqs2 threads (default: 1).",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.upper() in MISSING_TEXT else text


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fasta(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"FASTA not found: {path}")
    records: dict[str, str] = {}
    for record in SeqIO.parse(path, "fasta"):
        sequence_id = str(record.id).strip()
        sequence = "".join(str(record.seq).split()).upper()
        if sequence_id in records:
            raise ValueError(f"Duplicate FASTA ID {sequence_id!r} in {path}")
        if sequence_id and sequence:
            records[sequence_id] = sequence
    if not records:
        raise ValueError(f"No sequences found in FASTA: {path}")
    return records


def chemical_identity(compound_name: str, compound: dict[str, Any]) -> str:
    smiles = clean_text(compound.get("smiles"))
    if smiles:
        return f"SMILES:{smiles}"
    return f"NAME:{compound_name.casefold()}"


def build_acceptor_class_lookup(
    database: dict[str, Any],
) -> dict[str, dict[str, object]]:
    """Map NPClassifier labels to deduplicated chemical annotations."""
    compounds = database.get("compounds")
    if not isinstance(compounds, dict):
        raise ValueError("FuncZymeDB JSON is missing a 'compounds' object")

    members: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    record_counts: dict[str, int] = defaultdict(int)
    for raw_name, raw_record in compounds.items():
        if not isinstance(raw_record, dict) or raw_record.get("is_acceptor") is not True:
            continue
        name = clean_text(raw_record.get("canonical_name")) or clean_text(raw_name)
        if not name:
            continue
        npclassifier = raw_record.get("npclassifier") or {}
        if not isinstance(npclassifier, dict):
            continue
        labels = {
            clean_text(label)
            for label in (npclassifier.get("class_results") or [])
            if clean_text(label)
        }
        identity = chemical_identity(name, raw_record)
        chemical = {
            "name": name,
            "pubchem_id": clean_text(raw_record.get("pubchem_id")),
            "inchi_key": clean_text(raw_record.get("inchi_key")),
            "smiles": clean_text(raw_record.get("smiles")),
        }
        for label in labels:
            record_counts[label] += 1
            current = members[label].get(identity)
            if current is None or name.casefold() < current["name"].casefold():
                members[label][identity] = chemical

    lookup: dict[str, dict[str, object]] = {}
    for label in set(members) | set(record_counts):
        chemicals = sorted(members[label].values(), key=lambda row: row["name"].casefold())
        lookup[label] = {
            "acceptor_class": label,
            "acceptor_compound_records": record_counts[label],
            "unique_acceptor_compounds": len(chemicals),
            "acceptor_compound_names": " | ".join(row["name"] for row in chemicals),
            "acceptor_compound_pubchem_ids": " | ".join(
                row["pubchem_id"] or "NA" for row in chemicals
            ),
            "acceptor_compound_inchi_keys": " | ".join(
                row["inchi_key"] or "NA" for row in chemicals
            ),
            "acceptor_compound_smiles": " | ".join(
                row["smiles"] or "NA" for row in chemicals
            ),
        }
    return lookup


def build_characterized_label_lookup(
    database: dict[str, Any],
) -> dict[str, dict[str, set[str]]]:
    """Collect known acceptor-class and donor labels by characterized FASTA ID."""
    enzymes = database.get("enzymes")
    compounds = database.get("compounds")
    if not isinstance(enzymes, dict) or not isinstance(compounds, dict):
        raise ValueError("FuncZymeDB JSON requires 'enzymes' and 'compounds' objects")

    lookup: dict[str, dict[str, set[str]]] = {}
    for enzyme_id, enzyme in enzymes.items():
        if not isinstance(enzyme, dict):
            continue
        fasta_id = clean_text(enzyme.get("fasta_id")) or clean_text(enzyme_id)
        if not fasta_id:
            continue
        labels = lookup.setdefault(
            fasta_id,
            {"acceptor_class": set(), "donor": set()},
        )
        for compound_name in enzyme.get("associated_compounds") or []:
            compound = compounds.get(compound_name) or {}
            if not isinstance(compound, dict):
                continue
            if compound.get("is_acceptor") is True:
                npclassifier = compound.get("npclassifier") or {}
                labels["acceptor_class"].update(
                    clean_text(label)
                    for label in (npclassifier.get("class_results") or [])
                    if clean_text(label)
                )
            if compound.get("is_donor") is True:
                if compound.get("aromatic") is True:
                    labels["donor"].add("aromatic")
                if compound.get("aliphatic") is True:
                    labels["donor"].add("aliphatic")
    return lookup


def load_predictions(path: Path, mode: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction TSV not found: {path}")
    predictions = pd.read_csv(path, sep="\t")
    missing = sorted(REQUIRED_PREDICTION_COLUMNS - set(predictions.columns))
    if missing:
        raise ValueError(
            f"Prediction TSV is missing required columns: {', '.join(missing)}"
        )
    predictions = predictions.loc[
        predictions["mode_alias"].astype(str) == str(mode)
    ].copy()
    if predictions.empty:
        raise ValueError(f"No prediction rows have mode_alias={mode!r}")
    predictions["fasta_id"] = predictions["fasta_id"].astype(str)
    if predictions["fasta_id"].duplicated().any():
        examples = ", ".join(
            predictions.loc[
                predictions["fasta_id"].duplicated(keep=False), "fasta_id"
            ].drop_duplicates().head(5)
        )
        raise ValueError(f"Duplicate prediction IDs for mode {mode!r}: {examples}")
    predictions["top1_acceptor_class_probability"] = pd.to_numeric(
        predictions["top1_acceptor_class_probability"], errors="coerce"
    )
    predictions["top1_donor_probability"] = pd.to_numeric(
        predictions["top1_donor_probability"], errors="coerce"
    )
    return predictions


def select_candidates(
    predictions: pd.DataFrame,
    orthology_db: dict[str, Any],
    class_lookup: dict[str, dict[str, object]],
    threshold: float,
    donor_threshold: float,
    include_below_threshold: bool,
    min_unique_compounds: int,
    min_lineage_depth: int = 1,
) -> tuple[pd.DataFrame, dict[str, int]]:
    og_map = orthology_db.get("og_map")
    orthogroups = orthology_db.get("orthogroups")
    if not isinstance(og_map, dict) or not isinstance(orthogroups, dict):
        raise ValueError("Orthology JSON requires 'og_map' and 'orthogroups' objects")

    sequence_to_og = {
        str(sequence_id).strip(): clean_text(mapping.get("OG"))
        for sequence_id, mapping in og_map.items()
        if isinstance(mapping, dict) and clean_text(mapping.get("OG"))
    }
    selected = predictions.copy()
    selected["orthogroup"] = selected["fasta_id"].map(sequence_to_og)
    og_to_narrowest_lineage: dict[str, str] = {}
    og_to_lineage_level: dict[str, str] = {}
    og_to_lineage_depth: dict[str, int] = {}
    og_to_uncharacterized_count: dict[str, int] = {}
    og_to_species_count: dict[str, int] = {}
    for og_id, entry in orthogroups.items():
        if not isinstance(entry, dict):
            continue
        lineage = clean_text(entry.get("narrowest_common_lineage"))
        lineages = entry.get("lineages") or {}
        matching_levels = [
            level
            for level in LINEAGE_LEVEL_TO_INT
            if lineage in (lineages.get(level) or [])
        ]
        if lineage and not matching_levels:
            raise ValueError(
                f"Narrowest lineage {lineage!r} for {og_id} was not found "
                "in its lineage levels"
            )
        if lineage:
            lineage_level = matching_levels[0]
            level_int = LINEAGE_LEVEL_TO_INT[lineage_level]
            og_to_narrowest_lineage[str(og_id)] = lineage
            og_to_lineage_level[str(og_id)] = lineage_level
            og_to_lineage_depth[str(og_id)] = level_int
        og_to_uncharacterized_count[str(og_id)] = len(entry.get("unchar_enz") or [])
        og_to_species_count[str(og_id)] = len(entry.get("species") or [])
    selected["og_narrowest_common_lineage"] = selected["orthogroup"].map(
        og_to_narrowest_lineage
    )
    selected["og_narrowest_common_lineage_level"] = selected["orthogroup"].map(
        og_to_lineage_level
    )
    selected["og_lineage_depth"] = selected["orthogroup"].map(
        og_to_lineage_depth
    )
    # Backward-compatible display field retained without packing the depth into
    # an opaque ``lineage|integer`` string.
    selected["og_narrowest_lineage"] = selected[
        "og_narrowest_common_lineage"
    ]
    selected["n_uncharacterized_og_members"] = selected["orthogroup"].map(
        og_to_uncharacterized_count
    )
    selected["n_og_species"] = selected["orthogroup"].map(og_to_species_count)
    selected["n_characterized_og_members"] = selected["orthogroup"].map(
        lambda og_id: len(
            (orthogroups.get(clean_text(og_id)) or {}).get("char_enz") or []
        )
    )
    assigned_count = int(selected["orthogroup"].notna().sum())
    selected = selected.loc[
        selected["orthogroup"].notna()
        & (selected["n_characterized_og_members"] == 0)
    ].copy()
    charless_count = len(selected)
    selected = selected.loc[
        selected["og_lineage_depth"].notna()
        & (selected["og_lineage_depth"] >= min_lineage_depth)
    ].copy()
    clade_level_count = len(selected)

    selected["above_acceptor_probability_threshold"] = (
        selected["top1_acceptor_class_probability"] > threshold
    )
    above_threshold_count = int(
        selected["above_acceptor_probability_threshold"].sum()
    )
    if not include_below_threshold:
        selected = selected.loc[
            selected["above_acceptor_probability_threshold"]
        ].copy()
    selected["above_donor_probability_threshold"] = (
        selected["top1_donor_probability"] > donor_threshold
    )
    selected = selected.loc[
        selected["above_donor_probability_threshold"]
    ].copy()
    donor_threshold_count = len(selected)

    selected["_unique_acceptor_compounds"] = selected[
        "top1_acceptor_class"
    ].map(
        lambda label: int(
            class_lookup.get(clean_text(label), {}).get(
                "unique_acceptor_compounds", 0
            )
        )
    )
    if min_unique_compounds:
        selected = selected.loc[
            selected["_unique_acceptor_compounds"] >= min_unique_compounds
        ].copy()

    counts = {
        "prediction_rows_for_mode": len(predictions),
        "assigned_to_orthogroup": assigned_count,
        "in_og_without_characterized_members": charless_count,
        "at_or_above_min_lineage_depth": clade_level_count,
        "min_lineage_depth": min_lineage_depth,
        "eligible_above_probability_threshold": above_threshold_count,
        "eligible_after_donor_probability_threshold": donor_threshold_count,
        "selected_for_alignment": len(selected),
    }
    return selected, counts


def load_valid_identity_cache(
    path: Path,
    query_sequences: dict[str, str],
    characterized_fasta_sha256: str,
    identity_method: str,
) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}
    cache = pd.read_csv(path, sep="\t", dtype={"fasta_id": str})
    if not IDENTITY_CACHE_COLUMNS.issubset(cache.columns):
        return {}

    valid: dict[str, dict[str, object]] = {}
    for row in cache.to_dict(orient="records"):
        query_id = clean_text(row.get("fasta_id"))
        sequence = query_sequences.get(query_id)
        if not sequence:
            continue
        if clean_text(row.get("characterized_fasta_sha256")) != characterized_fasta_sha256:
            continue
        if clean_text(row.get("identity_method")) != identity_method:
            continue
        if clean_text(row.get("query_sequence_sha256")) != sha256_text(sequence):
            continue
        valid[query_id] = row
    return valid


def calculate_missing_identities(
    query_ids: list[str],
    query_sequences: dict[str, str],
    characterized_sequences: dict[str, str],
    characterized_fasta_sha256: str,
    identity_method: str,
    threads: int,
) -> list[dict[str, object]]:
    if not query_ids:
        return []
    print(
        f"Searching {len(query_ids)} candidate sequences against "
        f"{len(characterized_sequences)} characterized BAHDs...",
        flush=True,
    )
    queries = {query_id: query_sequences[query_id] for query_id in query_ids}
    evidence = pairwise_alignment_evidence(
        queries,
        characterized_sequences,
        max_seqs=max(int(PID_PARAMS["max_seqs"]), len(characterized_sequences) + 1),
        threads=threads,
    )
    rows: list[dict[str, object]] = []
    for index, query_id in enumerate(query_ids, start=1):
        hits = sorted(
            (
                (float(row["identity"]), target_id, row)
                for (query, target_id), row in evidence.items()
                if query == query_id
            ),
            key=lambda item: (-item[0], item[1]),
        )
        if hits:
            best_identity, best_target, best_evidence = hits[0]
        else:
            best_identity, best_target, best_evidence = 0.0, "", {}
        rows.append(
            {
                "fasta_id": query_id,
                "query_sequence_sha256": sha256_text(query_sequences[query_id]),
                "characterized_fasta_sha256": characterized_fasta_sha256,
                "identity_method": identity_method,
                "closest_characterized_bahd": best_target,
                "closest_characterized_percent_identity": 100.0 * best_identity,
                "closest_characterized_query_coverage": best_evidence.get(
                    "query_coverage", ""
                ),
                "closest_characterized_target_coverage": best_evidence.get(
                    "target_coverage", ""
                ),
                "closest_characterized_bitscore": best_evidence.get("bitscore", ""),
                "pairwise_alignment_length": best_evidence.get(
                    "alignment_length", ""
                ),
            }
        )
        if index % 250 == 0 or index == len(query_ids):
            print(
                f"Scored pinned MMseqs2 identity for {index}/{len(query_ids)} candidates.",
                flush=True,
            )
    return rows


def update_identity_cache(
    path: Path,
    valid_cache: dict[str, dict[str, object]],
    new_rows: list[dict[str, object]],
) -> pd.DataFrame:
    combined = {**valid_cache}
    combined.update({str(row["fasta_id"]): row for row in new_rows})
    cache = pd.DataFrame(combined.values())
    if not cache.empty:
        cache = cache.sort_values("fasta_id")
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.to_csv(path, sep="\t", index=False)
    return cache


def format_four_significant_figures(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):#.4g}"


def split_pipe_values(value: object) -> list[str]:
    return [
        cleaned
        for part in clean_text(value).split("|")
        if (cleaned := part.strip())
    ]


def add_ranked_prediction_columns(selected: pd.DataFrame) -> pd.DataFrame:
    """Expand packed top-three acceptor fields into explicit columns."""
    selected = selected.copy()
    acceptor_labels = selected["top3_acceptor_classes"].map(split_pipe_values)
    acceptor_probabilities = selected[
        "top3_acceptor_class_probabilities"
    ].map(split_pipe_values)
    bad = selected.loc[
        (acceptor_labels.map(len) < 3) | (acceptor_probabilities.map(len) < 3),
        "fasta_id",
    ]
    if not bad.empty:
        examples = ", ".join(bad.head(5))
        raise ValueError(f"Fewer than three acceptor predictions for: {examples}")

    selected["top2_acceptor_class"] = acceptor_labels.map(lambda values: values[1])
    selected["top3_acceptor_class"] = acceptor_labels.map(lambda values: values[2])
    selected["top2_acceptor_probability"] = acceptor_probabilities.map(
        lambda values: float(values[1])
    )
    selected["top3_acceptor_probability"] = acceptor_probabilities.map(
        lambda values: float(values[2])
    )
    return selected


def rank_candidate_rows(
    output: pd.DataFrame,
    *,
    max_characterized_pid: float,
    prediction_method: str,
    prediction_artifact_hash: str,
    method_complexity_tier: int | None,
    score_semantics: str,
) -> pd.DataFrame:
    """Apply the transparent, lexicographic assay-candidate ranking policy.

    Confidence thresholds are applied upstream. Here we enforce the pinned PID
    novelty ceiling, rank the best remaining sequence within each OG, then put
    one representative from every OG before second representatives. Among rows
    at the same within-OG rank, broader/deeper lineage conservation comes first,
    followed by confidence, acceptor margin, species breadth, OG size, and
    sequence novelty. No opaque weighted score is optimized.
    """

    ranked = output.copy()
    ranked["prediction_method"] = prediction_method
    ranked["prediction_artifact_hash"] = prediction_artifact_hash
    if method_complexity_tier is not None:
        # Backward-compatible provenance only. This column is not part of any
        # eligibility filter or sort key and is omitted from new outputs.
        ranked["method_complexity_tier"] = method_complexity_tier
    ranked["prediction_score_semantics"] = score_semantics
    ranked["top1_acceptor_confidence"] = pd.to_numeric(
        ranked["top1_acceptor_class_probability"], errors="coerce"
    )
    ranked["top1_donor_confidence"] = pd.to_numeric(
        ranked["top1_donor_probability"], errors="coerce"
    )
    ranked["top2_acceptor_confidence"] = pd.to_numeric(
        ranked["top2_acceptor_probability"], errors="coerce"
    )
    ranked["joint_prediction_confidence"] = ranked[
        ["top1_acceptor_confidence", "top1_donor_confidence"]
    ].min(axis=1)
    ranked["acceptor_top1_top2_margin"] = (
        ranked["top1_acceptor_confidence"]
        - ranked["top2_acceptor_confidence"]
    )
    ranked["closest_characterized_percent_identity"] = pd.to_numeric(
        ranked["closest_characterized_percent_identity"], errors="coerce"
    )
    ranked["passes_characterized_pid_ceiling"] = (
        ranked["closest_characterized_percent_identity"] < max_characterized_pid
    )
    ranked = ranked.loc[ranked["passes_characterized_pid_ceiling"]].copy()

    within_order = ranked.sort_values(
        [
            "orthogroup",
            "joint_prediction_confidence",
            "acceptor_top1_top2_margin",
            "n_og_species",
            "closest_characterized_percent_identity",
            "fasta_id",
        ],
        ascending=[True, False, False, False, True, True],
        na_position="last",
        kind="mergesort",
    )
    within_rank = within_order.groupby("orthogroup", sort=False).cumcount() + 1
    ranked.loc[within_order.index, "within_og_rank"] = within_rank.astype(int)
    ranked["within_og_rank"] = ranked["within_og_rank"].astype(int)
    ranked["is_top_ranked_in_og"] = ranked["within_og_rank"] == 1

    ranked = ranked.sort_values(
        [
            "within_og_rank",
            "og_lineage_depth",
            "joint_prediction_confidence",
            "acceptor_top1_top2_margin",
            "n_og_species",
            "n_uncharacterized_og_members",
            "closest_characterized_percent_identity",
            "fasta_id",
        ],
        ascending=[True, False, False, False, False, False, True, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.insert(0, "candidate_rank", range(1, len(ranked) + 1))
    return ranked


def build_candidate_output(
    selected: pd.DataFrame,
    identity_cache: pd.DataFrame,
    characterized_labels: dict[str, dict[str, set[str]]],
    *,
    max_characterized_pid: float = 70.0,
    prediction_method: str = "FuncPred-AI",
    prediction_artifact_hash: str = "unspecified",
    method_complexity_tier: int | None = None,
    score_semantics: str = "calibrated_probability",
) -> pd.DataFrame:
    selected = add_ranked_prediction_columns(selected)
    identity_columns = [
        "fasta_id",
        "closest_characterized_bahd",
        "closest_characterized_percent_identity",
        "closest_characterized_query_coverage",
        "closest_characterized_target_coverage",
        "closest_characterized_bitscore",
        "pairwise_alignment_length",
    ]
    output = selected.merge(
        identity_cache[identity_columns],
        how="left",
        on="fasta_id",
        validate="one_to_one",
    )
    if output["closest_characterized_percent_identity"].isna().any():
        missing = ", ".join(
            output.loc[
                output["closest_characterized_percent_identity"].isna(), "fasta_id"
            ].head(5)
        )
        raise ValueError(f"Missing pairwise-identity results for: {missing}")

    def label_match(row: pd.Series, label_column: str, task: str) -> int:
        known = characterized_labels.get(
            clean_text(row["closest_characterized_bahd"]),
            {},
        ).get(task, set())
        return int(clean_text(row[label_column]) in known)

    output["top1_acceptor_label_match"] = output.apply(
        label_match,
        axis=1,
        args=("top1_acceptor_class", "acceptor_class"),
    )
    output["top2_acceptor_label_match"] = output.apply(
        label_match,
        axis=1,
        args=("top2_acceptor_class", "acceptor_class"),
    )
    output["top3_acceptor_label_match"] = output.apply(
        label_match,
        axis=1,
        args=("top3_acceptor_class", "acceptor_class"),
    )
    output["top1_donor_label_match"] = output.apply(
        label_match,
        axis=1,
        args=("top1_donor", "donor"),
    )
    output = rank_candidate_rows(
        output,
        max_characterized_pid=max_characterized_pid,
        prediction_method=prediction_method,
        prediction_artifact_hash=prediction_artifact_hash,
        method_complexity_tier=method_complexity_tier,
        score_semantics=score_semantics,
    )

    output["closest_characterized_percent_identity"] = output[
        "closest_characterized_percent_identity"
    ].map(lambda value: f"{float(value):.4g}")
    output["top1_acceptor_probability"] = output[
        "top1_acceptor_class_probability"
    ].map(format_four_significant_figures)
    output["top2_acceptor_probability"] = output[
        "top2_acceptor_probability"
    ].map(format_four_significant_figures)
    output["top3_acceptor_probability"] = output[
        "top3_acceptor_probability"
    ].map(format_four_significant_figures)
    output["top1_donor_probability"] = output[
        "top1_donor_probability"
    ].map(format_four_significant_figures)
    for column in (
        "top1_acceptor_confidence",
        "top2_acceptor_confidence",
        "top1_donor_confidence",
        "joint_prediction_confidence",
        "acceptor_top1_top2_margin",
    ):
        output[column] = output[column].map(format_four_significant_figures)

    columns = [
        "candidate_rank",
        "fasta_id",
        "species",
        "species_code",
        "prediction_method",
        "prediction_artifact_hash",
        "prediction_score_semantics",
        "orthogroup",
        "n_characterized_og_members",
        "n_uncharacterized_og_members",
        "n_og_species",
        "og_narrowest_common_lineage",
        "og_narrowest_common_lineage_level",
        "og_lineage_depth",
        "og_narrowest_lineage",
        "within_og_rank",
        "is_top_ranked_in_og",
        "closest_characterized_bahd",
        "closest_characterized_percent_identity",
        "passes_characterized_pid_ceiling",
        "closest_characterized_query_coverage",
        "closest_characterized_target_coverage",
        "closest_characterized_bitscore",
        "pairwise_alignment_length",
        "joint_prediction_confidence",
        "acceptor_top1_top2_margin",
        "top1_acceptor_class",
        "top1_acceptor_probability",
        "top1_acceptor_confidence",
        "top1_acceptor_label_match",
        "top2_acceptor_class",
        "top2_acceptor_probability",
        "top2_acceptor_confidence",
        "top2_acceptor_label_match",
        "top3_acceptor_class",
        "top3_acceptor_probability",
        "top3_acceptor_label_match",
        "top1_donor",
        "top1_donor_probability",
        "top1_donor_confidence",
        "top1_donor_label_match",
    ]
    if "method_complexity_tier" in output.columns:
        insert_at = columns.index("prediction_score_semantics")
        columns.insert(insert_at, "method_complexity_tier")
    return output[columns]


def build_chemistry_output(
    candidate_output: pd.DataFrame,
    class_lookup: dict[str, dict[str, object]],
) -> pd.DataFrame:
    labels = sorted(
        {
            clean_text(label)
            for column in (
                "top1_acceptor_class",
                "top2_acceptor_class",
                "top3_acceptor_class",
            )
            for label in candidate_output[column]
            if clean_text(label)
        },
        key=str.casefold,
    )
    rows = []
    for label in labels:
        annotation = class_lookup.get(label)
        if not annotation:
            raise ValueError(f"No chemistry annotation found for acceptor class {label!r}")
        rows.append(annotation)
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.acceptor_probability_threshold <= 1.0:
        raise ValueError("--acceptor-probability-threshold must be between 0 and 1")
    if not 0.0 <= args.donor_probability_threshold <= 1.0:
        raise ValueError("--donor-probability-threshold must be between 0 and 1")
    if args.min_unique_acceptor_compounds < 0:
        raise ValueError("--min-unique-acceptor-compounds must be non-negative")
    if args.method_complexity_tier is not None and args.method_complexity_tier < 1:
        raise ValueError("--method-complexity-tier must be at least 1")
    if not clean_text(args.prediction_artifact_hash):
        raise ValueError("--prediction-artifact-hash cannot be blank")
    if args.min_og_lineage_depth not in LINEAGE_LEVEL_TO_INT.values():
        raise ValueError("--min-og-lineage-depth must be between -3 and 8")
    if not 0.0 < args.max_characterized_pid <= 100.0:
        raise ValueError("--max-characterized-pid must be in (0, 100]")
    if args.nearest_hit_candidates < 1:
        raise ValueError("--nearest-hit-candidates must be at least 1")
    if args.mmseqs_sensitivity != float(PID_PARAMS["sensitivity"]):
        raise ValueError(
            "--mmseqs-sensitivity cannot differ from the pinned project value "
            f"{PID_PARAMS['sensitivity']}"
        )
    if args.threads < 1:
        raise ValueError("--threads must be at least 1")

    predictions = load_predictions(args.predictions, args.mode)
    orthology_db = load_json(args.orthology_db)
    database = load_json(args.database)
    class_lookup = build_acceptor_class_lookup(database)
    characterized_labels = build_characterized_label_lookup(database)
    selected, counts = select_candidates(
        predictions=predictions,
        orthology_db=orthology_db,
        class_lookup=class_lookup,
        threshold=args.acceptor_probability_threshold,
        donor_threshold=args.donor_probability_threshold,
        include_below_threshold=args.include_below_threshold,
        min_unique_compounds=args.min_unique_acceptor_compounds,
        min_lineage_depth=args.min_og_lineage_depth,
    )

    query_sequences = read_fasta(args.unchar_fasta)
    characterized_sequences = read_fasta(args.characterized_fasta)
    characterized_hash = sha256_file(args.characterized_fasta)
    identity_method = (
        "pinned_mmseqs2:"
        f"s={PID_PARAMS['sensitivity']},c={PID_PARAMS['coverage']},"
        f"cov_mode={PID_PARAMS['cov_mode']},alignment_mode="
        f"{PID_PARAMS['alignment_mode']}"
    )
    missing_query_ids = sorted(set(selected["fasta_id"]) - set(query_sequences))
    if missing_query_ids:
        examples = ", ".join(missing_query_ids[:5])
        raise ValueError(f"Selected IDs missing from uncharacterized FASTA: {examples}")

    valid_cache = load_valid_identity_cache(
        args.identity_cache,
        query_sequences,
        characterized_hash,
        identity_method,
    )
    selected_ids = selected["fasta_id"].tolist()
    missing_identity_ids = [
        query_id for query_id in selected_ids if query_id not in valid_cache
    ]
    new_identity_rows = calculate_missing_identities(
        query_ids=missing_identity_ids,
        query_sequences=query_sequences,
        characterized_sequences=characterized_sequences,
        characterized_fasta_sha256=characterized_hash,
        identity_method=identity_method,
        threads=args.threads,
    )
    identity_cache = update_identity_cache(
        args.identity_cache,
        valid_cache,
        new_identity_rows,
    )

    candidate_output = build_candidate_output(
        selected,
        identity_cache,
        characterized_labels,
        max_characterized_pid=args.max_characterized_pid,
        prediction_method=args.prediction_method,
        prediction_artifact_hash=args.prediction_artifact_hash,
        method_complexity_tier=args.method_complexity_tier,
        score_semantics=args.score_semantics,
    )
    counts["passed_pinned_pid_ceiling"] = len(candidate_output)
    chemistry_output = build_chemistry_output(candidate_output, class_lookup)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.chemistry_output.parent.mkdir(parents=True, exist_ok=True)
    candidate_output.to_csv(args.output, sep="\t", index=False)
    chemistry_output.to_csv(args.chemistry_output, sep="\t", index=False)

    print(f"Wrote {len(candidate_output)} filtered candidates to {args.output}")
    print(
        f"Wrote chemistry for {len(chemistry_output)} acceptor classes to "
        f"{args.chemistry_output}"
    )
    print(
        "Coverage: "
        f"{counts['prediction_rows_for_mode']} predictions; "
        f"{counts['assigned_to_orthogroup']} assigned to an OG; "
        f"{counts['in_og_without_characterized_members']} in an OG with no "
        "characterized members; "
        f"{counts['at_or_above_min_lineage_depth']} at lineage depth >= "
        f"{counts['min_lineage_depth']}; "
        f"{counts['eligible_above_probability_threshold']} eligible with "
        f"acceptor probability > {args.acceptor_probability_threshold:.7g}; "
        f"{counts['eligible_after_donor_probability_threshold']} also with "
        f"donor probability > {args.donor_probability_threshold:.7g}; "
        f"{counts['selected_for_alignment']} entered the novelty search; "
        f"{counts['passed_pinned_pid_ceiling']} had pinned PID < "
        f"{args.max_characterized_pid:g} and were ranked."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
