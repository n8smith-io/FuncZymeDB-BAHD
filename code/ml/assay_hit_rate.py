#!/usr/bin/env python3
"""Create and summarize the predeclared 10-enzyme FuncPred-AI assay matrix.

Each selected enzyme is tested against both donor types and all three ranked
acceptor-superclass substrate panels.  A result row is a panel-level call after
the laboratory's substrate-level controls and replicates have been adjudicated.
The summary intentionally excludes an enzyme whose 2 x 3 matrix is incomplete.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


DONOR_TYPES = ("aromatic", "aliphatic")
RANKS = (1, 2, 3)
TRUE_VALUES = {"1", "true", "yes", "hit", "positive"}
FALSE_VALUES = {"0", "false", "no", "miss", "negative"}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Iterable[Mapping[str, object]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _prediction_index(rows: Iterable[Mapping[str, str]]) -> dict[str, Mapping[str, str]]:
    indexed: dict[str, Mapping[str, str]] = {}
    required = {"fasta_id", "donor_1", *{f"acceptor_superclass_{rank}" for rank in RANKS}}
    for row in rows:
        missing = required - set(row)
        if missing:
            raise ValueError(f"Prediction table is missing columns: {sorted(missing)}")
        fasta_id = str(row["fasta_id"])
        if fasta_id in indexed:
            raise ValueError(f"Prediction table has duplicate fasta_id: {fasta_id}")
        indexed[fasta_id] = row
    return indexed


def build_assay_matrix(
    portfolio_rows: Iterable[Mapping[str, str]],
    prediction_rows: Iterable[Mapping[str, str]],
    *,
    expected_enzymes: int | None = 10,
) -> list[dict[str, object]]:
    """Return the complete 2 x 3 prospective design for every portfolio row."""
    predictions = _prediction_index(prediction_rows)
    selected = list(portfolio_rows)
    seen: set[str] = set()
    matrix: list[dict[str, object]] = []
    for enzyme_index, selected_row in enumerate(selected, 1):
        fasta_id = str(selected_row.get("fasta_id", ""))
        if not fasta_id:
            raise ValueError("Portfolio row is missing fasta_id")
        if fasta_id in seen:
            raise ValueError(f"Portfolio has duplicate fasta_id: {fasta_id}")
        seen.add(fasta_id)
        if fasta_id not in predictions:
            raise ValueError(f"No prediction row found for portfolio candidate {fasta_id}")
        prediction = predictions[fasta_id]
        top_donor = str(prediction["donor_1"])
        if top_donor not in DONOR_TYPES:
            raise ValueError(f"{fasta_id}: unrecognized donor_1 {top_donor!r}")
        for rank in RANKS:
            superclass = str(prediction[f"acceptor_superclass_{rank}"])
            if not superclass:
                raise ValueError(f"{fasta_id}: missing acceptor superclass rank {rank}")
            score = str(prediction.get(f"acceptor_superclass_{rank}_probability", ""))
            for donor in DONOR_TYPES:
                matrix.append(
                    {
                        "enzyme_index": enzyme_index,
                        "fasta_id": fasta_id,
                        "portfolio_stratum": selected_row.get("portfolio_stratum", ""),
                        "orthogroup": selected_row.get("orthogroup", ""),
                        "species": selected_row.get("species", ""),
                        "predicted_top_donor": top_donor,
                        "donor_tested": donor,
                        "is_predicted_top_donor": donor == top_donor,
                        "acceptor_superclass_rank": rank,
                        "predicted_acceptor_superclass": superclass,
                        "predicted_acceptor_superclass_score": score,
                        "assay_panel_id": f"{fasta_id}__{donor}__sc{rank}",
                        "prediction_status": "unvalidated_FuncPred_AI_hypothesis",
                    }
                )
    if expected_enzymes is not None and len(selected) != expected_enzymes:
        raise ValueError(
            f"Expected {expected_enzymes} selected enzymes, found {len(selected)}"
        )
    return matrix


def parse_activity(value: object) -> bool | None:
    normalized = str(value or "").strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    if not normalized:
        return None
    raise ValueError(
        "activity_detected must be blank or one of "
        f"{sorted(TRUE_VALUES | FALSE_VALUES)}; received {value!r}"
    )


def exact_binomial_interval(hits: int, total: int, *, alpha: float = 0.05) -> tuple[float | None, float | None]:
    """Clopper-Pearson interval, including the zero and all-hit boundaries."""
    if total == 0:
        return None, None
    try:
        from scipy.stats import beta
    except ImportError as exc:  # pragma: no cover - SciPy is a project dependency
        raise RuntimeError("SciPy is required for exact binomial confidence intervals") from exc
    lower = 0.0 if hits == 0 else float(beta.ppf(alpha / 2, hits, total - hits + 1))
    upper = 1.0 if hits == total else float(beta.ppf(1 - alpha / 2, hits + 1, total - hits))
    return lower, upper


def _rate(name: str, values: Sequence[bool]) -> dict[str, object]:
    hits = int(sum(values))
    total = len(values)
    lower, upper = exact_binomial_interval(hits, total)
    return {
        "readout": name,
        "hits": hits,
        "complete_enzymes": total,
        "proportion": None if not total else hits / total,
        "exact_95pct_lower": lower,
        "exact_95pct_upper": upper,
    }


def summarize_assay_matrix(rows: Iterable[Mapping[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Summarize complete matrices and list incomplete enzymes separately."""
    by_enzyme: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        fasta_id = str(row.get("fasta_id", ""))
        if not fasta_id:
            raise ValueError("Result row is missing fasta_id")
        by_enzyme[fasta_id].append(row)

    acceptor_hits: list[bool] = []
    donor_hits: list[bool] = []
    joint_hits: list[bool] = []
    incomplete: list[dict[str, object]] = []
    expected = {(donor, rank) for donor in DONOR_TYPES for rank in RANKS}
    for fasta_id, enzyme_rows in sorted(by_enzyme.items()):
        observed: dict[tuple[str, int], bool | None] = {}
        predicted_donors = {str(row.get("predicted_top_donor", "")) for row in enzyme_rows}
        if len(predicted_donors) != 1 or next(iter(predicted_donors)) not in DONOR_TYPES:
            raise ValueError(f"{fasta_id}: exactly one valid predicted_top_donor is required")
        predicted_donor = next(iter(predicted_donors))
        for row in enzyme_rows:
            donor = str(row.get("donor_tested", ""))
            try:
                rank = int(str(row.get("acceptor_superclass_rank", "")))
            except ValueError as exc:
                raise ValueError(f"{fasta_id}: invalid acceptor_superclass_rank") from exc
            key = (donor, rank)
            if key not in expected or key in observed:
                raise ValueError(f"{fasta_id}: invalid or duplicate donor/rank panel {key}")
            observed[key] = parse_activity(row.get("activity_detected"))
        incomplete_keys = sorted(key for key in expected if observed.get(key) is None)
        if incomplete_keys:
            incomplete.append(
                {
                    "fasta_id": fasta_id,
                    "missing_or_unadjudicated_panels": "|".join(
                        f"{donor}:rank{rank}" for donor, rank in incomplete_keys
                    ),
                    "n_complete_panels": sum(value is not None for value in observed.values()),
                    "n_required_panels": len(expected),
                }
            )
            continue
        active = {key for key, value in observed.items() if value}
        acceptor_hits.append(bool(active))
        donor_active = any(donor == predicted_donor for donor, _ in active)
        donor_hits.append(donor_active)
        joint_hits.append(donor_active)

    summary = [
        _rate("acceptor_superclass_hit_rate_at_3", acceptor_hits),
        _rate("donor_hit_rate_at_1", donor_hits),
        _rate("joint_donor_and_acceptor_superclass_hit_rate_at_3", joint_hits),
    ]
    return summary, incomplete


PLAN_COLUMNS = (
    "enzyme_index", "fasta_id", "portfolio_stratum", "orthogroup", "species",
    "predicted_top_donor", "donor_tested", "is_predicted_top_donor",
    "acceptor_superclass_rank", "predicted_acceptor_superclass",
    "predicted_acceptor_superclass_score", "assay_panel_id", "prediction_status",
)
RESULT_COLUMNS = (*PLAN_COLUMNS, "substrate_panel_members", "activity_detected", "assay_result_note")
SUMMARY_COLUMNS = ("readout", "hits", "complete_enzymes", "proportion", "exact_95pct_lower", "exact_95pct_upper")
INCOMPLETE_COLUMNS = ("fasta_id", "missing_or_unadjudicated_panels", "n_complete_panels", "n_required_panels")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="write the 10 x 2 x 3 assay schedule and blank result sheet")
    plan.add_argument("--portfolio", type=Path, required=True)
    plan.add_argument("--predictions", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--result-template", type=Path, required=True)
    plan.add_argument("--expected-enzymes", type=int, default=10)
    summary = commands.add_parser("summarize", help="summarize adjudicated assay panels")
    summary.add_argument("--results", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--incomplete-output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "plan":
        matrix = build_assay_matrix(
            read_tsv(args.portfolio), read_tsv(args.predictions), expected_enzymes=args.expected_enzymes
        )
        write_tsv(args.output, matrix, PLAN_COLUMNS)
        write_tsv(
            args.result_template,
            [{**row, "substrate_panel_members": "", "activity_detected": "", "assay_result_note": ""} for row in matrix],
            RESULT_COLUMNS,
        )
        print(json.dumps({"enzymes": len({row["fasta_id"] for row in matrix}), "panels": len(matrix)}, indent=2))
        return 0
    summary, incomplete = summarize_assay_matrix(read_tsv(args.results))
    write_tsv(args.output, summary, SUMMARY_COLUMNS)
    write_tsv(args.incomplete_output, incomplete, INCOMPLETE_COLUMNS)
    print(json.dumps({"summary": summary, "incomplete_enzymes": len(incomplete)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
