#!/usr/bin/env python3
"""Summarize inventory coverage for the manuscript's uncharacterized-OG study.

This is a study-specific reporting utility, not part of database construction.
Its inventory and review inputs are supplied separately.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


TIER_2_SUPERCLASSES = ("Steroids", "Triterpenoids", "Monoterpenoids")
DONOR_TYPES = ("aromatic", "aliphatic")


def clean(value: object) -> str:
    return str(value or "").strip()


def normalized(value: object) -> str:
    return clean(value).casefold()


def split_categories(value: object) -> list[str]:
    return [item.strip() for item in clean(value).split(";") if item.strip()]


def unique_sorted(values: list[str] | set[str]) -> list[str]:
    return sorted({clean(value) for value in values if clean(value)}, key=str.casefold)


def pipe(values: list[str] | set[str]) -> str:
    return " | ".join(unique_sorted(values))


def usable_identifier(value: object) -> str:
    value = clean(value)
    return "" if value.casefold() in {"", "na", "n/a", "none"} else value


def compound_identity(database_name: str, compound: dict) -> tuple[str, str]:
    cid = usable_identifier(compound.get("pubchem_id"))
    if cid:
        return ("cid", cid.casefold())
    inchikey = usable_identifier(compound.get("inchi_key"))
    if inchikey:
        return ("inchikey", inchikey.casefold())
    return ("name", normalized(database_name))


def unique_database_compounds(names: list[str], compounds: dict[str, dict]) -> dict[tuple[str, str], str]:
    """Return one concise display name for each chemical identity."""
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for name in names:
        grouped[compound_identity(name, compounds[name])].append(name)
    return {
        identity: min(group_names, key=lambda value: (len(value), value.casefold()))
        for identity, group_names in grouped.items()
    }


def build_compound_lookup(compounds: dict[str, dict]) -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    for database_name, compound in compounds.items():
        names = [database_name, compound.get("canonical_name")]
        names.extend(compound.get("alternative_names") or [])
        for name in names:
            if normalized(name):
                lookup[("name", normalized(name))] = database_name
        for field, source in (("cid", "pubchem_id"), ("inchikey", "inchi_key")):
            if normalized(compound.get(source)):
                lookup[(field, normalized(compound[source]))] = database_name
    return lookup


def match_inventory_compound(row: dict[str, str], lookup: dict[tuple[str, str], str]) -> str:
    checks = (
        ("cid", row.get("pubchem_cid")),
        ("inchikey", row.get("inchikey")),
        ("name", row.get("db_compound")),
    )
    for field, value in checks:
        key = (field, normalized(value))
        if key[1] and key in lookup:
            return lookup[key]
    return clean(row.get("db_compound"))


def candidate_annotations(review_path: Path, frozen_path: Path):
    with frozen_path.open(newline="") as handle:
        frozen_rows = list(csv.DictReader(handle, delimiter="\t"))
    frozen_order = {row["fasta_id"]: int(row["selection_order"]) for row in frozen_rows}

    selected: list[dict[str, str]] = []
    with review_path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["fasta_id"] in frozen_order:
                selected.append(row)
    selected.sort(key=lambda row: frozen_order[row["fasta_id"]])

    superclass_support: dict[str, list[str]] = defaultdict(list)
    tier_1_order: list[str] = []
    donor_support: dict[str, list[str]] = defaultdict(list)
    for row in selected:
        fasta_id = row["fasta_id"]
        for rank in (1, 2, 3):
            superclass = clean(row[f"predicted_acceptor_superclass_{rank}"])
            if superclass not in tier_1_order:
                tier_1_order.append(superclass)
            superclass_support[superclass].append(f"{fasta_id} (rank {rank})")
        for rank in (1, 2):
            donor = clean(row[f"predicted_donor_{rank}"])
            donor_support[donor].append(f"{fasta_id} (rank {rank})")
    return tier_1_order, superclass_support, donor_support


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("scratch/inventory_x_funczymedb_npc.csv"))
    parser.add_argument("--database", type=Path, default=Path("data/database/BAHDv8.json"))
    parser.add_argument(
        "--review",
        type=Path,
        default=Path("data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference/charless_og_candidate_review.tsv"),
    )
    parser.add_argument(
        "--frozen",
        type=Path,
        default=Path("results/candidate_sets/characterized_og_donor_superclass_expansion/charless_og_frozen_selection.tsv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/candidate_sets/characterized_og_donor_superclass_expansion/charless_og_inventory_db_coverage.tsv"),
    )
    args = parser.parse_args()

    database = json.loads(args.database.read_text())
    compounds: dict[str, dict] = database["compounds"]
    lookup = build_compound_lookup(compounds)
    tier_1, superclass_support, donor_support = candidate_annotations(args.review, args.frozen)

    with args.inventory.open(newline="") as handle:
        inventory = list(csv.DictReader(handle))
    for row in inventory:
        row["_database_name"] = match_inventory_compound(row, lookup)

    fieldnames = (
        "category_type",
        "tier",
        "category",
        "candidate_support",
        "n_inventory_stock_entries",
        "n_inventory_unique_db_compounds",
        "inventory_compounds",
        "inventory_db_compounds",
        "n_db_unique_compounds",
        "db_compounds",
        "n_db_compounds_not_in_inventory",
        "db_compounds_not_in_inventory",
        "note",
    )
    output_rows: list[dict[str, object]] = []

    for tier, superclasses in (("candidate_top3", tier_1), ("second_tier_addition", TIER_2_SUPERCLASSES)):
        for superclass in superclasses:
            inventory_rows = [
                row
                for row in inventory
                if normalized(row.get("db_role")) == "acceptor"
                and superclass in split_categories(row.get("npc_superclass"))
            ]
            inventory_database_names = unique_sorted([row["_database_name"] for row in inventory_rows])
            database_by_identity = unique_database_compounds(
                [
                    name
                    for name, compound in compounds.items()
                    if compound.get("is_acceptor")
                    and superclass in (compound.get("npclassifier") or {}).get("superclass_results", [])
                ],
                compounds,
            )
            database_names = unique_sorted(list(database_by_identity.values()))
            inventory_identities = {
                compound_identity(name, compounds[name])
                for name in inventory_database_names
                if name in compounds
            }
            gaps = unique_sorted(
                [name for identity, name in database_by_identity.items() if identity not in inventory_identities]
            )
            output_rows.append(
                {
                    "category_type": "acceptor_superclass",
                    "tier": tier,
                    "category": superclass,
                    "candidate_support": pipe(superclass_support.get(superclass, [])),
                    "n_inventory_stock_entries": len(inventory_rows),
                    "n_inventory_unique_db_compounds": len(inventory_database_names),
                    "inventory_compounds": pipe([row["inventory_name"] for row in inventory_rows]),
                    "inventory_db_compounds": pipe(inventory_database_names),
                    "n_db_unique_compounds": len(database_names),
                    "db_compounds": pipe(database_names),
                    "n_db_compounds_not_in_inventory": len(gaps),
                    "db_compounds_not_in_inventory": pipe(gaps),
                    "note": "Inventory is restricted to acceptor-role rows; database options are compounds with is_acceptor=true.",
                }
            )

    for donor_type in DONOR_TYPES:
        inventory_rows = [
            row
            for row in inventory
            if normalized(row.get("db_role")) == "donor"
            and compounds.get(row["_database_name"], {}).get(donor_type) is True
        ]
        inventory_database_names = unique_sorted([row["_database_name"] for row in inventory_rows])
        database_by_identity = unique_database_compounds(
            [name for name, compound in compounds.items() if compound.get("is_donor") and compound.get(donor_type)],
            compounds,
        )
        database_names = unique_sorted(list(database_by_identity.values()))
        inventory_identities = {
            compound_identity(name, compounds[name])
            for name in inventory_database_names
            if name in compounds
        }
        gaps = unique_sorted(
            [name for identity, name in database_by_identity.items() if identity not in inventory_identities]
        )
        output_rows.append(
            {
                "category_type": "donor_type",
                "tier": "candidate_assay",
                "category": donor_type,
                "candidate_support": pipe(donor_support.get(donor_type, [])),
                "n_inventory_stock_entries": len(inventory_rows),
                "n_inventory_unique_db_compounds": len(inventory_database_names),
                "inventory_compounds": pipe([row["inventory_name"] for row in inventory_rows]),
                "inventory_db_compounds": pipe(inventory_database_names),
                "n_db_unique_compounds": len(database_names),
                "db_compounds": pipe(database_names),
                "n_db_compounds_not_in_inventory": len(gaps),
                "db_compounds_not_in_inventory": pipe(gaps),
                "note": "The supplied inventory crosswalk has no donor-role rows; database options require is_donor=true and the indicated donor flag.",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(output_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
