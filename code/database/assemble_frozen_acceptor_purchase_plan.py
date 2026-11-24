#!/usr/bin/env python3
"""Build a 2-3-acceptor assay panel for all eight frozen candidates.

Existing inventory is reused first.  For OG-known superclass hypotheses, the
panel prioritizes acceptors actually documented for characterized enzymes in
that candidate's orthogroup.  The small curated target panel then fills gaps
with distinct, database-supported representatives rather than enumerating
every absent FuncZymeDB compound.

Inventory matching is only a comparison to the supplied inventory crosswalk.
The separate lab-custody mapping records the completed physical shelf audit;
label photographs remain necessary to verify exact form and usable amount.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from assemble_charless_inventory_coverage import (
    build_compound_lookup,
    clean,
    compound_identity,
    match_inventory_compound,
    normalized,
    pipe,
    split_categories,
    unique_database_compounds,
    unique_sorted,
)


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = ROOT / "results/candidate_sets/characterized_og_donor_superclass_expansion"


@dataclass(frozen=True)
class Panel:
    label: str
    frozen: Path
    review: Path


DEFAULT_PANELS = (
    Panel(
        "charless_og",
        CANDIDATE_DIR / "charless_og_frozen_selection.tsv",
        ROOT
        / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
        / "charless_og_candidate_review.tsv",
    ),
    Panel(
        "characterized_og",
        CANDIDATE_DIR / "characterized_og_frozen_selection.tsv",
        CANDIDATE_DIR / "characterized_og_candidate_review.tsv",
    ),
)


# Two representatives are sufficient for narrower/lower-ranked hypotheses;
# three are retained for the most recurrent classes or where useful stock is
# already on hand.  These exact choices make the biological and purchasing
# judgment inspectable rather than hiding it in a score-only rule.
CURATED_ASSAY_PANEL = {
    "Phenolic acids (C6-C1)": (
        "Shikimic acid",
        "Quinic acid",
        "2,3-Dihydroxybenzoic acid",
    ),
    "Pseudoalkaloids": ("Putrescine", "Benzylamine", "Cadaverine"),
    "Ornithine alkaloids": ("Putrescine", "Spermidine", "Agmatine"),
    # The available compounds span flavonol, flavanone, and anthocyanin
    # glycosides. Isoquercitin and naringin are documented for characterized
    # enzymes in Ccle_Ciclev10004836m's OG.
    "Flavonoids": (
        "Isoquercitin",
        "Naringin",
        "Cyanidin 3-O-glucoside",
    ),
    # All three occur with characterized enzymes in Ccle_Ciclev10004836m's OG.
    "Isoflavonoids": ("Daidzin", "Genistin", "Formononetin 7-O-glucoside"),
    "Fatty acyls": ("Ethanol", "Isoamyl alcohol", "1-Heptanol"),
    # Coniferyl alcohol is the exact documented acceptor for the characterized
    # member of Cmel_MELO3C006929.2.1's OG.
    "Phenylpropanoids (C6-C3)": (
        "Coniferyl alcohol",
        "Cinnamyl alcohol",
        "Sinapyl alcohol",
    ),
    # A pregnane and a plant brassinosteroid provide scaffold diversity.
    "Steroids": ("Desoxycortone", "24-epi-Brassinolide", "Castasterone"),
}


# Physical stocks reported during the 2026-09-03 lab audit. Label photographs
# remain the authority for formulation, hydration, counterion, amount, and
# condition. Only compounds used by the revised generated panels are required
# here; the full human shelf-search record remains in the Markdown checklist.
LAB_CUSTODY_NAMES_BY_COMPOUND = {
    "Shikimic acid": ("Shikimic acid",),
    "Quinic acid": ("Quinic acid",),
    "2,3-Dihydroxybenzoic acid": ("2,3-Dihydroxybenzoic acid",),
    "Putrescine": ("Putrescine", "Putrescine dihydrochloride"),
    "Spermidine": ("Spermidine",),
    "Agmatine": ("Agmatine",),
    "Isoquercitin": ("Isoquercitin / quercetin 3-O-glucoside",),
    "Naringin": ("Naringin hydrate",),
    "Cyanidin 3-O-glucoside": ("Cyanidin 3-O-glucoside",),
    "Genistin": ("Genistin",),
    "Ethanol": ("Ethanol",),
    "Isoamyl alcohol": ("Isoamyl alcohol / 3-methyl-1-butanol",),
    "1-Heptanol": ("1-Heptanol",),
    "Coniferyl alcohol": ("Coniferyl alcohol",),
    "Cinnamyl alcohol": ("Cinnamyl alcohol",),
    "Malonyl-CoA": ("Malonyl-CoA",),
    "Succinyl-CoA": ("Succinyl-CoA",),
    "Isobutyryl-CoA": ("Isobutyryl-CoA",),
}


# CAS identifiers were checked against current supplier records on 2026-09-01.
CAS_BY_PUBCHEM_CID = {
    "19": "303-38-8",  # 2,3-Dihydroxybenzoic acid
    "7504": "100-46-9",  # Benzylamine
    "273": "462-94-2",  # Cadaverine
    "1102": "124-20-9",  # Spermidine
    "107971": "552-66-9",  # Daidzin
    "5281377": "529-59-9",  # Genistin
    "442813": "486-62-4",  # Formononetin 7-O-glucoside / ononin
    "5280507": "537-33-7",  # Sinapyl alcohol
    "6166": "64-85-7",  # Desoxycortone / 11-deoxycorticosterone
    "443055": "78821-43-9",  # 24-epi-Brassinolide
    "133534": "80736-41-0",  # Castasterone
}

ORDERING_NAME_BY_COMPOUND = {
    "Formononetin 7-O-glucoside": "Ononin (formononetin 7-O-beta-D-glucoside)",
    "Desoxycortone": "11-Deoxycorticosterone (DOC; 21-hydroxyprogesterone)",
    "24-epi-Brassinolide": "24-Epibrassinolide",
}

PURCHASE_NOTE_BY_COMPOUND = {
    "2,3-Dihydroxybenzoic acid": (
        "Distinct benzoic-acid scaffold; do not substitute quinate, which duplicates "
        "the quinic acid already in inventory."
    ),
    "Genistin": "Order the 7-O-glucoside genistin, not the aglycone genistein.",
    "Benzylamine": (
        "Needed as the second pseudoalkaloid representative; benzyl alcohol in lab "
        "custody is not an equivalent substitute."
    ),
    "Cadaverine": (
        "Third pseudoalkaloid representative; order the free base unless a salt is "
        "deliberately selected and accounted for in solution preparation."
    ),
    "Daidzin": "Highest same-OG support among the isoflavonoid acceptors.",
    "Formononetin 7-O-glucoside": "Common supplier name: ononin.",
    "Desoxycortone": "Order free 11-deoxycorticosterone, not its acetate ester.",
    "24-epi-Brassinolide": "Adds a plant-brassinosteroid scaffold distinct from desoxycortone.",
    "Castasterone": (
        "Third steroid representative; steroid-class coverage only, with no same-OG "
        "or nearest-analogue match."
    ),
}

ORDER_PLAN_BY_COMPOUND = {
    "Daidzin": (1, "same_og_panel_completion", "order_recommended"),
    "Formononetin 7-O-glucoside": (
        2,
        "same_og_panel_completion",
        "order_recommended",
    ),
    "Sinapyl alcohol": (3, "high_support_panel_completion", "order_recommended"),
    "Benzylamine": (4, "class_panel_completion", "order_recommended"),
    "Cadaverine": (5, "class_panel_completion", "order_recommended"),
    "Desoxycortone": (6, "later_stage_steroid_panel", "order_recommended_later_stage"),
    "24-epi-Brassinolide": (
        7,
        "later_stage_steroid_panel",
        "order_recommended_later_stage",
    ),
    "Castasterone": (
        8,
        "later_stage_steroid_panel",
        "order_recommended_later_stage",
    ),
}


def read_rows(path: Path, *, delimiter: str = "\t") -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def candidate_superclass_support(
    panels: tuple[Panel, ...],
) -> tuple[list[str], dict[str, list[str]], int]:
    """Return superclass order and top-three support for the frozen candidates."""
    category_order: list[str] = []
    support: dict[str, list[str]] = defaultdict(list)
    all_frozen_ids: set[str] = set()

    for panel in panels:
        frozen_rows = read_rows(panel.frozen)
        frozen_order = {row["fasta_id"]: int(row["selection_order"]) for row in frozen_rows}
        overlap = all_frozen_ids.intersection(frozen_order)
        if overlap:
            raise ValueError(f"Frozen identifiers occur in more than one panel: {sorted(overlap)}")
        all_frozen_ids.update(frozen_order)

        selected = [
            row for row in read_rows(panel.review) if row.get("fasta_id") in frozen_order
        ]
        selected.sort(key=lambda row: frozen_order[row["fasta_id"]])
        found = {row["fasta_id"] for row in selected}
        missing = set(frozen_order).difference(found)
        if missing:
            raise ValueError(f"Frozen identifiers absent from {panel.review}: {sorted(missing)}")

        for row in selected:
            for rank in (1, 2, 3):
                superclass = clean(row.get(f"predicted_acceptor_superclass_{rank}"))
                score = clean(row.get(f"predicted_acceptor_superclass_{rank}_score"))
                if not superclass:
                    continue
                if superclass not in category_order:
                    category_order.append(superclass)
                support[superclass].append(
                    f"{panel.label}:{row['fasta_id']} (rank {rank}, score {score})"
                )

    return category_order, support, len(all_frozen_ids)


def reaction_support_by_identity(
    database: dict, lookup: dict[tuple[str, str], str]
) -> dict[tuple[str, str], dict[str, set[str]]]:
    """Collect distinct reaction and enzyme support across compound aliases."""
    compounds = database["compounds"]
    support: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(
        lambda: {"reactions": set(), "enzymes": set()}
    )
    for reaction_id, reaction in database["reactions"].items():
        for acceptor in reaction.get("acceptors") or []:
            database_name = lookup.get(("name", normalized(acceptor)))
            if not database_name:
                continue
            identity = compound_identity(database_name, compounds[database_name])
            support[identity]["reactions"].add(str(reaction_id))
            support[identity]["enzymes"].add(clean(reaction.get("enzyme_id")))
    return support


def og_known_support_by_identity(
    panels: tuple[Panel, ...],
    database: dict,
    lookup: dict[tuple[str, str], str],
) -> dict[str, dict[tuple[str, str], dict[str, set[str]]]]:
    """Collect acceptors tied to characterized enzymes for OG-known hypotheses."""
    compounds = database["compounds"]
    result: dict[str, dict[tuple[str, str], dict[str, set[str]]]] = defaultdict(
        lambda: defaultdict(
            lambda: {"candidates": set(), "enzymes": set(), "reactions": set()}
        )
    )
    reactions_by_enzyme: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for reaction_id, reaction in database["reactions"].items():
        reactions_by_enzyme[clean(reaction.get("enzyme_id"))].append(
            (str(reaction_id), reaction)
        )

    for panel in panels:
        frozen_ids = {row["fasta_id"] for row in read_rows(panel.frozen)}
        for row in read_rows(panel.review):
            fasta_id = row.get("fasta_id", "")
            if fasta_id not in frozen_ids or not row.get("characterized_og_ids"):
                continue
            characterized_ids = split_categories(row["characterized_og_ids"].replace(" | ", ";"))
            for rank in (1, 2, 3):
                superclass = clean(row.get(f"predicted_acceptor_superclass_{rank}"))
                evidence = clean(row.get(f"predicted_acceptor_superclass_{rank}_og_evidence"))
                if evidence != "OG-known":
                    continue
                for enzyme_id in characterized_ids:
                    for reaction_id, reaction in reactions_by_enzyme.get(enzyme_id, []):
                        for acceptor in reaction.get("acceptors") or []:
                            database_name = lookup.get(("name", normalized(acceptor)))
                            if not database_name:
                                continue
                            compound = compounds[database_name]
                            if superclass not in (compound.get("npclassifier") or {}).get(
                                "superclass_results", []
                            ):
                                continue
                            identity = compound_identity(database_name, compound)
                            record = result[superclass][identity]
                            record["candidates"].add(fasta_id)
                            record["enzymes"].add(enzyme_id)
                            record["reactions"].add(reaction_id)
    return result


def nearest_charless_support_by_identity(
    panels: tuple[Panel, ...],
    database: dict,
    lookup: dict[tuple[str, str], str],
) -> dict[str, dict[tuple[str, str], dict[str, set[str]]]]:
    """Collect weaker nearest-characterized-enzyme anchors for charless candidates."""
    compounds = database["compounds"]
    result: dict[str, dict[tuple[str, str], dict[str, set[str]]]] = defaultdict(
        lambda: defaultdict(
            lambda: {"candidates": set(), "enzymes": set(), "reactions": set()}
        )
    )
    reactions_by_enzyme: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for reaction_id, reaction in database["reactions"].items():
        reactions_by_enzyme[clean(reaction.get("enzyme_id"))].append(
            (str(reaction_id), reaction)
        )

    for panel in panels:
        if panel.label != "charless_og":
            continue
        frozen_ids = {row["fasta_id"] for row in read_rows(panel.frozen)}
        for row in read_rows(panel.review):
            fasta_id = row.get("fasta_id", "")
            if fasta_id not in frozen_ids:
                continue
            predicted = {
                clean(row.get(f"predicted_acceptor_superclass_{rank}")) for rank in (1, 2, 3)
            }
            enzyme_id = clean(row.get("nearest_characterized_enzyme"))
            for reaction_id, reaction in reactions_by_enzyme.get(enzyme_id, []):
                for acceptor in reaction.get("acceptors") or []:
                    database_name = lookup.get(("name", normalized(acceptor)))
                    if not database_name:
                        continue
                    compound = compounds[database_name]
                    identity = compound_identity(database_name, compound)
                    for superclass in predicted.intersection(
                        (compound.get("npclassifier") or {}).get("superclass_results", [])
                    ):
                        record = result[superclass][identity]
                        record["candidates"].add(fasta_id)
                        record["enzymes"].add(enzyme_id)
                        record["reactions"].add(reaction_id)
    return result


def choose_representative_purchase(
    missing_by_identity: dict[tuple[str, str], str],
    reaction_support: dict[tuple[str, str], dict[str, set[str]]],
) -> tuple[tuple[str, str], str]:
    """Choose the most broadly documented missing acceptor identity."""
    if not missing_by_identity:
        raise ValueError("Cannot choose a purchase from an empty set")
    return min(
        missing_by_identity.items(),
        key=lambda item: (
            -len(reaction_support[item[0]]["enzymes"]),
            -len(reaction_support[item[0]]["reactions"]),
            item[1].casefold(),
        ),
    )


def write_tsv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", type=Path, default=ROOT / "scratch/inventory_x_funczymedb_npc.csv"
    )
    parser.add_argument("--database", type=Path, default=ROOT / "data/database/BAHDv8.json")
    parser.add_argument(
        "--coverage-output",
        type=Path,
        default=CANDIDATE_DIR / "frozen_8_acceptor_inventory_coverage.tsv",
    )
    parser.add_argument(
        "--purchase-output",
        type=Path,
        default=CANDIDATE_DIR / "frozen_8_acceptor_purchase_plan.tsv",
    )
    parser.add_argument(
        "--panel-output",
        type=Path,
        default=CANDIDATE_DIR / "frozen_8_acceptor_assay_panel.tsv",
    )
    args = parser.parse_args()

    database = json.loads(args.database.read_text())
    compounds: dict[str, dict] = database["compounds"]
    lookup = build_compound_lookup(compounds)
    reaction_support = reaction_support_by_identity(database, lookup)
    og_known_support = og_known_support_by_identity(DEFAULT_PANELS, database, lookup)
    nearest_charless_support = nearest_charless_support_by_identity(
        DEFAULT_PANELS, database, lookup
    )
    category_order, candidate_support, n_frozen = candidate_superclass_support(DEFAULT_PANELS)
    if n_frozen != 8:
        raise ValueError(f"Expected eight frozen candidates, found {n_frozen}")
    if set(category_order) != set(CURATED_ASSAY_PANEL):
        raise ValueError(
            "Curated panel superclasses do not match the current frozen top-three hypotheses: "
            f"predicted={sorted(category_order)}, curated={sorted(CURATED_ASSAY_PANEL)}"
        )

    with args.inventory.open(newline="") as handle:
        inventory = list(csv.DictReader(handle))
    for row in inventory:
        row["_database_name"] = match_inventory_compound(row, lookup)

    inventory_by_identity: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in inventory:
        database_name = row["_database_name"]
        if normalized(row.get("db_role")) != "acceptor" or database_name not in compounds:
            continue
        inventory_by_identity[compound_identity(database_name, compounds[database_name])].append(row)

    coverage_rows: list[dict[str, object]] = []
    panel_rows: list[dict[str, object]] = []
    purchase_rows: list[dict[str, object]] = []
    for superclass in category_order:
        inventory_rows = [
            row
            for row in inventory
            if normalized(row.get("db_role")) == "acceptor"
            and superclass in split_categories(row.get("npc_superclass"))
        ]
        inventory_names = unique_sorted([row["_database_name"] for row in inventory_rows])
        inventory_identities = {
            compound_identity(name, compounds[name]) for name in inventory_names if name in compounds
        }
        database_by_identity = unique_database_compounds(
            [
                name
                for name, compound in compounds.items()
                if compound.get("is_acceptor")
                and superclass in (compound.get("npclassifier") or {}).get("superclass_results", [])
            ],
            compounds,
        )
        missing_by_identity = {
            identity: name
            for identity, name in database_by_identity.items()
            if identity not in inventory_identities
        }
        support_entries = candidate_support[superclass]

        superclass_panel_rows: list[dict[str, object]] = []
        seen_panel_identities: set[tuple[str, str]] = set()
        for panel_rank, requested_name in enumerate(CURATED_ASSAY_PANEL[superclass], start=1):
            # Prefer an exact canonical key before the alias lookup. Some
            # anthocyanin aliases map to multiple stereochemical DB records.
            database_name = requested_name if requested_name in compounds else lookup.get(
                ("name", normalized(requested_name))
            )
            if not database_name:
                raise ValueError(f"Curated compound is absent from FuncZymeDB: {requested_name}")
            compound = compounds[database_name]
            identity = compound_identity(database_name, compound)
            if identity in seen_panel_identities:
                raise ValueError(
                    f"Curated panel repeats one chemical identity in {superclass}: {requested_name}"
                )
            seen_panel_identities.add(identity)
            if superclass not in (compound.get("npclassifier") or {}).get("superclass_results", []):
                raise ValueError(f"{requested_name} is not classified as {superclass}")

            stock_rows = inventory_by_identity.get(identity, [])
            custody_names = LAB_CUSTODY_NAMES_BY_COMPOUND.get(database_name, ())
            source = "lab_custody" if custody_names else "purchase"
            sourcing_status = (
                "use_after_label_photo_verification"
                if custody_names
                else "order_recommended_verify_vendor_and_form"
            )
            og_record = og_known_support.get(superclass, {}).get(identity)
            nearest_record = nearest_charless_support.get(superclass, {}).get(identity)
            global_record = reaction_support[identity]
            if og_record:
                reason = (
                    "documented acceptor for characterized enzyme(s) in the OG of the "
                    "indicated OG-known candidate"
                )
            elif nearest_record:
                reason = (
                    "documented acceptor for the nearest characterized analogue of the "
                    "indicated charless candidate; not same-OG evidence"
                )
            elif source == "lab_custody":
                reason = (
                    "database-documented representative reported in physical lab custody"
                )
            else:
                reason = (
                    "selective database-supported fill needed to complete the revised panel"
                )

            panel_row = {
                "acceptor_superclass": superclass,
                "panel_rank": panel_rank,
                "compound": database_name,
                "inventory_or_purchase": source,
                "formal_inventory_match": int(bool(stock_rows)),
                "custody_status": (
                    "reported_found_photo_pending"
                    if custody_names
                    else "not_found_in_lab_audit"
                ),
                "sourcing_status": sourcing_status,
                "custody_names": pipe(custody_names),
                "inventory_names": pipe([row["inventory_name"] for row in stock_rows]),
                "cas": pipe([row.get("cas", "") for row in stock_rows])
                or CAS_BY_PUBCHEM_CID.get(clean(compound.get("pubchem_id")), ""),
                "pubchem_cid": clean(compound.get("pubchem_id")),
                "inchi_key": clean(compound.get("inchi_key")),
                "og_known_match": int(bool(og_record)),
                "og_known_candidates": pipe(og_record["candidates"] if og_record else []),
                "og_characterized_enzymes": pipe(og_record["enzymes"] if og_record else []),
                "n_og_characterized_enzymes": len(og_record["enzymes"]) if og_record else 0,
                "n_og_reactions": len(og_record["reactions"]) if og_record else 0,
                "nearest_charless_analogue_match": int(bool(nearest_record)),
                "nearest_charless_candidates": pipe(
                    nearest_record["candidates"] if nearest_record else []
                ),
                "nearest_characterized_analogues": pipe(
                    nearest_record["enzymes"] if nearest_record else []
                ),
                "n_nearest_analogue_reactions": (
                    len(nearest_record["reactions"]) if nearest_record else 0
                ),
                "n_funczymedb_enzymes": len(global_record["enzymes"]),
                "n_funczymedb_reactions": len(global_record["reactions"]),
                "selection_reason": reason,
                "candidate_support": pipe(support_entries),
            }
            superclass_panel_rows.append(panel_row)
            panel_rows.append(panel_row)

            if source == "purchase":
                order_priority, order_tier, order_status = ORDER_PLAN_BY_COMPOUND.get(
                    database_name,
                    (len(ORDER_PLAN_BY_COMPOUND) + len(purchase_rows) + 1, "unranked", "review"),
                )
                purchase_rows.append(
                    {
                        "priority": order_priority,
                        "order_tier": order_tier,
                        "order_status": order_status,
                        "formal_inventory_match": 0,
                        "custody_status": "not_found_in_lab_audit",
                        "sourcing_status": "order_recommended_verify_vendor_and_form",
                        "acceptor_superclass": superclass,
                        "compound": database_name,
                        "ordering_name": ORDERING_NAME_BY_COMPOUND.get(
                            database_name, clean(compound.get("canonical_name"))
                        ),
                        "cas": CAS_BY_PUBCHEM_CID.get(clean(compound.get("pubchem_id")), ""),
                        "pubchem_cid": clean(compound.get("pubchem_id")),
                        "inchi_key": clean(compound.get("inchi_key")),
                        "og_known_match": int(bool(og_record)),
                        "og_known_candidates": pipe(
                            og_record["candidates"] if og_record else []
                        ),
                        "og_characterized_enzymes": pipe(
                            og_record["enzymes"] if og_record else []
                        ),
                        "n_og_characterized_enzymes": (
                            len(og_record["enzymes"]) if og_record else 0
                        ),
                        "n_og_reactions": len(og_record["reactions"]) if og_record else 0,
                        "nearest_charless_analogue_match": int(bool(nearest_record)),
                        "nearest_charless_candidates": pipe(
                            nearest_record["candidates"] if nearest_record else []
                        ),
                        "nearest_characterized_analogues": pipe(
                            nearest_record["enzymes"] if nearest_record else []
                        ),
                        "n_nearest_analogue_reactions": (
                            len(nearest_record["reactions"]) if nearest_record else 0
                        ),
                        "n_funczymedb_enzymes": len(global_record["enzymes"]),
                        "n_funczymedb_reactions": len(global_record["reactions"]),
                        "selection_reason": reason,
                        "ordering_note": PURCHASE_NOTE_BY_COMPOUND.get(database_name, ""),
                        "candidate_support": pipe(support_entries),
                    }
                )

        coverage_rows.append(
            {
                "acceptor_superclass": superclass,
                "n_frozen_candidates": len({entry.split(" (", 1)[0] for entry in support_entries}),
                "n_top3_hypotheses": len(support_entries),
                "candidate_support": pipe(support_entries),
                "n_inventory_stock_entries": len(inventory_rows),
                "n_inventory_unique_db_compounds": len(inventory_names),
                "inventory_compounds": pipe([row["inventory_name"] for row in inventory_rows]),
                "inventory_db_compounds": pipe(inventory_names),
                "n_db_unique_compounds": len(database_by_identity),
                "n_db_compounds_not_in_inventory": len(missing_by_identity),
                "db_compounds_not_in_inventory": pipe(set(missing_by_identity.values())),
                "no_formal_inventory_match_for_class": int(not inventory_names),
                "target_panel_representatives": len(superclass_panel_rows),
                "n_target_representatives_in_formal_inventory": sum(
                    bool(row["formal_inventory_match"]) for row in superclass_panel_rows
                ),
                "n_target_representatives_not_in_formal_inventory": sum(
                    not bool(row["formal_inventory_match"]) for row in superclass_panel_rows
                ),
                "n_target_representatives_in_lab_custody": sum(
                    row["inventory_or_purchase"] == "lab_custody"
                    for row in superclass_panel_rows
                ),
                "n_target_representatives_to_order": sum(
                    row["inventory_or_purchase"] == "purchase"
                    for row in superclass_panel_rows
                ),
                "sourcing_interpretation": (
                    "Lab-custody status incorporates the completed shelf audit; verify label "
                    "photos, identity, amount, and condition before use or ordering."
                ),
            }
        )

    purchase_rows.sort(key=lambda row: int(row["priority"]))

    coverage_fields = (
        "acceptor_superclass",
        "n_frozen_candidates",
        "n_top3_hypotheses",
        "candidate_support",
        "n_inventory_stock_entries",
        "n_inventory_unique_db_compounds",
        "inventory_compounds",
        "inventory_db_compounds",
        "n_db_unique_compounds",
        "n_db_compounds_not_in_inventory",
        "db_compounds_not_in_inventory",
        "no_formal_inventory_match_for_class",
        "target_panel_representatives",
        "n_target_representatives_in_formal_inventory",
        "n_target_representatives_not_in_formal_inventory",
        "n_target_representatives_in_lab_custody",
        "n_target_representatives_to_order",
        "sourcing_interpretation",
    )
    panel_fields = (
        "acceptor_superclass",
        "panel_rank",
        "compound",
        "inventory_or_purchase",
        "formal_inventory_match",
        "custody_status",
        "sourcing_status",
        "custody_names",
        "inventory_names",
        "cas",
        "pubchem_cid",
        "inchi_key",
        "og_known_match",
        "og_known_candidates",
        "og_characterized_enzymes",
        "n_og_characterized_enzymes",
        "n_og_reactions",
        "nearest_charless_analogue_match",
        "nearest_charless_candidates",
        "nearest_characterized_analogues",
        "n_nearest_analogue_reactions",
        "n_funczymedb_enzymes",
        "n_funczymedb_reactions",
        "selection_reason",
        "candidate_support",
    )
    purchase_fields = (
        "priority",
        "order_tier",
        "order_status",
        "formal_inventory_match",
        "custody_status",
        "sourcing_status",
        "acceptor_superclass",
        "compound",
        "ordering_name",
        "cas",
        "pubchem_cid",
        "inchi_key",
        "og_known_match",
        "og_known_candidates",
        "og_characterized_enzymes",
        "n_og_characterized_enzymes",
        "n_og_reactions",
        "nearest_charless_analogue_match",
        "nearest_charless_candidates",
        "nearest_characterized_analogues",
        "n_nearest_analogue_reactions",
        "n_funczymedb_enzymes",
        "n_funczymedb_reactions",
        "selection_reason",
        "ordering_note",
        "candidate_support",
    )
    write_tsv(args.coverage_output, coverage_fields, coverage_rows)
    write_tsv(args.panel_output, panel_fields, panel_rows)
    write_tsv(args.purchase_output, purchase_fields, purchase_rows)
    print(
        f"Compared {n_frozen} candidates across {len(coverage_rows)} superclasses; "
        f"selected {len(panel_rows)} superclass representatives and wrote "
        f"{len(purchase_rows)} order recommendations to {args.purchase_output}"
    )


if __name__ == "__main__":
    main()
