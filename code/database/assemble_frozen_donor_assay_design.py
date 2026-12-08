#!/usr/bin/env python3
"""Assemble a study-specific donor review table from the fixed assay inputs.

The script is retained for manuscript provenance. It is separate from the
database builder and query-facing inference workflows.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from assemble_charless_inventory_coverage import (
    build_compound_lookup,
    clean,
    compound_identity,
    normalized,
    pipe,
)
from assemble_frozen_acceptor_purchase_plan import (
    CANDIDATE_DIR,
    DEFAULT_PANELS,
    LAB_CUSTODY_NAMES_BY_COMPOUND,
    ROOT,
    read_rows,
)


DONOR_PANEL = (
    {
        "donor_type": "aromatic",
        "donor": "p-Coumaroyl-CoA",
        "screen_tier": "core",
        "acquisition": "order_precursor_then_make_with_4CL",
        "precursor": "trans-p-Coumaric acid",
        "precursor_cas": "501-98-4",
    },
    {
        "donor_type": "aromatic",
        "donor": "Cinnamoyl-CoA",
        "screen_tier": "core",
        "acquisition": "make_with_4CL_from_lab_precursor_if_supported",
        "precursor": "trans-Cinnamic acid",
        "precursor_cas": "140-10-3",
    },
    {
        "donor_type": "aromatic",
        "donor": "Benzoyl-CoA",
        "screen_tier": "core",
        "acquisition": "make_from_lab_precursor_with_broad_aromatic_acid_CoA_ligase",
        "precursor": "Benzoic acid",
        "precursor_cas": "65-85-0",
    },
    {
        "donor_type": "aromatic",
        "donor": "Feruloyl-CoA",
        "screen_tier": "targeted_og_control",
        "acquisition": "make_with_4CL_from_lab_precursor_if_supported",
        "precursor": "trans-Ferulic acid",
        "precursor_cas": "537-98-4",
    },
    {
        "donor_type": "aliphatic",
        "donor": "Acetyl-CoA",
        "screen_tier": "core",
        "acquisition": "order_unless_found_elsewhere",
        "precursor": "",
        "precursor_cas": "",
    },
    {
        "donor_type": "aliphatic",
        "donor": "Malonyl-CoA",
        "screen_tier": "core",
        "acquisition": "use_lab_custody_after_label_verification",
        "precursor": "",
        "precursor_cas": "",
    },
    {
        "donor_type": "aliphatic",
        "donor": "Succinyl-CoA",
        "screen_tier": "targeted_nearest_analogue_control",
        "acquisition": "use_lab_custody_after_label_verification",
        "precursor": "",
        "precursor_cas": "",
    },
    {
        "donor_type": "aliphatic",
        "donor": "Isobutyryl-CoA",
        "screen_tier": "optional_diversity",
        "acquisition": "use_lab_custody_after_label_verification",
        "precursor": "",
        "precursor_cas": "",
    },
    {
        "donor_type": "aliphatic",
        "donor": "Isovaleryl-CoA",
        "screen_tier": "optional_diversity",
        "acquisition": "purchase_after_core_screen_or_if_budget_allows",
        "precursor": "",
        "precursor_cas": "",
    },
)


LAB_CUSTODY_PRECURSORS_BY_DONOR = {
    "Cinnamoyl-CoA": ("trans-Cinnamic acid",),
    "Benzoyl-CoA": ("Benzoic acid",),
    "Feruloyl-CoA": ("Ferulic acid",),
}


def selected_candidates() -> list[tuple[str, dict[str, str]]]:
    selected: list[tuple[str, dict[str, str]]] = []
    for panel in DEFAULT_PANELS:
        frozen = read_rows(panel.frozen)
        order = {row["fasta_id"]: int(row["selection_order"]) for row in frozen}
        review_rows = [row for row in read_rows(panel.review) if row.get("fasta_id") in order]
        review_rows.sort(key=lambda row: order[row["fasta_id"]])
        if len(review_rows) != len(order):
            raise ValueError(f"Frozen/review mismatch for {panel.label}")
        selected.extend((panel.label, row) for row in review_rows)
    return selected


def donor_support(database: dict, lookup: dict[tuple[str, str], str]):
    compounds = database["compounds"]
    global_support: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(
        lambda: {"enzymes": set(), "reactions": set()}
    )
    reactions_by_enzyme: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for reaction_id, reaction in database["reactions"].items():
        enzyme_id = clean(reaction.get("enzyme_id"))
        reactions_by_enzyme[enzyme_id].append((str(reaction_id), reaction))
        for donor in reaction.get("donors") or []:
            database_name = lookup.get(("name", normalized(donor)))
            if not database_name:
                continue
            identity = compound_identity(database_name, compounds[database_name])
            global_support[identity]["enzymes"].add(enzyme_id)
            global_support[identity]["reactions"].add(str(reaction_id))

    og_support: dict[str, dict[tuple[str, str], dict[str, set[str]]]] = defaultdict(
        lambda: defaultdict(lambda: {"enzymes": set(), "reactions": set()})
    )
    nearest_support: dict[str, dict[tuple[str, str], dict[str, set[str]]]] = defaultdict(
        lambda: defaultdict(lambda: {"enzymes": set(), "reactions": set()})
    )
    for panel_label, row in selected_candidates():
        if panel_label == "characterized_og":
            evidence_ids = [
                item.strip()
                for item in row.get("characterized_og_ids", "").split("|")
                if item.strip()
            ]
            destination = og_support[row["fasta_id"]]
        else:
            evidence_ids = [clean(row.get("nearest_characterized_enzyme"))]
            destination = nearest_support[row["fasta_id"]]
        for enzyme_id in evidence_ids:
            for reaction_id, reaction in reactions_by_enzyme.get(enzyme_id, []):
                for donor in reaction.get("donors") or []:
                    database_name = lookup.get(("name", normalized(donor)))
                    if not database_name:
                        continue
                    identity = compound_identity(database_name, compounds[database_name])
                    record = destination[identity]
                    record["enzymes"].add(enzyme_id)
                    record["reactions"].add(reaction_id)
    return global_support, og_support, nearest_support


def acceptor_panel_by_superclass(path: Path) -> dict[str, list[str]]:
    result: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in read_rows(path):
        result[row["acceptor_superclass"]].append((int(row["panel_rank"]), row["compound"]))
    return {
        superclass: [compound for _, compound in sorted(values)]
        for superclass, values in result.items()
    }


def nearest_acceptor_matches(path: Path) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = defaultdict(list)
    for row in read_rows(path):
        for candidate in row.get("nearest_charless_candidates", "").split(" | "):
            if candidate and row["compound"] not in matches[candidate]:
                matches[candidate].append(row["compound"])
    return matches


def donor_names(donor_type: str, *, tier: str = "core") -> list[str]:
    return [
        row["donor"]
        for row in DONOR_PANEL
        if row["donor_type"] == donor_type and row["screen_tier"] == tier
    ]


def documented_substrates_for_enzyme(database: dict, enzyme_id: str) -> tuple[list[str], list[str]]:
    acceptors: set[str] = set()
    donors: set[str] = set()
    for reaction in database["reactions"].values():
        if clean(reaction.get("enzyme_id")) != enzyme_id:
            continue
        acceptors.update(clean(value) for value in reaction.get("acceptors") or [] if clean(value))
        donors.update(clean(value) for value in reaction.get("donors") or [] if clean(value))
    return sorted(acceptors, key=str.casefold), sorted(donors, key=str.casefold)


def choose_secondary_sentinel(
    row: dict[str, str],
    secondary_type: str,
    compounds: dict[str, dict],
    lookup: dict[tuple[str, str], str],
    og_support: dict[str, dict[tuple[str, str], dict[str, set[str]]]],
    nearest_support: dict[str, dict[tuple[str, str], dict[str, set[str]]]],
) -> tuple[str, str]:
    preferences = (
        ("Feruloyl-CoA", "p-Coumaroyl-CoA", "Caffeoyl-CoA")
        if secondary_type == "aromatic"
        else ("Malonyl-CoA", "Acetyl-CoA", "Isovaleryl-CoA")
    )
    candidate_og_support = og_support.get(row["fasta_id"], {})
    for name in preferences:
        database_name = lookup[("name", normalized(name))]
        identity = compound_identity(database_name, compounds[database_name])
        if identity in candidate_og_support:
            return name, "exact donor documented for characterized enzyme(s) in this candidate's OG"
    candidate_nearest_support = nearest_support.get(row["fasta_id"], {})
    for name in preferences:
        database_name = lookup[("name", normalized(name))]
        identity = compound_identity(database_name, compounds[database_name])
        if identity in candidate_nearest_support:
            return name, "donor documented for nearest characterized analogue; not same-OG evidence"
    fallback = "p-Coumaroyl-CoA" if secondary_type == "aromatic" else "Acetyl-CoA"
    return fallback, "broad database-supported sentinel; no characterized-OG donor is available"


def write_tsv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data/database/BAHDv8.json")
    parser.add_argument(
        "--acceptor-panel",
        type=Path,
        default=CANDIDATE_DIR / "frozen_8_acceptor_assay_panel.tsv",
    )
    parser.add_argument(
        "--donor-output",
        type=Path,
        default=CANDIDATE_DIR / "frozen_8_donor_assay_panel.tsv",
    )
    parser.add_argument(
        "--candidate-output",
        type=Path,
        default=CANDIDATE_DIR / "frozen_8_candidate_assay_design.tsv",
    )
    args = parser.parse_args()

    database = json.loads(args.database.read_text())
    compounds: dict[str, dict] = database["compounds"]
    lookup = build_compound_lookup(compounds)
    global_support, og_support, nearest_support = donor_support(database, lookup)
    acceptor_panel = acceptor_panel_by_superclass(args.acceptor_panel)
    nearest_acceptors = nearest_acceptor_matches(args.acceptor_panel)

    donor_rows: list[dict[str, object]] = []
    for panel_rank, specification in enumerate(DONOR_PANEL, start=1):
        database_name = lookup.get(("name", normalized(specification["donor"])))
        if not database_name:
            raise ValueError(f"Donor absent from FuncZymeDB: {specification['donor']}")
        compound = compounds[database_name]
        identity = compound_identity(database_name, compound)
        candidate_matches = []
        enzyme_matches: set[str] = set()
        reaction_matches: set[str] = set()
        nearest_candidate_matches = []
        nearest_enzyme_matches: set[str] = set()
        nearest_reaction_matches: set[str] = set()
        for _, candidate in selected_candidates():
            record = og_support.get(candidate["fasta_id"], {}).get(identity)
            if record:
                candidate_matches.append(candidate["fasta_id"])
                enzyme_matches.update(record["enzymes"])
                reaction_matches.update(record["reactions"])
            nearest_record = nearest_support.get(candidate["fasta_id"], {}).get(identity)
            if nearest_record:
                nearest_candidate_matches.append(candidate["fasta_id"])
                nearest_enzyme_matches.update(nearest_record["enzymes"])
                nearest_reaction_matches.update(nearest_record["reactions"])
        evidence = global_support[identity]
        custody_names = LAB_CUSTODY_NAMES_BY_COMPOUND.get(database_name, ())
        precursor_custody_names = LAB_CUSTODY_PRECURSORS_BY_DONOR.get(
            specification["donor"], ()
        )
        if custody_names:
            custody_status = "direct_donor_reported_found_photo_pending"
        elif precursor_custody_names:
            custody_status = "precursor_reported_found_photo_pending"
        else:
            custody_status = "not_found_in_lab_audit"
        donor_rows.append(
            {
                "panel_rank": panel_rank,
                **specification,
                "custody_status": custody_status,
                "custody_names": pipe(custody_names),
                "precursor_custody_names": pipe(precursor_custody_names),
                "pubchem_cid": clean(compound.get("pubchem_id")),
                "inchi_key": clean(compound.get("inchi_key")),
                "og_known_candidates": pipe(candidate_matches),
                "og_characterized_enzymes": pipe(enzyme_matches),
                "n_og_reactions": len(reaction_matches),
                "nearest_charless_candidates": pipe(nearest_candidate_matches),
                "nearest_characterized_analogues": pipe(nearest_enzyme_matches),
                "n_nearest_analogue_reactions": len(nearest_reaction_matches),
                "n_funczymedb_enzymes": len(evidence["enzymes"]),
                "n_funczymedb_reactions": len(evidence["reactions"]),
                "note": (
                    "Direct donor stock was reported in the lab audit; verify its label and condition."
                    if custody_names
                    else (
                        "Precursor stock was reported in the lab audit; confirm ligase product by LC-MS before BAHD screening."
                        if precursor_custody_names
                        else "Not found in the lab audit; follow the stated acquisition path."
                    )
                ),
            }
        )

    candidate_rows: list[dict[str, object]] = []
    for global_order, (panel_label, row) in enumerate(selected_candidates(), start=1):
        primary_type = row["predicted_donor_1"]
        secondary_type = row["predicted_donor_2"]
        primary_donors = donor_names(primary_type)
        secondary_sentinel, sentinel_basis = choose_secondary_sentinel(
            row, secondary_type, compounds, lookup, og_support, nearest_support
        )
        stage_1_donors = list(dict.fromkeys([*primary_donors, secondary_sentinel]))
        optional_donors = donor_names(primary_type, tier="optional_diversity")

        superclass_values = []
        all_acceptors: list[str] = []
        for rank in (1, 2, 3):
            superclass = row[f"predicted_acceptor_superclass_{rank}"]
            representatives = acceptor_panel[superclass]
            all_acceptors.extend(representatives)
            evidence = row.get(f"predicted_acceptor_superclass_{rank}_og_evidence", "")
            if panel_label == "charless_og":
                evidence = "charless_OG_no_characterized_member"
            superclass_values.append((superclass, representatives, evidence))

        top_acceptors = superclass_values[0][1]
        nearest_donors = []
        for specification in DONOR_PANEL:
            database_name = lookup[("name", normalized(specification["donor"]))]
            identity = compound_identity(database_name, compounds[database_name])
            if identity in nearest_support.get(row["fasta_id"], {}):
                nearest_donors.append(specification["donor"])
        nearest_enzyme = (
            clean(row.get("nearest_characterized_enzyme"))
            if panel_label == "charless_og"
            else ""
        )
        all_nearest_acceptors, all_nearest_donors = (
            documented_substrates_for_enzyme(database, nearest_enzyme)
            if nearest_enzyme
            else ([], [])
        )
        candidate_rows.append(
            {
                "global_order": global_order,
                "candidate_panel": panel_label,
                "fasta_id": row["fasta_id"],
                "orthogroup": row["orthogroup"],
                "nearest_characterized_enzyme": nearest_enzyme,
                "nearest_characterized_pid": (
                    row.get("nearest_characterized_pid", "")
                    if panel_label == "charless_og"
                    else ""
                ),
                "nearest_analogue_acceptors_in_panel": pipe(
                    nearest_acceptors.get(row["fasta_id"], [])
                ),
                "nearest_analogue_donors_in_panel": pipe(nearest_donors),
                "nearest_analogue_all_documented_acceptors": pipe(all_nearest_acceptors),
                "nearest_analogue_all_documented_donors": pipe(all_nearest_donors),
                "nearest_analogue_evidence_boundary": (
                    "nearest characterized enzyme is outside the charless OG; analogue evidence only"
                    if panel_label == "charless_og"
                    else "not applicable; same-OG evidence is reported separately"
                ),
                "primary_donor_type": primary_type,
                "primary_donor_score": row["predicted_donor_1_score"],
                "primary_donors": pipe(primary_donors),
                "optional_primary_donor": pipe(optional_donors),
                "secondary_donor_type": secondary_type,
                "secondary_donor_score": row["predicted_donor_2_score"],
                "secondary_sentinel_donor": secondary_sentinel,
                "secondary_sentinel_basis": sentinel_basis,
                "stage_1_donors": pipe(stage_1_donors),
                "acceptor_superclass_1": superclass_values[0][0],
                "acceptor_superclass_1_evidence": superclass_values[0][2],
                "acceptor_superclass_1_panel": pipe(superclass_values[0][1]),
                "acceptor_superclass_2": superclass_values[1][0],
                "acceptor_superclass_2_evidence": superclass_values[1][2],
                "acceptor_superclass_2_panel": pipe(superclass_values[1][1]),
                "acceptor_superclass_3": superclass_values[2][0],
                "acceptor_superclass_3_evidence": superclass_values[2][2],
                "acceptor_superclass_3_panel": pipe(superclass_values[2][1]),
                "stage_1_design": "top-ranked acceptor superclass x primary donor panel plus one secondary sentinel",
                "stage_1_n_acceptors": len(top_acceptors),
                "stage_1_n_donors": len(stage_1_donors),
                "stage_1_n_substrate_pairs": len(top_acceptors) * len(stage_1_donors),
                "expanded_n_acceptors": len(all_acceptors),
                "expanded_n_donors": len(stage_1_donors),
                "expanded_n_substrate_pairs": len(all_acceptors) * len(stage_1_donors),
                "acceptor_selection_boundary": (
                    "database/lab-custody representatives; OG matching is impossible because the OG has no characterized member"
                    if panel_label == "charless_og"
                    else "OG-known hypotheses use documented same-OG acceptors when available; OG-new hypotheses use database/lab-custody representatives"
                ),
            }
        )

    donor_fields = (
        "panel_rank", "donor_type", "donor", "screen_tier", "acquisition", "precursor",
        "precursor_cas", "custody_status", "custody_names", "precursor_custody_names",
        "pubchem_cid", "inchi_key", "og_known_candidates",
        "og_characterized_enzymes", "n_og_reactions", "nearest_charless_candidates",
        "nearest_characterized_analogues", "n_nearest_analogue_reactions", "n_funczymedb_enzymes",
        "n_funczymedb_reactions", "note",
    )
    candidate_fields = tuple(candidate_rows[0])
    write_tsv(args.donor_output, donor_fields, donor_rows)
    write_tsv(args.candidate_output, candidate_fields, candidate_rows)
    print(
        f"Wrote {len(donor_rows)} donor representatives and {len(candidate_rows)} "
        f"candidate-specific assay designs"
    )


if __name__ == "__main__":
    main()
