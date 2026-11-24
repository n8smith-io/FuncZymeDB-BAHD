#!/usr/bin/env python3
"""Build the frozen eight-enzyme 2-donor x 3-acceptor review table.

Run in the fz environment. Evidence is explicitly curated from workbook
Summary and the tentative/audit signals shown in the assay figures.
"""
import csv
import hashlib
import json
import posixpath
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/assay"
WORKBOOK = OUT / "BAHD_assay_results_combined.xlsx"
PANEL = ROOT / "results/candidate_sets/characterized_og_donor_superclass_expansion/frozen_8_candidate_assay_design.tsv"
REFERENCE = ROOT / "data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference"
AUDIT = OUT / "missing_hit_audit/findings.tsv"
GROUPS = {
    "FL": "Flavonoids", "IF": "Isoflavonoids", "OA": "Ornithine alkaloids",
    "ST": "Steroids", "PhP": "Phenylpropanoids (C6-C3)",
}
ALIPHATIC = ("aliphatic",)
AROMATIC = ("aromatic",)
BOTH = ("aromatic", "aliphatic")
ORDER = {"Confirmed": 0, "Probable": 1, "Tentative": 2, "Candidate": 3}


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_workbook(path):
    """Read values and retain original Excel row numbers without Excel dependencies."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    result = {}
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(t.text or "" for t in item.findall(".//s:t", ns))
                       for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        rels = {r.get("Id"): r.get("Target") for r in
                ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        for sheet in workbook.find("s:sheets", ns):
            target = rels[sheet.get(
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")]
            target = (target.lstrip("/") if target.startswith("/")
                      else posixpath.normpath("xl/" + target))
            rows = {}
            for row in ET.fromstring(archive.read(target)).findall("s:sheetData/s:row", ns):
                cells = {}
                for cell in row:
                    value = cell.find("s:v", ns)
                    if cell.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
                    elif value is not None:
                        value = value.text
                        if cell.get("t") == "s":
                            value = strings[int(value)]
                        elif cell.get("t") not in ("str", "e"):
                            value = float(value)
                    else:
                        continue
                    cells[cell.get("r").rstrip("0123456789")] = value
                rows[int(row.get("r"))] = cells
            headers = rows[1]
            result[sheet.get("name")] = {
                number: {headers[col]: value for col, value in cells.items()}
                for number, cells in rows.items() if number != 1
            }
    return result


def collect_evidence(workbook):
    evidence = []

    def add(sheet, rows, enzymes, donors, status, activity, note="", expected_group=None):
        sources = [workbook[sheet][r] for r in rows]
        source = sources[0]
        group = source["Group"]
        if expected_group is not None:
            assert group == expected_group
        assert all(s["Group"] == group for s in sources)
        mz = source["Observed m/z"]
        rt = source["RT (min)"]
        identifier = ("S" if sheet == "Summary" else "C") + "-".join(map(str, rows))
        if sheet == "Summary":
            assert source["Verdict"] == status
        else:
            assert all(s["Call"] in ("Strong", "Possible") for s in sources)
        for enzyme in enzymes:
            evidence.append({
                "evidence_id": identifier, "enzyme_number": enzyme,
                "acceptor_superclass": GROUPS[group], "donor_types": donors,
                "status": status, "activity": activity, "mz": mz, "rt_min": rt,
                "source": f"{sheet} row(s) {','.join(map(str, rows))}",
                "caveat": note,
            })

    # Summary row 3 is the positive-mode corroboration of row 2, not a new activity.
    add("Summary", [2, 3], [2], ALIPHATIC, "Confirmed", "Acetyl-isoquercitrin",
        "Both polarities; G2 minor peaks at RT 0.916 and 1.241 included, not separate activities")
    add("Summary", [4], [6], AROMATIC, "Confirmed", "Benzoyl-daidzin")
    add("Summary", [5], [6], ALIPHATIC, "Confirmed", "Isovaleryl-daidzin")
    add("Summary", [6], [6], ALIPHATIC, "Probable", "Isobutyryl-daidzin")
    add("Summary", [7], [8], ALIPHATIC, "Probable", "Diacetylspermidine",
        "Substantial background; 7x Vec")
    add("Summary", [8], [7], ALIPHATIC, "Probable", "DOC isobutyrate",
        "Proposed 21-O ester; 5x Vec with background")
    add("Summary", [9], [2], ALIPHATIC, "Tentative", "Isobutyryl-isoquercitrin",
        "Weak; no MS/MS")
    add("Summary", [10], [6], AROMATIC, "Tentative", "Benzoyl-isoquercitrin",
        "Weak; no MS/MS")
    add("Summary", [11], [6], BOTH, "Tentative",
        "p-Coumaroyl-daidzin OR cinnamoyl-genistin OR benzoyl+acetyl-daidzin",
        "One unresolved feature; aliphatic assignment ONLY if benzoyl+acetyl alternative is correct; "
        "listed in both compatible donor rows, not independent donor validation")
    add("Summary", [12], [6], ALIPHATIC, "Tentative",
        "Succinyl-daidzin OR diacetyl-genistin", "One unresolved feature; low confidence")
    add("Summary", [13], [1], ALIPHATIC, "Tentative", "Triacetylspermidine",
        "3.6x Vec; no MS/MS")
    add("Summary", [14], [1, 4, 5, 8], ALIPHATIC, "Tentative", "Succinylspermidine",
        "Shared increase across OA enzymes; possible preparation effect; no MS/MS")
    add("Summary", [15], [1, 8], ALIPHATIC, "Tentative", "Acetylagmatine",
        "Blank-contaminated; no MS/MS")

    add("Candidate hits", [4], [6], ALIPHATIC, "Candidate", "Acetyl-isoquercitrin",
        "Secondary G6 signal; G6 area 1012730; no MS/MS; not the confirmed G2 RT 1.076 peak")
    add("Candidate hits", [6], [4], ALIPHATIC, "Candidate", "Isovaleryl-naringin mass match",
        "3.8x Vec; co-elutes with substrate; no MS/MS")
    add("Candidate hits", [19], [2], AROMATIC, "Candidate", "Benzoyl-daidzin early mass match",
        "3.7x Vec; earlier than substrate; no MS/MS")
    add("Candidate hits", [28], [3], ALIPHATIC, "Candidate", "Malonyl-daidzin mass match",
        "Chloride adduct only; 4.3x Vec; no MS/MS")
    add("Candidate hits", [29], [7], ALIPHATIC, "Tentative", "Isobutyryl-daidzin",
        "Weak G7 feature mentioned in Summary 6; formate adduct only; no MS/MS")
    add("Candidate hits", [30], [6], AROMATIC, "Candidate", "Additional benzoyl-daidzin peak",
        "Chloride adduct only; no MS/MS; distinct RT from confirmed product")
    add("Candidate hits", [31], [5], ALIPHATIC, "Candidate",
        "Coniferyl alcohol + succinyl + isovaleryl mass match",
        "Near area cutoff; earlier than substrate; no MS/MS; identity unresolved")
    add("Candidate hits", [32, 33, 34], [5, 8], AROMATIC, "Candidate",
        "Coniferyl+cinnamoyl OR cinnamyl+cinnamoyl OR cinnamyl+feruloyl",
        "One feature, three assignments; G5/G8 each about 105000 area; no MS/MS")
    add("Candidate hits", [35, 36], [7], ALIPHATIC, "Candidate", "Trace acetyl-isoquercitrin",
        "Two adducts of one feature; MS/MS from G2, not G7; possible carryover")
    add("Candidate hits", [45], [8], ALIPHATIC, "Candidate",
        "Additional succinylspermidine peak", "4x Vec; no MS/MS")
    add("Candidate hits", [58, 59], [8], ALIPHATIC, "Candidate",
        "Spermidine+acetyl+malonyl+isovaleryl OR spermidine+acetyl+succinyl+isobutyryl",
        "One ambiguous feature; area 120900; no MS/MS")
    add("Candidate hits", [60], [4], BOTH, "Candidate",
        "Putrescine+p-coumaroyl+isovaleryl mass match",
        "Mixed aromatic/aliphatic assignment listed in BOTH compatible rows; "
        "one feature, not independent donor validation; area 104333; no MS/MS")
    covered_summary = {int(n) for e in evidence if e["source"].startswith("Summary")
                       for n in e["source"].split()[-1].split(",")}
    assert covered_summary == {n for n, r in workbook["Summary"].items()
                               if r.get("Verdict") in ("Confirmed", "Probable", "Tentative")}
    return evidence


def main():
    panel = read_tsv(PANEL)
    selected_ids = {r["fasta_id"] for r in panel}
    evidence = collect_evidence(read_workbook(WORKBOOK))
    predictions = {}
    for name in ("donor", "acceptor"):
        with np.load(REFERENCE / f"predictions_{name}.npz", allow_pickle=False) as archive:
            ids = archive["reference_ids"]
            nodes = archive["node_names"]
            scores = archive["calibrated_probability"]
            predictions[name] = {
                (str(enzyme), str(node)): float(scores[i, j])
                for i, enzyme in enumerate(ids)
                if str(enzyme) in selected_ids
                for j, node in enumerate(nodes)
            }
    output = []
    assigned = set()
    summaries = []
    for enzyme in sorted(panel, key=lambda r: int(r["global_order"])):
        number = int(enzyme["global_order"])
        fasta = enzyme["fasta_id"]
        enzyme_rows = []
        for donor in BOTH:
            donor_score = predictions["donor"][fasta, f"donor::{donor}"]
            prefix = "primary" if donor == enzyme["primary_donor_type"] else "secondary"
            assert abs(donor_score - float(enzyme[f"{prefix}_donor_score"])) <= 0.000051
            for rank in (1, 2, 3):
                superclass = enzyme[f"acceptor_superclass_{rank}"]
                acceptor_score = predictions["acceptor"][fasta, f"superclass::{superclass}"]
                matches = sorted(
                    [e for e in evidence if e["enzyme_number"] == number
                     and e["acceptor_superclass"] == superclass and donor in e["donor_types"]],
                    key=lambda e: (ORDER[e["status"]], e["evidence_id"]),
                )
                assigned.update((e["enzyme_number"], e["evidence_id"]) for e in matches)
                descriptions = [
                    f"[{e['status']}; {e['evidence_id']}] {e['activity']} "
                    f"(m/z {e['mz']:.5f}, RT {e['rt_min']:.3f} min)"
                    + (f" — {e['caveat']}" if e["caveat"] else "")
                    for e in matches
                ]
                enzyme_rows.append({
                    "enzyme": f"G{number}", "enzyme_number": number, "pair_rank": 0,
                    "donor_type": donor, "acceptor_superclass": superclass,
                    "donor_score": donor_score, "acceptor_superclass_score": acceptor_score,
                    "score_sum": donor_score + acceptor_score,
                    "preliminary_activities": " | ".join(descriptions),
                    "strongest_evidence": matches[0]["status"] if matches else "",
                    "has_confirmed_or_probable": any(e["status"] in ("Confirmed", "Probable") for e in matches),
                    "listed_evidence_count": len(matches),
                    "evidence_sources": " | ".join(e["source"] for e in matches),
                    "acceptor_rank": rank, "donor_rank": 1 if prefix == "primary" else 2,
                    "fasta_id": fasta, "orthogroup": enzyme["orthogroup"],
                })
        enzyme_rows.sort(key=lambda r: (-r["score_sum"], r["acceptor_rank"], r["donor_rank"]))
        for rank, row in enumerate(enzyme_rows, 1):
            row["pair_rank"] = rank
        output.extend(enzyme_rows)
        summaries.append({
            "enzyme": f"G{number}",
            "first_preliminary_pair_rank": next((r["pair_rank"] for r in enzyme_rows if r["preliminary_activities"]), None),
            "first_confirmed_or_probable_pair_rank": next((r["pair_rank"] for r in enzyme_rows if r["has_confirmed_or_probable"]), None),
        })
    assert Counter(r["enzyme_number"] for r in output) == {i: 6 for i in range(1, 9)}
    assert len({(r["enzyme"], r["donor_type"], r["acceptor_superclass"]) for r in output}) == 48
    assert assigned == {(e["enzyme_number"], e["evidence_id"]) for e in evidence}
    assert sum(r["has_confirmed_or_probable"] for r in output) == 5
    target = OUT / "BAHD_assay_ranked_donor_acceptor_activities.tsv"
    write_tsv(target, output)
    unassigned = [r for r in read_tsv(AUDIT) if r["assessment"] == "Unresolved non-target feature"]
    for row in unassigned:
        row["mapping_note"] = "No product/donor identity; cannot assign to any donor x acceptor row. Assay group alone does not establish acceptor identity."
    write_tsv(target.with_name(target.stem + "_unassigned.tsv"), unassigned)
    write_tsv(target.with_name(target.stem + "_evidence.tsv"), [
        {**e, "donor_types": " | ".join(e["donor_types"])} for e in evidence
    ])
    sources = [WORKBOOK, PANEL, AUDIT, Path(__file__),
               *[REFERENCE / f"predictions_{name}.npz" for name in ("donor", "acceptor")]]
    metadata = {
        "rows": len(output), "rows_per_enzyme": 6, "enzyme_order": "G1-G8",
        "ranking": "Descending full-precision donor calibrated_probability + acceptor superclass calibrated_probability; each type/class score counted once. Sum ranges 0-2 and is not a joint probability.",
        "scope": "All non-rejected Summary preliminary activities plus tentative/audit candidates shown in the assay figures, including weak PhP matches. Excludes rejected products and unselected background/nonspecific mass matches.",
        "blank_meaning": "No included preliminary activity reported for this row; not an established biological negative or proof of complete experimental coverage.",
        "confidence": "Workbook-internal, single-injection preliminary evidence. Candidate and Tentative are not validated activity. No promotion of confidence and no change to confirmed/probable Hit@3 (4/8).",
        "deduplication": "Repeated polarities, co-eluting adducts and isobaric alternatives grouped; different unresolved RT peaks retained. G6 weak and G7 trace features do not inherit G2 confirmation.",
        "mixed_donors": "Unresolved/mixed assignments appear in every compatible donor row with the same evidence_id and explicit caveat. These are not independent donor validations; row evidence counts are not counts of unique products.",
        "unassigned": "Three audit features without identities are in the companion unassigned TSV, not forced into activity rows.",
        "evidence_records": len(evidence), "ranking_summary": summaries,
        "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(target)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
