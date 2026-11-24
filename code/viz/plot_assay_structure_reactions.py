#!/usr/bin/env python3
"""Pair PyMOL residue-contribution maps with all curated positive assay signals.

Requires assay_residue_contributions.py outputs. Reactions are preliminary;
product attachment positions remain unspecified except the proposed DOC ester.
SVG chemistry/text remain vector; the PyMOL ray traces are embedded PNGs.

python code/viz/plot_assay_structure_reactions.py
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import subprocess
import textwrap
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/assay/residue_contributions"
OUT = ROOT / "results/figures/assay/structure_reactions"
NS = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", NS)
ET.register_namespace("xlink", XLINK)

# Reaction evidence is curated from the workbook Summary, not mass-only hits.
# Repeated detection of one product in two ion modes is represented once.
PANELS = [
    dict(enzyme="G2", label="Flavonoids", substrates=["Isoquercitrin"],
         reactions=[
             ("Acetyl-isoquercitrin", "Acetyl-CoA", "Strong", "187× vector in negative mode; supported in both polarities"),
             ("Isobutyryl-isoquercitrin", "Isobutyryl-CoA", "Tentative", "Weak feature; no MS/MS"),
         ]),
    dict(enzyme="G6", label="Isoflavonoids", substrates=["Daidzin"],
         reactions=[
             ("Benzoyl-daidzin", "Benzoyl-CoA", "Strong", "348× vector; multiple adducts and MS/MS"),
             ("Isovaleryl-daidzin", "Isovaleryl-CoA", "Strong", "Not detected in vector; multiple adducts and MS/MS"),
             ("Isobutyryl-daidzin", "Isobutyryl-CoA", "Probable", "86× vector"),
             ("p-Coumaroyl-daidzin / cinnamoyl-genistin / benzoyl+acetyl-daidzin", "Assignment unresolved", "Tentative", "One isobaric feature, m/z 561.1402 [M−H]⁻"),
             ("Succinyl-daidzin / diacetyl-genistin", "Assignment unresolved", "Tentative", "One isobaric feature, m/z 551.0952 [M+Cl]⁻"),
         ]),
    dict(enzyme="G7", label="Steroids", substrates=["DOC"],
         reactions=[
             ("DOC 21-O-isobutyrate", "Isobutyryl-CoA", "Probable", "5.0× vector; m/z 401.2683 [M+H]⁺"),
         ]),
    dict(enzyme="G8", label="Ornithine alkaloids", substrates=["Spermidine", "Agmatine"],
         reactions=[
             ("Diacetylspermidine", "Acetyl-CoA", "Probable", "7.3× vector; substantial background"),
             ("Succinylspermidine", "Succinyl-CoA", "Tentative", "Shared increase in G1, G4, G5 and G8"),
             ("Acetylagmatine", "Acetyl-CoA", "Tentative", "Blank-contaminated signal; shared with G1"),
         ]),
    dict(enzyme="G1", label="Ornithine alkaloids", substrates=["Spermidine", "Agmatine"],
         reactions=[
             ("Triacetylspermidine", "Acetyl-CoA", "Tentative", "3.6× vector; no MS/MS"),
             ("Succinylspermidine", "Succinyl-CoA", "Tentative", "Shared increase in G1, G4, G5 and G8"),
             ("Acetylagmatine", "Acetyl-CoA", "Tentative", "Blank-contaminated signal; shared with G8"),
         ]),
    dict(enzyme="G6", label="Flavonoids", substrates=["Isoquercitrin"],
         reactions=[
             ("Benzoyl-isoquercitrin", "Benzoyl-CoA", "Tentative", "Weak feature; no MS/MS"),
         ]),
    dict(enzyme="G7", label="Isoflavonoids", substrates=["Daidzin"],
         reactions=[
             ("Isobutyryl-daidzin", "Isobutyryl-CoA", "Tentative", "Weak feature; formate adduct only"),
         ]),
    dict(enzyme="G4", label="Ornithine alkaloids", substrates=["Spermidine"],
         reactions=[
             ("Succinylspermidine", "Succinyl-CoA", "Tentative", "Shared 2–4× increase; possible preparation effect"),
         ]),
    dict(enzyme="G5", label="Ornithine alkaloids", substrates=["Spermidine"],
         reactions=[
             ("Succinylspermidine", "Succinyl-CoA", "Tentative", "Shared 2–4× increase; possible preparation effect"),
         ]),
]
CIDS = {
    "DOC": 6166, "Isoquercitrin": 5280804, "Daidzin": 107971,
    "Genistin": 5281377, "Spermidine": 1102, "Agmatine": 199,
}
SPECIES = {"Zmay": "Maize", "Ptri": "Poplar", "Ccle": "Citrus",
           "Atha": "Arabidopsis", "Cmel": "Melon"}
INK = "#252832"
MUTED = "#666a75"
REVIEW_INK = "#888888"
AUDIT = ROOT / "results/assay/missing_hit_audit/findings.tsv"


def slug(panel):
    return panel["enzyme"] + "_" + panel["label"].lower().replace(" ", "_")


def element(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{NS}}}{tag}",
                         {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def text(parent, x, y, value, size=19, weight="normal", fill=INK, anchor="start"):
    node = element(parent, "text", x=x, y=y, font_size=size,
                   font_weight=weight, fill=fill, text_anchor=anchor,
                   font_family="DejaVu Sans, sans-serif")
    node.text = value
    return node


def multiline(parent, x, y, value, width=55, size=16, fill=MUTED, leading=21):
    lines = textwrap.wrap(value, width=width)
    for i, line in enumerate(lines):
        text(parent, x, y + leading * i, line, size=size, fill=fill)
    return len(lines) * leading


def svg_root(width, height):
    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(width), "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })
    element(root, "rect", width=width, height=height, fill="white")
    return root


def embedded_image(parent, path, x, y, width, height):
    encoded = base64.b64encode(path.read_bytes()).decode()
    n = element(parent, "image", x=x, y=y, width=width, height=height,
                preserveAspectRatio="xMidYMid meet")
    n.set(f"{{{XLINK}}}href", "data:image/png;base64," + encoded)


def compound_svg(mol, width=420, height=250):
    mol = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DSVG(width, height)
    d.drawOptions().useBWAtomPalette()
    d.drawOptions().bondLineWidth = 1.8
    d.drawOptions().padding = .06
    d.drawOptions().fixedFontSize = 17
    d.DrawMolecule(mol)
    d.FinishDrawing()
    return ET.fromstring(d.GetDrawingText())


def place_molecule(parent, mol, x, y, width, height):
    n = compound_svg(mol, width, height)
    n.set("x", str(x))
    n.set("y", str(y))
    parent.append(n)


def make_doc_product(doc):
    # The sole free OH in DOC is the C21 primary alcohol.
    hydroxyl = [a.GetIdx() for a in doc.GetAtoms()
                if a.GetAtomicNum() == 8 and a.GetTotalNumHs() == 1]
    if len(hydroxyl) != 1:
        raise ValueError("DOC must have exactly one free hydroxyl.")
    acyl = Chem.MolFromSmiles("C(=O)C(C)C")
    combo = Chem.RWMol(Chem.CombineMols(doc, acyl))
    combo.AddBond(hydroxyl[0], doc.GetNumAtoms(), Chem.BondType.SINGLE)
    product = combo.GetMol()
    Chem.SanitizeMol(product)
    if rdMolDescriptors.CalcMolFormula(product) != "C25H36O4":
        raise ValueError("Incorrect proposed DOC product formula.")
    return product


def render_structure(panel, check, args):
    """Write a genuine PyMOL ray trace, replay script and editable session."""
    from pymol import cmd

    name = slug(panel)
    out = args.output_dir / "structures"
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    if png.exists() and not args.rerender:
        return png
    table = pd.read_csv(args.contributions / f"{name}.tsv", sep="\t")
    cmd.reinitialize()
    cmd.set("max_threads", 4)
    reference = next(x for x in args.checks
                     if x["enzyme"] == "G7" and x["superclass"] == "Steroids")
    cmd.load(str(ROOT / reference["structure"]), "orientation_reference")
    cmd.orient("orientation_reference")
    reference_view = cmd.get_view()
    cmd.load(str(ROOT / check["structure"]), "enzyme")
    if panel["enzyme"] != "G7":
        cmd.align("enzyme and name CA", "orientation_reference and name CA")
    cmd.delete("orientation_reference")
    cmd.hide("everything")
    cmd.show("cartoon", "enzyme")
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_sampling", 14)
    cmd.set("cartoon_loop_radius", .3)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_opaque_background", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", .15)
    cmd.set("ambient", .55)
    cmd.set("antialias", 2)
    cmd.bg_color("white")
    cmap = matplotlib.colormaps["plasma"]
    commands = []
    for rank in range(101):
        rgb = list(map(float, cmap(rank / 100)[:3]))
        cmd.set_color(f"rank_{rank}", rgb)
        commands.append(f"set_color rank_{rank}, {rgb}")
    for row in table.itertuples():
        selection = f"enzyme and chain {row.chain} and resi {row.pdb_residue}"
        cmd.alter(selection, f"b={row.contribution_rank_percentile:.6f}")
        cmd.color(f"rank_{int(round(row.contribution_rank_percentile))}", selection)
    cmd.set_view(reference_view)
    cmd.turn("y", -25)
    cmd.turn("x", 15)
    cmd.zoom("enzyme", buffer=3)
    cmd.png(str(png), width=1350, height=1100, ray=1, quiet=1)
    cmd.save(str(out / f"{name}.pse"))
    pdb = out / f"{name}_rank.pdb"
    cmd.save(str(pdb), "enzyme")
    # Explicit color commands keep the session reproducible in ordinary PyMOL.
    pml = [
        "reinitialize", f"cd {out}", f"load {pdb.name}, enzyme",
        "hide everything", "show cartoon, enzyme", "bg_color white",
        "set cartoon_fancy_helices, 1", "set cartoon_flat_sheets, 1",
        "set orthoscopic, 1", *commands,
    ]
    for row in table.itertuples():
        pml.append(
            f"color rank_{int(round(row.contribution_rank_percentile))}, "
            f"enzyme and chain {row.chain} and resi {row.pdb_residue}"
        )
    pml.append("set_view (" + ", ".join(map(str, cmd.get_view())) + ")")
    (out / f"{name}.pml").write_text("\n".join(pml) + "\n")
    # Remove transparent margins without editing the scientific content.
    image = Image.open(png).convert("RGBA")
    box = image.getchannel("A").getbbox()
    if box:
        image.crop(box).save(png)
    return png


def draw_panel(parent, panel, check, image, molecules, y=0, letter=""):
    g = element(parent, "g", transform=f"translate(0,{y})")
    species, gene = check["fasta_id"].split("_", 1)
    text(g, 28, 35, f"{letter}  {panel['enzyme']}  |  {SPECIES[species]} · {gene}",
         size=23, weight="bold")
    text(g, 28, 64, f"Prediction colored: {panel['label']}", size=17, fill=MUTED)
    embedded_image(g, image, 20, 82, 400, 278)
    text(g, 28, 386, f"Platt p = {check['frozen_probability']:.3f}   ·   "
         f"ESMFold2 mean pLDDT = {100*check['plddt_mean']:.1f}",
         size=15, fill=MUTED)
    substrates = panel["substrates"]
    if len(substrates) == 1:
        place_molecule(g, molecules[substrates[0]], 435, 100, 375, 235)
        text(g, 622, 360,
             "11-Deoxycorticosterone (DOC)" if substrates[0] == "DOC" else substrates[0],
             size=18, anchor="middle")
    else:
        for k, sub in enumerate(substrates):
            place_molecule(g, molecules[sub], 435, 93 + k * 140, 375, 100)
            text(g, 622, 213 + k * 140, sub, size=18, anchor="middle")
    element(g, "line", x1=835, y1=218, x2=955, y2=218,
            stroke=INK, stroke_width=2.5)
    element(g, "path", d="M 943 211 L 955 218 L 943 225",
            fill="none", stroke=INK, stroke_width=2.5)
    text(g, 895, 188, "Acyl-CoA", size=16, anchor="middle")
    text(g, 895, 247, "CoA-SH", size=16, anchor="middle", fill=MUTED)
    if substrates == ["DOC"]:
        place_molecule(g, molecules["DOC product"], 995, 72, 540, 240)
        text(g, 1265, 335, "DOC 21-O-isobutyrate (proposed)", size=19, anchor="middle")
        text(g, 1265, 363, "PROBABLE · Isobutyryl-CoA · 5.0× vector", size=16, anchor="middle")
        text(g, 1265, 388, "Observed [M+H]⁺ 401.2683", size=15, anchor="middle", fill=MUTED)
    else:
        reactions = panel["reactions"]
        starts = {
            1: [165], 2: [120, 242], 3: [90, 190, 290],
            5: [83, 143, 203, 263, 345],
        }[len(reactions)]
        for yy, (product, donor, status, note) in zip(starts, reactions):
            compact = len(reactions) == 5
            size = 16 if compact else 19
            review = status == "Tentative"
            ink = REVIEW_INK if review else INK
            if review:
                element(g, "rect", x=986, y=yy-18, width=560,
                        height=76 if compact else 112, rx=5, fill="#f2f2f2")
            product_height = multiline(g, 995, yy, product, width=59,
                                       size=size, fill=ink, leading=19)
            text(g, 995, yy + product_height + 2,
                 f"{status.upper()}  ·  {donor}",
                 size=13 if compact else 15, weight="bold", fill=ink)
            if not compact:
                multiline(g, 995, yy + product_height + 26, note,
                          width=64, size=14, leading=18,
                          fill=ink if review else MUTED)
            elif "unresolved" in donor.lower():
                text(g, 995, yy + product_height + 20,
                     "Isobaric alternatives; identity unresolved", size=12, fill=ink)
        if panel["label"] == "Isoflavonoids" and panel["enzyme"] == "G6":
            text(g, 435, 386, "Genistin is an alternative acceptor for the ambiguous features.",
                 size=13, fill=MUTED)
        elif panel["label"] == "Ornithine alkaloids":
            text(g, 995, 395, "Acylation positions unresolved; shared signals are not enzyme-specific.",
                 size=12, fill=MUTED)
        else:
            text(g, 995, 395, "Product acylation positions unresolved.", size=13, fill=MUTED)
    element(g, "line", x1=28, y1=418, x2=1550, y2=418,
            stroke="#dedfe4", stroke_width=1)
    return g


def header(root, subtitle):
    text(root, 28, 42, "BAHD assay signals alongside residue-level prediction contributions",
         size=29, weight="bold")
    text(root, 28, 76, subtitle, size=18, fill=MUTED)
    cmap = matplotlib.colormaps["plasma"]
    for i in range(200):
        color = matplotlib.colors.to_hex(cmap(i / 199))
        element(root, "rect", x=30 + 2.2*i, y=103, width=2.3, height=15, fill=color)
    text(root, 30, 141, "Lowest signed contribution", size=14, fill=MUTED)
    text(root, 470, 141, "Highest", size=14, fill=MUTED, anchor="end")
    text(root, 525, 117, "Within-enzyme/class percentile rank (0–100)", size=16)
    text(root, 525, 142, "Contextual model contributions; not catalytic-site or mutation effects.",
         size=15, fill=MUTED)


def footer(root, y, max_drift):
    lines = [
        "Light-gray entries are tentative signals or audit candidates, not validated enzyme activities. Strong = workbook Confirmed; probable remains preliminary.",
        "Missing MS/MS, shared/blank signals, carryover, near-threshold areas and ambiguous assignments can explain gray entries. Unassigned features have no product identity.",
        "One injection per sample; original chromatograms/raw spectra unavailable. Replicates and targeted validation are required before upgrading these candidates.",
        "Gray entries are excluded from confirmed/probable scoring: acceptor Hit@3 = 4/8 (confirmed only: 2/8). Extra products/adducts do not add enzyme-level hits.",
        "Plasma structure colors explain the acceptor superclass, not a compound, donor or catalytic site. Proposed products do not establish attachment positions.",
        f"CPU reconstruction: maximum probability difference from frozen GPU predictions = {max_drift:.5f}.",
    ]
    for i, line in enumerate(lines):
        text(root, 28, y + 23*i, line, size=14, fill=MUTED)


def review_appendix(root, findings, y=0):
    """Show every audit flag without inventing structures or reaction identities."""
    text(root, 28, y + 35, "Unvalidated review signals — workbook audit", size=26, weight="bold")
    text(root, 28, y + 66,
         "Light gray: review only; includes weak mass matches and unidentified features. None is an additional confirmed/probable hit.",
         size=16, fill=MUTED)
    yy = y + 88
    for row in findings:
        # Dynamic height preserves the full caveat and exact workbook reference.
        title = f"{row['enzyme']}  |  {row['signal']}"
        details = (f"m/z {row['mz']}  |  RT {row['rt_min']} min  |  "
                   f"{row['sheet']}, row(s) {row['sheet_rows']}. {row['detail']}")
        title_lines = textwrap.wrap(title, width=130)
        detail_lines = textwrap.wrap(details, width=173)
        height = 18 + 22*len(title_lines) + 19*len(detail_lines)
        element(root, "rect", x=28, y=yy, width=1522, height=height, rx=5, fill="#eeeeee")
        for j, line in enumerate(title_lines):
            text(root, 42, yy+24+22*j, line, size=17, weight="bold", fill=REVIEW_INK)
        for j, line in enumerate(detail_lines):
            text(root, 42, yy+24+22*len(title_lines)+19*j, line, size=14, fill="#777777")
        yy += height + 10
    return yy


def export(root, stem, png_width=1800):
    ET.ElementTree(root).write(stem.with_suffix(".svg"), encoding="utf-8", xml_declaration=True)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(stem.with_suffix(".pdf")),
                    str(stem.with_suffix(".svg"))], check=True)
    subprocess.run(["rsvg-convert", "-w", str(png_width), "-o", str(stem.with_suffix(".png")),
                    str(stem.with_suffix(".svg"))], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contributions", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--rerender", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.contributions / "manifest.json").read_text())
    args.checks = manifest["checks"]
    checks = {(x["enzyme"], x["superclass"]): x for x in args.checks}
    properties = json.loads((args.contributions / "compound_structures_pubchem.json").read_text())
    mol_by_cid = {}
    for record in properties["PropertyTable"]["Properties"]:
        mol = Chem.MolFromSmiles(record["SMILES"])
        if mol is None or rdMolDescriptors.CalcMolFormula(mol) != record["MolecularFormula"]:
            raise ValueError(f"Invalid PubChem structure: {record['CID']}")
        mol_by_cid[record["CID"]] = mol
    molecules = {name: mol_by_cid[cid] for name, cid in CIDS.items()}
    molecules["DOC product"] = make_doc_product(molecules["DOC"])
    chemistry = args.output_dir / "chemistry"
    chemistry.mkdir(exist_ok=True)
    for name, mol in molecules.items():
        ET.ElementTree(compound_svg(mol)).write(
            chemistry / f"{name.replace(' ', '_')}.svg", encoding="utf-8", xml_declaration=True
        )
    max_drift = max(c["probability_absolute_error"] for c in args.checks)
    with AUDIT.open() as handle:
        findings = list(csv.DictReader(handle, delimiter="\t"))
    images = {}
    for panel in PANELS:
        key = (panel["enzyme"], panel["label"])
        print("Rendering", slug(panel), flush=True)
        images[key] = render_structure(panel, checks[key], args)
        individual = svg_root(1580, 790)
        header(individual, "Preliminary assignments · light-gray tentative entries are excluded from confirmed/probable scores")
        draw_panel(individual, panel, checks[key], images[key], molecules, y=170)
        footer(individual, 620, max_drift)
        export(individual, args.output_dir / slug(panel))

    full = svg_root(1580, 6000)
    header(full, "9 curated enzyme–class views · light-gray tentative signals · audit appendix includes additional candidates")
    for i, panel in enumerate(PANELS):
        key = (panel["enzyme"], panel["label"])
        draw_panel(full, panel, checks[key], images[key], molecules,
                   y=170 + 430*i, letter=chr(65+i))
    end = review_appendix(full, findings, y=170 + 430*len(PANELS))
    footer(full, end + 30, max_drift)
    full.set("height", str(end + 185))
    full.set("viewBox", f"0 0 1580 {end + 185}")
    full[0].set("height", str(end + 185))
    export(full, args.output_dir / "all_positive_enzyme_structure_reactions", png_width=1580)
    for page in range(3):
        root = svg_root(1580, 1650)
        header(root, f"Curated signals, including unvalidated tentative entries · page {page+1} of 5")
        for k, panel in enumerate(PANELS[page*3:(page+1)*3]):
            key = (panel["enzyme"], panel["label"])
            draw_panel(root, panel, checks[key], images[key], molecules,
                       y=170 + 430*k, letter=chr(65+page*3+k))
        footer(root, 1490, max_drift)
        export(root, args.output_dir / f"structure_reactions_page_{page+1}")
    for page in range(2):
        root = svg_root(1580, 1650)
        end = review_appendix(root, findings[page*7:(page+1)*7])
        text(root, 28, 1435, f"Audit appendix · page {page+4} of 5", size=16, fill=MUTED)
        if end > 1410:
            raise ValueError("Review appendix exceeds page content area.")
        footer(root, 1490, max_drift)
        export(root, args.output_dir / f"structure_reactions_page_{page+4}")
    subprocess.run(
        ["pdfunite", *[str(args.output_dir / f"structure_reactions_page_{i}.pdf")
                       for i in range(1, 6)],
         str(args.output_dir / "assay_structure_reactions.pdf")],
        check=True,
    )
    # Preserve a machine-readable record of exactly which reactions are shown.
    (args.output_dir / "reaction_panel_manifest.json").write_text(json.dumps({
        "panels": PANELS, "compound_cids": CIDS,
        "attribution_manifest_sha256": hashlib.sha256((args.contributions / "manifest.json").read_bytes()).hexdigest(),
        "max_probability_drift": max_drift,
        "positive_scope": "Summary signals plus all 14 workbook audit flags in a separate light-gray review appendix. Tentative/candidate/unassigned signals are not validated activities.",
        "review_findings": findings,
        "review_audit_sha256": hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
        "scoring": {"confirmed_or_probable_hit_at_3": "4/8",
                    "confirmed_only_hit_at_3": "2/8", "gray_entries_counted": False},
        "regiochemistry": "Only DOC's proposed C21 ester is drawn explicitly. Other product structures/positions remain unresolved.",
        "rendering": "PyMOL 3.1.0a0 ray traces; RDKit 2024.9.6 vector substrate diagrams; librsvg export",
    }, indent=2) + "\n")
    print("Finished:", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
