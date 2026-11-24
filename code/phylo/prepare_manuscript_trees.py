#!/usr/bin/env python3
"""Prepare the plot annotations for the inferred database and assay BAHD trees."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from Bio import Phylo, SeqIO

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "data/viz/manuscript/figure3"
OUTPUT = ROOT / "results/phylogeny/manuscript_trees"
DATABASE_FASTA = ROOT / "data/database/BAHDv8.pfam.fa"
DATABASE = ROOT / "data/database/BAHDv8.pfam.og.json"
ASSAY_FASTAS = (ROOT / "data/phylo/BAHDv8_XYchar/assay_sequences.fa",
               INPUTS / "validation_sequences.fa")
ASSAY_TABLE = INPUTS / "assay_annotations.tsv"
ANNOTATOR = Path(__file__).with_name("itol_tree_annotation.py")
CLADE_MAP = INPUTS / "og_to_clade.tsv"
PUBLISHED_ORDER = INPUTS / "published_tip_order.txt"
COLORS = ROOT / "data/viz/color_choices.json"


def fasta_sequences(paths):
    sequences = {}
    for path in paths:
        for record in SeqIO.parse(path, "fasta"):
            if record.id in sequences:
                raise ValueError(f"Duplicate FASTA identifier {record.id} in {path}")
            sequences[record.id] = str(record.seq).upper().replace("-", "").removesuffix("*")
    return sequences


def prepare(directory, variant):
    prefix = directory / variant / "BAHD"
    tree_path = prefix.with_suffix(".treefile")
    report_path = prefix.with_suffix(".iqtree")
    alignment_path = prefix.with_suffix(".msa.fa")
    tree = Phylo.read(tree_path, "newick")
    report = report_path.read_text()
    model_match = re.search(r"^Best-fit model according to BIC:\s*(.+)$", report, re.MULTILINE)
    if not model_match:
        raise ValueError(f"No selected model in {report_path}")
    seed_match = re.search(r"^Random seed number:[ \t]*(\d+)$", report, re.MULTILINE)
    if not seed_match:
        raise ValueError(f"No random seed in {report_path}")
    fastas = [DATABASE_FASTA]
    if variant == "assayed":
        with ASSAY_TABLE.open(newline="") as handle:
            assays = list(csv.DictReader(handle, delimiter="\t"))
        if {row["id_in_tree"] for row in assays} != fasta_sequences(ASSAY_FASTAS).keys() or len(assays) != 10:
            raise ValueError("Assay table must match the two OG and eight AI validation FASTA records")
        if len({row["plot_label"] for row in assays}) != len(assays):
            raise ValueError("Each assayed tip needs a unique plot label")
        fastas.extend(ASSAY_FASTAS)
    names = [tip.name for tip in tree.get_terminals()]
    reference = fasta_sequences(fastas)
    expected = set(reference)
    if fasta_sequences([alignment_path]) != reference:
        raise ValueError(f"Aligned sequences in {alignment_path} differ from the manuscript FASTA inputs")
    if set(names) != expected or len(names) != len(expected):
        raise ValueError(f"Unexpected tips in {tree_path}. Missing {sorted(expected - set(names))}, "
                         f"extra {sorted(set(names) - expected)}.")
    if not any(node.confidence is not None for node in tree.get_nonterminals()):
        raise ValueError(f"No bootstrap support found in {tree_path}")

    output = prefix.with_name("figure3")
    command = [
        sys.executable, str(ANNOTATOR), "--tree", str(tree_path), "--json_db", str(DATABASE),
        "--output-tree", str(output.with_suffix(".itol.tree")),
        "--donor-type-out", str(output) + "_donor_type.itol.txt",
        "--acceptor-superclass-out", str(output) + "_acceptor_categories.itol.txt",
        "--og-range-out", str(output) + "_og_ranges.itol.txt",
        "--clade-no-subclade-range-out", str(output) + "_clade_only_labels.itol.txt",
        "--clade-label-out", str(output) + "_clade_labels.itol.txt",
        "--og-to-clade", str(CLADE_MAP), "--color-choices", str(COLORS),
        "--og-range-lighten", "0.3", "--separate-adjacent-og-colors",
        "--display-tip-order", str(PUBLISHED_ORDER),
        "--clade-tip", "Clade_3", "Epep_BAHD8_NA",
        "--clade-tip", "Clade_3", "Epep_BAHD6_NA",
        "--clade-tip", "Clade_3", "Bser_AT1_QXN66176.1",
    ]
    # Apply assay activities temporarily. OG/clade sectors use database members.
    with tempfile.TemporaryDirectory() as temporary:
        if variant == "assayed":
            extra = Path(temporary) / "assays.tsv"
            with extra.open("w", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow(["id_in_tree", "OG", "donor_type", "acceptor_superclass"])
                writer.writerows((r["id_in_tree"], "", r["donor_type"], r["acceptor_superclass"])
                                 for r in assays)
            command.extend(["--extra-seq-tsv", str(extra)])
        subprocess.run(command, check=True)

    sources = [tree_path, report_path, alignment_path, *fastas, DATABASE, COLORS, CLADE_MAP, PUBLISHED_ORDER,
               ANNOTATOR, Path(__file__), Path(__file__).with_name("build_manuscript_trees.sh")]
    if variant == "assayed":
        sources.append(ASSAY_TABLE)
    output.with_suffix(".provenance.json").write_text(json.dumps({
        "variant": variant, "n_tips": len(names), "tree_type": "IQ-TREE maximum likelihood (.treefile)",
        "model": model_match[1], "bootstrap_replicates": 1000, "seed": int(seed_match[1]),
        "source_sha256": {
            str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("database", "assayed"), action="append")
    parser.add_argument("--tree-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for variant in args.variant or ("database", "assayed"):
        prepare(args.tree_dir.resolve(), variant)
