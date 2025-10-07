#!/usr/bin/env python3
import argparse
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CATEGORY_DISPLAY_NAMES = {
    "class_results": "Class",
    "superclass_results": "Superclass",
    "pathway_results": "Pathway",
}


def _is_valid_string(value):
    if not isinstance(value, str):
        return bool(value)
    cleaned = value.strip()
    return bool(cleaned) and cleaned.upper() not in {"NA", "N/A", "NONE", "NULL"}


def _has_uniprot_id(enzyme_entry):
    seq_ids = enzyme_entry.get("sequence_ids") or {}
    candidates = (
        enzyme_entry.get("uniprot_id"),
        enzyme_entry.get("UniProt_ID"),
        seq_ids.get("UNIPROT_ID"),
        seq_ids.get("uniprot_id"),
    )
    return any(_is_valid_string(val) for val in candidates)


def _aggregate_enzymes_by_fasta(enzymes):
    aggregated = {}
    for enzyme_id, entry in enzymes.items():
        fasta_id = entry.get("fasta_id")
        if not _is_valid_string(fasta_id):
            continue
        record = aggregated.setdefault(
            fasta_id,
            {
                "fasta_id": fasta_id,
                "enzyme_ids": set(),
                "associated_compounds": set(),
                "structure_files": set(),
                "has_uniprot": False,
                "doi_set": set(),
                "pmid_set": set(),
            },
        )
        record["enzyme_ids"].add(enzyme_id)
        for name in entry.get("associated_compounds") or []:
            if _is_valid_string(name):
                record["associated_compounds"].add(name.strip())
        structures = [
            path.strip()
            for path in (entry.get("structure_files") or [])
            if _is_valid_string(path)
        ]
        record["structure_files"].update(structures)
        record["has_uniprot"] = record["has_uniprot"] or _has_uniprot_id(entry)
        for cit in entry.get("citations", []):
            doi = cit.get("DOI")
            if _is_valid_string(doi):
                record["doi_set"].add(doi.strip())
            pmid = cit.get("PMID")
            if _is_valid_string(pmid):
                record["pmid_set"].add(pmid.strip())
    return aggregated


def _collect_npclassifier_sets(compounds, predicate=None):
    categories = {
        "class_results": set(),
        "superclass_results": set(),
        "pathway_results": set(),
    }
    for cmpd in compounds.values():
        if predicate and not predicate(cmpd):
            continue
        npclassifier = cmpd.get("npclassifier") or {}
        for category in categories:
            values = npclassifier.get(category) or []
            for value in values:
                if _is_valid_string(value):
                    categories[category].add(value.strip())
    return categories


def _mean_enzyme_count(class_to_enzymes):
    counts = [len(enzyme_ids) for enzyme_ids in class_to_enzymes.values() if enzyme_ids]
    if not counts:
        return 0.0
    return sum(counts) / len(counts)


def _save_acceptor_histograms(
    acceptor_class_to_enzymes,
    mean_counts,
    fig_dir,
    base_name,
    class_types,
):
    saved_paths = {}
    for category in class_types:
        counts = [
            len(enzyme_ids)
            for enzyme_ids in acceptor_class_to_enzymes[category].values()
            if enzyme_ids
        ]
        counter = Counter(counts)
        fig_width = max(6.0, max(len(counter), 1) * 0.6)
        fig, ax = plt.subplots(figsize=(fig_width, 4.0))

        if counter:
            xs = sorted(counter)
            ys = [counter[x] for x in xs]
            ax.bar(xs, ys, width=0.8, color="#4C72B0")
            ax.set_xticks(xs)
            ax.set_xticklabels(xs, rotation=45, ha="right")
            mean_val = mean_counts.get(category, 0.0)
            ax.axvline(
                mean_val,
                color="red",
                linestyle="--",
                linewidth=1,
                label=f"mean = {mean_val:.2f}",
            )
            ax.legend()
            ax.set_xlim(min(xs) - 0.5, max(xs) + 0.5)
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_xticks([])

        display = CATEGORY_DISPLAY_NAMES.get(category, category.replace("_", " ").title())
        ax.set_title(f"Count of BAHD Interactions by Acceptor Natural Product {display}")
        ax.set_xlabel("Count of Enzymes")
        ax.set_ylabel("Count of Acceptor Classes")
        ax.margins(x=0.02)
        fig.tight_layout()

        fig_name = f"{base_name}_{category}.png"
        fig_path = os.path.join(fig_dir, fig_name)
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
        saved_paths[category] = fig_path

    return saved_paths


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute summary statistics on an enzyme/compound JSON database"
    )
    p.add_argument("db_file", help="Path to the JSON database file")
    p.add_argument(
        "--fig-dir",
        help="Directory to write generated figure files (default: alongside the database)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    in_path = args.db_file
    abs_in_path = os.path.abspath(in_path)
    base = os.path.basename(abs_in_path)
    name, _ = os.path.splitext(base)
    out_dir = os.path.dirname(abs_in_path)
    out_name = f"summary_stats_{name}.log"
    out_path = os.path.join(out_dir, out_name)

    fig_dir = args.fig_dir
    if fig_dir:
        fig_dir = os.path.abspath(fig_dir)
    else:
        fig_dir = out_dir
    os.makedirs(fig_dir, exist_ok=True)

    with open(abs_in_path, "r") as f:
        db = json.load(f)

    raw_enzymes = db.get("enzymes", {})
    unique_enzymes = _aggregate_enzymes_by_fasta(raw_enzymes)

    num_enzymes = len(unique_enzymes)
    unique_seqs = set(unique_enzymes.keys())
    num_unique_seqs = len(unique_seqs)

    unique_seqs_with_structures = {
        fasta_id
        for fasta_id, record in unique_enzymes.items()
        if record["structure_files"]
    }
    num_unique_seqs_with_structures = len(unique_seqs_with_structures)
    unique_seqs_without_structures = unique_seqs - unique_seqs_with_structures
    num_unique_seqs_without_structures = len(unique_seqs_without_structures)

    dois = set()
    pmids = set()
    for record in unique_enzymes.values():
        dois.update(record["doi_set"])
        pmids.update(record["pmid_set"])
    num_doi = len(dois)
    num_pmid = len(pmids)

    compounds = db.get("compounds", {})
    num_donors = sum(1 for c in compounds.values() if c.get("is_donor") is True)
    num_acceptors = sum(1 for c in compounds.values() if c.get("is_acceptor") is True)

    cmp_by_name = {
        c.get("canonical_name"): c
        for c in compounds.values()
        if "canonical_name" in c
    }

    enzymes_with_uniprot = sum(1 for record in unique_enzymes.values() if record["has_uniprot"])
    enzymes_with_structures = num_unique_seqs_with_structures

    enzymes_with_donors = 0
    enzymes_aliphatic_only = 0
    enzymes_with_aromatic = 0
    enzymes_with_both = 0

    for record in unique_enzymes.values():
        donors = [
            cmp_by_name[name]
            for name in record["associated_compounds"]
            if name in cmp_by_name and cmp_by_name[name].get("is_donor")
        ]
        if not donors:
            continue
        enzymes_with_donors += 1
        has_aliph = any(d.get("aliphatic") for d in donors)
        has_arom = any(d.get("aromatic") for d in donors)
        if has_aliph and not has_arom:
            enzymes_aliphatic_only += 1
        if has_arom:
            enzymes_with_aromatic += 1
        if has_aliph and has_arom:
            enzymes_with_both += 1

    npc_all = _collect_npclassifier_sets(compounds)
    npc_donors = _collect_npclassifier_sets(compounds, predicate=lambda c: c.get("is_donor"))
    npc_acceptors = _collect_npclassifier_sets(compounds, predicate=lambda c: c.get("is_acceptor"))

    class_types = ("class_results", "superclass_results", "pathway_results")
    donor_class_to_enzymes = {key: defaultdict(set) for key in class_types}
    acceptor_class_to_enzymes = {key: defaultdict(set) for key in class_types}

    for fasta_id, record in unique_enzymes.items():
        for cmp_name in record["associated_compounds"]:
            compound = cmp_by_name.get(cmp_name)
            if not compound:
                continue
            npclassifier = compound.get("npclassifier") or {}
            for category in class_types:
                values = npclassifier.get(category) or []
                cleaned_values = [
                    value.strip()
                    for value in values
                    if _is_valid_string(value)
                ]
                if compound.get("is_donor"):
                    dest = donor_class_to_enzymes[category]
                    for value in cleaned_values:
                        dest[value].add(fasta_id)
                if compound.get("is_acceptor"):
                    dest = acceptor_class_to_enzymes[category]
                    for value in cleaned_values:
                        dest[value].add(fasta_id)

    donor_mean_enzyme_counts = {
        category: _mean_enzyme_count(mapping)
        for category, mapping in donor_class_to_enzymes.items()
    }
    acceptor_mean_enzyme_counts = {
        category: _mean_enzyme_count(mapping)
        for category, mapping in acceptor_class_to_enzymes.items()
    }

    figure_base = f"summary_stats_{name}_acceptor"
    saved_histograms = _save_acceptor_histograms(
        acceptor_class_to_enzymes,
        acceptor_mean_enzyme_counts,
        fig_dir,
        figure_base,
        class_types,
    )
    rel_hist_paths = {
        category: os.path.relpath(path, start=out_dir)
        for category, path in saved_histograms.items()
    }

    sections = [
        (
            "Sequence Statistics",
            [
                ("number of enzymes with sequences", num_enzymes),
                ("number of enzymes with unique sequences", num_unique_seqs),
                ("unique sequences with structure files", num_unique_seqs_with_structures),
                (
                    "unique sequences without structure files",
                    num_unique_seqs_without_structures,
                ),
                ("enzymes with UniProt ID", enzymes_with_uniprot),
                ("enzymes with structure files", enzymes_with_structures),
            ],
        ),
        (
            "Citation Statistics",
            [
                ("number of papers (DOI)", num_doi),
                ("number of papers (PMID)", num_pmid),
            ],
        ),
        (
            "Compound Statistics",
            [
                ("number of donors", num_donors),
                ("number of acceptors", num_acceptors),
                ("enzymes with any donors", enzymes_with_donors),
                ("enzymes with aliphatic-only donors", enzymes_aliphatic_only),
                ("enzymes with aromatic-only donors", enzymes_with_aromatic),
                ("enzymes with both donor types", enzymes_with_both),
            ],
        ),
        (
            "NPClassifier Summary",
            [
                ("unique class_results (all compounds)", len(npc_all["class_results"])),
                (
                    "unique superclass_results (all compounds)",
                    len(npc_all["superclass_results"]),
                ),
                (
                    "unique pathway_results (all compounds)",
                    len(npc_all["pathway_results"]),
                ),
                (
                    "unique class_results (donors)", len(npc_donors["class_results"])),
                (
                    "unique superclass_results (donors)",
                    len(npc_donors["superclass_results"]),
                ),
                (
                    "unique pathway_results (donors)",
                    len(npc_donors["pathway_results"]),
                ),
                (
                    "unique class_results (acceptors)",
                    len(npc_acceptors["class_results"]),
                ),
                (
                    "unique superclass_results (acceptors)",
                    len(npc_acceptors["superclass_results"]),
                ),
                (
                    "unique pathway_results (acceptors)",
                    len(npc_acceptors["pathway_results"]),
                ),
                (
                    "mean enzymes per donor class_results",
                    f"{donor_mean_enzyme_counts['class_results']:.2f}",
                ),
                (
                    "mean enzymes per donor superclass_results",
                    f"{donor_mean_enzyme_counts['superclass_results']:.2f}",
                ),
                (
                    "mean enzymes per donor pathway_results",
                    f"{donor_mean_enzyme_counts['pathway_results']:.2f}",
                ),
                (
                    "mean enzymes per acceptor class_results",
                    f"{acceptor_mean_enzyme_counts['class_results']:.2f}",
                ),
                (
                    "mean enzymes per acceptor superclass_results",
                    f"{acceptor_mean_enzyme_counts['superclass_results']:.2f}",
                ),
                (
                    "mean enzymes per acceptor pathway_results",
                    f"{acceptor_mean_enzyme_counts['pathway_results']:.2f}",
                ),
            ],
        ),
        (
            "Generated Figures",
            [
                (
                    "acceptor class_results histogram",
                    rel_hist_paths["class_results"],
                ),
                (
                    "acceptor superclass_results histogram",
                    rel_hist_paths["superclass_results"],
                ),
                (
                    "acceptor pathway_results histogram",
                    rel_hist_paths["pathway_results"],
                ),
            ],
        ),
    ]

    with open(out_path, "w") as out:
        for section, rows in sections:
            out.write(f"{section}\n")
            for label, value in rows:
                out.write(f"  {label}: {value}\n")
            out.write("\n")

    print(f"Wrote summary to {out_path}")
    for category, fig_path in saved_histograms.items():
        print(f"Saved {category} histogram to {fig_path}")


if __name__ == "__main__":
    main()
