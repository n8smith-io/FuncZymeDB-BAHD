#!/usr/bin/env python3
"""
summarize_enz_db.py

Usage:
    python code/database/summarize_enz_db.py data/database/BAHDv8.pfam.og.struct.json \
      --orthology-db data/orthology/BAHDv8_OG.json \
      --phytozome14-list data/reference/phytozome_14_genomes.txt \
      --species-coverage-tsv results/BAHDv8_species_coverage_summary.tsv \
      --fig-dir figures
"""
import argparse
import json
import os
import re
import statistics
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SPECIES_VERSION_PATTERN = re.compile(r"\bv\d+(?:\.\d+)?", re.IGNORECASE)
CROSS_PATTERN = re.compile(r"\s[×xX]\s")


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


def _clean_valid_string(value):
    if not _is_valid_string(value):
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _is_valid_donor_compound(compound_record):
    if not isinstance(compound_record, dict):
        return False
    # Compound roles are non-exclusive. A metabolite reported as a product in
    # one reaction can still be a donor in another and must not disappear from
    # donor summaries merely because both provenance flags are true.
    return compound_record.get("is_donor") is True


def _format_count_with_list(items):
    if not items:
        return "0"
    sorted_items = sorted(items)
    return f"{len(sorted_items)} ({' | '.join(sorted_items)})"


def _write_tsv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(str(value) for value in row) + "\n")


def _normalize_species_key(value):
    if not _is_valid_string(value):
        return ""
    cleaned = str(value).strip()
    cleaned = CROSS_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    tokens = cleaned.split(" ")
    if len(tokens) >= 2:
        return f"{tokens[0]} {tokens[1]}"
    return cleaned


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


def _extract_reference_species(orthology_db):
    orthogroups = orthology_db.get("orthogroups") or {}
    og_map = orthology_db.get("og_map") or {}
    reference_species = set()
    for og_entry in orthogroups.values():
        unchar_enzymes = og_entry.get("unchar_enz") or []
        for enzyme_id in unchar_enzymes:
            mapping = og_map.get(enzyme_id) or {}
            species_name = _normalize_species_key(mapping.get("species"))
            if species_name:
                reference_species.add(species_name)
                continue
            fallback_species = None
            for candidate in og_entry.get("species") or []:
                candidate_clean = _normalize_species_key(candidate)
                if candidate_clean:
                    fallback_species = candidate_clean
                    break
            if fallback_species:
                reference_species.add(fallback_species)
    return reference_species


def _parse_phytozome_species_list(list_path):
    species_entries = set()
    alternate_names = {}
    with open(list_path, "r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            species_name = _normalize_species_key(line)
            if species_name:
                species_entries.add(species_name)
            match = SPECIES_VERSION_PATTERN.search(raw_line)
            if match and species_name:
                alt_name = raw_line[: match.start()].strip()
            else:
                alt_name = raw_line.strip()
            alt_name = CROSS_PATTERN.sub(" ", alt_name)
            alt_name = re.sub(r"\s+", " ", alt_name).strip()
            if alt_name:
                alternate_names[alt_name] = species_name
    return species_entries, alternate_names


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


def _load_npclassifier_schema_counts(schema_path):
    if not schema_path or not os.path.exists(schema_path):
        return {}
    with open(schema_path, "r") as handle:
        schema = json.load(handle)
    counts = {}
    for schema_key, result_key in (
        ("Class", "class_results"),
        ("Superclass", "superclass_results"),
        ("Pathway", "pathway_results"),
    ):
        values = schema.get(schema_key)
        if isinstance(values, dict):
            counts[result_key] = len(values)
        elif isinstance(values, list):
            counts[result_key] = len(values)
    return counts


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
    p.add_argument(
        "--orthology-db",
        help=(
            "Optional path to an orthology JSON database (e.g., data/orthology/BAHDv8_OG.json) "
            "used in prior versions for a secondary reference species list"
        ),
    )
    p.add_argument(
        "--phytozome14-list",
        help=(
            "Optional path to a data/reference/phytozome_14_genomes.txt file used as the "
            "reference species list"
        ),
    )
    p.add_argument(
        "--species-coverage-tsv",
        help=(
            "Optional path for writing the BAHD species coverage TSV summary "
            "(default: BAHD_species_seq_coverage_summary.tsv next to the database)"
        ),
    )
    p.add_argument(
        "--npclassifier-schema",
        help=(
            "Optional path to an NPClassifier schema JSON file. If omitted, "
            "data/reference/npclassifier_schema.json is used when found in the working directory "
            "or database directory."
        ),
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
    schema_path = args.npclassifier_schema
    if schema_path:
        schema_path = os.path.abspath(schema_path)
    else:
        schema_candidates = [
            os.path.abspath("data/reference/npclassifier_schema.json"),
            os.path.join(out_dir, "data/reference/npclassifier_schema.json"),
        ]
        schema_path = next((path for path in schema_candidates if os.path.exists(path)), None)
    npc_schema_counts = _load_npclassifier_schema_counts(schema_path)
    species_tsv_path = args.species_coverage_tsv
    if species_tsv_path:
        species_tsv_path = os.path.abspath(species_tsv_path)
    else:
        species_tsv_path = os.path.join(out_dir, "BAHD_species_seq_coverage_summary.tsv")
    os.makedirs(os.path.dirname(species_tsv_path), exist_ok=True)
    single_species_tsv_path = os.path.join(
        out_dir, f"summary_stats_{name}_single_bahd_species.tsv"
    )
    phyto14_unique_acceptors_tsv_path = os.path.join(
        out_dir,
        f"summary_stats_{name}_phytozome14_no_sequence_unique_acceptors.tsv",
    )

    reference_sets = {}
    reference_alternate_names = {}
    if args.phytozome14_list:
        phytozome14_path = os.path.abspath(args.phytozome14_list)
        phytozome_species, phytozome_alt_names = _parse_phytozome_species_list(
            phytozome14_path
        )
        reference_sets["phytozome_14"] = phytozome_species
        reference_alternate_names["phytozome_14"] = phytozome_alt_names
    reference_labels = list(reference_sets.keys())
    reference_metrics = {
        label: {
            "total_species": len(species_set),
            "species_present": 0,
            "species_with_unique_seq": 0,
            "total_entries": 0,
            "unique_seq_entries": 0,
            "redundant_seq_entries": 0,
            "no_seq_entries": 0,
        }
        for label, species_set in reference_sets.items()
    }

    with open(abs_in_path, "r") as f:
        db = json.load(f)

    raw_enzymes = db.get("enzymes", {})
    reactions_by_index = db.get("reactions", {})
    total_enzyme_records = len(raw_enzymes)
    enzymes_with_sequences_count = 0
    enzymes_with_unique_sequences_count = 0
    unique_species = set()
    unique_sequence_fasta_ids = set()
    def _make_species_record():
        return {
            "total": 0,
            "unique_seq": 0,
            "redundant_seq": 0,
            "no_seq": 0,
            "reference_flags": {label: False for label in reference_labels},
        }

    species_stats = defaultdict(_make_species_record)
    enzyme_to_fasta = {}
    phyto14_no_seq_enzyme_ids = set()
    for enzyme_id, entry in raw_enzymes.items():
        organism_clean = _clean_valid_string(entry.get("organism"))
        organism_key = _normalize_species_key(organism_clean)
        reference_hits = {}
        if organism_key and reference_sets:
            reference_hits = {
                label: organism_key in species_set
                for label, species_set in reference_sets.items()
            }
        species_record = None
        if organism_clean:
            unique_species.add(organism_clean)
            species_record = species_stats[organism_clean]
            species_record["total"] += 1
            for label, hit in reference_hits.items():
                if hit:
                    species_record["reference_flags"][label] = True
                    reference_metrics[label]["total_entries"] += 1
        fasta_clean = _clean_valid_string(entry.get("fasta_id"))
        if fasta_clean:
            enzyme_to_fasta[enzyme_id] = fasta_clean
        else:
            enzyme_to_fasta[enzyme_id] = None
            if species_record:
                species_record["no_seq"] += 1
            for label, hit in reference_hits.items():
                if hit:
                    reference_metrics[label]["no_seq_entries"] += 1
                    if label == "phytozome_14":
                        phyto14_no_seq_enzyme_ids.add(enzyme_id)
            continue
        enzymes_with_sequences_count += 1
        enzyme_id_value = entry.get("enzyme_id") or enzyme_id
        enzyme_id_clean = _clean_valid_string(enzyme_id_value)
        if fasta_clean == enzyme_id_clean and enzyme_id_clean:
            enzymes_with_unique_sequences_count += 1
            if species_record:
                species_record["unique_seq"] += 1
            for label, hit in reference_hits.items():
                if hit:
                    reference_metrics[label]["unique_seq_entries"] += 1
            unique_sequence_fasta_ids.add(fasta_clean)
            continue
        if species_record:
            species_record["redundant_seq"] += 1
        for label, hit in reference_hits.items():
            if hit:
                reference_metrics[label]["redundant_seq_entries"] += 1

    unique_enzymes = _aggregate_enzymes_by_fasta(raw_enzymes)
    unique_seqs = set(unique_enzymes.keys())

    unique_seqs_with_structures = {
        fasta_id
        for fasta_id, record in unique_enzymes.items()
        if record["structure_files"]
    }
    num_unique_seqs_with_structures = len(unique_seqs_with_structures)
    unique_seqs_without_structures = unique_seqs - unique_seqs_with_structures
    num_unique_seqs_without_structures = len(unique_seqs_without_structures)

    species_with_unique_sequence_entries = sum(
        1 for stats in species_stats.values() if stats["unique_seq"] > 0
    )
    species_only_no_sequence_entries = sum(
        1
        for stats in species_stats.values()
        if stats["total"] > 0 and stats["no_seq"] == stats["total"]
    )
    species_totals = {
        "total": sum(stats["total"] for stats in species_stats.values()),
        "unique_seq": sum(stats["unique_seq"] for stats in species_stats.values()),
        "redundant_seq": sum(stats["redundant_seq"] for stats in species_stats.values()),
        "no_seq": sum(stats["no_seq"] for stats in species_stats.values()),
    }
    phytozome14_species_category_counts = {
        "phytozome_14": {"unique_seq": 0, "redundant_seq": 0, "no_seq": 0},
        "non_phytozome_14": {"unique_seq": 0, "redundant_seq": 0, "no_seq": 0},
    }
    for stats in species_stats.values():
        is_phytozome14 = bool(stats["reference_flags"].get("phytozome_14"))
        group_key = "phytozome_14" if is_phytozome14 else "non_phytozome_14"
        if stats["unique_seq"] > 0:
            phytozome14_species_category_counts[group_key]["unique_seq"] += 1
        if stats["redundant_seq"] > 0:
            phytozome14_species_category_counts[group_key]["redundant_seq"] += 1
        if stats["no_seq"] > 0:
            phytozome14_species_category_counts[group_key]["no_seq"] += 1
        for label in reference_labels:
            if stats["reference_flags"][label]:
                reference_metrics[label]["species_present"] += 1
                if stats["unique_seq"] > 0:
                    reference_metrics[label]["species_with_unique_seq"] += 1
    species_lines = []
    species_tsv_lines = []
    species_header = (
        "Species\tTotal Enzyme Entries\tUnique Sequence Entries\t"
        "Redundant Sequence Entries\tNo Sequence Entries"
    )
    tsv_header_fields = [
        "Species",
        "In_Phytozome_14",
        "Total_Enzyme_Entries",
        "Unique_Sequence_Entries",
        "Redundant_Sequence_Entries",
        "No_Sequence_Entries",
    ]
    species_tsv_lines.append("\t".join(tsv_header_fields))
    sorted_species_stats = sorted(
        species_stats.items(),
        key=lambda item: (-item[1]["total"], item[0]),
    )
    if sorted_species_stats:
        species_lines.append(species_header)
    for species, stats in sorted_species_stats:
        redundant_value = stats["redundant_seq"]
        species_lines.append(
            f"{species}\t{stats['total']}\t{stats['unique_seq']}\t"
            f"{redundant_value}\t{stats['no_seq']}"
        )
        tsv_row = [species]
        tsv_row.append("1" if stats["reference_flags"].get("phytozome_14", False) else "0")
        tsv_row.extend(
            [
                str(stats["total"]),
                str(stats["unique_seq"]),
                str(redundant_value),
                str(stats["no_seq"]),
            ]
        )
        species_tsv_lines.append("\t".join(tsv_row))
    if sorted_species_stats:
        species_lines.append("")
    species_totals_line = (
        f"Totals\t{species_totals['total']}\t"
        f"{species_totals['unique_seq']}\t"
        f"{species_totals['redundant_seq']}\t"
        f"{species_totals['no_seq']}"
    )
    if sorted_species_stats:
        species_lines.append(species_totals_line)
    species_tsv_lines.append("")
    species_tsv_lines.append(
        "\t".join(
            [
                "Totals",
                "",
                "",
                str(species_totals["total"]),
                str(species_totals["unique_seq"]),
                str(species_totals["redundant_seq"]),
                str(species_totals["no_seq"]),
            ]
        )
    )
    with open(species_tsv_path, "w") as tsv_out:
        for line in species_tsv_lines:
            tsv_out.write(f"{line}\n")
    rel_species_tsv = os.path.relpath(species_tsv_path, start=out_dir)
    single_species_rows = []
    for species, stats in sorted(
        (
            (species, stats)
            for species, stats in species_stats.items()
            if stats["total"] == 1
        ),
        key=lambda item: item[0],
    ):
        single_species_rows.append(
            [
                species,
                "1" if stats["reference_flags"].get("phytozome_14", False) else "0",
                str(stats["total"]),
                str(stats["unique_seq"]),
                str(stats["redundant_seq"]),
                str(stats["no_seq"]),
            ]
        )
    _write_tsv(single_species_tsv_path, tsv_header_fields, single_species_rows)
    rel_single_species_tsv = os.path.relpath(single_species_tsv_path, start=out_dir)

    compounds = db.get("compounds", {})
    num_donors = sum(1 for c in compounds.values() if _is_valid_donor_compound(c))
    num_acceptors = sum(1 for c in compounds.values() if c.get("is_acceptor") is True)

    cmp_by_name = {
        c.get("canonical_name"): c
        for c in compounds.values()
        if "canonical_name" in c
    }
    compound_alias_lookup = {}
    canonical_to_smiles = {}
    for comp in compounds.values():
        canonical = _clean_valid_string(comp.get("canonical_name"))
        if not canonical:
            continue
        canonical_lower = canonical.lower()
        compound_alias_lookup[canonical_lower] = canonical
        canonical_to_smiles[canonical] = _clean_valid_string(comp.get("smiles"))
        for alt in comp.get("alternative_names") or []:
            alt_clean = _clean_valid_string(alt)
            if alt_clean:
                compound_alias_lookup[alt_clean.lower()] = canonical

    def _resolve_compound(name):
        comp_clean = _clean_valid_string(name)
        if not comp_clean:
            return None, ""
        canonical = compound_alias_lookup.get(comp_clean.lower(), comp_clean)
        return cmp_by_name.get(canonical), canonical

    comp_to_enzyme_ids = defaultdict(set)
    for enzyme_id, entry in raw_enzymes.items():
        for comp_name in entry.get("associated_compounds") or []:
            _, canonical_name = _resolve_compound(comp_name)
            if canonical_name:
                comp_to_enzyme_ids[canonical_name].add(enzyme_id)

    phyto14_no_seq_donors = set()
    phyto14_no_seq_acceptors = set()
    for enzyme_id in phyto14_no_seq_enzyme_ids:
        entry = raw_enzymes.get(enzyme_id)
        if not entry:
            continue
        for comp_name in entry.get("associated_compounds") or []:
            compound_record, canonical_name = _resolve_compound(comp_name)
            if not compound_record or not canonical_name:
                continue
            if _is_valid_donor_compound(compound_record):
                phyto14_no_seq_donors.add(canonical_name)
            if compound_record.get("is_acceptor"):
                phyto14_no_seq_acceptors.add(canonical_name)

    def _filter_unique_to_subset(names):
        unique = {}
        for name in names:
            enzyme_ids = comp_to_enzyme_ids.get(name, set())
            if not enzyme_ids or not enzyme_ids.issubset(phyto14_no_seq_enzyme_ids):
                continue
            smiles_raw = canonical_to_smiles.get(name)
            smiles_norm = smiles_raw.strip().lower() if _is_valid_string(smiles_raw) else ""
            if not smiles_norm:
                continue
            key = smiles_norm
            if key not in unique:
                unique[key] = name
        return sorted(unique.values())

    phyto14_no_seq_donors = _filter_unique_to_subset(phyto14_no_seq_donors)
    phyto14_no_seq_acceptors = _filter_unique_to_subset(phyto14_no_seq_acceptors)
    phyto14_unique_acceptor_rows = []
    for acceptor_name in phyto14_no_seq_acceptors:
        associated_enzyme_ids = sorted(comp_to_enzyme_ids.get(acceptor_name, set()))
        no_seq_enzyme_ids = [
            enzyme_id
            for enzyme_id in associated_enzyme_ids
            if enzyme_id in phyto14_no_seq_enzyme_ids
        ]
        species_for_acceptor = sorted(
            {
                organism
                for enzyme_id in no_seq_enzyme_ids
                for organism in [
                    _clean_valid_string(raw_enzymes.get(enzyme_id, {}).get("organism"))
                ]
                if organism
            }
        )
        phyto14_unique_acceptor_rows.append(
            [
                acceptor_name,
                canonical_to_smiles.get(acceptor_name, ""),
                len(no_seq_enzyme_ids),
                "; ".join(no_seq_enzyme_ids),
                len(species_for_acceptor),
                "; ".join(species_for_acceptor),
                len(associated_enzyme_ids),
                "1",
            ]
        )
    _write_tsv(
        phyto14_unique_acceptors_tsv_path,
        [
            "Acceptor",
            "SMILES",
            "Phytozome14_NoSequence_Enzyme_Entry_Count",
            "Phytozome14_NoSequence_Enzyme_Entry_IDs",
            "Phytozome14_NoSequence_Species_Count",
            "Phytozome14_NoSequence_Species",
            "Total_Associated_Enzyme_Entries",
            "Exclusive_To_Phytozome14_NoSequence_Entries",
        ],
        phyto14_unique_acceptor_rows,
    )
    rel_phyto14_unique_acceptors_tsv = os.path.relpath(
        phyto14_unique_acceptors_tsv_path, start=out_dir
    )

    donors_with_smiles = 0
    acceptors_with_smiles = 0
    unique_donor_smiles = set()
    unique_acceptor_smiles = set()
    for comp in compounds.values():
        smiles = _clean_valid_string(comp.get("smiles"))
        if _is_valid_donor_compound(comp) and smiles:
            donors_with_smiles += 1
            unique_donor_smiles.add(smiles)
        if comp.get("is_acceptor") and smiles:
            acceptors_with_smiles += 1
            unique_acceptor_smiles.add(smiles)

    # Publication totals describe all curated activity entries, including
    # enzymes without a recovered sequence. Counting citations only after
    # aggregation by FASTA ID silently excluded those records (and made this
    # number change after Pfam filtering).
    dois = set()
    pmids = set()
    for enzyme_entry in raw_enzymes.values():
        for citation in enzyme_entry.get("citations") or []:
            if not isinstance(citation, dict):
                continue
            doi = _clean_valid_string(citation.get("DOI"))
            pmid = _clean_valid_string(citation.get("PMID"))
            if doi:
                dois.add(doi)
            if pmid:
                pmids.add(pmid)
    num_doi = len(dois)
    num_pmid = len(pmids)

    interaction_record_count = 0
    unique_row_indices = set()
    row_index_counts = []
    for enzyme_id, enzyme_entry in raw_enzymes.items():
        citations = enzyme_entry.get("citations") or []
        unique_rows = set()
        for citation in citations:
            if not isinstance(citation, dict):
                continue
            row_index_values = citation.get("row_index")
            if row_index_values is None:
                continue
            if not isinstance(row_index_values, (list, tuple, set)):
                row_index_values = [row_index_values]
            for row_index in row_index_values:
                if row_index is None:
                    continue
                if isinstance(row_index, str):
                    row_value = row_index.strip()
                else:
                    row_value = str(row_index).strip()
                if not row_value:
                    continue
                unique_row_indices.add(row_value)
                unique_rows.add(row_value)
        if unique_rows:
            row_index_counts.append(len(unique_rows))
        interaction_record_count += len(unique_rows)

    unique_row_index_count = len(unique_row_indices)
    source_prefix_counts = Counter(
        row_index[0]
        for row_index in unique_row_indices
        if row_index and row_index != "NA"
    )

    # An entry is a publication-specific source row. A biochemical activity is
    # independent of publication and is keyed by biological enzyme identity and
    # the complete substrate set. Exact-sequence aliases share their canonical
    # FASTA identifier; records without sequence information retain enzyme_id.
    unique_enzyme_record_activity_keys = set()
    unique_exact_sequence_activity_keys = set()
    activity_entries_without_substrates = 0
    for reaction in reactions_by_index.values():
        if not isinstance(reaction, dict):
            continue
        enzyme_id = _clean_valid_string(reaction.get("enzyme_id"))
        if not enzyme_id:
            continue
        biological_enzyme_id = enzyme_to_fasta.get(enzyme_id) or enzyme_id
        substrate_names = set()
        for substrate in reaction.get("substrates") or []:
            _compound, canonical_name = _resolve_compound(substrate)
            if canonical_name:
                substrate_names.add(canonical_name)
        if not substrate_names:
            activity_entries_without_substrates += 1
            continue
        substrate_key = tuple(sorted(substrate_names))
        unique_enzyme_record_activity_keys.add((enzyme_id, substrate_key))
        unique_exact_sequence_activity_keys.add(
            (biological_enzyme_id, tuple(sorted(substrate_names)))
        )
    unique_enzyme_record_activity_count = len(unique_enzyme_record_activity_keys)
    unique_exact_sequence_activity_count = len(unique_exact_sequence_activity_keys)

    enzymes_with_substrates = set()
    for reaction in reactions_by_index.values():
        if not isinstance(reaction, dict):
            continue
        reaction_enzyme = reaction.get("enzyme_id")
        if not _is_valid_string(reaction_enzyme):
            continue
        substrates = reaction.get("substrates") or []
        if any(_is_valid_string(substrate) for substrate in substrates):
            enzymes_with_substrates.add(str(reaction_enzyme).strip())

    unique_sequences_with_substrates = 0
    for record in unique_enzymes.values():
        for enzyme_id in record["enzyme_ids"]:
            if isinstance(enzyme_id, str):
                normalized = enzyme_id.strip()
            else:
                normalized = str(enzyme_id).strip()
            if normalized in enzymes_with_substrates:
                unique_sequences_with_substrates += 1
                break

    if row_index_counts:
        mean_row_index = statistics.mean(row_index_counts)
        median_row_index = statistics.median(row_index_counts)
        mean_row_index_display = f"{mean_row_index:.2f}"
        median_row_index_display = f"{median_row_index:.2f}"
    else:
        mean_row_index_display = "N/A"
        median_row_index_display = "N/A"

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
            if name in cmp_by_name and _is_valid_donor_compound(cmp_by_name[name])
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
    npc_donors = _collect_npclassifier_sets(compounds, predicate=_is_valid_donor_compound)
    npc_acceptors = _collect_npclassifier_sets(compounds, predicate=lambda c: c.get("is_acceptor"))
    npc_donor_only = {
        category: npc_donors[category] - npc_acceptors[category]
        for category in npc_all
    }
    npc_superclass_total = npc_schema_counts.get("superclass_results")
    npc_all_superclass_coverage = None
    if npc_superclass_total:
        npc_all_superclass_coverage = (
            len(npc_all["superclass_results"]) / npc_superclass_total * 100.0
        )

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
                if _is_valid_donor_compound(compound):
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

    species_section_rows = [
        (
            "unique species represented among Unique Sequence entries",
            species_with_unique_sequence_entries,
        ),
        (
            "unique species only appearing in No Sequence entries",
            species_only_no_sequence_entries,
        ),
    ]
    total_redundant_entries = species_totals["redundant_seq"]
    total_no_sequence_entries = species_totals["no_seq"]
    for label in reference_labels:
        metrics = reference_metrics[label]
        label_display = label.replace("_", " ")
        non_ref_total = max(0, total_enzyme_records - metrics["total_entries"])
        non_ref_unique = max(
            0, enzymes_with_unique_sequences_count - metrics["unique_seq_entries"]
        )
        non_ref_redundant = max(
            0, total_redundant_entries - metrics["redundant_seq_entries"]
        )
        non_ref_no_seq = max(
            0, total_no_sequence_entries - metrics["no_seq_entries"]
        )
        species_section_rows.extend(
            [
                (
                    f"{label_display} species in reference list",
                    metrics["total_species"],
                ),
                (
                    f"{label_display} species also present in enzyme db",
                    metrics["species_present"],
                ),
                (
                    f"{label_display} species with unique sequence entries",
                    metrics["species_with_unique_seq"],
                ),
                (
                    f"{label_display} total enzyme entries from reference species",
                    metrics["total_entries"],
                ),
                (
                    f"{label_display} total enzyme entries from other species",
                    non_ref_total,
                ),
                (
                    f"{label_display} Unique Sequence entries from reference species",
                    metrics["unique_seq_entries"],
                ),
                (
                    f"{label_display} Unique Sequence entries from other species",
                    non_ref_unique,
                ),
                (
                    f"{label_display} Redundant Sequence entries from reference species",
                    metrics["redundant_seq_entries"],
                ),
                (
                    f"{label_display} Redundant Sequence entries from other species",
                    non_ref_redundant,
                ),
                (
                    f"{label_display} No Sequence entries from reference species",
                    metrics["no_seq_entries"],
                ),
                (
                    f"{label_display} No Sequence entries from other species",
                    non_ref_no_seq,
                ),
            ]
        )

    species_section_rows.extend(
        [
            (
                "phytozome 14 species with Redundant Sequence entries",
                phytozome14_species_category_counts["phytozome_14"]["redundant_seq"],
            ),
            (
                "phytozome 14 species with No Sequence entries",
                phytozome14_species_category_counts["phytozome_14"]["no_seq"],
            ),
            (
                "non-phytozome 14 species with Unique Sequence entries",
                phytozome14_species_category_counts["non_phytozome_14"]["unique_seq"],
            ),
            (
                "non-phytozome 14 species with Redundant Sequence entries",
                phytozome14_species_category_counts["non_phytozome_14"]["redundant_seq"],
            ),
            (
                "non-phytozome 14 species with No Sequence entries",
                phytozome14_species_category_counts["non_phytozome_14"]["no_seq"],
            ),
        ]
    )
    species_section_rows += species_lines

    sections = [
        (
            "Sequence Statistics",
            [
                (
                    "total BAHDs represented in enzyme database",
                    total_enzyme_records,
                ),
                (
                    "total enzyme entries (Unique + Redundant + No Sequence)",
                    total_enzyme_records,
                ),
                (
                    "enzyme entries with sequences (Unique + Redundant Sequence)",
                    enzymes_with_sequences_count,
                ),
                (
                    "enzyme entries with unique sequences (Unique Sequence)",
                    enzymes_with_unique_sequences_count,
                ),
                (
                    "BAHD entries lacking sequence information (No Sequence)",
                    total_enzyme_records - enzymes_with_sequences_count,
                ),
                ("unique species", len(unique_species)),
                (
                    "unique sequences with any associated substrate",
                    unique_sequences_with_substrates,
                ),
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
            "Interaction Statistics",
            [
                (
                    "publication-specific activity entries",
                    interaction_record_count,
                ),
                ("unique row_index", unique_row_index_count),
                (
                    "unique biochemical activities (enzyme record + substrate set)",
                    unique_enzyme_record_activity_count,
                ),
                (
                    "unique biochemical activities after exact-sequence alias collapse",
                    unique_exact_sequence_activity_count,
                ),
                (
                    "activity entries lacking a parsed substrate",
                    activity_entries_without_substrates,
                ),
                ("source prefix 1 entries", source_prefix_counts.get("1", 0)),
                ("source prefix 2 entries", source_prefix_counts.get("2", 0)),
                ("source prefix 3 entries", source_prefix_counts.get("3", 0)),
                ("mean row_index per enzyme record", mean_row_index_display),
                ("median row_index per enzyme record", median_row_index_display),
                (
                    "unique donors only associated with phytozome 14 species No Sequence entries",
                    _format_count_with_list(phyto14_no_seq_donors),
                ),
                (
                    "unique acceptors only associated with phytozome 14 species No Sequence entries",
                    _format_count_with_list(phyto14_no_seq_acceptors),
                ),
            ],
        ),
        (
            "Compound Statistics",
            [
                ("donor entries", num_donors),
                ("acceptor entries", num_acceptors),
                ("enzymes with any donors", enzymes_with_donors),
                ("enzymes with aliphatic-only donors", enzymes_aliphatic_only),
                ("enzymes with aromatic-only donors", enzymes_with_aromatic),
                ("enzymes with both donor types", enzymes_with_both),
                ("donor entries with SMILES", donors_with_smiles),
                ("acceptor entries with SMILES", acceptors_with_smiles),
                ("unique donors (SMILES)", len(unique_donor_smiles)),
                ("unique acceptors (SMILES)", len(unique_acceptor_smiles)),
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
                    "superclass_results present in donors but not acceptors",
                    _format_count_with_list(npc_donor_only["superclass_results"]),
                ),
                (
                    "NPClassifier superclass ontology coverage (all compounds)",
                    (
                        f"{npc_all_superclass_coverage:.1f}% "
                        f"({len(npc_all['superclass_results'])}/{npc_superclass_total})"
                        if npc_all_superclass_coverage is not None
                        else "N/A"
                    ),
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
        (
            "Generated Tables",
            [
                (
                    "species coverage summary",
                    rel_species_tsv,
                ),
                (
                    "single BAHD species summary",
                    rel_single_species_tsv,
                ),
                (
                    "phytozome 14 no-sequence unique acceptors summary",
                    rel_phyto14_unique_acceptors_tsv,
                ),
            ],
        ),
        (
            "BAHDs by Species and Sequence Coverage",
            species_section_rows,
        ),
    ]

    with open(out_path, "w") as out:
        for section, rows in sections:
            out.write(f"{section}\n")
            for row in rows:
                if isinstance(row, tuple):
                    label, value = row
                    out.write(f"  {label}: {value}\n")
                else:
                    out.write(f"{row}\n")
            out.write("\n")

    print(f"Wrote summary to {out_path}")
    for category, fig_path in saved_histograms.items():
        print(f"Saved {category} histogram to {fig_path}")
    print(f"Wrote species coverage summary to {species_tsv_path}")
    print(f"Wrote single BAHD species summary to {single_species_tsv_path}")
    print(
        "Wrote phytozome 14 no-sequence unique acceptors summary to "
        f"{phyto14_unique_acceptors_tsv_path}"
    )


if __name__ == "__main__":
    main()
