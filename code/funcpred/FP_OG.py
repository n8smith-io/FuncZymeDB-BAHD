"""
Functional inference for BAHD orthogroups (FuncPred-OG).

Usage:
    python code/funcpred/FP_OG.py --family bahd --input-type file --input data/orthology/unchar_BAHD.fa
    python code/funcpred/FP_OG.py --family bahd --input-type file --input data/database/BAHDv8.pfam.fa
    python code/funcpred/FP_OG.py --family bahd --input-type file --input data/database/BAHDv8.pfam.fa --include-test-set
    python code/funcpred/FP_OG.py --family bahd --input-type file --input data/database/BAHDv8.pfam.fa --test-set-only
    python code/funcpred/FP_OG.py --family bahd --input-type file --input data/database/BAHDv8.pfam.fa \
        --include-test-set --per-query-holdout group --group-map data/ml/results/<hash>/groups.tsv

Arguments:
    --family
        Currently supported: bahd
    --input-type
        Either "text" for a raw protein sequence or "file" for a FASTA file path
    --input
        Protein sequence string when inputType=text, or FASTA file path when inputType=file
    --backend
        Optional. "mmseqs" by default. "blast" reproduces the pre-revision behaviour.
    --include-test-set
        Optional. Include held-out test enzymes in hit selection. By default, held-out test
        enzymes are excluded to simulate an OG database where the test set was not present.
    --test-set-only
        Optional. For file inputs, pre-filter the query FASTA down to held-out test enzymes only.
    --per-query-holdout
        Optional, one of none (default), self, group. What each query may not copy an
        annotation from: nothing, itself, or every characterized enzyme in its own
        group. 'group' is the leave-one-OG-out condition; 'self' is leave-one-enzyme-out.
    --group-map
        Optional. TSV of enzyme_id<TAB>group written by `code/ml/run.py` next to
        folds.json. With --per-query-holdout group, groups come from this file so the
        exclusion is the same partition the ML folds used.

Behavior:
    1. Search the query against the full BAHD sequence set to assign an orthogroup.
    2. If that orthogroup contains characterized enzymes, search against the characterized BAHD set.
    3. Write an annotated TSV with OG lineage, mean_percent_identity, bootstrap support,
       and compound PubChem/SMILES data.

Leave-one-OG-out (--per-query-holdout group):
    The default --include-test-set filter holds out one fixed set of enzymes for
    every query, which is not what the ML leave-one-OG-out folds evaluate: there,
    each query is scored by a model that never saw *its own* orthogroup. Comparing
    the two arms without this flag compares different conditions.

    Exclusion applies to annotation transfer only -- the characterized enzymes a
    query may copy a label from -- and not to orthogroup assignment. Under the
    counterfactual the fold represents, the group's members were never
    characterized; their sequences still exist in the unannotated set, so they
    still legitimately place the query into its orthogroup. Removing them from
    assignment as well would model a different and stranger world, one where the
    sequences do not exist at all.

    The consequence is that `Inference_Status` becomes the coverage measurement:
    a query whose orthogroup holds no characterized enzyme outside its own group
    comes back `no_characterized_enzyme_in_og`. FuncPred-OG declining to answer is
    the result, not an error, and must be reported as coverage rather than dropped.

Search parameters are not this script's to choose. They come from
`code/orthology/og_assignment.py`, which pins them against
`code/ml/similarity.py`. Before the revision this script called `mmseqs search`
with stock defaults while the database build used BLAST -- so the tool could
assign a query to a different orthogroup than the one the same sequence held in
the database it was querying. Both now run the same search at the same settings.

`Bootstrap_Support_*` columns come from `code/orthology/bootstrap_support.py`
and answer "how much should I trust this?" for the orthogroup a query landed in
(plan 6.3, R2/R3 comment 10). They are blank when the analysis has not been run,
and null for an orthogroup whose annotation was never recoverable under masking
-- which must be displayed as "unsupported", never as zero.

Output location:
    All runtime files, cached databases, and output TSV files are written under:
        data/funcpred/og/work/
"""

import argparse
import csv
import json
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = REPO_ROOT / "data" / "funcpred" / "og" / "work"

ORTHOLOGY_DIR = REPO_ROOT / "code" / "orthology"
if str(ORTHOLOGY_DIR) not in sys.path:
    sys.path.insert(0, str(ORTHOLOGY_DIR))

import og_assignment as oa  # noqa: E402

FAMILY_CONFIG = {
    "bahd": {
        "char_fasta": REPO_ROOT / "data" / "database" / "BAHDv8.pfam.fa",
        "unchar_fasta": REPO_ROOT / "data" / "orthology" / "unchar_BAHD.fa",
        "og_json": REPO_ROOT / "data" / "orthology" / "BAHDv8_OG.json",
        # FuncPred-OG reads only names, compounds and row indices, so it runs
        # against the orthology-annotated snapshot and does not wait on the
        # structure stage.
        "annotation_json": REPO_ROOT / "data" / "database" / "BAHDv8.pfam.og.json",
        "og_support_tsv": REPO_ROOT / "results" / "orthology" / "bootstrap" / "og_support_acceptor.tsv",
    }
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Assign BAHD orthogroups by similarity search and annotate each query against "
            "characterized enzymes in the mapped OG."
        )
    )
    parser.add_argument(
        "--family",
        default="bahd",
        help="Enzyme family to search. Default: bahd",
    )
    parser.add_argument(
        "--input-type",
        choices=["text", "file"],
        required=True,
        help="Use 'text' for a raw protein sequence or 'file' for a FASTA path.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Protein sequence string when --input-type text, or FASTA path when --input-type file.",
    )
    parser.add_argument(
        "--backend",
        choices=["blast", "mmseqs"],
        default="mmseqs",
        help="Search backend to use. Default: mmseqs",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Threads for the similarity search. Default: 8",
    )
    parser.add_argument(
        "--include-test-set",
        action="store_true",
        help=(
            "Include enzymes in the locked, date-verified holdout partition in hit selection. "
            "Default behavior excludes them."
        ),
    )
    parser.add_argument(
        "--test-set-only",
        action="store_true",
        help="Restrict file-input queries to held-out test enzymes only.",
    )
    parser.add_argument(
        "--per-query-holdout",
        choices=["none", "self", "group"],
        default="none",
        help=(
            "What to withhold from each query's annotation transfer. 'self' is "
            "leave-one-enzyme-out; 'group' is leave-one-OG-out, matching the ML "
            "folds. Default: none."
        ),
    )
    parser.add_argument(
        "--group-map",
        default=None,
        help=(
            "TSV of enzyme_id<TAB>group (written beside folds.json by code/ml/run.py). "
            "With --per-query-holdout group, defines the groups to exclude. Without "
            "it, the query's orthogroup is used."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Optional deterministic annotated-TSV path. The default keeps the "
            "website-compatible UUID-named output under data/funcpred/og/work."
        ),
    )
    return parser.parse_args()


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


def needs_refresh(output_path, input_paths):
    if not output_path.exists():
        return True
    output_mtime = output_path.stat().st_mtime
    return any(input_path.stat().st_mtime > output_mtime for input_path in input_paths)


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def count_fasta_records(fasta_path):
    count = 0
    with open(fasta_path) as handle:
        for line in handle:
            if line.startswith(">"):
                count += 1
    return count


def write_text_input_fasta(sequence_text, output_path):
    with open(output_path, "w") as handle:
        handle.write(">user_sequence\n")
        handle.write(sequence_text.strip() + "\n")


def ensure_combined_fasta(char_fasta, unchar_fasta):
    combined_fasta = WORK_DIR / "cache" / "bahd_all_sequences.fa"
    ensure_parent(combined_fasta)
    if needs_refresh(combined_fasta, [char_fasta, unchar_fasta]):
        with open(combined_fasta, "w") as out_handle:
            for input_fasta in (char_fasta, unchar_fasta):
                with open(input_fasta) as in_handle:
                    for line in in_handle:
                        out_handle.write(line)
    return combined_fasta


def load_og_support(path):
    """Bootstrap support per orthogroup, keyed on OG id.

    Missing file means the analysis has not been run; missing value for an
    orthogroup means it was never scorable under masking. The two are different
    and both must read as "no support available" rather than as low support.
    """
    if not Path(path).exists():
        return {}
    support = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            support[row["orthogroup"]] = {
                "union": row.get("support_union") or "",
                "best_hit": row.get("support_best_hit") or "",
                "n_members": row.get("n_characterized_members") or "",
            }
    return support


def run_search(input_path, output_path, fasta_path, backend, max_target_seqs=1, threads=8):
    """Search and write a 5-column hit table: query, target, fident, evalue, bits.

    Delegates to `code/orthology/og_assignment.py` so the tool searches at
    exactly the settings the orthology database was built with. The previous
    implementation ran `mmseqs search` at stock defaults, which are speed-tuned
    and under-recover; a query could therefore be assigned to a different
    orthogroup here than the one the same sequence carried in the database it
    was querying.
    """
    params = oa.SearchParams(
        backend=backend, threads=threads, max_seqs=max(max_target_seqs, 1)
    )
    if backend == "blast":
        # No MMseqs2 coverage equivalent; -c would be silently ignored.
        params = params.without_coverage_floor()

    queries = oa.read_fasta(input_path)
    targets = oa.read_fasta(fasta_path)
    hits = oa.search(queries, targets, params, exclude_self=False)

    with open(output_path, "w") as handle:
        for query in queries:
            for hit in hits.get(query, []):
                handle.write(
                    f"{hit.query}\t{hit.target}\t{hit.fident}\t"
                    f"{hit.evalue}\t{hit.bits}\n"
                )


def parse_search_results(output_path):
    top_hits = {}
    with open(output_path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            query_id = parts[0]
            if query_id in top_hits:
                continue
            top_hits[query_id] = {
                "query_id": query_id,
                "hit_id": parts[1],
                "pident": parts[2],
                "evalue": parts[3],
                "bitscore": parts[4],
            }
    return top_hits


def parse_all_search_results(output_path):
    hits_by_query = {}
    with open(output_path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            query_id = parts[0]
            hits_by_query.setdefault(query_id, []).append(
                {
                    "query_id": query_id,
                    "hit_id": parts[1],
                    "pident": parts[2],
                    "evalue": parts[3],
                    "bitscore": parts[4],
                }
            )
    return hits_by_query


def collect_test_set_ids(annotation_json):
    """The held-out test enzymes, read from the locked temporal partition.

    Both arms must exclude the *same* enzymes or the FuncPred-OG vs FuncPred-AI
    comparison measures the difference between two exclusion rules rather than
    between two methods. So neither arm implements the rule: both read
    `data/ml/holdout_partition.json`, built and date-verified by
    `code/ml/holdout.py`.

    An enzyme is held out only when every publication reporting any of its
    activities appeared on or after the Crossref-verified literature cutoff. The
    previous rule -- every non-NA `row_index` starting with `3` -- used the
    post-FuncFetch manual-curation source bucket as if it were a date, and put
    five enzymes published before the cutoff (one by fourteen years) into the
    test set.
    """
    ml_dir = Path(__file__).resolve().parents[2] / "code" / "ml"
    if str(ml_dir) not in sys.path:
        sys.path.insert(0, str(ml_dir))

    import holdout  # noqa: PLC0415

    holdout_ids, _train_mixed = holdout.partition_ids(annotation_json)
    return set(holdout_ids)


def select_top_hits(hits_by_query, excluded_hit_ids=None):
    excluded_hit_ids = excluded_hit_ids or set()
    top_hits = {}
    for query_id, hits in hits_by_query.items():
        for hit in hits:
            if hit["hit_id"] in excluded_hit_ids:
                continue
            top_hits[query_id] = hit
            break
    return top_hits


class Exclusions:
    """Characterized enzymes a given query may not copy an annotation from.

    Two conditions stack. `global_ids` is the fixed held-out test set, the same
    for every query (--include-test-set). `per_query` is the query's own group
    under --per-query-holdout, which differs per query and is the condition the ML
    leave-one-OG-out folds score under.

    Consulted only on the characterized side. Orthogroup assignment sees the
    whole sequence set; see the module docstring for why.
    """

    def __init__(self, global_ids=None, per_query=None, group_of=None):
        self.global_ids = frozenset(global_ids or ())
        self.per_query = per_query or {}
        self.group_of = group_of or {}

    def for_query(self, query_id):
        own_group = self.per_query.get(query_id)
        if not own_group:
            return self.global_ids
        return self.global_ids | own_group

    def group_for(self, query_id):
        return self.group_of.get(query_id, "")

    def n_excluded_for(self, query_id):
        return len(self.per_query.get(query_id, ()))


def load_group_map(path):
    """enzyme_id -> group, from the TSV code/ml/run.py writes beside folds.json.

    Two columns, header required. Any enzyme absent from the file has no group;
    such a query falls back to its orthogroup rather than being left unexcluded,
    because silently applying no exclusion would read as full coverage.
    """
    group_map = {}
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "enzyme_id" not in reader.fieldnames:
            raise ValueError(f"{path}: expected an 'enzyme_id' column")
        if "group" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a 'group' column")
        for row in reader:
            enzyme_id = (row["enzyme_id"] or "").strip()
            group = (row["group"] or "").strip()
            if enzyme_id and group:
                group_map[enzyme_id] = group
    if not group_map:
        raise ValueError(f"{path}: no enzyme/group rows")
    return group_map


def members_by_group(group_map):
    members = {}
    for enzyme_id, group in group_map.items():
        members.setdefault(group, set()).add(enzyme_id)
    return members


def resolve_query_group(query_id, assignment_hit, og_json, group_map):
    """The group whose annotations this query is not allowed to see.

    A query already in the database carries its own group. A novel query has
    none, so it inherits the group of the sequence that placed it -- holding out
    the neighbourhood it would have been annotated from, which is the point.
    """
    if group_map:
        group = group_map.get(query_id)
        if group:
            return group
        if assignment_hit:
            group = group_map.get(assignment_hit["hit_id"])
            if group:
                return group
    own_og = (og_json["og_map"].get(query_id) or {}).get("OG")
    if own_og:
        return own_og
    if assignment_hit:
        return get_og_for_hit(assignment_hit["hit_id"], og_json)
    return None


def build_query_exclusions(all_hits, og_json, group_map, base_excluded_ids, scope="group"):
    """Per-query exclusion sets, keyed on query id.

    scope='self' withholds only the query -- leave-one-enzyme-out, the condition
    under which FuncPred-OG is normally reported. scope='group' withholds the
    query's whole group, which is leave-one-OG-out. The two differ by exactly
    the thing the comparison is about: whether a same-orthogroup neighbour
    remains to copy from.
    """
    group_members = members_by_group(group_map) if group_map else None
    per_query = {}
    group_of = {}
    for query_id, assignment_hit in all_hits.items():
        if scope == "self":
            per_query[query_id] = frozenset({query_id})
            group_of[query_id] = "self"
            continue
        group = resolve_query_group(query_id, assignment_hit, og_json, group_map)
        if not group:
            continue
        if group_members is not None and group in group_members:
            members = group_members[group]
        else:
            og_entry = og_json["orthogroups"].get(group, {})
            members = set(og_entry.get("char_enz", []))
        # The query itself is in its own group by construction, but a novel
        # query is not in any of these lists -- exclude it explicitly so a
        # self-hit can never be transferred onto itself.
        members = set(members) | {query_id}
        per_query[query_id] = frozenset(members)
        group_of[query_id] = group
    return Exclusions(base_excluded_ids, per_query, group_of)


def filter_hits_by_query(hits_by_query, exclusions):
    filtered = {}
    for query_id, hits in hits_by_query.items():
        excluded = exclusions.for_query(query_id)
        kept_hits = [hit for hit in hits if hit["hit_id"] not in excluded]
        if kept_hits:
            filtered[query_id] = kept_hits
    return filtered


def filter_hits_for_query_ids(hits_by_query, allowed_query_ids):
    allowed_query_ids = set(allowed_query_ids)
    return {
        query_id: hits
        for query_id, hits in hits_by_query.items()
        if query_id in allowed_query_ids
    }


def parse_fasta_records(fasta_path):
    records = []
    header = None
    seq_lines = []
    with open(fasta_path) as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_lines)))
                header = line.rstrip("\n")
                seq_lines = []
            else:
                seq_lines.append(line.strip())
        if header is not None:
            records.append((header, "".join(seq_lines)))
    return records


def write_filtered_fasta(input_path, output_path, allowed_ids):
    allowed_ids = set(allowed_ids)
    records = parse_fasta_records(input_path)
    with open(output_path, "w") as handle:
        for header, sequence in records:
            fasta_id = header[1:].split()[0]
            if fasta_id not in allowed_ids:
                continue
            handle.write(f"{header}\n")
            handle.write(f"{sequence}\n")




def get_og_for_hit(hit_id, og_json):
    entry = og_json["og_map"].get(hit_id)
    if not entry:
        return None
    return entry.get("OG")


def get_usable_char_enzymes(og_entry, excluded_ids=None):
    excluded_ids = excluded_ids or set()
    return [
        enzyme_id
        for enzyme_id in og_entry.get("char_enz", [])
        if enzyme_id not in excluded_ids
    ]


def format_compound_metadata(compound_names, annotation_json):
    compound_ids = []
    compound_smiles = []
    for compound_name in compound_names:
        compound = annotation_json["compounds"].get(compound_name, {})
        compound_ids.append(str(compound.get("pubchem_id") or ""))
        compound_smiles.append(compound.get("smiles") or "")
    return {
        "compound_pubchem_ids": "; ".join(compound_ids),
        "compound_smiles": "; ".join(compound_smiles),
    }


def build_output_rows(
    all_hits,
    char_hits_by_query,
    og_json,
    annotation_json,
    backend,
    exclusions=None,
    og_support=None,
):
    exclusions = exclusions or Exclusions()
    og_support = og_support or {}
    rows = []
    for query_id, all_hit in all_hits.items():
        og_id = get_og_for_hit(all_hit["hit_id"], og_json)
        og_entry = og_json["orthogroups"].get(og_id, {}) if og_id else {}
        lineage = og_entry.get("narrowest_common_lineage") or og_entry.get("narrowest_lineage") or ""
        mean_pid = og_entry.get("mean_percent_identity", "")
        char_enzymes = get_usable_char_enzymes(og_entry, exclusions.for_query(query_id))
        support = og_support.get(og_id or "", {})

        base_row = {
            "Query": query_id,
            "Search_Backend": backend,
            "OG_Assignment_Hit": all_hit["hit_id"],
            "OG_Assignment_Pident": all_hit["pident"],
            "OG_Assignment_Evalue": all_hit["evalue"],
            "Orthologous_Group": og_id or "",
            "Narrowest_Common_Lineage": lineage,
            "Mean_Percent_Identity": mean_pid,
            "Bootstrap_Support_Union": support.get("union", ""),
            "Bootstrap_Support_Best_Hit": support.get("best_hit", ""),
            "OG_Characterized_Members": support.get("n_members", ""),
            "Excluded_Group": exclusions.group_for(query_id),
            "Excluded_Members": exclusions.n_excluded_for(query_id) or "",
            "Characterized_Hit": "",
            "Characterized_Hit_Pident": "",
            "Characterized_Hit_Evalue": "",
            "Characterized_Hit_OG": "",
            "Characterized_Hit_OG_Match": "",
            "Inference_Status": "",
            "Common_Name": "",
            "Full_Name": "",
            "Associated_Compounds": "",
            "Compound_PubChem_IDs": "",
            "Compound_SMILES": "",
        }

        if not og_id:
            row = dict(base_row)
            row["Inference_Status"] = "og_not_found_for_top_hit"
            rows.append(row)
            continue

        if not char_enzymes:
            row = dict(base_row)
            row["Inference_Status"] = "no_characterized_enzyme_in_og"
            rows.append(row)
            continue

        char_hits_for_query = char_hits_by_query.get(query_id, [])
        char_hits_in_same_og = [
            hit for hit in char_hits_for_query if hit["hit_id"] in char_enzymes
        ]

        if not char_hits_in_same_og:
            row = dict(base_row)
            row["Inference_Status"] = "no_characterized_hit_found_in_og"
            rows.append(row)
            continue

        hit_index = {hit["hit_id"]: hit for hit in char_hits_in_same_og}
        for char_enzyme_id in char_enzymes:
            row = dict(base_row)
            char_hit = hit_index.get(char_enzyme_id)
            if not char_hit:
                row["Characterized_Hit"] = char_enzyme_id
                row["Characterized_Hit_OG"] = og_id
                row["Characterized_Hit_OG_Match"] = "Yes"
                row["Inference_Status"] = "characterized_enzyme_not_returned"
                enzyme_info = annotation_json["enzymes"].get(char_enzyme_id)
                if enzyme_info:
                    compounds = enzyme_info.get("associated_compounds", [])
                    compound_metadata = format_compound_metadata(compounds, annotation_json)
                    row["Common_Name"] = enzyme_info.get("common_name", "")
                    row["Full_Name"] = enzyme_info.get("full_name", "")
                    row["Associated_Compounds"] = "; ".join(compounds)
                    row["Compound_PubChem_IDs"] = compound_metadata["compound_pubchem_ids"]
                    row["Compound_SMILES"] = compound_metadata["compound_smiles"]
                rows.append(row)
                continue

            char_hit_og = get_og_for_hit(char_hit["hit_id"], og_json) or ""
            row["Characterized_Hit"] = char_hit["hit_id"]
            row["Characterized_Hit_Pident"] = char_hit["pident"]
            row["Characterized_Hit_Evalue"] = char_hit["evalue"]
            row["Characterized_Hit_OG"] = char_hit_og
            row["Characterized_Hit_OG_Match"] = "Yes" if char_hit_og == og_id else "No"

            enzyme_info = annotation_json["enzymes"].get(char_hit["hit_id"])
            if not enzyme_info:
                row["Inference_Status"] = "characterized_hit_missing_annotation"
                rows.append(row)
                continue

            compounds = enzyme_info.get("associated_compounds", [])
            compound_metadata = format_compound_metadata(compounds, annotation_json)
            row["Inference_Status"] = "ok"
            row["Common_Name"] = enzyme_info.get("common_name", "")
            row["Full_Name"] = enzyme_info.get("full_name", "")
            row["Associated_Compounds"] = "; ".join(compounds)
            row["Compound_PubChem_IDs"] = compound_metadata["compound_pubchem_ids"]
            row["Compound_SMILES"] = compound_metadata["compound_smiles"]
            rows.append(row)

    return rows


def write_tsv(rows, output_path):
    headers = [
        "Query",
        "Search_Backend",
        "OG_Assignment_Hit",
        "OG_Assignment_Pident",
        "OG_Assignment_Evalue",
        "Orthologous_Group",
        "Narrowest_Common_Lineage",
        "Mean_Percent_Identity",
        "Bootstrap_Support_Union",
        "Bootstrap_Support_Best_Hit",
        "OG_Characterized_Members",
        "Excluded_Group",
        "Excluded_Members",
        "Characterized_Hit",
        "Characterized_Hit_Pident",
        "Characterized_Hit_Evalue",
        "Characterized_Hit_OG",
        "Characterized_Hit_OG_Match",
        "Inference_Status",
        "Common_Name",
        "Full_Name",
        "Associated_Compounds",
        "Compound_PubChem_IDs",
        "Compound_SMILES",
    ]
    with open(output_path, "w") as handle:
        handle.write("\t".join(headers) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(header, "")) for header in headers) + "\n")


# Legacy HTML helpers from the website version are retained below but intentionally unused.
def generate_dropdown_html(top_hits):
    dropdown = '<label for="queryDropdown">Select a query:</label>\n'
    dropdown += '<select id="queryDropdown" onchange="displayHitInfo()">\n'
    dropdown += '  <option value="">Select a Query</option>\n'
    for query_id in top_hits:
        dropdown += f'  <option value="{query_id}">{query_id}</option>\n'
    dropdown += '</select>\n'
    dropdown += """
    <script>
      const hitData = {
    """
    for query_id, hit in top_hits.items():
        dropdown += f'    "{query_id}": "{hit}",\n'
    dropdown += """  };

      function displayHitInfo() {
        const selected = document.getElementById('queryDropdown').value;
        document.getElementById('hitResult').innerText = hitData[selected] || "No result";
      }
    </script>
    <p id="hitResult">Select a query to view result</p>
    """
    return dropdown


def main():
    args = parse_args()

    family_name = args.family.lower()
    input_type = args.input_type
    user_input = args.input
    backend = args.backend
    exclude_test = not args.include_test_set
    test_set_only = args.test_set_only

    if family_name not in FAMILY_CONFIG:
        print(f"Error: Unknown enzyme family '{family_name}'.", file=sys.stderr)
        sys.exit(1)
    if test_set_only and input_type != "file":
        print("Error: --test-set-only requires --input-type file.", file=sys.stderr)
        sys.exit(1)
    if args.group_map and args.per_query_holdout != "group":
        print(
            "Error: --group-map only applies with --per-query-holdout group.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.per_query_holdout != "none" and exclude_test:
        print(
            "[NOTE] --per-query-holdout with the default test-set filter holds out "
            "both the test set and the per-query set. For a head-to-head against a "
            "leave-one-OG-out run, pass --include-test-set so the per-query holdout "
            "is the only thing held out.",
            file=sys.stderr,
        )

    config = FAMILY_CONFIG[family_name]
    combined_fasta = ensure_combined_fasta(config["char_fasta"], config["unchar_fasta"])
    og_json = load_json(config["og_json"])
    annotation_json = load_json(config["annotation_json"])
    test_set_ids = collect_test_set_ids(annotation_json)
    excluded_test_ids = test_set_ids if exclude_test else set()
    group_map = load_group_map(args.group_map) if args.group_map else None

    temp_input_file = WORK_DIR / "tmp" / f"{uuid.uuid4().hex}.fasta"
    temp_filtered_input_file = WORK_DIR / "tmp" / f"{uuid.uuid4().hex}.filtered.fasta"
    temp_search_all = WORK_DIR / "tmp" / f"{uuid.uuid4().hex}.all.tsv"
    temp_search_char = WORK_DIR / "tmp" / f"{uuid.uuid4().hex}.char.tsv"
    ensure_parent(temp_input_file)
    ensure_parent(temp_filtered_input_file)

    created_temp_input = False
    created_filtered_input = False

    try:
        if input_type == "text":
            write_text_input_fasta(user_input, temp_input_file)
            input_path = temp_input_file
            created_temp_input = True
        elif input_type == "file":
            input_path = Path(user_input)
        else:
            print("Error: Invalid input type. Use 'text' or 'file'.", file=sys.stderr)
            sys.exit(1)

        if not input_path.exists():
            print(f"Error: Input file not found: {input_path}", file=sys.stderr)
            sys.exit(1)

        if test_set_only:
            write_filtered_fasta(input_path, temp_filtered_input_file, test_set_ids)
            input_path = temp_filtered_input_file
            created_filtered_input = True
            if count_fasta_records(input_path) == 0:
                print("Error: No held-out test sequences were found in the input FASTA.", file=sys.stderr)
                sys.exit(1)

        final_tsv_path = (
            args.output
            if args.output is not None
            else WORK_DIR / "outputs" / f"{uuid.uuid4().hex}.annotated.tsv"
        )
        ensure_parent(final_tsv_path)

        all_search_max = count_fasta_records(combined_fasta) if exclude_test else 1
        run_search(
            input_path,
            temp_search_all,
            combined_fasta,
            backend,
            max_target_seqs=all_search_max,
            threads=args.threads,
        )
        all_hits_by_query = parse_all_search_results(temp_search_all)
        # Assignment sees every sequence bar the fixed test-set filter. Group
        # exclusion is a rule about annotations, not about sequences existing.
        all_hits = select_top_hits(all_hits_by_query, excluded_test_ids)
        if not all_hits:
            with open(final_tsv_path, "w") as handle:
                handle.write("Query\tInference_Status\nNOHIT\tno_hits_found\n")
            print(final_tsv_path)
            return

        if args.per_query_holdout != "none":
            exclusions = build_query_exclusions(
                all_hits,
                og_json,
                group_map,
                excluded_test_ids,
                scope=args.per_query_holdout,
            )
            ungrouped = [q for q in all_hits if q not in exclusions.per_query]
            if ungrouped:
                print(
                    f"[WARNING] {len(ungrouped)} quer(ies) resolved to no group and "
                    "were scored with nothing held out; they are not comparable to a "
                    f"leave-one-OG-out fold: {', '.join(sorted(ungrouped)[:5])}",
                    file=sys.stderr,
                )
        else:
            exclusions = Exclusions(excluded_test_ids)

        eligible_queries = []
        for hit in all_hits.values():
            og_id = get_og_for_hit(hit["hit_id"], og_json)
            og_entry = og_json["orthogroups"].get(og_id, {}) if og_id else {}
            usable_char_enzymes = get_usable_char_enzymes(
                og_entry, exclusions.for_query(hit["query_id"])
            )
            if usable_char_enzymes:
                eligible_queries.append(hit["query_id"])

        char_hits = {}
        if eligible_queries:
            max_target_seqs = len(annotation_json["enzymes"])
            run_search(
                input_path,
                temp_search_char,
                config["char_fasta"],
                backend,
                max_target_seqs=max_target_seqs,
                threads=args.threads,
            )
            char_hits = filter_hits_by_query(
                parse_all_search_results(temp_search_char),
                exclusions,
            )
            char_hits = filter_hits_for_query_ids(char_hits, all_hits.keys())

        rows = build_output_rows(
            all_hits,
            char_hits,
            og_json,
            annotation_json,
            backend,
            exclusions=exclusions,
            og_support=load_og_support(config["og_support_tsv"]),
        )
        write_tsv(rows, final_tsv_path)
        print(final_tsv_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        for temp_path in (temp_search_all, temp_search_char):
            if temp_path.exists():
                temp_path.unlink()
        if created_temp_input and temp_input_file.exists():
            temp_input_file.unlink()
        if created_filtered_input and temp_filtered_input_file.exists():
            temp_filtered_input_file.unlink()


if __name__ == "__main__":
    main()
