"""
Functional inference for BAHD orthogroups using either BLASTP or MMseqs2.

Usage:
    python BAHDv7_FP_OG/FP_OG.py --family bahd --input-type file --input BLAST_DB_all_BAHD/unchar_BAHD.fa --backend mmseqs
    python BAHDv7_FP_OG/FP_OG.py --family bahd --input-type file --input BAHDv7.pfam.fa --backend mmseqs
    python BAHDv7_FP_OG/FP_OG.py --family bahd --input-type file --input BAHDv7.pfam.fa --include-test-set
    python BAHDv7_FP_OG/FP_OG.py --family bahd --input-type file --input BAHDv7.pfam.fa --test-set-only

Arguments:
    --family
        Currently supported: bahd
    --input-type
        Either "text" for a raw protein sequence or "file" for a FASTA file path
    --input
        Protein sequence string when inputType=text, or FASTA file path when inputType=file
    --backend
        Optional. "blast" by default. Set to "mmseqs" to use MMseqs2 instead.
    --include-test-set
        Optional. Include held-out test enzymes in hit selection. By default, held-out test
        enzymes are excluded to simulate an OG database where the test set was not present.
    --test-set-only
        Optional. For file inputs, pre-filter the query FASTA down to held-out test enzymes only.

Behavior:
    1. Search the query against the full BAHD sequence set to assign an orthogroup.
    2. If that orthogroup contains characterized enzymes, search against the characterized BAHD set.
    3. Write an annotated TSV with OG lineage, mean_percent_identity, and compound PubChem/SMILES data.

Output location:
    All runtime files, cached databases, and output TSV files are written under:
        BAHDv7_FP_OG/work/
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = SCRIPT_DIR / "work"

MMSEQS_CANDIDATES = [
    Path("/programs/mmseqs-avx2-18/bin/mmseqs"),
    Path("/programs/mmseqs-sse4-18/bin/mmseqs"),
    Path("/programs/mmseqs-gpu-18/bin/mmseqs"),
]

FAMILY_CONFIG = {
    "bahd": {
        "char_fasta": REPO_ROOT / "BAHDv7.pfam.fa",
        "unchar_fasta": REPO_ROOT / "BLAST_DB_all_BAHD" / "unchar_BAHD.fa",
        "og_json": REPO_ROOT / "OG" / "BAHDv7_OG.json",
        "annotation_json": REPO_ROOT / "BAHDv7.pfam.og.struct.json",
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
        default="blast",
        help="Search backend to use. Default: blast",
    )
    parser.add_argument(
        "--include-test-set",
        action="store_true",
        help=(
            "Include held-out test enzymes (row_index prefix 3) in hit selection. "
            "Default behavior excludes them."
        ),
    )
    parser.add_argument(
        "--test-set-only",
        action="store_true",
        help="Restrict file-input queries to held-out test enzymes only.",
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
                    shutil.copyfileobj(in_handle, out_handle)
    return combined_fasta


def safe_cache_prefix(prefix_root, source_path):
    safe_name = source_path.name.replace(".", "_")
    return prefix_root / safe_name


def ensure_blast_db(fasta_path):
    db_prefix = safe_cache_prefix(WORK_DIR / "cache" / "blast_db", fasta_path)
    pin_path = Path(f"{db_prefix}.pin")
    ensure_parent(pin_path)
    if needs_refresh(pin_path, [fasta_path]):
        cmd = [
            "makeblastdb",
            "-in",
            str(fasta_path),
            "-dbtype",
            "prot",
            "-out",
            str(db_prefix),
        ]
        subprocess.run(cmd, check=True)
    return db_prefix


def resolve_mmseqs_binary():
    mmseqs_path = shutil.which("mmseqs")
    if mmseqs_path:
        return mmseqs_path
    for candidate in MMSEQS_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "mmseqs was not found in PATH or in /programs/mmseqs-{avx2,sse4,gpu}-18/bin"
    )


def ensure_mmseqs_db(fasta_path, mmseqs_binary):
    db_prefix = safe_cache_prefix(WORK_DIR / "cache" / "mmseqs_db", fasta_path)
    dbtype_path = Path(f"{db_prefix}.dbtype")
    ensure_parent(dbtype_path)
    if needs_refresh(dbtype_path, [fasta_path]):
        cmd = [mmseqs_binary, "createdb", str(fasta_path), str(db_prefix)]
        subprocess.run(cmd, check=True)
    return db_prefix


def run_blast(input_path, output_path, fasta_path, max_target_seqs=1):
    db_prefix = ensure_blast_db(fasta_path)
    cmd = [
        "blastp",
        "-query",
        str(input_path),
        "-db",
        str(db_prefix),
        "-out",
        str(output_path),
        "-outfmt",
        "6 qseqid sseqid pident evalue bitscore",
        "-max_target_seqs",
        str(max_target_seqs),
        "-max_hsps",
        "1",
    ]
    subprocess.run(cmd, check=True)


def run_mmseqs(input_path, output_path, fasta_path, max_seqs=1):
    mmseqs_binary = resolve_mmseqs_binary()
    target_db = ensure_mmseqs_db(fasta_path, mmseqs_binary)

    run_id = uuid.uuid4().hex
    query_db = WORK_DIR / "cache" / "mmseqs_query" / f"{run_id}_query"
    result_db = WORK_DIR / "cache" / "mmseqs_result" / f"{run_id}_result"
    tmp_dir = WORK_DIR / "cache" / "mmseqs_tmp" / run_id
    ensure_parent(query_db)
    ensure_parent(result_db)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            [mmseqs_binary, "createdb", str(input_path), str(query_db)],
            check=True,
        )
        subprocess.run(
            [
                mmseqs_binary,
                "search",
                str(query_db),
                str(target_db),
                str(result_db),
                str(tmp_dir),
                "--max-seqs",
                str(max_seqs),
                "--threads",
                str(os.cpu_count() or 1),
            ],
            check=True,
        )
        subprocess.run(
            [
                mmseqs_binary,
                "convertalis",
                str(query_db),
                str(target_db),
                str(result_db),
                str(output_path),
                "--format-output",
                "query,target,pident,evalue,bits",
            ],
            check=True,
        )
    finally:
        for prefix in (query_db, result_db):
            for path in prefix.parent.glob(f"{prefix.name}*"):
                if path.is_file():
                    path.unlink()
                elif path.is_dir():
                    shutil.rmtree(path)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


def run_search(input_path, output_path, fasta_path, backend, max_target_seqs=1):
    if backend == "blast":
        run_blast(input_path, output_path, fasta_path, max_target_seqs=max_target_seqs)
        return
    if backend == "mmseqs":
        run_mmseqs(input_path, output_path, fasta_path, max_seqs=max_target_seqs)
        return
    raise ValueError(f"Unsupported backend: {backend}")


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
    test_ids = set()
    for enzyme_id, enzyme_info in annotation_json["enzymes"].items():
        row_index = enzyme_info.get("row_index") or []
        if isinstance(row_index, str):
            row_index = [row_index]
        row_prefixes = {
            str(value).strip()[0]
            for value in row_index
            if str(value).strip() and str(value).strip() != "NA"
        }
        if row_prefixes == {"3"}:
            test_ids.add(enzyme_id)
    return test_ids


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


def build_excluded_hit_ids(base_excluded_ids):
    return set(base_excluded_ids or set())


def filter_hits_by_query(hits_by_query, excluded_hit_ids=None):
    excluded_hit_ids = excluded_hit_ids or set()
    filtered = {}
    for query_id, hits in hits_by_query.items():
        kept_hits = [hit for hit in hits if hit["hit_id"] not in excluded_hit_ids]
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


def get_usable_char_enzymes(og_entry, excluded_test_ids=None):
    excluded_test_ids = excluded_test_ids or set()
    return [
        enzyme_id
        for enzyme_id in og_entry.get("char_enz", [])
        if enzyme_id not in excluded_test_ids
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
    excluded_test_ids=None,
):
    excluded_test_ids = excluded_test_ids or set()
    rows = []
    for query_id, all_hit in all_hits.items():
        og_id = get_og_for_hit(all_hit["hit_id"], og_json)
        og_entry = og_json["orthogroups"].get(og_id, {}) if og_id else {}
        lineage = og_entry.get("narrowest_common_lineage") or og_entry.get("narrowest_lineage") or ""
        mean_pid = og_entry.get("mean_percent_identity", "")
        char_enzymes = get_usable_char_enzymes(og_entry, excluded_test_ids)

        base_row = {
            "Query": query_id,
            "Search_Backend": backend,
            "OG_Assignment_Hit": all_hit["hit_id"],
            "OG_Assignment_Pident": all_hit["pident"],
            "OG_Assignment_Evalue": all_hit["evalue"],
            "Orthologous_Group": og_id or "",
            "Narrowest_Common_Lineage": lineage,
            "Mean_Percent_Identity": mean_pid,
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

    config = FAMILY_CONFIG[family_name]
    combined_fasta = ensure_combined_fasta(config["char_fasta"], config["unchar_fasta"])
    og_json = load_json(config["og_json"])
    annotation_json = load_json(config["annotation_json"])
    test_set_ids = collect_test_set_ids(annotation_json)
    excluded_test_ids = test_set_ids if exclude_test else set()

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

        final_tsv_path = WORK_DIR / "outputs" / f"{uuid.uuid4().hex}.annotated.tsv"
        ensure_parent(final_tsv_path)

        excluded_hit_ids = build_excluded_hit_ids(excluded_test_ids)

        all_search_max = count_fasta_records(combined_fasta) if exclude_test else 1
        run_search(
            input_path,
            temp_search_all,
            combined_fasta,
            backend,
            max_target_seqs=all_search_max,
        )
        all_hits_by_query = parse_all_search_results(temp_search_all)
        all_hits = select_top_hits(all_hits_by_query, excluded_hit_ids)
        if not all_hits:
            with open(final_tsv_path, "w") as handle:
                handle.write("Query\tInference_Status\nNOHIT\tno_hits_found\n")
            print(final_tsv_path)
            return

        eligible_queries = []
        for hit in all_hits.values():
            og_id = get_og_for_hit(hit["hit_id"], og_json)
            og_entry = og_json["orthogroups"].get(og_id, {}) if og_id else {}
            usable_char_enzymes = get_usable_char_enzymes(og_entry, excluded_test_ids)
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
            )
            char_hits = filter_hits_by_query(
                parse_all_search_results(temp_search_char),
                excluded_hit_ids,
            )
            char_hits = filter_hits_for_query_ids(char_hits, all_hits.keys())

        rows = build_output_rows(
            all_hits,
            char_hits,
            og_json,
            annotation_json,
            backend,
            excluded_test_ids=excluded_test_ids,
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
