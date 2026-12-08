#!/usr/bin/env bash
# Summarize characterized and uncharacterized group counts from a PID table
# and OG database JSON. Pass both paths explicitly for the current layout.
set -euo pipefail

TSV_PATH="${1:-phylogeny/iTOL_tree_annotation/BAHDv8_og_pid.jaccard.tsv}"
OG_JSON_PATH="${2:-OG/BAHDv8_OG.json}"

if [[ ! -f "$TSV_PATH" ]]; then
  echo "ERROR: TSV file not found: $TSV_PATH" >&2
  exit 1
fi

if [[ ! -f "$OG_JSON_PATH" ]]; then
  echo "ERROR: OG JSON file not found: $OG_JSON_PATH" >&2
  exit 1
fi

python - "$TSV_PATH" "$OG_JSON_PATH" <<'PY'
import csv
import sys
import json
import re
from collections import defaultdict

tsv_path, og_json_path = sys.argv[1:3]

required_cols = ["og", "n_char", "n_total", "mean_pid_all"]
rows = {}
with open(tsv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    missing = [col for col in required_cols if col not in (reader.fieldnames or [])]
    if missing:
        print(f"ERROR: Missing required TSV columns: {', '.join(missing)}", file=sys.stderr)
        sys.exit(2)

    for rec in reader:
        og = rec["og"].strip()
        if not og:
            continue
        n_char = int(float(rec["n_char"]))
        n_total = int(float(rec["n_total"]))
        mean_pid_all = float(rec["mean_pid_all"])
        rows[og] = {
            "n_char": n_char,
            "n_total": n_total,
            "n_unchar": n_total - n_char,
            "mean_pid_all": mean_pid_all,
        }

if not rows:
    print(f"ERROR: No OG rows parsed from TSV: {tsv_path}", file=sys.stderr)
    sys.exit(2)

with open(og_json_path, "r", encoding="utf-8") as f:
    db = json.load(f)

orthogroups = db.get("orthogroups", {})
if not isinstance(orthogroups, dict):
    print(f"ERROR: {og_json_path} does not contain an 'orthogroups' object", file=sys.stderr)
    sys.exit(3)

def calc_summary(og_ids):
    n = len(og_ids)
    if n == 0:
        return {"n": 0, "avg_mean_pid_all": 0.0, "mean_n_unchar": 0.0}
    return {
        "n": n,
        "avg_mean_pid_all": sum(rows[og]["mean_pid_all"] for og in og_ids) / n,
        "mean_n_unchar": sum(rows[og]["n_unchar"] for og in og_ids) / n,
    }

def count_unchar_species_from_prefixes(entry):
    unchar_prefixes = set()
    for enz in entry.get("unchar_enz", []):
        m = re.match(r"^([A-Za-z]{4})_", enz)
        if m:
            unchar_prefixes.add(m.group(1).lower())
    return len(unchar_prefixes)

def calc_json_unchar_mean(og_ids):
    uniq_counts = []
    species_counts = []
    n_unchar_per_species_vals = []
    missing = 0
    for og in og_ids:
        entry = orthogroups.get(og)
        if entry is None:
            missing += 1
            continue
        unchar_count = len(set(entry.get("unchar_enz", [])))
        species_count = count_unchar_species_from_prefixes(entry)
        uniq_counts.append(unchar_count)
        species_counts.append(species_count)
        n_unchar_per_species_vals.append((unchar_count / species_count) if species_count > 0 else 0.0)
    n = len(uniq_counts)
    mean_unique = (sum(uniq_counts) / n) if n else 0.0
    mean_species = (sum(species_counts) / n) if n else 0.0
    mean_n_unchar_per_species = (sum(n_unchar_per_species_vals) / n) if n else 0.0
    return {
        "n_in_json": n,
        "mean_unique_unchar": mean_unique,
        "mean_unchar_species": mean_species,
        "mean_n_unchar_per_species": mean_n_unchar_per_species,
        "missing": missing,
    }

char_ogs = [og for og, rec in rows.items() if rec["n_char"] > 0]
unchar_ogs = [og for og, rec in rows.items() if rec["n_char"] == 0]

char_tsv = calc_summary(char_ogs)
unchar_tsv = calc_summary(unchar_ogs)
char_json = calc_json_unchar_mean(char_ogs)
unchar_json = calc_json_unchar_mean(unchar_ogs)

print(f"From TSV ({tsv_path}):")
print(
    "charOGs\t\t"
    f"n_ogs={char_tsv['n']}\t"
    f"avg_mean_pid_all={char_tsv['avg_mean_pid_all']:.6f}\t"
    f"mean_n_unchar(n_total-n_char)={char_tsv['mean_n_unchar']:.6f}"
)
print(
    "uncharOGs\t"
    f"n_ogs={unchar_tsv['n']}\t"
    f"avg_mean_pid_all={unchar_tsv['avg_mean_pid_all']:.6f}\t"
    f"mean_n_unchar(n_total-n_char)={unchar_tsv['mean_n_unchar']:.6f}"
)

print(f"\nJSON cross-check ({og_json_path}):")
print(
    "charOGs\t\t"
    f"n_ogs_in_json={char_json['n_in_json']}\t"
    f"mean_unique_unchar_enz(json)={char_json['mean_unique_unchar']:.6f}\t"
    f"mean_unchar_species(json_prefixes)={char_json['mean_unchar_species']:.6f}\t"
    f"mean_n_unchar_per_species={char_json['mean_n_unchar_per_species']:.6f}\t"
    f"missing_ogs_in_json={char_json['missing']}"
)
print(
    "uncharOGs\t"
    f"n_ogs_in_json={unchar_json['n_in_json']}\t"
    f"mean_unique_unchar_enz(json)={unchar_json['mean_unique_unchar']:.6f}\t"
    f"mean_unchar_species(json_prefixes)={unchar_json['mean_unchar_species']:.6f}\t"
    f"mean_n_unchar_per_species={unchar_json['mean_n_unchar_per_species']:.6f}\t"
    f"missing_ogs_in_json={unchar_json['missing']}"
)

level_order = ["species", "genus", "family", "order"] + [f"clade{i}" for i in range(1, 9)]

def infer_lineage_level(og_entry):
    narrowest = og_entry.get("narrowest_common_lineage")
    lineages = og_entry.get("lineages", {})
    if not isinstance(narrowest, str) or not narrowest:
        return "unknown", []
    if not isinstance(lineages, dict):
        return "unmapped", []
    hits = []
    for level in level_order:
        vals = lineages.get(level, [])
        if isinstance(vals, list) and narrowest in vals:
            hits.append(level)
    if hits:
        return hits[0], hits
    return "unmapped", []

agg = defaultdict(
    lambda: defaultdict(
        lambda: {
            "n": 0,
            "sum_pid": 0.0,
            "sum_n_unchar": 0.0,
            "sum_json_unchar": 0.0,
            "sum_species": 0.0,
            "sum_n_unchar_per_species": 0.0,
        }
    )
)
ambiguous_hits = 0
missing_in_json = 0

for og, rec in rows.items():
    og_entry = orthogroups.get(og)
    if og_entry is None:
        missing_in_json += 1
        continue
    level, hits = infer_lineage_level(og_entry)
    if len(hits) > 1:
        ambiguous_hits += 1
    group = "charOGs" if rec["n_char"] > 0 else "uncharOGs"
    uniq_unchar = len(set(og_entry.get("unchar_enz", [])))
    uniq_species = count_unchar_species_from_prefixes(og_entry)
    n_unchar_per_species = (rec["n_unchar"] / uniq_species) if uniq_species > 0 else 0.0

    slot = agg[level][group]
    slot["n"] += 1
    slot["sum_pid"] += rec["mean_pid_all"]
    slot["sum_n_unchar"] += rec["n_unchar"]
    slot["sum_json_unchar"] += uniq_unchar
    slot["sum_species"] += uniq_species
    slot["sum_n_unchar_per_species"] += n_unchar_per_species

print("\nBy narrowest lineage level (assigned from JSON):")
print("lineage_level\tgroup\tn_ogs\tavg_mean_pid_all\tmean_n_unchar_tsv\tmean_unique_unchar_json\tmean_unchar_species\tmean_n_unchar_per_species\tdelta_json_minus_tsv")

extra_levels = sorted(level for level in agg if level not in level_order)
for level in level_order + extra_levels:
    if level not in agg:
        continue
    for group in ("charOGs", "uncharOGs"):
        stats = agg[level].get(group)
        if not stats or stats["n"] == 0:
            continue
        n = stats["n"]
        mean_pid = stats["sum_pid"] / n
        mean_unchar_tsv = stats["sum_n_unchar"] / n
        mean_unchar_json = stats["sum_json_unchar"] / n
        mean_unchar_species = stats["sum_species"] / n
        mean_n_unchar_per_species = stats["sum_n_unchar_per_species"] / n
        delta = mean_unchar_json - mean_unchar_tsv
        print(
            f"{level}\t{group}\t{n}\t{mean_pid:.6f}\t"
            f"{mean_unchar_tsv:.6f}\t{mean_unchar_json:.6f}\t{mean_unchar_species:.6f}\t"
            f"{mean_n_unchar_per_species:.6f}\t{delta:.6f}"
        )

print("\nChar vs Unchar deltas by lineage level (unchar - char):")
print("lineage_level\tdelta_avg_mean_pid_all\tdelta_mean_n_unchar_tsv\tdelta_mean_unchar_species\tdelta_mean_n_unchar_per_species")

for level in level_order + extra_levels:
    if level not in agg:
        continue
    char_stats = agg[level].get("charOGs")
    unchar_stats = agg[level].get("uncharOGs")
    if not char_stats or char_stats["n"] == 0:
        continue
    if not unchar_stats or unchar_stats["n"] == 0:
        continue

    char_mean_pid = char_stats["sum_pid"] / char_stats["n"]
    unchar_mean_pid = unchar_stats["sum_pid"] / unchar_stats["n"]
    char_mean_unchar_tsv = char_stats["sum_n_unchar"] / char_stats["n"]
    unchar_mean_unchar_tsv = unchar_stats["sum_n_unchar"] / unchar_stats["n"]
    char_mean_unchar_species = char_stats["sum_species"] / char_stats["n"]
    unchar_mean_unchar_species = unchar_stats["sum_species"] / unchar_stats["n"]
    char_mean_n_unchar_per_species = char_stats["sum_n_unchar_per_species"] / char_stats["n"]
    unchar_mean_n_unchar_per_species = unchar_stats["sum_n_unchar_per_species"] / unchar_stats["n"]

    delta_avg_mean_pid_all = unchar_mean_pid - char_mean_pid
    delta_mean_n_unchar_tsv = unchar_mean_unchar_tsv - char_mean_unchar_tsv
    delta_mean_unchar_species = unchar_mean_unchar_species - char_mean_unchar_species
    delta_mean_n_unchar_per_species = unchar_mean_n_unchar_per_species - char_mean_n_unchar_per_species

    print(
        f"{level}\t{delta_avg_mean_pid_all:.6f}\t{delta_mean_n_unchar_tsv:.6f}\t"
        f"{delta_mean_unchar_species:.6f}\t{delta_mean_n_unchar_per_species:.6f}"
    )

print(
    "\nLineage assignment diagnostics:\t"
    f"missing_ogs_in_json={missing_in_json}\t"
    f"ambiguous_narrowest_hits={ambiguous_hits}"
)
PY
