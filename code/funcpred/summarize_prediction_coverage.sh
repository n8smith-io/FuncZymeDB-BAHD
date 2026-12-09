#!/usr/bin/env bash
# Report coverage across matched FASTA, AI summary and OG annotation records.
# The AI columns in this utility count thresholded predictions. Figure S10 uses score availability.
set -euo pipefail

FASTA_PATH="${1:-data/orthology/unchar_BAHD.fa}"
AI_SUMMARY_TSV="${2:-ML/prediction/unchar_BAHD_predictions_all_species_esmc_seq_embed.sequence_summary.tsv}"
OG_ANNOTATED_TSV="${3:-data/funcpred/og/website/reference_predictions.tsv}"

if [[ ! -f "$FASTA_PATH" ]]; then
  echo "ERROR: FASTA file not found: $FASTA_PATH" >&2
  exit 1
fi

if [[ ! -f "$AI_SUMMARY_TSV" ]]; then
  echo "ERROR: FuncPred-AI sequence summary TSV not found: $AI_SUMMARY_TSV" >&2
  exit 1
fi

if [[ ! -f "$OG_ANNOTATED_TSV" ]]; then
  echo "ERROR: FuncPred-OG annotated TSV not found: $OG_ANNOTATED_TSV" >&2
  exit 1
fi

python - "$FASTA_PATH" "$AI_SUMMARY_TSV" "$OG_ANNOTATED_TSV" <<'PY'
import csv
import sys
from pathlib import Path

fasta_path, ai_summary_tsv, og_annotated_tsv = sys.argv[1:4]


def die(message: str, exit_code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def read_fasta_ids(path: str) -> list[str]:
    ids = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                ids.append(line[1:].split()[0])
    if not ids:
        die(f"no FASTA records found in {path}")
    if len(ids) != len(set(ids)):
        die(f"duplicate FASTA IDs found in {path}")
    return ids


def pct(count: int, total: int) -> str:
    if total == 0:
        return "0.0"
    value = 100.0 * count / total
    # Manuscript display convention: avoid 100.0% unless coverage is complete.
    if count < total and value >= 99.95:
        return "99.9"
    return f"{value:.1f}"


def get_col(fieldnames: list[str] | None, *names: str) -> str:
    if not fieldnames:
        die("TSV header is empty")
    for name in names:
        if name in fieldnames:
            return name
    die(f"missing required column; expected one of: {', '.join(names)}")


fasta_ids = read_fasta_ids(fasta_path)
fasta_set = set(fasta_ids)
total = len(fasta_ids)

ai_seen = set()
ai_extra = set()
ai_duplicate = set()
ai_any = set()
ai_donor = set()
ai_acceptor = set()

with open(ai_summary_tsv, "r", encoding="utf-8", newline="") as handle:
    reader = csv.DictReader(handle, delimiter="\t")
    id_col = get_col(reader.fieldnames, "fasta_id", "Query")
    donor_col = get_col(
        reader.fieldnames,
        "n_donor_predicted_positive",
        "N_Donor_Predicted_Positive",
        "N_Donor_Type_Predicted_Positive",
    )
    acceptor_col = get_col(
        reader.fieldnames,
        "n_acceptor_class_predicted_positive",
        "N_Acceptor_Class_Predicted_Positive",
        "N_Acceptor_Predicted_Positive",
    )

    for row in reader:
        fasta_id = (row.get(id_col) or "").strip()
        if not fasta_id:
            continue
        if fasta_id not in fasta_set:
            ai_extra.add(fasta_id)
            continue
        if fasta_id in ai_seen:
            ai_duplicate.add(fasta_id)
            continue
        ai_seen.add(fasta_id)

        donor_positive = float(row.get(donor_col) or 0) > 0
        acceptor_positive = float(row.get(acceptor_col) or 0) > 0
        if donor_positive:
            ai_donor.add(fasta_id)
        if acceptor_positive:
            ai_acceptor.add(fasta_id)
        if donor_positive or acceptor_positive:
            ai_any.add(fasta_id)

ai_missing = fasta_set - ai_seen

og_seen = set()
og_extra = set()
og_ok = set()
og_status_by_query: dict[str, set[str]] = {}

with open(og_annotated_tsv, "r", encoding="utf-8", newline="") as handle:
    reader = csv.DictReader(handle, delimiter="\t")
    query_col = get_col(reader.fieldnames, "QueryID", "Query", "query", "fasta_id")
    if query_col == "QueryID":
        get_col(reader.fieldnames, "HitID")
        get_col(reader.fieldnames, "HitAssociatedCompounds")
    else:
        status_col = get_col(reader.fieldnames, "Inference_Status", "inference_status")

    for row in reader:
        query_id = (row.get(query_col) or "").strip()
        if not query_id:
            continue
        if query_id not in fasta_set:
            og_extra.add(query_id)
            continue
        og_seen.add(query_id)
        if query_col == "QueryID":
            status = "ok" if row["HitID"].strip() and row["HitAssociatedCompounds"].strip() else "no_annotation"
        else:
            status = (row.get(status_col) or "").strip()
        og_status_by_query.setdefault(query_id, set()).add(status)
        if status == "ok":
            og_ok.add(query_id)

og_missing = fasta_set - og_seen

if ai_missing or ai_extra or ai_duplicate or og_missing or og_extra:
    print("WARNING: sequence ID mismatch detected", file=sys.stderr)
    print(f"  ai_missing_from_summary={len(ai_missing)}", file=sys.stderr)
    print(f"  ai_extra_in_summary={len(ai_extra)}", file=sys.stderr)
    print(f"  ai_duplicate_summary_ids={len(ai_duplicate)}", file=sys.stderr)
    print(f"  og_missing_from_annotated={len(og_missing)}", file=sys.stderr)
    print(f"  og_extra_in_annotated={len(og_extra)}", file=sys.stderr)

og_non_ok_counts: dict[str, int] = {}
for query_id, statuses in og_status_by_query.items():
    if "ok" in statuses:
        continue
    key = ";".join(sorted(statuses)) or "blank"
    og_non_ok_counts[key] = og_non_ok_counts.get(key, 0) + 1

neither_ok_og_nor_ai = fasta_set - (og_ok | ai_any)

print("FuncPred prediction coverage")
print(f"  fasta: {fasta_path}")
print(f"  FuncPred-AI sequence summary: {ai_summary_tsv}")
print(f"  FuncPred-OG annotated TSV: {og_annotated_tsv}")
print("")
print(f"FuncPred-AI any donor or acceptor prediction: {pct(len(ai_any), total)}% ({len(ai_any)}/{total})")
print(f"FuncPred-AI acceptor class assignments: {len(ai_acceptor)} sequences ({pct(len(ai_acceptor), total)}%)")
print(f"FuncPred-AI donor type predictions: {len(ai_donor)} sequences ({pct(len(ai_donor), total)}%)")
print(f"FuncPred-AI both donor and acceptor annotations: {len(ai_donor & ai_acceptor)} sequences ({pct(len(ai_donor & ai_acceptor), total)}%)")
print(f"FuncPred-OG ok predictions: {len(og_ok)} sequences ({pct(len(og_ok), total)}%)")
print(f"No AI prediction: {total - len(ai_any)} sequences ({pct(total - len(ai_any), total)}%)")
print(f"No ok FuncPred-OG or FuncPred-AI prediction: {len(neither_ok_og_nor_ai)} sequences ({pct(len(neither_ok_og_nor_ai), total)}%)")

if og_non_ok_counts:
    print("")
    print("FuncPred-OG non-ok query statuses")
    for status, count in sorted(og_non_ok_counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {status}: {count}")

wide_fields = {
    "total_uncharacterized": total,
    "ai_any_count": len(ai_any),
    "ai_any_pct": pct(len(ai_any), total),
    "ai_acceptor_count": len(ai_acceptor),
    "ai_acceptor_pct": pct(len(ai_acceptor), total),
    "ai_donor_count": len(ai_donor),
    "ai_donor_pct": pct(len(ai_donor), total),
    "ai_both_count": len(ai_donor & ai_acceptor),
    "ai_both_pct": pct(len(ai_donor & ai_acceptor), total),
    "ai_none_count": total - len(ai_any),
    "ai_none_pct": pct(total - len(ai_any), total),
    "og_ok_count": len(og_ok),
    "og_ok_pct": pct(len(og_ok), total),
    "neither_og_ok_nor_ai_count": len(neither_ok_og_nor_ai),
    "neither_og_ok_nor_ai_pct": pct(len(neither_ok_og_nor_ai), total),
}

print("")
print("Wide summary TSV")
print("\t".join(wide_fields))
print("\t".join(str(value) for value in wide_fields.values()))

print("")
print(
    "Thresholded AI summary: "
    f"{pct(len(ai_any), total)}% ({len(ai_any)}/{total}); "
    f"acceptor {len(ai_acceptor)} ({pct(len(ai_acceptor), total)}%); "
    f"donor {len(ai_donor)} ({pct(len(ai_donor), total)}%); "
    f"both {len(ai_donor & ai_acceptor)} ({pct(len(ai_donor & ai_acceptor), total)}%)"
)
PY
