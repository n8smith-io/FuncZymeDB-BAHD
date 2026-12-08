#!/usr/bin/env bash
# Split a FASTA into smaller files for independent structure-processing jobs.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
code/structure/split_fasta_sequences.sh \
  --input data/structure/missing_structures/BAHDv6.pfam.no_struct.fasta \
  --output_dir data/structure/missing_structures/chunks \
  --non_standard_output_dir data/structure/missing_structures/non_standard_chunks \
  --standardized_output_dir data/structure/missing_structures/standardized_chunks \
  --list_file data/structure/missing_structures/chunks_list.txt \
  --non_standard_list_file data/structure/missing_structures/non_standard_chunks_list.txt \
  --standardized_list_file data/structure/missing_structures/standardized_chunks_list.txt

Usage for missing_structures_2:
code/structure/split_fasta_sequences.sh \
  --input data/structure/missing_structures_2/BAHDv8.pfam.no_struct.fa \
  --output_dir data/structure/missing_structures_2/chunks \
  --non_standard_output_dir data/structure/missing_structures_2/non_standard_chunks \
  --standardized_output_dir data/structure/missing_structures_2/standardized_chunks \
  --list_file data/structure/missing_structures_2/chunks_list.txt \
  --non_standard_list_file data/structure/missing_structures_2/non_standard_chunks_list.txt \
  --standardized_list_file data/structure/missing_structures_2/standardized_chunks_list.txt \
  --chunks_index_start 38

Split a multi-sequence FASTA file into numbered single-sequence FASTA files,
separating standard and non-standard amino acid content. Non-standard sequences
produce two outputs: the original residues and a version with non-standard
characters replaced by 'A'.

Required arguments:
  --input                     Path to the source FASTA file.
  --output_dir                Directory for standard amino-acid sequences.
  --non_standard_output_dir   Directory for sequences containing non-standard residues.
  --standardized_output_dir   Directory for non-standard sequences sanitized to the nearest
                              standard form (non-standard residues -> 'A').
  --list_file                 File with comma-separated names of standard FASTA files.
  --non_standard_list_file    File with comma-separated names of non-standard FASTA files
                              (with the non_standard_ prefix).
  --standardized_list_file    File with comma-separated names for sanitized FASTA files
                              where numbering matches the non-standard set but without the prefix.
USAGE
}

input_fasta=""
standard_dir=""
non_standard_dir=""
standardized_dir=""
list_file=""
non_standard_list_file=""
standardized_list_file=""
chunks_index_start="1"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input)
            [[ $# -ge 2 ]] || { echo "Missing value for --input" >&2; usage; exit 1; }
            input_fasta=$2
            shift 2
            ;;
        --output_dir)
            [[ $# -ge 2 ]] || { echo "Missing value for --output_dir" >&2; usage; exit 1; }
            standard_dir=$2
            shift 2
            ;;
        --non_standard_output_dir)
            [[ $# -ge 2 ]] || { echo "Missing value for --non_standard_output_dir" >&2; usage; exit 1; }
            non_standard_dir=$2
            shift 2
            ;;
        --standardized_output_dir)
            [[ $# -ge 2 ]] || { echo "Missing value for --standardized_output_dir" >&2; usage; exit 1; }
            standardized_dir=$2
            shift 2
            ;;
        --list_file)
            [[ $# -ge 2 ]] || { echo "Missing value for --list_file" >&2; usage; exit 1; }
            list_file=$2
            shift 2
            ;;
        --non_standard_list_file)
            [[ $# -ge 2 ]] || { echo "Missing value for --non_standard_list_file" >&2; usage; exit 1; }
            non_standard_list_file=$2
            shift 2
            ;;
        --standardized_list_file)
            [[ $# -ge 2 ]] || { echo "Missing value for --standardized_list_file" >&2; usage; exit 1; }
            standardized_list_file=$2
            shift 2
            ;;
        --chunks_index_start)
            [[ $# -ge 2 ]] || { echo "Missing value for --chunks_index_start" >&2; usage; exit 1; }
            chunks_index_start=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ -z "$input_fasta" || -z "$standard_dir" || -z "$non_standard_dir" || -z "$standardized_dir" || -z "$list_file" || -z "$non_standard_list_file" || -z "$standardized_list_file" ]]; then
    echo "All arguments are required." >&2
    usage
    exit 1
fi

[[ -f "$input_fasta" ]] || { echo "Input FASTA not found: $input_fasta" >&2; exit 1; }

if ! [[ "$chunks_index_start" =~ ^[0-9]+$ ]] || [[ "$chunks_index_start" -lt 1 ]]; then
    echo "--chunks_index_start must be an integer >= 1 (got: $chunks_index_start)" >&2
    exit 1
fi

mkdir -p "$standard_dir" "$non_standard_dir" "$standardized_dir"
mkdir -p "$(dirname "$list_file")" "$(dirname "$non_standard_list_file")" "$(dirname "$standardized_list_file")"

if [[ "$chunks_index_start" -eq 1 ]]; then
    find "$standard_dir" -maxdepth 1 -type f -regex '.*/[0-9]+\\.fa' -delete
    find "$non_standard_dir" -maxdepth 1 -type f -regex '.*/non_standard_[0-9]+\\.fa' -delete
    find "$standardized_dir" -maxdepth 1 -type f -regex '.*/[0-9]+\\.fa' -delete
fi

python - <<'PY' "$input_fasta" "$standard_dir" "$non_standard_dir" "$standardized_dir" "$list_file" "$non_standard_list_file" "$standardized_list_file" "$chunks_index_start"
import sys
from pathlib import Path

ALLOWED = set("ACDEFGHIKLMNPQRSTVWY")

(
    input_fasta,
    standard_dir,
    non_standard_dir,
    standardized_dir,
    list_file,
    non_standard_list_file,
    standardized_list_file,
    chunks_index_start,
) = sys.argv[1:9]

standard_dir = Path(standard_dir)
non_standard_dir = Path(non_standard_dir)
standardized_dir = Path(standardized_dir)
chunks_index_start = int(chunks_index_start)


def _read_list_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [item for item in text.split(",") if item]


def parse_fasta(path: Path):
    header = None
    seq_lines = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_lines)
                header = line[1:].strip()
                seq_lines = []
            else:
                seq_lines.append(line.strip())
        if header is not None:
            yield header, "".join(seq_lines)


def wrap_fasta(seq: str, width: int = 60) -> str:
    if not seq:
        return ""
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def sanitize_sequence(seq: str) -> str:
    return "".join((c if c.upper() in ALLOWED else "A") for c in seq)


standard_records = []
nonstandard_records = []

for header, sequence in parse_fasta(Path(input_fasta)):
    clean_seq = sequence.replace(" ", "")
    if clean_seq and all(char.upper() in ALLOWED for char in clean_seq):
        standard_records.append((header, sequence))
    else:
        nonstandard_records.append((header, sequence))

index = chunks_index_start
standard_names = []
for header, sequence in standard_records:
    file_path = standard_dir / f"{index}.fa"
    if file_path.exists():
        raise SystemExit(f"Refusing to overwrite existing file: {file_path}")
    with file_path.open("w", encoding="utf-8") as handle:
        handle.write(f">{header}\n")
        wrapped = wrap_fasta(sequence)
        if wrapped:
            handle.write(wrapped + "\n")
    standard_names.append(file_path.name)
    index += 1

nonstandard_names = []
standardized_names = []
for header, sequence in nonstandard_records:
    fname = f"{index}.fa"
    # Non-standard original
    nonstandard_path = non_standard_dir / f"non_standard_{index}.fa"
    if nonstandard_path.exists():
        raise SystemExit(f"Refusing to overwrite existing file: {nonstandard_path}")
    with nonstandard_path.open("w", encoding="utf-8") as handle:
        handle.write(f">{header}\n")
        wrapped = wrap_fasta(sequence)
        if wrapped:
            handle.write(wrapped + "\n")
    nonstandard_names.append(nonstandard_path.name)

    # Sanitized version
    sanitized_sequence = sanitize_sequence(sequence)
    sanitized_path = standardized_dir / fname
    if sanitized_path.exists():
        raise SystemExit(f"Refusing to overwrite existing file: {sanitized_path}")
    with sanitized_path.open("w", encoding="utf-8") as handle:
        handle.write(f">{header}\n")
        wrapped = wrap_fasta(sanitized_sequence)
        if wrapped:
            handle.write(wrapped + "\n")
    standardized_names.append(sanitized_path.name)

    index += 1

existing_standard = _read_list_file(Path(list_file))
existing_nonstandard = _read_list_file(Path(non_standard_list_file))
existing_standardized = _read_list_file(Path(standardized_list_file))

Path(list_file).write_text(",".join(existing_standard + standard_names), encoding="utf-8")
Path(non_standard_list_file).write_text(",".join(existing_nonstandard + nonstandard_names), encoding="utf-8")
Path(standardized_list_file).write_text(",".join(existing_standardized + standardized_names), encoding="utf-8")

print(f"Standard sequences written: {len(standard_names)}")
print(f"Non-standard sequences written: {len(nonstandard_names)}")
print(f"Sanitized sequences written: {len(standardized_names)}")
PY

echo "Standard sequences written to directory: $standard_dir"
echo "Non-standard sequences written to directory: $non_standard_dir"
echo "Sanitized sequences written to directory: $standardized_dir"
echo "Standard file list written to $list_file"
echo "Non-standard file list written to $non_standard_list_file"
echo "Sanitized file list written to $standardized_list_file"
