#!/usr/bin/env bash
# Normalize a FASTA to one sequence line per record; write to standard output.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <input_fasta>" >&2
  exit 1
fi

input=$1

# Convert FASTA to single-line sequences while preserving all residues.
awk 'BEGIN {RS=">"; ORS=""} NR>1 {print ">" $1 "\n"; sub(/^[^\n]*\n/,""); gsub(/\n/ ,""); print $0 "\n"}' "$input"
