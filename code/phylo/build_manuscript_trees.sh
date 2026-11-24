#!/usr/bin/env bash
# Infer either manuscript tree with the MAFFT/IQ-TREE settings in build_tree.sh.
# Run the database and assayed variants in separate jobs if resources permit.
set -euo pipefail
cd "$(dirname "$0")/../.."

variant="${1:?Usage: build_manuscript_trees.sh database-or-assayed [threads] [output-directory] [existing-alignment]}"
threads="${2:-40}"
case "$variant" in
    database|assayed) ;;
    *) echo "Unknown tree variant: $variant" >&2; exit 2 ;;
esac

# Prefer the study binaries where installed, otherwise resolve tools on PATH.
mafft=/programs/mafft/bin/mafft
iqtree=/programs/iqtree-3.0.1-Linux/bin/iqtree3_intel
[[ -x "$mafft" ]] || mafft=mafft
[[ -x "$iqtree" ]] || iqtree=iqtree3
mafft="${MAFFT_BIN:-$mafft}"
iqtree="${IQTREE_BIN:-$iqtree}"
out="${3:-results/phylogeny/manuscript_trees/$variant}"
inputs=(data/database/BAHDv8.pfam.fa)
if [[ "$variant" == assayed ]]; then
    inputs+=(data/phylo/BAHDv8_XYchar/assay_sequences.fa
             data/viz/manuscript/figure3/validation_sequences.fa)
fi

mkdir -p "$out"
sha256sum "${inputs[@]}" > "$out/inputs.sha256"
awk '/^>/{if (seen[$1]++) {print "Duplicate FASTA identifier: " $1 > "/dev/stderr"; exit 1}} {print}' \
    "${inputs[@]}" > "$out/BAHD.fa"
alignment="$out/BAHD.msa.fa"
if [[ -n "${4:-}" ]]; then
    if [[ ! "$4" -ef "$alignment" ]]; then
        cp "$4" "$alignment"
    fi
else
    "$mafft" --auto --thread "$threads" "$out/BAHD.fa" > "$alignment" 2> "$out/mafft.log"
fi
"$iqtree" -T "$threads" -B 1000 -seed 0 -s "$alignment" -pre "$out/BAHD"
