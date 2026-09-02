#!/usr/bin/env bash
# build_tree.sh -- build the BAHDv8 XYchar phylogeny, matching the v7 recipe.
#
# The v7 run was recovered from FuncZymeDB_BACKUP/phylogeny/BAHDv7_XYchar/,
# whose IQ-TREE .log records the exact command. Nothing in this repo recorded
# it, which is why this script exists: the tree stage was the one pipeline
# stage with no reproducible entry point.
#
# Launch DETACHED so it survives the terminal and the session that started it:
#
# setsid nohup bash code/phylo/build_tree.sh \
#   > data/phylo/BAHDv8_XYchar/build_tree.log 2>&1 < /dev/null &
#
# Then watch:
#   tail -f data/phylo/BAHDv8_XYchar/build_tree.log
#
# Expect ~1.5 h wall: the v7 tree over 338 taxa took 1h28m on 40 threads.

set -u  # not -e: the trap below reports the failing stage rather than dying mute

cd "$(dirname "$0")/../.." || exit 1
REPO_ROOT="$(pwd)"

OUT_DIR="${REPO_ROOT}/data/phylo/BAHDv8_XYchar"
PFAM_FA="${REPO_ROOT}/data/database/BAHDv8.pfam.fa"
ASSAY_FA="${OUT_DIR}/assay_sequences.fa"

TREE_FA="${OUT_DIR}/BAHDv8_XYchar.pfam.fa"
MSA="${OUT_DIR}/BAHDv8_XYchar.pfam.msa.fa"
PROV="${OUT_DIR}/BAHDv8_tree_provenance.json"

# Pinned to the binaries the v7 run used. MAFFT is the inferred half of the
# recipe -- see the caveat recorded in provenance below and in methods.md.
MAFFT="/programs/mafft/bin/mafft"
IQTREE="/programs/iqtree-3.0.1-Linux/bin/iqtree3_intel"
THREADS=40
BOOTSTRAP=1000

for tool in "$MAFFT" "$IQTREE"; do
  [ -x "$tool" ] || { echo "FATAL: missing or not executable: $tool"; exit 1; }
done
for f in "$PFAM_FA" "$ASSAY_FA"; do
  [ -r "$f" ] || { echo "FATAL: missing input: $f"; exit 1; }
done

echo "########## BAHDv8 tree build starting $(date '+%F %T') on $(hostname)"
echo "repo:   ${REPO_ROOT}"
echo "mafft:  $($MAFFT --version 2>&1 | head -1)"
echo "iqtree: $($IQTREE --version 2>&1 | head -1)"

# --- 1) Assemble the tree input -------------------------------------------
# v7 used the Pfam-passing set plus the curated assay sequences, which are not
# in the database FASTA. Concatenation order follows v7: database first.
echo "=== [$(date '+%F %T')] assembling tree input"
cat "$PFAM_FA" "$ASSAY_FA" > "$TREE_FA"

n_pfam=$(grep -c '^>' "$PFAM_FA")
n_assay=$(grep -c '^>' "$ASSAY_FA")
n_tree=$(grep -c '^>' "$TREE_FA")
echo "    pfam ${n_pfam} + assay ${n_assay} = ${n_tree} sequences"

# A duplicate identifier would silently become two tips for one protein, or
# make IQ-TREE abort late; catching it here costs nothing.
dupes=$(grep '^>' "$TREE_FA" | sed 's/^>//' | cut -d' ' -f1 | sort | uniq -d)
if [ -n "$dupes" ]; then
  echo "FATAL: duplicate sequence identifiers in the tree input:"
  echo "$dupes" | sed 's/^/    /'
  exit 1
fi

# --- 2) Align --------------------------------------------------------------
# NOTE: --auto is INFERRED, not recovered. MAFFT writes no log and the v7
# command was never recorded. Re-aligning the v7 input with --auto gives 1585
# columns (v7.522) or 1589 (v7.526) against v7's stored 1574 -- same strategy
# family (FFT-NS-i), so --auto is near-certainly right and the drift is a
# version artifact. Consequence: v8 alignments are reproducible from here on,
# but are not byte-identical to v7's.
echo "=== [$(date '+%F %T')] MAFFT --auto"
t0=$SECONDS
"$MAFFT" --auto --thread "$THREADS" "$TREE_FA" > "$MSA" 2> "${MSA}.mafft.log"
rc=$?
if [ $rc -ne 0 ]; then
  echo "FATAL: MAFFT failed (rc=${rc}); see ${MSA}.mafft.log"
  exit 1
fi
mafft_strategy=$(grep -A1 '^Strategy:' "${MSA}.mafft.log" | tail -1 | sed 's/^ *//')
n_cols=$(awk '/^>/{if(s)exit;next}{s=s $0}END{print length(s)}' "$MSA")
echo "    strategy: ${mafft_strategy}"
echo "    ${n_tree} sequences x ${n_cols} columns  ($(( (SECONDS - t0) / 60 )) min)"

# --- 3) Infer the tree -----------------------------------------------------
# Exactly the v7 command. ModelFinder runs by default and selects the
# substitution model by BIC (v7 chose Q.PLANT+R7); -B is UFBoot, which is what
# produces the .contree the iTOL annotation step consumes.
echo "=== [$(date '+%F %T')] IQ-TREE -T ${THREADS} -B ${BOOTSTRAP}"
t0=$SECONDS
"$IQTREE" -T "$THREADS" -B "$BOOTSTRAP" -s "$MSA"
rc=$?
mins=$(( (SECONDS - t0) / 60 ))
if [ $rc -ne 0 ]; then
  echo "FATAL: IQ-TREE failed (rc=${rc}, ${mins} min); see ${MSA}.log"
  exit 1
fi
echo "    done (${mins} min)"

model=$(grep 'Best-fit model according to BIC' "${MSA}.iqtree" | sed 's/.*: //')
echo "    best-fit model: ${model}"

# --- 4) Provenance ---------------------------------------------------------
# Written last so its presence means the whole build succeeded.
cat > "$PROV" <<JSON
{
  "built_utc": "$(date -u '+%Y-%m-%dT%H:%M:%SZ')",
  "host": "$(hostname)",
  "inputs": {
    "pfam_fasta": "data/database/BAHDv8.pfam.fa",
    "assay_fasta": "data/phylo/BAHDv8_XYchar/assay_sequences.fa",
    "n_pfam": ${n_pfam},
    "n_assay": ${n_assay},
    "n_taxa": ${n_tree}
  },
  "alignment": {
    "binary": "${MAFFT}",
    "version": "$($MAFFT --version 2>&1 | head -1)",
    "args": ["--auto", "--thread", "${THREADS}"],
    "strategy": "${mafft_strategy}",
    "n_columns": ${n_cols},
    "recovered_from_v7": false,
    "note": "MAFFT writes no log and the v7 command was never recorded. --auto is inferred from the project's make_MSA_by_OG.py and from strategy-family agreement (FFT-NS-i) when re-aligning the v7 input. Column counts do not match v7 exactly (1585/1589 vs 1574), a MAFFT version artifact. Alignments are reproducible from this point forward but are not byte-identical to v7."
  },
  "tree": {
    "binary": "${IQTREE}",
    "version": "$($IQTREE --version 2>&1 | head -1)",
    "args": ["-T", "${THREADS}", "-B", "${BOOTSTRAP}"],
    "best_fit_model_bic": "${model}",
    "recovered_from_v7": true,
    "v7_command": "/programs/iqtree-3.0.1-Linux/bin/iqtree3_intel -T 40 -B 1000 -s phylogeny/BAHDv7_XYchar/BAHDv7_XYchar.pfam.msa.fa",
    "v7_source": "FuncZymeDB_BACKUP/phylogeny/BAHDv7_XYchar/BAHDv7_XYchar.pfam.msa.fa.log",
    "v7_model_bic": "Q.PLANT+R7",
    "v7_n_taxa": 338
  },
  "outputs": {
    "tree_input": "data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.pfam.fa",
    "msa": "data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.pfam.msa.fa",
    "consensus_tree": "data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.pfam.msa.fa.contree",
    "ml_tree": "data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.pfam.msa.fa.treefile",
    "iqtree_report": "data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.pfam.msa.fa.iqtree"
  }
}
JSON

echo "=== provenance: ${PROV}"
echo "########## BAHDv8 tree build finished $(date '+%F %T')"
