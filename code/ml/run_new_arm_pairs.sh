#!/usr/bin/env bash
# Paired group-bootstrap contrasts for the arms that landed after the frozen
# seven-config set: the two development-array classifiers, the Euclidean kNN
# baseline and the seeded random-forest and MLP panel arms.
#
# Every contrast is A minus B on direct out-of-fold scores, which is the score
# field the charter's 2026-08-08 amendment assigns to rank-based metrics.
# --skip-hierarchy is therefore mandatory here: hierarchical PRF stays on the
# calibrated, hierarchy-consistent branch.
#
# The seeded arms are represented by their deployment seed (0). The charter
# makes the ten-seed aggregate the selection unit for those, so a single-seed
# paired interval is a diagnostic and cannot promote an architecture on its own.
#
# Usage (activate fz first):
#   code/utils/run_detached.sh new_arm_pairs bash code/ml/run_new_arm_pairs.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

HEADLINE=data/ml/results/3c69acd2cc96          # ESMC-600M logistic, L35, C=0.1
MMSEQS_A=data/ml/eval/transfer_baseline_predictions_acceptor_regime2_union_0.7.npz
MMSEQS_D=data/ml/eval/transfer_baseline_predictions_donor_regime2_union_0.7.npz
OUT=data/ml/eval
JOBS="${FZ_BOOTSTRAP_JOBS:-16}"
NBOOT="${FZ_N_BOOT:-2000}"

# label -> result hash
declare -A ARMS=(
  [svm]=fda635f129f7
  [knn_euclidean]=a0e527ebf7a3
  [random_forest_seed0]=c08543f16bf4
  [mlp_d1_w256_relu_seed0]=198aa468241c
)

for label in "${!ARMS[@]}"; do
    hash="${ARMS[$label]}"
    for task in acceptor donor; do
        # vs the frozen headline arm
        python code/ml/paired_bootstrap.py \
          --run-dir "data/ml/results/${hash}" \
          --baseline "${HEADLINE}/predictions_${task}.npz" \
          --baseline-score-field y_score \
          --task "$task" \
          --n-boot "$NBOOT" \
          --bootstrap-jobs "$JOBS" \
          --skip-hierarchy \
          --out "${OUT}/paired_raw_${label}_minus_esmc600m_${task}.json"

        # vs sequence-similarity transfer
        baseline=$([ "$task" = acceptor ] && echo "$MMSEQS_A" || echo "$MMSEQS_D")
        python code/ml/paired_bootstrap.py \
          --run-dir "data/ml/results/${hash}" \
          --baseline "$baseline" \
          --baseline-score-field y_score \
          --task "$task" \
          --n-boot "$NBOOT" \
          --bootstrap-jobs "$JOBS" \
          --skip-hierarchy \
          --out "${OUT}/paired_raw_${label}_vs_mmseqs_${task}.json"
    done
    echo "DONE $label"
done
echo "all contrasts complete"
