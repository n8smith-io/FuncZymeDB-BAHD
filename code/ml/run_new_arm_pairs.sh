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

# Resolve candidates and comparators on the current pinned database snapshot.
# With no arguments the script refreshes every arm. Pass "svm" for the SVM alone.
OUT=data/ml/eval
JOBS="${FZ_BOOTSTRAP_JOBS:-16}"
NBOOT="${FZ_N_BOOT:-2000}"
declare -A ARMS
while read -r label run; do
    ARMS[$label]=$run
done < <(PYTHONPATH=code/ml python - <<'PYREGISTRY'
from cross_method_error_analysis import METHODS, REPO_ROOT
from summary_figure_stats import TRANSFER
arms = {"headline": "lr_600m", "svm": "svm_600m", "knn_euclidean": "knn_euclidean",
        "random_forest_seed0": "rf_600m_seed0", "mlp_d1_w256_relu_seed0": "mlp_600m_seed0"}
by_key = {method.key: method for method in METHODS}
for label, key in arms.items():
    print(label, by_key[key].path("acceptor").parent.relative_to(REPO_ROOT))
for task, sources in TRANSFER.items():
    print(f"mmseqs_{task}", sources["mmseqs"].relative_to(REPO_ROOT))
PYREGISTRY
)
labels=("$@")
if (( ${#labels[@]} == 0 )); then
    labels=(svm knn_euclidean random_forest_seed0 mlp_d1_w256_relu_seed0)
fi
for label in "${labels[@]}"; do
    run_dir="${ARMS[$label]}"
    for task in acceptor donor; do
        # vs the frozen headline arm
        python code/ml/paired_bootstrap.py \
          --run-dir "${run_dir}" \
          --baseline "${ARMS[headline]}/predictions_${task}.npz" \
          --baseline-score-field y_score \
          --task "$task" \
          --n-boot "$NBOOT" \
          --bootstrap-jobs "$JOBS" \
          --skip-hierarchy \
          --out "${OUT}/paired_raw_${label}_minus_esmc600m_${task}.json"

        # vs sequence-similarity transfer
        baseline="${ARMS[mmseqs_$task]}"
        python code/ml/paired_bootstrap.py \
          --run-dir "${run_dir}" \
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
