#!/usr/bin/env bash
# Refresh the current-snapshot deterministic post-selection artifacts only.
#
# This does not select a model or reopen the frozen candidate panel. It brings
# the active deterministic comparison arms onto the current database snapshot,
# materializes conventional-Platt sidecars for every active LR arm, and builds
# a versioned corrected deployment bundle for the already selected global L33
# configuration.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

hash_for() {
  python - "$1" <<'PY'
import sys
sys.path.insert(0, "code/ml")
from provenance import config_hash
from run import load_config
print(config_hash(load_config(sys.argv[1])))
PY
}

complete_run() {
  local run_dir="$1"
  local artifact
  for artifact in \
    manifest.json summary.json metrics_donor.json metrics_acceptor.json \
    predictions_donor.npz predictions_acceptor.npz folds.json groups.tsv; do
    [[ -s "${run_dir}/${artifact}" ]] || return 1
  done
}

evaluate_if_needed() {
  local config="$1"
  local run_hash
  run_hash="$(hash_for "$config")"
  if complete_run "data/ml/results/${run_hash}"; then
    echo "SKIP complete ${config} -> ${run_hash}"
    return
  fi
  echo "START ${config} -> ${run_hash}"
  python code/ml/run.py evaluate \
    --config "$config" \
    --bootstrap-jobs "${POST_SELECTION_BOOTSTRAP_JOBS:-40}"
  complete_run "data/ml/results/${run_hash}"
  echo "DONE ${config} -> ${run_hash}"
}

correct_platt() {
  local source_run="$1"
  local source_hash
  source_hash="$(basename "$source_run")"
  echo "CALIBRATE ${source_hash}"
  python code/ml/platt_calibration_correction.py \
    --source-run "$source_run" \
    --output-dir "data/ml/eval/platt_calibration_correction/${source_hash}" \
    --n-boot 2000 --seed 0
}

structure_configs=(
  code/ml/configs/structure/esm3_structure_conditioned_loogo.yaml
  code/ml/configs/structure/esm3_function_logits_loogo.yaml
  code/ml/configs/structure/esm3_e_fl_loogo.yaml
)
for config in "${structure_configs[@]}"; do
  evaluate_if_needed "$config"
done

lr_configs=(
  code/ml/configs/logistic_esmc600m_loogo_max.yaml
  code/ml/configs/logistic_esmc600m_loogo_final.yaml
  code/ml/configs/logistic_esmc6b_loogo_final.yaml
  "${structure_configs[@]}"
)
for config in "${lr_configs[@]}"; do
  run_hash="$(hash_for "$config")"
  correct_platt "data/ml/results/${run_hash}"
done

global_hash="$(hash_for code/ml/configs/global_configuration_lr_loogo.yaml)"
correct_platt "data/ml/eval/bounded_global_lr/${global_hash}"

deployment_dir="data/ml/deployments/${global_hash}_corrected_platt_42b4df69afe1"
if [[ -s "${deployment_dir}/deployment_manifest.json" ]]; then
  echo "SKIP complete deployment ${deployment_dir}"
else
  python code/ml/deploy_logistic.py \
    --run-dir "data/ml/eval/bounded_global_lr/${global_hash}" \
    --calibration-run-dir data/ml/results/42b4df69afe1 \
    --calibrator-dir data/ml/eval/platt_calibration_correction/42b4df69afe1 \
    --out-dir "$deployment_dir" \
    --reference-cache data/ml/embeddings/esmc_600m_layer33_reference.npz \
    --device numpy --dtype float32 --n-jobs 32 --allow-dirty
fi

echo "current deterministic post-selection refresh complete"
