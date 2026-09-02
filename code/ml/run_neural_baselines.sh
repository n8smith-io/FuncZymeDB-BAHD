#!/usr/bin/env bash
# Queue the matched 10-seed MLP baselines after structure caches are complete.
set -euo pipefail

cd "$(dirname "$0")/../.."

for cache in \
  data/ml/embeddings/esm3_structure_conditioned.npz \
  data/ml/embeddings/esm3_function_logits_structure.npz; do
  while [[ ! -s "$cache" ]]; do
    echo "$(date '+%F %T') waiting for $cache"
    sleep 60
  done
done

# Avoid oversubscribing a known predecessor when the queue was launched. PIDs
# are supplied by the launcher and may be omitted on an otherwise idle host.
for pid in ${WAIT_FOR_PIDS:-}; do
  while kill -0 "$pid" 2>/dev/null; do
    echo "$(date '+%F %T') waiting for predecessor PID $pid"
    sleep 60
  done
done

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# Run the deterministic linear-head LOUGO@70 candidates before the larger MLP
# seed matrix. Both feed the balanced selection record; partial seed results do
# not authorize selecting an architecture.
bash code/ml/run_structure_comparisons.sh

# Quantify the active E/FL/E-FL contrasts using the evaluation groups as the
# paired resampling unit.
python code/ml/structure_postprocess.py --n-boot 2000 \
  --bootstrap-jobs "${FZ_BOOTSTRAP_JOBS:-40}"
python code/ml/structure_stratified_report.py

mapfile -t active_mlp_configs < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import ACTIVE_MLP_CONFIGS, REPO_ROOT
for path in ACTIVE_MLP_CONFIGS.values():
    print(path.relative_to(REPO_ROOT))
PY
)
if [[ "${#active_mlp_configs[@]}" -ne 4 ]]; then
    echo "ERROR: active MLP registry must contain ESMC, E, FL, and E-FL." >&2
    exit 2
fi

python code/ml/run_seeded_baselines.py \
  --configs "${active_mlp_configs[@]}" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --bootstrap-jobs "${FZ_BOOTSTRAP_JOBS:-40}" \
  --output data/ml/eval/mlp_seed_sweep.json
