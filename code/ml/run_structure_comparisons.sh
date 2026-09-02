#!/usr/bin/env bash
# Run the three predeclared structure-available ESM3 comparisons after the E
# and FL caches land.
#
# Launch detached from an activated fz environment:
# code/utils/run_detached.sh structure_comparisons \
# bash code/ml/run_structure_comparisons.sh

set -euo pipefail

cd "$(dirname "$0")/../.."

embedding_cache="data/ml/embeddings/esm3_structure_conditioned.npz"
function_cache="data/ml/embeddings/esm3_function_logits_structure.npz"
if [[ ! -s "$embedding_cache" || ! -s "$function_cache" ]]; then
    echo "ERROR: matched ESM3 E and FL caches are not complete." >&2
    echo "       Partial caches do not count." >&2
    exit 1
fi

# Rocky's system libstdc++ is older than scipy's pinned build. An activated
# conda environment normally resolves its own library first; make that property
# explicit for detached runs as well.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mapfile -t active_configs < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import ACTIVE_STRUCTURE_CONFIGS, REPO_ROOT
for path in ACTIVE_STRUCTURE_CONFIGS.values():
    print(path.relative_to(REPO_ROOT))
PY
)
if [[ "${#active_configs[@]}" -ne 3 ]]; then
    echo "ERROR: active structure registry must contain E, FL, and E-FL." >&2
    exit 2
fi

for config in "${active_configs[@]}"; do
    run_hash="$(python - "$config" <<'PY'
import sys
sys.path.insert(0, "code/ml")
from provenance import config_hash
from run import load_config
print(config_hash(load_config(sys.argv[1])))
PY
)"
    run_dir="data/ml/results/$run_hash"
    complete=1
    for artifact in summary.json metrics_donor.json metrics_acceptor.json \
      predictions_donor.npz predictions_acceptor.npz groups.tsv; do
        [[ -s "$run_dir/$artifact" ]] || complete=0
    done
    if [[ "$complete" == 1 ]]; then
        echo "=== SKIP complete $config -> $run_dir"
        continue
    fi
    echo "=== START $(date '+%F %T') $config"
    python code/ml/run.py evaluate --config "$config"
    echo "=== DONE  $(date '+%F %T') $config"
done
