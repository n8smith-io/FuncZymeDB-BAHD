#!/usr/bin/env bash
# Resume the current stochastic baseline panel sequentially, then finalize it.
# Completed hash-keyed runs are skipped; incomplete units are safely rerun.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

mapfile -t seeded_configs < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import PSC_SEEDED_CONFIGS, REPO_ROOT
for path in PSC_SEEDED_CONFIGS:
    print(path.relative_to(REPO_ROOT))
PY
)

python code/ml/run_seeded_baselines.py \
  --configs "${seeded_configs[@]}" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --fit-jobs "${POST_SELECTION_FIT_JOBS:-8}" \
  --bootstrap-jobs "${POST_SELECTION_BOOTSTRAP_JOBS:-8}" \
  --output data/ml/eval/seeded_panel.json

bash code/ml/finalize_post_selection_current.sh
