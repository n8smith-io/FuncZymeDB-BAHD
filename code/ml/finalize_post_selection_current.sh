#!/usr/bin/env bash
# Rebuild current-snapshot post-selection reports after all model runs finish.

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

# Fails nonzero unless all 90 registered current hashes are complete.
python code/ml/run_seeded_baselines.py --index-only \
  --configs "${seeded_configs[@]}" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --output data/ml/eval/seeded_panel.json

python code/ml/structure_postprocess.py \
  --n-boot 2000 --bootstrap-jobs "${POST_SELECTION_BOOTSTRAP_JOBS:-40}"
python code/ml/structure_stratified_report.py

for spec in \
  "acceptor class" \
  "acceptor superclass" \
  "acceptor pathway" \
  "donor donor"; do
  read -r task level <<< "$spec"
  python code/ml/summary_figure_stats.py \
    --task "$task" --level "$level" --n-boot 2000 \
    --n-jobs "${POST_SELECTION_BOOTSTRAP_JOBS:-40}"
  python code/viz/plot_endpoint_summary.py \
    --points "data/ml/eval/summary_figure_points_${level}.tsv" \
    --stats "data/ml/eval/summary_figure_stats_${level}.json" \
    --output "results/figures/ml/03_results_funcpred_ai_homology_guarded/endpoint_summary_${level}.pdf"
done

python code/ml/cross_method_error_analysis.py --n-boot 2000 --seed 0
python code/ml/post_selection_grounding_audit.py

echo "current post-selection reports and grounding audit complete"
