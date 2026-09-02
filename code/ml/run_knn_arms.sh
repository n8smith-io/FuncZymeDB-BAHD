#!/usr/bin/env bash
# The kNN arms of the classifier comparison, plus the depth surfaces that
# position them against the ESMC report.
#
# Four harness runs and two surfaces, in that order, sequentially. Sequential is
# deliberate: the ESMC-6B logistic layer sweep is usually running alongside this
# on the same host, and every job here is cheap enough that the wall-clock cost
# of serialising is small next to the cost of starving that sweep.
#
# WHAT IS BEING REGENERATED. The kNN depth profiles are not new -- pre-charter
# copies sit in archive/results_pre_charter_regeneration_2026-08-07/ml_eval/.
# They were superseded when the charter fixed the node set and the fold
# construction, so they cannot be compared against current arms and are
# regenerated here rather than read. The layer grid and k values match the
# archived runs (every layer, k in {5, 25, 100}) so the shape is comparable,
# with k=10 added because the dense screen in data/ml/eval/knn_grid_*.tsv puts
# the acceptor optimum at k=10-15 and the old grid steps straight over it.
#
# --knn-metric cosine, not the script's Euclidean default: the declared arm is
# cosine and the screen puts cosine ahead at every level on a selection-free
# average. The metric is recorded in each output JSON.
#
# Usage (never bare -- these outlive the session):
#   code/utils/run_detached.sh knn_arms bash code/ml/run_knn_arms.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

# The fz env explicitly, not whatever `python` resolves to. Every existing
# result in data/ml/results was produced under fz's scikit-learn 1.6.1; the base
# env carries 1.8.0, and an arm that silently changed library version would not
# be matched to the ones it is compared against.
FZ=/workdir/nss97/miniconda3/envs/fz/bin/python
JOBS="${FZ_KNN_JOBS:-8}"

for cfg in knn_esmc6b_loogo \
           knn_k100_esmc6b_loogo \
           knn_esmc600m_loogo_max \
           knn_esmc6b_loogo_max; do
    echo "=== $cfg ==="
    $FZ code/ml/run.py evaluate \
        --config "code/ml/configs/${cfg}.yaml" \
        --n_jobs "$JOBS" --bootstrap-jobs "$JOBS"
done

echo "=== knn depth surface, ESMC-600M ==="
$FZ code/ml/sensitivity_map.py \
    --family knn --knn-metric cosine \
    --cache data/ml/embeddings/esmc_600m_all_layers.npz \
    --layers "$(seq -s, 0 35)" --values 5,10,25,100 \
    --n-jobs "$JOBS" --out data/ml/eval/knnprofile_600m_coarse

echo "=== knn depth surface, ESMC-6B ==="
$FZ code/ml/sensitivity_map.py \
    --family knn --knn-metric cosine \
    --cache data/ml/embeddings/esmc_6b_all_layers.npz \
    --layers "$(seq -s, 0 79)" --values 5,10,25,100 \
    --n-jobs "$JOBS" --out data/ml/eval/knnprofile_6b_coarse

echo "=== all knn arms complete ==="
