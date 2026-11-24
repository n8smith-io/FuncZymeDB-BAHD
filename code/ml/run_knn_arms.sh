#!/usr/bin/env bash
# Evaluate the four kNN configurations and ESMC cosine-distance depth profiles.
# Run in the fz environment. FZ_KNN_JOBS sets the number of workers.

set -euo pipefail
cd "$(dirname "$0")/../.."

JOBS="${FZ_KNN_JOBS:-8}"

for cfg in knn_esmc6b_loogo \
           knn_k100_esmc6b_loogo \
           knn_esmc600m_loogo_max \
           knn_esmc6b_loogo_max; do
    echo "=== $cfg ==="
    python code/ml/run.py evaluate \
        --config "code/ml/configs/${cfg}.yaml" \
        --n_jobs "$JOBS" --bootstrap-jobs "$JOBS"
done

echo "=== knn depth surface, ESMC-600M ==="
python code/ml/sensitivity_map.py \
    --family knn --knn-metric cosine \
    --cache data/ml/embeddings/esmc_600m_all_layers.npz \
    --layers "$(seq -s, 0 35)" --values 5,10,25,100 \
    --n-jobs "$JOBS" --out data/ml/eval/knnprofile_600m_coarse

echo "=== knn depth surface, ESMC-6B ==="
python code/ml/sensitivity_map.py \
    --family knn --knn-metric cosine \
    --cache data/ml/embeddings/esmc_6b_all_layers.npz \
    --layers "$(seq -s, 0 79)" --values 5,10,25,100 \
    --n-jobs "$JOBS" --out data/ml/eval/knnprofile_6b_coarse

echo "=== all knn arms complete ==="
