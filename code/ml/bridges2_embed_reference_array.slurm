#!/usr/bin/env bash
# One independent H100 shard of a reference-proteome ESMC embedding cache.
# Submit through bridges2_submit_embedding_bundle.sh.

#SBATCH --partition=GPU-shared
#SBATCH --account=bio250095p
#SBATCH --gpus=h100-80:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --output=data/ml/results/slurm/%x-%A_%a.out
#SBATCH --error=data/ml/results/slurm/%x-%A_%a.err

set -euo pipefail

repo="${FZ_REPO:-${PROJECT:?PROJECT is not set}/FuncZymeDB}"
env_prefix="${FZ_ESMC_ENV:-${PROJECT}/conda_envs/fz-esmc-gpu}"
export HF_HOME="${FZ_HF_HOME:-${PROJECT}/.cache/huggingface}"
cd "$repo"

module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$env_prefix"

model="${FZ_EMBED_MODEL:?FZ_EMBED_MODEL is required}"
layer="${FZ_EMBED_LAYER:?FZ_EMBED_LAYER is required}"
num_shards="${FZ_EMBED_SHARDS:?FZ_EMBED_SHARDS is required}"
shard_index="${SLURM_ARRAY_TASK_ID:?submit this as a Slurm array}"
fasta="data/orthology/unchar_BAHD.fa"
if [[ ! "$layer" =~ ^[0-9]+$ ]]; then
    echo "ERROR: FZ_EMBED_LAYER must be a non-negative integer." >&2
    exit 2
fi

case "$model" in
    esmc_600m)
        (( 10#$layer <= 35 )) || { echo "ERROR: esmc_600m layer must be 0-35." >&2; exit 2; }
        layer_label="$layer"
        expected_layers=1
        expected_dim=1152
        layer_args=(--layer "$layer")
        dtype_args=()
        ;;
    esmc_6b)
        (( 10#$layer <= 79 )) || { echo "ERROR: esmc_6b layer must be 0-79." >&2; exit 2; }
        layer_label="$layer"
        expected_layers=1
        expected_dim=2560
        layer_args=(--layer "$layer")
        dtype_args=(--dtype bfloat16)
        ;;
    *)
        echo "ERROR: unsupported FZ_EMBED_MODEL=$model" >&2
        exit 2
        ;;
esac

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

shard_dir="data/ml/embeddings/reference_shards"
stem="${model}_layer${layer_label}.shard-${shard_index}-of-${num_shards}"
out="${shard_dir}/${stem}.npz"
tmp="${out}.job-${SLURM_JOB_ID}.npz"
mkdir -p "$shard_dir" data/ml/results/slurm data/ml/results/.locks

exec 9>"data/ml/results/.locks/${stem}.lock"
if ! flock -n 9; then
    echo "ERROR: shard is already running: $stem" >&2
    exit 3
fi

validate_shard() {
    python - "$1" "$fasta" "$model" "$shard_index" "$num_shards" \
      "$expected_layers" "$expected_dim" <<'PY'
import sys
import numpy as np
sys.path.insert(0, "code/ml")
from data import load_fasta
from data import sha256_file
from embed_esmc import select_shard
from features import EmbeddingCache

path, fasta, model = sys.argv[1:4]
shard_index, num_shards, n_layers, dim = map(int, sys.argv[4:8])
expected = list(select_shard(load_fasta(fasta), shard_index, num_shards))
cache = EmbeddingCache.load(path)
assert cache.plm == model, (cache.plm, model)
assert list(cache.ids) == expected, "cache IDs/order differ from expected shard"
assert cache.array.shape == (len(expected), n_layers, dim), cache.array.shape
assert np.isfinite(cache.array).all(), "cache contains non-finite values"
assert cache.metadata.get("source_fasta_sha256") == sha256_file(fasta), (
    "source FASTA hash mismatch",
    cache.metadata.get("source_fasta_sha256"),
    sha256_file(fasta),
)
assert cache.metadata.get("embedding_script_sha256") == sha256_file(
    "code/ml/embed_esmc.py"
), "embedding code hash mismatch"
assert cache.metadata.get("model_revision") not in (None, "", "unresolved"), (
    "model snapshot revision was not recorded"
)
assert cache.metadata.get("shard_index") == shard_index
assert cache.metadata.get("num_shards") == num_shards
print(f"validated shard {shard_index}/{num_shards}: {len(expected)} IDs {cache.array.shape}")
PY
}

if [[ -s "$out" ]]; then
    validate_shard "$out"
    echo "SKIP complete: $out"
    exit 0
fi

echo "START $(date --iso-8601=seconds) host=$(hostname) model=$model shard=$shard_index/$num_shards"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python code/ml/embed_esmc.py \
  --fasta "$fasta" \
  --model "$model" \
  "${layer_args[@]}" \
  --device cuda \
  "${dtype_args[@]}" \
  --threads "${SLURM_CPUS_PER_TASK}" \
  --num-shards "$num_shards" \
  --shard-index "$shard_index" \
  --out "$tmp"

validate_shard "$tmp"
mv "$tmp" "$out"
validate_shard "$out"
echo "DONE  $(date --iso-8601=seconds) $out"
