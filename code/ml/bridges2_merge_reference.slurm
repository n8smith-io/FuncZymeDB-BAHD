#!/usr/bin/env bash
# Merge a completed H100 embedding array. Submitted with afterok dependency.

#SBATCH --partition=RM-shared
#SBATCH --account=bio250095p
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The 6B cache is ~7.3 GB; 32 RM-shared cores provide 64 GB under PSC's
# 2000 MB/core limit, leaving headroom for validation and atomic rewriting.
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=data/ml/results/slurm/%x-%j.out
#SBATCH --error=data/ml/results/slurm/%x-%j.err

set -euo pipefail

repo="${FZ_REPO:-${PROJECT:?PROJECT is not set}/FuncZymeDB}"
env_prefix="${FZ_ESMC_ENV:-${PROJECT}/conda_envs/fz-esmc-gpu}"
cd "$repo"

module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$env_prefix"

model="${FZ_EMBED_MODEL:?FZ_EMBED_MODEL is required}"
layer="${FZ_EMBED_LAYER:?FZ_EMBED_LAYER is required}"
num_shards="${FZ_EMBED_SHARDS:?FZ_EMBED_SHARDS is required}"
shard_dir="data/ml/embeddings/reference_shards"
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
        out="data/ml/embeddings/esmc_600m_layer${layer}_reference.npz"
        ;;
    esmc_6b)
        (( 10#$layer <= 79 )) || { echo "ERROR: esmc_6b layer must be 0-79." >&2; exit 2; }
        layer_label="$layer"
        expected_layers=1
        expected_dim=2560
        out="data/ml/embeddings/esmc_6b_layer${layer}_reference.npz"
        ;;
    *)
        echo "ERROR: unsupported FZ_EMBED_MODEL=$model" >&2
        exit 2
        ;;
esac

inputs=()
for ((i=0; i<num_shards; i++)); do
    path="${shard_dir}/${model}_layer${layer_label}.shard-${i}-of-${num_shards}.npz"
    [[ -s "$path" ]] || { echo "ERROR: missing $path" >&2; exit 3; }
    inputs+=("$path")
done

python code/ml/merge_embedding_shards.py \
  --fasta data/orthology/unchar_BAHD.fa \
  --inputs "${inputs[@]}" \
  --out "$out" \
  --expected-model "$model" \
  --expected-layers "$expected_layers" \
  --expected-dim "$expected_dim"
