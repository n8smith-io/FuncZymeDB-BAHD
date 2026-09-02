#!/usr/bin/env bash
# Submit the selected ESMC reference embedding after LOUGO@70 selection,
# followed by CPU merge/validation. Safe to rerun only when provenance matches.

set -euo pipefail

cd "${FZ_REPO:-${PROJECT:?PROJECT is not set}/FuncZymeDB}"
mkdir -p data/ml/results/slurm data/ml/embeddings/reference_shards

selected_model="${FZ_SELECTED_ESMC_MODEL:-}"
selected_layer="${FZ_SELECTED_ESMC_LAYER:-}"
if [[ ! "$selected_layer" =~ ^[0-9]+$ ]]; then
  echo "ERROR: set FZ_SELECTED_ESMC_LAYER to the frozen selected transformer layer." >&2
  exit 2
fi
case "$selected_model" in
  esmc_600m)
    (( 10#$selected_layer <= 35 )) || { echo "ERROR: esmc_600m layer must be 0-35." >&2; exit 2; }
    shards="${FZ_EMBED_SHARDS:-4}"
    parallel="${FZ_EMBED_PARALLEL:-4}"
    walltime="${FZ_EMBED_TIME:-04:00:00}"
    job_label="600m"
    ;;
  esmc_6b)
    (( 10#$selected_layer <= 79 )) || { echo "ERROR: esmc_6b layer must be 0-79." >&2; exit 2; }
    shards="${FZ_EMBED_SHARDS:-8}"
    parallel="${FZ_EMBED_PARALLEL:-8}"
    walltime="${FZ_EMBED_TIME:-12:00:00}"
    job_label="6b"
    ;;
  *)
    echo "ERROR: set FZ_SELECTED_ESMC_MODEL to the selected esmc_600m or esmc_6b method." >&2
    echo "This post-selection helper does not generate ESM3 E/FL features." >&2
    exit 2
    ;;
esac
array_script="code/ml/bridges2_embed_reference_array.slurm"
merge_script="code/ml/bridges2_merge_reference.slurm"

embed_job="$(sbatch --parsable \
  --job-name="fz-${job_label}-ref" \
  --array="0-$((shards - 1))%${parallel}" \
  --time="$walltime" \
  --export="ALL,FZ_EMBED_MODEL=${selected_model},FZ_EMBED_LAYER=${selected_layer},FZ_EMBED_SHARDS=${shards}" \
  "$array_script")"
embed_job="${embed_job%%;*}"

merge_job="$(sbatch --parsable \
  --job-name="fz-${job_label}-merge" \
  --dependency="afterok:${embed_job}" \
  --export="ALL,FZ_EMBED_MODEL=${selected_model},FZ_EMBED_LAYER=${selected_layer},FZ_EMBED_SHARDS=${shards}" \
  "$merge_script")"
merge_job="${merge_job%%;*}"

printf '%s layer %s array: %s\n%s layer %s merge: %s\n' \
  "$selected_model" "$selected_layer" "$embed_job" \
  "$selected_model" "$selected_layer" "$merge_job"
printf 'monitor: squeue -j %s,%s\n' "$embed_job" "$merge_job"
