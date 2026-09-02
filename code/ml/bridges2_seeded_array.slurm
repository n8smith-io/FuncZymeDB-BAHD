#!/usr/bin/env bash
# Stochastic LOUGO@70 seed array for PSC Bridges-2.
#
# Covers structure_matrix.PSC_SEEDED_CONFIGS: the random-forest arm and the
# eight-cell MLP architecture panel. Both are seed_aggregate methods, so the
# unit of work is a (config, seed) pair, not a config -- 9 configs x 10 seeds =
# 90 units, dispatched here as 30 array tasks of 3 units each.
#
# WHY: the local queue runs these strictly serially through
# run_seeded_baselines.py, at roughly 12 core-hours per unit. Ninety units is
# about 1,100 core-hours, which is days on a shared box and a couple of hours as
# an array. This is what makes an architecture *panel* affordable at all rather
# than the single 64-unit ReLU cell the audit records as a narrow construction.
#
# sklearn is unchanged and there is no GPU in this path. These fits are tiny
# (n=337, d=1152) and latency-bound, so a GPU would not help one of them; the
# speedup is entirely from running many of them at once on dedicated cores.
#
# AFTER THE ARRAY, rebuild the aggregate index once -- shards deliberately do
# not write it, because ninety concurrent writers to one JSON is a corrupt file:
#   python code/ml/run_seeded_baselines.py --index-only \
#     --configs <the nine configs> --seeds 0,1,2,3,4,5,6,7,8,9 \
#     --output data/ml/eval/seeded_panel.json
#
# Submit from the repository root:
#   sbatch code/ml/bridges2_seeded_array.slurm

#SBATCH --job-name=fz-seed
#SBATCH --account=bio250095p
#SBATCH --partition=RM-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=12:00:00
#SBATCH --array=0-29
#SBATCH --output=data/ml/results/slurm/%x-%A_%a.out
#SBATCH --error=data/ml/results/slurm/%x-%A_%a.err

set -euo pipefail

SHARD_COUNT="${FZ_SHARD_COUNT:-30}"

repo="${FZ_REPO:-${PROJECT:?PROJECT is not set}/FuncZymeDB}"
env_prefix="${FZ_ENV:-${PROJECT}/conda_envs/fz-eval}"
cd "$repo"

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$env_prefix"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export JOBLIB_TEMP_FOLDER="${LOCAL:-${TMPDIR:-/tmp}}/fz-joblib-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
mkdir -p "$JOBLIB_TEMP_FOLDER" data/ml/results/slurm data/ml/results/.locks \
         data/ml/eval

current_git_sha="$(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from provenance import git_sha
print(git_sha())
PY
)"
if [[ "$current_git_sha" == "unknown" || "$current_git_sha" == *-dirty ]]; then
    echo "ERROR: PSC evaluations require a clean, identifiable git commit; got $current_git_sha" >&2
    exit 2
fi

# The generated MLP panel configs are committed artifacts. If the generator and
# the committed YAML disagree, the array would run something nobody reviewed.
python code/ml/make_mlp_panel_configs.py --check

mapfile -t configs < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import PSC_SEEDED_CONFIGS, REPO_ROOT
for path in PSC_SEEDED_CONFIGS:
    print(path.relative_to(REPO_ROOT))
PY
)

echo "START $(date --iso-8601=seconds) host=$(hostname) " \
     "shard=${SLURM_ARRAY_TASK_ID}/${SHARD_COUNT} configs=${#configs[@]}"

# Each shard strides through the (seed, config) unit list, so a partially
# dispatched array still holds several complete arms per seed rather than every
# seed of one arm and none of the others. Per-unit flocks make a resubmission
# skip rather than collide.
python code/ml/run_seeded_baselines.py \
  --configs "${configs[@]}" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --shard-index "$SLURM_ARRAY_TASK_ID" \
  --shard-count "$SHARD_COUNT" \
  --fit-jobs "${SLURM_CPUS_PER_TASK:-1}" \
  --bootstrap-jobs "${SLURM_CPUS_PER_TASK:-1}" \
  --output data/ml/eval/seeded_panel.json

echo "DONE  $(date --iso-8601=seconds) shard=${SLURM_ARRAY_TASK_ID}"
