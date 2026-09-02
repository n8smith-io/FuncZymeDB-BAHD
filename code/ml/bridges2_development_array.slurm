#!/usr/bin/env bash
# Deterministic LOUGO@70 development array for PSC Bridges-2.
#
# One array task per config in structure_matrix.PSC_DEVELOPMENT_CONFIGS: the SVM
# arm and the Euclidean-metric kNN baseline. Sibling of
# bridges2_evaluate_array.slurm, which runs the frozen
# seven-config deterministic set; the completion, git-provenance and lock rules
# below are deliberately identical to that script's.
#
# Submit from the repository root:
#   sbatch code/ml/bridges2_development_array.slurm

#SBATCH --job-name=fz-dev
#SBATCH --account=bio250095p
#SBATCH --partition=RM-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
# RM-shared assigns 2 GB per requested core (128 GB here) and does not permit a
# separate memory request. The 6B all-layer cache is 337 x 80 x 2560; joblib
# memory-maps it read-only, so the workers share one copy rather than 64.
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=data/ml/results/slurm/%x-%A_%a.out
#SBATCH --error=data/ml/results/slurm/%x-%A_%a.err

set -euo pipefail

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
mkdir -p "$JOBLIB_TEMP_FOLDER" data/ml/results/slurm data/ml/results/.locks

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

mapfile -t configs < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import PSC_DEVELOPMENT_CONFIGS, REPO_ROOT
for path in PSC_DEVELOPMENT_CONFIGS:
    print(path.relative_to(REPO_ROOT))
PY
)
if [[ "$SLURM_ARRAY_TASK_ID" -ge "${#configs[@]}" ]]; then
    echo "ERROR: task $SLURM_ARRAY_TASK_ID exceeds ${#configs[@]} development configs." >&2
    echo "Resize --array to 0-$(( ${#configs[@]} - 1 ))." >&2
    exit 2
fi

config="${configs[SLURM_ARRAY_TASK_ID]}"
run_hash="$(python - "$config" <<'PY'
import sys
sys.path.insert(0, "code/ml")
from provenance import config_hash
from run import load_config
print(config_hash(load_config(sys.argv[1])))
PY
)"
run_dir="data/ml/results/$run_hash"

# A config hash identifies the estimand, not the implementation. Never reuse or
# overwrite a hash directory produced by different code.
if [[ -s "$run_dir/manifest.json" ]]; then
    manifest_git_sha="$(python - "$run_dir/manifest.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle).get("git_sha", "missing"))
PY
)"
    if [[ "$manifest_git_sha" != "$current_git_sha" ]]; then
        echo "ERROR: $run_dir belongs to git $manifest_git_sha, current git is $current_git_sha." >&2
        echo "Move the stale result directory aside; mixed-code reuse is forbidden." >&2
        exit 3
    fi
fi

required=(
  summary.json
  metrics_donor.json
  metrics_acceptor.json
  predictions_donor.npz
  predictions_acceptor.npz
  groups.tsv
  manifest.json
)
complete=1
for artifact in "${required[@]}"; do
    [[ -s "$run_dir/$artifact" ]] || complete=0
done
if [[ "$complete" == 1 ]]; then
    echo "SKIP complete: $config -> $run_dir"
    exit 0
fi

exec 9>"data/ml/results/.locks/${run_hash}.lock"
if ! flock -n 9; then
    echo "ERROR: configuration $run_hash is already running" >&2
    exit 4
fi

echo "START $(date --iso-8601=seconds) host=$(hostname) config=$config hash=$run_hash"
# model.n_jobs in the config is the local-host default. Override it here so the
# (node, fold) dispatch fills whatever this task was actually allocated.
python code/ml/run.py evaluate --config "$config" \
  --n_jobs "${SLURM_CPUS_PER_TASK:-1}" \
  --bootstrap-jobs "${SLURM_CPUS_PER_TASK:-1}"

for artifact in "${required[@]}"; do
    if [[ ! -s "$run_dir/$artifact" ]]; then
        echo "ERROR: missing completion artifact $run_dir/$artifact" >&2
        exit 5
    fi
done
echo "DONE  $(date --iso-8601=seconds) config=$config hash=$run_hash"
