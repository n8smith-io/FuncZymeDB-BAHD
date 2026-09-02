#!/usr/bin/env bash
# Cached-feature evaluation array for PSC Bridges-2.
# Submit from the repository root with:
#   sbatch code/ml/bridges2_evaluate_array.slurm

#SBATCH --job-name=fz-eval
#SBATCH --account=bio250095p
#SBATCH --partition=RM-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
# RM-shared automatically assigns 2 GB per requested core (80 GB here); PSC
# does not permit a separate memory request in this partition.
#SBATCH --time=12:00:00
# Seven matched LOUGO@70 jobs only. The temporal test is generated from the
# selected method and launched separately after model selection closes.
#SBATCH --array=0-6%4
#SBATCH --output=data/ml/results/slurm/%x-%A_%a.out
#SBATCH --error=data/ml/results/slurm/%x-%A_%a.err

set -euo pipefail

repo="${FZ_REPO:-${PROJECT:?PROJECT is not set}/FuncZymeDB}"
env_prefix="${FZ_ENV:-${PROJECT}/conda_envs/fz-eval}"
cd "$repo"

module load anaconda3
# PSC's module supplies the conda shell function only after this hook.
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
from structure_matrix import PSC_EVALUATION_CONFIGS, REPO_ROOT
for path in PSC_EVALUATION_CONFIGS:
    print(path.relative_to(REPO_ROOT))
PY
)
if [[ "${#configs[@]}" -ne 7 ]]; then
    echo "ERROR: PSC evaluation registry must contain exactly seven configs." >&2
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

# Two accidental submissions of the same scientific configuration must not
# write into the same hash-keyed directory concurrently.
exec 9>"data/ml/results/.locks/${run_hash}.lock"
if ! flock -n 9; then
    echo "ERROR: configuration $run_hash is already running" >&2
    exit 4
fi

echo "START $(date --iso-8601=seconds) host=$(hostname) config=$config hash=$run_hash"
python code/ml/run.py evaluate --config "$config" \
  --bootstrap-jobs "${SLURM_CPUS_PER_TASK:-1}"

for artifact in "${required[@]}"; do
    if [[ ! -s "$run_dir/$artifact" ]]; then
        echo "ERROR: missing completion artifact $run_dir/$artifact" >&2
        exit 5
    fi
done
echo "DONE  $(date --iso-8601=seconds) config=$config hash=$run_hash"
