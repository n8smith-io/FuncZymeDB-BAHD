#!/usr/bin/env bash
# Fixed layer x operating-point LOUGO@70 matrix for PSC Bridges-2.
#
# One array task per (model, family, layer, params) in PSC_FIXED_SWEEP: 9 fixed
# logistic points and 14 fixed kNN points over declared late-layer sets (five
# 600M layers and eight 6B layers), 299 independently restartable tasks. No
# layer or classifier parameter is selected per label node or fold.
#
# WHY THIS REPLACES THE ALL-LAYER SEARCH. The nested all-layer arm puts the
# layer inside the inner-CV grid and therefore re-picks it per (node, fold): at
# 2-4 positives on a third of the eligible class nodes that argmax over 324
# points is a coin flip, and it lands on the pinned specification 7.6% of the
# time. A layer is a property of the representation, not of one label node in
# one fold. Fixing the complete operating point per config asks the intended
# question: compare whole models using their aggregate endpoints.
#
# This uses about one fifth of the classifier fits in the equivalent inner-CV
# matrix: each candidate is fit once per outer training partition, not in five
# inner folds plus a refit. The larger task count gives every task one scientific
# identity and makes it independently restartable.
#
# Submit one family at a time from the repository root:
#   sbatch --array=0-71    code/ml/bridges2_layer_sweep_array.slurm # 6B logistic
#   sbatch --array=72-183  code/ml/bridges2_layer_sweep_array.slurm # 6B kNN
#   sbatch --array=184-228 code/ml/bridges2_layer_sweep_array.slurm # 600M logistic
#   sbatch --array=229-298 code/ml/bridges2_layer_sweep_array.slurm # 600M kNN
#
# Inspect the task table first:
#   python code/ml/layer_sweep.py --print-tasks

#SBATCH --job-name=fz-lsweep
#SBATCH --account=bio250095p
#SBATCH --partition=RM-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
# RM-shared assigns 2 GB per requested core (64 GB here) and does not permit a
# separate memory request. The runner materializes the configured 6B layer as
# one contiguous 337 x 2560 matrix before joblib starts; workers memory-map that
# 2-D matrix instead of copying indexed slices of the 337 x 80 x 2560 cache.
#
# 32 cores, not the development array's 64: a single fixed layer is 1/80th of
# the all-layer search, so each task is short, and narrower tasks schedule
# sooner and waste less on the (node, fold) dispatch tail.
#SBATCH --time=06:00:00
# Default submission is the first lane; override --array for the others above.
#SBATCH --array=0-71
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
mkdir -p "$JOBLIB_TEMP_FOLDER" data/ml/results/slurm data/ml/results/.locks \
         data/ml/eval/generated_configs/layer_sweep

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

# The task list is defined once, in layer_sweep.PSC_FIXED_SWEEP. Materialise
# this task's config from it and hash it, so the launcher and any later
# --collect-only pass agree on which directory holds the result.
read -r config run_hash < <(python - "$SLURM_ARRAY_TASK_ID" <<'PY'
import sys
sys.path.insert(0, "code/ml")
from pathlib import Path
from layer_sweep import GENERATED, REPO_ROOT, build_config, sweep_tasks
from provenance import config_hash, write_json

index = int(sys.argv[1])
tasks = sweep_tasks()
if not 0 <= index < len(tasks):
    sys.exit(f"task {index} exceeds {len(tasks)} sweep tasks; "
             f"resize --array to 0-{len(tasks) - 1}.")
task = tasks[index]
config = build_config(
    task["model"], task["layer"], bootstrap=0,
    family=task["family"], params=task["params"],
)
tag = f"{task['family']}_grid"
path = GENERATED / (f"{task['model']}_{tag}_layer{task['layer']}"
                    f"_p{task['point_index']:02d}.json")
write_json(config, path)
print(path.relative_to(REPO_ROOT), config_hash(config))
PY
)
run_dir="data/ml/results/$run_hash"
echo "TASK $SLURM_ARRAY_TASK_ID config=$config hash=$run_hash"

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
        echo "ERROR: $run_dir/$artifact missing after a successful run" >&2
        exit 5
    fi
done
echo "DONE $(date --iso-8601=seconds) $config -> $run_dir"
