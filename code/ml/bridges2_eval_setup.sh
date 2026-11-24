#!/usr/bin/env bash
# Idempotent login-node setup and smoke test for Bridges-2 cached-feature runs.

set -euo pipefail

account_args=()
if [[ -n "${FZ_ACCOUNT:-}" ]]; then
  account_args=(-A "$FZ_ACCOUNT")
fi

module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda is unavailable; inspect 'module avail anaconda'." >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"

if [[ -z "${PROJECT:-}" ]]; then
    echo "ERROR: PROJECT is unset; expected /ocean/projects/<group>/\$USER." >&2
    exit 1
fi

repo="${FZ_REPO:-${PROJECT}/FuncZymeDB}"
env_prefix="${FZ_ENV:-${PROJECT}/conda_envs/fz-eval}"
cd "$repo"
mkdir -p "$(dirname "$env_prefix")" data/ml/results/slurm

if [[ -d "$env_prefix/conda-meta" ]]; then
    conda env update -p "$env_prefix" -f code/ml/bridges2_eval_env.yaml --prune
else
    conda env create -p "$env_prefix" -f code/ml/bridges2_eval_env.yaml
fi
conda activate "$env_prefix"

# Package solving/installing above is login-node setup. Everything that imports
# the scientific stack, runs tests, or invokes MMseqs belongs on a compute node.
echo "Environment installed. Requesting a short RM-shared smoke-test allocation."
srun "${account_args[@]}" -p RM-shared --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --time=00:15:00 \
  env FZ_REPO="$repo" FZ_ENV_PREFIX="$env_prefix" \
      FZ_MMSEQS_BIN="$env_prefix/bin/mmseqs" \
  bash -c '
set -euo pipefail
cd "$FZ_REPO"
"$FZ_ENV_PREFIX/bin/python" - <<'"'"'PY'"'"'
import numpy, scipy, sklearn, yaml
print("python/scientific stack import: OK")
print("numpy", numpy.__version__, "scipy", scipy.__version__, "sklearn", sklearn.__version__)
PY
"$FZ_ENV_PREFIX/bin/mmseqs" version
"$FZ_ENV_PREFIX/bin/python" -m pytest -q code/tests/test_ml_harness.py
"$FZ_ENV_PREFIX/bin/python" code/ml/run.py scan \
  --db data/database/BAHDv8.pfam.og.json \
  --fasta data/database/BAHDv8.pfam.fa \
  --thresholds 0.7
'

echo "READY: $env_prefix"
