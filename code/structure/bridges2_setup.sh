#!/usr/bin/env bash
# bridges2_setup.sh -- one command, login node, no decisions.
#
#   bash setup.sh
#
# Builds the conda env with the torch wheel that matches this cluster's driver,
# puts both the env and the model cache on Ocean, downloads the weights, and
# verifies the result on a real GPU. Idempotent: re-running it after a failure
# picks up where it stopped, and re-running it after success is a no-op that
# re-verifies.
#
# Every step here exists because it went wrong the manual way:
#
#   - conda's default envs_dirs is ~/.conda/envs, and $HOME is a 25 GB quota.
#     The env is ~8 GB and the two checkpoints are ~20 GB more. Both go to
#     $PROJECT instead.
#   - `pip install torch` without an index-url resolves whatever CUDA build is
#     newest. On 2026-08-04 that was cu130 against a 560.35.03 (CUDA 12.6)
#     driver: it imports fine on the login node and fails only once a job
#     touches the GPU. The driver is read here and the index chosen from it.
#   - HF_HOME defaults to ~/.cache/huggingface. Unset, the weights land in the
#     quota-limited home directory.
#   - A job that starts with an empty cache spends GPU time on a 13 GB download
#     before it folds anything. The weights are fetched here, on a login node,
#     where the wait is free.

set -euo pipefail

account_args=()
if [[ -n "${FOLD_ACCOUNT:-}" ]]; then
  account_args=(-A "$FOLD_ACCOUNT")
fi
GRES="${FOLD_GRES:-gpu:h100-80:1}"
ENV_NAME="${FOLD_ENV:-esmfold2}"
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Both models, fetched here so neither run spends GPU time on a 13 GB download.
# They are two full passes over the same 9,055 sequences into two separate
# stores, and the run does them in sequence on one GPU: Fast first, then the
# full model. Restrict with FOLD_MODELS if only one is wanted.
read -r -a MODELS <<< "${FOLD_MODELS:-biohub/ESMFold2-Fast biohub/ESMFold2}"

say() { printf '\n=== %s\n' "$*"; }

# ---------------------------------------------------------------------------
say "1/6  conda"

module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not on PATH after 'module load anaconda3'." >&2
  echo "Run 'module avail anaconda' and load the version it lists." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if [[ -z "${PROJECT:-}" ]]; then
  echo "ERROR: \$PROJECT is unset. Expected /ocean/projects/<group>/$USER." >&2
  echo "Everything here is sized for Ocean; \$HOME is a 25 GB quota." >&2
  exit 1
fi

ENV_ROOT="${PROJECT}/conda_envs"
ENV_PREFIX="${ENV_ROOT}/${ENV_NAME}"
mkdir -p "$ENV_ROOT"

# So that `conda activate esmfold2` by name resolves here too -- the Slurm
# script activates by name, not by path.
conda config --append envs_dirs "$ENV_ROOT" 2>/dev/null || true

export HF_HOME="${PROJECT}/.cache/huggingface"
mkdir -p "$HF_HOME"

# ---------------------------------------------------------------------------
say "2/6  GPU driver -> torch CUDA build"

DRIVER=""
if command -v nvidia-smi >/dev/null 2>&1; then
  DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
fi
if [[ -z "$DRIVER" ]]; then
  echo "no local nvidia-smi; asking a compute node (a few SU-minutes)"
  DRIVER="$(srun "${account_args[@]}" -p GPU-shared --gres="$GRES" -t 00:05:00 \
              nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
            | head -1 || true)"
fi
if [[ -z "$DRIVER" ]]; then
  echo "ERROR: could not read the GPU driver version." >&2
  exit 1
fi

MAJOR="${DRIVER%%.*}"
# Driver major -> the newest CUDA runtime it supports. Minor-version
# compatibility means a cu126 wheel runs on any 12.x driver, so cu126 is the
# safe floor for the whole 5xx line rather than the exact match.
if   (( MAJOR >= 580 )); then CUDA_TAG="cu130"
elif (( MAJOR >= 570 )); then CUDA_TAG="cu128"
elif (( MAJOR >= 525 )); then CUDA_TAG="cu126"
else
  echo "ERROR: driver $DRIVER is older than any supported CUDA 12 build." >&2
  exit 1
fi
echo "driver $DRIVER (major $MAJOR) -> $CUDA_TAG"

# ---------------------------------------------------------------------------
say "3/6  environment at $ENV_PREFIX"

if [[ -d "$ENV_PREFIX" ]]; then
  echo "exists; reusing (delete it to rebuild from scratch)"
else
  conda create -y -p "$ENV_PREFIX" python=3.12 pip
fi
conda activate "$ENV_PREFIX"

# ---------------------------------------------------------------------------
say "4/6  torch $CUDA_TAG + esm + transformers"

# Installed as an explicit step rather than through the yaml's pip block, so the
# index-url is a function of the driver read above instead of a line someone has
# to remember to edit.
NEED_TORCH=1
if python -c "import torch" 2>/dev/null; then
  HAVE="$(python -c 'import torch; print(torch.__version__)')"
  if [[ "$HAVE" == *"+${CUDA_TAG}"* ]]; then
    echo "torch $HAVE already correct"
    NEED_TORCH=0
  else
    echo "torch $HAVE does not match $CUDA_TAG; reinstalling"
  fi
fi
if (( NEED_TORCH )); then
  pip install --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
    --force-reinstall torch==2.13.0
fi

# transformers 4.57.6 exactly: fold_esmfold2.py imports
# transformers.models.esmfold2, which does not exist before it.
pip install --quiet \
  transformers==4.57.6 \
  "esm @ git+https://github.com/Biohub/esm.git@26b0bc2b771e3e419ea74f445a5f35cc094a1509"

python - <<'PY'
import torch, transformers
print(f"torch {torch.__version__}  transformers {transformers.__version__}")
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model  # noqa: F401
print("transformers.models.esmfold2 importable")
PY

# ---------------------------------------------------------------------------
say "5/6  weights -> $HF_HOME"

for model in "${MODELS[@]}"; do
  echo "--- $model"
  python - "$model" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))
PY
done
du -sh "$HF_HOME"

# ---------------------------------------------------------------------------
say "6/6  verify on a real GPU"

# The login node has no GPU, so torch.cuda.is_available() is False here no
# matter what the install did. This is the only check that means anything.
srun "${account_args[@]}" -p GPU-shared --gres="$GRES" -t 00:10:00 \
  bash -c "
    module load anaconda3 2>/dev/null || true
    source \"\$(conda info --base)/etc/profile.d/conda.sh\"
    conda activate '$ENV_PREFIX'
    export HF_HOME='$HF_HOME'
    python - <<'PY'
import torch
assert torch.cuda.is_available(), 'no CUDA device on a GPU node -- wrong torch build'
print('gpu       :', torch.cuda.get_device_name(0))
print('bf16      :', torch.cuda.is_bf16_supported())
print('capability:', '.'.join(map(str, torch.cuda.get_device_capability(0))))
PY
"

# ---------------------------------------------------------------------------
cat <<EOF

=== ready

env     : $ENV_PREFIX
weights : $HF_HOME
driver  : $DRIVER -> torch $CUDA_TAG

Probe first -- ~12 folds per model spanning the whole length range, and a
measured price for each. Nothing it folds is thrown away:

    cd $BUNDLE_DIR && bash run.sh probe
    bash eta.sh

Each probe ends by printing how many 48-hour links its model needs:

    FOLD_LINKS_FAST=<n> FOLD_LINKS_FULL=<m> bash run.sh
EOF
