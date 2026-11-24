#!/usr/bin/env bash
# Post-selection ESMC GPU environment, selected-weight prefetch, and smoke test.
# Invoke only after LOUGO@70 method selection. The script immediately moves all
# work to one H100 compute allocation.

set -euo pipefail

account_args=()
if [[ -n "${FZ_ACCOUNT:-}" ]]; then
  account_args=(-A "$FZ_ACCOUNT")
fi
gres="${FZ_GRES:-gpu:h100-80:1}"
setup_time="${FZ_SETUP_TIME:-02:00:00}"
selected_model="${FZ_SELECTED_ESMC_MODEL:-}"
selected_layer="${FZ_SELECTED_ESMC_LAYER:-}"
if [[ ! "$selected_layer" =~ ^[0-9]+$ ]]; then
    echo "ERROR: set FZ_SELECTED_ESMC_LAYER to the frozen selected transformer layer." >&2
    exit 2
fi

case "$selected_model" in
    esmc_600m)
        (( 10#$selected_layer <= 35 )) || { echo "ERROR: esmc_600m layer must be 0-35." >&2; exit 2; }
        model_repo="EvolutionaryScale/esmc-600m-2024-12"
        expected_shape="1,1,1152"
        model_args=(--model esmc_600m --layer "$selected_layer")
        ;;
    esmc_6b)
        (( 10#$selected_layer <= 79 )) || { echo "ERROR: esmc_6b layer must be 0-79." >&2; exit 2; }
        model_repo="EvolutionaryScale/esmc-6b-2024-12"
        expected_shape="1,1,2560"
        model_args=(--model esmc_6b --layer "$selected_layer" --dtype bfloat16)
        ;;
    *)
        echo "ERROR: set FZ_SELECTED_ESMC_MODEL to esmc_600m or esmc_6b after selection." >&2
        exit 2
        ;;
esac

if [[ -z "${PROJECT:-}" ]]; then
    echo "ERROR: PROJECT is unset; expected /ocean/projects/<group>/\$USER." >&2
    exit 1
fi

repo="${FZ_REPO:-${PROJECT}/FuncZymeDB}"

# PSC recommends creating custom Conda environments from an allocated compute
# node. Keep only the lightweight Slurm submission on the shared login node.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Requesting one H100 for environment installation, model downloads, and smoke tests."
    exec srun "${account_args[@]}" -p GPU-shared --nodes=1 --ntasks=1 \
      --gres="$gres" --cpus-per-task=12 --time="$setup_time" \
      --chdir="$repo" bash "$repo/code/ml/bridges2_esmc_setup.sh"
fi

echo "Setup is running on compute node ${SLURMD_NODENAME:-unknown} in job $SLURM_JOB_ID."

module load anaconda3 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda is unavailable; inspect 'module avail anaconda'." >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"

env_prefix="${FZ_ESMC_ENV:-${PROJECT}/conda_envs/fz-esmc-gpu}"
export HF_HOME="${FZ_HF_HOME:-${PROJECT}/.cache/huggingface}"
cd "$repo"
mkdir -p "$(dirname "$env_prefix")" "$HF_HOME" "${PROJECT}/tmp" \
  data/ml/results/slurm data/ml/embeddings

if [[ ! -d "$env_prefix/conda-meta" ]]; then
    conda create -y -p "$env_prefix" python=3.11 pip
fi
conda activate "$env_prefix"

# cu126 runs on the Bridges-2 560-series driver and newer CUDA-12 drivers. Pin
# torch because an unconstrained pip solve can silently replace it with a wheel
# requiring a newer cluster driver.
need_torch=1
if python - <<'PY' >/dev/null 2>&1
import torch
assert torch.__version__.startswith("2.7.1+")
assert torch.version.cuda == "12.6"
PY
then
    need_torch=0
fi
if (( need_torch )); then
    python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
      --force-reinstall 'torch==2.7.1'
fi

# The embedding path does not import torchvision or torchtext. Installing esm
# without its broad optional dependency set avoids incompatible binary wheels;
# the exact runtime dependencies used by the repository are installed here.
python -m pip install \
  'numpy==1.26.4' 'scipy==1.15.2' 'scikit-learn==1.6.1' \
  'pandas==2.2.3' 'pyyaml==6.0.3' 'huggingface_hub==0.31.4' \
  'transformers==4.48.1' 'tokenizers==0.21.1' 'safetensors==0.5.3' \
  'attrs==25.3.0' 'cloudpathlib==0.21.1' 'einops==0.8.1' \
  'biotite==1.2.0' 'biotraj==1.2.2' 'biopython==1.86' \
  'msgpack==1.1.0' 'msgpack-numpy==0.4.8' 'tenacity==9.1.2' \
  'zstd==1.5.7.2' 'brotli==1.1.0'
python -m pip install --no-deps 'esm==3.2.0'

python - <<'PY'
import torch
from esm.models.esmc import ESMC  # noqa: F401
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
print("esm ESMC import: OK")
PY

# Cache selected model weights in Ocean from the allocated compute node. Hugging Face's
# snapshot cache resumes partial downloads if this setup is interrupted.
python - "$model_repo" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
print(repo, snapshot_download(repo))
PY

smoke="$(mktemp --tmpdir="${PROJECT}/tmp" "${selected_model}-smoke.XXXXXX.npz")"
trap 'rm -f "$smoke"' EXIT
bash -c '
    set -euo pipefail
    export HF_HOME="$1"
    python_bin="$2"
    repo="$3"
    smoke="$4"
    shift 4
    cd "$repo"
    "$python_bin" code/ml/embed_esmc.py \
      --fasta data/orthology/unchar_BAHD.fa \
      "$@" --device cuda --threads 4 --limit 1 --out "$smoke"
  ' bash "$HF_HOME" "$env_prefix/bin/python" "$repo" "$smoke" "${model_args[@]}"

"$env_prefix/bin/python" - "$smoke" "$expected_shape" <<'PY'
import sys
import numpy as np
path = sys.argv[1]
shape = tuple(map(int, sys.argv[2].split(",")))
z = np.load(path, allow_pickle=True)
assert z["array"].shape == shape, (path, z["array"].shape)
assert np.isfinite(z["array"]).all()
print(path, "real-GPU embedding smoke test: OK", shape)
PY

echo "READY: $env_prefix"
