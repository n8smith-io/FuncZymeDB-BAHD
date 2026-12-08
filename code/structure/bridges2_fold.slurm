#!/usr/bin/env bash
# Run one resumable sequence-keyed structure-folding job on Bridges-2.
#SBATCH --job-name=esmfold2
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:h100-80:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=48:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=logs/fold_%j.out
#SBATCH --error=logs/fold_%j.err

# Submit from the bundle directory with its logs/ directory already present.
# Each job resumes the sequence-keyed store for one model.
set -uo pipefail

mkdir -p logs

module load anaconda3 2>/dev/null || true
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
# By name if bridges2_setup.sh registered the envs_dirs, by path if that
# .condarc entry is missing. Failing to activate here means the job dies on the
# first import, so it is worth the second attempt.
conda activate esmfold2 2>/dev/null \
  || conda activate "${PROJECT:-$HOME}/conda_envs/esmfold2" \
  || { echo "ERROR: cannot activate the esmfold2 env; run setup.sh" >&2; exit 3; }

# Keep the model cache on Ocean. $HOME (/jet/home/$USER) has a 25 GB quota and
# the ESMFold2 checkpoint is ~13 GB at 6.53 B parameters, so a home-directory
# cache fills the quota and the download fails partway.
export HF_HOME="${HF_HOME:-${PROJECT:-$HOME}/.cache/huggingface}"
if [[ "${HF_HOME}" == "$HOME"* ]]; then
  echo "WARNING: HF_HOME is under \$HOME (25 GB quota) -- \$PROJECT was unset." >&2
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-5}"
export PYTHONUNBUFFERED=1
# Reduces allocator fragmentation across folds of very different lengths, which
# is what the 100 aa -> 3,703 aa spread produces in a single long-lived process.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Slurm runs a *copy* of this script from the node's spool directory, so
# dirname "${BASH_SOURCE[0]}" is /var/spool/slurmd/... and not the bundle.
# Locate the bundle by finding the queue instead, starting from where sbatch
# was invoked.
if [[ -n "${FOLD_BUNDLE_DIR:-}" ]]; then
  BUNDLE_DIR="${FOLD_BUNDLE_DIR}"
elif [[ -f "${SLURM_SUBMIT_DIR:-$PWD}/fold_queue.fa" ]]; then
  BUNDLE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
elif [[ -f "${SLURM_SUBMIT_DIR:-$PWD}/fold_bundle/fold_queue.fa" ]]; then
  BUNDLE_DIR="${SLURM_SUBMIT_DIR:-$PWD}/fold_bundle"
else
  echo "ERROR: cannot find fold_queue.fa from ${SLURM_SUBMIT_DIR:-$PWD}." >&2
  echo "Submit from inside the bundle directory, or set FOLD_BUNDLE_DIR." >&2
  exit 2
fi

QUEUE="${FOLD_QUEUE:-${BUNDLE_DIR}/fold_queue.fa}"

# The store is keyed on the sequence hash alone -- the model is not part of the
# path. Two models therefore cannot share a store: the second would find the
# first's structures already present and skip every sequence. The default store
# is named after the model for that reason.
MODEL="${FOLD_MODEL:-biohub/ESMFold2}"
MODEL_SLUG="$(echo "${MODEL##*/}" | tr '[:upper:]' '[:lower:]')"
STORE="${FOLD_STORE:-${BUNDLE_DIR}/folded_${MODEL_SLUG}}"

# Quality dial, deliberately left at the model card's values (decided
# 2026-08-04; no sweep was run and none is planned). The overrides exist for
# diagnosis, not for tuning during production: the store mixes settings without
# complaint, and nothing downstream of confidence.json checks that two
# structures were folded the same way, so a mid-run change is unrecoverable
# short of refolding. Every run records what it used.
LOOPS="${FOLD_LOOPS:-3}"
STEPS="${FOLD_STEPS:-50}"
SAMPLES="${FOLD_SAMPLES:-1}"

# fp32, and this is measured rather than assumed.
#
# The reasoning that produced a bf16 default was: the checkpoint's language-model
# tower is bf16, sm_90 has the bf16 path, therefore bf16 is both faithful and
# faster. It is wrong, and it cost a full array run. The checkpoint is *mixed* --
# bf16 tower, fp32 elsewhere -- and `.to(bfloat16)` casts the fp32 side down.
# `infer_protein` then constructs tensors internally at torch's default fp32, and
# the next matmul raises:
#
#   RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16
#
# Measured on an H100-80 (job 43011811, 2026-08-05): 10 of 10 folds failed this
# way, 0 structures. The earlier 32-task array failed identically on every
# sequence for the same reason and reported itself "complete".
#
# Uniform fp32 agrees with those internally-created tensors, and is the only
# configuration with a real fold behind it (pLDDT 0.821 at 3 loops / 50 steps).
# It costs memory -- 6.53 B parameters at 4 bytes is ~26 GB of weights -- which
# is comfortable on an 80 GB card and is the constraint to watch on a smaller one.
#
# Do not restore bf16 without a probe that folds successfully at it. The native
# mixed-dtype path (no `.to(dtype)` at all, as in the model card's `.cuda()`
# example) is the untested third option, and the one to try if fp32 is too slow.
DTYPE="${FOLD_DTYPE:-float32}"

PROBE="${FOLD_PROBE:-12}"
ORDER="${FOLD_ORDER:-length}"
SHARD="${FOLD_SHARD:-0}"
SHARDS="${FOLD_SHARDS:-1}"

EXTRA=()
[[ -n "${FOLD_PROBE_ONLY:-}" ]] && EXTRA+=(--probe_only)
[[ -n "${FOLD_LIMIT:-}" ]]     && EXTRA+=(--limit "${FOLD_LIMIT}")
# 46 of the 9,055 queued sequences exceed 1,000 aa and are the likely OOMs on a
# smaller card. Unset by default -- they log the failure and the run continues
# -- but set FOLD_MAX_LENGTH to defer them to a bigger GPU.
[[ -n "${FOLD_MAX_LENGTH:-}" ]] && EXTRA+=(--max_length "${FOLD_MAX_LENGTH}")

# ---------------------------------------------------------------------------
# Provenance header, written to the job's .out file so the log alone identifies
# the machine, the allocation and the settings. The JSON run record is the
# machine-readable copy; this is the one a human reads first.
# ---------------------------------------------------------------------------
echo "=== fold job provenance ==="
echo "started      : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "host         : $(hostname -f)"
echo "job          : ${SLURM_JOB_ID:-none}"
echo "partition    : ${SLURM_JOB_PARTITION:-unknown}  account=${SLURM_JOB_ACCOUNT:-unknown}"
echo "nodelist     : ${SLURM_JOB_NODELIST:-unknown}  cpus=${SLURM_CPUS_PER_TASK:-?}  gpus=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-?}}"
echo "ends         : $(date -u -d "@${SLURM_JOB_END_TIME:-0}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)"
echo "bundle       : ${BUNDLE_DIR}"
echo "store        : ${STORE}"
echo "model        : ${MODEL}"
echo "settings     : loops=${LOOPS} steps=${STEPS} samples=${SAMPLES} dtype=${DTYPE}"
echo "order        : ${ORDER}  probe=${PROBE}  shard=${SHARD}/${SHARDS}"
echo "conda env    : ${CONDA_DEFAULT_ENV:-none}  python=$(python -V 2>&1)"
echo "--- gpu ---"
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version,compute_cap,power.limit \
  --format=csv,noheader || echo "nvidia-smi unavailable"
echo "--- cpu / memory ---"
lscpu 2>/dev/null | grep -E '^(Model name|Socket|Core\(s\) per socket|CPU\(s\)|Thread)' || true
free -g 2>/dev/null | head -2 || true
echo "==========================="

# SECONDS is reset here so the closing line reports the fold phase, not the
# module/conda setup above it.
SECONDS=0

python "${BUNDLE_DIR}/fold_esmfold2.py" \
--fasta "${QUEUE}" \
--store_dir "${STORE}" \
--model "${MODEL}" \
--device cuda \
--dtype "${DTYPE}" \
--num_loops "${LOOPS}" \
--num_sampling_steps "${STEPS}" \
--num_diffusion_samples "${SAMPLES}" \
--probe "${PROBE}" \
--order "${ORDER}" \
--shard "${SHARD}" \
--num_shards "${SHARDS}" \
--note "${FOLD_NOTE:-${SLURM_JOB_PARTITION:-local} job ${SLURM_JOB_ID:-none}}" \
${EXTRA[@]+"${EXTRA[@]}"} &

# Backgrounded and waited on so that --signal=B:TERM@600 reaches this shell and
# is forwarded, rather than being delivered only after python has been killed.
FOLD_PID=$!
trap 'echo "[slurm] TERM received; forwarding to the fold process"; kill -TERM "$FOLD_PID" 2>/dev/null' TERM

# `wait` returns as soon as the trap fires, with 128+signal, while python is
# still finishing its current fold and closing its run record. Waiting again is
# what collects the real exit status instead of reporting 143 for a clean stop.
wait "$FOLD_PID"; STATUS=$?
while (( STATUS > 128 )) && kill -0 "$FOLD_PID" 2>/dev/null; do
  wait "$FOLD_PID"; STATUS=$?
done

echo "=== fold job finished ==="
echo "exit         : ${STATUS}"
echo "fold wall    : ${SECONDS}s ($((SECONDS / 60)) min)"
echo "finished     : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true
echo "run records  : ${STORE}/runs/"
echo
echo "Progress and next steps:  bash eta.sh"
exit "${STATUS}"
