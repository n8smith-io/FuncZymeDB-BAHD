#!/usr/bin/env bash
# Submit serial GPU jobs for the Fast and full ESMFold2 models.
# Usage: bash run.sh [probe|fast|full|status]

set -euo pipefail

account_args=()
if [[ -n "${FOLD_ACCOUNT:-}" ]]; then
  account_args=(-A "$FOLD_ACCOUNT")
fi
GRES="${FOLD_GRES:-gpu:h100-80:1}"
PARTITION="${FOLD_PARTITION:-GPU-shared}"
WALL="${FOLD_TIME:-48:00:00}"
SHARDS="${FOLD_SHARDS:-1}"

# Links per model. The probe prints the number each one needs; until then two is
# a guess, and an unused link costs about a minute of GPU time.
LINKS="${FOLD_LINKS:-2}"
LINKS_FAST="${FOLD_LINKS_FAST:-$LINKS}"
LINKS_FULL="${FOLD_LINKS_FULL:-$LINKS}"

# Two hours, not one. The probe's last fold is the 3,703 aa outlier, and its
# cost scales with the square of the length -- if the bulk turns out to be a
# minute a fold rather than fifteen seconds, that one sequence alone is over an
# hour. The job stops itself at the deadline either way, so an unused hour costs
# nothing; a probe that times out before measuring the outlier costs the whole
# point of running it.
PROBE_WALL="${FOLD_PROBE_TIME:-02:00:00}"

MODEL_FAST="biohub/ESMFold2-Fast"
MODEL_FULL="biohub/ESMFold2"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# Slurm opens logs/fold_%j.out relative to the submit directory, before the job
# script runs. cd'ing here is what makes that path resolve; mkdir inside the job
# would be too late.
mkdir -p logs

QUEUE_SIZE="$(grep -c '^>' fold_queue.fa 2>/dev/null || echo 0)"

slug() { echo "${1##*/}" | tr '[:upper:]' '[:lower:]'; }

LAST_JID=""   # set by submit(); the chain threads through it

submit() {  # submit <job-name> <model> <walltime> <extra-env>
  local name="$1" model="$2" wall="$3" extra="$4"
  local args=(
    --parsable
    "${account_args[@]}"
    -p "$PARTITION"
    --gres="$GRES"
    --time="$wall"
    --job-name="$name"
    --export="ALL,FOLD_MODEL=${model},FOLD_SHARDS=${SHARDS}${extra}"
  )
  [[ -n "$LAST_JID" ]] && args+=(--dependency="afterany:${LAST_JID}")
  LAST_JID="$(sbatch "${args[@]}" bridges2_fold.slurm)"
}

chain_model() {  # chain_model <model> <links>
  local model="$1" links="$2" i s after
  s="$(slug "$model")"
  for ((i = 1; i <= links; i++)); do
    after="$LAST_JID"
    submit "fold-${s}" "$model" "$WALL" ""
    if [[ -z "$after" ]]; then
      printf '  %-24s link %d/%d  job %-12s (starts when a GPU frees)\n' \
        "$model" "$i" "$links" "$LAST_JID"
    else
      printf '  %-24s link %d/%d  job %-12s (after %s)\n' \
        "$model" "$i" "$links" "$LAST_JID" "$after"
    fi
  done
  echo "  -> folded_${s}/"
}

refuse_if_queued() {
  # Two jobs writing one store is safe -- writes are atomic renames and each
  # fold re-checks the store first -- but it wastes GPU-hours refolding the same
  # head of the queue, and a probe left queued alongside a full run does exactly
  # that. Refuse rather than silently double-spend.
  local live
  live="$(squeue --me --noheader -o '%j' 2>/dev/null | grep -E '^(fold|probe)-esmfold2' || true)"
  if [[ -n "$live" ]]; then
    echo "ERROR: these fold jobs are already queued or running:" >&2
    echo "$live" | sort | uniq -c | sed 's/^/    /' >&2
    echo "Check them before submitting more:" >&2
    echo "    bash run.sh status" >&2
    echo "Cancel with:" >&2
    echo "    scancel --me --name=probe-esmfold2-fast; scancel --me --name=probe-esmfold2" >&2
    echo "    scancel --me --name=fold-esmfold2-fast;  scancel --me --name=fold-esmfold2" >&2
    exit 1
  fi
}

case "${1:-both}" in

  status)
    squeue --me -o '%.12i %.20j %.9T %.11M %.11L %.20R' || true
    echo
    for store in folded_*; do
      [[ -d "$store/runs" ]] || continue
      python fold_eta.py --store_dir "$store" --queue_size "$QUEUE_SIZE" || true
      echo
    done
    exit 0
    ;;

  probe)
    refuse_if_queued
    # One probe per model, chained, so only one holds a GPU at a time. Each
    # folds ~12 sequences spanning the full length range at production settings
    # into that model's production store -- the work is kept, not a smoke test.
    for model in "$MODEL_FAST" "$MODEL_FULL"; do
      submit "probe-$(slug "$model")" "$model" "$PROBE_WALL" ",FOLD_PROBE_ONLY=1"
      printf '  %-24s probe job %-12s -> folded_%s/\n' \
        "$model" "$LAST_JID" "$(slug "$model")"
    done
    cat <<EOF

walltime : ${PROBE_WALL} each, on ${GRES}, chained so only one runs at a time

Each probe folds ~12 sequences spanning 100-3,703 aa, including the longest in
the queue, and prints measured seconds per fold, peak VRAM, median pLDDT, and a
price for that model's whole queue. Those folds are kept: they are production
structures.

    bash eta.sh                      # progress, failures, both projections
    tail -f logs/fold_*.out          # watch

When each prints "chain links needed at 48 h each: N":

    FOLD_LINKS_FAST=<n> FOLD_LINKS_FULL=<m> bash run.sh
EOF
    ;;

  both)
    refuse_if_queued
    (( LINKS_FAST >= 1 && LINKS_FULL >= 1 )) || { echo "ERROR: links must be >= 1" >&2; exit 2; }
    echo "chain, one GPU at a time:"
    chain_model "$MODEL_FAST" "$LINKS_FAST"
    chain_model "$MODEL_FULL" "$LINKS_FULL"
    ;;

  fast)
    refuse_if_queued
    echo "chain:"
    chain_model "$MODEL_FAST" "$LINKS_FAST"
    ;;

  full)
    refuse_if_queued
    echo "chain:"
    chain_model "$MODEL_FULL" "$LINKS_FULL"
    ;;

  *)
    echo "usage: bash run.sh [probe|both|fast|full|status]" >&2
    echo "  probe   ~12 length-spanning folds per model, then a price for each" >&2
    echo "  both    Fast then full, chained on one GPU (default)" >&2
    echo "  fast    biohub/ESMFold2-Fast only" >&2
    echo "  full    biohub/ESMFold2 only" >&2
    echo "  status  queue plus progress" >&2
    exit 2
    ;;
esac

case "${1:-both}" in
  probe|status) ;;
  *)
    cat <<EOF

queue  : ${QUEUE_SIZE} sequences per model
links  : ${LINKS_FAST} fast + ${LINKS_FULL} full, ${WALL} each on ${GRES}

Every link folds what is still missing for its model, shortest first, and stops
itself ~15 min before its wall clock so the last structure is complete. A link
with nothing left to do exits in about a minute, so the chain self-truncates.

    bash eta.sh          # progress, failures, projected finish, per store
    bash run.sh status   # the same, plus the queue

If a chain runs out before its queue does, submit more links -- nothing is lost
and nothing is refolded.
EOF
    ;;
esac
