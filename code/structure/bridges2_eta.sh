#!/usr/bin/env bash
# bridges2_eta.sh -- is it working, how far through, when should I come back.
#
#   bash eta.sh          # once
#   bash eta.sh -w       # every 5 minutes until interrupted
#
# Finds the model stores itself, so it does not need to be told which run is
# going. Exits nonzero if any store needs attention -- a failed fold, an aborted
# run, or a record that has stopped being updated -- so this is safe to put in a
# watch loop and notice from the exit code alone.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

QUEUE_SIZE="$(grep -c '^>' fold_queue.fa 2>/dev/null || echo 0)"

module load anaconda3 2>/dev/null || true
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate esmfold2 2>/dev/null \
  || conda activate "${PROJECT:-$HOME}/conda_envs/esmfold2" 2>/dev/null || true

report() {
  local rc=0
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  echo

  local found=0
  for store in folded_*; do
    [[ -d "$store/runs" ]] || continue
    found=1
    echo "=============================================================="
    # fold_eta.py is stdlib-only, so it still works if the env did not activate.
    python fold_eta.py --store_dir "$store" --queue_size "$QUEUE_SIZE" || rc=$?
    echo
  done
  if (( ! found )); then
    echo "No store has started yet. The job is queued, or still loading the model"
    echo "(the 13 GB checkpoint load is the slow part of the first minutes)."
    echo
    squeue --me -o '%.12i %.18j %.9T %.11M %.11L %.20R' 2>/dev/null || true
    echo
    echo "Logs, once a job has started:  tail -f logs/fold_*.out"
    rc=1
  fi
  return $rc
}

if [[ "${1:-}" == "-w" ]]; then
  while true; do
    clear
    report || true
    echo "refreshing in 5 min -- Ctrl-C to stop"
    sleep 300
  done
else
  report
fi
