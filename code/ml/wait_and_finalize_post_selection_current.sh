#!/usr/bin/env bash
# Wait for the detached current-snapshot shards, then rebuild reports and audit.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

labels=(
  post-selection-deterministic-current
  seeded-current-shard0
  seeded-current-shard1
  seeded-current-shard2
  seeded-current-shard3
  seeded-current-shard4
  seeded-current-shard5
  seeded-current-shard6
  seeded-current-shard7
)

while true; do
  running=0
  for label in "${labels[@]}"; do
    pidfile="data/logs/${label}.pid"
    [[ -s "$pidfile" ]] || continue
    pid="$(sed -n '1p' "$pidfile")"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      running=$((running + 1))
    fi
  done
  echo "$(date -u '+%FT%TZ') waiting_on=${running}"
  [[ "$running" -eq 0 ]] && break
  sleep 60
done

bash code/ml/finalize_post_selection_current.sh
