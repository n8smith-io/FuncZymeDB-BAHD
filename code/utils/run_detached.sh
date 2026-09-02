#!/usr/bin/env bash
#
# Launch a long-running command so it outlives the shell that started it.
#
# The failure this exists to prevent: a job started from an interactive or
# agent-driven shell is a child of that shell's process group. When the session
# ends the group is reaped and a multi-hour run dies partway, leaving a results
# directory that looks populated but is missing tasks. `nohup` alone does not
# fix this -- it blocks SIGHUP, not the process-group kill. `setsid` does, by
# putting the job in its own session so it reparents to init (PPID 1).
#
# Usage:
#   code/utils/run_detached.sh <label> <command> [args...]
#
#   label   short name for the job; names its log and pidfile
#
# Example:
#   code/utils/run_detached.sh loogo \
#     python code/ml/run.py evaluate --config code/ml/configs/logistic_esmc600m_loogo.yaml
#
# Conda: activate the env in the *calling* shell first. This script execs the
# command as given and does not activate anything for you, so `python` must
# already resolve to the intended env.
#
# Check on it later, from any shell:
#   tail -f data/logs/<label>.<timestamp>.log
#   ps -p "$(cat data/logs/<label>.pid)"
#
# Stop it:
#   kill "$(cat data/logs/<label>.pid)"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${RUN_DETACHED_LOG_DIR:-$REPO_ROOT/data/logs}"

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <label> <command> [args...]" >&2
    exit 2
fi

label="$1"
shift
if [[ ! "$label" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "ERROR: label must be [A-Za-z0-9_-]+, got '$label'" >&2
    exit 2
fi

mkdir -p "$LOG_DIR"
pidfile="$LOG_DIR/$label.pid"

# Refuse to start a second copy of a job that is already running. Two runs of
# the same config write the same hash-keyed results directory, and the loser
# corrupts the winner's output. Pass RUN_DETACHED_FORCE=1 if the duplicate is
# genuinely what you want.
if [[ -f "$pidfile" ]]; then
    existing="$(cat "$pidfile")"
    if [[ -n "$existing" ]] && kill -0 "$existing" 2>/dev/null; then
        if [[ "${RUN_DETACHED_FORCE:-0}" != "1" ]]; then
            echo "ERROR: '$label' is already running as PID $existing." >&2
            echo "       Started: $(ps -o lstart= -p "$existing" 2>/dev/null | sed 's/^ *//')" >&2
            echo "       Command: $(ps -o cmd= -p "$existing" 2>/dev/null)" >&2
            echo "       Watch it, or set RUN_DETACHED_FORCE=1 to start another." >&2
            exit 1
        fi
        echo "WARNING: starting a second '$label' alongside PID $existing." >&2
    fi
fi

log="$LOG_DIR/$label.$(date +%Y%m%dT%H%M%S).log"
cd "$REPO_ROOT"

# setsid: new session, so the job survives its parent shell.
# </dev/null: never block on stdin once detached.
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
pid=$!

echo "$pid" > "$pidfile"

# Give it a moment to fail loudly (bad path, import error) rather than
# reporting a PID for a process that is already gone.
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then
    echo "ERROR: '$label' exited within 2s. Log:" >&2
    sed 's/^/  /' "$log" >&2
    rm -f "$pidfile"
    exit 1
fi

echo "started '$label' as PID $pid (detached; survives this shell)"
echo "  log:     $log"
echo "  pidfile: $pidfile"
