#!/usr/bin/env bash
# Bring finished PSC result directories back to this host.
#
# The counterpart to sync_to_psc.sh, and it obeys the same rule: bulk data moves
# through Bridges-2's data transfer node, never the login node.
#
#   data.bridges2.psc.edu   rsync payloads only; arbitrary remote shells are refused.
#   bridges2.psc.edu        result-state queries, git, sbatch, squeue. Has no rsync/scp.
#
# See code/conventions.md, "PSC data transfer". Do not move the data leg onto
# the login node because a payload seems small; the DTN is the supported path
# and the only one with the tools.
#
# AUTHENTICATION. Bridges-2 refuses key-only auth from this host, and the
# second-factor prompt needs a terminal, so open shared SSH masters once,
# interactively, and everything below rides them:
#
#   ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
#     -o ControlPath=/tmp/psc-%r@%h:%p nss97@data.bridges2.psc.edu
#   ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
#     -o ControlPath=/tmp/psc-%r@%h:%p nss97@bridges2.psc.edu
#
# WHAT IT REFUSES TO DO. A result directory is keyed by a config hash, which
# identifies the estimand and not the code that produced it. Overwriting a local
# hash directory with a remote one built from a different commit would silently
# mix implementations inside one reported number, so a git_sha mismatch is an
# error here exactly as it is in the array scripts. Directories that already
# exist locally with matching provenance are skipped, not re-fetched.
#
# Usage:
#   bash code/ml/fetch_from_psc.sh --from-sweep            # every layer_sweep task
#   bash code/ml/fetch_from_psc.sh --hashes 1f200c8c4cc5,fc454b40b3f5
#   FZ_DRY_RUN=1 bash code/ml/fetch_from_psc.sh --from-sweep

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

PSC_DATA_HOST="${FZ_PSC_DATA_HOST:-nss97@data.bridges2.psc.edu}"
PSC_LOGIN_HOST="${FZ_PSC_LOGIN_HOST:-nss97@bridges2.psc.edu}"
PSC_REPO="${FZ_PSC_REPO:-/ocean/projects/bio250095p/nss97/FuncZymeDB}"
PSC_CONTROL="${FZ_PSC_CONTROL:-/tmp/psc-%r@%h:%p}"
DRY_RUN="${FZ_DRY_RUN:-}"
SSH_OPTS=(-o "ControlPath=${PSC_CONTROL}" -o BatchMode=yes -o ConnectTimeout=15)

hashes=""
case "${1:-}" in
    --from-sweep)
        hashes="$(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from layer_sweep import build_config, sweep_tasks
from provenance import config_hash
for task in sweep_tasks():
    config = build_config(task["model"], task["layer"], bootstrap=0,
                          family=task["family"], params=task["params"])
    print(config_hash(config))
PY
)"
        ;;
    --hashes)
        hashes="$(tr ',' '\n' <<<"${2:?--hashes needs a comma-separated list}")"
        ;;
    *)
        echo "usage: $0 --from-sweep | --hashes h1,h2,..." >&2
        exit 1
        ;;
esac

mapfile -t want < <(grep -v '^$' <<<"$hashes")
echo "${#want[@]} candidate result directories"

if ! ssh -o "ControlPath=${PSC_CONTROL}" -O check "$PSC_DATA_HOST" >/dev/null 2>&1; then
    cat >&2 <<EOF
ERROR: no live SSH master for ${PSC_DATA_HOST} (data transfer).

Open the shared connection yourself first:

  ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \\
    -o ControlPath=${PSC_CONTROL} ${PSC_DATA_HOST}
EOF
    exit 1
fi
if ! ssh -o "ControlPath=${PSC_CONTROL}" -O check "$PSC_LOGIN_HOST" >/dev/null 2>&1; then
    cat >&2 <<EOF
ERROR: no live SSH master for ${PSC_LOGIN_HOST} (login).

Open the shared connection yourself first:

  ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
    -o ControlPath=${PSC_CONTROL} ${PSC_LOGIN_HOST}
EOF
    exit 1
fi

# Ask once which of these are complete and what commit built them, rather than
# a round trip per directory.
#
# The required-artifact list is defined inside the remote script, not passed as
# an argument. `ssh host bash -s -- "$X"` does not preserve quoting: ssh joins
# its arguments into one string that the remote login shell re-parses, so a
# multi-word value arrives as several arguments. Passing it split the list
# across $2 and the hash list -- phantom hashes, and a completeness test that
# only ever checked summary.json and would have fetched directories whose
# predictions were still being written.
remote_state="$(ssh "${SSH_OPTS[@]}" "$PSC_LOGIN_HOST" bash -s -- "$PSC_REPO" "${want[@]}" <<'REMOTE'
required=(summary.json metrics_donor.json metrics_acceptor.json
          predictions_donor.npz predictions_acceptor.npz groups.tsv
          manifest.json)
repo="$1"; shift
cd "$repo" 2>/dev/null || exit 0
for h in "$@"; do
    dir="data/ml/results/$h"
    [[ -d "$dir" ]] || { echo "$h absent -"; continue; }
    complete=1
    for artifact in "${required[@]}"; do
        [[ -s "$dir/$artifact" ]] || complete=0
    done
    if [[ "$complete" != 1 ]]; then echo "$h partial -"; continue; fi
    sha="$(sed -n 's/.*"git_sha"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$dir/manifest.json" | head -1)"
    echo "$h complete ${sha:-unknown}"
done
REMOTE
)"

if [[ "$(grep -c . <<<"$remote_state")" -ne "${#want[@]}" ]]; then
    echo "ERROR: asked about ${#want[@]} hashes, got $(grep -c . <<<"$remote_state") answers." >&2
    echo "The remote argument list did not survive the ssh round trip." >&2
    exit 1
fi

fetch=(); skipped=0; partial=0; absent=0
while read -r h state sha; do
    [[ -z "$h" ]] && continue
    case "$state" in
        absent)  absent=$((absent + 1)); continue ;;
        partial) partial=$((partial + 1)); continue ;;
    esac
    local_dir="data/ml/results/$h"
    if [[ -s "$local_dir/manifest.json" ]]; then
        local_sha="$(python -c "import json,sys;print(json.load(open(sys.argv[1])).get('git_sha','missing'))" "$local_dir/manifest.json")"
        if [[ "$local_sha" != "$sha" ]]; then
            echo "ERROR: $h exists locally from git $local_sha but PSC built it from $sha." >&2
            echo "Move the local directory aside; mixed-code reuse is forbidden." >&2
            exit 3
        fi
        skipped=$((skipped + 1))
        continue
    fi
    # A trailing slash makes --files-from recurse into the directory. Without
    # it rsync creates only an empty directory at the destination.
    fetch+=("data/ml/results/$h/")
done <<<"$remote_state"

echo "  ${#fetch[@]} to fetch, $skipped already local, $partial still running, $absent not started"
if [[ "${#fetch[@]}" -eq 0 ]]; then
    echo "nothing to do"
    exit 0
fi

rsync_opts=(-azh --info=progress2 -e "ssh ${SSH_OPTS[*]}")
[[ -n "$DRY_RUN" ]] && rsync_opts+=(--dry-run --itemize-changes)

mkdir -p data/ml/results
# One rsync for the batch. --files-from takes paths relative to the remote root,
# and rsync verifies each file's checksum as it goes, so nothing further is
# needed to prove the transfer was intact.
printf '%s\n' "${fetch[@]}" \
  | rsync "${rsync_opts[@]}" --files-from=- \
      "${PSC_DATA_HOST}:${PSC_REPO}/" .

[[ -n "$DRY_RUN" ]] && { echo "dry run: nothing written"; exit 0; }

for dir in "${fetch[@]}"; do
    if [[ ! -s "$dir/summary.json" || ! -s "$dir/manifest.json" ]]; then
        echo "ERROR: $dir did not arrive intact" >&2
        exit 1
    fi
done
echo "fetched ${#fetch[@]} result directories"
