#!/usr/bin/env bash
# Ship the tested commit and its cached inputs to Bridges-2.
#
# WHY A BUNDLE. The runbook's sync step assumes `git push origin HEAD` on this
# side and `git fetch origin` on PSC. This repository has no remote configured,
# so there is nothing for PSC to fetch from, and rsync alone cannot carry the
# commit: the arrays reject a run whose .git/HEAD is not the clean SHA that
# produced the code, which is the check that stops PSC quietly evaluating one
# commit's configs with another commit's harness. A git bundle is a single file
# that *is* a fetchable remote, so the commit travels with the data over the one
# channel we have.
#
# TWO HOSTS, ONE RULE. Bridges-2 separates data movement from job control, and
# so does this script:
#
#   data.bridges2.psc.edu   the data transfer node. All bulk data. Has rsync.
#   bridges2.psc.edu        the login node. git, sbatch, squeue. Has no rsync
#                           and no scp -- `which rsync` finds nothing on its
#                           entire default PATH.
#
# This is PSC's documented arrangement, and the rest of the repo already
# follows it (code/structure/make_fold_bundle.sh, code/structure/methods.md,
# and code/run_pipeline.md). Do not "simplify" the data leg onto the login
# node because a payload seems small. It is not a size threshold; the DTN is
# the supported path and the only one with the tools. That mistake has now been
# made twice here: once by pointing this script at the login node on the
# grounds that 300 MB did not need the DTN, and once by then working around the
# resulting "remote command not found (code 127)" with a hand-rolled tar pipe
# instead of reading the failure as "wrong host".
#
# AUTHENTICATION. Bridges-2 refuses key-only auth from this host -- both hosts
# answer "Permission denied (publickey,...,password,...)" -- and the
# password/second-factor prompt needs a terminal a script does not have. So
# this script does not authenticate. It reuses shared SSH master connections
# that you open once, interactively, one per host:
#
#   ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
#     -o ControlPath=/tmp/psc-%r@%h:%p bridges2.psc.edu
#   ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
#     -o ControlPath=/tmp/psc-%r@%h:%p nss97@data.bridges2.psc.edu
#
# The ControlPath template expands per host, so the same command opens a
# separate socket for each. Every ssh and rsync below rides the matching
# channel, and rsync is given -e ssh with the same ControlPath explicitly --
# otherwise it opens a second connection and prompts, which is the failure that
# looks like the master not working.
#
# Usage:
#   bash code/ml/sync_to_psc.sh              # sync, then print the launch commands
#   FZ_DRY_RUN=1 bash code/ml/sync_to_psc.sh # show what would transfer
#
# FZ_PSC_CONTROL overrides the socket path if your master used a different one.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Login node: git and Slurm only.
PSC_HOST="${FZ_PSC_HOST:-bridges2.psc.edu}"
# Data transfer node: every byte of bulk data.
PSC_DATA_HOST="${FZ_PSC_DATA_HOST:-nss97@data.bridges2.psc.edu}"
PSC_REPO="${FZ_PSC_REPO:-/ocean/projects/bio250095p/nss97/FuncZymeDB}"
PSC_CONTROL="${FZ_PSC_CONTROL:-/tmp/psc-%r@%h:%p}"
DRY_RUN="${FZ_DRY_RUN:-}"

# BatchMode makes a missing master fail immediately instead of hanging on a
# password prompt this script has no terminal to answer.
SSH_OPTS=(-o "ControlPath=${PSC_CONTROL}" -o BatchMode=yes -o ConnectTimeout=15)

require_master () {
    local host="$1" purpose="$2"
    if ssh -o "ControlPath=${PSC_CONTROL}" -O check "$host" >/dev/null 2>&1; then
        echo "reusing SSH master: ${host}  (${purpose})"
        return 0
    fi
    cat >&2 <<EOF
ERROR: no live SSH master for ${host} (${purpose}).

Bridges-2 will not accept a key from this host, and the password/second-factor
prompt needs a terminal, so open the shared connection yourself first:

  ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \\
    -o ControlPath=${PSC_CONTROL} ${host}

then re-run this script. Check it later with:
  ssh -o ControlPath=${PSC_CONTROL} -O check ${host}
EOF
    exit 1
}

# A dirty tree means the code on PSC would not be the code that was tested here,
# and git_sha() would report "-dirty" and the arrays would refuse to start. Fail
# now with a readable message rather than after a 300 MB upload.
if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: worktree is dirty. Commit or stash before syncing:" >&2
    git status --short >&2
    exit 1
fi

require_master "$PSC_DATA_HOST" "data transfer"
require_master "$PSC_HOST" "git and Slurm"

sha="$(git rev-parse HEAD)"
short_sha="$(git rev-parse --short HEAD)"
bundle="data/ml/psc_sync/funczyme-${short_sha}.bundle"
echo "commit: $sha"

mkdir -p data/ml/psc_sync
git bundle create "$bundle" --all
git bundle verify "$bundle" >/dev/null
echo "bundle: $bundle ($(du -h "$bundle" | cut -f1))"

# The cached inputs these arrays actually read. Deliberately not the whole tree:
# data/ml/results/ must never be pushed, or a local hash directory would land on
# PSC and be mistaken for a completed run.
INPUTS=(
  data/database/BAHDv8.pfam.og.json
  data/database/BAHDv8.pfam.fa
  data/ml/embeddings/esmc_600m_all_layers.npz
  data/ml/embeddings/esmc_6b_all_layers.npz
  data/ml/embeddings/model_provenance.json
)
for path in "${INPUTS[@]}"; do
    [[ -f "$path" ]] || { echo "ERROR: missing local input $path" >&2; exit 1; }
done

# rsync must ride the DTN master, or it opens a second connection and prompts.
# --relative keeps the repo-relative paths, so everything lands in place.
rsync_opts=(-azh --relative --info=progress2 -e "ssh ${SSH_OPTS[*]}")
[[ -n "$DRY_RUN" ]] && rsync_opts+=(--dry-run --itemize-changes)

echo
echo "== transferring inputs to the data transfer node =="
echo "   ${PSC_DATA_HOST}:${PSC_REPO}/"
# rsync skips unchanged files by itself, which matters here: the two embedding
# caches are ~300 MB and almost never change, while the bundle that changes
# every commit is ~4 MB.
rsync "${rsync_opts[@]}" \
  "${INPUTS[@]}" \
  "$bundle" \
  "${PSC_DATA_HOST}:${PSC_REPO}/"

if [[ -n "$DRY_RUN" ]]; then
    echo "dry run: stopping before the remote checkout"
    exit 0
fi

echo
echo "== checking out $short_sha on PSC =="
# Fetching from the bundle makes the commit exist on PSC without a network
# remote; --detach matches the runbook, so PSC is never on a branch that could
# drift from what was tested.
ssh "${SSH_OPTS[@]}" "$PSC_HOST" bash -s <<REMOTE
set -euo pipefail
cd "$PSC_REPO"
git fetch "$bundle" '+refs/heads/*:refs/remotes/bundle/*'
git checkout --detach "$sha"
if [[ -n "\$(git status --porcelain)" ]]; then
    echo "ERROR: PSC worktree is dirty after checkout; the arrays will refuse to run." >&2
    git status --short >&2
    exit 1
fi
echo "PSC HEAD: \$(git rev-parse HEAD)"
python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from provenance import git_sha
sha = git_sha()
print("git_sha() reports:", sha)
if sha == "unknown" or sha.endswith("-dirty"):
    raise SystemExit("the evaluation arrays will reject this state")
PY
REMOTE

cat <<LAUNCH

== synced. Launch from the PSC repository root ==

  # once, if the eval env is not already built:
  bash code/ml/bridges2_eval_setup.sh

  dev_id=\$(sbatch --parsable code/ml/bridges2_development_array.slurm)
  seed_id=\$(sbatch --parsable code/ml/bridges2_seeded_array.slurm)
  echo "\$dev_id \$seed_id" | tee data/ml/results/slurm/development_submission.txt

  # when the seeded array drains, rebuild the aggregate index once:
  python code/ml/run_seeded_baselines.py --index-only \\
    --seeds 0,1,2,3,4,5,6,7,8,9 \\
    --output data/ml/eval/seeded_panel.json \\
    --configs \$(python -c "
import sys; sys.path.insert(0,'code/ml')
from structure_matrix import PSC_SEEDED_CONFIGS, REPO_ROOT
print(' '.join(str(p.relative_to(REPO_ROOT)) for p in PSC_SEEDED_CONFIGS))")
LAUNCH
