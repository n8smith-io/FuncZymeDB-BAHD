#!/usr/bin/env bash
# Transfer the checked-out commit and benchmark inputs to Bridges-2.
# Set FZ_PSC_REPO to the remote checkout and open shared SSH connections
# to the login and data-transfer hosts. FZ_DRY_RUN=1 previews the transfer.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Login node: git and Slurm only.
PSC_HOST="${FZ_PSC_HOST:-bridges2.psc.edu}"
# Data transfer node: every byte of bulk data.
PSC_DATA_HOST="${FZ_PSC_DATA_HOST:-data.bridges2.psc.edu}"
PSC_REPO="${FZ_PSC_REPO:?set FZ_PSC_REPO to the remote checkout path}"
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

Open a shared connection in an interactive terminal:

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
