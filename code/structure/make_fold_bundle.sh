#!/usr/bin/env bash
# make_fold_bundle.sh -- pack a self-contained fold job for a remote GPU host.
#
# The bundle carries no database and no repo dependency beyond seq_hash.py: the
# queue FASTA is keyed by sequence hash, so the remote side never needs to know
# what a fasta_id is. That is what makes the return trip a straight merge --
# results come back content-addressed and cannot be misattributed by a rename.
#
# Usage:
# bash code/structure/make_fold_bundle.sh
#
# Then:
#   # transfers go to the data transfer node, not the login node
#   scp data/structure/fold_bundle.tar.gz <user>@data.bridges2.psc.edu:~/
#   ssh <user>@bridges2.psc.edu 'tar xzf fold_bundle.tar.gz'
#   cd fold_bundle && bash setup.sh && bash run.sh

set -euo pipefail

QUEUE="${1:-data/structure/fold_queue.fa}"
OUT="${2:-data/structure/fold_bundle}"

cd "$(dirname "$0")/../.." || exit 1
HERE="code/structure"

if [[ ! -f "$QUEUE" ]]; then
  echo "ERROR: fold queue not found: $QUEUE" >&2
  echo "Run code/structure/build_fold_manifest.py first." >&2
  exit 1
fi

rm -rf "$OUT"
# logs/ must exist in the shipped bundle: Slurm opens logs/fold_%j.out before the
# job script runs, so creating it inside the job is too late. The store is named
# after the model and created by the run itself.
mkdir -p "$OUT/logs"

cp "$QUEUE"                       "$OUT/fold_queue.fa"
cp "$HERE/fold_esmfold2.py"       "$OUT/"
cp "$HERE/seq_hash.py"            "$OUT/"
cp "$HERE/bridges2_fold.slurm"    "$OUT/"
cp "$HERE/esmfold2.yaml"          "$OUT/"
# Stdlib-only, so the compute record can be read on the remote host before the
# results are shipped back -- which is when it is most useful for sizing.
cp "$HERE/summarize_fold_runs.py" "$OUT/"
# Read-only and stdlib-only, so it can be run from a second login session against
# a live store to decide when to come back for the results.
cp "$HERE/fold_eta.py"            "$OUT/"

# The three entry points, renamed to what gets typed. In the repo they carry the
# bridges2_ prefix so they sort with the cluster's other files; in the bundle
# there is only one cluster and the prefix is noise on a command line.
cp "$HERE/bridges2_setup.sh"      "$OUT/setup.sh"
cp "$HERE/bridges2_run.sh"        "$OUT/run.sh"
cp "$HERE/bridges2_eta.sh"        "$OUT/eta.sh"
chmod +x "$OUT/setup.sh" "$OUT/run.sh" "$OUT/eta.sh"

N=$(grep -c '^>' "$OUT/fold_queue.fa")

# Length distribution, measured rather than asserted: it is what justifies the
# fold order and sets the memory expectation, so the README should carry the
# real numbers for the queue actually shipped.
read -r RESIDUES P50 P90 P99 LMAX OVER1K < <(
  python3 - "$OUT/fold_queue.fa" "$HERE" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
from seq_hash import read_fasta, canonical_sequence
lengths = sorted(len(canonical_sequence(s)) for _, s in read_fasta(sys.argv[1]))
n = len(lengths)
q = lambda p: lengths[min(int(p * (n - 1)), n - 1)]
print(sum(lengths), q(0.50), q(0.90), q(0.99), lengths[-1],
      sum(1 for x in lengths if x > 1000))
PY
)

cat > "$OUT/README.md" <<EOF
# ESMFold2 fold bundle

$N sequences, $(printf "%'d" "$RESIDUES") residues, keyed by sha256 of the uppercased ungapped sequence.
Generated $(date -u +%Y-%m-%dT%H:%M:%SZ) from $(git rev-parse --short HEAD 2>/dev/null || echo "unknown").

Median length $P50 aa, p90 $P90 aa, p99 $P99 aa, maximum $LMAX aa.
$OVER1K sequences exceed 1,000 aa.

## Run on Bridges-2

From the extracted bundle directory, run:

    bash setup.sh
    bash run.sh probe
    bash run.sh
    bash eta.sh

Set FOLD_ACCOUNT to select an allocation. The probe samples the length range at
production settings. The regular run folds the outstanding sequences in order
of length, running the Fast and full models in separate stores. Use FOLD_GRES
and FOLD_TIME to select GPU resources. FOLD_LINKS_FAST and FOLD_LINKS_FULL
set the number of chained allocations per model.

## Inspect and retrieve results

Use logs/ for Slurm output and each store's runs/ directory for timing,
hardware and software records. To run one model use bash run.sh fast or
bash run.sh full.

    python summarize_fold_runs.py --store_dir folded_esmfold2-fast --queue_size $N
    python summarize_fold_runs.py --store_dir folded_esmfold2 --queue_size $N
    tar czf folded_results.tar.gz folded_esmfold2-fast folded_esmfold2

Transfer the archive from the data-transfer node and use
code/structure/ingest_folded_structures.py to ingest each model's store.
EOF

tar czf "${OUT}.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"

echo "bundle : ${OUT}.tar.gz"
echo "queued : $N sequences"
du -sh "${OUT}.tar.gz"
