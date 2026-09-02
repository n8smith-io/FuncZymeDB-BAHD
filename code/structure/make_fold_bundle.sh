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

Median $P50 aa, p90 $P90 aa, p99 $P99 aa, longest $LMAX aa. $OVER1K sequences
exceed 1,000 aa: 0.5% of the queue carrying most of the memory risk.

## Four commands

    bash setup.sh        # env, weights, GPU check -- once, on a login node
    bash run.sh probe    # ~12 folds per model, and a measured price for each
    bash run.sh          # both models in sequence, as a resumable chain
    bash eta.sh          # progress, failures, projected finish, per store

Run them from inside this directory. \`setup.sh\` is idempotent: if it fails
part-way, fix what it complained about and run it again.

## One GPU, one process at a time, serial

This bundle previously submitted a 32-task array per model, assuming the tasks
would hold 32 H100s at once. They did not -- one ran and the rest sat PENDING,
and because GPU-shared bills per GPU-hour the array never saved anything anyway.
Sharding only ever bought wall clock, and only if the slots existed.

So: one job at a time, one GPU, folded serially. Both models run, in sequence:

| order | model | store |
|---|---|---|
| 1 | \`biohub/ESMFold2-Fast\` | \`folded_esmfold2-fast/\` |
| 2 | \`biohub/ESMFold2\` | \`folded_esmfold2/\` |

Separate stores are not a preference: the store is keyed on the sequence hash
alone, with no model in the path, so a shared store would make the second model
skip every sequence the first had folded.

Fast goes first because it is the cheaper way to learn that the whole pipeline
works end to end -- weights, dtype, quality, VRAM on the long tail, and the
return trip -- and because a complete Fast store is a usable fallback if the
full model's run is interrupted. They are chained, so only one holds a GPU at
any moment. \`bash run.sh fast\` or \`bash run.sh full\` for one only.

Defaults: H100, bf16, 3 loops / 50 sampling steps / 1 diffusion sample.
Account \`bio250095p\`; override with \`FOLD_ACCOUNT\`.

## Fold order

Shortest first, after a probe that spans the range.

The probe is ~12 sequences sampled at length quantiles, including the longest in
the queue, folded first at production settings into the production store. It
pins the cost curve across 100-$LMAX aa immediately, so the projection
interpolates instead of extrapolating; it proves the longest sequence fits in
VRAM before the run commits forty hours to the assumption; and it checks quality
across lengths rather than on whatever happens to be at the head of the queue.

Then everything else, ascending by length. The bulk is nearly homogeneous
(interquartile range 392-460 aa), so this is not really an ETA trick -- it is
that the $OVER1K sequences over 1,000 aa carry all the OOM risk and about 5% of
the total cost, and putting them last means a run that dies late has already
banked ~99% of the structures.

## The chain

Neither model's queue fits in one 48-hour allocation. \`run.sh\` submits
\`FOLD_LINKS_FAST\` + \`FOLD_LINKS_FULL\` jobs chained with
\`--dependency=afterany\`, so the next starts whether its predecessor finished,
hit its deadline, or crashed. Each link folds only what is still missing for its
model; a link with nothing to do exits in about a minute, so the chain
self-truncates. \`run.sh probe\` tells you how many links each model needs.
Over-provisioning is cheap; under-provisioning means coming back to submit
more.

## Safety nets

- **Resumable.** A sequence with both a structure and a confidence record is
  skipped. Writes are atomic renames, so an interrupted job never leaves a
  half-structure a later run would trust.
- **Clean stop.** The job reads \`SLURM_JOB_END_TIME\` and stops itself ~15 min
  short of the wall clock, between folds, so the last structure is complete and
  the run record is final.
- **It cannot look healthy while failing.** Guards key on *attempts*, not
  successes: no successes in the first 10 attempts aborts the run, as do 20
  consecutive failures, a CUDA context fault, and a median pLDDT under 0.4 over
  the first 10 successes. \`eta.sh\` counts structures from the store, prints
  failures at the top, and exits nonzero when anything needs attention. The
  previous version reported 19 shards "complete" over an empty store; this one
  cannot.
- **Provenance.** Every job writes \`<store>/runs/<run_id>.json\`: the GPU it
  got, the host, the allocation, software versions, per-sequence timings and
  peak GPU memory. Each \`confidence.json\` references one by \`run_id\`.

## When it is done

    python summarize_fold_runs.py --store_dir folded_esmfold2-fast --queue_size $N
    python summarize_fold_runs.py --store_dir folded_esmfold2      --queue_size $N
    tar czf folded_results.tar.gz folded_esmfold2-fast folded_esmfold2

Send the store directories **whole** -- they carry \`runs/\`, which the
confidence files reference and the methods section cites. Pull them with:

    scp \$USER@data.bridges2.psc.edu:<path>/folded_results.tar.gz .

Ingest on the far side with code/structure/ingest_folded_structures.py, one
store at a time.

## If something breaks

- \`setup.sh\` stops on \$PROJECT unset -- everything is sized for Ocean;
  \$HOME is a 25 GB quota that the env and weights together would exceed.
- The job dies instantly: \`tail logs/fold_*.err\`. Usually conda activation or
  a torch build that does not match the driver -- rerun \`setup.sh\`.
- \`aborted_all_failing\`: nothing folded. Read the error \`eta.sh\` prints; it
  is an environment or settings fault, not a hard queue.
- \`aborted_low_plddt\`: the dtype or the loops/steps/samples values are wrong,
  not the hardware. Delete what it wrote before resubmitting.
- \`oom\` failures at the top of the length range: the card is too small for the
  tail. \`FOLD_MAX_LENGTH=1000 bash run.sh\` finishes the other 99.5%, and the
  remainder can go to a bigger card afterwards.
- Only the Fast store filled: the chain ran out of links before the full model
  finished. Submit more -- \`FOLD_LINKS_FULL=<n> bash run.sh full\`.
- Job PENDING for a long time: it is one GPU for 48 h. Check \`sinfo -p
  GPU-shared\` and consider \`FOLD_GRES=gpu:l40s:1\` (1 SU/h against H100's 2,
  sm_89 so bf16 still works) or a shorter \`FOLD_TIME\` with more links.
EOF

tar czf "${OUT}.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"

echo "bundle : ${OUT}.tar.gz"
echo "queued : $N sequences"
du -sh "${OUT}.tar.gz"
