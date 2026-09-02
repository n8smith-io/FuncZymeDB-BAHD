# Methods — Structures

## Purpose

Retrieves and organizes protein structures for database enzymes, producing the
structure-annotated database used for ESM3 structure-aware features.

## Scripts

- `build_structure_database.py` — downloads PDB or AlphaFold structures for each
  enzyme with a `fasta_id`, writes one subfolder per `fasta_id`, and annotates
  each enzyme entry with a `structure_files` list. Emits
  `BAHDv8.pfam.og.struct.json`.
- `update_database_with_structures.py` — offline bridge that copies existing
  structure annotations from a previously annotated database into a rebuilt one,
  so an OG/database update does not force re-downloading structures.
- `get_fasta_no_struct_seqs.py` — extracts sequences still lacking structures.
- `place_structures_in_directory.py` — organizes structure files into the
  expected directory layout.
- `split_fasta_sequences.sh` — splits FASTA files for batched structure work.

### ESMFold2 folding (content-addressed)

- `seq_hash.py` — the one definition of the structure store's key: sha256 of the
  uppercased, ungapped sequence. Stdlib-only, because it is imported from both
  `fz` and `esmfold2` and travels to the remote GPU host in the fold bundle.
- `build_fold_manifest.py` — collapses the input FASTAs to the unique set needing
  folds, skips anything already in the store, and writes the
  `fasta_id -> hash` manifest. On BAHDv8 this is 9,234 records → 9,055 unique.
- `fold_esmfold2.py` — folds a queue into the store on one GPU, serially.
  Resumable, writes `structure.pdb` + `confidence.json` per hash, and a run
  record to `<store>/runs/<run_id>.json` holding the hardware, the software
  versions, the Slurm allocation and every timing the run produced; each
  `confidence.json` carries the `run_id` that points back at it. Folds a
  length-spanning **probe** first, then the rest ascending by length — see
  *Fold order and projection* below. Guards key on *attempts*, not successes,
  so a run in which everything fails aborts in ten folds instead of running to
  a nominally complete end over an empty store.
- `fold_eta.py` — read-only, stdlib-only progress report. Counts folded
  structures from the store itself, prints failures and their error messages at
  the top, names every terminal status explicitly (an unrecognised one is a
  problem, not a success), flags records that have stopped being updated as dead
  rather than late, and exits nonzero when anything needs attention. Travels in
  the fold bundle.
- `make_fold_bundle.sh` — packs a self-contained job for a remote GPU host, and
  generates the bundle's `README.md` with the queue's measured length
  distribution, so the numbers that justify the fold order cannot drift from the
  queue actually shipped. Transfers use Bridges-2's data transfer node,
  `data.bridges2.psc.edu`, not the login node.
  Generated transfer bundles live under `data/structure/`, alongside the queue
  and fold store; `scratch/` is not part of this production workflow.
- `bridges2_fold.slurm` — one Slurm job for PSC Bridges-2 (GPU-shared, 1 GPU).
  Submit through `bridges2_run.sh` rather than by hand. Submit from *inside* the
  bundle directory: Slurm opens the relative `logs/` output paths before the job
  script runs, and resolves the bundle from `SLURM_SUBMIT_DIR` because the script
  itself executes from the node spool. `FOLD_LOOPS` / `FOLD_STEPS` /
  `FOLD_SAMPLES` override the quality dial, `FOLD_STORE` redirects the store,
  `FOLD_MAX_LENGTH` defers the long tail, `FOLD_GRES` picks a different card.
- `bridges2_run.sh` — `run.sh probe` folds ~12 length-spanning sequences per
  model in a two-hour allocation and prices each queue from the measured curve;
  `run.sh` submits both models as one chain of `--dependency=afterany` links,
  because neither queue fits in one 48-hour allocation and the store makes
  resumption free.

  **Both models are folded, in sequence on one GPU: `biohub/ESMFold2-Fast` into
  `folded_esmfold2-fast/`, then `biohub/ESMFold2` into `folded_esmfold2/`.**
  Separate stores are forced by the key: the store is addressed by sequence hash
  with no model in the path, so a shared store would make the second model skip
  everything the first folded. Fast runs first because it is the cheaper way to
  establish that the pipeline works end to end — weights, dtype, quality, VRAM
  on the long tail, and the return trip — and because a complete Fast store is a
  usable fallback if the full model's chain is interrupted. Running them in
  sequence rather than concurrently costs nothing in SUs, since GPU-shared bills
  per GPU-hour either way.
- `ingest_folded_structures.py` — merges returned folds and annotates
  `structure_files`; supersedes `place_structures_in_directory.py`. The current
  integrity check verifies that the directory hash agrees with `confidence.json`
  and that its reported length agrees with the manifest. It does **not** yet
  reconstruct and hash the residue sequence from the returned PDB, so this must
  not be described as independent re-hashing of every incoming structure.
- `summarize_fold_runs.py` — collapses `<store>/runs/*.json` into the compute
  table below: hardware per run, seconds per sequence and per residue, peak GPU
  memory against length, failures, and the GPU-hours implied for the full queue.
  Stdlib-only, so it also runs on the remote host before results are shipped
  back. `--csv` emits one row per fold for plotting time against length.
- `esmfold2.yaml` — the folding env, the one documented exception to the
  single-`fz` rule (see `code/conventions.md`).

## Folding settings

Measured 2026-08-03 on CPU with ESMFold2-Fast; these are the settings the
pipeline defaults to, and the reasons are not cosmetic:

- `num_diffusion_samples=1`. The config default is **32**, i.e. 32 structures per
  sequence. Dropping to 1 took a 76 aa fold from 82.8 s to 25.9 s while also
  raising loops 1→3 and steps 10→50.
- `num_loops=3`, `num_sampling_steps=50` (the model card's values). At 1/10 a
  76 aa fold scored pLDDT 0.241; at 3/50, 0.821. The cheap settings do not buy a
  cheaper answer, they buy an unusable one.
- `dtype=float32`, on GPU as well as CPU. **This was checked on the target
  hardware and the expectation was wrong.** The reasoning had been that since the
  checkpoint's LM tower is bf16 and sm_80+ has the bf16 path, bf16 would be both
  more faithful and faster, and fp32 was merely a CPU workaround. It is not: the
  checkpoint is *mixed*, bf16 tower and fp32 elsewhere, so `.to(bfloat16)` casts
  the fp32 side down, `infer_protein` then builds tensors internally at torch's
  default fp32, and the next matmul raises `mat1 and mat2 must have the same
  dtype, but got Float and BFloat16`. Measured on an H100-80 (job 43011811,
  2026-08-05): **10 of 10 folds failed, 0 structures written.** An earlier
  32-task array had been failing identically on every sequence, which is what
  produced a run reporting itself complete over an empty store.

  Casting *up* to fp32 agrees with those internally-created tensors and is the
  only configuration with a successful fold behind it (pLDDT 0.821 at 3/50).
  It costs ~26 GB of weights at 6.53 B parameters — comfortable on an 80 GB
  H100, and the binding constraint on a 48 GB L40S or a 32 GB V100. The
  untested third option is to not cast at all and keep the checkpoint's native
  mix, which is what the model card's `.cuda()` example does; that is the thing
  to try if fp32 throughput proves inadequate, and it needs its own probe.
  Do not restore bf16 without a probe that folds successfully at it.

Folding runs on GPU. A 442 aa sequence at the *floor* settings took 616 s on 16
CPU threads here — 1,550 h serial for the queue at quality that would be thrown
away — so CPU folding of the full set is not a viable option.

These are CPU numbers from one host, kept because they are what justified the
settings; they are not the production cost, which is whatever the run records
say.

**Decision, 2026-08-04: production folding uses the model card's recommended
3 loops / 50 sampling steps / 1 diffusion sample, and no sampling-step sweep was
run.** A sweep was considered — diffusion cost is roughly linear in steps, and
only the 1/10 and 3/50 corners have ever been timed, so a cheaper setting might
exist. It was not pursued, for two reasons. First, the recommended settings are
defensible without argument, whereas a swept-down setting invites the question
of what was given up, which would then need answering with a structure-quality
comparison that costs more than the GPU-hours it saves. Second, the measured CPU
timings suggest the ESMC trunk, not the diffusion loop, dominates the forward
pass: raising loops 1→3 and steps 10→50 together cost roughly 3× on a 76 aa
sequence rather than the ~15× a diffusion-bound cost model predicts, so the
saving available from fewer steps is smaller than linear scaling implies. The
override environment variables remain in `bridges2_fold.slurm` for diagnosis,
not for tuning mid-run.

## Fold order and projection

The queue is 9,055 sequences and 3,730,469 residues, and its length distribution
is narrow: p25 392 aa, median 442, p75 460, p90 479. Only 510 sequences exceed
500 aa, 46 exceed 1,000, and the maximum is 3,703.

Two consequences follow, and they pull in different directions.

**The bulk is homogeneous, so the fold order barely affects ETA precision.** A
per-sequence rate measured over any few dozen sequences in the 392–460 aa band
describes the rest of that band well. Ordering was not adopted for projection
accuracy.

**The tail is where both the risk and the model error live.** Fold cost is
superlinear in length — the pair track scales with the square — so a rate fitted
only to the bulk prices the 3,703 aa outlier as if it were about eight 440 aa
folds, when it is far more. The 46 sequences over 1,000 aa are 0.5% of the queue
but roughly 5% of the total cost by that measure, and they carry essentially all
of the OOM risk.

So the run does two things. It folds a **probe** of ~12 sequences sampled at
length quantiles spanning 100–3,703 aa, at production settings and into the
production store, before anything else. That anchors a least-squares
`seconds ≈ a + b·L + c·L²` fit across the whole range, so the projection
interpolates rather than extrapolates and is worth believing within the first
minutes; it measures peak VRAM on the largest sequence in the queue before the
run commits tens of hours to the assumption that it fits; and it checks pLDDT
across lengths rather than on whichever sequences happen to be first. Then it
folds **everything else ascending by length**, which puts the OOM-prone tail
last, so a run that dies late has already banked ~99% of the structures and a
partial store is a complete set of short structures rather than a random half.

The projection is computed against the exact list of remaining sequences — their
lengths are known, so the only estimated quantity is the cost curve. Where the
fit is degenerate (too few folds, or too little spread) the run falls back to a
flat per-residue rate and records which basis it used, because a linear rate is
honest about the bulk and optimistic about the tail.

## Compute environment

Folding runs on PSC Bridges-2 under an NSF ACCESS allocation. Both the Regular
Memory (RM) and GPU partitions are available to this project; the relevant node
types are:

| partition | nodes | accelerator | VRAM | host CPU | RAM | interconnect |
|---|---|---|---|---|---|---|
| GPU | 10 | 8× NVIDIA H100-80GB SXM5 | 80 GB/GPU | 2× Xeon 8470 (52c) | 2,048 GB | NVLink |
| GPU | 3 | 8× NVIDIA L40S-48GB | 48 GB/GPU | 2× Xeon 6740E (96c) | 1,024 GB | PCIe |
| GPU | 24 | 8× Tesla V100-32GB SXM2 | 32 GB/GPU | 2× Xeon Gold 6248 (40c) | 512 GB | NVLink |
| GPU | 9 | 8× V100-16GB | 16 GB/GPU | 2× Xeon Gold 6148 (40c) | 192 GB | PCIe |
| GPU | 1 | 16× Volta V100-32GB | 32 GB/GPU | 2× Xeon Platinum 8168 (48c) | 1.5 TB | NVLink |
| RM | 488 | — | — | 2× AMD EPYC 7742 (128c) | 256 GB | HDR-200 IB |
| RM | 16 | — | — | 2× AMD EPYC 7742 (128c) | 512 GB | HDR-200 IB |
| EM | 4 | — | — | 4× Xeon Platinum 8260M (96c) | 4 TB | HDR-200 IB |

Three consequences worth stating rather than leaving implicit:

- **The GPU generation is the dominant cost variable, not the settings.** V100
  is Volta (sm_70): no bf16, no TF32. This job runs fp32 diffusion, so on a V100
  it gets no tensor-core path; on H100 (sm_90) it does. `bridges2_fold.slurm`
  defaults to `gpu:v100-32:1` because that is the largest pool, and the GRES is
  overridable at submit time for exactly this reason.
- **The charge rate is not flat, so speed and cost are different questions.**
  Per the Bridges-2 user guide, an H100 GPU-hour bills 2 SUs where V100 and L40S
  bill 1 SU. H100 is therefore only the cheaper card if it is more than 2×
  faster, which is a measurement rather than an assumption — hence the timing
  run in the bundle's checklist. The L40S (sm_89) is the interesting middle: it
  has the bf16 and TF32 paths V100 lacks at V100's price, against only 3 nodes
  of it. Cost claims in this project are stated as measured seconds × published
  rate, and both halves are recorded. The production submission asks for an
  H100, but with a single serial job the card's queue depth matters as much as
  its speed: one long job waits for one free GPU, and `FOLD_GRES=gpu:l40s:1`
  trades ~sm_89 throughput for half the SU rate if the H100 queue is long.
- **RM is not a fallback for folding.** A 442 aa sequence at the *floor* quality
  settings took 616 s on 16 CPU threads locally. CPU folding of the queue is a
  multi-month job at a quality that would be discarded, so the CPU partition is
  used for the MMseqs2, Foldseek/3Di and embedding-glue stages only.
- **The 32 GB cards constrain the tail, not the body.** The queue is 9,055
  sequences, median 442 aa, p95 508 aa, with 46 sequences over 1,000 aa and a
  maximum of 3,703 aa. Peak GPU memory per sequence is recorded, so the length
  at which a card runs out is a measured number, and the probe measures it in
  the first minutes by folding the 3,703 aa maximum before anything else.
  `FOLD_MAX_LENGTH` defers the tail to a larger card rather than spending the
  allocation failing on it.

### Timing is recorded, not recalled

Every fold task writes `<store>/runs/<run_id>.json` containing the GPU it was
actually assigned (name, VRAM, compute capability, driver, bf16/TF32 support),
the host CPU and RAM, the Slurm job/partition/account, the torch and
transformers versions, the fold settings, and timings for each phase: torch
import, model import, model load onto the device, per-sequence inference, PDB
serialisation, model unload, and total wall clock. Per sequence it records the
inference seconds and the peak GPU memory. Every `confidence.json` carries the
`run_id`, so any single structure resolves to the machine and settings that
produced it. The Slurm `.out` file repeats the hardware header in human-readable
form.

`summarize_fold_runs.py` collapses these into a citable table. Any statement
about how long folding takes, what it costs in GPU-hours, or whether the
approach scales should be generated from that table and dated, so a reviewer
asking about feasibility gets the run's numbers rather than an estimate.

Model load is timed separately from folding because it is not negligible: the
6.53 B-parameter checkpoint took **769 s** to load onto the CPU host on
2026-08-04, against 22.2 s to fold a 100 aa sequence at 1 loop / 10 steps. It
will be far quicker on a GPU node with a warm HuggingFace cache, but it is a
per-job cost, so many short jobs pay it many times. This is one of the reasons
the queue is folded by a single long serial run rather than an array — the other
being that GPU-shared bills per GPU-hour, so an array never reduced the charge,
only the wall clock, and only if the slots it assumed actually existed. Quote
per-sequence costs as inference time with the load stated alongside rather than
amortised into it.

The current `--min_plddt` ingest option filters whole structures by mean pLDDT.
It does not implement the revision plan's residue-level masking of low-confidence
regions before Foldseek/3Di generation; that remains a separate required step.

### Landed structure QC and Foldseek comparison

The returned 2026-08-06 bundle contains 9,052/9,055 full-model folds and
9,053/9,055 Fast folds. All 337 characterized enzymes are present in the full
store. `audit_folded_structures.py` independently reconstructs each PDB sequence
from CA records and checks it against the characterized FASTA, fold manifest and
confidence-vector length; all 337 pass. It writes
`data/structure/characterized_structure_qc.{tsv,json}` and fixes the
residue-confidence threshold at pLDDT 0.70 before activity labels are used.

`foldseek_similarity.py` consumes that QC population without copying the
content-addressed store. Foldseek masks residues below the frozen B-factor/
pLDDT threshold during structure database construction and performs exhaustive
3Di-only alignment with the cluster-maintained CPU build
`/programs/foldseek-10/foldseek`. The complete 337 × 337 matrix and exact tool
provenance are written to `data/structure/characterized_foldseek.{npz,json}`;
the raw ordered pairs are retained as `.tsv`.

## Reproducibility assumptions

- Structure retrieval is network-dependent (RCSB PDB and AlphaFold DB).
- Structure directories under `data/structure/` are large and untracked;
  `update_database_with_structures.py` exists specifically so they need not be
  refetched on every rebuild.

## TODO — move to fold-everything with ESMFold2

All structures will be folded locally with ESMFold2 rather than retrieved, which
makes two changes worth doing together. Neither is started; the retrieval path
above is still what runs today.

1. **Content-address the structure store by sequence hash.** A structure is a
   function of the sequence, not of the `fasta_id`, but the store is currently
   keyed by `fasta_id` (one subfolder each). That means a renamed enzyme, a
   version bump, or the characterized/uncharacterized split all cause the same
   residues to be folded again — concretely,
   `code/ml/prediction/00_fetch_structures.py` keeps `unchar_structures/`
   separate from `BAHDv8_structures/`, so an uncharacterized sequence that later
   becomes characterized is folded twice. Key the store on a hash of the
   uppercased, ungapped sequence and keep a `fasta_id -> hash` manifest, so
   folding survives renames and both stages share one store. This is the same
   cache-first, delta-only pattern as `--seq_cache` in
   `code/database/build_enz_cpd_seq_database.py`, and
   `update_database_with_structures.py` is a hand-rolled version of it that keys
   on the wrong thing.

2. **Retire the retrieval machinery.** Roughly 700 of the ~1000 lines in
   `build_structure_database.py` are UniProt ID mapping, UniParc traversal,
   UniProt BLAST, PDB cross-reference lookup, and AlphaFold DB download. Once
   folding is the only source these become dead code and should be deleted, not
   carried. What remains is already a complete fold-and-place pipeline:
   `get_fasta_no_struct_seqs.py` (what still needs folding) ->
   `split_fasta_sequences.sh` (batching) -> `place_structures_in_directory.py`
   (ingest and annotate `structure_files`). `place_structures_in_directory.py`
   currently expects AlphaFold's output layout and will need to match whatever
   directory shape ESMFold2 emits.

Structure work stays its own pipeline stage rather than folding into the
enzyme/compound build: `fasta_id`s are not final until after Pfam filtering and
duplicate merging, so folding at build time would fold sequences that are later
dropped, and would tie a two-minute idempotent step to a multi-hour GPU one.

## Methods language

> Experimentally determined structures were retrieved from the PDB where
> available, and predicted structures were otherwise obtained from the AlphaFold
> Protein Structure Database. Each enzyme record was annotated with its
> associated structure files.
