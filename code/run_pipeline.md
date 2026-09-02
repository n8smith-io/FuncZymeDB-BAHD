# Pipeline Rerun Guide

Run from the repository root. All paths are relative. Conda environment: `fz`.
The commands and filenames below reproduce the FZ-BAHD implementation; a new
enzyme family should retain the stage interfaces while replacing
family-specific inputs, labels, and membership criteria.

## Regenerating every reported artifact

To reproduce the complete reported evaluation rather than one stage, use the queue
rather than the individual commands below:

```bash
conda activate fz
code/utils/run_detached.sh regenerate bash code/regenerate_all.sh
tail -f data/logs/regenerate.*.log
```

`code/regenerate_all.sh` runs the orthology mapping evaluation, the sparsity and
OG-bounding analysis, every classifier arm, the baselines, the paired intervals
and the figures, ordered cheapest-and-most-load-bearing first and resumable
stage by stage. It reuses the embedding caches, the ESMFold2 fold store and the
Foldseek matrix as they stand; it never re-folds or re-embeds.

It exists because the results produced before 2026-08-07 came from a harness
that calibrated each node on the same out-of-fold rows it then scored. Those are
retired to `archive/results_pre_charter_regeneration_2026-08-07/`, whose README
records the marker that identifies a pre-charter artifact
(`y_calibrated_complete` in place of `y_report`). The queue's resume guard
checks that marker, so it will not mistake a retired run for a current one.

The sections below remain the reference for rerunning a single stage.

---

The database is built as a chain of JSON snapshots, each stage adding one layer
of annotation:

```
BAHDv8.json -> .pfam.json -> .pfam.og.json
```

`.pfam.og.json` supersedes `.pfam.json` rather than sitting beside it. It is the
same schema over the same 430 enzyme records, with
`orthology_data.orthologous_group` filled in for the 337 characterized enzymes;
`compounds` and `reactions` are byte-identical between the two. Downstream work
reads `.pfam.og.json`. A config still names it twice — once as `db` for enzyme
rows and labels, once as `og_db` for the reference-anchored orthogroups behind
the charter §7 leakage-control grouping — because the harness loads those
through separate entry points, but both now point at the current snapshot.

Reading `.pfam.json` downstream is not wrong in its numbers, since the label
space is identical, but it records a superseded content hash in the manifest and
leaves every enzyme's orthogroup as `NA`.

`.pfam.og.struct.json` belongs to the earlier structure approach, in which
AlphaFold/PDB models were retrieved per `fasta_id` and recorded on each enzyme
entry (step 4). Structures now come from ESMFold2 folding into a
content-addressed store keyed by sequence hash (step 4b), which the structural
arms read directly through the QC manifest — not through the enzyme database.
The two are not interchangeable: the retrieved and folded sets differ in
membership, provenance and per-residue confidence. Do not treat a `.struct.json`
built from retrieval as the input to the ESMFold2-based comparisons.

---

## 0. Environment

```bash
conda activate fz
```

No secret is needed: the ESM3-open and ESMC weights are public. An optional
repo-root `.env` carries host-specific overrides (tool paths, cache locations)
and is loaded automatically by `code/utils/env.py` — scripts call
`load_project_env()` themselves, so there is nothing to source by hand. See
`.env.example`.

---

## 1. Build the enzyme / compound / sequence database

Reads the curated activity and compound tables, fetches sequences from NCBI, and
merges manually curated sequences.

Before building, every record's declared `KINGDOM` is cross-referenced against the
clade columns of `--species_lineages`; a species whose lineage contradicts its
declared kingdom (or that is missing from the lineage table entirely) aborts the
run. Missing or repeated activity `INDEX` values also abort before any record is
ingested. Use `--skip_kingdom_check` to bypass only the lineage check.

`--seq_cache` reuses sequences from a previous build's FASTA, matched first on
`enzyme_id` and then on the `GENBANK_PROT` accession — the accession is the
stable half, since `ENZYME_COMMON_NAME` is hand-edited in the activity table, so
an enzyme renamed since the cached build still hits. `--fetch_seqs` then queries
NCBI only for what the cache did not cover. Against the recovered v7 FASTA this
covers 345 of 430 enzymes; of the remainder, 48 have no `GENBANK_PROT` accession
at all and were never fetchable. Cache hit/miss counts are recorded in the
`log.build_database` block of the output JSON.

When rebuilding over an existing snapshot, `--npclassifier_cache_db` avoids
re-querying unchanged structures and `--enzyme_cache_db` restores fasta aliases
that are intentionally absent from the deduplicated FASTA. Both inputs are read
before the output JSON is replaced, so the existing output path can be supplied.

```bash
python code/database/build_enz_cpd_seq_database.py \
  --compound_file data/database/BAHDv8_compound_data.tsv \
  --activity_file data/database/BAHDv8_activity_data.tsv \
  --species_lineages data/orthology/BAHDv8_species_lineages.tsv \
  --output_db data/database/BAHDv8.json \
  --output_fasta data/database/BAHDv8.fa \
  --person NS \
  --seq_cache data/database/BAHDv7_seq_cache.fa \
  --npclassifier_cache_db data/database/BAHDv8.json \
  --enzyme_cache_db data/database/BAHDv8.json \
  --fetch_seqs --ncbi_email <email> --seq_db protein \
  --manual_fasta data/database/BAHDv8_manual_seqs.fa \
  --merge_seqs --merge_log data/database/BAHDv8_seq_merge.log
```

`BAHDv7_seq_cache.fa` is the recovered v7 build output, named for the version it
came from so it is clear an older build is seeding the current one. On the next
rebuild, pass the v8 FASTA instead.

For small, approval-driven repairs use the incremental updater instead of a full
rebuild:

```bash
python code/database/update_enz_cpd_db_from_tsv.py --help
```

---

## 2. Protein-family membership

This stage defines which sequences belong to the protein family being modeled.
The end user may use a suitable Pfam model, a custom HMM profile, or another
documented family-boundary method, provided it emits a filtered database and
FASTA with stable identifiers for the downstream stages.

The FZ-BAHD example uses an `hmmsearch` table for PF02458 at the Pfam gathering
threshold. Sequences failing the GA cutoff are dropped from the filtered FASTA.
Generate the table first—`--cut_ga` makes this BAHD membership call
reproducible without a hand-tuned score cutoff:

```bash
hmmsearch --tblout data/prot_fam_membership/BAHDv8_PF02458_hits.cut_ga.tbl --cut_ga --cpu 8 \
  /NFS4/storage/0_databases/2_protein/1_PFAM/PF02458_bahd.hmm \
  data/database/BAHDv8.fa
```

Then annotate and filter:

```bash
python code/prot_fam_membership/annotate_database_pfam.py \
  --hmm data/prot_fam_membership/BAHDv8_PF02458_hits.cut_ga.tbl \
  --enz_db data/database/BAHDv8.json \
  --output_db data/database/BAHDv8.pfam.json \
  --fasta data/database/BAHDv8.fa \
  --output_fasta data/database/BAHDv8.pfam.fa \
  --person NS
```

---

## 3. Orthology assignment

Consumes the curated orthogroup and lineage tables plus the reference-proteome
FASTA (all tracked). The best-hit search now runs inside the build rather than
being supplied as a precomputed BLAST table, so the parameters that produced the
assignments are recorded in the output's log block. MMseqs2 is the default
backend and its parameters come from `code/ml/similarity.py` — see
`code/orthology/methods.md`.

```bash
python code/orthology/build_orthology_database.py \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --unchar_fasta data/orthology/unchar_BAHD.fa \
  --char_fasta data/database/BAHDv8.pfam.fa \
  --lineages data/orthology/BAHDv8_species_lineages.tsv \
  --enz_db data/database/BAHDv8.pfam.json \
  --output_orthology_db data/orthology/BAHDv8_OG.json \
  --output_enz_db data/database/BAHDv8.pfam.og.json \
  --assignment_tsv results/orthology/BAHDv8_og_assignment.tsv \
  --threads 16 --person NS
```

Then compute mean within-orthogroup percent identity and annotate the OG
database with it. The identity comes from `code/ml/similarity.py`, the single
pinned definition, so it is comparable with every other identity in the paper.

```bash
python code/phylo/og_clade_analysis.py \
  --og-json data/orthology/BAHDv8_OG.json \
  --char-fasta data/database/BAHDv8.pfam.fa \
  --unchar-fasta data/orthology/unchar_BAHD.fa \
  --og-out data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
  --provenance-out data/phylo/iTOL_tree_annotation/BAHDv8_pid_provenance.json

python code/orthology/pid_annotate_og_db.py \
  --og_pid_tsv data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
  --og_json data/orthology/BAHDv8_OG.json \
  --person NS
```

Add `--og-clade-map` and `--clade-out` once the v8 clade map exists to emit the
clade-level table as well; the OG table does not depend on it.

Each mean is over pairs whose alignment cleared the pinned coverage floor —
`possible_pairs_*` beside `pair_count_*` shows how many were excluded. Figures
built on a pre-revision `*_og_pid.tsv` are not comparable and must be redrawn.

### 3a. BLAST → MMseqs2 concordance (plan 0.5)

Run before trusting the switch. Writes per-arm assignment rates, agreement on
two denominators, and a disagreement table.

```bash
python code/orthology/concordance.py \
  --query_fasta data/database/BAHDv8.pfam.fa \
  --target_fasta data/orthology/unchar_BAHD.fa \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --output_dir results/orthology/concordance_char \
  --threads 16 --person NS
```

`--self_map` scores each backend against OrthoFinder's own assignment over all
8,897 reference proteins with self-hits excluded, rather than measuring two
backends against each other. The original backend-switch decision was closed on
the characterized-arm result, but the evaluation design now requires the
MMseqs2 self-map as a direct check of reference-anchored OG recovery. Run and
report the MMseqs2-versus-OrthoFinder arm before final transfer interpretation;
the BLAST arm remains historical concordance only.

### 3b. Charter sparsity and OG-bounding evaluation

This is the reviewer-facing transfer analysis. It searches characterized
sequences against one another once, then reuses that exact hit table for the
unbounded and OG-bounded arms. Controlled same-OG occupancies, deployment-like
global thinning, reference-anchored versus characterized-relay placement,
direct per-level labels, operational best/union readouts, and paired OG-level
bootstrap intervals are produced in one auditable output directory.

```bash
python code/orthology/sparsity_evaluation.py \
  --enz-db data/database/BAHDv8.pfam.og.json \
  --fasta data/database/BAHDv8.pfam.fa \
  --reference-fasta data/orthology/unchar_BAHD.fa \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --assignment-tsv results/orthology/BAHDv8_og_assignment.tsv \
  --og-json data/orthology/BAHDv8_OG.json \
  --output-dir results/orthology/sparsity \
  --occupancies 0,1,2,3,5,all \
  --global-fractions 0.25,0.5,0.75 \
  --n-replicates 100 --n-group-boot 1000 \
  --threads 16 --person NS
```

`--assignment-tsv` reuses the evidence-bearing q→reference assignment table
from step 3. Omit it to rerun that search; `--og-json` is then still useful as a
historical snapshot-concordance check. The event table is gzip-compressed and
the continuous and operational score matrices are stored in NPZ form. Tables
created before `qcov`/`tcov` were added are rejected; rerun step 3 or omit the
argument rather than reporting blank alignment-coverage strata. Exact sequence
aliases are collapsed and their labels unioned before masking, so the event
count is the number of unique characterized sequences rather than database
rows.

`bootstrap_support.py` remains available only to regenerate the legacy web-tool
support table. Its pooled acceptor output is not a charter endpoint.

---

## 3c. Phylogeny

Aligns the Pfam-passing sequences plus the curated assay sequences and infers
the tree. Long-running (~1.5 h), so launch it detached; it survives the
terminal and the SSH session.

```bash
setsid nohup bash code/phylo/build_tree.sh \
  > data/phylo/BAHDv8_XYchar/build_tree.log 2>&1 < /dev/null &

tail -f data/phylo/BAHDv8_XYchar/build_tree.log
```

Produces `BAHDv8_XYchar.pfam.msa.fa.contree` — the bootstrap consensus tree that
step 10's iTOL annotation consumes — alongside IQ-TREE's own report and log, and
a `BAHDv8_tree_provenance.json` written only on success.

The clade map that `og_clade_analysis.py --clade-out` and plan 1.2 both need is
derived from this tree via `itol_tree_annotation.py --og-to-clade-out`, so it
cannot be produced until this step finishes.

---

## 4. Structure annotation

Downloads AlphaFold/PDB structures per `fasta_id` and records them on each
enzyme entry.

```bash
python code/structure/build_structure_database.py \
  --enz_db data/database/BAHDv8.pfam.og.json \
  --output_enz_db data/database/BAHDv8.pfam.og.struct.json \
  --fasta_file data/database/BAHDv8.pfam.fa \
  --structures_dir data/structure/BAHDv8_structures \
  --person NS
```

To carry existing structure annotations onto a rebuilt database without
re-downloading, use `code/structure/update_database_with_structures.py`.

### 4b. ESMFold2 folding (content-addressed)

Folding replaces retrieval. The store is keyed by a hash of the sequence rather
than by `fasta_id`, so a rename, a version bump, or the
characterized/uncharacterized split no longer causes the same residues to be
folded twice. Build the queue:

```bash
python code/structure/build_fold_manifest.py \
--fasta data/database/BAHDv8.pfam.fa \
--fasta data/orthology/unchar_BAHD.fa \
--store_dir data/structure/folded \
--out_fasta data/structure/fold_queue.fa \
--out_manifest data/structure/fold_manifest.json
```

On BAHDv8 this collapses 9,234 records to 9,055 unique sequences. Folding runs
on GPU — a 442 aa sequence took 616 s on 16 CPU threads at settings whose output
is too low-confidence to keep, so CPU is not an option for the full set. Pack the
job for a remote GPU allocation:

```bash
bash code/structure/make_fold_bundle.sh \
data/structure/fold_queue.fa \
data/structure/fold_bundle
```

Copy `data/structure/fold_bundle.tar.gz` to the GPU host, create the env from the
bundled `esmfold2.yaml` (switching the torch line to the CUDA build), then submit
`bridges2_fold.slurm` — a short `FOLD_LIMIT` run first to measure seconds per
sequence and size the array. Bring back `folded/` and merge:

```bash
python code/structure/ingest_folded_structures.py \
--incoming data/structure/fold_bundle/folded \
--store_dir data/structure/folded \
--manifest data/structure/fold_manifest.json \
--enzyme_db data/database/BAHDv8.pfam.og.json \
--output_enz_db data/database/BAHDv8.pfam.og.struct.json \
--min_plddt 0.7
```

Merging is content-addressed and therefore idempotent and order-independent;
every incoming entry is re-hashed before it is accepted. Folding runs in the
`esmfold2` env, not `fz` — see `code/conventions.md`.

---

## 5. Cache ESM features

Structure and function-logit caches feed all classifier training.

```bash
python code/ml/cache_func_logits.py --db data/database/BAHDv8.pfam.og.struct.json ...
python code/ml/cache_struc_embeddings.py --db data/database/BAHDv8.pfam.og.struct.json ...
```

---

## 6. Train the function classifier

Starts a new timestamped run under `data/ml/results/v12/<run_name>/`.

```bash
python code/ml/train_function_classifier.py \
  --stage all \
  --func_logit_cache data/ml/cache_func_logits.pt \
  --struc_embed_cache data/ml/cache_struc_embeddings.pt \
  --fasta_file data/database/BAHDv8.pfam.fa \
  --results_dir data/ml/results \
  --primary_variant esm3_func_logit_struc_step10 \
  --variant_options primary \
  --battery_modes concat,esm3_struc_embed,func_logit,esmc_seq_embed \
  --acceptor_label_types class,superclass,pathway \
  --identity_thresholds 100,95,90,80,70 \
  --params_key primary_concat
```

Then aggregate:

```bash
python code/ml/aggregate_summary.py --run_name <run_name>
```

---

## 7. FuncPred-AI inference (numbered pipeline)

`code/ml/prediction/` is a numbered pipeline; run the steps in order.

```bash
# 00 - fetch structures for characterized + novel uncharacterized sequences
python code/ml/prediction/00_fetch_structures.py \
  --char_fasta data/database/BAHDv8.pfam.fa \
  --unchar_fasta data/orthology/unchar_BAHD.fa \
  --enzyme_db data/database/BAHDv8.pfam.og.struct.json \
  --species_lineages data/orthology/BAHDv8_species_lineages.tsv \
  --structures_dir data/structure/BAHDv8_structures \
  --funcpred_structures_dir data/structure/unchar_structures \
  --species_file data/ml/prediction_species.txt \
  --retrieval_scope selected --resolution_order uniprot_first \
  --ncbi_email <email> --person NS

# 01 - generate the pooled feature cache
python code/ml/prediction/01_generate_features.py \
  --fasta data/orthology/unchar_BAHD.fa \
  --battery_modes esmc_seq_embed \
  --feature_cache data/ml/prediction/unchar_BAHD_features.pt \
  --person NS

# 02 - apply pickled model bundles
python code/ml/prediction/02_run_pickled_models.py \
  --feature_cache data/ml/prediction/unchar_BAHD_features.pt \
  --pickled_models_dir data/ml/results/v12/<run_name>/pickled_models \
  --output_tsv data/ml/prediction/unchar_BAHD_predictions.tsv \
  --species_summary_tsv data/ml/prediction/unchar_BAHD_predictions.species_summary.tsv \
  --species_file data/ml/prediction_species.txt \
  --person NS
```

---

## 8. End-user prediction entry points

`code/funcpred/` wraps the trained models for single-input use. Both write all
runtime files under `data/funcpred/{ai,og}/work/`.

```bash
python code/funcpred/FP_AI.py --family bahd --input <fasta> --device cuda
python code/funcpred/FP_OG.py --family bahd --input-type file --input <fasta>
```

`FP_OG` defaults to MMseqs2 and routes its search through
`code/orthology/og_assignment.py`, so an interactive query is assigned at exactly
the settings the orthology database was built with. Binary resolution follows
`code/ml/similarity.py` (`FZ_MMSEQS_BIN` → BioHPC build → `PATH`).

Its output carries `Bootstrap_Support_Union` and `Bootstrap_Support_Best_Hit`
from step 3b when that analysis has been run. A blank means the analysis is
absent; a null for an orthogroup means it was never scorable under masking and
must be shown as unsupported, not as zero.

---

## 9. Out-of-family evaluation

Characterizes FuncPred-AI score distributions on non-BAHD input, so the claim
that the framework requires PF02458 pre-assignment is backed by measurement
rather than assertion. Panel assembly and HMM verification are independent of the
models and already done; scoring waits on the retrained classifiers.

```bash
python code/ml/eval/fetch_out_of_family_seqs.py --help
python code/ml/eval/verify_out_of_family.py --help
python code/ml/eval/summarize_out_of_family_scores.py --help
```

Full commands, panel design, and the reproducibility caveat are in
`code/ml/eval/methods.md`.

---

## 10. Figures

Figure generation lives in `code/viz/`. Outputs are organized by producing
module and manuscript section under `results/figures/`.
Per `conventions.md`, prefer `.svg`, add `.pdf` for complex layouts, and treat
`.png` as preview only.
