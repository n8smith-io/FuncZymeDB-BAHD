# Methods — Orthology

## Purpose

Assigns each characterized BAHD sequence to an orthogroup, enriches orthogroups
with species and lineage information, propagates orthogroup membership onto the
enzyme database, and attaches a resampling-derived confidence value to each
orthogroup's annotation transfer.

This file is the release-facing methods authority for the orthology evaluation.
`sparsity_evaluation.py` implements the matched bounded/unbounded, direct
reference-versus-relay bounded routing, controlled-occupancy, global-thinning,
resolution-specific, and group-bootstrap design. `bootstrap_support.py`
predates the charter and remains only for the legacy web-tool support table.

## Curated inputs (tracked)

- `data/orthology/BAHD_orthogroups.tsv` — OrthoFinder orthogroup assignments over
  the 85 reference proteomes. Expensive to regenerate and consumed by nearly
  every downstream step, so it is tracked.
- `data/orthology/BAHDv8_species_lineages.tsv` — merged species lineages.
- `data/orthology/unchar_BAHD.fa` — the 8,897 reference-proteome BAHD sequences
  that the orthogroup table describes.

## What OrthoFinder does and does not cover

OrthoFinder is run externally over the reference proteomes; its output table is
a curated input, not something this pipeline regenerates. It places 8,703 of the
8,897 reference proteins into 526 orthogroups and leaves **194 unplaced**. Those
194 stay in the search target set, and a query whose best hit is one of them is
recorded as `best_hit_unassigned` rather than being walked down the hit list to
the next annotated protein — that would trade the best available evidence for a
weaker hit and the result would be indistinguishable from a real assignment.

## Reference-anchored and characterized-relay mapping

The primary assignment route is **reference anchored**. OrthoFinder defines OGs
on the 8,897 reference-proteome sequences; a characterized or novel query is
searched against that reference set and inherits the OG of its best assigned
reference hit (`query -> reference -> OG`). The historical filename
`unchar_BAHD.fa` is potentially misleading here: "reference set" is the
manuscript term because it is the dense proteome scaffold, irrespective of
whether an equivalent sequence has since been characterized.

The charter adds a diagnostic **characterized-relay** route
(`query -> characterized enzyme -> that enzyme's reference-anchored OG`). This
is not how the database is built and must not silently replace the primary
mapping. It tests whether sparse characterized sampling would place queries
differently from the full proteome-grounded scaffold.

Annotation masking removes labels, not the reference scaffold or a query's
reference-anchored OG. The frozen sparsity comparison then searches one common
characterized donor table and changes only whether eligible donors are
restricted to the query OG. That wiring separates OG assignment from label
transfer and makes the value of the OG bound identifiable.

## Scripts

- `og_assignment.py` — the shared best-hit orthogroup transfer engine. Every
  orthogroup assignment in the project goes through it: the database build, the
  concordance check, the bootstrap, and `code/funcpred/FP_OG.py`.
- `build_orthology_database.py` — runs the assignment search, enriches with
  lineage information, and writes both `BAHDv8_OG.json` and the OG-annotated
  enzyme database.
- `concordance.py` — BLAST/MMseqs2 agreement on orthogroup assignment (plan 0.5).
- `sparsity_evaluation.py` — the charter analysis: one characterized hit table,
  controlled same-OG occupancy and global thinning, bounded/unbounded scores,
  mapping diagnostics, operational readouts, and group-bootstrap intervals.
- `bootstrap_support.py` — masking/resampling support values (plan 6.1,
  R2/R3 comment 10), retained as a legacy web-output regression only.
- `pid_annotate_og_db.py` — adds mean percent-identity values per orthogroup.
- `summarize_og_db.py` — summary statistics over the OG database.
- `annotate_tree_char_unchar.py` — annotates a tree with characterized vs
  uncharacterized status.
- `og_narrowest_lineage_counts.py`, `og_char_unchar_summary.sh` — lineage-level
  counts and characterized/uncharacterized breakdowns.

## Search parameters

MMseqs2 18 at `-s 7.5`, `--cov-mode 0 -c 0.8`, `--alignment-mode 3`, resolved
through `code/ml/similarity.py` so that orthogroup assignment uses the same
identity definition as clustering, the wet-lab identity ceiling, the
held-out-vs-training distribution and the similarity baseline (plan 0.6). The
sensitivity is set explicitly because MMseqs2's defaults are tuned for speed and
under-recover relative to BLAST.

The search now runs **inside** `build_orthology_database.py` rather than being
supplied as a precomputed BLAST table. Previously the assignments came from a
file whose generating command appeared nowhere in the repo; the parameters are
now written into the `log.build_database.assignment` block of every output.

`--backend blast` reproduces the pre-revision behaviour and exists for the
concordance check. BLAST's `-max_target_seqs` is applied during traversal rather
than as a post-hoc top-N (Shah et al. 2018, *Bioinformatics* 35:1613), so
`concordance.py` also runs an uncapped BLAST arm; on this dataset the cap makes
no difference (capped and uncapped BLAST agree on 337/337).

## Why MMseqs2 (plan 0.5, closed 2026-08-03)

**The reason is uniformity, not agreement with BLAST.** Running MMseqs2
everywhere gives the manuscript one percent-identity definition — the same tool,
coverage mode and sensitivity behind the clustering threshold, the wet-lab
identity ceiling, the held-out-vs-training distribution, the identity/agreement
curve, the sequence-NN baseline and FuncPred-OG's `Mean_Percent_Identity`.
Before this, those numbers came from three incompatible definitions (BLAST
`pident`, MMseqs2 `fident`, Biopython `PairwiseAligner`), so identities quoted
in different figures were not comparable with one another. Speed is a
convenience; the common definition is the argument.

The concordance measurement below is therefore **supporting evidence that the
switch changes little, not the justification for making it.** No agreement
threshold gates the decision, and the all-8,897-as-queries arm was not run.

## Concordance result

Over the 337 characterized enzymes mapped against the 8,897 reference proteins:

| comparison | agreement |
|---|---|
| BLAST vs MMseqs2 | 0.9852 (5 disagreements) |
| BLAST vs MMseqs2, no coverage floor | 0.9881 |
| BLAST capped vs BLAST uncapped | 1.0000 |

The disagreement is not randomly distributed:

| best-hit identity | queries | disagreements | agreement |
|---|---|---|---|
| ≥90% | 157 | 0 | 1.0000 |
| 70–90% | 77 | 0 | 1.0000 |
| 60–70% | 15 | 0 | 1.0000 |
| 50–60% | 44 | 1 | 0.9773 |
| <50% | 44 | 4 | 0.9091 |

**The two backends agree on every one of the 249 assignments made at ≥60%
best-hit identity.** All five disagreements are remote-homology calls where the
two tools select different near-equal hits, and where best-hit orthogroup
transfer is weak evidence whichever tool makes it — precisely the regime the
bootstrap support values exist to flag. That is a more useful statement than a
bare agreement rate: the switch changes no well-supported assignment.

**The BLAST version matters and is not pinned.** MMseqs2 is resolved by absolute
path (`similarity.py`); BLAST is resolved from `PATH`, so it depends on the
active environment. This host carries blastp 2.2.29 (2013) in `~/.local/bin` and
2.17.0 in the `fz` env. Running the check outside `fz` picks up the 2013 build
and moves the measured agreement from 98.52% to 88.4% — with no other visible
symptom, since both produce a perfectly well-formed hit table. The numbers above
are from **blastp 2.17.0**; the binary and version of every arm are printed at
run time and recorded in `manifest.json`, and should be read off there rather
than assumed. Both tools were separately confirmed deterministic across repeated
identical invocations at 1 and 16 threads, so version drift, not run-to-run
variation, is the thing to guard against here.

Unresolved: which BLAST produced the orthogroup assignments in the submitted
manuscript is not recorded anywhere, so the 98.52% figure describes agreement
with a current BLAST, not necessarily with the exact assignments previously
published. This is one of the reasons the search now runs inside the build with
its parameters logged.

## Sparse-annotation evaluation

FuncPred-OG's reliability depends on how many characterized enzymes populate the
orthogroup a query lands in, and that varies from one to 76. A single hit rate
averages over that entire range and tells a user nothing about their own
prediction. Following the reviewers' suggestion, `sparsity_evaluation.py`
masks each query's complete enzyme annotation and repeatedly retains exactly 0,
1, 2, 3, 5, or all same-OG donors where possible. A separate sensitivity thins
the complete characterized library at fixed retained fractions, with one
retained library shared by every arm in a replicate. Both arms use the same
q→characterized hit table and labelwise nearest-positive score; only the OG
eligibility filter differs.

Masking occurs over exact sequence units, not database row IDs. Exact-sequence
aliases are collapsed before the search, all of their reaction-derived labels
are unioned, and their assignments must agree. This prevents one alias from
remaining as a 100%-identical donor while another alias of the same protein is
the masked query.

The event artifact also records q→reference evidence, the characterized-relay
OG, best and union readouts, mapping concordance, decisive outside-OG best hits,
and abstention. Class and superclass are co-primary acceptor outputs, pathway is
secondary, and donor is separate. Repeated masks define the sparsity
simulation; reference-anchored OGs are the independent group-bootstrap unit.

The older `bootstrap_support.py` still produces the deployed web-table
regression. Its pooled acceptor support values are preliminary and must not be
quoted as charter results.

Three properties retained from the existing implementation:

- **Abstention is counted separately from error.** Masking the only
  characterized member of an orthogroup leaves nothing to transfer. That is a
  coverage failure, not a wrong answer, and pooling the two would understate
  accuracy while overstating coverage.
- **Support is reported against the number of surviving characterized members**,
  which is the sparse-annotation regime the comment is about.
- **Both transfer readings are scored.** The tool displays every characterized
  member of the assigned orthogroup, so the union of their labels is what a user
  sees; the single best-matching member is the stricter top-1 reading.

Support values are written per enzyme and per orthogroup, and
`code/funcpred/FP_OG.py` reads the per-orthogroup table into
`Bootstrap_Support_Union` / `Bootstrap_Support_Best_Hit` columns (plan 6.3). An
orthogroup that was never scorable carries a null, which must be displayed as
"unsupported" rather than as zero support.

Donor and acceptor are run and reported separately and never aggregated
(spec D7): the donor task is a much easier binary problem and its higher support
must not stand in for overall reliability.

## `mean_percent_identity`

The `mean_percent_identity` field on each orthogroup is produced by
`code/phylo/og_clade_analysis.py` and written into the OG database by
`pid_annotate_og_db.py`. It previously came from a Biopython `PairwiseAligner`
dividing matches by total alignment columns, gaps included — a third definition
alongside BLAST `pident` and MMseqs2 `fident`, and the one surfaced to users in
FuncPred-OG's `Mean_Percent_Identity` column. It now comes from
`similarity.pairwise_identity`, so it is on the same definition as everything
else (plan 0.6).

The switch changes what the mean is over. MMseqs2 reports a pair only when the
alignment clears the pinned coverage floor, so the mean is now over *measurable*
pairs and each row carries `possible_pairs_*` next to `pair_count_*`. A group
where most pairs fall below the floor is one where a single mean identity was
never a meaningful summary; the old all-pairs mean hid that by scoring short
partial alignments as though they were full-length comparisons. Figures built on
the old table have to be regenerated.

## Reproducibility assumptions

- Orthogroup inference (OrthoFinder) is run externally.
- Alignments and consensus sequences under `data/orthology/` are generated and
  intentionally untracked.

## Current implementation language — not final manuscript text

> BAHD sequences from 85 reference proteomes were clustered into orthogroups
> with OrthoFinder. Characterized enzymes were assigned to orthogroups by
> best-hit search with MMseqs2 18 (`-s 7.5`, `--cov-mode 0`, `-c 0.8`),
> inheriting the orthogroup of their highest-scoring match; the same parameters
> define percent identity throughout. Each orthogroup was annotated with the
> narrowest shared taxonomic lineage across its member species, mean
> within-orthogroup percent identity was computed to describe sequence
> divergence, and orthogroup membership was propagated onto each enzyme record.
> The pre-charter support implementation masked a random 20% of characterized
> enzymes, retained their reference-anchored OG placements, and measured
> recovery from surviving same-OG labels over 500 resamples. The final revision
> analysis additionally compares the identical MMseqs2 label-scoring rule with
> and without the OG donor restriction under controlled same-OG occupancy,
> evaluates reference-anchored against characterized-relay placement, and
> reports donor, acceptor pathway, superclass, and class separately. Cases
> admitting no OG-bounded transfer are coverage failures rather than label
> errors.
