# Methods — Machine learning

## Purpose

Trains classifiers that predict reported BAHD donor type and acceptor pathway,
superclass, and class use from protein-derived features, and reports their
performance. This file is the release-facing authority for the evaluation
design and its current implementation.

> **Two stacks currently coexist.** The harness below (`run.py` and its modules)
> is the rebuilt evaluation path for the MOLECULAR-PLANT-D-26-00732 revision. The
> older `train_function_classifier.py` stack is documented further down and is
> retained only until the new path reproduces its numbers under a matched
> splitter (the port-correctness check). A working copy sits in `archive/ml_v12/`;
> git history is the actual record.

## Structure-derived comparison

The predeclared modality matrix, population, quality gate, and paired reporting
rules are recorded here. Configs under `configs/structure/`
cover ESM3:E (the final transformer embedding), ESM3:FL (function-head logits),
and ESM3:E-FL (their concatenation), all produced from the same QC-controlled
ESMFold2-conditioned input. ESMC is evaluated independently as the sequence PLM
comparator; cross-model fusion is outside the active selection matrix.

ESMFold2 coordinates are inferred from sequence, and the ESM3 protein-chain
input contains residues as well as coordinates. Consequently ESM3 on a folded
chain is described as *structure-conditioned*, not structure-only. Foldseek/3Di
nearest-neighbour transfer is the direct structure-only baseline.

ESM3:FL also carries a pretrained function-aware prior. The grouped evaluation
controls which BAHD activity labels reach the supervised classifier, but cannot
audit all sequence or annotation exposure in ESM3 pretraining. A gain from FL
is reported as evidence for that pretrained representation, not as proof that
the method learned function independently of ancestry.

## Evaluation harness (current)

One harness, and every model and baseline passes through it on identical folds.
Anything with its own CV loop cannot be compared with anything else.

- `run.py` — the single entry point. `scan` (cluster threshold scan), `labels`
  (label space at the positive floor), `evaluate` (both tasks through the
  harness). Results are written to `data/ml/results/<config-hash>/`.
- `configs/*.yaml` — one config per reported result; the hash names the output
  directory so every figure traces to one run.
- `hierarchy.py` — the NPClassifier ontology as a DAG, and the ancestor-closure
  invariant. Closure propagates across **single-parent edges only**: a class with
  several parents keeps NPClassifier's own call, because those edges are
  conditional (`Aminoacids` reaches `Shikimates and Phenylpropanoids` via
  phenylalanine, not via every member). On v8 the annotations are already closed
  wherever closure is unambiguous, so this is enforced as an **assertion that
  fails loudly**, not a transform that repairs labels.
- `data.py` — pinned DB load with content hash, the two declared tasks, and the
  train/holdout partition. The acceptor label space is one multi-label matrix
  spanning class, superclass and pathway at once. Every retained node at every
  level receives its own binary fit; superclass and pathway predictions are
  therefore direct predictions, not post-hoc summaries of class predictions.
  Primary evaluation has one eligibility rule: positive and negative examples
  must each occupy at least two independent evaluation groups. This is the
  minimum that keeps both classes in training whenever one group is held out;
  there is no additional enzyme-count floor in the primary path.
- `similarity.py` — the single percent-identity definition for the project
  (`PID_PARAMS`), MMseqs2 connected-component clustering, and the threshold scan.
- `splitters.py` — group construction (cluster / orthogroup / their union) and
  materialised folds, with a fold-integrity check on every emitted fold set.
- `features.py` — all-layer mean-pooled embedding cache and `LayerSelector`.
  Primary comparisons pin the representation layer in their configs; explicitly
  nested supplementary runs may search it on group-aware inner folds.
- `models.py` — model pipelines for logistic regression, kNN, random forest,
  support vector machines (SVMs), and MLPs. The SVM comparison uses a radial
  basis function kernel on standardized ESMC-600M layer-35 embeddings, with
  `C=0.1`, `gamma="scale"`, and positive-class probability scores in every fold.
- `run_seeded_baselines.py` — resumable multi-seed stochastic-model runs. Any
  active neural sensitivity must use the same pinned architecture and seeds for
  ESM3:E, ESM3:FL, and ESM3:E-FL. Ten seeds are reported as mean +/- sample SD;
  the best seed is never selected. The seed is part of the config hash.
- `structure_matrix.py` — the single active registry for deterministic ESMC,
  ESM3:E, ESM3:FL, ESM3:E-FL and their matched nonlinear controls. Execution
  and post-processing import this registry so retired structure arms cannot
  silently re-enter selection.
- `structure_postprocess.py` — resolves the registry's hash-keyed runs and emits
  paired group-bootstrap intervals for FL-minus-E, E-FL-minus-E/FL, and each
  ESM3 representation minus the matched ESMC comparator.
- `structure_stratified_report.py` — re-aggregates the same matched predictions
  over label-blind sequence-identity and Foldseek-LDDT strata fixed in
  `joint_sequence_structure_similarity.tsv`. These subgroup results explain
  where a gain occurs; they are exploratory diagnostics, not selection axes.
  `class_weight` is absent and not searchable; `assert_no_class_weight` enforces it.
- `evaluation.py` — out-of-fold prediction, optional nested tuning, strict
  complete-matrix enforcement for primary runs, and the single-shot held-out
  path, which cannot tune by construction. Partial nodes remain diagnostic but
  never enter macro, micro, ranking or hierarchy aggregates.
- `calibration.py` — cross-fitted one-dimensional per-node Platt calibration on
  out-of-fold scores, hierarchy-coherence diagnostics, reliability, ECE, Brier, and the
  threshold sweep. Every reported row is transformed by a map fitted without
  its evaluation group. `deployment_calibration` scores the separate full-OOF
  map that ships with the model bundle and is the only one applicable to a new
  candidate; it verifies that map is rank-preserving and names any node whose
  fitted sigmoid is decreasing.
- `cross_class_superclass_calibration.py` — decision-matched fixed-L33
  superclass audit. It regenerates five-fold grouped base scores wholly inside
  each outer LOUGO@70 training population, fits shared, independent, and
  partially pooled maps there, and evaluates top-k panels and maximum-score
  candidate triage on the untouched outer group. Nodes require three positive
  groups so the nested positive-score problem remains estimable after an outer
  positive group is removed.
- `reaggregate.py` — rebuilds `charter_report` in an existing result directory
  from the stored prediction arrays, without refitting. Used to bring results
  produced before the score-field split onto the current reporting rule.
- `metrics.py` — AP always with its prevalence baseline, macro alongside
  micro, supplemental AUROC/MCC/weighted summaries, Precision@k and
  recorded-label Recall@k
  alongside hit-rate@k, and Kiritchenko-style hierarchical precision/recall/F1.
  `aggregate_over_columns` is the one path for "these nodes only" questions (an
  ontology level, the viable set, the nodes common to every cell of the
  sensitivity map): it re-averages scores the folds already produced and never
  refits. `group_bootstrap_metrics` supplies absolute and paired intervals for
  macro and micro AP, ranking, coverage, and hierarchy-aware metrics while
  applying the charter's per-draw macro-node degeneracy rule.
- `provenance.py` — config hashing and run manifests.
- `reference/esmc_layer_sweep.ipynb` — the ESMC layer-sweep tutorial. Take its
  embedding call (`return_mean_hidden_states=True`); do **not** take its
  evaluation loop, which picks the layer on the folds it reports.

Tests: `python -m pytest code/tests/test_ml_harness.py -q`. The three that matter are
leakage detection, fold integrity, and determinism.

### LOUGO@70 grouped model-selection evaluation

The classifier-development target has one outer fold layer, not a nested fold
tree. We call it **LOUGO@70** (leave one union group out at the pinned 70% PID
boundary):

1. Join enzymes when they share either a >=70%-identity connected component or
   an orthogroup; take connected components of that union.
2. Before fitting, retain only nodes whose positive and negative examples each
   occupy at least two union groups. Starting from all 98 observed ontology
   nodes, this retains 62: 34 classes, 21 superclasses and 7 pathways. The 36
   nodes confined to fewer than two groups for either class are reported as not
   estimable.
3. Hold out each of the 52 union groups once and fit each predeclared candidate
   or baseline on the remainder. Every retained node must produce all 337
   predictions or the run fails.
4. Report acceptor class and superclass as co-primary resolution endpoints;
   pathway is a full secondary endpoint. Never pool nodes from different levels
   into one AP. Report fixed support strata of 2-4, 5-9 and 10+ positive
   enzymes at each level where the strata are non-empty.
5. Report macro and micro AP with their prevalence baselines at every level,
   together with the declared ranking and hierarchy-aware summaries. AUROC is
   retained as a supplemental diagnostic.
6. Compare methods on identical enzyme, node and fold sets using paired
   bootstrap resampling of the 52 evaluation groups. Both macro- and
   micro AP receive absolute and paired intervals; the same group resampling
   applies to the other declared aggregates.

Figure 5F–I, S4, S5, S6A–C, and S8 use the same stored matrix of 20,000
draws with replacement from the 52 persisted union groups. `manuscript_bootstrap.py`
materializes it with `make_group_bootstrap_draws` using NumPy `Generator(PCG64)`
with seed 0. The shared draws pair the methods and configurations within each
endpoint and metric. Intervals use the 2.5th and 97.5th percentiles. Each result
sidecar records the `np.unique(groups)` population order and a SHA-256 digest
of the complete draw stream. Other classifier-evaluation and calibration
analyses use the draw count recorded in their own provenance.
These per-comparison intervals support exploratory interpretation. Examining
several contrasts increases the chance of at least one false positive.
Analyses with a different declared independent
unit, such as the reference-OG sparsity experiment, name that unit separately
rather than treating its intervals as LOUGO@70 intervals.

The full LOUGO@70 profile is used to select the method for assay-candidate
ranking. Selection considers class and superclass jointly, pathway and donor
separately, paired contrasts, calibration/selective reliability, coverage,
stochastic stability, prediction-level auditability, and measured deployment
feasibility. It does not maximize one post-hoc scalar. A clearly dominant method
is preferred; otherwise every retained method must pass the recorded acceptance
gate and the frozen intended-use tie rule is applied without a scalar complexity
tier. This may be a baseline, which
remains named and interpreted as that baseline rather than FuncPred-AI. The
selected method's LOUGO@70 values remain selection evidence rather than being
relabeled as an untouched final test. Selecting no predictive method is also an
allowed outcome.

The group-support table is written as `label_eligibility_<task>.tsv` and copied
into each task's metrics JSON. This is a design-stage exclusion table, not a
post hoc list of fits that happened to fail.

Order of operations that must not be rearranged:

    direct per-node out-of-fold scores → per-node Platt → observed hierarchy audit

Each reportable node retains its own cross-fitted calibrated score. The
hierarchy audit records where a child score exceeds an unambiguous ancestor
score; it does not edit either score or infer an ancestor call. For
hierarchical PRF only, thresholded predicted sets are expanded to ancestors
while calculating that set-based metric.

**Which score field each metric reads.** The chain above produces two score
fields, and the charter's 2026-08-08 amendment assigns them different jobs:

| field | metrics |
|---|---|
| `y_score` (direct OOF) | per-node AP, macro/micro/weighted AP, AUROC, ranking at k |
| `y_calibrated_cross_fitted` (independent per-node Platt; `y_report` compatibility alias) | Brier, ECE/reliability, threshold/coverage/selective curves, declared-threshold MCC; hierarchical PRF uses metric-only ancestor expansion |
| `y_deployment` (full-data Platt) | the map applied to new candidates; rank-preserving only for nodes whose fitted slope is positive |

The split is not a stylistic preference. Platt maps are fitted once per outer
fold, so two enzymes held out in different folds receive intercepts that were
never compared to each other. Each map is monotone within its own fold and the
pooled ordering is still destroyed: on the frozen ESMC-600M arm the class-level
macro AUROC is 0.715 from `y_score` and 0.139 from the fold-pooled calibrated
scores, with 31 of 34 nodes reading below chance after calibration. Rank
metrics computed from the calibrated branch measure the calibration wrapper,
not the model.

`y_deployment` is the one full-data map per node that `calibrate_cross_fitted`
already retains. A positive-slope map is increasing and cannot reorder a
node's examples; a negative-slope fit is decreasing and reverses that node's
ranking. `deployment_calibration` names those nodes and sets `rank_preserving`
to false, so the selection record must define their deployment policy before a
bundle is promoted. In either case the map saw every row used to score its
apparent calibration, so that ECE is optimistic; use the cross-fitted ECE for
evaluation, subject to the pipeline-separation qualification below.

Independent per-node calibration is not used as evidence that different label
heads share a scale. The later fixed-L33 nested superclass experiment directly
tests that transverse use. One common positive-slope sigmoid improves pooled
and top-score probability diagnostics while preserving direct top-k order;
independent and label-intercept maps change that order and reduce held-out
Hit@1/Hit@3. Candidate-superclass ordering consequently remains on the direct
score branch, and experimental membership is reported as a diversified
hypothesis portfolio rather than a common-scale top list.

Results produced before this split was implemented are brought forward with
`code/ml/reaggregate.py`, which rebuilds the endpoints from the stored score
arrays without refitting any model.

The all-layer sweep shows which representation depth works best under a fixed
evaluation, but a structured depth curve is not evidence by itself that the
classifier has escaped similarity transfer. Layers can encode sequence
similarity and taxonomy differently. That question is answered by the grouped
splits, nearest-neighbor baselines, performance versus nearest-training PID, and
incremental performance over those baselines.

### Deployment calibration and applicability domain

Final logistic classifiers are refitted on all available characterized training
enzymes. Separately, one Platt map per label is fitted to the pooled LOUGO@70
out-of-fold decision scores and the same binary activity labels used to train
the classifiers. Each input score was generated with that enzyme's entire
union group excluded from classifier training. The corrected procedure fits
an unpenalized two-parameter sigmoid with Platt's count-smoothed targets:
`p = sigmoid(a * decision_score + b)`. These pooled-OOF coefficients are carried
into the final model bundle and applied to its decision scores for new
sequences. They are neither averages of the fold-specific calibration maps nor
fits to the full-data classifier's in-sample predictions. Calibration sources
must match the deployed representation and fixed classifier configuration.

This is an established cross-validation-based calibration strategy: see
[Niculescu-Mizil and Caruana (2005), section 3.2](https://www.cs.cornell.edu/~caruana/niculescu.scldbst.crc.rev4.pdf)
and the single-refit strategy documented for
[`CalibratedClassifierCV(ensemble=False)`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).
Using grouped cross-validation for internal evaluation and all available data
for the final fit preserves scarce label support; avoiding a permanent random
test split in a small dataset has methodological support
([Steyerberg, 2018](https://pure.eur.nl/ws/files/48015912/Steyerberg_Validation-in-prediction-research.pdf)).
Prospective assays of selected predictions provide complementary evidence of
discovery performance. They do not by themselves establish calibration across
all labels and score ranges.

The intended transfer setting is prediction for BAHDs without a characterized
member of their group. LOUGO@70 simulates this by treating each characterized
union group as unseen. Thus full-data fitting and prediction outside represented
groups are compatible. Applying the pooled map to the final classifier assumes
that the score-to-label relationship transfers sufficiently between the grouped
evaluation and the full-data fit. The sigmoid receives only the decision score;
it does not explicitly condition on orthogroup membership or sequence distance.

The nearest-characterized-enzyme panels of
[Figure 5](../../results/figures/ml/03_results_funcpred_ai_homology_guarded/main_figure5.pdf)
provide the available empirical assessment of this applicability-domain
assumption. Means reconstructed from the plotted vectors in
`data/ml/applicability_stats.json` place LOUGO@70 between the two deployment
populations on both similarity axes:

| population | mean ESMC-600M layer-35 cosine distance | mean sequence identity |
|---|---:|---:|
| Uncharacterized BAHDs with a characterized OG-mate | 0.227 | 56.2% |
| Characterized BAHDs under LOUGO@70 | 0.329 | 40.0% |
| Uncharacterized BAHDs without a characterized OG-mate | 0.373 | 36.0% |

Larger cosine distance and lower sequence identity indicate greater separation
from characterized training examples, used here as proxies for transfer
difficulty. Cosine means include all 337 evaluation and 8,897 deployment
sequences. Identity means include only sequences with an alignment under the
pinned 80% coverage rule: 334 evaluation sequences and 6,802 deployment
sequences; the 2,095 deployment sequences without an alignment are reported
separately, not assigned zero identity. The no-characterized-OG-mate population
includes sequences unplaced in an orthogroup. These layer-35 population summaries
contextualize Figure 5; they do not measure activity-prediction error or validate
calibration for every model, label, or individual sequence. The intermediate
LOUGO means therefore support its relevance to deployment without establishing
a universally conservative calibration adjustment.

For evaluation, the fold-specific Platt maps exclude each evaluated group's
labels from their direct fit. This second-stage cross-fit of the existing OOF
matrix is not fully nested evaluation of the classifier-plus-calibrator:
scores used to train a map can come from classifiers trained with the evaluated
group included. Strict separation requires generating inner grouped-OOF scores
wholly within each outer training partition, as done in the separately named
fixed-L33 superclass calibration experiment. The pooled map remains a
deployment fit, not an independently evaluated calibration result. Probabilities
describe reported activity under the annotation process; unreported activity
does not establish experimental inactivity.

### PLM weights and measured CPU latency

Both ESMC models run **locally on CPU** — no GPU on this host (Xeon Gold 6138,
80 cores, 125 GB RAM). `embed_esmc.py` produces the all-layer mean-pooled cache;
`data/ml/embeddings/model_provenance.json` records repos, weight hashes and timings.

| model | layers | d | median s/sequence (80 CPU threads) | cache size (337) | masked-LM top-1 recovery |
|---|---|---|---|---|---|
| ESMC-600M | 36 | 1152 | 0.81 | 55.9 MB | 54.0% |
| ESMC-6B | 80 | 2560 | 5.68 | 276.1 MB | 64.3% |

Both medians are over the full 337-sequence run. Warm-up matters: the 6B's first
sequence takes ~20 s, so short probes overstate steady-state cost badly.

Top-1 residue recovery (chance ≈ 5%) is a load-correctness check, not a reported
result — it is how the 6B checkpoint mapping was verified.

**The 6B is 7× slower per query on CPU.** This resolves the serving tension
(plan 6.6) with measured numbers rather than an assumption: 5.7 s is not an
interactive latency and 0.81 s is, so 6B for offline catalog annotation and 600M
for interactive serving. A proteome-wide pass over the 8,897 costs roughly 2 h at
600M and roughly 14 h at 6B — both feasible as one-time offline runs, which is
the concession owed to R2/R3 comment 12 (compute is not a valid argument against
offline structure-informed methods; it is only a constraint on interactive
GPU-free serving).

Loading the 6B needs care and is handled in `embed_esmc.py`:

- it is **not** in the `esm` package's local model registry;
- stock `transformers` cannot read `model_type: esmc` even at 4.57, and going
  past 4.48.2 violates `esm==3.2.0`'s own pin — so transformers is not used;
- the published safetensors are the esm ESMC architecture under an `esmc.`
  prefix, with the LM head as `lm_head.*` where the architecture says
  `sequence_head.*`. The architecture is built from `config.json` and the shards
  are remapped into it. Missing tensors are fatal rather than silently random.

Pooling is done here, not in the model call: the local `LogitsConfig` has no
`return_mean_hidden_states` — that option is Forge-only, and the reference
notebook uses it. Locally the model returns per-residue hidden states for every
layer, which are mean-pooled over residues with BOS, EOS and padding excluded.

### Parallelism — measured, not assumed

This host is 80 logical / 40 physical cores (Xeon Gold 6138 ×2), no GPU, and the
environment presets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Two consequences
that are easy to get wrong in opposite directions:

- **PLM embedding (torch) needs threads set explicitly.** Because `OMP_NUM_THREADS=1`
  is preset, `torch.get_num_threads()` defaults to **1** — a large matmul runs at
  188 GFLOP/s single-threaded versus 1888 GFLOP/s multi-threaded. `embed_esmc.py`
  calls `torch.set_num_threads()` for this reason. Scaling plateaus at 40 (the
  physical core count); 80 buys nothing over 40.
- **sklearn fitting must be parallelised across nodes, not inside the grid.** A
  per-node search is ~30 sub-second fits, so `GridSearchCV(n_jobs=40)` is *slower*
  than `n_jobs=1` (1.59 s vs 0.35 s) — process startup dominates. `evaluate(n_jobs=)`
  parallelises across label nodes instead: 50 acceptor nodes went 163 s → 13.6 s
  (12×) with bit-identical output. BLAS is already single-threaded, so workers do
  not oversubscribe.

Measured cost of the layer sweep over 50 acceptor nodes, ESMC-600M, 36 layers:

| evaluation | serial | `n_jobs=40` |
|---|---|---|
| GroupKFold-5 | 89 min | ~2 min |
| leave-one-cluster-out (176 folds) | 85 h | ~2 h |

Serial nested leave-one-cluster-out is not viable; with node-level parallelism it is.

### Observed on FuncZymeDB v8

Connected components do **not** collapse in this family, so group-aware CV is
viable — the check that could have invalidated the approach:

| min_seq_id | components | largest | singletons |
|---|---|---|---|
| 0.90 | 269 | 8 (2.4%) | 220 |
| 0.80 | 217 | 17 (5.0%) | 162 |
| 0.70 | 176 | 21 (6.2%) | 121 |
| 0.60 | 137 | 53 (15.7%) | 83 |
| 0.50 | 89 | 65 (19.3%) | 42 |

### Grouping definitions and the single selection value

Two grouping definitions exist in the design history, but they are not two
components of the headline estimate. The current selection value is the one
combined `cluster+orthogroup` union regime, LOUGO@70. The cluster-only partition
is a sequence-grouping diagnostic and any threshold scan is a robustness
analysis; neither is averaged with, subtracted from, or substituted for the
single LOUGO@70 result.

| grouping | folds | largest group | question answered |
|---|---|---|---|
| `cluster` @0.7 | 176 | 21 (6.2%) | design diagnostic: grouping by the pinned sequence graph alone |
| `cluster+orthogroup` | 52 | 76 (22.6%) | **single model-selection regime: simultaneous OG and sequence-component exclusion** |

`cluster+orthogroup` at 0.70 is the sole model-selection benchmark (LOUGO@70).
Every enzyme is scored by a model that saw no member of its orthogroup, which is
the regime FuncPred-AI exists for and the one FuncPred-OG cannot serve — on
these folds orthology transfer has nothing to transfer, which is the direct
answer to the objection that the classifier "may be doing little more than
similarity-based transfer."

It is a CV scheme, not a carved-out test set, and deliberately so: at n=337 the
binding constraint is dataset scale, so nothing is spent on a holdout. All 337
train and all 337 are evaluated, each in the OG-unseen regime — versus n=28 for
a carve-out. Label eligibility is determined before fitting by the two-group
minimum trainability rule, so every retained node remains two-class in all 52
outer training blocks.

Every LOUGO@70 selection run therefore uses `holdout: include`. The OG-unseen condition is
enforced by the folds; the temporal carve-out answers a separate question and
gets its own supplemental run.

The union with the sequence clusters is what makes it honest. Orthogroup
boundaries are not identity boundaries: three 0.7-clusters straddle two
orthogroups, covering 17 enzymes (5.0%). Leave-one-OG-out alone would leave a
≥70%-identical sequence in training for those, so "no characterized ortholog"
would be false of those folds. The union costs two folds (54 → 52).

All 337 carry an orthogroup assignment, read from the `.og.json` snapshot
FuncPred-OG serves rather than recomputed, so both arms group enzymes
identically. Caveat to report rather than pool: the largest orthogroup holds 76
of 337 (22.6%), and that fold trains on 261 enzymes.

### The homology-control ladder on the transfer baselines

The same nearest-positive transfer rule is evaluated down three progressively
stricter rungs — leave-one-enzyme-out, leave-one-orthogroup-out, and LOUGO@70 —
in both similarity modalities. `transfer_baseline.py` does this for MMseqs2
identity; `structure_transfer_baseline.py --ladder` does it for Foldseek 3Di
lDDT and alnTMscore, writing `data/ml/eval/foldseek_transfer_ladder.json`. Both
build their rungs from `splitters.build_groups`, and the structural union rung
is the persisted `groups.tsv` of the frozen comparator rather than a recomputed
clustering, so the modalities cannot drift apart in how a rung is defined. The
unsuffixed `foldseek_transfer.json` remains the single-regime artifact and is
reproduced exactly by the ladder's union rung.

For the reviewer-requested sequence nearest-neighbor comparison, MMseqs2
nearest-positive scoring accepts local alignments with no minimum coverage
(`-c 0`). Donor eligibility and paired resampling follow the same 52 persisted
union groups. These groups use 70% sequence identity and 80% bidirectional
alignment coverage (`--cov-mode 0 -c 0.8`). Supplementary Figure 1 uses the same
relaxed coverage for its label-overlap comparison. FuncPred-OG and the Figure 5B
identity distributions use the pinned coverage rule. The sequence NN score can
use a local high-identity alignment across groups when that alignment falls
below the grouping coverage floor.

The ladder measures what homology control costs a fixed method. Its scientific
point is the contrast between how much each modality's *similarity* degrades and
how much its *performance* does: identity falls 51% across the rungs and
alnTMscore only 5%, yet acceptor macro AP falls 64% and 62% respectively.
Detectable homology therefore survives the orthogroup boundary in both spaces
while the substrate-class label does not.

Two limits are structural rather than incidental. Label eligibility is applied
per rung, so acceptor node counts differ (73 / 63 / 62) and the rungs are **not
node-matched** — the ladder is a regime comparison, not a paired contrast, and
the artifact records this in its `ladder.node_matching` field. And no
between-regime bootstrap interval is emitted, because the resampling unit is the
evaluation group and that unit changes with the regime; the ladder is reported
descriptively, with the paired within-regime intervals carrying the inference.

### Label eligibility and support strata

Primary evaluation uses no arbitrary positive-enzyme floor. A node is retained
when positive and negative examples each span at least two union groups—the
minimum condition that leaves both classes in training after any one group is
held out. On v8 this retains 62/98 observed acceptor nodes: 34 classes, 21
superclasses and 7 pathways. The other 36 are listed as not estimable before any
model is fitted.

Each compared model must then produce all 337 predictions for every retained node;
a missing value fails the primary run. Partial nodes remain diagnosable in
supplementary paths but cannot enter any aggregate.

Rare-node behavior is measured rather than removed. The 34 primary class nodes
are reported in predeclared support bins: 13 nodes with 2-4 positives, 7 with
5-9, and 14 with 10 or more. Each bin receives its own macro AP, prevalence
baseline and pooled metrics alongside the overall 34-class result.

After method selection is frozen, the selected method may receive a formal
support-scaling analysis. This is interpretation of the locked LOUGO@70 result,
not additional model-selection evidence. The primary support variable is the
number of independent positive union groups per label; raw positive-enzyme
count is secondary because several homologous enzymes can contribute only one
independent training unit. The analysis plots direct OOF per-label AP against
`log10(positive union-group count)` and reports a Theil-Sen slope with an
uncertainty interval. Raw AP is shown with its prevalence baseline, alongside
prevalence-adjusted AP and the selected-method-minus-MMseqs2 paired per-label
difference. Donor, pathway, superclass, and class points remain visibly marked
and are not allowed to imply that a cross-resolution association is a causal
learning curve.

A positive association may be described as **consistent with a data-limited
scaling hypothesis**. It cannot establish that adding annotations will close
the class-level gap because support, biochemical difficulty, ontology depth,
label noise, and evolutionary diversity are confounded across labels. If the
selected dataset contains enough labels spanning enough independent positive
groups to support repeated training sizes, this figure may motivate a separate
group-aware learning-curve experiment. That experiment must keep the held-out
union groups and label definitions fixed, thin only the outer-training groups,
and compare the locked selected method with MMseqs2 at identical training
support. It is optional post-selection work and cannot reopen promotion.

### Which average, and MCC alongside them

All classifiers and transfer baselines use non-interpolated average precision (AP).
At each distinct held-out score threshold, precision is weighted by the increase in
recall. Tied scores enter together. The per-label scorer and figure bootstrap both call
`sklearn.metrics.average_precision_score`. Each bootstrap draw supplies the
original enzyme rows and passes each group’s draw count as `sample_weight`
for its member enzymes. Validation compares this to scoring unit-weight rows
repeated according to the same draw.

Three summaries of the same out-of-fold scores, reported together because they
fail in different directions:

- **Macro** weights every label equally and exposes minority-label failure; its
  denominator is governed by the viability accounting above. It is paired with
  micro AP rather than treated as the sole model-selection headline.
- **Micro** pools the (enzyme, node) pairs and therefore follows the common
  labels. On acceptor it runs above macro at every depth — median +0.11 on
  ESMC-600M, +0.08 on ESMC-6B — which is the size of the gap between "how well
  does the model do on a typical label" and "how well does it do on a typical
  prediction". Both are true; neither alone is the answer.
- **MCC** is the threshold metric. Its no-skill value is 0 at every prevalence,
  so unlike AP it needs no baseline printed beside it, and it is the one
  number here that a reader cannot misread as "0.9 means good" on a task whose
  prevalence is already 0.53.

MCC needs a threshold, and a threshold chosen to maximise it is selection on the
scores being reported. So `mcc` is always the declared 0.5 operating point, and
`mcc_max` (with `mcc_max_threshold`) is carried separately as an explicitly
in-sample ceiling — a diagnostic for how much a calibrated cutoff could buy,
never a reported result. Scores are uncalibrated at metric time, so on rare
nodes `mcc` at 0.5 is often 0 while `mcc_max` is not; that gap is a statement
about calibration, and `calibration.py`'s threshold sweep is where it is
addressed.

### Ranking versus probability, and what each metric is invariant to

Average precision is a rank statistic: it depends on the scores only through
their ordering, so a per-node Platt map with a positive slope cannot change a
node's AP at all. Discrimination and calibration are therefore orthogonal
properties, not two views of one. A model scoring positives 0.60 and negatives
0.55 has AP 1.0 and clears no absolute threshold; a model emitting the
prevalence for everyone is marginally calibrated and has AP exactly at the
baseline.

The consequence for reporting is that "ranking" names two different orderings.
Per-node AP and macro AP order *enzymes within a label* and are invariant to
per-node rescaling. `precision_recall_at_k` orders *labels within an enzyme*,
and micro AP pools every (enzyme, node) pair; both assume a 0.7 on a common
class means what a 0.7 means on a rare one, which is the cross-class
comparability question rather than a discrimination result. AP is also not
invariant to prevalence — its no-skill value is the prevalence — so every AP
here is printed against that baseline.

This is why the charter routes discrimination/ranking metrics to direct OOF
scores and calibration/threshold metrics to cross-fitted calibrated scores, with
calibration forbidden from changing the ordering the first group is computed on:
fold-specific Platt maps are monotone within a fold but piecewise across folds,
and pooling them reorders examples from different LOUGO@70 folds.

### Every fitted artifact writes its scores

The depth sweep writes `<out>_predictions/layer<NNN>_<task>.npz` and the
sensitivity map writes `<out>_scores/<task>_layer<NNN>_<param><value>.npz`,
beside the summaries they already wrote. Per-node summaries can be re-averaged
into a macro number but not into a micro one or an MCC, so a sweep that stored
only summaries forced a full refit the first time a reviewer asked for a second
average — which is exactly what happened. At ~70 KB per cell, storing the scores
makes the next metric a re-aggregation. `code/regenerate_all.sh` is the run that
rebuilds every reported artifact on this basis.

### Final temporal supplement, and what it is *not* used for

**The primary evaluation trains on all 337.** Homology control is the job of the
grouped folds, not of the temporal partition: every enzyme is scored by a model
that never saw its orthogroup or its identity cluster. Withholding the 23
post-cutoff enzymes from training serves a different question and therefore
gets a separately defined label-eligibility calculation and result.

That different question gets one run only after the balanced LOUGO@70
comparison has selected a method. `make_temporal_config.py` copies that exact
selected representation, estimator, hyperparameters, and reporting contract,
sets `holdout: exclude`, and records the source config hash. The resulting run
fits on 314 and scores the 23 once through `evaluate_holdout`. The static
`configs/logistic_esmc600m_temporal.yaml` file is a rejected-on-run template; it
is usable only if that ESMC-600M method was selected and a locked copy is
generated from the selected config.

This is a **traditional final train-test check, but only a supplementary or
reviewer-facing evaluation**. It is absent from the main priority queue, never
pooled with LOUGO@70, and cannot choose or retune an architecture, layer,
threshold, label set, or seed. Its training-partition OOF metrics are diagnostic;
the post-cutoff block is the temporal test estimate. What it buys is a question
cross-validation cannot ask: whether activities reported after a date are
predictable from a model fitted only on what came before. All model-selection
configs use `holdout: include`.

The 23 are the enzymes every one of whose reported activities was published on
or after the literature cutoff of **2024-05-01**.

The cutoff is a date checked against the literature, not a bucket. All 242
citation DOIs in v8 are resolved through Crossref by `holdout.py`, which writes
the locked partition `data/ml/holdout_partition.json`. Both arms read that
artifact — `data.resolve_holdout_ids` and `FP_OG.collect_test_set_ids` — because
if they derived the split separately the head-to-head comparison could drift
into measuring the difference between two exclusion rules rather than between
two methods. `holdout.py --check` validates the artifact against the DB, and
loading fails loudly if it is missing or stale.

The date is not arbitrary: over those 242 DOIs the latest pre-cutoff
publication is 2024-04-29 and the earliest post-cutoff one is 2024-05-30, so any
date in that gap partitions the corpus identically.

**This replaced a structural rule, and the correction was not cosmetic.** The
partition used to be every non-NA `row_index` starting with `3` — the source
bucket for records gathered manually after the original FuncFetch retrieval,
not a publication-date boundary. Five of the 28 enzymes it held out carry publications that
predate the cutoff, so they were never prospective:

| enzyme | offending DOI | published |
|---|---|---|
| `Tcus_TBT_AAG38049.1` | 10.1021/np900524d | 2010-01-28 |
| `Tmed_TAT_QDM39184.1` | 10.3389/fpls.2019.00794 | 2019-06-25 |
| `Tmed_DBAT_QDM39186.1` | 10.3389/fpls.2019.00794 | 2019-06-25 |
| `Amem_AT7-3_WMQ79387.1` | 10.1038/s41467-023-41599-7 | 2023-09-25 |
| `Ccre_LAT_QZX44707.1` | 10.1093/jxb/erae098 | 2024-03-23 |

They move to training. `data.collect_holdout_ids` retains the superseded rule so
the size of the correction stays reproducible; nothing reported uses it.

**Enzymes with evidence on both sides of the cutoff train.** The unit of leakage
is the sequence: once it has been characterized and published, a model trained
afterwards may have learned from it, and a later paper adding an activity does
not un-publish it. One enzyme is in this position — `Tmed_DBAT_QDM39186.1`
(2019 and 2025) — recorded as `train_mixed` and reported, because its
post-cutoff activities are not evaluated prospectively and a reader should be
told so. Under the old rule `Dmor_3MAT3_BAF50706.1` and `Slyc_HCT_XP_004235891.1`
were flagged ambiguous; all of their evidence is in fact pre-cutoff (a 2020
preprint), so they are simply training.

The final supplemental temporal run must apply its eligibility rule using the 314
training enzymes only; the holdout cannot vote on which labels are retained.
Its node set may therefore differ from the primary 62-node set and is reported
separately. `pathway::Shikimates and Phenylpropanoids` has a high prevalence
baseline, which is why no pathway number is reported without its baseline.

## Selected hypothesis-release model

**Status:** complete; hypothesis-release artifact selected

Selected deployment artifact hash: `56f957c2c612`

The selected global-configuration logistic-regression procedure uses the
LOUGO@70 evaluation described above. It is released to generate versioned
coverage inventories and ranked donor/acceptor hypotheses, not accepted
per-protein annotations. Calibration and hierarchy checks remain diagnostics;
they do not create a thresholded high-confidence call. The deployment command
parses this status and artifact hash as its frozen release gate.

## Feature representations

Features are cached once and reused across all training runs:

- `cache_func_logits.py` / `generate_function_and_residue_logits.py` — ESM3
  function and residue logits (`esm3_func_logit_*` variants, at step 1 and
  step 10).
- `cache_struc_embeddings.py` / `generate_structure_embeddings.py` — ESM3
  structure embeddings (`esm3_struc_embed`) and ESMC sequence embeddings
  (`esmc_seq_embed`).

## Scripts (superseded stack)

> Retained for the port-correctness check only. Its identity-threshold axis
> evaluates on CD-HIT singletons while training on everything else, which is a
> test-point purity filter rather than a group split, and its hyperparameter
> tuning runs on all rows with a group-blind KFold. Both are replaced above.

- `train_function_classifier.py` — the single training entrypoint. Trains donor
  and acceptor-class models over a battery of feature modes, evaluates by LOOCV
  plus an optional held-out test set, and reports AP, AUROC, and mean margin.
  Writes per-run metrics, summaries, predictions, and frozen params under
  `data/ml/results/v12/<run_name>/`.
- `experiment_matrix.py` — run-id construction and variant/option resolution.
- `utils.py` — dataset assembly, embedding preparation, CD-HIT identity
  clustering, metric computation.
- `reporting.py` — metric/summary/prediction serialization.
- `dummy_baseline.py` — expected-random baselines from a metrics payload.
- `aggregate_summary.py` — condensed train-vs-test comparison table, battery
  comparison plots, and architecture variance boxplots across runs.

## Reproducibility assumptions

- Identity thresholds (100/95/90/80/70) control sequence-similarity-aware
  evaluation splits so that performance is not inflated by near-duplicates.
- ESM model weights are downloaded from Hugging Face and are public; no token is
  required. Optional host overrides live in `.env` (see `.env.example`), loaded
  uniformly by `code/utils/env.py`.
- Run directories are timestamped; `--run_name` selects which run to aggregate.
- The `v12` component of output paths and filenames is the model-generation
  namespace, not a filename version suffix, and is written by the code itself.

## Methods language

> Protein representations were derived from ESM3 function logits, ESM3
> structure embeddings, and ESMC sequence embeddings. Donor and acceptor-class
> classifiers were trained on these representations and evaluated by
> leave-one-out cross-validation together with a held-out test set, with
> performance summarized by non-interpolated average precision and the area under
> the receiver operating characteristic curve. To control for sequence redundancy, models
> were additionally evaluated across sequence-identity thresholds of 100, 95,
> 90, 80, and 70 percent, and compared against expected-random baselines.
