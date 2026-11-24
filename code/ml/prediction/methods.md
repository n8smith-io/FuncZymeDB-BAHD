# Methods — FuncPred-AI inference pipeline

## Purpose

Applies trained FuncPred-AI models to uncharacterized BAHD sequences at scale,
and compares FuncPred-AI against the orthology-based FuncPred-OG approach.

This is a **numbered pipeline**: `00_` -> `01_` -> `02_` encode run order.

## Pipeline steps

- `00_fetch_structures.py` — selects sequences by species, copies structures for
  characterized enzymes, deduplicates uncharacterized sequences against
  characterized ones, and fetches structures only for genuinely novel sequences.
  Outputs are organized into species-specific folders.
- `01_generate_features.py` — generates the ESM artifacts required by the
  selected model bundles and writes a shared pooled-feature cache. Supports a
  mixed-coverage path where ESMC features are generated for all sequences while
  structure-dependent ESM3 features are generated only where a structure exists.
- `02_run_pickled_models.py` — applies the pickled model bundles to the pooled
  feature cache and emits long-form prediction TSVs plus a species summary.

## Supporting tools

- `common.py` — shared bundle loading, feature pooling, tensor conversion, and
  prediction logging used by both the pipeline and `code/funcpred/`.
- `compare_og_vs_ai_test_set.py`, `compare_og_vs_ai_test_set_high_confidence.py`
  — head-to-head comparison of FuncPred-OG and FuncPred-AI on the held-out test
  set, overall and restricted to high-confidence calls.
- `append_assay_predictions_to_test_set.py` — folds assay results back into the
  test set view.
- `export_species_sequence_prediction_view.py`,
  `model_species_prediction_progression.py`,
  `summarize_unchar_clade_donor_predictions.py` — per-species and per-clade
  prediction views and summaries.
- `filter_unchar_funcpred_candidates.py` — consumes the normalized prediction
  summary from the selected LOUGO@70 method, which may be a learned model or an
  accepted baseline. It applies confidence, charless-OG, lineage-depth, and the
  pinned MMseqs2 `<70%` novelty gates; ranks one representative per OG first;
  then orders by narrowest-common-lineage depth, joint confidence, acceptor
  margin, OG species breadth, and novelty. Lineage depth is an experimental
  conservation/portfolio criterion, not functional evidence. Calibrated
  probability thresholds may be used only when the selected score semantics are
  actually calibrated probabilities.

## Selected logistic deployment: training and calibration

The selected logistic deployment uses `code/ml/deploy_logistic.py` and its
numeric weight bundles, separately from the legacy numbered pickled-model
pipeline above. Final classifiers use all available characterized training
enzymes. One per-label sigmoid map is fitted to the matched fixed-model
LOUGO@70 out-of-fold decision scores and original activity labels, then applied
to the final classifier's decision scores. The deployment maps are pooled-OOF
fits, not averages of fold-specific maps or fits to in-sample predictions.

This calibration targets score interpretation under transfer to groups without
characterized members. Figure 5's nearest-characterized-enzyme distributions
place mean LOUGO@70 separation between deployment BAHDs with and without a
characterized OG-mate on both cosine-distance and sequence-identity axes.
These are applicability-domain proxies, not direct measurements of prediction
error or guarantees of calibration in either population. The sigmoid does not
receive similarity or OG membership as inputs. Identity summaries exclude
sequences without an alignment at the pinned coverage threshold.

See the [deployment calibration and applicability-domain note](../methods.md#deployment-calibration-and-applicability-domain)
for the measured means, calibration-transfer assumption, literature, and
evaluation qualifications. Preserve the declared score branch for each
candidate-selection step: per-label calibration does not establish a common
probability scale for ranking functions against one another. Prospective assays
test selected hypotheses; reported-activity probabilities remain distinct from
the probability of activity in a new biochemical assay.

## Reproducibility assumptions

- Structure fetching is network-dependent; `--retrieval_scope selected` limits
  retrieval to the species listed in `data/ml/prediction_species.txt` (tracked).
- The held-out test set is `data/ml/test_set.fa` (tracked); FuncPred-OG is run
  with test enzymes excluded by default to simulate an OG database that never
  saw them.

## Methods language

> Trained classifiers were applied to uncharacterized BAHD sequences drawn from
> selected plant genomes. Structures were retrieved only for sequences not
> already represented among characterized enzymes, and pooled protein
> representations were generated once and shared across model bundles.
> Predictions were compared against an orthology-based assignment approach on a
> held-out test set of characterized enzymes, both overall and restricted to
> high-confidence predictions.
