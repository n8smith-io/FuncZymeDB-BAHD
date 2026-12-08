# Function prediction and model evaluation

The two prediction tasks are acyl donor type and acceptor function at NPClassifier pathway, superclass and class resolution. The principal grouped evaluation holds out the connected union of orthogroup membership and sequence clusters at 70% identity (LOUGO@70). Eligible labels have both positive and negative examples spanning at least two groups. Leave-one-enzyme-out evaluation (LOOCV) allows homologs in training.

## Code organization

Use `run.py` for configuration-driven evaluation and `deploy_logistic.py` for the selected numeric deployment. These entry points use the following reusable modules:

| Module | Responsibility |
| --- | --- |
| `data.py`, `hierarchy.py` | Validate database snapshots and construct the separate donor and acceptor label matrices. |
| `features.py`, `embed_esmc.py` | Load and align cached features to enzyme identifiers; generate ESMC embeddings. |
| `similarity.py`, `splitters.py` | Construct the sequence clusters, orthogroup unions and persisted evaluation folds. |
| `models.py`, `evaluation.py`, `multitask_mlp.py` | Build estimators and fit them within the declared train/test partitions. |
| `metrics.py`, `calibration.py`, `viability.py` | Compute performance and uncertainty, evaluate score calibration and account for label eligibility. |
| `provenance.py`, `paired_bootstrap.py` | Identify runs by configuration and preserve the paired evaluation inputs. |

The YAML files in [configs/](configs/) define the operating points and data paths. Analysis scripts alongside the harness produce comparisons, sensitivity studies, candidate-review tables and manuscript statistics from completed runs. They are not required to load the database or score a query.

The older pickle-based training and inference workflow (`train_function_classifier.py`, `utils.py`, `experiment_matrix.py`, `reporting.py` and [prediction/](prediction/README.md)) is retained for compatibility with its saved bundles. It is distinct from the grouped benchmark and numeric logistic deployment described below.

## Run a benchmark

Start with the [OG-annotated database](../orthology/README.md) and family-filtered FASTA. Each configuration in `configs/` specifies the expected database, features, grouping and estimator. A content hash pins the training snapshot. Check the input paths and hashes before comparing a rebuild with a manuscript result.

```bash
python code/ml/embed_esmc.py --model esmc_600m \
  --fasta data/database/BAHDv8.pfam.fa --out data/ml/embeddings/esmc_600m_all_layers.npz
python code/ml/run.py evaluate --config code/ml/configs/logistic_esmc600m_loogo_final.yaml
```

The run writes fold assignments, out-of-fold predictions, metrics and a manifest under `data/ml/results/<config-hash>/`. Ranking and average precision use direct out-of-fold scores. Calibration metrics use cross-fitted scores. Acceptor labels retain their ontology levels. Hierarchical precision and recall expand thresholded sets to unambiguous ancestors for the metric.

| Analysis | Entry points and inputs |
| --- | --- |
| Sequence and structure transfer | `transfer_baseline.py` accepts the saved evaluation groups via `--groups-run`. The manuscript sequence-neighbor search uses `--alignment-coverage 0`. `structure_transfer_baseline.py` reads a Foldseek matrix and group assignments. |
| Model selection and uncertainty | `global_configuration_lr.py` runs and assembles grouped configuration selection. `manuscript_bootstrap.py` supplies the common group draws for paired contrasts. |
| Figures 5, 6 and S7 | `rebuild_figure5.py` prepares LOOCV predictions, computes the endpoint and late-layer bootstrap statistics, renders the figures and validates them. It requires the persisted reference evaluation and comparison scores, embedding caches and applicability summaries. See the [figure input guide](../viz/README.md). |
| Assay interpretation | `build_assay_ranked_activity_table.py` joins the frozen panel, scored reference predictions and assay workbook. `assay_residue_contributions.py` decomposes linear predictions across contextual residue embeddings. |
| Other prediction interfaces | [Batch prediction with pickled models](prediction/README.md) and [out-of-family controls](eval/README.md). |

## Selected logistic deployment

The selected model uses ESMC-600M layer 33 with logistic regression. `deploy_logistic.py` fits on the characterized enzymes and exports numeric parameters. Per-label Platt maps come from matched fixed-model out-of-fold decision scores. The deployment produces ranked hypotheses for experimental follow-up.

The exporter validates the source run against the [frozen selection record](selected_model.md). For the manuscript deployment the source run is `56f957c2c612`, the matched calibration run is `42b4df69afe1`, and the corrected calibrators are under `data/ml/eval/platt_calibration_correction/42b4df69afe1/`. These run artifacts and the reference embedding cache must be generated or supplied separately.

## Output contracts

A completed benchmark records the configuration, input hashes, feature provenance and group assignments. Prediction archives store the enzyme identifiers, label names, recorded binary labels and out-of-fold scores; consumers must align rows and columns by those identifiers. Labels or folds that cannot be evaluated are accounted for explicitly. Independent diagnostic runs must not be substituted for a matched evaluation when comparing methods.

See the [data guide](../../data/README.md) for the distinction between tracked reference inputs and generated model artifacts. The [figure guide](../viz/README.md) identifies the analyses required to reproduce the manuscript as opposed to optional diagnostics.

## Cluster jobs

The `bridges2_*` jobs implement Slurm evaluation, embedding and merge steps. Use your own allocation and checkout. For the transfer helpers, set `FZ_PSC_REPO` to the remote checkout's absolute path. Use SSH configuration or the host overrides in the scripts for your login and data-transfer accounts.
