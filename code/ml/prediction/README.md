# Batch prediction with pickled models

Use this compatibility workflow for existing donor and acceptor pickle bundles from trusted sources. For the model used in the manuscript, see the [BAHD query guide](../../funcpred/README.md) and [numeric deployment](../README.md#selected-logistic-deployment).

For a FASTA and an existing ESMC pickle bundle from `train_function_classifier.py`, run `python code/funcpred/FP_AI.py --input query.fa --model-bundle /path/to/model.pkl`. The script writes per-sequence and per-label TSVs under `data/funcpred/ai/work/`. For batches with other feature representations, use the steps below.

| Step | Script | Input and output |
| --- | --- | --- |
| 1 | `00_fetch_structures.py` | Select characterized and uncharacterized sequences by species, reuse known structures and retrieve missing structures where available. |
| 2 | `01_generate_features.py` | Read sequence or structure inputs and write pooled feature caches for the requested representation. |
| 3 | `02_run_pickled_models.py` | Apply compatible bundles to the features and export per-label, ranked and sequence-level predictions. |

Each step accepts `--help` from the repository root. `common.py` supplies shared FASTA, model-bundle and prediction-output utilities used by the batch scripts and the FuncPred-AI CLI.
