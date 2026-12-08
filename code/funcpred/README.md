# Predict function for BAHD sequences

The scripts in this directory are the query-facing interfaces. They do not require the manuscript renderers, assay artwork or supplementary tables. The two methods produce predictions for subsequent interpretation, not experimental activity measurements.

## FuncPred-OG

`FP_OG.py` accepts protein FASTA input, checks each sequence against PF02458.20 with HMMER, places the query against reference orthogroups and searches the characterized set for activity annotations. The output distinguishes same-OG hits from unrestricted neighbors. Queries below the Pfam threshold still receive search results.

Build the [family-filtered and OG-annotated databases](../orthology/README.md) first. The CLI also loads the temporal partition at `data/ml/holdout_partition.json`. Generate it with `code/ml/holdout.py` using the matching database. The standard run excludes those held-out enzymes. Use `--include-test-set` to include them.

```bash
python code/ml/holdout.py --db data/database/BAHDv8.pfam.og.json
python code/funcpred/FP_OG.py --family bahd --input-type file --input query.fa
```

## FuncPred-AI

`FP_AI.py` embeds a FASTA with ESMC-600M and applies the supplied ESMC pickled model bundle. It writes per-sequence, long-form and ranked TSVs under `data/funcpred/ai/work/`. Use `--skip-existing` to reuse query embeddings.

```bash
python code/funcpred/FP_AI.py --family bahd --input query.fa --model-bundle /path/to/battery_esmc_seq_embed_trained_models.pkl
```

Use only pickle files from a trusted source. This interface expects the bundle format written by `code/ml/train_function_classifier.py`. The manuscript's selected layer-33 logistic deployment uses numeric weights and matched calibration. See the [model and deployment guide](../ml/README.md).
