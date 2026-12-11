# Predict function for BAHD sequences

To investigate a BAHD protein, open the [FuncZymeDB portal](https://tools.moghelab.org/funczymedb). Choose **FuncPred-OG** to inspect compounds reported for characterized relatives or **FuncPred-AI** to rank donor types and acceptor superclasses from sequence. The **Curated FuncPred Annotations** tab provides precomputed predictions by species.

## FuncPred-OG

For a local query, build the family-filtered FASTA and orthogroup databases first. From the repository root, run the following with HMMER and MMseqs2 on your path. The `--full-reference` flag makes every characterized BAHD available for annotation transfer. See the [orthogroup build guide](../orthology/README.md).

```bash
python code/funcpred/FP_OG.py --input-type file --input query.fa \
  --full-reference --output results/funcpred_og.tsv
```

`PF02458_Check` reports whether the query passes the BAHD family profile. The search still runs for queries below the threshold. For a mapped query, FuncPred-OG retains aligned characterized members of its orthogroup and any outside hit with higher sequence identity than the weakest aligned member. If no group member aligns, it returns the best available characterized hit. Use `Characterized_Hit_OG_Match` and `Associated_Compounds` to interpret the evidence for each hit.

## FuncPred-AI

Submit one or more BAHD protein sequences in FASTA format on the portal's **FuncPred-AI** tab to download ranked predictions. The manuscript model fits one logistic regression per label to mean-pooled ESMC-600M layer 33 embeddings (`C=0.1`). It was fitted on 337 characterized, PF02458-verified BAHD sequences. The rankings suggest substrate categories to test experimentally.

To reproduce the local fit and scoring, see the [numeric deployment command and required artifacts](../ml/README.md#selected-logistic-deployment). For older models saved by `train_function_classifier.py`, [the pickle compatibility guide](../ml/prediction/README.md) documents the separate interface.
