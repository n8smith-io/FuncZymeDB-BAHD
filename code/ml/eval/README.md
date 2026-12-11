# Out-of-family controls

This optional diagnostic uses a [verified panel](../../../data/ml/eval/out_of_family_panel.verified.fa) of CAT-like proteins, other acyltransferases, unrelated proteins and shuffled controls. Its provenance and HMMER verification tables are tracked beside the FASTA. To reproduce the diagnostic with a saved pickle model, score the panel and an in-family reference with the same bundle using the [compatibility workflow](../prediction/README.md). The [manuscript benchmark](../README.md) evaluates characterized BAHDs.

| Script | Purpose |
| --- | --- |
| `fetch_out_of_family_seqs.py` | Retrieve a new UniProt panel and generate shuffled controls. |
| `verify_out_of_family.py` | Search the panel against PF02458 at its gathering threshold and exclude passing sequences. |
| `summarize_out_of_family_scores.py` | Summarize the maximum label score per sequence and task, compare distributions by tier, and export a table and figure. |
