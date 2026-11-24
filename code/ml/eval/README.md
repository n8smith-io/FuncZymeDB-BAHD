# Out-of-family controls

The [verified panel](../../../data/ml/eval/out_of_family_panel.verified.fa) contains CAT-like proteins, other acyltransferases, unrelated proteins and shuffled controls. Its provenance and HMMER verification tables are tracked beside the FASTA. Score this fixed panel and an in-family reference with the same [FuncPred-AI bundle](../../funcpred/README.md).

| Script | Purpose |
| --- | --- |
| `fetch_out_of_family_seqs.py` | Retrieve a new UniProt panel and generate shuffled controls. |
| `verify_out_of_family.py` | Search the panel against PF02458 at its gathering threshold and exclude passing sequences. |
| `summarize_out_of_family_scores.py` | Summarize the maximum label score per sequence and task, compare distributions by tier, and export a table and figure. |
