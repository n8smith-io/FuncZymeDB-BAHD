# Methods — Pfam domain annotation

## Purpose

Filters the enzyme database to sequences carrying a bona fide BAHD
acyltransferase domain (PF02458, Transferase family), using the Pfam-curated
gathering threshold rather than an arbitrary E-value cutoff.

## Scripts

- `annotate_database_pfam.py` — consumes an `hmmsearch` tabular output produced
  with the GA cutoff, sets `additional_metadata["PFAM_DOMAIN"]` on each enzyme
  according to whether its sequence passed, filters the FASTA to passing
  sequences, and records process metadata. Emits `BAHDv8.pfam.json` +
  `BAHDv8.pfam.fa`.

## Reproducibility assumptions

- The HMM search is run externally with HMMER against PF02458 using
  `--cut_ga`; the resulting table is the input to this step. The profile lives
  outside the repo at
  `/NFS4/storage/0_databases/2_protein/1_PFAM/PF02458_bahd.hmm`, and the exact
  command is recorded in `code/run_pipeline.md` (it is also echoed into the
  footer of every `*_hits.cut_ga.tbl` HMMER writes).
- Using the gathering threshold makes domain membership reproducible without
  hand-tuned score cutoffs.

## Methods language

> Sequences were searched against the Pfam PF02458 (Transferase) profile HMM
> with HMMER using the family-specific gathering threshold. Only sequences
> meeting the gathering cutoff were retained for downstream orthology,
> structural, and machine-learning analyses.
