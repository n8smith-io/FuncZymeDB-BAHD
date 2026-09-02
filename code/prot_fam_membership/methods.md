# Methods — Protein-family membership

## Purpose

Defines the boundary of the protein family represented in a FuncZymeDB
instance and filters the enzyme database and FASTA to sequences within that
boundary.

FZ-BAHD uses a conventional Pfam approach: sequences are searched with HMMER
against the Pfam-curated PF02458 profile HMM and accepted at the profile's
family-specific gathering threshold rather than at a hand-tuned E-value. This
is the reproducible BAHD implementation, not a requirement that every
FuncZymeDB family use Pfam.

For a new enzyme family, the end user is responsible for choosing and
justifying the membership boundary. Appropriate choices may include a different
Pfam model, a custom HMM profile, or another sequence- or structure-based
method. Whatever method is chosen must emit the filtered database and FASTA
consumed downstream, preserve stable sequence identifiers, and record the
model or reference set, software version, parameters, thresholds, and rejected
sequences needed to reproduce the boundary.

## Scripts

- `annotate_database_pfam.py` — the BAHD/Pfam reference implementation. It
  consumes an `hmmsearch` tabular output produced with the GA cutoff, sets
  `additional_metadata["PFAM_DOMAIN"]` on each enzyme according to whether its
  sequence passed, filters the FASTA to passing sequences, and records process
  metadata. It emits `BAHDv8.pfam.json` and `BAHDv8.pfam.fa` for the current
  example.

## Reproducibility assumptions

- The HMM search is run externally with HMMER against PF02458 using
  `--cut_ga`; the resulting table is the input to this step. The profile lives
  outside the repo at
  `/NFS4/storage/0_databases/2_protein/1_PFAM/PF02458_bahd.hmm`, and the exact
  command is recorded in `code/run_pipeline.md` (it is also echoed into the
  footer of every `*_hits.cut_ga.tbl` HMMER writes).
- Using the gathering threshold makes the BAHD/PF02458 membership call
  reproducible without hand-tuned score cutoffs.
- Alternative family-boundary methods must provide equivalent provenance and
  the same filtered-database and filtered-FASTA interface before the orthology,
  structure, and machine-learning stages are run.

## Methods language

> For the FZ-BAHD implementation, sequences were searched against the Pfam
> PF02458 (Transferase) profile HMM with HMMER using the family-specific
> gathering threshold. Only sequences meeting the gathering cutoff were
> retained for downstream orthology, structural, and machine-learning
> analyses.
