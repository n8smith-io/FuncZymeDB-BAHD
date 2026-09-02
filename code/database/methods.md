# Methods — Database construction

## Purpose

Builds the enzyme / compound / sequence database that every downstream analysis
reads. The curated inputs are the two hand-maintained tables
`data/database/BAHDv8_activity_data.tsv` (enzyme activities, with SUBSTRATE,
DONOR, ACCEPTOR, PRODUCT columns) and `data/database/BAHDv8_compound_data.tsv`
(compounds typed as donor, acceptor, or product). These tables are the
provenance root of the project and are tracked in git.

These BAHD files are the first populated example of the shared FuncZymeDB
schema. A new enzyme-family implementation starts from the blank templates
below and supplies its own curated records, family boundary, and functional
roles.

`SUBSTRATE` is the universal list: each semicolon-delimited item requires a name
but may omit small-molecule identifiers. `DONOR`, `ACCEPTOR`, and `PRODUCT` are
optional, non-exclusive role lists. The blank family starter and detailed field
notes are under `data/database/templates/FZ-YourEnz/`.

Activity `INDEX` prefixes preserve acquisition source: `1` is the previously
published manually curated gold-standard set, `2` is the manually reviewed
FuncFetch-derived set, and `3` is manual collection after the original
FuncFetch retrieval. Prefix `3` is not a publication-date boundary. The build
aborts on a missing or repeated `INDEX`.

## Scripts

- `build_enz_cpd_seq_database.py` — reads the curated tables, validates each
  record's declared KINGDOM against the clade columns of
  `data/orthology/BAHDv8_species_lineages.tsv` (a contradicting or missing
  lineage aborts the build; `--skip_kingdom_check` bypasses), reuses sequences
  from a previous build's FASTA (`--seq_cache`, matched on enzyme_id then
  GENBANK_PROT accession) so only new records cost an NCBI round-trip, builds
  the JSON database of enzymes/reactions/compounds, loads manually curated
  sequences (warning about entries that have drifted out of use — see below),
  optionally resolves manual sequences via BLASTP to recover GENBANK_PROT
  accessions, fetches sequences from NCBI, and merges duplicate sequences with
  seqkit. Prior NPClassifier results and exact-sequence alias mappings can be
  reused with `--npclassifier_cache_db` and `--enzyme_cache_db`. Emits
  `BAHDv8.json` + `BAHDv8.fa`.
- `update_enz_cpd_db_from_tsv.py` — incremental, approval-driven repair path for
  small corrections where a full rebuild is unnecessary. Previews
  compound-centered change packages and appends a log entry into the DB JSON.
- `add_npclassifier_to_compound_tsv.py` — annotates compounds with NPClassifier
  pathway/superclass/class terms using `data/reference/npclassifier_schema.json`.
- `merge_species_lineages.py` — merges species lineage metadata into the
  database.
- `substrate_classes_by_seq.py`, `phytozome_species_seq_coverage.py` — coverage
  and substrate-class summaries over the built database.

## Reproducibility assumptions

- NCBI sequence fetching requires a contact email and is network-dependent; the
  merge log records what was retrieved.
- BLASTP-based accession resolution only accepts 100% identity matches with a
  confirmed organism match, retaining the prior identifier as `alt_enzyme_id`.
- Rebuilding from the curated TSVs reproduces the database; the JSON snapshots
  under `data/database/` are generated and not tracked. Note that the JSON is
  reproducible in content but not byte-for-byte: `row_index`,
  `associated_compounds`, and `reactions` are Python sets, so their serialized
  order varies between runs. Compare rebuilt databases with order-insensitive
  diffs.
- A publication-specific entry is one unique source `INDEX`. A unique
  biochemical activity is one curated enzyme record plus its complete canonical
  substrate set, independent of publication. Exact-sequence alias collapse is
  reported separately because it depends on sequence availability.

## Manual sequence drift

An `enzyme_id` is `<ENZYME_COMMON_NAME>_<identifier>`, where the identifier is
the first available of GENBANK_PROT, SWISSPROT_ID, UNIPROT_ID, ALT_ID or
GENBANK_NUC. Headers in `BAHDv8_manual_seqs.fa` are frozen at curation time, so
promoting a record to a better identifier — typically adding a GENBANK_PROT once
one exists — silently orphans its header, and the curated sequence stops being
used. The build reports two flavors of this rather than skipping quietly:

- a header matching no `enzyme_id`, reported alongside the enzyme that shares
  its common name, so the current `enzyme_id` is visible;
- a header whose enzyme is marked `manual_seq? = 0`, meaning a real accession
  has superseded the curated sequence and the FASTA entry is redundant.

These are warnings, not build failures: such sequences arrive from `--seq_cache`
or `--fetch_seqs` instead, so nothing is lost. They mark curation cleanup.

## Methods language

> A curated table of BAHD acyltransferase activities was assembled and used to
> construct a relational JSON database of enzymes, reactions, substrates,
> products, and publications. Each source row retained a unique provenance
> identifier. Substrate names were required, whereas chemical identifiers and
> donor, acceptor, or product roles were optional. Protein sequences were
> retrieved from NCBI GenBank by accession, supplemented with manually curated
> sequences, and deduplicated. Compounds with verified structures were annotated
> with NPClassifier pathway, superclass, and class assignments.
