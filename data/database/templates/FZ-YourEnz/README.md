# FZ-YourEnz starter tables

These empty tables are a schema starter for building a FuncZymeDB instance for
another enzyme family. They are not trained prediction models and do not imply
that FuncPred-AI or FuncPred-OG has been validated outside BAHD acyltransferases.

## Activity table

`activity_data.template.tsv` is accepted by the database builder; columns not
used by the current builder are retained as explicit curation provenance.

- `INDEX` — required stable record identifier. Values must be unique. Do not
  encode source meaning only in this identifier.
- `SOURCE_DATASET` — source collection or import batch.
- `ACQUISITION_METHOD` — for example `FuncFetch`, `manual_literature_search`, or
  `existing_curated_resource`.
- `CURATION_STATUS` — review state such as `unreviewed`, `single_review`, or
  `double_review`.
- `TITLE`, `DOI`, `PMID` — publication provenance.
- `SPECIES`, `KINGDOM` — source organism and optional lineage declaration.
- enzyme-name and accession fields — identifiers used to construct a stable
  enzyme record and retrieve its sequence.
- `SUBSTRATE` — required semicolon-delimited substrate list. Each item may be a
  bare name or `name | CID:value | InChIKey | CHEBI:value`. Bare names permit
  proteins, nucleic acids, carbohydrates, polymers, and unnamed intermediates.
- `ACCEPTOR`, `DONOR`, `PRODUCT` — optional, non-exclusive role-specific lists
  using the same item format. Leave roles blank when they do not apply.
- `PFAM_DOMAIN` and `GENERAL_ENZYME_FAMILY` — family-membership provenance;
  these are configured for the family being built rather than fixed to BAHDs.
- `EVIDENCE_TYPE`, `OTHER_COMMENTS`, `CURATED_BY` — experimental evidence and
  curation notes.

## Compound table

`compound_data.template.tsv` standardizes names and aliases. Put the canonical
name first in `COMPOUND_NAME` and separate aliases with semicolons. Chemical
identifiers and SMILES are optional because not every substrate is a discrete
small molecule. `COMPOUND_TYPE` may record a family-relevant role, but roles are
not globally exclusive.

For FZ-BAHD, `PF02458` defines family membership and substrates are additionally
assigned to acceptor and acyl-donor roles. Those choices belong to FZ-BAHD, not
to the shared FuncZymeDB schema.
