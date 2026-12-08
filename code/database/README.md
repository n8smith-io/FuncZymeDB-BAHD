# Enzyme database

The [activity table](../../data/database/BAHDv8_activity_data.tsv) records enzymes, substrates and publications. A stable `INDEX` identifies each source record. Prefix 1 denotes the original manual curation, 2 denotes manually reviewed FuncFetch records, and 3 denotes subsequent manual collection. Publication dates for temporal evaluation are resolved separately. The [compound table](../../data/database/BAHDv8_compound_data.tsv) reconciles names, aliases and chemical identifiers.

## Record and identifier conventions

The two curated TSVs and the generated linked JSON serve different purposes.

| Record | Important fields |
| --- | --- |
| Activity TSV | `INDEX` identifies a source activity record. `DOI`, `PMID`, `TITLE` and `SPECIES` retain its literature context. `GENBANK_PROT`, `UNIPROT_ID` and related fields identify sequence records; `DONOR`, `ACCEPTOR` and `PRODUCT` reference the compound annotations. |
| Compound TSV | `COMPOUND_NAME` includes the curated names and aliases. `CID`, `INCHIKEY`, `CHEBI` and `SMILES` identify chemical records. `VERIFIED_SMILES` and `SMILES_MATCH` record structure curation; role and donor-type fields describe the recorded chemistry. |
| Generated enzyme JSON | The `enzymes`, `compounds` and `reactions` sections link the source records. Enzyme entries retain the source `row_index` values, reaction keys and the retained `fasta_id` when available. |

The enzyme entry ID identifies a database record; the FASTA ID identifies its retained protein sequence. Several entries can link to one FASTA ID after deduplication. A missing sequence is not the same as a failed family-membership search. The base JSON and the membership-annotated JSON preserve those distinctions.

## Build the database

Set `NCBI_EMAIL` to the contact address for NCBI requests and `CURATOR` to the name or initials to record in the build log. The builder checks the lineage table, reuses cached sequences, fetches missing accessions and merges manually supplied sequences. SeqKit deduplicates the final FASTA. A fresh build can differ as external sequence and chemical annotation services change.

```bash
python code/database/build_enz_cpd_seq_database.py \
  --activity_file data/database/BAHDv8_activity_data.tsv \
  --compound_file data/database/BAHDv8_compound_data.tsv \
  --species_lineages data/orthology/BAHDv8_species_lineages.tsv \
  --seq_cache data/database/BAHDv7_seq_cache.fa \
  --manual_fasta data/database/BAHDv8_manual_seqs.fa \
  --fetch_seqs --ncbi_email "${NCBI_EMAIL:?set NCBI_EMAIL}" --seq_db protein \
  --merge_seqs --merge_log data/database/BAHDv8_seq_merge.log \
  --person "${CURATOR:?set CURATOR}" \
  --output_db data/database/BAHDv8.json --output_fasta data/database/BAHDv8.fa
```

The merge log records the retained identifiers and is rewritten by this command. When rebuilding against a previous JSON, `--npclassifier_cache_db` reuses compound classifications and `--enzyme_cache_db` restores sequence aliases. Continue with [family membership](../prot_fam_membership/README.md).

## Related scripts

Only `build_enz_cpd_seq_database.py` is required for the main database build. The following utilities support curation and database reporting.

| Script | Purpose |
| --- | --- |
| `update_enz_cpd_db_from_tsv.py` | Apply curated activity or compound changes to an existing database. |
| `substrate_classes_by_seq.py` | Summarize annotated compounds by whether their enzyme entries have retained sequences. |
| `summarize_enz_db.py`, `phytozome_species_seq_coverage.py` | Summarize database contents and coverage of reference species. |
| `add_npclassifier_to_compound_tsv.py`, `merge_species_lineages.py` | Maintain classification and lineage annotations in the input tables. |

The `assemble_*inventory*` and `assemble_frozen_*` scripts are study-specific supporting analyses. They consume separate review and inventory files and are not part of the general database import or prediction workflow.
