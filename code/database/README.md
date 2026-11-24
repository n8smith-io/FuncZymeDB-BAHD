# Enzyme database

The [activity table](../../data/database/BAHDv8_activity_data.tsv) records enzymes, substrates and publications. A stable `INDEX` identifies each source record. Prefix 1 denotes the original manual curation, 2 denotes manually reviewed FuncFetch records, and 3 denotes subsequent manual collection. Publication dates for temporal evaluation are resolved separately. The [compound table](../../data/database/BAHDv8_compound_data.tsv) reconciles names, aliases and chemical identifiers.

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

| Script | Purpose |
| --- | --- |
| `update_enz_cpd_db_from_tsv.py` | Apply curated activity or compound changes to an existing database. |
| `substrate_classes_by_seq.py` | Associate sequence identifiers with donor and acceptor labels. |
| `summarize_enz_db.py`, `phytozome_species_seq_coverage.py` | Summarize database contents and coverage of reference species. |
| `assemble_frozen_acceptor_purchase_plan.py`, `assemble_frozen_donor_assay_design.py` | Combine the selected candidate panel and inventory records into assay planning tables. |
