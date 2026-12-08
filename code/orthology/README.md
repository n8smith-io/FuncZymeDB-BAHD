# Orthogroup assignment

The tracked OrthoFinder table assigns reference proteins to orthogroups (OGs). The database builder maps characterized BAHD sequences onto those groups by similarity search. It uses MMseqs2 by default and supports BLASTP with `--backend blast`.

```bash
mkdir -p results/orthology
python code/orthology/build_orthology_database.py \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --unchar_fasta data/orthology/unchar_BAHD.fa \
  --char_fasta data/database/BAHDv8.pfam.fa \
  --lineages data/orthology/BAHDv8_species_lineages.tsv \
  --enz_db data/database/BAHDv8.pfam.json \
  --output_orthology_db data/orthology/BAHDv8_OG.json \
  --output_enz_db data/database/BAHDv8.pfam.og.json \
  --assignment_tsv results/orthology/BAHDv8_og_assignment.tsv \
  --person "${CURATOR:?set CURATOR}"
```

The two JSON outputs organize the same assignments by orthogroup and by enzyme. They feed [FuncPred-OG](../funcpred/README.md), the [tree annotations](../phylo/README.md) and manuscript figures. The assignment TSV retains the search evidence.

| Script | Purpose |
| --- | --- |
| `og_assignment.py` | Shared reference placement and alignment parsing for the builder and FuncPred-OG. |
| `concordance.py` | Compare search backends and audit recovery of reference assignments. |
| `sparsity_evaluation.py` | Compare OG-restricted and unrestricted transfer at controlled levels of available annotation. |
| `pid_annotate_og_db.py` | Add within-OG sequence identity summaries to the OG database. |
| `bootstrap_support.py` | Reproduce the earlier masking-based OG support table used by the query interface. |
