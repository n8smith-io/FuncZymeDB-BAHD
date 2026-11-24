# BAHD family membership

BAHD membership uses the [PF02458.20 profile](../../data/prot_fam_membership/PF02458.20.hmm) at its Pfam gathering threshold. Run HMMER against the FASTA from the [database build](../database/README.md), then pass its target table to the annotator.

```bash
hmmsearch --cut_ga --tblout data/prot_fam_membership/BAHDv8_PF02458_hits.cut_ga.tbl \
  data/prot_fam_membership/PF02458.20.hmm data/database/BAHDv8.fa
python code/prot_fam_membership/annotate_database_pfam.py \
  --hmm data/prot_fam_membership/BAHDv8_PF02458_hits.cut_ga.tbl \
  --enz_db data/database/BAHDv8.json --output_db data/database/BAHDv8.pfam.json \
  --fasta data/database/BAHDv8.fa --output_fasta data/database/BAHDv8.pfam.fa \
  --person "${CURATOR:?set CURATOR}"
```

The JSON records the membership call on enzyme entries. The output FASTA contains passing sequences and retains the identifiers used for [orthogroup assignment](../orthology/README.md).
