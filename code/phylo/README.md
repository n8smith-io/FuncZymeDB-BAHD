# BAHD phylogenies and sequence identity

This workflow supports the sequence-identity analyses and manuscript trees. It is separate from the database build and is not required for query inference. Distinguish inferred trees and numerical sequence-identity tables from their curated display annotations.

Figure 3 uses the Pfam-passing database sequences. Supplementary Figure 11 adds two OG-guided assay sequences and eight FuncPred-AI validation sequences. Each panel has its own alignment and maximum-likelihood tree. The build uses MAFFT `--auto`, IQ-TREE model selection, 1,000 ultrafast bootstrap replicates and seed 0. The manuscript runs used MAFFT 7.522 and IQ-TREE 3.0.1.

## Build and render the two trees

Prepare `data/database/BAHDv8.pfam.fa` and `data/database/BAHDv8.pfam.og.json` through the [orthology stage](../orthology/README.md). The assay sequences, clade assignments and tip display order are tracked. Make MAFFT and IQ-TREE 3 available, or set `MAFFT_BIN` and `IQTREE_BIN` to their executable paths.

```bash
bash code/phylo/build_manuscript_trees.sh database 8
bash code/phylo/build_manuscript_trees.sh assayed 8
python code/phylo/prepare_manuscript_trees.py
python code/viz/generate_manuscript_figures.py --figures 3
python code/viz/plot_main_figure3.py --assayed
```

The second argument is the thread count. Optional third and fourth arguments select an output directory and an existing alignment. The default outputs are under `results/phylogeny/manuscript_trees/{database,assayed}/`. The preparation script checks the alignment against the expected sequences, reads the best-scoring IQ-TREE `.treefile` and calls `itol_tree_annotation.py` to root the tree on *Chara braunii* HQT-like (`Cbra_HQT-like_GBG71902.1`) and write the display annotations.

## Within-orthogroup identity for Figure 4

```bash
mkdir -p data/phylo/iTOL_tree_annotation
python code/phylo/og_clade_analysis.py \
  --og-json data/orthology/BAHDv8_OG.json \
  --char-fasta data/database/BAHDv8.pfam.fa --unchar-fasta data/orthology/unchar_BAHD.fa \
  --og-out data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv \
  --provenance-out data/phylo/iTOL_tree_annotation/BAHDv8_pid_provenance.json
```

The descriptive mean uses returned MMseqs2 alignments with a default coverage floor of zero. The table reports how many of the possible pairs contributed to each estimate.

## Related analyses

| Script | Purpose |
| --- | --- |
| `og_clade_analysis.py` | Compute pair counts and mean percent identity by OG and, when supplied a clade mapping, by clade. The OG table supplies Figure 4. |
| `extend_pid_with_jaccard.py` | Add overlap of functional annotations to the identity summaries. |
| `build_tree.sh` | Build the separate database-plus-two-assay XYchar alignment and tree. |
| `generate_assay_feature_cache.py` | Prepare features for the XYchar assay sequences using the shared prediction workflow. |
