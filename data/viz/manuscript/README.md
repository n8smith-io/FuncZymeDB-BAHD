# Fixed manuscript annotations

The Figure 2 overlap table guides the placement of highlighted communities in the reaction network. The reaction database supplies the edge weights.

The `figure3/` directory contains distinct types of input for the [phylogeny workflow](../../../code/phylo/README.md):

| File | Purpose |
| --- | --- |
| `og_to_clade.tsv` | Curated orthogroup-to-clade assignments used for tree annotation and the clade-stratified Supplementary Figure 2 analysis. |
| `published_tip_order.txt` | Reference ordering for tree display. |
| `assay_annotations.tsv` | Display labels and curated activity annotations for the assayed tips. |
| `validation_sequences.fa` | Additional sequences used to infer the assay-extended tree. |

These files do not replace the core database inputs. The trees and their numerical analysis outputs are generated separately.

`species_activation_phylogeny.json` supplies the species topology for a separate preliminary analysis, not the primary submission bundle. See the [figure guide](../../../code/viz/README.md) for the manuscript's included panels.
