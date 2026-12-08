# Data and reference inputs

This directory holds both version-controlled inputs and locally generated artifacts. The tracked files are the curated or pinned inputs needed to interpret the study; the larger generated datasets and caches are ignored by Git.

## Core database and reference data

| Location | Contents |
| --- | --- |
| [database/](database/) | Curated activities and compounds, manually supplied sequences, sequence cache, representative-sequence merge log and blank table templates. These are the starting inputs for the [database builder](../code/database/README.md). |
| [orthology/](orthology/) | Reference protein FASTA, OrthoFinder orthogroup assignments and species lineages. The original proteomes and OrthoFinder run are not included. |
| [prot_fam_membership/](prot_fam_membership/) | Pinned PF02458.20 HMM profile for BAHD membership. |
| [reference/](reference/) | NPClassifier schema, Phytozome 14 genome list and external command-line tool record. |

The build generates `BAHDv8.json` and `BAHDv8.fa`, then the family-filtered `BAHDv8.pfam.json` and `BAHDv8.pfam.fa`, and finally the orthogroup-annotated `BAHDv8.pfam.og.json` and `BAHDv8_OG.json`. These JSON/FASTA outputs are generated, not additional independently curated databases.

## Study-specific inputs

| Location | Contents |
| --- | --- |
| [ml/](ml/) | Fixed evaluation FASTAs, sequence/species lists and a small set of saved calibration-diagnostic results. The model training and benchmark caches are generated separately. |
| [phylo/](phylo/) | Curated assay-set annotation and sequence inputs for the phylogeny analyses. |
| [viz/](viz/README.md) | Color choices, layout annotations and supplied assay artwork for manuscript reproduction. These are not sources of database entries or model parameters. |

The [evaluation guide](../code/ml/eval/README.md) explains the verified out-of-family panel in `ml/eval/`. Its provenance table identifies the exact retrieved records because refetching from a changing upstream service need not reproduce the original panel.

## Generated artifacts

The workflow scripts write their intermediates to paths such as `data/ml/embeddings/`, `data/ml/results/`, `data/ml/deployments/` and `data/structure/`. Manuscript figures, reports and exported tables are generally written under `results/`. The [Git ignore rules](../.gitignore) explicitly allow the curated files above, rather than tracking every output.

See the [code guide](../code/README.md) for the workflow that produces each dataset. Do not substitute similarly named cached outputs across database versions or evaluation configurations without checking their provenance.
