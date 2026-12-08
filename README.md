# FuncZymeDB-BAHD

FuncZymeDB-BAHD links experimentally characterized BAHD acyltransferases to their substrates, protein sequences and source publications. It includes the curated database, two approaches to function prediction (FuncPred-OG and FuncPred-AI), and the analyses that support the accompanying manuscript.

## Start here

| If you want to… | Start with… |
| --- | --- |
| Browse the curated database | [Activity table](data/database/BAHDv8_activity_data.tsv) and [compound table](data/database/BAHDv8_compound_data.tsv) |
| Rebuild the sequence-linked database | [Database build](code/database/README.md) |
| Predict functions for a query FASTA | [FuncPred-OG and FuncPred-AI](code/funcpred/README.md) |
| Review or reproduce the model benchmarks | [Function prediction and evaluation](code/ml/README.md) |
| Reproduce the manuscript figures and tables | [Manuscript reproduction](code/viz/README.md) |

The activity table contains publication-specific records, so several entries may describe the same enzyme or sequence. Compounds are reconciled across records and can serve as donors, acceptors or products in different reactions. See the database guide for the record identifiers and sequence links.

For another enzyme family, use the [FuncZymeDB template](https://github.com/n8smith-io/FuncZymeDB) and [starter tables](data/database/templates/FZ-YourEnz/README.md). The family profile, reference sequences, labels and fitted models in this repository are specific to BAHDs.

## Repository layout

| Location | Purpose |
| --- | --- |
| [data/](data/README.md) | Curated source tables and reference inputs; generated datasets and model artifacts are written here locally. |
| [code/](code/README.md) | Database construction, prediction, evaluation and supporting analyses. |
| [code/viz/](code/viz/README.md), [data/viz/](data/viz/README.md) | Manuscript renderers, optional diagnostic plots, styles and curated figure inputs. These are not additional database sources or prediction interfaces. |
| [code/tests/](code/tests/README.md) | Automated checks for data handling, models, evaluation and exports. |
| `results/`, `scratch/` | Local generated reports, manuscript outputs and external working inputs; not tracked in Git. |

Most users need only the curated tables or the database and prediction workflows. Figure-specific scripts, cluster jobs and supplementary analyses are retained for reproducibility, not as prerequisites for using the database.

## Installation and workflow

Run the commands in the workflow guides from the repository root. For the main Python environment:

```bash
conda env create -f fz.yaml
conda activate fz
```

The database workflow builds JSON and FASTA files from the curated tables, [screens sequences for BAHD membership](code/prot_fam_membership/README.md), then [maps passing sequences to orthogroups](code/orthology/README.md). The resulting annotated database supports the prediction and evaluation workflows. [Structure comparisons](code/structure/README.md) and [phylogenies](code/phylo/README.md) are separate analyses with additional dependencies.

The checkout contains the curated sequence inputs, Pfam profile, orthogroup reference and figure annotations. Database builds can fetch missing records from external services. Generated database snapshots, embedding caches, fitted models, assay workbooks and some source artwork are not bundled in Git. Each workflow guide identifies its required inputs; optional executable and cache overrides are listed in [.env.example](.env.example).

## Verify a checkout

```bash
python -m pytest -q code/tests -m "not study_inputs"
```

To run the study-input-dependent checks as well, provide the generated databases, temporal partition, frozen candidate workbooks, evaluation outputs and Arial fonts, then run `python -m pytest -q code/tests`.
