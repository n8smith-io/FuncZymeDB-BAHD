# FuncZymeDB-BAHD

FuncZymeDB-BAHD links experimentally characterized BAHD acyltransferases to their substrates, protein sequences and source publications. The repository contains the curated tables, code for predicting donor and acceptor preferences, and analyses behind the manuscript figures and supplementary files.

## Explore the database

Start with the [activity table](data/database/BAHDv8_activity_data.tsv) and [compound table](data/database/BAHDv8_compound_data.tsv). Each activity row is a publication-specific record. The same enzyme and substrate set can appear in several publications. Compounds can serve as donors, acceptors and products in different reactions. The [database README](code/database/README.md) explains record identifiers and how to build the searchable JSON and FASTA files.

For a different enzyme family, use the [FuncZymeDB template](https://github.com/n8smith-io/FuncZymeDB) and [starter tables](data/database/templates/FZ-YourEnz/README.md). The family profile, reference sequences, substrate labels and fitted models here are specific to BAHDs.

## Run the analyses

Run commands from the repository root. Install the main Python environment with Conda.

```bash
conda env create -f fz.yaml
conda activate fz
```

| Task | Where to start |
| --- | --- |
| Build the annotated enzyme database | [Curated tables → JSON and FASTA](code/database/README.md), [PF02458 membership](code/prot_fam_membership/README.md), [orthogroup assignment](code/orthology/README.md) |
| Predict function for query sequences | [FuncPred-OG and FuncPred-AI](code/funcpred/README.md) |
| Infer and annotate the manuscript trees | [Phylogenies](code/phylo/README.md) |
| Prepare structural comparisons | [Structure retrieval, folding and Foldseek](code/structure/README.md) |
| Train and evaluate classifiers | [Model benchmarks and selected deployment](code/ml/README.md) |
| Render figures and assemble supplementary workbooks | [Figure inputs, scripts and bundle contents](code/viz/README.md) |

The checkout includes curated sequences, the Pfam profile, reference orthogroups and figure annotations. Database builds can fetch missing records from external services. Model evaluation additionally requires embedding caches and, for structural comparisons, folded structures. Fitted model bundles, assay workbooks, supplied Figure 7 artwork and the completed manuscript bundle are outside Git. Each guide identifies the inputs its commands expect. Optional executable and cache overrides are listed in [.env.example](.env.example).

## Verify a checkout

```bash
python -m pytest -q code/tests -m "not study_inputs"
```

With the generated databases, temporal partition, frozen candidate workbooks, model evaluation outputs and Arial fonts available, run `python -m pytest -q code/tests` for the full suite.
