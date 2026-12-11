# Source code

The repository is a collection of Python modules, command-line scripts and reproducible analysis configurations. It is not an installed Python package. Run the documented entry points from the repository root; each CLI provides `--help` for its arguments.

## Core workflows

| Directory | Responsibility |
| --- | --- |
| [database/](database/README.md) | Import curated activity and compound records, resolve sequence identifiers, and build the enzyme database. |
| [prot_fam_membership/](prot_fam_membership/README.md) | Annotate BAHD family membership using the pinned Pfam profile. |
| [orthology/](orthology/README.md) | Map sequences onto reference orthogroups and retain the assignment evidence. |
| [funcpred/](funcpred/README.md) | Query guide for the web predictors and local FuncPred-OG search. |
| [ml/](ml/README.md) | Feature caches, label construction, grouped evaluation, model comparisons and deployment. |
| [structure/](structure/README.md) | Structure retrieval, fold stores, quality-control records and structural similarity for the structure-based analyses. |

The database build produces the base JSON and FASTA. Family membership adds Pfam annotations and selects passing sequences. Orthogroup assignment adds the reference group information used by FuncPred-OG and the model evaluation. Model training and inference use the matching database snapshot and feature representation.

## Research and publication workflows

- [phylo/](phylo/README.md) builds and annotates the inferred trees and summarizes sequence identity by group.
- [viz/](viz/README.md) contains manuscript figure entry points, shared rendering utilities and additional diagnostic plots. Some earlier analyses in the database, orthology and ML directories also provide reusable calculations for these figures.
- [tests/](tests/README.md) contains both checkout-level tests and tests that require study inputs.
- [utils/](utils/README.md) contains small shared environment and command-execution helpers.

Site-specific Slurm jobs and transfer scripts sit beside the workflow they schedule. They are optional execution infrastructure, not separate implementations of the scientific analysis. Prefer the Python entry points when reviewing a method or running a local check.

## Reading and extending the code

Start with the workflow-specific README and the entry point's module docstring. Follow the imports into reusable modules for the data contracts and numerical methods. The ML harness records input hashes, configurations, group assignments and prediction matrices for downstream comparisons; the figure layer reads those outputs rather than silently changing how a benchmark is evaluated.

Keep presentation inputs separate from scientific records, and place generated output under the corresponding data or results directory rather than committing it as a new source.
