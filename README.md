# FuncZymeDB-BAHD

FuncZymeDB-BAHD is the BAHD acyltransferase instance of the FuncZymeDB workflow.
It builds a curated enzyme / compound / sequence database and uses those
records to predict function for uncharacterized sequences. This repository
contains the populated FZ-BAHD data, family-specific code, trained models, and
reproducible run sequence. New enzyme-family instances should start from the
family-neutral [FuncZymeDB template](https://github.com/n8smith-io/FuncZymeDB)
rather than copying this implementation.

The repository is organized by analysis area. Each analysis-specific directory
under `code/` includes a `methods.md` that documents the scientific purpose,
reproducibility assumptions, and methods-language snippets for the scripts in
that directory. Those files are the human-readable bridge between the codebase
and the manuscript methods: they describe why each script exists, what inputs
and outputs define its provenance, and how the piece fits the larger workflow.

## Database records, substrates, and provenance

FuncZymeDB uses a shared enzyme–reaction–substrate–publication schema. FZ-BAHD
is its first populated implementation and the BAHD-specific example used in
this study. Substrates
are stored as lists, and only a name is required, so macromolecules, polymers,
and unnamed intermediates can be retained without a SMILES string. Donor,
acceptor, and product are optional, non-exclusive roles. FZ-BAHD assigns those
roles where known and uses PF02458 as its family-membership criterion.

An FZ-BAHD entry is one publication-specific source record, not necessarily one
distinct biochemical activity. The current 2,709 entries collapse to 2,256
unique curated-enzyme–substrate-set activities after repeated reports are
removed. Source `INDEX` prefixes preserve acquisition provenance:

- `1` — the previously published manually curated gold-standard set;
- `2` — FuncFetch-derived records that were subsequently manually reviewed;
- `3` — records gathered manually after the original FuncFetch retrieval.

Prefix `3` is not a publication-date boundary. Temporal evaluation uses the
separate Crossref-verified partition under `data/ml/`.

The empty [`FZ-YourEnz`](data/database/templates/FZ-YourEnz/README.md) starter
tables expose source and curation fields explicitly and retain `SUBSTRATE` as
the universal input. They provide a database schema template, not validated
prediction models for other enzyme families. Source-index semantics, activity
counting, and sequence provenance are documented in `code/database/methods.md`.

## Adapting the workflow to another enzyme family

Treat FZ-BAHD as an example of the required inputs and workflow contracts, not
as a universal biochemical configuration. To start another family:

1. Copy the `FZ-YourEnz` activity and compound templates and populate them with
   the new family's curated records.
2. Define how membership in the protein family will be established. The BAHD
   example uses a conventional Pfam profile-HMM search against PF02458 at its
   gathering threshold, but a custom HMM profile or another defensible boundary
   method may be more appropriate for a different family. This choice belongs
   to the user and should be documented with its profile, software version, and
   acceptance rule.
3. Adapt family-specific substrate roles, functional labels, reference
   sequences, and evaluation groupings. The BAHD donor/acceptor ontology and
   trained models are examples; they are not assumed to transfer to another
   enzyme family.

The protein-family boundary stage and the interface expected by downstream
steps are documented in `code/prot_fam_membership/methods.md`.

## Evaluation design

The release-facing evaluation design is documented alongside its implementation
in `code/ml/methods.md` and `code/orthology/methods.md`. Those methods records
define the OG-mapping contrasts, sparse-annotation simulations,
functional-resolution endpoints, metrics, uncertainty, and interpretation
guardrails.

Classifier development is evaluated on the common LOUGO@70 regime (union
groups defined by reference-anchored OG membership or >=70% PID). A clearly
dominant method is preferred; otherwise the simplest acceptably reliable method
is selected, including a baseline when appropriate. Candidate ranking then
prioritizes high-confidence predictions in deep, charless OGs while retaining
the pinned `<70%` novelty gate. Temporal train-test evaluation is a final
supplement only.

Operational run order and partial-rerun guidance live in
`code/run_pipeline.md`. Generated candidate review tables and frozen assay
portfolios are written under `results/candidate_sets/`.

## Layout

```
code/      analysis code and tests (tracked)
data/      inputs, templates, and generated intermediates (ignored except curated sources)
results/   generated figures, summaries, tables, and candidate sets (ignored)
scratch/   throwaway exploration (ignored)
archive/   superseded material kept on disk only (ignored)
docs/      internal planning and decision notes kept on disk only (ignored)
```

Current analysis sections:

- `code/database/` — enzyme/compound/sequence database construction from curated
  activity and compound tables, NCBI sequence retrieval, NPClassifier annotation.
- `code/prot_fam_membership/` — protein-family boundary definition; the BAHD
  implementation uses PF02458 domain annotation and its gathering threshold.
- `code/orthology/` — orthogroup assignment, percent-identity annotation,
  lineage summaries, mapping-route diagnostics, and the matched OG-bounded
  versus unbounded sparse-annotation evaluation.
- `code/structure/` — AlphaFold/PDB structure retrieval and structure-annotated
  database builds.
- `code/phylo/` — OG clade analysis, assay feature caches, and iTOL tree
  annotation.
- `code/ml/` — ESM feature caching, function-classifier training, and reporting.
- `code/ml/prediction/` — numbered FuncPred-AI inference pipeline plus
  prediction comparison and summary tools.
- `code/funcpred/` — `FP_AI` and `FP_OG` end-user prediction entry points.
- `code/viz/` — figure generation.
- `code/tests/` — automated tests for the analysis code.

End-to-end run order and partial-rerun guidance live in `code/run_pipeline.md`.
Style rules live in `code/conventions.md`.

## Local environment

All Python steps run in a single conda environment, `fz`:

```bash
conda env create -f fz.yaml     # first time
conda env update -n fz -f fz.yaml
conda activate fz
```

Machine-local paths live in `.env`, which is ignored by git. It is **optional** —
no secret is needed to run the repo, since the ESM3-open and ESMC weights are
public. Start from the tracked template when you need host-specific overrides
such as tool paths or model cache locations:

```bash
cp .env.example .env
```

There is nothing to source by hand. `code/utils/env.py` is the single loader:
scripts call `load_project_env()`, which always resolves `.env` from the repo
root regardless of the working directory. Real environment variables win over
the file, so a one-off `FZ_MMSEQS_BIN=... python ...` still overrides it.

## Data policy

`data/`, `results/`, `scratch/`, and `archive/` are ignored by default. The
curated source files that pipelines derive from stay tracked and are listed
explicitly in `.gitignore`:

- `data/database/BAHDv8_{activity,compound}_data.tsv`, `BAHDv8_manual_seqs.fa`,
  and `data/database/templates/`
- `data/orthology/BAHD_orthogroups.tsv`, `BAHDv8_species_lineages.tsv`
- `data/prot_fam_membership/PF02458.20.hmm` for per-query family checks
- `data/phylo/BAHDv8_XYchar/`
- `data/ml/test_set.fa`, `prediction_species.txt`, `ids.txt`
- `data/reference/`
- The figure palette, manuscript reference assets, tree annotations, and assay
  illustrations listed under `data/viz/` in `.gitignore`

## Manuscript figures

Once the database, trees, and model evaluations are available, render all six
main figures or pass a subset such as `--figures 1 3`.

```bash
conda run -n fz python code/viz/generate_manuscript_figures.py
```

The runner writes to `results/manuscript_figures/`. Figure 6 also reads
locally supplied assay evidence and artwork under `results/assay/`. Packaging
the supplementary tables requires the original and revised workbooks under
`scratch/`. See the [visualization methods](code/viz/methods.md) for input
paths and the [phylogeny methods](code/phylo/methods.md) for tree preparation.
