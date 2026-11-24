# Manuscript figures and supplementary files

Run the figure scripts from the repository root in the `fz` environment. Install Arial (regular, italic, bold and bold italic) and the Poppler command-line utilities. Figure 6 also uses `rsvg-convert`. The main runner accepts `--font-dir` for a local directory of Arial TTFs.

## Main figures

```bash
python code/viz/generate_manuscript_figures.py --figures 1 2
python code/viz/generate_manuscript_figures.py
```

The first command renders a subset. The second renders Figures 1–6. Outputs under `results/manuscript_figures/` include PDF, SVG, PNG, captions, source manifests and panel tables. The runner checks page size, embedded fonts and SVG identifiers.

| Figure | Required inputs and preparation |
| --- | --- |
| 1. Database coverage | `plot_main_figure1.py` reads the OG-annotated enzyme database, lineages, reference genome list and NPClassifier schema. See the [database build](../database/README.md). |
| 2. Reactions | `plot_main_figure2.py` calculates donor–acceptor counts from the same database. The tracked overlap table guides the placement of layout annotations. |
| 3. Database tree | `plot_main_figure3.py` reads the rooted database tree and annotation files from the [phylogeny workflow](../phylo/README.md). |
| 4. Orthogroups and assays | `plot_main_figure4.py` reads the OG database, species lineages, within-OG identity table from `og_clade_analysis.py`, and tracked Figure 4 assay artwork. |
| 5. Model evaluation | `plot_main_figure5.py` reads current endpoint statistics, late-layer bootstrap results, union group statistics and applicability summaries. `code/ml/rebuild_figure5.py` refits the endpoints and rebuilds the panel from persisted benchmark runs and embedding caches. |
| 6. Predictions and assays | `plot_main_figure6.py` combines the selected deployment scores, frozen candidates, ranked assay evidence, calibration tables, the tracked panel manifest and the supplied `results/assay/Fig_EnzyAssay.pdf`. The assay evidence, artwork for this figure and fitted model inputs must be supplied or generated separately. |

## Supplementary figures

The manuscript bundle contains the following ten supplementary figures. Run each script with `python` after preparing its source data.

| Figure | Entry point | Analysis |
| --- | --- | --- |
| S1 | `code/ml/og_transfer_overlap.py` | Shared labels in OG-guided transfer. Run `code/ml/figure4_og_bootstrap.py` for its bootstrap statistics. |
| S2 | `code/viz/plot_supplementary_representation_fdr.py` | Feature representations and multiple-comparison correction. |
| S3 | `code/viz/plot_supplementary_knn_sensitivity.py` | Sensitivity to neighborhood size. |
| S4–S5 | `code/viz/plot_supplementary_performance.py` | Donor-type and acceptor-superclass performance. |
| S6 | `code/viz/plot_main_figure5.py` | Leave-one-enzyme-out comparison, written alongside Figure 5. |
| S7 | `code/viz/plot_lougo_support_theilsen.py --require-loocv` | Relationship between label support and performance. |
| S8 | `code/viz/plot_supplementary_configuration_selection.py` | Embedding layer and regularization. |
| S9 | `code/viz/plot_unchar_species_prediction_coverage.py` | Coverage of uncharacterized proteins across species. |
| S10 | `code/viz/plot_main_figure3.py --assayed` | Tree including the ten assayed proteins. |

## Package the submission files

`bundle_manuscript_figures.py` packages six main PDFs, ten supplementary PDFs, a cover page and eight Excel workbooks into `results/manuscript_figs_files.zip`. Prepare the figure PDFs and companion tables first. Place the eight curated workbooks at `scratch/revised_supplements/Supp_File_{1..8}_*.xlsx` and the original layout workbooks for Files 1–6 at `scratch/Supp_File_{1..6}_*.xlsx`. These spreadsheets are external inputs. The bundler replaces the revised workbooks with their formatted versions after validating the ZIP.

```bash
python code/viz/bundle_manuscript_figures.py
```
