# Manuscript figures and supplementary files

Run the figure scripts from the repository root in the `fz` environment. Install Arial (regular, italic, bold and bold italic) and the Poppler command-line utilities. Figure 7 also uses `rsvg-convert`. The main runner accepts `--font-dir` for a local directory of Arial TTFs.

## Main figures

```bash
python code/viz/generate_manuscript_figures.py --figures 1 2
python code/viz/generate_manuscript_figures.py
```

The first command renders a subset. The second renders Figures 1–7. Outputs under `results/manuscript_figures/` include PDF, SVG, PNG, captions, source manifests and panel tables. The runner checks page size, embedded fonts and SVG identifiers.

| Figure | Required inputs and preparation |
| --- | --- |
| 1. Database coverage | `plot_main_figure1.py` reads the OG-annotated enzyme database, lineages, reference genome list and NPClassifier schema. See the [database build](../database/README.md). |
| 2. Reactions | `plot_main_figure2.py` calculates donor–acceptor counts from the same database. The tracked overlap table guides the placement of layout annotations. |
| 3. Database tree | `plot_main_figure3.py` reads the rooted database tree and annotation files from the [phylogeny workflow](../phylo/README.md). |
| 4. Orthogroups and assays | `plot_main_figure4.py` reads the OG database, species lineages, within-OG identity table from `og_clade_analysis.py`, and tracked Figure 4 assay artwork. |
| 5. Homology guard | `plot_main_figure5.py` reads union group statistics, applicability summaries and the endpoint report. It also renders S7. |
| 6. Model evaluation | `plot_main_figure6.py` reads the endpoint statistics and late-layer bootstrap results. `code/ml/rebuild_figure5.py` refits the endpoints and rebuilds Figures 5, 6 and S7 from persisted benchmark runs and embedding caches. |
| 7. Predictions and assays | `plot_main_figure7.py` combines the selected deployment scores, frozen candidates, ranked assay evidence, calibration tables, the tracked panel manifest and the supplied `results/assay/Fig_EnzyAssay.pdf`. The assay evidence, artwork for this figure and fitted model inputs must be supplied or generated separately. |

## Supplementary figures

The manuscript bundle contains the following eleven supplementary figures. Run each script with `python` after preparing its source data.

| Figure | Entry point | Analysis |
| --- | --- | --- |
| S1 | `code/ml/og_transfer_overlap.py` | Overlap of known substrate labels with the two nearest-neighbor selections. |
| S2 | `code/ml/plot_og_transfer_clades.py` | Aggregate and within-clade precision of individual ranked hits with paired enzyme-bootstrap intervals. Uses the held-out scores from `code/ml/figure4_og_bootstrap.py` and the annotated database tree from Figure 3. |
| S3 | `code/viz/plot_supplementary_representation_fdr.py` | Feature representations and multiple-comparison correction. |
| S4 | `code/viz/plot_supplementary_knn_sensitivity.py` | Sensitivity to neighborhood size. |
| S5–S6 | `code/viz/plot_supplementary_performance.py` | Donor-type and acceptor-superclass performance. |
| S7 | `code/viz/plot_main_figure5.py` | LOUGO@70 acceptor-superclass heatmap, written alongside Figure 5. |
| S8 | `code/viz/plot_lougo_support_theilsen.py --require-loocv` | Relationship between label support and performance. |
| S9 | `code/viz/plot_supplementary_configuration_selection.py` | Embedding layer and regularization. |
| S10 | `code/viz/plot_unchar_species_prediction_coverage.py` | Coverage of uncharacterized proteins across species. |
| S11 | `code/viz/plot_main_figure3.py --assayed` | Tree including the ten assayed proteins. |

## Package the submission files

`bundle_manuscript_figures.py` packages seven main PDFs, eleven supplementary PDFs, a cover page and eight Excel workbooks into `results/manuscript_figs_files.zip`. Prepare the figure PDFs and companion tables first. Place the eight curated workbooks at `scratch/revised_supplements/Supp_File_{1..8}_*.xlsx` and the original layout workbooks for Files 1–6 at `scratch/Supp_File_{1..6}_*.xlsx`. These spreadsheets are external inputs. The bundler replaces the revised workbooks with their formatted versions after validating the ZIP.

```bash
python code/viz/bundle_manuscript_figures.py
```
