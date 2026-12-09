# Manuscript reproduction

This directory contains publication renderers and analysis diagnostics. It is not needed to browse the curated database or to run the [query interfaces](../funcpred/README.md). The [figure inputs](../../data/viz/README.md) are kept separate from the enzyme and compound tables.

The entry points listed under **Main figures** and **Supplementary figures** reproduce the submission bundle. Other plotting scripts are optional diagnostic views or utilities used by those renderers; they are not additional manuscript requirements.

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

## Rendering utilities and diagnostic plots

The manuscript entry points share the following implementation modules:

| Module | Responsibility |
| --- | --- |
| `manuscript_style.py`, `palette.py` | Page layout, typography, consistent category colors, source provenance and figure export. |
| `manuscript_database.py`, `acceptor_superclass_donor_network.py` | Numerical database panels and reaction-network calculations used by Figures 1, 2 and 4. |
| `plot_loocv_heatmap.py`, `calibration_source.py` | Held-out score summaries and calibration source checks used by the model figures. |
| `plot_assay_prediction_violins.py` | Prediction and evidence tables used by Figure 7; also supports a standalone review view. |
| `validate_figure5.py`, `manuscript_supplements.py` | Validate panel exports and format the supplementary workbooks for submission. |

The remaining plots are supporting analyses, retained to make earlier evaluations and diagnostic results reproducible:

- **Database and taxonomy:** `plot_taxonom*`, `color_palette.py`.
- **Model evaluation:** `plot_applicability_domain.py`, `plot_endpoint_summary.py`, `plot_pid_union_group_schematic.py`, `plot_og_bootstrap_support.py`, `plot_mlp_architecture_panel.py`, `plot_*depth*.py`, `plot_late_layer_tolerance.py` and `plot_sensitivity_map.py`. The supplementary kNN renderer also uses the depth/k analysis helper.
- **Score and feature diagnostics:** `plot_platt_calibration.py`, `plot_raw_lr_calibration_audit.py`, `plot_rollup_network.py` (counterfactual), `plot_pca_from_cache.py`, `plot_function_logits_from_cache.py`, `cross_label_results_heatmap.py`.
- **Reference and assay diagnostics:** `plot_bahd_qc_*.py`, `plot_documented_species_donor_scores.py`, `plot_reference_score_length_relationships.py`, `plot_unchar_feature_timing_scatter.py`, `plot_assay_structure_reactions.py`.

`plot_supplementary_species_activation.py` is a separate preliminary species analysis (S12/File 9); it is not included in the eleven-figure submission bundle. Some diagnostics expect outputs from earlier model runs, so check their module docstrings and `--help` before using them.

## Package the submission files

`bundle_manuscript_figures.py` packages seven main PDFs, eleven supplementary PDFs, a cover page and eight Excel workbooks into `results/manuscript_figs_files.zip`. Prepare the figure PDFs and companion tables first. Place the eight curated workbooks at `scratch/revised_supplements/Supp_File_{1..8}_*.xlsx` and the original layout workbooks for Files 1–6 at `scratch/Supp_File_{1..6}_*.xlsx`. These spreadsheets are external inputs. The bundler replaces the revised workbooks with their formatted versions after validating the ZIP.

```bash
python code/viz/bundle_manuscript_figures.py
```

For S10, use the matched-threshold website release (review commit `ef6f827`). Copy the public master produced by `tools/funcpred-og/generate_species_predictions.py --regenerate-master` to `data/funcpred/og/website/reference_predictions.tsv`, or pass that master directly with `--og-tsv`. The figure uses the public MMseqs2 columns and validates the reference species against the OrthoFinder header.
