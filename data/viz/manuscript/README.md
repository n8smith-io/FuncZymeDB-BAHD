# Manuscript figure inputs

## Current figures

Figures 1, 2, and 4 read numerical data through
`code/viz/manuscript_database.py`. The Figure 2 overlap table guides the
placement of its layout annotations. The species activation supplement uses
`species_activation_phylogeny.json`. Supplied assay illustrations and panel
metadata are documented in [the assay input directory](../assays/README.md).

Figure 3 and the assay-extended Supplementary Figure 10 build from newly
inferred trees. See `code/phylo/methods.md` for the commands. The `figure3/`
directory contains the ten display labels and assay annotations, a copy of
the frozen eight-sequence validation panel, and the BAHDv8 OG-to-clade
mapping. The clockwise reference tip list was recovered from the vector
labels on page 28 of `scratch/2026.06.09.730906v1.full.pdf` (SHA256
`d8740a6fe4e53742ae4eea35ec8d7bf172e3ed6afee217c80c55511612b1d1a8`).
The archived v7 Newick and annotation files are available for the legacy
`--itol-prefix data/viz/manuscript/figure3/BAHDv7_XYchar` render.

Generate the manuscript set after preparing the inputs in
[the visualization methods](../../../code/viz/methods.md).

```bash
conda run -n fz python code/viz/generate_manuscript_figures.py
```

Pass `--figures` followed by one or more figure numbers for a partial build.
The runner writes figure files and provenance to `results/manuscript_figures/`.

## Historical artwork for Figures 1, 2, and 4

These curated snapshots preserve Figures 1, 2, and 4 from pages 26, 27, and 29
of `scratch/2026.06.09.730906v1.full.pdf`. Each JSON records the source PDF's
SHA256, page number, individual vector drawing primitives, semantic text spans,
and original caption. The tiny companion images are the original raster
heatmap, color ramps, and mass-spectrum insets, at their original resolution.
Normal builds do not need the PDF, MuPDF, a browser, or a database rebuild.

The historical manuscript predates the database index repair and subsequent
compound/lineage changes. Do not silently substitute current database counts
when recreating it. Figure 1 is replotted from integer counts recovered from
the original vector rectangles; its exported bar table makes those counts
reviewable. Figure 4 exports its original plotted OG bar segments and scatter
positions. Those recovered positions describe the published drawing, not a
new calculation of pairwise identity or a new orthogroup assignment.

Figures 2 and 4 retain original authored network/tree layouts and assay trace
geometry as vector primitives. These paths are drawn afresh by Matplotlib;
they are not full-page PDF crops or screenshots. Original heatmap cell values
are already rasterized in the source PDF, so the original heatmap image is
retained rather than guessing integer counts from JPEG colors. Regenerating
these figures therefore reproduces the published measurements; it does not
recompute them from the current database or raw chromatogram instrument data.

External text is recreated as editable 8 pt Arial; panel letters are 16 pt
bold italic. Original small labels inside the network/tree and text baked into
the supplied scientific raster insets are deliberate exceptions. Captions
preserve the original wording and use the same type and heading treatment as
Figures 5 and 6. Figure 2's legend is reflowed into two columns to accommodate
the shared print size.

To intentionally replace these reference inputs from a different manuscript:

```bash
conda run -n fz python code/viz/prepare_manuscript_reference.py --pdf /path/to/manuscript.pdf
```

That import uses PyMuPDF (pinned in `fz.yaml`). Page numbers and panel crop
definitions must be reviewed if the source manuscript changes.
