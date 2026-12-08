# Manuscript presentation inputs

This directory is used by the [manuscript reproduction scripts](../../code/viz/README.md). It is not part of the curated enzyme database or a required input to the predictor.

- `color_choices.json` records the fixed category colors and the choices made during palette design. It keeps colors consistent across figures.
- [manuscript/](manuscript/README.md) contains fixed layout references, tree annotations and study-specific display metadata.
- [assays/](assays/README.md) contains supplied artwork and panel provenance for the experimental-validation figures.

These inputs preserve presentation decisions or supplied evidence that cannot be reconstructed from model outputs alone. Scientific counts and benchmark estimates are calculated from the corresponding database or evaluation artifacts. Rendered PDFs, SVGs, PNGs and figure tables are written to the local results directory instead of being tracked here.
