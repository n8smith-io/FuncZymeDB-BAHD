# Methods — Visualization

## Purpose

Figure generation for the manuscript is organized as
`results/figures/<module>/<manuscript-section>/`. Shared visual assets live in
`results/figures/shared/`.

## Colour

`palette.py` is the single definition of figure colour, the way
`code/ml/similarity.py` is the single definition of percent identity. Import
from it rather than naming a colormap or a hex value in a plotting script.

- **One ramp: plasma.** Perceptually uniform, monotone in lightness, so a
  sequential fill reads as a magnitude, survives greyscale printing, and stays
  separable under the common colour-vision deficiencies. A second ramp in one
  panel loses all three properties for that panel alone.
- **Magnitude** → `plasma_cmap()`, `sequential_norm()`, `sequential_fill()`.
  The norm anchors at zero so a given brightness means the same count in every
  panel, and zero itself is held off the ramp (`ZERO_COLOR`) — "no measurement"
  must not render as "the smallest measurement".
- **Identity** → `plasma_middle_colors(n)`, capped at **four steps**. This is
  measured, not stylistic: sampled evenly with the endpoints dropped, the worst
  pair separates by ΔE 16.8 (protan) at three steps, 8.4 at four, and **4.4 at
  five**, against a floor of 8. Asking for five raises. Past four, fold the tail
  into "Other", facet, or take curated colours from
  `data/viz/color_choices.json` (`pathway_colors()`, `superclass_colors()`),
  which were searched for pairwise ΔE separation rather than sampled off a ramp.
- **The light end of plasma sits below 3:1 on white.** Anything filled from the
  top of the ramp carries a visible label or an outline; it is never identified
  by fill alone. `readable_ink()` picks the label colour.
- `color_palette.py` is the provenance tool for `data/viz/color_choices.json`.
  Its search is seeded but not convergent, so a rerun proposes a *different*
  acceptable assignment rather than reproducing the tracked one — which is why
  the JSON is tracked as an input and why the tool writes to a candidate path
  under `results/` unless told otherwise.
- `python code/viz/palette.py` regenerates the swatch reference sheets into
  `results/figures/shared/palette/`.

Existing figures predate this module and still carry private colour constants
(`plot_taxonomic_coverage_tree.py`'s blue, the duplicated `_plasma_middle_colors`
in `code/ml/aggregate_summary.py` and `plot_unchar_feature_timing_scatter.py`).
`palette.plasma_middle_colors()` reproduces that duplicated mapping exactly at
`n=4`, so those two can converge on it without any figure changing colour.

## Scripts

- `cross_label_results_heatmap.py` — cross-label performance heatmap across
  donor and acceptor label types.
- `plot_pca_from_cache.py` — PCA of cached protein embeddings, colored by
  orthogroup or clade label.
- `plot_function_logits_from_cache.py` — function-logit visualizations.
- `plot_unchar_species_prediction_coverage.py` — per-species prediction coverage
  for uncharacterized sequences.
- `plot_unchar_feature_timing_scatter.py` — feature-generation timing scatter,
  sharing the model color mapping used by `code/ml/aggregate_summary.py`.
- `acceptor_superclass_donor_network.py` — acceptor-superclass / donor network
  diagram.
- `plot_og_bootstrap_support.py` — FuncPred-OG bootstrap support from the
  annotation-masking analysis in `code/orthology/bootstrap_support.py`
  (*R2/R3 major #10*). Panel A plots pooled support against the number of
  characterized orthogroup members surviving masking; panel B bins the
  per-enzyme support values that the web tool exposes as per-prediction
  confidence. Reads `results/orthology/bootstrap/`.
- `plot_plm_depth_profile.py` — PLM transformer-layer depth profile from the
  nested layer sweep (*R2/R3 major #1*), and the ESMC-6B vs. ESMC-600M arm
  comparison. Reads the sweep TSVs under `data/ml/results/sweeps/`; pass
  `--sweep` once per model. Absent sweeps are skipped with a notice, so a
  pending arm can be listed before it finishes. `--metric` selects the column:
  `macro_aupr` (default, `plm_depth_profile.pdf`), `micro_aupr`
  (`plm_depth_profile_micro.pdf`), `macro_mcc` (`plm_depth_profile_mcc.pdf`), or
  a per-level column such as `micro_aupr_superclass`. AUPR columns carry their
  own prevalence baseline; the MCC panel draws the no-skill line at 0 instead,
  since MCC has no prevalence baseline to beat. A derived column with no
  baseline of its own borrows macro AUPR's, and the annotation says so.
- `plot_sensitivity_map.py` — the (layer, C) response surface from
  `code/ml/sensitivity_map.py`. `--metric` takes `macro_aupr` (default),
  `micro_aupr`, `macro_mcc` or `micro_mcc`. Everything except macro AUPR is
  computed from the score matrices in each map's `<out>_scores/` directory:
  the figure re-aggregates over the *intersection* of the loaded maps' node
  sets, which is narrower than any single map's own common set, and micro and
  MCC cannot be re-averaged from per-node summaries. A map written before those
  files existed raises rather than quietly plotting a different node set.
- `plot_taxonomic_coverage_tree.py` — taxonomic distribution of characterized
  entries on the constructed taxonomy (*R2/R3 minor #2*), complementing Fig. 1A.
  Reads `data/database/BAHDv8.json` and
  `data/orthology/BAHDv8_species_lineages.tsv`.
- `plot_taxonomy_enzyme_distribution.py` — the same reviewer comment as a
  distribution rather than a tree, so the concentration can be quoted as a
  number. Panel A is one row per clade segmented by family; bar length is the
  clade total and segment colour is the family total, so the two encode
  different quantities. Panel B is the concentration curve over all 84 families.
  Pass `--fasta data/database/BAHDv8.pfam.fa` to restrict to the 337 evaluated
  entries instead of all 430 curated ones.
- `plot_taxonomy_branch_coverage.py` — the same reviewer comment painted onto the
  taxonomy itself. Every rank is a node, so Angiosperms, Dicots, Monocots, Rosids
  and Asterids are branch points rather than rows; branch colour is the share of
  all characterized entries below the branch, the bars carry the entry count at
  the tip, and the right-hand panel puts one mark per species —
  characterized, reference genome, both, or neither. Branches and forks are
  borderless flows that blend from parent support into child support.
  Tips are the 51 orders by default; `--tip-rank family` expands them to the 84
  families, which is the same figure at more detail rather than a different
  claim — the order tree is the family tree with its last rank removed, and all
  93 shared nodes carry identical totals. `--value density` recolours by entries
  per species. Takes the same `--fasta` restriction.
- `plot_pid_union_group_schematic.py` — explanatory diagrams of the two
  constructions the evaluation rests on: `pid_standard.svg` (what percent
  identity means here and the gate a pair clears to become an edge) and
  `union_group_construction.svg` (orthogroups → identity edges → union groups).
  Both draw a *real* merge with measured identities, chosen deterministically
  from the pinned database, and write every number to
  `results/figures/ml/03_results_funcpred_ai_homology_guarded/union_group_stats.json`.
  `--stats <file>` redraws from that
  JSON without invoking MMseqs2.
- `plot_raw_lr_calibration_audit.py` — the pre-calibration audit of one
  explicitly named logistic run. It draws raw grouped-OOF reliability by
  endpoint and for every eligible classifier, Brier skill against a
  group-cross-fitted prevalence predictor, and raw threshold precision,
  recorded-label recall, coverage, and hit rate. All intervals resample the
  persisted LOUGO@70 groups. It writes PDF, editable SVG, PNG, a complete JSON
  sidecar, and endpoint/node TSVs; it never loads a calibrated output.
- `plot_platt_calibration.py` — the per-node Platt maps of an explicitly named
  run (*R1 #4*). Its map panels separately show acceptor pathways,
  acceptor superclasses, 34 acceptor classes, and two donor types; every sigmoid
  is clipped to the raw-score interval it actually produced out of fold. The
  remaining panels show slope/intercept, direct-versus-cross-fitted reliability,
  and ECE. Writes
  the explicit `--output` stem in PDF, SVG, and PNG and writes the numbers
  behind it to the matching `.json`.
- `plot_endpoint_summary.py` — the LOUGO@70 method-selection panel as a forest
  grid, one figure per endpoint (`endpoint_summary_{class,superclass,pathway,
  donor}.{pdf,svg}`). Panel A compresses the MLP family to the fixed
  independent-head d1/w256/ReLU representative; panels B and C break the
  pinned reference arm out by empirical
  label-support and nearest-training-PID quantiles. Reads the matching
  `summary_figure_points_<level>.tsv` and `summary_figure_stats_<level>.json`
  from `code/ml/summary_figure_stats.py`, which does all the resampling (see
  **Reading the endpoint-summary panel**).
- `plot_documented_species_donor_scores.py` — exploratory Figure-3 audit of
  whether the conventional Platt donor outputs favor well-documented species,
  using Phytozome 14 plus more than one characterized BAHD entry as the pinned
  proxy. Species, not sequences, are the replicate. Panels A/B show separate
  aromatic and aliphatic all-reference probabilities; panels C/D show the
  corresponding corrected cross-fitted LOUGO@70 Brier loss, because a donor
  probability is a label-specific biological prediction rather than a generic
  confidence score. The two donor tests are Holm-adjusted within each analysis
  and the script writes PDF/SVG/PNG, species-level TSV, statistics JSON, and a
  caption sidecar.
- `plot_reference_score_length_relationships.py` — sequence-level length audit
  across all reference predictions. It groups sequences into fixed 10-residue
  intervals and connects the median aromatic and aliphatic donor probabilities
  plus the median of each sequence's maximum acceptor-superclass probability,
  using the shared purple/midpoint/yellow plasma ordering. Exact Theil–Sen
  slopes remain sequence-level across all predictions and are reported per
  residue and per 100 residues with 95% slope intervals. Writes PDF/SVG/PNG,
  aligned sequence and bucket tables, statistics JSON, and a caption sidecar.
- `plot_mlp_architecture_panel.py` — the supplementary MLP breakout
  (`supplementary_mlp_architecture_panel.{pdf,svg}`): all eight registered
  independent-head depth x width x activation cells, their ten individual seed
  realizations and mean +/- seed SD, plus the separately marked post-panel
  shared-trunk sensitivity. Writes the tidy 360-row source table to
  `data/ml/eval/mlp_architecture_panel_points.tsv`.
- `calibration_source.py` — shared loader for the two scripts above. Rebuilds a
  run's calibration stage from `predictions_*.npz` + `folds.json` through
  `code/ml/calibration.py`, and checks the result against the run's own
  `metrics_<task>.json` before either figure is drawn (see **Reading the
  calibration figures**).
- `palette.py` — the shared colour definition (see **Colour** above); also a CLI
  that regenerates the swatch sheets.
- `color_palette.py` — the curated-category colour search that produced
  `data/viz/color_choices.json`.

### Reading the taxonomic-coverage panel

- The tree is the project's constructed taxonomy, not an inferred phylogeny, and
  is drawn as a cladogram with no branch lengths.
- Tips are the **deepest resolved clade** of each lineage rather than a fixed
  rank. The lineage table pads trailing `CLADE` fields with `NA` for lineages
  terminating above the eudicot sub-clade ranks, so a fixed rank either drops
  those lineages or over-splits the eudicots. This gives 25 tips, all labellable
  at print size, where family (84) and order (50) are not.
- Some lineages terminate on a name that is an internal node elsewhere
  (*Iris hollandica* stops at "Monocots"; Commelinids and Lilioids sit below that
  same node). Those get an explicit `, unplaced` remainder tip — without it their
  enzymes are absorbed into the internal node and vanish from every bar.
- Panel C is the one that answers the reviewer. A clade can look well covered in
  panel B while resting on very few species: Malvids draws 39 enzymes from 7 of
  its 15 species, 31 of them from *Arabidopsis* alone.
- Clades in red have no characterized entry at all — dataset breadth with no
  functional evidence behind it, which is the reason the figure exists.
- Family names are called out in italics only where one family dominates its
  clade, rather than plotting all 84 families as tips.
- Organism strings below the binomial (`Cistus creticus subsp. creticus`) resolve
  to the parent binomial, since the lineage table is curated at species level. An
  organism that still fails to resolve is printed as a warning, not dropped.

### Reading the taxonomy distribution panel

- Panel A's rows are clades and its segments are families, so bar length and
  segment colour answer different questions: which clade holds the entries, and
  which family inside it carries them. Solanaceae is 81 of the Lamiids' 156.
- Segment labels are dropped by *measurement* after layout, not by a count
  threshold — a family name is printed only where it fits inside its own
  segment. The script reports how many it dropped.
- Clades with no characterized entry have no bar. They are printed with the
  families and species they do contribute, in place of the bar, because the
  absence is the claim the panel is making.
- Panel B's curve flattens at the 67% mark because 28 of the 84 families have
  no entry at all; the vertical rule marks where those begin.

### Reading the taxonomy branch tree

- **Horizontal position is rank, not depth.** The constructed taxonomy is
  rank-consistent — each clade name occupies exactly one `CLADE` column across
  all 219 species, Bryophytes (padded across `CLADE5` and `CLADE4`) excepted — so
  a taxon is drawn in the column it was read from. Angiosperms therefore sits at
  one x whichever lineage reached it, and a lineage that terminates above the
  eudicot sub-clade ranks shows that as a long branch rather than as a tip
  promoted to a rank it does not hold. Branch length is *not* a distance.
- **Every rank is a node**, so Angiosperms, Dicots, Monocots, Rosids and Asterids
  are branch points with subtrees under them. This is the difference from the
  two flattened panels above, where a clade appears only if it happens to be some
  lineage's deepest resolved rank.
- **Tips are orders by default, families on request, never clades.** The two
  ranks are the same tree: dropping rank 9 turns the 84 family tips into the 51
  order tips, every family rolls up into exactly one order, and the 93 nodes the
  two trees share carry identical entry and species totals — so nothing about
  the colouring or the internal branches changes with the switch. What the order
  tips hide is the family concentration inside them (Solanales is 84 entries, 81
  of them Solanaceae), which the script prints rather than draws. Six lineages
  stop at a clade
  that is an internal node elsewhere (*Iris hollandica* at Monocots, *Schisandra
  chinensis* at Angiosperms). At clade tips their entries are absorbed into an
  internal node with no bar to carry them; `plot_taxonomic_coverage_tree.py` is
  the clade-tip figure and pays for it with explicit `, unplaced` remainder tips.
  Every species has an order and a family, so neither of the two offered ranks
  can lose one — and the script asserts that the tip entries sum to the total.
- **Colour is the share of all characterized entries in the subtree**, on a
  fixed 0–1 norm. It starts concentrated at the root and dissipates through the
  forks, so a one-entry clade carries only one entry's visual weight.
  `--value coverage` restores species coverage, and `--value density`
  (entries per species) is available and is drawn on a square-root ramp: its tail
  is long, with Brassicaceae holding 31 entries from 2 species. Subtree *entry
  count* is not offered as a colour — it is a nested sum, so it can only decrease
  away from the root.
- **The tree is drawn as continuous flows, not hard sectors.** Each branch
  blends from its parent's support to its own, and each fork interpolates among
  its children without outlines. Thickness is held in *inches* and converted
  separately for each axis, so it does not drift between the order and family
  versions.
- Branches with no characterized entry anywhere beneath them are grey, off the
  ramp, per the palette rule that zero is not the bottom of a ramp.
- **The species panel is one mark per species**, classed by which side of a
  transfer that species can stand on: characterized entry *and* reference genome
  (31 of 219), entry only (129), genome only (56), neither (3). "Reference
  genome" is `GENOME_DOWNLOAD == "Yes"`, the same test
  `code/orthology/build_orthology_database.py` uses to decide which species can
  contribute *uncharacterized* orthogroup members — so a clade of
  characterized-only species has nothing to transfer to, and a clade of
  reference-only species has nothing to transfer from. The two characterized
  classes take identity steps off plasma; the two uncharacterized ones are
  hollow and off-ramp, since a hollow mark cannot be misread as a dim value.
- Tips of more than 12 species are drawn as one segmented box instead of a dot
  strip, on the same x scale — a box of width 20 ends where 20 dots would. Five
  of the 51 order tips are over the limit. Only the boxes carry a number; a dot
  strip is already countable.
- The three "neither" species (*Lycopersicon esculentum*, *Malus x domestica*,
  *Zea mays B73*) are stale synonyms of species already in the table. They are
  drawn, not dropped, and the script names them: they inflate every "of N
  species" denominator in this figure and in the two panels above it.
- Internal names are dropped by *measurement* after layout when they collide,
  shallower rank winning, so a chain such as Archaeplastida → Viridiplantae
  keeps the more inclusive name. The script reports what it dropped.
- The script also reports any name the lineage table hangs under two parents.
  Chlorophyta currently appears under both Chlorophytic and Streptophytic algae,
  so the label is drawn twice; that is the table, not the drawing.

### Reading the union-group schematic

- The example is chosen by rule, not by hand: the most balanced orthogroup split
  among the clusters that actually straddle a boundary, then the smallest, then
  by name. A 4-vs-1 merge draws one orthogroup as a single dot and shows the
  mechanism less clearly than a 3-vs-2.
- The union envelope is a rounded box rather than a third ellipse, so the two
  levels of grouping are not confusable — and because an ellipse wide enough to
  clear two ellipses plus their labels has to be about twice the area of its
  contents.
- Cross-boundary edges carry a single range label rather than one label each.
  On the current example there are six of them, and labelling all six buries the
  nodes.
- The identities on the figure are asymmetric in the underlying data: MMseqs2
  reports each direction separately and the two differ by a few tenths of a
  percent. The maximum is taken, matching `similarity.pairwise_identity`.

### Reading the two revision figures

- The bootstrap summary JSON names the surviving characterized members
  `by_surviving_donors`, meaning *annotation* donors. That is unrelated to the
  acyl-donor prediction task, so the figure axis reads "surviving characterized
  members" instead.
- Models differ in depth (ESMC-600M 36 layers, ESMC-6B 80), so the depth profile
  shares an x-axis of relative depth and annotates the absolute layer index at
  each peak. The annotated peak is descriptive only — layer selection for the
  reported models happens on inner CV folds, never on held-out data.
- The macro and micro depth panels answer different questions and should be read
  as a pair. Micro pools over (enzyme, node) pairs, so the common acceptor
  classes dominate it: acceptor micro AUPR sits above macro at every depth
  (median gap +0.11 on ESMC-600M, +0.08 on ESMC-6B; peak 0.606 vs. 0.449 on
  ESMC-6B). Donor has two labels and the two averages coincide there (median gap
  +0.004). The *shape* is what matters, and it is the
  same under both — a late rise, a peak at 0.8-0.97 relative depth, and a drop
  at the final layer — so the depth claim does not rest on the choice of
  average. Where they differ is the peak location on ESMC-6B donor, which macro
  puts at layer 60 and micro at 74; with two labels and a flat profile that gap
  is noise, not a finding.

### Reading the endpoint-summary panel

- **One interval everywhere; only the estimand varies.** Every band is a 95%
  percentile interval from a bootstrap over the 52 persisted union groups. The
  ten-seed arms get the same treatment because their ten seeds are stacked as
  bootstrap replicates: each union-group draw scores all ten and averages the
  metrics *within* the draw, so the interval is a confidence statement about the
  seed-mean estimand rather than a description of seed scatter. The point
  estimate this produces is exactly the seed mean already in
  `seeded_panel.json`. A square marker means seed mean, a circle means single
  fit; that is the only difference in how the two are drawn.
- **The seed SD is reported but not drawn.** Each seeded metric carries a
  `seed_sd` in the JSON — the sample SD across the ten seeds, which the
  acceptance gate bounds at 0.02 macro-AUPR. It runs two to three orders of
  magnitude narrower than the bootstrap interval (the random forest's donor
  macro-AUPR SD is 0.0024 against a bootstrap interval of 0.818–0.959), so
  drawing it beside the other rows would make the seeded arms look like the most
  precisely estimated rows on the page when it answers a different question:
  "would a different initialization have changed the architecture ranking".
  Earlier versions of this figure drew the SD; they were misleading and the
  bootstrap replaced them.
- Seeded arms carry no paired contrast in this figure's JSON. A paired interval
  for a seeded method is defined against the predeclared deployment seed, not
  against a mean over ten of them, and `model_selection_tables.py` reports those
  from the seed-0 paired runs.
- **The primary MLP row is fixed once, not selected per endpoint.** The
  d1/w256/ReLU independent-head cell has the largest minimum of the class and
  superclass ten-seed mean macro-AUPR values (and also the largest co-primary
  mean). It is therefore the one MLP row used in every endpoint panel. The
  complete eight-cell architecture panel is moved to the MLP supplement.
- **The shared-trunk MLP is supplementary, not promoted.** It was requested
  after inspection of the registered independent-head panel. It is absent from
  the primary endpoint figures and appears only in the supplementary MLP
  breakout, explicitly labelled `not selection-eligible`.
- **Grid-search and retired arms remain absent, not greyed.** The retired nested
  all-layer LR and the parameter-surface representatives (600M L34 LR, 6B L76
  LR at C=0.1 and C=1.0, 6B L75 cosine kNN k=10) are not drawn. They are
  post-hoc maximin picks over a 299-point grid, chosen after seeing the grid,
  and anything sharing panel A's axes gets compared to the candidates whatever
  the caption says. They are reported in
  `model_selection_parameter_surface{,_representatives}.tsv` and
  `LEARNED_MODEL_JUSTIFICATION.md`. The exclusion is enforced in the arm
  registry rather than by colour, and `code/tests/test_viz.py` asserts that neither
  their labels nor their config hashes can reappear there.
- Ranking metrics in panel B are computed within each stratum's own nodes, so
  they are not comparable across rows or against panel A. The panel B caption
  says so; the AUPR columns are the comparable ones.
- The prevalence baseline is drawn in panel A only, on the AUPR columns only.
  Support and PID strata have their own prevalences, and repeating the global
  line there would give those rows a baseline that is not theirs.
- The donor task has two nodes. Hit-rate@3 is then 1.0 by construction, so the
  column is dropped rather than drawn; both donor nodes also land in one support
  bin, so panel B is dropped rather than shown as a single row.

### Reading the calibration figures

- Both scripts require `--run`. The chosen run determines the model size,
  embedding layer or fold-adaptive procedure, and OOF score surface; neither
  script silently defaults to layer 35. The run is written into the JSON
  sidecar so calibration maps from different layers cannot be conflated.
- The calibrated matrices are not persisted by the harness, only the scalars
  are, so `calibration_source.py` recomputes them. The reconstruction is
  verified against the run's published cross-fitted ECE, node count, observed
  hierarchy-order diagnostic, and deployment-map diagnostics on every
  invocation; the figure refuses to write if they disagree. Runs predating the
  deployment-calibration block are reconstructed in full and the absence is
  reported, not treated as a mismatch.
- A negative slope is
  strictly decreasing, so it reverses that node's raw ranking rather than
  rescaling it; those nodes are drawn dashed in the acceptor map panels and as
  crosses in the shaded half-plane of the parameter panel. The exact count is
  run-specific and is recorded in the sidecar. This is the
  concrete reason the charter's 2026-08-08 amendment moved rank metrics off the
  calibrated branch, and it is why the deployment map's rank-preservation check
  is run before the bundle ships.
- The three ECE values in panel G are not interchangeable. The cross-fitted
  value is the honest estimate for a new candidate. The deployment value is
  measured on the rows its own maps were fit on and is optimistic by
  construction. The uncalibrated value is what Platt scaling is being credited
  with removing. No hierarchy score correction is shown or reported.

## Conventions

Per `code/conventions.md`, figures are emitted as `.svg` wherever the backend
supports it, with `.pdf` as an additional print copy for complex or multi-page
layouts. PNG is preview-only and never the primary publication artifact. Model
colors are kept consistent across figures.
