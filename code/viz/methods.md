# Methods — Visualization

## Purpose

Figure generation for the manuscript is organized as
`results/figures/<module>/<manuscript-section>/`. Shared visual assets live in
`results/figures/shared/`. Near-final assembled figures have their own destination,
`results/manuscript_figures/`, with `figure5` and `figure6` prefixes. Module
folders retain the underlying analysis figures and prediction-only exports.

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
  a per-level column such as `micro_aupr_superclass`. AP columns carry their
  own prevalence baseline; the MCC panel draws the no-skill line at 0 instead,
  since MCC has no prevalence baseline to beat. A derived column with no
  baseline of its own borrows macro AP's, and the annotation says so.
- `plot_sensitivity_map.py` — the (layer, C) response surface from
  `code/ml/sensitivity_map.py`. `--metric` takes `macro_aupr` (default),
  `micro_aupr`, `macro_mcc` or `micro_mcc`. Everything except macro AP is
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
  classes dominate it: acceptor micro AP sits above macro at every depth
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
  acceptance gate bounds at 0.02 macro AP. It runs two to three orders of
  magnitude narrower than the bootstrap interval (the random forest's donor
  macro AP SD is 0.0024 against a bootstrap interval of 0.818–0.959), so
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
  superclass ten-seed mean macro AP values (and also the largest co-primary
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
  says so; the AP columns are the comparable ones.
- The prevalence baseline is drawn in panel A only, on the AP columns only.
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

### Preliminary assay predictions on reference distributions

`plot_assay_prediction_violins.py` plots every acceptor-superclass head in the
fixed-L33 corrected-Platt reference archive. Its 8,897 unique reference
enzymes match `data/orthology/unchar_BAHD.fa` exactly. By default, the violin
background now uses the frozen candidate-selection `core_95pct_qc_pass`
rule, applied to all reference enzymes across both orthogroup types:
length 419–512 inclusive, mean pLDDT ≥0.8818650126457215, fraction of residues
below pLDDT 0.70 ≤0.11891451831750335, and an HxxxD motif. These bounds come
from the 337 characterized BAHDs: 2.5th–97.5th percentiles for length,
2.5th percentile for mean pLDDT, and 97.5th percentile for low-confidence
burden. The joint gate need not retain exactly 95% of either population.

`--background 100` produces the `_qc100` alternative using the complete
characterized-reference bounds: length 293–591, mean pLDDT
≥0.7953101992607117, low-confidence fraction ≤0.2413793103448276, and the
same motif requirement. This is a broader envelope, not a more stringent
confidence cutoff. `--background all` reproduces the unfiltered distribution
under an `_all` output prefix. Both filtered versions use unrounded confidence
records from the fold store and thresholds from the frozen QC-baseline JSON.
Lengths deliberately retain the original candidate-review convention
(FASTA string length, including a terminal stop marker where present).
Missing structure confidence fails the filtered gate. No score, species,
lineage-depth, or manual experimental-suitability filter is imposed.
An all-reference `.background.tsv` records metrics, each gate, and inclusion
for every ID; the JSON records thresholds, counts, missing structures, and
source hashes. All eight assayed enzymes must pass the requested background.
The current inputs retain 5,154 enzymes at 95% and 6,576 at 100%; the
95% set is nested within the 100% set. Recomputed flags agree exactly with
both saved candidate-review tables (8,703 reviewed rows in total).
The available unfiltered count is 8,897 rather than the originally requested
8,911; each figure displays its actual filtered count.
Plasma fill encodes the number of unique training enzymes with each positive
superclass label, summed from `y_true` in the matched 337-enzyme training/OOF
archive. This counts enzymes, not reactions or database entries. Classes are
ordered by descending support. All 21 superclass heads are included, including
heads excluded from the original ranking by its positive-slope rule.

Violins use Scott-bandwidth Gaussian KDE with reflection at probability
boundaries, clipped to the observed score range and normalized to equal maximum
width. The 24 numbered points follow the frozen assay panel's global order and
three recorded acceptor-superclass hypotheses; exact probabilities come from
the same reference archive. Only horizontal positions change to avoid overlap.
Solid black rings indicate G2/flavonoids and G6/isoflavonoids, called Confirmed
in the preliminary workbook; dashed rings indicate probable G7/steroids and
G8/ornithine-alkaloid activity. Tentative G1/polyamine evidence remains unringed.
These manually curated calls refer to acceptor-class evidence and do not
validate donor predictions, exact structures, physiological substrates, or
cross-class probability calibration. G numbering assumes the frozen global
order, consistent with the assay panels. One injection per sample precludes
replicate-based uncertainty. Editable SVG, PDF, preview PNG, point/class TSVs,
and source hashes are emitted under `results/figures/assay/`.

### Assay structures paired with preliminary reactions

`code/ml/assay_residue_contributions.py` reconstructs ESMC-600M layer-33
contextual residue embeddings for the seven enzymes with any non-rejected
signal in the combined workbook's curated Summary. G3 has no such signal.
G4/G5 are retained only because the summary includes them in a shared tentative
succinylspermidine signal. Nine enzyme/superclass views are required because
G6 and G7 each have signals in two acceptor superclasses. G7's weak daidzin
feature is treated as tentative, separately from G6's probable assignment.

For residue embedding `h_i`, training mean `mu`, scaler `s`, linear-head
coefficients `w` and intercept `b`, and Platt slope/intercept `a,d`, contributions
are `c_i = a * dot(h_i - mu, w/s) / L`. Their sum plus `a*b+d` reconstructs
the calibrated logit. Rank percentiles of the **signed** contributions are
computed within each enzyme/class and mapped to plasma. High rank means
greater support relative to other positions, not greater absolute influence.
These are contributions of contextual embedding positions at mean pooling;
they are not independent amino-acid effects, mutation sensitivities, binding
contacts, catalytic residues, or compound-/donor-specific attributions.

The reference FASTA contains trailing stop characters that the original
embedding pipeline retained as model input. Reproduction preserves these
positions, reports their contribution separately, and excludes them from
PDB coloring and amino-acid ranks. The PDB sequence is checked residue by
residue against the terminal-stop-stripped FASTA. Structure B factors are
overwritten only in explicitly named `_rank.pdb` output copies; original
structures remain unchanged and pLDDT is retained in the residue table.

Native ESMC's CUDA loader uses bfloat16 even when the embedding job's metadata
says float32. Reconstruction uses bfloat16 on CPU, converts hidden states to
float32 before pooling, checks relative embedding RMSE <= 0.01, and requires
absolute probability drift <= 0.005 from the frozen predictions. The
decomposition must reproduce the recomputed probability within 1e-5. Actual
drift, baseline, terminal-token contribution, source hashes, and per-residue
values are recorded under `results/assay/residue_contributions/`.

`plot_assay_structure_reactions.py` renders the full ESMFold2 structures with
PyMOL 3.1.0a0, aligned to G7 for consistent initial orientation. It emits
ray-traced PNGs, editable PSE sessions, replay PML scripts, and rank-coded PDB
copies. RDKit 2024.9.6 draws PubChem CID-sourced substrates and the proposed
DOC 21-O-isobutyrate product; formula C25H36O4 is checked explicitly. Other
products are named without inventing their unresolved acylation positions.
Isobaric alternatives and shared/background-contaminated signals are labeled.
SVG composites retain editable text and vector chemistry with embedded PyMOL
rasters; librsvg (`rsvg-convert` 2.50.7) exports PDF and preview PNG. Individual
views, three page-sized panels, a complete overview, and a reaction manifest
are emitted under `results/figures/assay/structure_reactions/`.

PyMOL and RDKit are pinned in `fz.yaml`. The BioHPC software catalogue and
local `/programs` were checked: no PyMOL installation was found, and the local
RDKit 2013 installation does not provide the project's Python 3.11 drawing
stack. The native ESMC and model weights already installed in `fz` are reused.

Per `code/conventions.md`, figures are emitted as `.svg` wherever the backend
supports it, with `.pdf` as an additional print copy for complex or multi-page
layouts. PNG is preview-only and never the primary publication artifact. Model
colors are kept consistent across figures.

### Production acceptor-prediction violins

Regenerate prediction panels A–B using the documented eligible review pool:

```bash
conda run -n fz python code/viz/plot_assay_prediction_violins.py --background eligible --production
```

Production defaults to `--background eligible`. The
`acceptor_prediction_violins_eligible_production` outputs contain exactly the
union of rows in the original charless-OG and characterized-OG review tables
passing `core_95pct_qc_pass = 1` and `og_lineage_depth >= 0`: 4,453 enzymes
(1,289 from uncharacterized OGs and 3,164 from characterized OGs). These are
the common eligible review options before manual portfolio selection and
functional-expansion prioritization. Sorting and manual choices are not
additional background filters. All eight assayed enzymes belong to this pool.
The older `_qc100_production` figure uses a broader population and is not the
candidate-selection panel.

Membership is taken directly from the original review tables using their
shared workbook eligibility function. The script rejects duplicate review
IDs or IDs missing from the prediction archive, independently recomputes
full-precision QC and requires agreement with every saved review-table QC
flag, and asserts exact set equality between included background IDs and
eligible review IDs. The exported `.background.tsv` records review membership,
cohort, lineage depth, original QC flag, recomputed gates, and inclusion for
every reference sequence. The manifest records the table hashes, filters,
cohort counts, and successful equality checks.

Eligible production now delegates to `plot_main_figure6.py`. It writes the
predictions-only 8.5 × 11 inch page at the existing
`acceptor_prediction_violins_eligible_production` prefix, and the complete
8.5 × 11 inch page as `results/manuscript_figures/figure6.{pdf,svg,png}`. The
dedicated command is:

```bash
conda run -n fz python code/viz/plot_main_figure6.py
```

Panel A shows the actual production layer-33 Platt maps beside the donor-type
violins in B. Panel C spans its own row below A/B and contains the
acceptor-superclass violins. A loads the two donor and 21 superclass maps from
`data/ml/exploratory/l33_corrected_platt_42b4df69afe1_reference/matched_platt_{acceptor,donor}.json`,
the exact calibrators applied to the B/C predictions. These maps were fitted
on LR decision scores with count-smoothed targets and no penalty. The square
panel A plots the sigmoid of the LR decision score on its horizontal axis
and the Platt calibrated score vertically. A gray diagonal marks equal
scores. Both axes in A and the y-axis in C span 0–1 in 0.2 steps. Curve
domains come from the matched fixed-layer-33 LOUGO@70 out-of-fold predictions.
Support colors share the B/C scale. Negative slopes use dotted curves.
Panel C includes the 17 superclasses with fitted positive slopes and their
associated assay markers. Direct labels identify both donor types and the
three acceptor curves with the highest calibrated scores over their observed
domains. The figure
manifest records both calibrator sources and matched OOF archives.
The measured layer-35 LOOCV heatmap now appears in Figure 5H, with its tables
under the `figure5_loocv_heatmap` prefix. Figure 6 no longer loads LOOCV
predictions or offers a heatmap-placeholder option.

The donor and acceptor violins use the same eligible IDs. Both
prediction plots use axis labels and omit plot titles. The predictions-only
export retains the full letter-size canvas with blank space below the plots.
Scores are read directly from the matched fixed-L33 Platt
archives. Donor lines connect each assayed enzyme's aliphatic and aromatic
scores, using their actual horizontally packed marker positions. These scores
are separately calibrated and need not sum to one; connecting them does not
establish statistical independence. Violin colors use a shared plasma scale
for training-positive enzyme counts (0–188), covering both tasks. The color
bar uses the label “Positives per label” and ticks at 0, 50, 100, 150,
and 188. Donor violin half-width is 0.14 category units; acceptor half-width
remains 0.40. Donor and acceptor axes are 2.55 and 1.65 inches tall,
respectively, with y-limits of 0–1. Violin outlines and all four panel spines
are black at 0.65 pt. Numbered markers use
6.5 pt bold numerals, 144 pt² triangles, and 77 pt² circles. Numerals are shifted
down by 2.1 pt inside triangles and 0.5 pt inside circles. The original acceptor
class order is retained. Panel C reserves 0.60 category units to the left of
the first violin; frame-aware packing keeps markers inside this tighter margin;
panel B retains its 0.65-category margin. Horizontal packing explores 24 deterministic
arrangements and uses constrained least-squares placement to keep markers
near their own violins, preserving every score. Pair-specific collision
constraints use triangle/circle silhouettes scaled to 88% of displayed size,
with no added gap, allowing modest edge overlap. Displayed marker sizes and
scores are unchanged. Black marker bodies and numerals are drawn above
all gray marker components, independently of input order. Follow-up symbols
are drawn above all markers at 8.5 pt, offset 6 pt right and up, with a white
outline to preserve visibility over violin fills.
The manifest reports the maximum horizontal displacement for each task.
The slope key sits in the upper-left corner of the 2.55-inch square panel A.
The marker key and OG cohorts appear as six aligned rows in a box to the right of panel B.

Black numbered markers denote the union of previous confirmed/probable calls
and the six assays identified by the user as successful in
`results/assay/Fig_EnzyAssay.pdf`. Gray denotes the remaining predictions,
including tentative signals. This adds the successful G4 isoflavonoid and
G8 Small peptides scores outside their frozen top three, yielding 26 acceptor
points, six supported.
The 16 donor points include five supported enzyme/type combinations. The
user's correction that G6 has no aliphatic activity overrides its historical
workbook call; G6 is gray for aliphatic and black for aromatic. This correction
is recorded in the donor table's `support_note` and the manifest's
`support_corrections`; the source workbook/table is retained as historical evidence.
G8 glycine/palmitoyl-CoA maps to the NPClassifier superclass `Small peptides`
(class `Aminoacids`, pathway `Amino acids and Peptides`). The direct classification
of glycine SMILES `NCC(=O)O` is cached in `results/assay/glycine_npclassifier.json`;
the manifest includes that record and its source hash. Panel C shows G8's actual
calibrated `superclass::Small peptides` prediction. Its chromatogram and
aliphatic donor support are also retained. Original calls remain in
`previous_outcome` and `previous_evidence`; updated evidence and display calls
are exported separately. The script does not re-adjudicate spectra or raw data.

A numbered triangle (legend: “New to OG”) identifies a donor type or acceptor
superclass absent from that candidate's OG's recorded labels, using the frozen
`og_recorded_donors` and `og_recorded_superclasses` review fields. This denotes
a predicted activity outside the recorded baseline, independently of product
support. Enzymes 1–5 come from uncharacterized OGs with empty recorded label
sets, so all of their predicted labels receive novelty triangles. The exported
`new_to_og` flag records the shared triangle rule; `og_activity_status` retains the
distinction between uncharacterized OGs and expansion of characterized OGs.
Black/gray fill retains the
independent product-support encoding. Enzymes 6–8 come from
characterized OGs.

Panels D–I reproduce all six supplied chromatograms in two rows of three,
in enzyme-number order: G2, G4, G6 across D–F, then G7, G8, G8 across G–I,
with EV controls, peak arrows, and spectrum insets retained.
The chromatograms use Figure 4D–G's pink (#cb4777) enzyme traces, cyan
(#00aeef) EV traces, open axes, and gray dashed offset guides. The trace
and axis strokes use Figure 4's line weights scaled to the panel width.
Reaction titles, axis labels, and horizontal G/EV labels use Arial. The
original vector coordinates and spectrum insets are carried through from
the source artwork. Gene IDs and quantifier m/z
values are retained in `figure6.assays.tsv` and `figure6.json`.
The source crop includes extra left space for the two-line intensity label.
Each assay viewport is 2.30 × 1.50 inches, with 1.55 inches between rows.
An asterisk beside G8's supported Small peptides point and a dagger beside G4's
isoflavonoid point in panel C identify successful follow-up assays outside the
frozen top three. G8's third-ranked Ornithine alkaloids point has no asterisk.
G4 isoflavonoid testing was added after a
suggestive flavonoid product signal; glycine was followed up after product
formation above vector controls. The chromatograms have no added symbols or
follow-up footnote. The caption and manifest retain the full explanation.
The acceptor points table exports `caption_symbol` for the two marked points
and flags both G4 isoflavonoids and G8 Small peptides with `follow_up_assay`.
Poppler
`pdftocairo -svg` converts the source PDF; crops and panel mapping are recorded
in `figure6.json`. Standard-library XML composition and librsvg
`rsvg-convert` retain the source vectors and embedded raster spectrum insets.
PDF conversion explicitly sets 72 dpi so SVG points map to PDF points and the
exported page is exactly 612 × 792 pt; PNG previews use 144 dpi.
Source-PDF numeric ticks are outlined by Poppler; replacement chromatogram
labels, prediction labels, and added panel letters remain editable SVG text. PDF is the print copy and PNG is a preview.
The manifest records source hashes, support and novelty definitions, and
minimum marker separations. Companion acceptor/donor point tables, an enzyme
key TSV, and `figure6.caption.txt` retain the full interpretation and mapping.

## Main Figure 5

`plot_main_figure5.py` composes a single 8.5 × 11 inch page in four rows:
A–D, E, F–H, I–J. It exports `figure5.{pdf,svg,png,json}`, endpoint values,
paired differences, and LOUGO@70 heatmap TSVs under `results/manuscript_figures/`.
The `--output` option can override the destination; the module directory
continues to supply the source measurements.
Text is Arial at 8 pt, with bold italic 16 pt panel letters and smaller heatmap
labels inherited from the original Figure 6 layout. Axes are labeled
and plot titles are omitted. The PDF embeds Arial; SVG retains editable text.
Supply `--font-dir` if Arial is not installed. A bottom caption describes all
panels.

A redraws the measured union-group example from `union_group_stats.json`.
The dashed boundary is labeled “Union Groups (UGs)”; magenta edges indicate
≥70% identity. B now displays nearest-characterized Foldseek lDDT similarity,
increasing from 0.4 to 1.0, instead of embedding cosine distance. C retains sequence
identity (1 minus the cached distance), its 0.70 union-group bound, and the
explicit count of 2,095 missing deployment alignments. B/C use 0.025-wide bins,
per-bin probability normalization, deployment stacks by characterized OG-mate
status, and median markers. Their shared legend remains between the panels.
These similarity summaries are proxies for transfer difficulty, not measured
prediction errors or proof of calibration.

`code/ml/applicability_foldseek.py` builds `data/ml/applicability_foldseek.json`.
Characterized distributions reuse `characterized_foldseek.npz`, excluding self
for ungrouped retrieval and the complete persisted union group for LOUGO@70.
Deployment queries use the same 8,897 reference sequences as the identity panel;
the existing structure audit validates FASTA/manifest/confidence/PDB agreement.
The preferred fold stores, 3Di-only alignment, pLDDT seeding mask (0.70),
exhaustive search, permissive E-value ceiling, and Foldseek version match the
structural baseline. The maximum lDDT among characterized targets supplies each
query's similarity. Missing structures or alignments are counted and omitted
from the histogram, never assigned zero. The cache preserves source hashes,
ID-aligned deployment regimes, missing IDs, and search settings; companion TSVs
retain the structure audit and raw alignments. Build it once before Figure 5:

```bash
conda run -n fz python code/ml/applicability_foldseek.py
```

Panel E shows the labeled database, LOUGO@70 cross-validation, 20,000 paired
bootstrap draws with replacement, and the macro and micro AP comparisons.
The bootstrap schematic shows repeated union-group selections. Its interval
glyphs illustrate the method rather than showing measured results.
Panels F–H show LOUGO@70 donor macro AP, acceptor-superclass macro
AP, and acceptor-superclass micro AP. Panel I shows fixed-layer
sensitivity with 95% percentile bands. Panel J uses the current LOUGO@70
ESMC-600M logistic regression run at layer 35 and C=0.1. The heatmaps order
the 21 current benchmark superclasses by descending positive-enzyme count,
with ties ordered by superclass name. Bold indices connect the true-label rows
to predicted-label columns. Each cell is the mean direct held-out score
for its column among enzymes positive for its row. A circle marks each
row's highest score and is filled on the diagonal. Exact ties use the first
column in display order. The cell table flags these cells with
`is_row_maximum`, and the manifest records the top predicted class per row. Multilabel
enzymes contribute to every applicable row; rows need not sum to one. No post-hoc
calibration, clustering, or threshold markers are applied. The
`figure5_lougo_heatmap.tsv` and `_cells.tsv` exports preserve the matrix and
row-positive counts. Platt maps now appear in Figure 6A. The manifests record
sources, hashes, values, layout choices, and statistical semantics.

The same command also writes `supplementary_figure6`. Panels A–C
show unguarded LOOCV donor macro AP, acceptor-superclass macro AP,
and acceptor-superclass micro AP. Panel D uses the same current layer-35,
C=0.1 LOOCV predictions as A–C. The supplement has its own paired differences,
endpoint values, heatmap tables, and provenance. Use
`--supplementary-output` to override its path.

## Assembled manuscript set: Figures 1, 2, 4, 5, and 6

The canonical near-final outputs are `results/manuscript_figures/figureN.pdf`,
with editable SVGs, PNG previews, captions, provenance JSONs, and companion
measurement tables. One command builds the full requested set:

```bash
conda run -n fz python code/viz/generate_manuscript_figures.py
# A subset, or an individual script:
conda run -n fz python code/viz/generate_manuscript_figures.py --figures 1 2 3 4
conda run -n fz python code/viz/plot_main_figure2.py
```

`manuscript_style.py` defines Arial 8 pt for axes, ticks, legends, and
captions, and 16 pt bold italic for panel letters. Internal network and tree
labels, OG count and lineage callouts, prediction-marker numerals, and labels
in supplied assay artwork use panel-specific sizes. Builds require Arial and
accept `--font-dir`. This host defaults to the cache in
`scratch/figure5_review/arial`. Pages are US Letter, 612 × 792 pt. Builds
validate typography and page bounds.

Computational panels derive their positions and ordering from source data on
each build. Figures 1, 2, and 4 use `manuscript_database.py`. Figures 1 and 2
default to `data/database/BAHDv8.pfam.og.json`, the snapshot used to build the
training labels and by the FuncPred-OG evaluation. Figure 1A plots 416 of 430
enzyme entries after omitting 14 single-entry Phytozome species. Dashed rules
mark the Phytozome boundary in A and the donor–acceptor boundary in B.

Figure 1B uses `substrate_classes_by_seq.py` to deduplicate compounds by
SMILES. It counts 15 steroid and 21 unclassified acceptor structures. The
donor count includes compounds recorded in both donor and product roles.
Caffeoyl-CoA, feruloyl-CoA, and p-coumaroyl-CoA gained product flags in BAHDv8
and retain their aromatic donor flags and observed donor reactions. Counting
these roles independently restores the 39 aromatic donors reported in the
original panel.

Figure 2 uses `acceptor_superclass_donor_network.py` to rebuild the current
counts and graph. It counts distinct normalized acceptor names in reactions
with an included donor. The `(p)` suffix indicates that an NPClassifier
pathway substitutes for a missing superclass. Free CoA and its aliases are
excluded, and the graph requires a recorded donor role and a single assigned
donor type. The four BAHDv8 donors with neither type are the generic
`acyl-CoA` and three acyl glucoses. Their exclusion reduces the network
from 244 to 240 edges. The generic `acyl-CoA` was the sole donor for two
unclassified acceptor names. The resulting network counts 19 steroid and
45 unclassified acceptor names. The vector heatmap defaults to donors with
at least three acceptor categories, configurable with `--heatmap-min-degree`.
Filled black circles mark aliphatic donors and open rings mark aromatic donors.

The heatmap dendrograms use average-linkage Euclidean clustering of binary
presence. The network initializes donors first and acceptor categories second,
in alphabetical order within each group. It computes a weighted NetworkX
energy spring layout with seed 0, 1,000 iterations, spring distance 1,
and gravity 1. The plotted axes are reversed to keep the phenolic highlight
below the acetyl highlight. Donor labels use short leader lines and are
placed using the plotted marker and text bounds. The dashed ellipses follow
the two sets of relationships highlighted in panel B of the original preprint
(page 27 of `2026.06.09.730906v1.full.pdf`). The archived 217-edge weighted
graph identifies the endpoints in the preprint's vector paths.
`data/viz/manuscript/figure2_original_ellipse_overlap.tsv` records the portions
of those edges inside each oval, with 0 at the donor and 1 at the acceptor.
The ellipse fit uses seed 0. It prioritizes the original enclosed node centers
and matches the highlighted segments in the plotted layout. The figure JSON records the
reference memberships and fitted ellipse parameters. Donors and numbered
single-compound acceptor categories share
an 85 pt² marker area. Each additional unique acceptor compound adds 8 pt².
The node TSV records each marker area.

To compare against an archived database snapshot, pass `--compare-db` to
`plot_main_figure2.py`. It writes `figure2_comparison.json` and
`figure2_edge_changes.tsv` using historical donor inclusion for the baseline.
Edge keys use canonical donor names and acceptor category labels. The comparison
reports cell counts and presence changes on the common heatmap labels, and
compares the dendrogram merge distances for every pair of shared labels.
The archived `BAHDv7.pfam.og.struct.json` reproduces the manuscript's 217 graph
edges and both heatmap orders. To render that graph with a historical title
and caption, use `--historical --db /path/to/BAHDv7.pfam.og.struct.json
--output results/manuscript_figures/figure2_v7.pdf`.

Figure 3 and Supplementary Figure 10 use `plot_main_figure3.py` to draw
independently inferred maximum-likelihood trees. Figure 3 includes only the
Pfam-passing database BAHDs. The supplementary tree adds SlSpmHT and ZmPHT
from Figure 4 and G1–G8 from Figure 6. Bold labels mark the added tips.
The displayed activities come from the successful
assays in those figures. OG sectors use the database membership in both
trees, and shared substrate rings follow the same order.

Both trees are rooted on the *Chara braunii* HQT-like sequence. Sibling
rotations follow the tip order of the earlier manuscript tree as closely
as the inferred splits allow. All tips share a radius, and internal radii
follow topological height. The script draws the branches, bootstrap
markers, OG sectors, clade outlines, and substrate rings as vectors.
Companion TSVs record the annotations in clockwise tip order.
Use `--itol-prefix` to supply a different rooted tree and annotation files.

Figure 4 reads `BAHDv8_OG.json`, the lineage table, and the numerical OG PID
TSV. The builder checks OG identifiers and membership counts and reports
unavailable identities. In A, named callouts identify highlighted lineages,
and bar-end labels pair total OG counts with characterized percentages.
B reconstructs the tomato lineage cladogram, counting its sequences in
uncharacterized OGs by narrowest common lineage. C uses the current MMseqs2
pairwise identity table.
Counts, identities, and tree tip order may differ from the manuscript because
the figure builders use the current data. Source hashes and plotted tables
accompany each figure.

Supplied assay illustrations are the user-authorized artwork exception.
Figure 4 incorporates `data/viz/assays/figure4_assays.pdf`; Figure 6 incorporates
`results/assay/Fig_EnzyAssay.pdf`. Neither uses assay path positions to infer
numerical measurements. Figure 6 reads assay evidence from the ranked-activity
evidence TSV and the supplied-panel manifest in `data/viz/assays/`.
The older `manuscript_reference.py` and reference importer remain historical
utilities and are not called by the manuscript entry points or runner.

Figure 5 now uses the shared typography throughout, including heatmap axes and
colorbar. Its heatmap moves right to fit the 8 pt row labels. The original
numerical endpoint, paired-difference, and heatmap data are unchanged.
Figure 6 uses the same Arial axis/legend sizes and a full print caption, with
its panels repacked to leave caption space. Acceptor labels rotate 45 degrees;
its six chromatogram viewports are 2.30 × 1.50 inches, separated by 1.55 inches
vertically. Original trace coordinates and spectrum insets are preserved;
retyped chromatogram ticks/axes/trace labels render at exactly 8 pt. The
Figure 4D–G pink/cyan colors and open axes remain. The 6.5 pt numbered prediction
markers remain internal artwork, with actual calibrated probabilities unchanged.
These shared-style specifications supersede the earlier layout sizes above.

## Supplementary Figure S3, kNN neighbourhood sensitivity

The manuscript kNN figure is `results/manuscript_figures/supplementary_figure3.pdf`.
It uses the current layer-35 benchmark labels and the same LOUGO@70 folds as
the main comparison. Build the benchmark grid and render the numbered figure:

```bash
conda run -n fz python code/ml/knn_grid_scan.py --benchmark
conda run -n fz python code/viz/plot_supplementary_knn_sensitivity.py
```

## All-method LOUGO@70 supplementary performance comparison

`plot_supplementary_performance.py` writes donor Supplementary Figure S4 to
`results/manuscript_figures/supplementary_figure4` and acceptor superclass
Supplementary Figure S5 to `results/manuscript_figures/supplementary_figure5`.
Each figure has a one-page US Letter PDF, editable SVG, PNG preview, and caption.
Pass `--combined-pdf` to also export `supplementary_performance.pdf` with both pages.
There are eight learned models and four baseline arms: MMseqs2, Foldseek,
cosine embedding kNN, and Euclidean embedding kNN (both k=5). Baselines are
grouped below a horizontal rule and use yellow points. Purple denotes ESMC-600M
models, rose denotes ESMC-6B, and orange denotes ESM3 inputs. All seven metric
panels use capped marginal 95% intervals in a black frame. The dashed vertical
line marks prevalence in the AP panels. All comparison
brackets are black. Brackets are grouped by the upper row, top to bottom,
and ordered shortest to longest within each group, with a small group gap. Global-configuration LR remains excluded. All eight learned models, including ESM3
function-logit LR, are tested only against the four baselines. Model–model
and baseline–baseline pairs are excluded.

```bash
conda run -n fz python code/viz/plot_supplementary_performance.py
```

Acceptor superclass shows macro AP and micro AP above a shared row of
Precision@3, Recall@3, and Hit rate@3 panels. Recall@3 averages the fraction
of recorded positive labels recovered by the top three predictions per enzyme
with at least one recorded label. Donor shows macro AP and Precision@1.
Macro AP compares each of eight models with all four baselines on each
endpoint, for 64 contrasts. Superclass micro AP adds 32 model–baseline
contrasts. All reported paired calculations use the shared matrix of
20,000 PCG64 seed-0 draws of the 52 union groups.

A black bracket marks a model–baseline comparison whose paired 95%
percentile interval for the AP difference excludes zero. Each bracket is labeled with
[lower, upper] in model-minus-baseline AP units. The comparisons
are exploratory, and some of the marked differences may be false positives.
Ranking panels summarize individual methods.

The companion quartile tables compare fixed ESMC-600M LR (L35, C=0.1) with all four baselines across
empirical, tie-preserving quartiles of positive-enzyme count per superclass
node, using `summary_figure_stats.empirical_quantile_bins` and the same node
partition for every arm. The tables record macro AP, marginal 95%
group-bootstrap intervals, prevalence, and counts and ranges for each quartile.
The same 337 enzymes and full 52-group draw stream are used for
each node subset; single-class nodes are jointly omitted within each draw.
Quartile intervals describe method performance within each support stratum.
These historical diagnostics are exported as TSVs. Supplementary File 7D and 7E use
the per-label AP values and Theil–Sen fits from Supplementary Figure 7 for both
leave-one-union-group-out and leave-one-enzyme-out evaluation.

Each bootstrap AP estimate uses `sklearn.metrics.average_precision_score` on
the original enzyme rows, with each enzyme’s group multiplicity passed once
as `sample_weight`. This is equivalent to scoring the replicated rows with
unit weights. Ten-seed methods average metrics within
each draw. Tests compare weighted estimates, paired intervals, and quartile
intervals against canonical `group_bootstrap_metrics`.

The companion workbook contains 96 aggregate paired contrasts (64 macro,
32 micro), paired difference intervals, figure values, quartiles, node
membership, node retention, validation, and calculation definitions.
Matching TSVs and the compressed paired-draw table are written alongside it.
The JSON records input hashes, the shared draw digest, and quartile definitions.
`--render-only` uses saved figure values and contrasts without recomputing them.

Each ESMC method label names its input layer (35 for ESMC-600M, 79 for ESMC-6B),
including both embedding kNN baselines. ESM3 labels identify the final embedding,
function-head logits, or their combination. Each LR label includes C=0.1.
Workbook method/comparator columns use the display names, with `method_id`
and `baseline_id` preserving registry keys. TSVs retain registry keys and add
`method_label`/`baseline_label` columns, including in the raw draw tables.

## Supplementary Figure S8, late-layer sensitivity

`plot_supplementary_configuration_selection.py` now displays fixed ESMC-600M
union-group cross-validation predictions with group-bootstrap uncertainty.
It no longer reads the global-configuration selection run or uses its
five-partition scores. The figure focuses on donor and acceptor superclass.

```bash
conda run -n fz python code/ml/late_layer_bootstrap.py --n-jobs 2
conda run -n fz python code/viz/plot_supplementary_configuration_selection.py
```

The computation uses the current pinned ESMC-600M run's enzyme order, label
matrices, group-support eligibility, and all 52 persisted LOUGO@70 folds.
For each layer 31–35 and C in {0.01, 0.1, 1}, the standard evaluation harness
fits a fixed L2/lbfgs logistic head, with scaling inside each training fold,
no tuning, and complete held-out predictions. Only the two donor nodes and
21 superclass nodes are fitted. The L35/C=0.1 prediction matrix is reused
from the matching current reference run. Prediction caching records source
hashes and NumPy/scikit-learn versions; the `fz` environment matches the
existing evaluation's scikit-learn version.

All 15 configurations reuse the same stored 20,000 union-group bootstrap draws
(seed 0) as S4 and S5. Their digest is recorded in the provenance. Bootstrap
samples resample all enzymes within the sampled union groups; models are not
refitted during bootstrap. Macro AP is recomputed per draw, excluding
single-class nodes identically across configurations. Weighted bootstrap
calculations are checked against the canonical metrics on materialized
replicate rows for five draws of every configuration and endpoint.

A/B show point-estimate heatmaps using reversed plasma (higher performance
is darker), with separate endpoint scales. C/D show the corresponding depth
profiles and 95% percentile confidence bands. Outlines/stars identify the
existing deployment setting, L33/C=0.1; this sensitivity analysis does not
choose a new configuration. The caption describes the scientific design,
measurements, and uncertainty without selection-registration commentary.

The `results/manuscript_figures/supplementary_figure8`
prefix supplies PDF, editable SVG, PNG, caption, provenance JSON, values
with confidence limits, a paired-comparison TSV, validation results, and a
compressed table of all bootstrap estimates. All 105 pairwise configuration
contrasts per endpoint use the same draws. The comparison table includes
paired 95% percentile intervals for the differences. These comparisons are
exploratory and may include false positives. Source predictions
and the computation manifest remain under
`data/ml/eval/late_layer_bootstrap_current/`. The obsolete outer-selection
figure sidecar is removed when the new figure is rendered.

### Figure 5 retrieval and endpoint estimates

`plot_main_figure5.py` places sequence identity in B, Foldseek lDDT in C,
and Euclidean distance in D. Generate the Euclidean cache with
`conda run -n fz python code/ml/applicability_euclidean.py`. It uses layer-35
ESMC-600M embeddings, per-feature population z-scores fit on the characterized
population, and no L2 normalization. Self exclusion, union-group exclusion,
and deployment orthogroup strata match the existing retrieval comparison.
The workflow is shown as a schematic in E.

D uses 5-unit stacked histogram bins and 2.5-unit step histogram bins on a
reversed 80–0 axis, with ticks every 5 and tick labels every 10.
Histogram weights use the full deployment population, including the tail
outside the displayed range.

F–H compare ESMC-600M LR with sequence NN, structure NN, and
distance-weighted cosine and Euclidean ESMC-600M kNN (both k=5) under
LOUGO@70. Supplementary Figure S6A–C shows donor macro AP,
acceptor-superclass macro AP, and acceptor-superclass micro AP using
unguarded LOOCV. The LOOCV predictions
use scaling fitted within each training fold for LR and kNN.

`figure5_endpoint_stats.py` scores both regimes on the same 20,000 seed-0
draws of the 52 persisted union groups. Bands show marginal 95% group-bootstrap
intervals. Brackets show LR–baseline differences within a regime only when
the paired 95% percentile interval excludes zero. Each bracket gives the lower
and upper limits of that LR-minus-baseline AP difference. These exploratory comparisons may include false positives. Weighted
statistics are checked against the canonical metric suite on five
materialized draws per method, regime, and metric.

Regenerate predictions, statistics, and exports together with:
`conda run -n fz python code/ml/rebuild_figure5.py --fit-jobs 40 --stats-jobs 8`.

### Supplementary feature-representation FDR comparison

`plot_supplementary_representation_fdr.py` recalculates every FDR from source
feature caches and database annotations on each invocation. No PDF, image,
drawing geometry, or previously generated figure values are read.

```bash
conda run -n fz python code/viz/plot_supplementary_representation_fdr.py
```

The active deterministic selection registry supplies the pinned database,
FASTA, orthogroups, feature caches, and ESMC layers for five representations:
ESMC-600M (L35), ESMC-6B (L79), ESM3 final embedding, ESM3 function-logit,
and ESM3 embedding + function-logit. ESM3 uses the sequence-and-structure
conditioned caches, matching the current model comparison. No LR is fitted,
so classifier settings such as C have no role in these representation labels.
Cache IDs are checked for duplicates and aligned to the common database/FASTA
population; missing enzymes or nonfinite features are errors. All five
configurations must specify identical data inputs, including the database
content hash, which is checked before loading labels.

For each representation, raw inputs and per-enzyme L2-normalized inputs are
standardized separately using per-feature population means and SDs on the
common population. ESM3 embedding and function-logit vectors are concatenated
before either normalization step. One-vs-rest FDR is the squared centroid
distance divided by the sum of positive and negative sample-variance traces
(ddof=1), with a denominator floor of 1e-12. Calculating this directly in the
complete standardized feature space is mathematically identical to using all
principal components: an orthogonal rotation preserves both squared distances
and covariance traces. No PCA truncation or variance weighting is used.

The upper panel plots donor-category FDR against orthogroup FDR; the lower
panel plots acceptor-superclass FDR against the same orthogroup FDR. Donor
categories are aromatic only, aliphatic only, and both. Superclass membership
is multilabel and read through the canonical database label loader. Categories
need at least two positive and two negative enzymes, and eligible FDRs are
averaged without weighting. Missing endpoint annotations are excluded from
that endpoint's FDR, and missing orthogroup assignments are never pooled as a
biological group. This is descriptive representation analysis, so all observed
superclasses are considered without a classifier trainability/group floor.
Per-label inclusion and support counts are exported for audit.

The output prefix `results/manuscript_figures/supplementary_figure2`
provides a single US Letter PDF, editable SVG, PNG preview, caption, provenance
JSON with source hashes, endpoint summary TSV, per-category FDR TSV, and enzyme
membership TSV. Five equally spaced interior plasma colors identify the five
representations; circles/squares identify raw/L2-normalized inputs. The default
caption number is S2 (Supplementary Figure 2); `--figure-number` can override it.

### Supplementary Theil–Sen label-support comparison

`plot_lougo_support_theilsen.py` adapts Supplementary Figure 3C in
`scratch/SuppFigs_v2.pdf`, reusing the trend and label-bootstrap helpers from
`code/ml/aggregate_summary.py::_plot_train_aupr_vs_class_size`.

```bash
conda run -n fz python code/viz/plot_lougo_support_theilsen.py
```

The output prefix `results/manuscript_figures/supplementary_figure7` supplies
a portrait US Letter PDF, editable SVG, PNG preview, caption, per-label points,
endpoint macro AP, slope/Spearman statistics, and source-hash provenance.
Panel A shows LOUGO@70 above matched LOOCV panel B. Plot titles are omitted;
the caption identifies the regimes and describes the analysis. Per-method
annotations inside each populated panel report Theil–Sen slopes, analytical
95% slope intervals, Spearman rho, and unadjusted Spearman p values. These p
values test correlation, not the slope. Axis labels, a shared legend, and A/B letters remain.
The default caption number is S7 (Supplementary Figure 7). `--figure-number`,
`--font-dir`, `--output-prefix`, and `--n-bootstrap` are optional.

Points are direct out-of-fold per-label AP, the equally weighted components
of endpoint macro AP, against log10 positive-enzyme count. Macro averages
are checked against canonical metrics; LOUGO values must also match the
supplementary-performance table. The LR and four baselines share panel D's
`SUPPORT_STYLES`: LR purple, baselines yellow, with distinct method markers.
Filled points are acceptor superclasses; open points are donors. Fits pool
both endpoints, as in the original plot. All five methods have pointwise 95%
trend bands from the same 2,000 seed-0 label-bootstrap draws. Purple identifies
LR; lightly shaded yellow bands and thin boundaries with the corresponding
line styles identify the baselines. These are fitted-trend intervals, not
union-group performance intervals. Analytical slope intervals come from
`scipy.stats.theilslopes`; slopes are AP per tenfold increase in positive
count. Spearman p values are unadjusted. The pooled association
is descriptive because support, endpoint, prevalence and difficulty can be confounded.

Panel B requires the completed current-label
`data/ml/eval/figure5_current_endpoints/manifest.json`, plus the two kNN arms
produced by `code/ml/prepare_support_knn_loocv.py`. The kNN calculation uses
the fixed LOUGO configurations and canonical model pipeline, with training-only
scaling and singleton exclusions. Multioutput kNN shares neighbour calculations
across labels; tests compare it to independent canonical binary fold fits.
Both regimes must have identical enzyme populations, endpoint heads, truth
matrices, and positive-label counts. Older LOOCV archives with different
database labels are not substituted.

When either completion manifest is absent, B has empty axes and the caption
explicitly identifies pending results. No partial LOOCV comparison is shown.
The JSON marks the figure `draft_pending_loocv`. `--require-loocv` instead
fails without producing a new figure. Completed archives must match their
manifest hashes, and singleton train/test folds are checked before plotting.
For a detached rebuild after the running preparation job ends:

```bash
code/utils/run_detached.sh support_theilsen \
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n fz python code/viz/plot_lougo_support_theilsen.py \
--wait-for-pid <preparation_pid> --prepare-loocv-knn --require-loocv
```

The waiter verifies the completed preparation manifest, computes the missing
kNN arms with a content-hashed cache, then regenerates both panels and their
tables. It does not restart or change the running Figure 5 preparation job.
