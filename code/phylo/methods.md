# Methods — Phylogenetics

## Purpose

Clade-level analysis of orthogroups and preparation of tree annotations for
iTOL, plus the curated assay-sequence feature cache.

## Curated inputs (tracked)

- `data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.tsv` and `assay_sequences.fa` — the
  curated XY-characterization assay set.

## Scripts

- `build_tree.sh` — builds the tree: concatenates the Pfam-passing database
  FASTA with the curated assay sequences, aligns with MAFFT, and infers the
  phylogeny with IQ-TREE under ModelFinder + ultrafast bootstrap. Writes
  `BAHDv8_tree_provenance.json` beside the outputs. See *Tree inference* below.
- `og_clade_analysis.py` — computes per-orthogroup and per-clade mean pairwise
  percent identity. `--og-clade-map` and `--clade-out` are optional; the clade
  table is derived from the phylogeny and lags a database rebuild, so the OG
  table can be regenerated without waiting for it.
- `extend_pid_with_jaccard.py` — extends percent-identity summaries with
  Jaccard similarity over functional annotations.
- `generate_assay_feature_cache.py` — builds the feature cache for assay
  sequences by invoking the shared feature generator in
  `code/ml/prediction/01_generate_features.py`.
- `itol_tree_annotation.py` — roots the tree on the outgroup (see *Rooting and
  the outgroup*) and generates iTOL annotation files (colors, clade labels,
  characterized/uncharacterized status) for the BAHD tree.

## Tree inference

Run by `build_tree.sh`. Until 2026-08-03 this stage had no entry point in the
repo — the v7 tree existed only as an output file. The IQ-TREE settings below
come from the v7 run's own log,
`FuncZymeDB_BACKUP/phylogeny/BAHDv7_XYchar/BAHDv7_XYchar.pfam.msa.fa.log`.

**Input.** The Pfam-passing database FASTA (`BAHDv8.pfam.fa`, 337 sequences)
concatenated with the two curated assay sequences from
`BAHDv8_XYchar/assay_sequences.fa`, giving 339 tips. The assay sequences are
deliberately absent from the database FASTA, so the concatenation — not the
database alone — is the tree input. v7 used the same construction over 336 + 2
= 338 tips.

**Alignment.** MAFFT `--auto` (`/programs/mafft/bin/mafft`, v7.522), which
selects FFT-NS-i for this input. Same as v7 (confirmed by NS; MAFFT writes no
log, so the mode is not recoverable from the v7 outputs). Column counts differ
between versions — 1585 under v7.522 and 1589 under v7.526 for v7's own input,
against v7's stored 1574 — so alignments are reproducible going forward but not
byte-identical across versions.

**Inference.** IQ-TREE 3.0.1 (`/programs/iqtree-3.0.1-Linux/bin/iqtree3_intel`)
with `-T 40 -B 1000`, exactly the v7 command. ModelFinder selects the
substitution model by BIC (v7: Q.PLANT+R7). `-B` is UFBoot, which produces the
`.contree` consensus tree that `itol_tree_annotation.py` consumes. The v7 run
took 1 h 28 m wall on 40 threads.

## Rooting and the outgroup

IQ-TREE returns an unrooted tree. **`itol_tree_annotation.py` roots it on
`Cbra_HQT-like_GBG71902.1`** — a hydroxycinnamoyl-CoA:quinate
hydroxycinnamoyltransferase from *Chara braunii*, the only charophyte alga in
the set and therefore the sole sequence outside the land-plant ingroup. Every
clade definition in this work is downstream of that choice.

The outgroup is the `--outgroup` default rather than a value passed on the
command line, so it does not appear in the invocation recorded above; it is
recorded here because it is load-bearing and was otherwise visible only as an
argparse default.

**Consequence for the annotation tables.** After rooting, the outgroup is a
direct child of the root, sister to all 338 ingroup tips. Clade membership in
`BAHDv8_XYchar_og_clade_map.tsv` is assigned by containment within a labelled
clade node, so all 338 ingroup tips fall in exactly one clade and the outgroup
falls in none — it carries `NA` in the clade column. That `NA` is the correct
result, not a gap in the annotation, and it should not be relabelled as a clade
of its own: doing so would assert an eighth BAHD clade consisting of one algal
sequence, which is the opposite of what rooting on it means. It is also the only
`NA` in that column; a second one would be a real failure and worth chasing.

Note that `Cbra_HQT-like_GBG71902.1` is the sole member of OG0000168. Singleton
orthogroups get no LCA node (`collect_og_lcas` skips groups with fewer than two
leaves), so adding the OG to `BAHDv8_og_to_clade_labels.tsv` would be silently
ignored rather than take effect.

## Manuscript database and assay trees

`build_manuscript_trees.sh` uses the same MAFFT 7.522 `--auto` and IQ-TREE
3.0.1 ModelFinder/BIC recipe with 1,000 ultrafast bootstrap replicates.
The build sets the IQ-TREE seed to 0 for both trees. The seed-0 rerun reuses
the original alignments. The database alignment contains the 337 Pfam-passing
BAHDs. The supplementary alignment adds the two orthogroup assay sequences
and the eight frozen FuncPred-AI validation sequences.
Each figure uses the best-scoring maximum-likelihood tree (`.treefile`)
with ultrafast bootstrap support. Branch lengths are retained in the Newick
and ignored for display.

```bash
bash code/phylo/build_manuscript_trees.sh database
bash code/phylo/build_manuscript_trees.sh assayed
conda run -n fz python code/phylo/prepare_manuscript_trees.py
conda run -n fz python code/viz/generate_manuscript_figures.py --figures 3
conda run -n fz python code/viz/plot_main_figure3.py --assayed
```

The shell script accepts the thread count as its second argument, an optional
output directory as its third, and an optional existing alignment as its fourth.
By default it writes IQ-TREE files under `results/phylogeny/manuscript_trees/`.
The preparation
script validates the tip sets, roots the trees, and writes the plot annotations
beside them. The assay labels are applied from a local TSV without updating
the database. Both figures render locally in Matplotlib.

## Percent identity

`og_clade_analysis.py` uses `code/ml/similarity.py`, the single pinned identity
definition (plan 0.6). It previously used a Biopython `PairwiseAligner`, scoring
matches over total alignment columns including gaps — a third definition
alongside BLAST `pident` and MMseqs2 `fident`, and the one users saw in
FuncPred-OG's `Mean_Percent_Identity` column.

Three properties of the switch:

- **The coverage floor is relaxed to 0 for this statistic** (`--coverage`,
  default `0.0`). The project pins `-c 0.8` so that a short local match at high
  identity cannot masquerade as a close homolog, but that floor exists to
  protect the five load-bearing identity numbers — the clustering threshold, the
  wet-lab identity ceiling, the held-out-vs-training distribution, the
  identity/agreement curve and the sequence NN baseline. None of them come
  through this path. `mean_percent_identity` is a descriptive per-group summary,
  and for a summary an absent pair hurts more than a short alignment: at
  `-c 0.8` a divergent orthogroup loses most of its pairs and its mean is taken
  over the best-aligning minority, biasing it upward precisely where it should
  read low. Measured over the 337 characterized sequences, `-c 0` recovers
  **98.7% of pairs against 79.7%** at the pinned floor, and moves the pooled
  mean only from 0.2973 to 0.2930. Reviewers did not raise this field.
- **`-c 0` is not the same as measuring every pair.** It removes the coverage
  *threshold*, but a pair still has to survive the prefilter and the E-value
  cutoff — 1.3% of pairs remain unmeasured above. Those are excluded from the
  mean rather than scored zero, since scoring them zero would invent a
  measurement the aligner declined to make. Each row reports `possible_pairs_*`
  beside `pair_count_*` so the residual omission stays visible.
- **Searching is per group, not one global all-vs-all.** A single all-vs-all
  over all 9,234 sequences computes 42.6M pairs to use the 0.95M that lie inside
  an orthogroup — 45× the work and roughly 7 GB resident. Orthogroups partition
  the sequences, so per-group search costs the sum of C(n_g, 2) and peak memory
  is set by the largest group.

The coverage actually used, the pinned value it departs from, and the resolved
MMseqs2 binary and version are all written to `--provenance-out`. Any figure
built on the previous `*_og_pid.tsv` must be regenerated; the numbers are not
comparable across the change.

## Reproducibility assumptions

- Tree inference is run by `build_tree.sh` in this directory (it was previously
  external and unrecorded). Its provenance JSON marks which half of the recipe
  was recovered from the v7 logs and which was inferred.
- Generated annotation tables live under `data/phylo/iTOL_tree_annotation/` and
  are untracked.

## Methods language

> Pfam-verified BAHD sequences together with the curated assay sequences
> (n = 339) were aligned with MAFFT 7.522 (`--auto`, FFT-NS-i), and a maximum-
> likelihood phylogeny was inferred with IQ-TREE 3.0.1 using ModelFinder for
> substitution-model selection by BIC and 1,000 ultrafast bootstrap replicates.
> The bootstrap consensus tree was rooted on the *Chara braunii*
> hydroxycinnamoyl-CoA:quinate hydroxycinnamoyltransferase (GBG71902.1), the
> single charophyte-alga sequence in the set and the only one outside the
> land-plant ingroup, and this rooted tree was used for all downstream
> annotation and clade assignment.
>
> Orthogroups were summarized at the clade level, and per-orthogroup sequence
> divergence was described by mean pairwise percent identity computed with
> MMseqs2 18 (`-s 7.5`, `--cov-mode 0`), together with Jaccard similarity of
> functional annotations. For this descriptive statistic no coverage threshold
> was applied, so that divergent pairs contribute to the mean rather than being
> dropped from it. The sequence NN benchmark records its search coverage
> separately. Each mean includes the alignments returned by MMseqs2, and
> the number of pairs contributing to each mean is reported alongside it. Tree
> annotations distinguishing characterized from uncharacterized sequences were
> generated for visualization in iTOL.
