# Methods — Out-of-family evaluation

## Purpose

Characterizes how FuncPred-AI behaves on sequences it was never trained to see.

Both FuncPred-OG and FuncPred-AI assume the input is already a BAHD — family
membership is defined by the PF02458 HMM at the Pfam gathering threshold. Because
training and test sets contain only BAHDs, the behavior of the classifiers on
related acyltransferases or on out-of-family input is unmeasured, and in
particular it is unknown whether confident but spurious predictions are returned.
This directory answers that.

*Addresses R2/R3 comment 11 (MOLECULAR-PLANT-D-26-00732); revision plan item 6.2.*

The question is **not** whether the model gets out-of-family sequences right —
there is no correct acceptor class for a globin. It is whether the model is
confidently wrong. The reported statistic is therefore the per-sequence maximum
probability across labels within a task: the number a user would actually act on.

## Panel design

Sequences are graded by distance from the family, because the reviewer's two
concerns are different questions with potentially different answers. "Related
acyltransferases" and "arbitrary input" are separated rather than pooled:

| Tier | Contents | Why |
|---|---|---|
| `catlike` | PF00302, chloramphenicol acetyltransferase | Hardest case. BAHDs adopt the CAT-like fold, so these share architecture without being BAHDs. |
| `acyltransfer` | PF00450 (SCPL), PF00583 / PF13508 (GNAT), PF01553 (LPLAT) | Comparable acyl-transfer chemistry, unrelated in sequence. |
| `unrelated` | PF00069 (protein kinase), PF00042 (globin) | No acyltransferase activity at all — the floor for what a confident prediction should look like. |
| `shuffled` | Residue-shuffled real BAHDs | Composition-matched null. Preserves amino-acid composition, destroys all order, isolating whether score is driven by composition alone. |

The panel is data, not code: `--panel` takes a TSV of `tier`/`pfam`/`label`, so
families can be added or swapped without editing the script.

## Scripts

- `fetch_out_of_family_seqs.py` — queries UniProt for reviewed (SwissProt)
  sequences per Pfam family within the BAHD length window, excluding anything
  cross-referenced to PF02458, and generates the shuffled controls. Emits the
  panel FASTA plus a per-sequence provenance table.
- `verify_out_of_family.py` — confirms by HMM that the panel contains no BAHDs.
  The fetch step's PF02458 exclusion is an *annotation* lookup, so an unannotated
  or newly deposited BAHD would slip through; membership is settled here with
  `hmmsearch --cut_ga`, the same test that defines the family everywhere else in
  the pipeline. GA-passing sequences are **dropped**, not merely reported, so the
  scored panel cannot contain a BAHD.
- `summarize_out_of_family_scores.py` — reduces FuncPred-AI long-form output to
  per-sequence maximum probability, groups by tier, and reports medians,
  percentiles, and the fraction at or above 0.5 / 0.7 / 0.9, always alongside the
  in-family distribution. Emits a summary TSV and an ECDF figure.

Scoring itself is **not** reimplemented here. `code/funcpred/FP_AI.py` already
takes a FASTA and writes scored TSVs, so the panel is scored with the same entry
point users invoke, and this analysis inherits whatever model version is current.

## Running it

```bash
python code/ml/eval/fetch_out_of_family_seqs.py \
  --output_fasta data/ml/eval/out_of_family_panel.fa \
  --provenance_tsv data/ml/eval/out_of_family_panel.provenance.tsv \
  --shuffle_source data/database/BAHDv8.pfam.fa --person NS

python code/ml/eval/verify_out_of_family.py \
  --input_fasta data/ml/eval/out_of_family_panel.fa \
  --provenance_tsv data/ml/eval/out_of_family_panel.provenance.tsv \
  --output_fasta data/ml/eval/out_of_family_panel.verified.fa \
  --report_tsv data/ml/eval/out_of_family_panel.verification.tsv \
  --filtered_provenance_tsv data/ml/eval/out_of_family_panel.verified.provenance.tsv

# Score the panel and the in-family reference with the same model bundle.
python code/funcpred/FP_AI.py --family bahd \
  --input data/ml/eval/out_of_family_panel.verified.fa
python code/funcpred/FP_AI.py --family bahd \
  --input data/database/BAHDv8.pfam.fa

python code/ml/eval/summarize_out_of_family_scores.py \
  --out_of_family_tsv <panel long-form TSV from FP_AI> \
  --in_family_tsv <BAHDv8.pfam long-form TSV from FP_AI> \
  --provenance_tsv data/ml/eval/out_of_family_panel.verified.provenance.tsv \
  --output_tsv results/out_of_family_score_summary.tsv \
  --output_figure results/out_of_family_score_distributions.png --person NS
```

## Panel as assembled (2026-08-02)

609 sequences: `acyltransfer` 333, `unrelated` 155, `shuffled` 100, `catlike` 21.
PF00302 is a small reviewed family, which is why the hardest tier is also the
smallest — worth stating in the supplement rather than padding it with
unreviewed entries.

**Zero sequences hit PF02458 at the gathering threshold**, so nothing was
dropped. Five sequences produced sub-GA hits, and all five are in `catlike`
(PF00302: Q02736, P00486, P00484, P22615, P36882). No SCPL, GNAT, LPLAT, kinase,
globin, or shuffled sequence registered any PF02458 hit whatsoever. The tiering
is therefore not merely a labeling convenience — it is measurable in the HMM
scores, and the CAT-like tier is demonstrably the closest to the family boundary.

## Status

Panel assembly and HMM verification are complete and model-independent. Scoring
and summarization are **pending the retrained classifiers**: the models must come
from the group-aware harness with calibrated probabilities (revision plan phases
2 and 5), since a score distribution computed on the superseded ESMC-600M
merged-label models would have to be recomputed and would not support the claim
being made. `summarize_out_of_family_scores.py` needs no changes when they land —
it reads whatever long-form TSV FuncPred-AI produces.

## Reproducibility assumptions

- UniProt is a moving target: rerunning the fetch at a later date will not return
  an identical panel. The assembled FASTA and its provenance table are therefore
  tracked in git, and the tracked panel — not a re-fetch — is what the reported
  numbers refer to.
- Shuffled controls are seeded (`--seed`, default 0) and drawn from
  `BAHDv8.pfam.fa`, so they change if the database is rebuilt.
- Reviewed-only selection keeps the panel small and well-annotated; it also skews
  toward model organisms, which is acceptable here because the panel is a
  negative control rather than a coverage claim.

## Methods language

> To characterize classifier behavior on input outside the training domain, we
> assembled a panel of non-BAHD sequences from UniProt spanning three tiers of
> decreasing relatedness — chloramphenicol acetyltransferases sharing the
> CAT-like fold (PF00302), other acyltransferase families performing comparable
> chemistry (PF00450, PF00583, PF13508, PF01553), and proteins with unrelated
> function (PF00069, PF00042) — together with residue-shuffled, composition-matched
> BAHD controls. Every panel sequence was confirmed not to meet the PF02458
> gathering threshold. FuncPred-AI was applied unchanged, and we report the
> distribution of per-sequence maximum predicted probability for each tier
> against the in-family distribution. Family pre-assignment by PF02458 is a
> required input step of the framework and is stated as such in the Methods.
