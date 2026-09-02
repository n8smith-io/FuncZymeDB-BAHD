#!/usr/bin/env bash
# regenerate_all.sh -- regenerate every reported artifact under the evaluation
# design documented in code/ml/methods.md and code/orthology/methods.md.
#
# WHY THIS EXISTS
#
# Every artifact produced before 2026-08-07 was written by a harness whose
# calibrated matrix was `y_calibrated_complete`: one Platt map per node, fitted
# on the same out-of-fold rows it then transformed. `run.py` now writes
# `y_calibrated_cross_fitted` (each row transformed by a map fitted without that
# row's outer evaluation group) and `y_report` (full width, after
# hierarchy-consistency enforcement). Every calibration, ranking and
# hierarchical number in the old runs is therefore computed off the wrong
# matrix. They are retired to
# archive/results_pre_charter_regeneration_2026-08-07/; see its README.
#
# This queue re-derives all of it. Nothing here re-fits an expensive input:
# the ESMC/ESM3 embedding caches, the ESMFold2 fold store, its label-blind QC
# manifest and the Foldseek matrix are all reused as they stand.
#
# PROVENANCE
#
# Stage 0 snapshots HEAD, `git status` and a full `git diff` into the run
# directory. The working tree is dirty, so every manifest below records
# `<sha>-dirty`, which does not by itself identify the code that ran. The patch
# in the snapshot closes that gap. Committing the harness before launching is
# the better answer and makes the snapshot redundant.
#
# ORDER
#
# Tiers run cheapest-and-most-load-bearing first, so a queue stopped early still
# leaves the charter's core comparison artifacts on disk. Jobs run one at a time: each
# already saturates the machine.
#
# LAUNCH DETACHED (CLAUDE.md) -- this runs for days:
#
#   conda activate fz
#   code/utils/run_detached.sh regenerate bash code/regenerate_all.sh
#
# Watch:
#   tail -f data/logs/regenerate.*.log
#
# Resumable: every stage skips itself if its outputs are already complete, so
# re-launching after an interruption continues rather than restarting.

set -u  # deliberately not -e: one failing stage must not cancel the rest

cd "$(dirname "$0")/.." || exit 1
REPO_ROOT="$(pwd)"

LOG_DIR="${REPO_ROOT}/data/ml/results/regenerate"
EVAL_DIR="${REPO_ROOT}/data/ml/eval"
SWEEP_DIR="${REPO_ROOT}/data/ml/results/sweeps"
ORTH_DIR="${REPO_ROOT}/results/orthology"
FIG_DIR="${REPO_ROOT}/results/figures"
FIG_DATABASE="${FIG_DIR}/database/01_results_database_analysis"
FIG_ORTHOLOGY="${FIG_DIR}/orthology/02_results_funcpred_og_and_transfer"
FIG_ML_HOMOLOGY="${FIG_DIR}/ml/03_results_funcpred_ai_homology_guarded"
FIG_ML_DEPLOYMENT="${FIG_DIR}/ml/04_results_deployment_and_close_homologs"
FIG_SHARED="${FIG_DIR}/shared/palette"
mkdir -p "$LOG_DIR" "$EVAL_DIR" "$SWEEP_DIR" "$ORTH_DIR" \
  "$FIG_DATABASE" "$FIG_ORTHOLOGY" "$FIG_ML_HOMOLOGY" \
  "$FIG_ML_DEPLOYMENT" "$FIG_SHARED"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fz

# Rocky's system libstdc++ is older than scipy's pinned build; an activated
# environment normally resolves its own library first, but make that explicit
# for a detached run with no login shell.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONWARNINGS=ignore
export PYTHONUNBUFFERED=1

CFG="code/ml/configs"
# `.pfam.og.json` supersedes `.pfam.json`: same schema, same 430 records, with
# `orthology_data.orthologous_group` filled in for the 337 characterized
# enzymes. `compounds` and `reactions` are byte-identical between the two, so
# label construction is unaffected and this is a provenance correction, not a
# change of population. DB and OGDB name the same snapshot on purpose -- one is
# read for rows and labels, the other for the orthogroup map.
DB="data/database/BAHDv8.pfam.og.json"
FASTA="data/database/BAHDv8.pfam.fa"
OGDB="data/database/BAHDv8.pfam.og.json"
REF_FASTA="data/orthology/unchar_BAHD.fa"
ORTHOGROUPS="data/orthology/BAHD_orthogroups.tsv"
CACHE_600M="data/ml/embeddings/esmc_600m_all_layers.npz"
FOLDSEEK="data/structure/characterized_foldseek.npz"
NJOBS_MAP=80
NJOBS_BOOTSTRAP=40

FAILED=()

run_stage () {
  local name="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  echo "=== [$(date '+%F %T')] START ${name}"
  echo "    log: ${log}"
  local t0=$SECONDS
  "$@" >> "$log" 2>&1
  local rc=$?
  local mins=$(( (SECONDS - t0) / 60 ))
  if [ $rc -eq 0 ]; then
    echo "=== [$(date '+%F %T')] DONE  ${name} (${mins} min)"
  else
    echo "=== [$(date '+%F %T')] FAIL  ${name} (rc=${rc}, ${mins} min) -- continuing"
    FAILED+=("${name}")
  fi
  return 0
}

# Resolve a config to its hash-keyed results directory.
run_dir_for () {
  python - "$1" <<'PY'
import sys
sys.path.insert(0, "code/ml")
from provenance import config_hash
from run import load_config
print("data/ml/results/" + config_hash(load_config(sys.argv[1])))
PY
}

# An evaluate stage is complete only when every artifact the charter reporting
# depends on exists and is non-empty.
eval_complete () {
  local d="$1"
  for a in summary.json metrics_donor.json metrics_acceptor.json \
           predictions_donor.npz predictions_acceptor.npz groups.tsv manifest.json; do
    [[ -s "$d/$a" ]] || return 1
  done
  # Logistic runs additionally need the conventional-Platt contract introduced
  # on 2026-08-19. Already-published run directories remain immutable, so a
  # versioned correction sidecar is an equally valid completion marker. This
  # prevents an old ``y_report``-only LR artifact from being silently accepted
  # as corrected while also preventing regeneration from overwriting history.
  python - "$d" "$EVAL_DIR" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

run_dir = Path(sys.argv[1])
eval_dir = Path(sys.argv[2])
with np.load(run_dir / "predictions_acceptor.npz", allow_pickle=True) as z:
    fields = set(z.files)
if "y_report" not in fields:
    raise SystemExit(1)

manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
family = str(manifest.get("config", {}).get("model", {}).get("family", ""))
if family != "logistic":
    raise SystemExit(0)

corrected_fields = {
    "y_calibration_score",
    "y_calibrated_cross_fitted_legacy_probability_l2",
    "y_cross_fitted_prevalence",
}
if corrected_fields <= fields:
    calibrators = json.loads(
        (run_dir / "calibrators_acceptor.json").read_text(encoding="utf-8")
    )
    if (
        calibrators.get("score_input") == "decision_function"
        and str(calibrators.get("target_encoding", "")).startswith("t+=")
        and str(calibrators.get("penalty", "")).startswith("none")
    ):
        raise SystemExit(0)

sidecar = eval_dir / "platt_calibration_correction" / run_dir.name / "manifest.json"
if sidecar.is_file():
    correction = json.loads(sidecar.read_text(encoding="utf-8"))
    if (
        correction.get("source_config_hash") == manifest.get("config_hash")
        and set(correction.get("tasks", {})) == {"acceptor", "donor"}
    ):
        raise SystemExit(0)
raise SystemExit(1)
PY
}

run_eval () {
  local name="$1" config="$2"
  local d; d="$(run_dir_for "$config")"
  if eval_complete "$d"; then
    echo "=== [$(date '+%F %T')] SKIP  ${name} (complete: ${d})"
    return 0
  fi
  run_stage "$name" python code/ml/run.py evaluate --config "$config" \
    --bootstrap-jobs "$NJOBS_BOOTSTRAP"
  echo "    -> ${d}"
}

mapfile -t ACTIVE_STRUCTURE_ROWS < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import ACTIVE_STRUCTURE_CONFIGS, REPO_ROOT
for name, path in ACTIVE_STRUCTURE_CONFIGS.items():
    print(f"{name}\t{path.relative_to(REPO_ROOT)}")
PY
)
mapfile -t ACTIVE_MLP_ROWS < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import ACTIVE_MLP_CONFIGS, REPO_ROOT
for name, path in ACTIVE_MLP_CONFIGS.items():
    print(f"{name}\t{path.relative_to(REPO_ROOT)}")
PY
)
ACTIVE_MLP_CONFIGS=()
for row in "${ACTIVE_MLP_ROWS[@]}"; do
  IFS=$'\t' read -r _arm config <<< "$row"
  ACTIVE_MLP_CONFIGS+=("$config")
done
mapfile -t DETERMINISTIC_SELECTION_ROWS < <(python - <<'PY'
import sys
sys.path.insert(0, "code/ml")
from structure_matrix import DETERMINISTIC_SELECTION_CONFIGS, REPO_ROOT
for name, path in DETERMINISTIC_SELECTION_CONFIGS.items():
    print(f"{name}\t{path.relative_to(REPO_ROOT)}")
PY
)
if [[ "${#ACTIVE_STRUCTURE_ROWS[@]}" -ne 3 || "${#ACTIVE_MLP_ROWS[@]}" -ne 4 \
      || "${#DETERMINISTIC_SELECTION_ROWS[@]}" -ne 6 ]]; then
  echo "ERROR: active E/FL/E-FL comparison registry is incomplete." >&2
  exit 2
fi

echo "########## regeneration starting $(date '+%F %T') on $(hostname)"
echo "repo:  ${REPO_ROOT}"
echo "cores: $(nproc --all 2>/dev/null || echo '?')"
echo "git:   $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet || echo ' (DIRTY)')"

# ---------------------------------------------------------------------------
# Tier 0: provenance snapshot
# ---------------------------------------------------------------------------
SNAP="${LOG_DIR}/provenance"
mkdir -p "$SNAP"
git rev-parse HEAD                  > "${SNAP}/HEAD.txt"          2>&1
git status --porcelain              > "${SNAP}/status.txt"        2>&1
git diff                            > "${SNAP}/working_tree.patch" 2>&1
git diff --stat                     > "${SNAP}/working_tree.stat"  2>&1
conda list --export                 > "${SNAP}/conda_env.txt"     2>&1
echo "provenance snapshot written to ${SNAP}"

# ---------------------------------------------------------------------------
# Tier 1: orthology mapping evaluation (charter section 5)
#
# The MMseqs2 self-map is the direct check of reference-anchored OG recovery
# that the charter requires and the archived concordance run never had: it
# scores the backend against OrthoFinder's own assignment over all 8,897
# reference proteins with self-hits excluded. The characterized arm is rerun
# beside it so both live in one current directory.
# ---------------------------------------------------------------------------
if [[ ! -s "${ORTH_DIR}/concordance_selfmap/concordance.json" ]]; then
  run_stage concordance_selfmap \
    python code/orthology/concordance.py \
    --query_fasta "$FASTA" \
    --target_fasta "$REF_FASTA" \
    --orthogroups "$ORTHOGROUPS" \
    --output_dir "${ORTH_DIR}/concordance_selfmap" \
    --self_map --arms mmseqs --threads 16 --person NS
else
  echo "=== SKIP  concordance_selfmap (complete)"
fi

if [[ ! -s "${ORTH_DIR}/concordance_char/concordance.json" ]]; then
  run_stage concordance_char \
    python code/orthology/concordance.py \
    --query_fasta "$FASTA" \
    --target_fasta "$REF_FASTA" \
    --orthogroups "$ORTHOGROUPS" \
    --output_dir "${ORTH_DIR}/concordance_char" \
    --threads 16 --person NS
else
  echo "=== SKIP  concordance_char (complete)"
fi

# ---------------------------------------------------------------------------
# Tier 2: the charter sparsity and OG-bounding evaluation (charter section 6)
#
# The reviewer-facing transfer analysis, and the one artifact in this queue that
# has never been produced at all. One q-to-C hit table drives both the unbounded
# and OG-bounded arms, so the contrast is attributable to donor eligibility and
# nothing else. --assignment-tsv reuses the q-to-R table regenerated on
# 2026-08-07, which is the first one carrying the qcov/tcov evidence the
# alignment-coverage strata need.
# ---------------------------------------------------------------------------
if [[ ! -s "${ORTH_DIR}/sparsity/summary.json" ]]; then
  run_stage sparsity_evaluation \
    python code/orthology/sparsity_evaluation.py \
    --enz-db "$DB" \
    --fasta "$FASTA" \
    --reference-fasta "$REF_FASTA" \
    --orthogroups "$ORTHOGROUPS" \
    --assignment-tsv "${ORTH_DIR}/BAHDv8_og_assignment.tsv" \
    --og-json data/orthology/BAHDv8_OG.json \
    --output-dir "${ORTH_DIR}/sparsity" \
    --occupancies 0,1,2,3,5,all \
    --global-fractions 0.25,0.5,0.75 \
    --n-replicates 100 --n-group-boot 1000 \
    --bootstrap-jobs "$NJOBS_BOOTSTRAP" \
    --threads 16 --person NS
else
  echo "=== SKIP  sparsity_evaluation (complete)"
fi

# ---------------------------------------------------------------------------
# Tier 3: core LOUGO@70 candidate and comparator arms (charter sections 7-9)
#
# loogo_final is the pinned ESMC reference candidate. loogo_max is an explicitly
# selection-ineligible response-surface ceiling; kNN is the matched embedding
# baseline. The final temporal test is intentionally absent: it is generated
# from the selected method only after the LOUGO@70 comparison closes.
# ---------------------------------------------------------------------------
run_eval eval_loogo_final  "${CFG}/logistic_esmc600m_loogo_final.yaml"
run_eval eval_loogo_max    "${CFG}/logistic_esmc600m_loogo_max.yaml"
run_eval eval_loogo_knn    "${CFG}/knn_esmc600m_loogo.yaml"
run_eval eval_loogo_6b     "${CFG}/logistic_esmc6b_loogo_final.yaml"

FOLD_REFERENCE_DIR="$(run_dir_for "${CFG}/logistic_esmc600m_loogo_final.yaml")"
echo "LOUGO fold-reference run dir: ${FOLD_REFERENCE_DIR}"

# ---------------------------------------------------------------------------
# Tier 4: baselines on the common frozen LOUGO@70 groups (charter section 7)
#
# These consume FOLD_REFERENCE_DIR/groups.tsv rather than deriving a split, so the
# baseline and the classifier are evaluated on identical partitions. The joint
# similarity profile is label-blind and is generated before any structural
# functional score is read, per the structure-derived comparison in
# code/ml/methods.md.
# ---------------------------------------------------------------------------
if [[ -s "${FOLD_REFERENCE_DIR}/groups.tsv" ]]; then

  if [[ ! -s "${EVAL_DIR}/transfer_baseline.json" ]]; then
    run_stage transfer_baseline_acceptor \
      python code/ml/transfer_baseline.py \
      --db "$DB" --fasta "$FASTA" --og-db "$OGDB" \
      --task acceptor --out "${EVAL_DIR}/transfer_baseline"
    run_stage transfer_baseline_donor \
      python code/ml/transfer_baseline.py \
      --db "$DB" --fasta "$FASTA" --og-db "$OGDB" \
      --task donor --out "${EVAL_DIR}/transfer_baseline"
  else
    echo "=== SKIP  transfer_baseline (complete)"
  fi

  if [[ ! -s "${EVAL_DIR}/joint_sequence_structure_similarity.json" ]]; then
    run_stage joint_similarity_profile \
      python code/ml/joint_similarity_profile.py \
      --matrix "$FOLDSEEK" \
      --groups "${FOLD_REFERENCE_DIR}/groups.tsv" \
      --db "$DB" --fasta "$FASTA" --og-db "$OGDB" \
      --out "${EVAL_DIR}/joint_sequence_structure_similarity"
  else
    echo "=== SKIP  joint_similarity_profile (complete)"
  fi

  if [[ ! -s "${EVAL_DIR}/foldseek_transfer.json" ]]; then
    run_stage foldseek_transfer \
      python code/ml/structure_transfer_baseline.py \
      --matrix "$FOLDSEEK" \
      --groups "${FOLD_REFERENCE_DIR}/groups.tsv" \
      --db "$DB" --fasta "$FASTA" --og-db "$OGDB" \
      --out "${EVAL_DIR}/foldseek_transfer"
  else
    echo "=== SKIP  foldseek_transfer (complete)"
  fi

  # The structural arm read down the same three homology-control rungs as the
  # MMseqs2 ladder above, so the degradation curve has both modalities on it.
  if [[ ! -s "${EVAL_DIR}/foldseek_transfer_ladder.json" ]]; then
    run_stage foldseek_transfer_ladder \
      python code/ml/structure_transfer_baseline.py \
      --matrix "$FOLDSEEK" \
      --groups "${FOLD_REFERENCE_DIR}/groups.tsv" \
      --db "$DB" --fasta "$FASTA" --og-db "$OGDB" \
      --ladder \
      --out "${EVAL_DIR}/foldseek_transfer_ladder"
  else
    echo "=== SKIP  foldseek_transfer_ladder (complete)"
  fi

  # The pre-learned-model panel: five donor-eligibility regimes x three
  # similarity modalities, node-matched and resampled on the LOUGO@70 union
  # groups so the rows carry intervals commensurable with the learned arms.
  for _panel in "transfer_ladder_panel:" \
                "transfer_ladder_panel_among_calls:--condition-on-coverage"; do
    _stem="${_panel%%:*}"
    _flag="${_panel#*:}"
    if [[ ! -s "${EVAL_DIR}/${_stem}.json" ]]; then
      run_stage "$_stem" \
        python code/ml/transfer_ladder_panel.py \
        --groups "${FOLD_REFERENCE_DIR}/groups.tsv" \
        --foldseek "$FOLDSEEK" \
        --db "$DB" --fasta "$FASTA" --og-db "$OGDB" \
        --n-boot 2000 --bootstrap-jobs "${BOOTSTRAP_JOBS:-8}" \
        ${_flag:+$_flag} \
        --out "${EVAL_DIR}/${_stem}"
    else
      echo "=== SKIP  ${_stem} (complete)"
    fi
  done

else
  echo "=== SKIP  tier 4 baselines: ${FOLD_REFERENCE_DIR}/groups.tsv absent"
  FAILED+=("tier4_baselines_skipped_no_groups")
fi

# ---------------------------------------------------------------------------
# Tier 5: active matched structure-conditioned comparison arms
#
# The predeclared matrix from code/ml/methods.md: ESM3 final
# embedding (E), function logits (FL), and their within-ESM3 fusion (E-FL), all
# from the same sequence-plus-ESMFold2-coordinate input.
# ---------------------------------------------------------------------------
for row in "${ACTIVE_STRUCTURE_ROWS[@]}"; do
  IFS=$'\t' read -r arm config <<< "$row"
  run_eval "eval_${arm}" "$config"
done

run_stage structure_postprocess \
  python code/ml/structure_postprocess.py --n-boot 2000 \
  --bootstrap-jobs "$NJOBS_BOOTSTRAP"
run_stage structure_stratified \
  python code/ml/structure_stratified_report.py

# ---------------------------------------------------------------------------
# Tier 6: paired intervals against the baselines (charter section 10)
#
# Charter section 10 requires a paired interval for the difference on identical
# resampled groups, rows and nodes -- not two marginal scores. regime2_union_0.7
# is the transfer arm matched to the common cluster+orthogroup union
# grouping; pairing against any other regime would compare different splits.
# ---------------------------------------------------------------------------
for row in "${DETERMINISTIC_SELECTION_ROWS[@]}"; do
  IFS=$'\t' read -r arm config <<< "$row"
  arm_dir="$(run_dir_for "$config")"
  if [[ ! -s "${arm_dir}/predictions_acceptor.npz" ]]; then
    echo "=== SKIP tier 6 ${arm}: predictions absent from ${arm_dir}"
    FAILED+=("tier6_${arm}_skipped_no_predictions")
    continue
  fi
  for task in acceptor donor; do
    for baseline_name in mmseqs foldseek; do
      if [[ "$baseline_name" == mmseqs ]]; then
        baseline="${EVAL_DIR}/transfer_baseline_predictions_${task}_regime2_union_0.7.npz"
      else
        baseline="${EVAL_DIR}/foldseek_transfer_predictions_${task}_lddt.npz"
      fi
      if [[ -s "$baseline" ]]; then
        run_stage "paired_${arm}_vs_${baseline_name}_${task}" \
          python code/ml/paired_bootstrap.py \
          --run-dir "$arm_dir" --baseline "$baseline" \
          --task "$task" --n-boot 2000 \
          --bootstrap-jobs "$NJOBS_BOOTSTRAP" \
          --out "${EVAL_DIR}/paired_${arm}_vs_${baseline_name}_${task}.json"
      else
        echo "=== SKIP paired_${arm}_vs_${baseline_name}_${task}: ${baseline} absent"
        FAILED+=("paired_${arm}_vs_${baseline_name}_${task}_missing_baseline")
      fi
    done
  done
done

# ---------------------------------------------------------------------------
# Tier 7: matched nonlinear control, active 4 representations x 10 seeds
#
# Separates representation effects from classifier-family effects and reports
# seed mean/SD, so a single-seed MLP result is never read as an architecture
# finding. 40 runs; the longest tier before the response surfaces.
# ---------------------------------------------------------------------------
run_stage mlp_seed_sweep \
  python code/ml/run_seeded_baselines.py \
  --configs "${ACTIVE_MLP_CONFIGS[@]}" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --bootstrap-jobs "$NJOBS_BOOTSTRAP" \
  --output "${EVAL_DIR}/mlp_seed_sweep.json"

# Architecture selection uses the full 10-seed mean/SD above. The paired
# interval for the actual deployable realization uses the deployment seed that
# was frozen in every config before results (seed 0), never the best seed.
for row in "${ACTIVE_MLP_ROWS[@]}"; do
  IFS=$'\t' read -r arm config <<< "$row"
  deployment_dir="$(python - "$config" <<'PY'
import copy, sys
sys.path.insert(0, "code/ml")
from provenance import config_hash
from run import load_config, validate_evaluation_contract
config = load_config(sys.argv[1])
contract = validate_evaluation_contract(config)
config = copy.deepcopy(config)
config.setdefault("model", {})["random_state"] = int(contract["deployment_seed"])
print("data/ml/results/" + config_hash(config))
PY
)"
  if [[ ! -s "${deployment_dir}/predictions_acceptor.npz" ]]; then
    echo "=== SKIP paired deployment seed for ${arm}: predictions absent"
    FAILED+=("paired_${arm}_deployment_seed_missing")
    continue
  fi
  for task in acceptor donor; do
    for baseline_name in mmseqs foldseek; do
      if [[ "$baseline_name" == mmseqs ]]; then
        baseline="${EVAL_DIR}/transfer_baseline_predictions_${task}_regime2_union_0.7.npz"
      else
        baseline="${EVAL_DIR}/foldseek_transfer_predictions_${task}_lddt.npz"
      fi
      if [[ -s "$baseline" ]]; then
        run_stage "paired_${arm}_seed0_vs_${baseline_name}_${task}" \
          python code/ml/paired_bootstrap.py \
          --run-dir "$deployment_dir" --baseline "$baseline" \
          --task "$task" --n-boot 2000 \
          --bootstrap-jobs "$NJOBS_BOOTSTRAP" \
          --out "${EVAL_DIR}/paired_${arm}_seed0_vs_${baseline_name}_${task}.json"
      else
        echo "=== SKIP paired_${arm}_seed0_vs_${baseline_name}_${task}: ${baseline} absent"
        FAILED+=("paired_${arm}_seed0_vs_${baseline_name}_${task}_missing_baseline")
      fi
    done
  done
done

# ---------------------------------------------------------------------------
# Tier 8: supplemental split schemes
#
# Leave-one-cluster-out is the strictly weaker holdout; the gap between it and
# the primary LOUGO estimate is itself a reported result. The nested run is the
# honest comparator for the pinned configuration. Both are long: LOOGO has 52
# groups, LOCO has ~176.
#
# The fixed final-layer ESMC-6B candidate runs in Tier 3. Only its nested LOCO
# predecessor remains deliberately absent. `configs/logistic_esmc6b_loco.yaml`
# is the design 57d5313 retired: it sets
# `tune: true` over layer x C in five inner folds, and that commit showed the
# inner objective was an argmax over noise -- leave-one-group-out folds share
# ~98% of their training rows, yet a typical acceptor node used five of six C
# values across its 52 folds and 43.5% of picks landed on a grid boundary. It
# also groups on `cluster` alone rather than the charter section 7 union of
# sequence-identity components and reference-anchored orthogroups, so it could
# not be reported under the charter even if the search had been sound. It was
# killed in flight on 2026-08-07 after 21 h.
#
# The 6B depth sweep and response surfaces remain dropped: the fixed candidate
# answers the capacity question without spending another ~22 h on post-hoc
# optimization. Do not reinstate them without saying here why.
# ---------------------------------------------------------------------------
run_eval eval_loco_600m    "${CFG}/logistic_esmc600m_loco.yaml"
run_eval eval_loogo_nested "${CFG}/logistic_esmc600m_loogo.yaml"

# ---------------------------------------------------------------------------
# Tier 9: depth sweeps and response surfaces
#
# The historical fixed comparator explicitly uses layer 35 and C=0.1. That
# artifact does not select a deployment layer: the response surface is broad,
# the earlier inner search was an argmax over noise, and the ESMC functional
# example itself motivates inspecting information across depth.
# `sensitivity_map.py` maps the historical choices on `cluster+orthogroup` --
# the same partition the core comparison reports on -- so they are directly
# comparable.
#
# CAVEAT ON THE DEPTH SWEEP: `run.py sweep` builds `cluster`-only groups
# (run.py, cmd_sweep), not the charter section 7 union. Its layer profile is
# therefore measured on a weaker holdout than every reported arm, and
# `plm_depth_profile*` inherits that. The sensitivity map already carries a
# layer axis on the correct partition, so the sweep is a supplement, not the
# evidence for the pinned layer. Either label the figure as leave-one-cluster-out
# or drop it in favour of the sensitivity-map layer margin.
# ---------------------------------------------------------------------------
if [[ ! -s "${SWEEP_DIR}/esmc_600m_depth.tsv" ]]; then
  run_stage depth_600m \
    python code/ml/run.py sweep --db "$DB" --fasta "$FASTA" \
    --cache "$CACHE_600M" --out "${SWEEP_DIR}/esmc_600m_depth.tsv" \
    --layer_stride 1 --n_jobs "$NJOBS_MAP" --resume
else
  echo "=== SKIP  depth_600m (complete)"
fi

for spec in "sensmap_600m:" "knnprofile_600m:--family knn"; do
  nm="${spec%%:*}"; extra="${spec#*:}"
  if [[ -s "${EVAL_DIR}/${nm}_full.json" ]]; then
    echo "=== SKIP  ${nm} (complete)"
    continue
  fi
  # shellcheck disable=SC2086
  run_stage "$nm" \
    python code/ml/sensitivity_map.py --cache "$CACHE_600M" --layer-stride 1 \
    $extra --n-jobs "$NJOBS_MAP" --out "${EVAL_DIR}/${nm}_full"
done

# ---------------------------------------------------------------------------
# Tier 10: figures
# ---------------------------------------------------------------------------
for spec in "macro_aupr:" "micro_aupr:_micro" "macro_mcc:_mcc"; do
  metric="${spec%%:*}"; suffix="${spec##*:}"
  run_stage "fig_depth${suffix:-_macro}" \
    python code/viz/plot_plm_depth_profile.py \
    --sweep "${SWEEP_DIR}/esmc_600m_depth.tsv" \
    --metric "$metric" \
    --output "${FIG_ML_DEPLOYMENT}/plm_depth_profile${suffix}.pdf"
done

for spec in "macro_aupr:" "micro_aupr:_micro"; do
  metric="${spec%%:*}"; suffix="${spec##*:}"
  run_stage "fig_sensmap${suffix:-_macro}" \
    python code/viz/plot_sensitivity_map.py \
    --logistic "esmc_600m=${EVAL_DIR}/sensmap_600m_full.json" \
    --knn "esmc_600m=${EVAL_DIR}/knnprofile_600m_full.json" \
    --metric "$metric" \
    --output "${FIG_ML_DEPLOYMENT}/plm_sensitivity_map${suffix}.pdf"
done

run_stage fig_taxonomic_coverage \
  python code/viz/plot_taxonomic_coverage_tree.py \
  --output "${FIG_DATABASE}/taxonomic_coverage_tree.pdf"

run_stage fig_taxonomic_distribution \
  python code/viz/plot_taxonomy_enzyme_distribution.py \
  --output "${FIG_DATABASE}/taxonomic_enzyme_distribution.svg"

# The same claim on the tree rather than as a ranked distribution: every rank of
# the taxonomy is a branch, so Angiosperms and Dicots are branch points instead
# of rows, and the coverage is painted onto the branches themselves.
run_stage fig_taxonomic_branch_coverage \
  python code/viz/plot_taxonomy_branch_coverage.py \
  --output "${FIG_DATABASE}/taxonomic_branch_coverage.svg"

# Reruns the 0.7 clustering to draw its own numbers, so it is a check on the
# grouping as well as a figure: the counts printed here have to match the fold
# count the evaluate stages report.
run_stage fig_union_groups \
  python code/viz/plot_pid_union_group_schematic.py --outdir "$FIG_ML_HOMOLOGY"

# Exploratory model-species audit. The proxy is assigned per species, so the
# script collapses sequence predictions before inference and pairs the requested
# probability view with a held-out Brier-loss performance check.
run_stage fig_documented_species_donor_scores \
  python code/viz/plot_documented_species_donor_scores.py \
  --output-prefix "$FIG_ML_HOMOLOGY/documented_species_donor_scores"

# Sequence-level check for length-associated deployment scores. All reference
# predictions enter exact Theil-Sen fits for both donor nodes and the maximum
# acceptor-superclass probability.
run_stage fig_reference_score_vs_length \
  python code/viz/plot_reference_score_length_relationships.py \
  --output-prefix "$FIG_ML_HOMOLOGY/reference_score_vs_length"

run_stage fig_palette_sheets \
  python code/viz/palette.py --outdir "$FIG_SHARED"

# ---------------------------------------------------------------------------
echo "########## regeneration finished $(date '+%F %T')"
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "all stages succeeded"
else
  echo "FAILED stages (${#FAILED[@]}):"
  printf '  %s\n' "${FAILED[@]}"
fi
