#!/usr/bin/env python3
"""
summary_figure_stats.py

Assemble the endpoint-summary numbers, one row per reported arm in the endpoint
panel: five metrics per arm, the pinned reference broken out by empirical
label-support quantiles, and a label-distance breakout by empirical percent-
identity quantiles.

The primary arm list compresses the complete result table to the methods needed
for the endpoint comparison. The eight-cell independent-head MLP architecture
panel is represented by one fixed cell, d1/w256/ReLU, selected once by the
co-primary maximin rule rather than separately per endpoint. The complete MLP
panel and the post-panel shared-trunk sensitivity are shown in the dedicated
supplementary MLP figure. Two kinds of estimand are present, and which is which
is recorded per row:

  * deterministic arms -- one fit, and the estimand is that fit's metric;
  * ten-seed aggregates (random forest and the fixed MLP representative) --
    the selection record makes the seed aggregate the architecture-selection
    unit, so the estimand is the mean metric over the ten declared seeds.

Both get the *same* interval: a 95% bootstrap over the 52 union groups. For a
seeded arm the ten seeds are stacked as replicates, so every draw scores all
ten and averages within the draw. The sample SD across seeds is reported
separately, per metric, as `seed_sd` -- the stability number the acceptance
gate bounds, not an interval, and never plotted as one.

All metrics read the direct out-of-fold score field, per the charter's
2026-08-08 amendment. The resampling unit is the persisted union group
(`groups.tsv`), so every interval and every paired difference resamples the 52
LOUGO@70 groups, not the 337 enzymes -- enzymes inside one group are not
independent.

Paired differences reuse the same sampled groups for both arms, which is why
they are reported separately from the difference of two marginal intervals.
Two overlapping marginal CIs do not imply a non-significant paired difference.

Writes a tidy TSV plus a JSON with the paired tests.

  python code/ml/summary_figure_stats.py --n-boot 2000 --n-jobs 16
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import group_bootstrap_metrics, score_matrix_metric_suite  # noqa: E402
from provenance import config_hash, write_json  # noqa: E402
from run import load_config  # noqa: E402
from structure_matrix import ACTIVE_LINEAR_CONFIGS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RES = REPO_ROOT / "data/ml/results"
EVAL = REPO_ROOT / "data/ml/eval"

CONFIG_ROOT = REPO_ROOT / "code/ml/configs"


def current_result_hash(config: Path) -> str:
    """Resolve a reported arm from its pinned scientific config, not a stale ID."""
    return config_hash(load_config(config))


REFERENCE = current_result_hash(ACTIVE_LINEAR_CONFIGS["esmc"])
CURRENT_GLOBAL_LR = (
    EVAL
    / "bounded_global_lr"
    / current_result_hash(CONFIG_ROOT / "global_configuration_lr_loogo.yaml")
)

# Endpoints live on different tasks; donor carries two nodes, so hit-rate@3 is
# undefined there and the metric suite simply omits it.
TRANSFER = {
    "acceptor": {
        "mmseqs": CURRENT_GLOBAL_LR / "mmseqs2_transfer_predictions_acceptor_regime2_union_0.7.npz",
        "foldseek": CURRENT_GLOBAL_LR / "foldseek_transfer_predictions_acceptor_lddt.npz",
    },
    "donor": {
        "mmseqs": CURRENT_GLOBAL_LR / "mmseqs2_transfer_predictions_donor_regime2_union_0.7.npz",
        "foldseek": CURRENT_GLOBAL_LR / "foldseek_transfer_predictions_donor_lddt.npz",
    },
}
TRANSFER_PER_ENZYME = CURRENT_GLOBAL_LR / "mmseqs2_transfer_per_enzyme.tsv"

MANUSCRIPT_SEQUENCE_NN_DIR = REPO_ROOT / "results/mmseqs_nn_relaxed"
SEQUENCE_NN_CAPTION = "Sequence neighbors were identified with MMseqs2 without a minimum alignment coverage requirement."


def manuscript_sequence_nn_parameters(directory: Path, groups_file: Path) -> Dict[str, Any]:
    """Validate the relaxed sequence NN search against the manuscript groups."""
    summary = json.loads((directory / "mmseqs2_transfer.json").read_text())
    parameters = summary["identity_params"]["pid_params"]
    if parameters["coverage"] != 0:
        raise ValueError(f"Expected MMseqs2 sequence NN scores generated with -c 0 in {directory}")
    digest = hashlib.sha256(groups_file.read_bytes()).hexdigest()
    if summary["union_grouping"]["groups_file_sha256"] != digest:
        raise ValueError(f"Sequence NN scores in {directory} use a different union grouping")
    return parameters


def manuscript_sequence_nn_scores(directory: Path, task: str, *, loocv: bool = False) -> Path:
    regime = "regime1_leave_one_enzyme_out" if loocv else "regime2_union_0.7"
    return directory / f"mmseqs2_transfer_predictions_{task}_{regime}.npz"


METRICS = ("macro_aupr", "micro_aupr", "precision_at_1", "precision_at_3",
           "hit_rate_at_3")

# Family drives colour and is capped at the three identity steps palette.py
# allows. Selection-eligible labels are the `model_selection_point_panel.tsv`
# row labels verbatim, so a row can be traced from the figure to the table
# without a lookup.
#
# Grid-search and retired selection-ineligible arms are not drawn at all.
# The retired nested all-layer LR and the parameter-surface representatives
# (600M L34 LR, 6B L76 LR, 6B L75 kNN) are recorded where they belong, in
# `model_selection_parameter_surface{,_representatives}.tsv` and
# `LEARNED_MODEL_JUSTIFICATION.md`. A post-hoc surface maximum put on the same
# axes as the candidates gets compared to them whatever the caption says.

# (display label, family, config hash) -- one fit, group-bootstrap interval.
RUN_ARMS: List[tuple] = [
    ("ESMC-600M logistic (L35, C=0.1)", "esmc", REFERENCE),
    (
        "ESMC-600M kNN (cosine, k=5)",
        "esmc",
        current_result_hash(CONFIG_ROOT / "knn_esmc600m_loogo.yaml"),
    ),
    (
        "ESMC-600M kNN (Euclidean, k=5)",
        "esmc",
        current_result_hash(CONFIG_ROOT / "knn_euclidean_esmc600m_loogo.yaml"),
    ),
    (
        "ESMC-600M SVM (RBF, C=0.1)",
        "esmc",
        current_result_hash(CONFIG_ROOT / "svm_esmc600m_loogo.yaml"),
    ),
    (
        "ESMC-6B logistic (L79)",
        "other_plm",
        current_result_hash(CONFIG_ROOT / "logistic_esmc6b_loogo_final.yaml"),
    ),
    (
        "ESM3 structure embedding LR",
        "other_plm",
        current_result_hash(ACTIVE_LINEAR_CONFIGS["esm3_e"]),
    ),
    (
        "ESM3 function-logit LR",
        "other_plm",
        current_result_hash(ACTIVE_LINEAR_CONFIGS["esm3_fl"]),
    ),
    (
        "ESM3 E + FL logistic",
        "other_plm",
        current_result_hash(ACTIVE_LINEAR_CONFIGS["esm3_e_fl"]),
    ),
]

# Complete independent-head architecture registry. The supplementary figure
# consumes all eight cells; the endpoint figures consume PRIMARY_SEEDED_ARMS.
MLP_PANEL_ARMS: Dict[str, str] = {
    "esmc600m-layer35-mlp-d1_w64_relu":
        "ESMC-600M MLP d1/w64/ReLU (10-seed aggregate)",
    "esmc600m-layer35-mlp-d1_w64_tanh":
        "ESMC-600M MLP d1/w64/tanh (10-seed aggregate)",
    "esmc600m-layer35-mlp-d1_w256_relu":
        "ESMC-600M MLP d1/w256/ReLU (10-seed aggregate)",
    "esmc600m-layer35-mlp-d1_w256_tanh":
        "ESMC-600M MLP d1/w256/tanh (10-seed aggregate)",
    "esmc600m-layer35-mlp-d2_w64_relu":
        "ESMC-600M MLP d2/w64/ReLU (10-seed aggregate)",
    "esmc600m-layer35-mlp-d2_w64_tanh":
        "ESMC-600M MLP d2/w64/tanh (10-seed aggregate)",
    "esmc600m-layer35-mlp-d2_w256_relu":
        "ESMC-600M MLP d2/w256/ReLU (10-seed aggregate)",
    "esmc600m-layer35-mlp-d2_w256_tanh":
        "ESMC-600M MLP d2/w256/tanh (10-seed aggregate)",
}

PRIMARY_MLP_ARM_KEY = "esmc600m-layer35-mlp-d1_w256_relu"
PRIMARY_SEEDED_ARMS: Dict[str, str] = {
    "esmc-600m": "ESMC-600M random forest (10-seed aggregate)",
    PRIMARY_MLP_ARM_KEY: MLP_PANEL_ARMS[PRIMARY_MLP_ARM_KEY],
}
# Supplementary-only shared-trunk arm. It is intentionally absent from the
# endpoint registry and appears only in the dedicated MLP breakout.
EXPLORATORY_ARM_KEY = "esmc600m-layer35-multitask-mlp-d1_w256_relu"
EXPLORATORY_ARM_LABEL = (
    "ESMC-600M shared-trunk MLP d1/w256/ReLU (10-seed exploratory)"
)
EXPLORATORY_SENSITIVITY = "exploratory_sensitivity"
# Backward-compatible public name used by the plot tests. It is deliberately
# the compressed primary registry, not the full architecture panel.
SEEDED_ARMS = PRIMARY_SEEDED_ARMS
SELECTION_ELIGIBLE = "selection_eligible"
DIAGNOSTIC = "diagnostic"

# Every row now carries the same kind of interval -- a 95% group bootstrap over
# the 52 union groups -- so what distinguishes the seeded arms is the estimand
# inside it, not the uncertainty procedure.
SINGLE_FIT = "single_fit"
SEED_MEAN = "seed_mean_10"


def arms_for(task: str) -> List[tuple]:
    """Bootstrapped arms in draw order, learned then transfer.

    Yields ``(label, family, source)``. The seeded aggregates are handled
    separately because their estimand is a mean over ten runs, not one fit.
    """
    return [(label, family, RES / h) for label, family, h in RUN_ARMS] + [
        ("MMseqs2 sequence NN", "transfer", TRANSFER[task]["mmseqs"]),
        ("Foldseek structure NN (lDDT)", "transfer", TRANSFER[task]["foldseek"]),
    ]

def load_arm(source: Path, task: str = "acceptor") -> Dict[str, Any]:
    npz = source / f"predictions_{task}.npz" if source.is_dir() else source
    data = np.load(npz, allow_pickle=True)
    return {
        "enzyme_ids": [str(x) for x in data["enzyme_ids"]],
        "node_names": [str(x) for x in data["node_names"]],
        "y_true": np.asarray(data["y_true"], dtype=int),
        "y_score": np.asarray(data["y_score"], dtype=float),
        "covered": (np.asarray(data["covered"], dtype=bool)
                    if "covered" in data else None),
    }


def read_groups(path: Path, enzyme_ids: Sequence[str]) -> np.ndarray:
    mapping: Dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            if line.strip():
                enzyme, group = line.rstrip("\n").split("\t")
                mapping[enzyme] = group
    return np.asarray([mapping[e] for e in enzyme_ids], dtype=object)


def read_identity() -> Dict[str, float]:
    out: Dict[str, float] = {}
    with TRANSFER_PER_ENZYME.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["regime"] != "regime2_union_0.7" or row["task"] != "acceptor":
                continue
            try:
                out[row["enzyme_id"]] = float(row["donor_identity"])
            except (TypeError, ValueError):
                # No qualifying alignment is missing evidence, not 0% identity.
                # Keep it outside PID strata instead of manufacturing a value.
                out[row["enzyme_id"]] = float("nan")
    return out


def empirical_quantile_bins(
    values: np.ndarray,
    *,
    max_bins: int = 4,
    min_items: int = 3,
) -> List[Dict[str, Any]]:
    """Tie-preserving, approximately equal-frequency empirical bins.

    The number of bins is reduced when an endpoint is small, and cut points are
    observed values at empirical quantiles. Equal values are never split across
    bins. This makes the support/PID panels describe the distributions actually
    present in this benchmark instead of carrying round-number cutoffs that put
    almost every row in the middle two buckets.
    """
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    observed = values[finite]
    if observed.size == 0:
        return []
    n_bins = min(max_bins, max(1, observed.size // min_items))
    if n_bins == 1:
        cuts: List[float] = []
    else:
        raw = np.quantile(
            observed,
            np.arange(1, n_bins) / n_bins,
            method="higher",
        )
        cuts = sorted({float(value) for value in np.atleast_1d(raw)
                       if value < observed.max()})

    bins: List[Dict[str, Any]] = []
    lower = -np.inf
    for upper in [*cuts, np.inf]:
        member = finite & (values > lower) & (values <= upper)
        indices = np.flatnonzero(member).tolist()
        if indices:
            bins.append({
                "indices": indices,
                "lower_open": None if not np.isfinite(lower) else float(lower),
                "upper_closed": None if not np.isfinite(upper) else float(upper),
                "observed_min": float(values[indices].min()),
                "observed_max": float(values[indices].max()),
                "n": len(indices),
            })
        lower = upper
    return bins


def support_bin_label(block: Dict[str, Any], index: int) -> str:
    lo, hi = int(block["observed_min"]), int(block["observed_max"])
    span = str(lo) if lo == hi else f"{lo}–{hi}"
    return f"Q{index + 1}: {span} positives"


def pid_bin_label(block: Dict[str, Any], index: int) -> str:
    lo = 100.0 * block["observed_min"]
    hi = 100.0 * block["observed_max"]
    span = f"{lo:.1f}%" if abs(lo - hi) < 0.05 else f"{lo:.1f}–{hi:.1f}%"
    return f"Q{index + 1}: {span} PID"


def interval_block(
    y_true, y_score, groups, columns, *, rows=None, y_score_b=None,
    n_boot: int, n_jobs: int, seed: int = 0,
) -> Dict[str, Any]:
    """Group-bootstrap one arm, or two arms paired on identical draws."""
    if rows is not None:
        y_true, y_score, groups = y_true[rows], y_score[rows], groups[rows]
        if y_score_b is not None:
            y_score_b = y_score_b[rows]
    return group_bootstrap_metrics(
        y_true, y_score, groups, columns,
        Y_score_b=y_score_b, k_values=[1, 3], n_boot=n_boot,
        alpha=0.05, random_state=seed, n_jobs=n_jobs,
    )


def _vacuous(metric: str, n_nodes: Optional[int]) -> bool:
    """True when a ranking@k metric is forced by the node count alone.

    With k >= n_nodes the top-k list covers every eligible node, so hit-rate@k
    is identically 1 and carries no information about the model. Recording it
    would put a point at 1.0 with a zero-width interval next to real estimates.
    """
    if n_nodes is None or not metric.endswith(("_at_1", "_at_3")):
        return False
    return int(metric.rsplit("_", 1)[1]) >= n_nodes


def emit(block: Dict[str, Any], keys=METRICS,
         n_nodes: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    iv = (block.get("arm_a") or {}).get("intervals") or {}
    keys = [k for k in keys if not _vacuous(k, n_nodes)]
    return {
        k: {
            "point": iv[k]["point"],
            "lower": iv[k]["lower"],
            "upper": iv[k]["upper"],
        }
        for k in keys
        if k in iv
    }


def emit_delta(block: Dict[str, Any], keys=METRICS) -> Dict[str, Dict[str, float]]:
    diff = block.get("difference_a_minus_b") or {}
    return {
        k: {
            "point": diff[k]["point"],
            "lower": diff[k]["lower"],
            "upper": diff[k]["upper"],
            "tail_mass_at_or_below_zero": diff[k].get("tail_mass_at_or_below_zero"),
            "significant": bool(diff[k]["lower"] > 0 or diff[k]["upper"] < 0),
        }
        for k in keys
        if k in diff
    }


def seeded_arm_metrics(
    arm_key: str, task: str, node_names: Sequence[str], groups: np.ndarray,
    *, n_boot: int, n_jobs: int, seed: int,
    index_name: str = "seeded_panel.json",
) -> Dict[str, Any]:
    """Group-bootstrap interval around an arm's ten-seed mean, plus its seed SD.

    The estimand is the mean metric over the ten declared seeds -- the unit the
    selection record makes eligible, since no individual seed is promotable. The
    uncertainty procedure is the same group bootstrap every other arm gets, so
    the interval here means what it means everywhere else on the axes.

    Both facts are needed and neither substitutes for the other. The ten seeds
    are stacked as bootstrap replicates, so each union-group draw scores all ten
    and averages the metrics *within* the draw: that is a confidence interval
    for the seed-mean estimand, and it is wide, because 52 groups is what limits
    this benchmark. The sample SD across seeds is reported alongside it as the
    stability number the acceptance gate bounds at 0.02 macro-AUPR; it is two to
    three orders of magnitude narrower and answers a different question.
    """
    payload = json.loads((EVAL / index_name).read_text(encoding="utf-8"))
    runs = sorted(
        (r for r in payload["runs"] if r["arm"] == arm_key and r["complete"]),
        key=lambda r: r["seed"],
    )
    if not runs:
        raise SystemExit(f"seeded arm {arm_key!r} has no complete runs")

    per_seed: List[Dict[str, float]] = []
    stacked: List[np.ndarray] = []
    reference_ids: Optional[List[str]] = None
    y_true: Optional[np.ndarray] = None
    for run in runs:
        arm = load_arm(RES / run["config_hash"], task)
        cols = [arm["node_names"].index(n) for n in node_names]
        # Stacking silently misaligned matrices would corrupt every seeded
        # interval without raising, so the row order is checked, not assumed.
        if reference_ids is None:
            reference_ids, y_true = arm["enzyme_ids"], arm["y_true"][:, cols]
        elif arm["enzyme_ids"] != reference_ids:
            raise SystemExit(
                f"seed {run['seed']} of {arm_key!r} has a different enzyme "
                "order; the seeds cannot be stacked as replicates"
            )
        stacked.append(arm["y_score"][:, cols])
        per_seed.append(
            score_matrix_metric_suite(
                arm["y_true"], arm["y_score"], cols, k_values=[1, 3],
            )
        )

    assert y_true is not None
    block = group_bootstrap_metrics(
        y_true, np.stack(stacked), groups, list(range(len(node_names))),
        k_values=[1, 3], n_boot=n_boot, alpha=0.05, random_state=seed,
        n_jobs=n_jobs,
    )
    values = emit(block, n_nodes=len(node_names))
    for metric, entry in values.items():
        observed = [suite[metric] for suite in per_seed if metric in suite]
        # ddof=1: these ten seeds are a sample of the initialization
        # distribution, not its population.
        entry["seed_sd"] = (float(np.std(observed, ddof=1))
                            if len(observed) > 1 else 0.0)
        entry["seed_mean"] = float(np.mean(observed)) if observed else None
        entry["n_seeds"] = len(observed)
    return {
        "seeds": [int(r["seed"]) for r in runs],
        "config_hashes": [r["config_hash"] for r in runs],
        "metrics": values,
    }


def compress_primary_presentation(out_tsv: Path, out_json: Path) -> int:
    """Reduce an existing endpoint artifact to the fixed primary arm set.

    This is an idempotent presentation-only refresh: it preserves every numeric
    value for retained arms and all support/PID diagnostics. The full MLP panel
    remains in ``seeded_panel.json`` and the normalized result table.
    """
    if not out_tsv.exists() or not out_json.exists():
        raise SystemExit(
            "--compress-primary-only requires existing summary TSV/JSON artifacts"
        )
    primary_labels = {
        label for label, _family, _source in arms_for("acceptor")
    } | set(PRIMARY_SEEDED_ARMS.values())
    with out_tsv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or [])
        rows = [
            row for row in reader
            if row["panel"] != "arms" or row["row_label"] in primary_labels
        ]
    stats = json.loads(out_json.read_text(encoding="utf-8"))
    stats["arms"] = {
        label: arm for label, arm in stats["arms"].items()
        if label in primary_labels
    }
    for arm in stats["arms"].values():
        arm["presentation_status"] = SELECTION_ELIGIBLE
    stats["arm_population"] = (
        "compressed primary endpoint comparison: deterministic candidates, "
        "transfer baselines, random forest, and one fixed independent-head MLP "
        "representative (d1/w256/ReLU, chosen once by co-primary maximin); the "
        "complete eight-cell MLP panel and shared-trunk sensitivity are reported "
        "only in the supplementary MLP architecture figure"
    )
    stats["mlp_presentation"] = {
        "primary_representative_key": PRIMARY_MLP_ARM_KEY,
        "primary_representative_label": MLP_PANEL_ARMS[PRIMARY_MLP_ARM_KEY],
        "selection_rule": (
            "highest minimum of class and superclass ten-seed mean macro-AUPR; "
            "one architecture fixed across every endpoint"
        ),
        "supplementary_figure": (
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/supplementary_mlp_architecture_panel.pdf"
        ),
        "shared_trunk_in_primary": False,
    }
    stats["presentation_counts"] = {
        SELECTION_ELIGIBLE: len(stats["arms"]),
        EXPLORATORY_SENSITIVITY: 0,
    }
    with out_tsv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    write_json(stats, out_json)
    print(f"compressed {out_tsv} and {out_json} to {len(stats['arms'])} arms")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="acceptor",
                        choices=("acceptor", "donor"))
    parser.add_argument("--level", default="class")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="explicit PCG64 seed for every group-bootstrap stream (default: 0)",
    )
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--out-tsv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--compress-primary-only", action="store_true",
        help="remove MLP breakout rows from existing artifacts without resampling",
    )
    args = parser.parse_args()
    if args.out_tsv is None:
        args.out_tsv = EVAL / f"summary_figure_points_{args.level}.tsv"
    if args.out_json is None:
        args.out_json = EVAL / f"summary_figure_stats_{args.level}.json"
    if args.compress_primary_only:
        return compress_primary_presentation(args.out_tsv, args.out_json)
    ARMS = arms_for(args.task)

    ref = json.loads(
        (RES / REFERENCE / f"metrics_{args.task}.json").read_text())
    node_names = ref["charter_report"]["endpoints"][args.level]["node_names"]
    groups_all = read_groups(RES / REFERENCE / "groups.tsv",
                             load_arm(RES / REFERENCE, args.task)["enzyme_ids"])
    identity = read_identity()

    head = load_arm(RES / REFERENCE, args.task)
    enzyme_ids = head["enzyme_ids"]
    head_cols = [head["node_names"].index(n) for n in node_names]
    positives = head["y_true"][:, head_cols].sum(axis=0)

    rows: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "task": args.task,
        "level": args.level,
        "score_field": "y_score (direct out-of-fold)",
        "resampling_unit": "persisted union group (groups.tsv), 52 groups",
        "n_boot": args.n_boot,
        "alpha": 0.05,
        "bootstrap_procedure": {
            "rng": "numpy.random.Generator(PCG64)",
            "seed": args.bootstrap_seed,
            "resampling_unit": "persisted union group (groups.tsv)",
            "paired_contrasts_share_draws_across_arms": True,
        },
        "n_nodes": len(node_names),
        "n_enzymes": len(enzyme_ids),
        "reference_arm": {
            "label": "ESMC-600M logistic (L35, C=0.1)",
            "config_hash": REFERENCE,
            "role": "pinned reference arm; method selection is not frozen",
        },
        "arm_population": (
            "compressed primary endpoint comparison: deterministic candidates, "
            "transfer baselines, random forest, and one fixed independent-head "
            "MLP representative (d1/w256/ReLU, chosen once by co-primary "
            "maximin); the complete MLP panel and shared-trunk sensitivity are "
            "reported only in the supplementary MLP architecture figure"
        ),
        "interval_semantics": (
            "every arm: 95% percentile interval from a bootstrap over the 52 "
            "persisted union groups"
        ),
        "estimand_semantics": {
            SINGLE_FIT: "the metric of one fitted model",
            SEED_MEAN: (
                "the mean metric over ten declared seeds, averaged within each "
                "bootstrap draw; each seeded arm also reports seed_sd, the "
                "sample SD across seeds, as its stability number"
            ),
        },
        "arms": {},
        "support_strata": {},
        "pid_strata": {},
        "paired_vs_reference": {},
        "paired_vs_mmseqs": {},
    }

    # -- marginal intervals, one row per arm x metric ----------------------
    loaded: Dict[str, Dict[str, Any]] = {}
    for label, family, source in ARMS:
        arm = load_arm(source, args.task)
        loaded[label] = arm
        cols = [arm["node_names"].index(n) for n in node_names]
        block = interval_block(
            arm["y_true"], arm["y_score"], groups_all, cols,
            n_boot=args.n_boot, n_jobs=args.n_jobs, seed=args.bootstrap_seed,
        )
        values = emit(block)
        stats["arms"][label] = {
            "family": family,
            "estimand": SINGLE_FIT,
            "presentation_status": SELECTION_ELIGIBLE,
            "metrics": values,
        }
        for metric, v in values.items():
            rows.append({
                "panel": "arms", "row_label": label, "family": family,
                "estimand": SINGLE_FIT,
                "presentation_status": SELECTION_ELIGIBLE, "n_seeds": 1,
                "metric": metric, "n": len(enzyme_ids), "n_nodes": len(cols),
                **v,
            })
        print(f"[arms] {label}", flush=True)

    # -- ten-seed aggregates -----------------------------------------------
    # The estimand is the seed mean; the interval is the same group bootstrap
    # the single-fit arms get, with the ten seeds stacked as replicates so each
    # draw averages over them. Roughly ten times the work of a single-fit arm,
    # which is the price of putting these rows on a comparable footing instead
    # of beside one.
    for arm_key, label in SEEDED_ARMS.items():
        aggregate = seeded_arm_metrics(
            arm_key, args.task, node_names, groups_all,
            n_boot=args.n_boot, n_jobs=args.n_jobs, seed=args.bootstrap_seed,
        )
        values = aggregate["metrics"]
        stats["arms"][label] = {
            "family": "esmc",
            "estimand": SEED_MEAN,
            "presentation_status": SELECTION_ELIGIBLE,
            "seeds": aggregate["seeds"],
            "config_hashes": aggregate["config_hashes"],
            "metrics": values,
        }
        for metric, v in values.items():
            rows.append({
                "panel": "arms", "row_label": label, "family": "esmc",
                "estimand": SEED_MEAN,
                "presentation_status": SELECTION_ELIGIBLE,
                "n_seeds": v["n_seeds"],
                "metric": metric, "n": len(enzyme_ids),
                "n_nodes": len(node_names),
                "point": v["point"], "lower": v["lower"], "upper": v["upper"],
            })
        print(f"[seeded] {label}: {len(aggregate['seeds'])} seeds", flush=True)

    stats["presentation_counts"] = {
        SELECTION_ELIGIBLE: sum(
            arm.get("presentation_status") == SELECTION_ELIGIBLE
            for arm in stats["arms"].values()
        ),
        EXPLORATORY_SENSITIVITY: 0,
    }
    stats["mlp_presentation"] = {
        "primary_representative_key": PRIMARY_MLP_ARM_KEY,
        "primary_representative_label": MLP_PANEL_ARMS[PRIMARY_MLP_ARM_KEY],
        "selection_rule": (
            "highest minimum of class and superclass ten-seed mean macro-AUPR; "
            "one architecture fixed across every endpoint"
        ),
        "supplementary_figure": (
            "results/figures/ml/03_results_funcpred_ai_homology_guarded/supplementary_mlp_architecture_panel.pdf"
        ),
        "shared_trunk_in_primary": False,
    }

    baseline = float(np.mean([head["y_true"][:, j].mean() for j in head_cols]))
    micro_baseline = float(head["y_true"][:, head_cols].mean())
    stats["prevalence_baseline"] = {"macro_aupr": baseline,
                                    "micro_aupr": micro_baseline}

    # -- reference arm, empirical label-support quantiles ------------------
    support_bins = empirical_quantile_bins(positives)
    stats["support_stratification"] = {
        "method": (
            "tie-preserving empirical quantiles of positive-enzyme count; "
            "up to four bins with at least three nodes per requested bin"
        ),
        "bins": [],
    }
    for bin_index, support_bin in enumerate(support_bins):
        keep = support_bin["indices"]
        tag = support_bin_label(support_bin, bin_index)
        cols = [head_cols[j] for j in keep]
        block = interval_block(head["y_true"], head["y_score"], groups_all, cols,
                               n_boot=args.n_boot, n_jobs=args.n_jobs,
                               seed=args.bootstrap_seed)
        # Both arms are cut to the same node list in the same order, so the
        # paired draw compares like with like column by column.
        mm = loaded["MMseqs2 sequence NN"]
        mm_cols = [mm["node_names"].index(node_names[j]) for j in keep]
        paired = group_bootstrap_metrics(
            head["y_true"][:, cols], head["y_score"][:, cols], groups_all,
            list(range(len(cols))),
            Y_score_b=mm["y_score"][:, mm_cols], k_values=[1, 3],
            n_boot=args.n_boot, alpha=0.05, random_state=args.bootstrap_seed,
            n_jobs=args.n_jobs,
        )
        values = emit(block, n_nodes=len(cols))
        stats["support_strata"][tag] = {
            "n_nodes": len(cols),
            "median_positives": float(np.median([positives[j] for j in keep])),
            "definition": {key: value for key, value in support_bin.items()
                           if key != "indices"},
            "metrics": values,
            "paired_minus_mmseqs": emit_delta(paired),
        }
        stats["support_stratification"]["bins"].append({
            "label": tag,
            **{key: value for key, value in support_bin.items()
               if key != "indices"},
        })
        for metric, v in values.items():
            rows.append({
                "panel": "support", "row_label": tag,
                "family": "support", "estimand": SINGLE_FIT,
                "presentation_status": DIAGNOSTIC,
                "n_seeds": 1, "metric": metric,
                "n": len(enzyme_ids), "n_nodes": len(cols), **v,
            })
        print(f"[support] {tag}: {len(cols)} nodes", flush=True)

    # -- label distance: percent identity to the characterized set ---------
    ident = np.asarray([identity.get(e, float("nan")) for e in enzyme_ids],
                       dtype=float)
    mm = loaded["MMseqs2 sequence NN"]
    mm_cols = [mm["node_names"].index(n) for n in node_names]
    pid_bins = empirical_quantile_bins(ident, max_bins=4, min_items=20)
    stats["pid_stratification"] = {
        "method": (
            "tie-preserving empirical quartiles of nearest-training MMseqs2 "
            "identity among rows with a qualifying alignment"
        ),
        "n_with_identity": int(np.isfinite(ident).sum()),
        "n_without_identity": int((~np.isfinite(ident)).sum()),
        "without_identity_policy": (
            "excluded from PID strata; no qualifying alignment is not imputed "
            "as zero identity"
        ),
        "bins": [],
    }
    for bin_index, pid_bin in enumerate(pid_bins):
        tag = pid_bin_label(pid_bin, bin_index)
        sel = np.asarray(pid_bin["indices"], dtype=int)
        stats["pid_stratification"]["bins"].append({
            "label": tag,
            **{key: value for key, value in pid_bin.items() if key != "indices"},
        })
        for label, source_key, cols in (
            ("ESMC-600M logistic (L35, C=0.1)", head, head_cols),
            ("MMseqs2 sequence NN", mm, mm_cols),
        ):
            block = interval_block(
                source_key["y_true"], source_key["y_score"], groups_all, cols,
                rows=sel, n_boot=args.n_boot, n_jobs=args.n_jobs,
                seed=args.bootstrap_seed,
            )
            values = emit(block)
            stats["pid_strata"].setdefault(tag, {})[label] = {
                "n_enzymes": int(sel.size), "metrics": values,
            }
            for metric, v in values.items():
                rows.append({
                    "panel": "pid", "row_label": f"{tag} | {label}",
                    "family": "esmc" if "ESMC" in label else "transfer",
                    "estimand": SINGLE_FIT,
                    "presentation_status": DIAGNOSTIC, "n_seeds": 1,
                    "metric": metric, "n": int(sel.size),
                    "n_nodes": len(cols), **v,
                })
        paired = group_bootstrap_metrics(
            head["y_true"][np.ix_(sel, head_cols)],
            head["y_score"][np.ix_(sel, head_cols)],
            groups_all[sel], list(range(len(head_cols))),
            Y_score_b=mm["y_score"][np.ix_(sel, mm_cols)], k_values=[1, 3],
            n_boot=args.n_boot, alpha=0.05, random_state=args.bootstrap_seed,
            n_jobs=args.n_jobs,
        )
        stats["pid_strata"][tag]["paired_minus_mmseqs"] = emit_delta(paired)
        print(f"[pid] {tag}: {sel.size} enzymes", flush=True)

    # -- paired contrasts against the two reference arms -------------------
    # Bootstrapped arms only. A seeded arm's paired contrast is defined against
    # the predeclared deployment seed rather than the aggregate, and
    # `model_selection_tables.py` already reports those from the seed-0 paired
    # runs; recomputing them here against a mean would invent a comparison the
    # selection record does not permit.
    for ref_label, ref_arm in (("reference", head), ("mmseqs", mm)):
        ref_cols = [ref_arm["node_names"].index(n) for n in node_names]
        for label, _family, _source in ARMS:
            if label == ("ESMC-600M logistic (L35, C=0.1)"
                         if ref_label == "reference" else "MMseqs2 sequence NN"):
                continue
            arm = loaded[label]
            cols = [arm["node_names"].index(n) for n in node_names]
            paired = group_bootstrap_metrics(
                arm["y_true"][:, cols], arm["y_score"][:, cols], groups_all,
                list(range(len(cols))),
                Y_score_b=ref_arm["y_score"][:, ref_cols], k_values=[1, 3],
                n_boot=args.n_boot, alpha=0.05, random_state=args.bootstrap_seed,
                n_jobs=args.n_jobs,
            )
            key = f"paired_vs_{ref_label}"
            stats[key][label] = emit_delta(paired)
            print(f"[{key}] {label}", flush=True)

    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_tsv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["panel", "row_label", "family", "estimand",
                        "presentation_status", "n_seeds", "metric", "n",
                        "n_nodes", "point", "lower", "upper"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    write_json(stats, args.out_json)
    print(f"\nwrote {args.out_tsv} ({len(rows)} rows) and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
