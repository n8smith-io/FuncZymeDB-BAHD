#!/usr/bin/env python3
"""
run.py

Single entry point for the FuncPred-AI classifier. One config in, one
hash-keyed results directory out.

Usage examples:

1) Cluster-threshold scan -- run this first. It can invalidate the whole
group-aware approach, and it is cheap:
python code/ml/run.py scan \
--db data/database/BAHDv8.pfam.json \
--fasta data/database/BAHDv8.pfam.fa

2) Report the label space that the >=5 floor produces, per ontology level:
python code/ml/run.py labels \
--db data/database/BAHDv8.pfam.json \
--fasta data/database/BAHDv8.pfam.fa

3) Full evaluation from a config file:
python code/ml/run.py evaluate --config code/ml/configs/logistic_esmc600m.yaml

Both declared tasks are run and reported separately. There is no option to
aggregate them: donor type is a binary problem with a ~0.54 prevalence baseline
and acceptor class is a multi-label problem reaching ~0.11, so a combined
headline number would say nothing (R2/R3 comment 7).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UTILS_DIR = REPO_ROOT / "code" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

import calibration as calib  # noqa: E402
from data import (  # noqa: E402
    LabelSpace,
    assert_file_sha256,
    apply_group_support_floor,
    load_dataset,
    load_orthogroup_map,
    og_orphan_mask,
    select_nodes,
    sha256_file,
)
from env import describe as env_describe, load_project_env  # noqa: E402
from evaluation import (  # noqa: E402
    evaluate,
    evaluate_holdout,
    fit_final_models,
    skip_report,
)
from features import (  # noqa: E402
    EmbeddingCache,
    FeatureSet,
    LayerSelector,
    feature_set_from_config,
)
from metrics import (  # noqa: E402
    aggregate_over_columns,
    group_bootstrap_metrics,
    node_metrics,
    score_matrix_metric_suite,
)
from models import (  # noqa: E402
    STOCHASTIC_FAMILIES,
    assert_no_class_weight,
    build_model,
)
from multitask_mlp import (  # noqa: E402
    evaluate_multitask,
    evaluate_multitask_holdout,
    fit_final_multitask_model,
)
from provenance import Manifest, write_json, write_rows_tsv  # noqa: E402
from similarity import (  # noqa: E402
    cluster_connected_components,
    provenance as similarity_provenance,
    threshold_scan,
)
from splitters import build_groups, make_folds  # noqa: E402

TASKS = ("donor", "acceptor")


def load_config(path: Path | str) -> Dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "PyYAML is required for YAML configs. Add it to fz.yaml and the fz env."
            ) from exc
        return yaml.safe_load(text)
    return json.loads(text)


def validate_evaluation_contract(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize the scientific role declared by a run config.

    ``lougo_70_pid`` is the shared model-selection benchmark: leave one union
    group out, where union groups connect reference-anchored orthogroups and
    >=70%-PID sequence components.  A temporal split is deliberately a
    different estimand.  It is permitted only as a final supplement generated
    from an already selected LOUGO method, never as another candidate or a
    source of tuning decisions.

    Older exploratory configs may omit ``evaluation``.  They remain runnable,
    but are explicitly ineligible for FuncPred-AI model selection.
    """

    raw = config.get("evaluation")
    holdout = config.get("data", {}).get("holdout", "include")
    if raw is None:
        if holdout == "exclude":
            raise SystemExit(
                "A temporal/held-out config must declare evaluation.regime and "
                "evaluation.role; unclassified holdouts cannot enter reporting."
            )
        return {
            "regime": "legacy_or_unspecified",
            "role": "unclassified",
            "selection_eligible": False,
            "result_scope": "exploratory_or_legacy",
        }
    if not isinstance(raw, dict):
        raise SystemExit("evaluation must be a mapping")

    regime = str(raw.get("regime", "")).strip()
    role = str(raw.get("role", "")).strip()
    eligible = bool(raw.get("selection_eligible", False))
    selection_unit = str(raw.get("selection_unit", "single_config")).strip()
    split = config.get("splits", {})

    if regime == "lougo_70_pid":
        failures = []
        if split.get("grouping") != "cluster+orthogroup":
            failures.append("splits.grouping must be cluster+orthogroup")
        try:
            threshold = float(split.get("min_seq_id"))
        except (TypeError, ValueError):
            threshold = float("nan")
        if not np.isfinite(threshold) or not np.isclose(threshold, 0.70):
            failures.append("splits.min_seq_id must be 0.70")
        if split.get("scheme") != "leave_one_group_out":
            failures.append("splits.scheme must be leave_one_group_out")
        if holdout != "include":
            failures.append("data.holdout must be include")
        if role not in {"candidate", "baseline", "sensitivity"}:
            failures.append("evaluation.role must be candidate, baseline, or sensitivity")
        if role == "candidate" and not eligible:
            failures.append("candidate configs must be selection eligible")
        if role == "sensitivity" and eligible:
            failures.append("sensitivity configs cannot be selection eligible")
        if eligible and role not in {"candidate", "baseline"}:
            failures.append(
                "only candidate or baseline configs may be selection eligible"
            )
        complexity_tier = raw.get("complexity_tier")
        if complexity_tier is not None and (
            not isinstance(complexity_tier, int) or complexity_tier < 1
        ):
            failures.append(
                "legacy complexity_tier must be a positive integer when present"
            )
        family = str(config.get("model", {}).get("family", "logistic"))
        stochastic = family in STOCHASTIC_FAMILIES
        if selection_unit not in {"single_config", "seed_aggregate"}:
            failures.append("selection_unit must be single_config or seed_aggregate")
        if stochastic and eligible and selection_unit != "seed_aggregate":
            failures.append(
                "selection-eligible stochastic models require a seed_aggregate"
            )
        if not stochastic and selection_unit == "seed_aggregate":
            failures.append("deterministic models cannot use a seed_aggregate")
        if selection_unit == "seed_aggregate":
            required_seeds = raw.get("required_seeds")
            deployment_seed = raw.get("deployment_seed")
            if not isinstance(required_seeds, list) or len(set(required_seeds)) < 2:
                failures.append("seed_aggregate requires at least two required_seeds")
            elif deployment_seed not in required_seeds:
                failures.append("deployment_seed must be one of required_seeds")
        if failures:
            raise SystemExit(
                "Invalid LOUGO@70 evaluation contract: " + "; ".join(failures)
            )
        if eligible and role == "candidate":
            result_scope = "funcpred_ai_model_selection"
        elif eligible and role == "baseline":
            result_scope = "baseline_method_selection"
        else:
            result_scope = "matched_model_selection_comparator"
    elif regime == "temporal_holdout":
        failures = []
        if role != "final_supplement":
            failures.append("evaluation.role must be final_supplement")
        if eligible:
            failures.append("temporal evaluation cannot be selection eligible")
        if holdout != "exclude":
            failures.append("data.holdout must be exclude")
        if not bool(raw.get("run_after_model_selection", False)):
            failures.append("run_after_model_selection must be true")
        if bool(raw.get("template", False)):
            failures.append(
                "this is a template; generate a locked temporal config from the "
                "selected LOUGO method with make_temporal_config.py"
            )
        if not raw.get("selected_method_config_hash"):
            failures.append("selected_method_config_hash is required")
        if raw.get("source_regime") != "lougo_70_pid":
            failures.append("source_regime must be lougo_70_pid")
        if failures:
            raise SystemExit(
                "Invalid final temporal-supplement contract: " + "; ".join(failures)
            )
        result_scope = "supplementary_or_reviewer_only"
    else:
        raise SystemExit(
            f"Unknown evaluation.regime={regime!r}; expected lougo_70_pid or "
            "temporal_holdout."
        )

    return {
        **raw,
        "regime": regime,
        "role": role,
        "selection_eligible": eligible,
        "selection_unit": selection_unit,
        "individual_run_selection_eligible": (
            eligible and selection_unit == "single_config"
        ),
        "result_scope": result_scope,
    }


# -- subcommands ---------------------------------------------------------


def cmd_scan(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.db, args.fasta, apply_floor=False)
    thresholds = [float(t) for t in args.thresholds.split(",")]
    rows = threshold_scan(dataset.sequences, thresholds)
    for row in rows:
        print(
            f"min_seq_id={row['min_seq_id']:.2f}  components={row['n_components']:4d}  "
            f"largest={row['largest_component']:4d} ({row['largest_fraction']:.1%})  "
            f"singletons={row['singletons']:4d}"
        )
    if args.out:
        write_json(
            {"params": similarity_provenance(), "scan": rows}, args.out
        )
        print(f"\nwrote {args.out}")
    return 0


def cmd_labels(args: argparse.Namespace) -> int:
    dataset = load_dataset(
        args.db, args.fasta, min_positives=args.min_positives, apply_floor=True
    )
    print(json.dumps(dataset.provenance(), indent=1))
    print()
    for task in TASKS:
        space = dataset.task(task)
        print(f"== {task}: {space.n_nodes} nodes above the floor")
        counts = sorted(
            zip(space.node_names, space.positives()), key=lambda kv: -kv[1]
        )
        for name, positives in counts:
            print(f"   {positives:4d}  ({positives / dataset.n:.3f})  {name}")
        print()
    if args.out:
        rows: List[Dict[str, Any]] = []
        for task, report in (
            ("acceptor", dataset.acceptor_floor),
            ("donor", dataset.donor_floor),
        ):
            if report:
                rows.extend({"task": task, **row} for row in report.to_rows())
        write_rows_tsv(rows, args.out)
        print(f"wrote {args.out}")
    return 0


def _build_features(config: Dict[str, Any], enzyme_ids: List[str]) -> FeatureSet:
    try:
        return feature_set_from_config(config["features"], enzyme_ids)
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid config.features: {exc}") from exc


def _holdout_features(config: Dict[str, Any], holdout_ids: List[str]) -> np.ndarray:
    return _build_features(config, holdout_ids).X


def _apply_declared_search_grid(spec, model_cfg: Dict[str, Any]) -> None:
    """Replace a registry default with a config-owned, auditable search grid.

    Registry grids are convenient exploratory defaults, but a confirmatory or
    disclosed development run needs its exact search space in the hashed YAML.
    Transformer depth is never added here: it is fixed by the config, and the
    evaluation harness rejects a multi-layer search grid.
    """

    raw = model_cfg.get("search_grid")
    if raw is None:
        return
    if model_cfg.get("params"):
        raise SystemExit("model.search_grid and model.params are mutually exclusive")
    if not isinstance(raw, list) or not raw:
        raise SystemExit("model.search_grid must be a non-empty list of mappings")

    grid: List[Dict[str, Any]] = []
    for index, block in enumerate(raw):
        if not isinstance(block, dict) or not block:
            raise SystemExit(
                f"model.search_grid[{index}] must be a non-empty mapping"
            )
        normalized: Dict[str, Any] = {}
        for parameter, values in block.items():
            if not isinstance(values, (list, tuple)) or not values:
                raise SystemExit(
                    f"model.search_grid[{index}].{parameter} must be a "
                    "non-empty list"
                )
            normalized[str(parameter)] = list(values)
        grid.append(normalized)

    spec.param_grid = copy.deepcopy(grid)
    assert_no_class_weight(spec)


def _evaluate_config(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    evaluation_contract = validate_evaluation_contract(config)
    data_cfg = config["data"]
    try:
        assert_file_sha256(
            data_cfg["db"],
            data_cfg.get("db_sha256", ""),
            label="evaluation database",
        )
    except (KeyError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    split_cfg = config.get("splits", {})
    model_cfg = config.get("model", {})
    model_family = str(model_cfg.get("family", "logistic"))
    if "tune" in model_cfg:
        raise SystemExit(
            "model.tune is deprecated; declare a fixed model.params point or "
            "an explicit model.search_grid."
        )
    if "inner_splits" in split_cfg:
        raise SystemExit(
            "splits.inner_splits is deprecated; explicit search grids use the "
            "common five-fold group-aware implementation."
        )
    if model_family == "multitask_mlp":
        if model_cfg.get("search_grid") is not None:
            raise SystemExit(
                "multitask_mlp currently requires a pinned model.params point; "
                "a task-level inner-CV objective must be declared before tuning"
            )
        if not model_cfg.get("params"):
            raise SystemExit(
                "multitask_mlp requires explicit model.params so the shared "
                "architecture and optimizer are part of the config hash"
            )
    group_support_requested = (
        split_cfg.get("min_positive_groups") is not None
        or split_cfg.get("min_negative_groups") is not None
    )

    grouping = split_cfg.get("grouping", "cluster")
    needs_og = grouping in ("orthogroup", "cluster+orthogroup")
    og_db = data_cfg.get("og_db")
    if needs_og and not og_db:
        raise SystemExit(
            f"splits.grouping={grouping!r} needs data.og_db -- the OG-annotated "
            "database snapshot (e.g. data/database/BAHDv8.pfam.og.json). Orthogroups "
            "are read from the snapshot FuncPred-OG serves, not recomputed."
        )

    dataset = load_dataset(
        data_cfg["db"],
        data_cfg["fasta"],
        min_positives=data_cfg.get("min_positives", 5),
        # Group-support configs use one biologically relevant eligibility gate
        # after their groups exist. Applying an enzyme-count floor first would
        # silently remove rare nodes before that declared rule can assess them.
        apply_floor=not group_support_requested,
        holdout=data_cfg.get("holdout", "include"),
        orthogroup_map=load_orthogroup_map(og_db) if needs_og else None,
    )
    features = _build_features(config, dataset.enzyme_ids)

    print(
        f"holdout={dataset.holdout_mode}: {dataset.n} training enzymes, "
        f"{dataset.n_holdout} held out"
    )
    print(
        "evaluation="
        f"{evaluation_contract['regime']} role={evaluation_contract['role']} "
        f"selection_eligible={evaluation_contract['selection_eligible']}"
    )
    if dataset.holdout_mode == "include":
        # The primary mode. Homology control comes from the folds, not from the
        # temporal partition: every enzyme is predicted by a model that never saw
        # its group. Withholding the post-cutoff enzymes from training serves a
        # separate, supplemental temporal question.
        print(
            "[NOTE] holdout=include -- the post-cutoff enzymes train like any other\n"
            "       and are evaluated out-of-fold like any other. The temporal\n"
            "       question is answered by the supplemental run (holdout=exclude),\n"
            "       not by this one."
        )
        if needs_og:
            print(
                "       A head-to-head against FuncPred-OG must exclude the same\n"
                "       orthogroup per query (--per-query-holdout), not FP_OG's\n"
                "       default test-set filter, or the two arms see different data."
            )
        else:
            print(
                "[WARNING] FuncPred-OG drops the post-cutoff enzymes from its evidence\n"
                "          pool by default. Any head-to-head against this run must put\n"
                "          both arms on the same exclusion or it is biased toward the\n"
                "          AI arm."
            )
    else:
        print(
            "[NOTE] holdout=exclude -- final supplementary temporal train-test.\n"
            "       The specification was selected under LOUGO@70, then locked;\n"
            "       this post-cutoff block cannot select or retune it."
        )
    if dataset.holdout_ambiguous_ids:
        print(
            f"[NOTE] {len(dataset.holdout_ambiguous_ids)} enzyme(s) have evidence on "
            f"both sides of the cutoff and train: "
            f"{', '.join(dataset.holdout_ambiguous_ids)}"
        )

    cluster_of = None
    if grouping in ("cluster", "cluster+orthogroup"):
        clustering = cluster_connected_components(
            dataset.sequences,
            float(split_cfg.get("min_seq_id", 0.7)),
            max_component_fraction=split_cfg.get("max_component_fraction", 0.5),
        )
        cluster_of = clustering.cluster_of
    groups = build_groups(
        grouping,
        dataset.enzyme_ids,
        cluster_of=cluster_of,
        orthogroups=dataset.orthogroups,
    )
    folds = make_folds(
        split_cfg.get("scheme", "leave_one_group_out"),
        groups,
        n_splits=split_cfg.get("n_splits", 5),
    )

    # A row-count floor cannot establish estimability under grouped CV. Ten
    # positives in one group still disappear from the training data when that
    # group is held out. Primary configs therefore freeze their node set here,
    # before any estimator is fitted, using independent group support.
    min_positive_groups = split_cfg.get("min_positive_groups")
    min_negative_groups = split_cfg.get("min_negative_groups")
    spaces: Dict[str, LabelSpace] = {}
    holdout_spaces: Dict[str, LabelSpace] = {}
    eligibility: Dict[str, Any] = {}
    for task in TASKS:
        original = dataset.task(task)
        if min_positive_groups is None and min_negative_groups is None:
            spaces[task] = original
            continue
        supported, report = apply_group_support_floor(
            original,
            groups,
            min_positive_groups=int(
                2 if min_positive_groups is None else min_positive_groups
            ),
            min_negative_groups=int(
                2 if min_negative_groups is None else min_negative_groups
            ),
        )
        if supported.n_nodes == 0:
            raise SystemExit(
                f"The group-support rule removed every {task} node; inspect the "
                "eligibility thresholds and grouping."
            )
        spaces[task] = supported
        eligibility[task] = report
        if dataset.n_holdout:
            holdout_spaces[task] = select_nodes(
                dataset.holdout_task(task), supported.node_names
            )

    sizes = np.unique(groups, return_counts=True)[1]
    print(
        f"grouping={grouping}: {folds.n_groups} groups over {dataset.n} enzymes, "
        f"largest {int(sizes.max())} ({sizes.max() / dataset.n:.1%}), "
        f"{int((sizes == 1).sum())} singleton(s), {len(folds)} fold(s)"
    )
    if needs_og:
        unassigned = sum(1 for og in (dataset.orthogroups or []) if og == "NA")
        if unassigned:
            print(
                f"[WARNING] {unassigned} enzyme(s) have no orthogroup and became "
                "singleton groups. They are held out alone, so their fold does not "
                "test the OG-unseen scenario."
            )

    manifest = Manifest(
        config=config,
        extra={
            "evaluation_contract": evaluation_contract,
            "dataset": dataset.provenance(),
            "features": features.provenance,
            "folds": folds.summary(),
            "label_eligibility": {
                task: report.summary() for task, report in eligibility.items()
            },
            "similarity": similarity_provenance(),
            "env": env_describe(),
        },
    )
    outdir = manifest.results_dir(args.results_dir)
    manifest.write(args.results_dir)
    folds.to_json(outdir / "folds.json")
    # folds.json carries groups positionally. FuncPred-OG needs them keyed on
    # enzyme id to reproduce this exact partition under --per-query-holdout group, and
    # a head-to-head is only a head-to-head if both arms hold out the same set.
    with open(outdir / "groups.tsv", "w") as handle:
        handle.write("enzyme_id\tgroup\n")
        for enzyme_id, group in zip(dataset.enzyme_ids, groups):
            handle.write(f"{enzyme_id}\t{group}\n")
    for task, report in eligibility.items():
        write_rows_tsv(report.to_rows(), outdir / f"label_eligibility_{task}.tsv")
        summary_report = report.summary()
        print(
            f"{task} group-support eligibility: {summary_report['n_kept']} kept, "
            f"{summary_report['n_dropped']} not estimable"
        )

    orphan_mask = None
    if dataset.orthogroups:
        orphan_mask = og_orphan_mask(dataset.enzyme_ids, dataset.orthogroups)
        print(
            f"og_orphan subset: {int(orphan_mask.sum())} enzyme(s) are the only "
            f"characterized member of their orthogroup "
            f"({orphan_mask.sum() / dataset.n:.1%})"
        )

    # The seed is part of the scientific configuration (and therefore the
    # result hash), not merely a scheduler option.  This matters for MLP/RF:
    # without passing it here, a nominal multi-seed sweep silently repeats seed
    # zero and understates initialization variance.
    # Scheduling, not science: --n_jobs wins over the config's local-host
    # default, and neither is part of the config hash.
    fit_jobs = (
        int(args.n_jobs)
        if getattr(args, "n_jobs", None)
        else int(model_cfg.get("n_jobs", min(40, os.cpu_count() or 1)))
    )
    fit_unit = (
        "task-fold models"
        if model_family == "multitask_mlp"
        else "(node, fold) pairs"
    )
    print(f"fitting workers: {fit_jobs} over {fit_unit}")

    random_state = int(model_cfg.get("random_state", 0))
    spec = build_model(
        model_family, random_state=random_state
    )
    _apply_declared_search_grid(spec, model_cfg)
    searching = model_cfg.get("search_grid") is not None
    if searching:
        print(f"declared search grid: {spec.param_grid}")
    if spec.stochastic:
        print(f"stochastic model seed: {random_state}")

    # A config is either a complete fixed operating point (`params`) or an
    # explicit nested search (`search_grid`). The old model.tune switch is
    # deprecated: it duplicated those structural declarations and made the
    # dangerous implicit default a search.
    # The operating point used where the inner CV cannot be formed at all. It is
    # declared in the hashed config rather than defaulted in code, because it is
    # part of the tuning procedure being estimated: 30 of the 3224 acceptor
    # (node, fold) cells hold a single positive in training, where no split puts
    # that positive in every inner training fold. Requiring it for tuned configs
    # turns "this run cannot complete" into a decision made in advance and on
    # the record.
    fallback_params = model_cfg.get("fallback_params") or None
    if fallback_params is not None and not searching:
        raise SystemExit(
            "model.fallback_params only applies to a nested search; it is "
            "meaningless without model.search_grid."
        )
    if searching and fallback_params is None:
        raise SystemExit(
            "A search config must declare model.fallback_params: the operating "
            "point to use where an outer training block holds too few positives "
            "to form any inner CV. Without it a single such cell voids the whole "
            "run under require_complete_predictions."
        )
    if fallback_params:
        print(f"declared inner-CV fallback point: {fallback_params}")

    pinned = model_cfg.get("params") or {}
    if pinned:
        spec.pipeline.set_params(**pinned)
        spec.param_grid = []
        assert_no_class_weight(spec)
        print(f"pinned operating point: {pinned}")

    summary: Dict[str, Any] = {}

    for task in TASKS:
        space = spaces[task]
        evaluator = (
            evaluate_multitask
            if model_family == "multitask_mlp"
            else evaluate
        )
        result = evaluator(
            spec,
            features.X,
            space,
            folds,
            task=task,
            inner_splits=5,
            # Without this the nested leave-one-cluster-out run is serial, which
            # measured 85 h. Across (node, fold) pairs it is ~2 h.
            n_jobs=fit_jobs,
            tune=searching,
            require_complete_predictions=bool(
                split_cfg.get("require_complete_predictions", False)
            ),
            fallback_params=fallback_params,
        )

        payload = result.to_dict()
        payload["evaluation_contract"] = evaluation_contract
        payload["result_scope"] = (
            "training-partition diagnostic; the held-out temporal block is the "
            "only final supplementary estimate"
            if evaluation_contract["regime"] == "temporal_holdout"
            else evaluation_contract["result_scope"]
        )
        payload["raw_score_diagnostic"] = {
            "stage": "direct out-of-fold node scores before calibration",
            "interpretation": (
                "Pooled over the full label space, so it crosses resolutions "
                "and is a diagnostic only. The charter endpoints below are "
                "computed per resolution from this same direct score field."
            ),
        }
        payload["skip_report"] = skip_report(result)
        if task in eligibility:
            payload["label_eligibility"] = {
                **eligibility[task].summary(),
                "nodes": eligibility[task].to_rows(),
                "timing": "declared before model fitting",
                "interpretation": (
                    "Dropped nodes are not estimable under the declared grouped "
                    "evaluation; they are not failed or partially scored fits."
                ),
            }

        reporting_cfg = config.get("reporting", {})
        if "primary_level" in reporting_cfg:
            raise SystemExit(
                "reporting.primary_level is superseded by the frozen evaluation "
                "charter. Use co_primary_levels: [class, superclass] and "
                "secondary_levels: [pathway]; no single acceptor resolution may "
                "be selected as the headline."
            )
        co_primary_levels = tuple(
            reporting_cfg.get("co_primary_levels", ["class", "superclass"])
        )
        secondary_levels = tuple(
            reporting_cfg.get("secondary_levels", ["pathway"])
        )
        if task == "acceptor":
            if set(co_primary_levels) != {"class", "superclass"}:
                raise SystemExit(
                    "The charter fixes class and superclass as co-primary "
                    "acceptor endpoints."
                )
            if "pathway" not in secondary_levels:
                raise SystemExit(
                    "The charter requires pathway as a full secondary endpoint."
                )

        # Out-of-fold scores are written unconditionally, before calibration is
        # attempted. They used to be saved inside the `complete.any()` branch
        # below, which meant a run whose label space contains even one node that
        # every fold skipped produced *no* recoverable predictions -- the LOOGO
        # acceptor run (580e73c8dd95) spent 22 h and left only summary metrics,
        # so re-aggregating it over the viable node subset required a refit.
        # Raw scores are the expensive artifact; calibration is a cheap function
        # of them and its failure must not take them down.
        complete = ~np.isnan(result.Y_score).any(axis=1)
        np.savez_compressed(
            outdir / f"predictions_{task}.npz",
            enzyme_ids=np.asarray(dataset.enzyme_ids, dtype=object),
            node_names=np.asarray(result.node_names, dtype=object),
            y_true=result.Y_true,
            y_score=result.Y_score,
            complete_mask=complete,
        )

        # Charter reporting order is fixed: direct OOF scores -> cross-fitted
        # per-node Platt maps -> independent decision metrics. Hierarchy score
        # ordering is measured as a diagnostic, not enforced by score editing.
        # Partial columns remain in the raw artifact as diagnostics but never
        # enter a reported endpoint.
        reportable = ~np.isnan(result.Y_score).any(axis=0)
        report_columns = np.flatnonzero(reportable).tolist()
        if report_columns:
            report_names = [result.node_names[j] for j in report_columns]
            report_levels = [space.levels[j] for j in report_columns]
            report_name_set = set(report_names)
            report_descendants = {
                name: {
                    child
                    for child in space.descendants.get(name, set())
                    if child in report_name_set
                }
                for name in report_names
            }
            report_ancestors = {
                name: {
                    ancestor
                    for ancestor, descendants in report_descendants.items()
                    if name in descendants
                }
                for name in report_names
            }
            report_truth = result.Y_true[:, report_columns]
            report_raw = result.Y_score[:, report_columns]
            prevalence_probability = calib.cross_fitted_prevalence(
                report_truth, folds.as_cv()
            )
            legacy_cal = calib.calibrate_cross_fitted(
                report_truth, report_raw, report_names, folds.as_cv()
            )
            if model_family == "logistic":
                # LogisticRegression.predict_proba is exactly the sigmoid of
                # its decision function. Historical artifacts retained only
                # that bounded value, so invert it at floating-point endpoints
                # and calibrate the conventional score scale.
                report_calibration_score = calib.probability_to_logit(report_raw)
                cal = calib.calibrate_cross_fitted_smoothed(
                    report_truth,
                    report_calibration_score,
                    report_names,
                    folds.as_cv(),
                )
                selected_calibration_method = (
                    "platt_smoothed_targets_unpenalized_decision_function"
                )
            else:
                # The correction is frozen for the selected LR deployment.
                # Other estimator families retain their historical behavior
                # until their native response score is persisted and audited.
                report_calibration_score = report_raw
                cal = legacy_cal
                selected_calibration_method = "legacy_probability_l2_sigmoid"

            comparison_probabilities = {
                "selected": cal.Y_calibrated,
                "legacy_probability_l2": legacy_cal.Y_calibrated,
                "cross_fitted_prevalence": prevalence_probability,
            }
            comparison_by_endpoint: Dict[str, Any] = {}
            comparison_levels = (
                ("donor",)
                if task == "donor"
                else ("class", "superclass", "pathway")
            )
            for comparison_level in comparison_levels:
                columns = [
                    index
                    for index, level in enumerate(report_levels)
                    if level == comparison_level
                ]
                if columns:
                    comparison_by_endpoint[comparison_level] = (
                        calib.compare_calibration_methods(
                            report_truth[:, columns],
                            {
                                name: values[:, columns]
                                for name, values in comparison_probabilities.items()
                            },
                        )
                    )
            payload["calibration_method_comparison"] = {
                "selected_method": selected_calibration_method,
                "selection_scope": (
                    "global across all nodes; no per-label method selection"
                ),
                "legacy_status": (
                    "archived comparison arm; historical artifacts are immutable"
                ),
                "all_nodes": calib.compare_calibration_methods(
                    report_truth, comparison_probabilities
                ),
                "by_endpoint": comparison_by_endpoint,
            }
            calibrated_ece = calib.expected_calibration_error(
                report_truth, cal.Y_calibrated
            )
            violations = calib.rollup_violation_rate(
                cal.Y_calibrated, report_names, report_descendants
            )
            payload["calibration"] = {
                **cal.diagnostics,
                "uncalibrated_nodes": cal.uncalibrated_nodes(),
                "cross_fitted_ece": calibrated_ece["ece"],
                "hierarchy_score_violations": violations,
                "reliability_by_prevalence": calib.reliability_by_prevalence(
                    report_truth, cal.Y_calibrated, report_names
                ),
                "brier": calib.brier_scores(
                    report_truth, cal.Y_calibrated, report_names
                ),
                "threshold_sweep": calib.threshold_sweep(
                    report_truth, cal.Y_calibrated
                ),
                "hierarchy_interpretation": (
                    "Pre-threshold score-order violations are an observed "
                    "coherence diagnostic. Scores are not modified to enforce "
                    "the hierarchy."
                ),
                "caveat": (
                    "Negatives are incomplete (untested is not inactive), so a "
                    "calibrated value is P(reported active), deflated in a "
                    "class-dependent way -- not P(active)."
                ),
            }

            # The fold-invariant map that can actually be applied to a new
            # candidate. Persisted here so the deployment bundle never has to
            # reconstruct it, and so the rank-preservation check is on the
            # record next to the numbers it qualifies.
            deployment = calib.deployment_calibration(
                report_truth,
                report_calibration_score,
                report_names,
                cal.calibrators,
                score_input=(
                    "decision_function"
                    if model_family == "logistic"
                    else "raw_probability"
                ),
                uncalibrated_probability=report_raw,
            )
            y_deployment = np.full_like(result.Y_score, np.nan, dtype=float)
            y_deployment[:, report_columns] = deployment.pop("Y_deployment")
            payload["deployment_calibration"] = deployment
            legacy_deployment = calib.deployment_calibration(
                report_truth,
                report_raw,
                report_names,
                legacy_cal.calibrators,
                score_input="raw_probability",
                uncalibrated_probability=report_raw,
            )
            y_deployment_legacy = np.full_like(
                result.Y_score, np.nan, dtype=float
            )
            y_deployment_legacy[:, report_columns] = legacy_deployment.pop(
                "Y_deployment"
            )
            payload["legacy_deployment_calibration"] = legacy_deployment
            if not deployment["rank_preserving"]:
                print(
                    f"WARNING: {len(deployment['decreasing_nodes'])} node(s) fit "
                    "a decreasing deployment calibrator; their raw scores are "
                    "anti-correlated with truth on the full OOF set: "
                    f"{deployment['decreasing_nodes'][:5]}"
                )
            y_cross_fitted = np.full_like(result.Y_score, np.nan, dtype=float)
            y_cross_fitted_legacy = np.full_like(
                result.Y_score, np.nan, dtype=float
            )
            y_prevalence = np.full_like(result.Y_score, np.nan, dtype=float)
            y_calibration_score = np.full_like(
                result.Y_score, np.nan, dtype=float
            )
            y_report = np.full_like(result.Y_score, np.nan, dtype=float)
            y_cross_fitted[:, report_columns] = cal.Y_calibrated
            y_cross_fitted_legacy[:, report_columns] = legacy_cal.Y_calibrated
            y_prevalence[:, report_columns] = prevalence_probability
            y_calibration_score[:, report_columns] = report_calibration_score
            # ``y_report`` remains as a compatibility alias for readers of
            # prior artifacts.  It is now identical to the independent
            # cross-fitted calibrated score, not a hierarchy-modified score.
            y_report[:, report_columns] = cal.Y_calibrated

            # Build each resolution independently. There is intentionally no
            # all-level AUPR: ancestor and descendant nodes are not one estimand.
            endpoint_levels = (
                [*co_primary_levels, *secondary_levels]
                if task == "acceptor"
                else ["donor"]
            )
            endpoints: Dict[str, Any] = {}
            support_bins = (
                ("2_to_4", 2, 4),
                ("5_to_9", 5, 9),
                ("10_plus", 10, None),
            )
            for level in endpoint_levels:
                local_columns = (
                    [j for j, value in enumerate(report_levels) if value == level]
                    if task == "acceptor"
                    else list(range(len(report_names)))
                )
                if not local_columns:
                    continue
                original_columns = [report_columns[j] for j in local_columns]
                # Charter amendment 2026-08-08: every rank-based and
                # threshold-free endpoint metric is computed from the direct
                # out-of-fold scores. Fold-local Platt intercepts are fitted
                # inside each of the 52 outer training partitions, so calibrated
                # values from different held-out folds are not on one scale and
                # pooling them can invert discrimination that the raw scores
                # have. The calibrated branch is kept below for the quantities
                # it is authoritative for.
                endpoint = {
                    "status": (
                        "co_primary"
                        if level in co_primary_levels and task == "acceptor"
                        else "secondary"
                        if task == "acceptor"
                        else "separate_task"
                    ),
                    "node_names": [report_names[j] for j in local_columns],
                    **aggregate_over_columns(
                        result.Y_true,
                        result.Y_score,
                        result.node_names,
                        original_columns,
                        threshold_metrics=False,
                    ),
                    "per_node": {
                        report_names[j]: node_metrics(
                            report_truth[:, j],
                            report_raw[:, j],
                            threshold_metrics=False,
                        )
                        for j in local_columns
                    },
                    "ranking": score_matrix_metric_suite(
                        report_truth,
                        report_raw,
                        local_columns,
                        k_values=reporting_cfg.get("k_values", [1, 3]),
                    ),
                }
                positives = report_truth.sum(axis=0).astype(int)
                endpoint["support_strata"] = {}
                for name, lower, upper in support_bins:
                    stratum = [
                        j
                        for j in local_columns
                        if positives[j] >= lower
                        and (upper is None or positives[j] <= upper)
                    ]
                    endpoint["support_strata"][name] = {
                        "min_positives": lower,
                        "max_positives": upper,
                        "node_names": [report_names[j] for j in stratum],
                        **aggregate_over_columns(
                            report_truth,
                            report_raw,
                            report_names,
                            stratum,
                            threshold_metrics=False,
                        ),
                    }

                # Threshold-dependent and calibration-dependent quantities use
                # independent per-node calibrated scores.  Hierarchy closure is
                # observed, never engineered by changing a parent score.
                endpoint["calibrated_decision"] = {
                    "score_field": "y_calibrated_cross_fitted",
                    "authoritative_for": (
                        "declared-threshold MCC, coverage and selective "
                        "performance; see payload.calibration for Brier, ECE "
                        "and reliability"
                    ),
                    "per_node": {
                        report_names[j]: {
                            key: value
                            for key, value in node_metrics(
                                report_truth[:, j], cal.Y_calibrated[:, j]
                            ).items()
                            if key.startswith("mcc")
                        }
                        for j in local_columns
                    },
                    **score_matrix_metric_suite(
                        report_truth,
                        cal.Y_calibrated,
                        local_columns,
                        k_values=reporting_cfg.get("k_values", [1, 3]),
                        include_resolution_metrics=False,
                    ),
                }

                n_group_boot = int(
                    reporting_cfg.get("group_bootstrap_replicates", 2000)
                )
                if n_group_boot > 0:
                    bootstrap = group_bootstrap_metrics(
                        report_truth,
                        report_raw,
                        groups,
                        local_columns,
                        node_names=report_names,
                        k_values=reporting_cfg.get("k_values", [1, 3]),
                        n_boot=n_group_boot,
                        alpha=float(reporting_cfg.get("bootstrap_alpha", 0.05)),
                        random_state=int(reporting_cfg.get("bootstrap_seed", 0)),
                        n_jobs=args.bootstrap_jobs,
                    )
                    bootstrap["node_retention"] = {
                        report_names[int(j)]: value
                        for j, value in bootstrap.get("macro_degeneracy", {})
                        .get("node_retention", {})
                        .items()
                    }
                    endpoint["group_bootstrap"] = bootstrap
                endpoints[level] = endpoint

            hierarchy = score_matrix_metric_suite(
                report_truth,
                cal.Y_calibrated,
                list(range(len(report_names))),
                node_names=report_names,
                hierarchy_ancestors=report_ancestors,
                include_resolution_metrics=False,
                include_hierarchical=(task == "acceptor"),
            )
            hierarchy_bootstrap = None
            n_group_boot = int(reporting_cfg.get("group_bootstrap_replicates", 2000))
            if task == "acceptor" and n_group_boot > 0:
                hierarchy_bootstrap = group_bootstrap_metrics(
                    report_truth,
                    cal.Y_calibrated,
                    groups,
                    list(range(len(report_names))),
                    node_names=report_names,
                    hierarchy_ancestors=report_ancestors,
                    include_resolution_metrics=False,
                    include_hierarchical=True,
                    n_boot=n_group_boot,
                    alpha=float(reporting_cfg.get("bootstrap_alpha", 0.05)),
                    random_state=int(reporting_cfg.get("bootstrap_seed", 0)),
                    n_jobs=args.bootstrap_jobs,
                )
            payload["charter_report"] = {
                "score_field": "y_score",
                    "calibrated_score_field": "y_calibrated_cross_fitted",
                "score_field_rule": (
                    "code/ml/methods.md score-field rule: per-node AP, "
                    "macro/micro/weighted AUPR, AUROC and ranking at k are "
                    "computed from direct out-of-fold scores. Brier, ECE and "
                    "reliability, threshold/coverage/selective-performance "
                    "curves and declared-threshold MCC use independent "
                    "cross-fitted calibrated scores. Hierarchical PRF expands "
                    "thresholded prediction sets to their unambiguous ancestors "
                    "for the metric only; it never modifies a score or call."
                ),
                "processing_order": (
                    "direct OOF scores -> rank endpoints; direct OOF scores -> "
                    "cross-fitted per-node Platt -> independent calibrated "
                    "decision endpoints; thresholded calls -> metric-only "
                    "unambiguous-ancestor expansion -> hierarchical PRF"
                ),
                "co_primary_levels": (
                    list(co_primary_levels) if task == "acceptor" else []
                ),
                "secondary_levels": (
                    list(secondary_levels) if task == "acceptor" else []
                ),
                "endpoints": endpoints,
                "hierarchical": {
                    "metric": "Kiritchenko-style hierarchical precision/recall/F1",
                    "threshold": 0.5,
                    "aggregation": "micro over enzyme-node set membership",
                    "prediction_set_policy": (
                        "threshold independent node calls, then add unambiguous "
                        "ancestors for this metric only"
                    ),
                    "root_handling": "no synthetic root node added",
                    "ambiguous_edge_policy": (
                        "no propagation across conditional multi-parent edges"
                    ),
                    "ontology": {
                        "path": "data/reference/npclassifier_schema.json",
                        "sha256": sha256_file(
                            REPO_ROOT / "data/reference/npclassifier_schema.json"
                        ),
                    },
                    **hierarchy,
                    **(
                        {"group_bootstrap": hierarchy_bootstrap}
                        if hierarchy_bootstrap is not None
                        else {}
                    ),
                },
                "excluded_partial_nodes": [
                    result.node_names[j] for j in np.flatnonzero(~reportable)
                ],
            }

            # Named subsets are final-score, resolution-specific diagnostics.
            if orphan_mask is not None and orphan_mask.any():
                payload["charter_report"]["subsets"] = {}
                for subset_name, mask, description in (
                    (
                        "og_orphan",
                        orphan_mask,
                        "Only characterized member of the reference-anchored OG.",
                    ),
                    (
                        "og_supported",
                        ~orphan_mask,
                        "At least one other characterized member in the OG.",
                    ),
                ):
                    subset: Dict[str, Any] = {
                        "description": description,
                        "n_enzymes": int(mask.sum()),
                        "endpoints": {},
                    }
                    rows = np.flatnonzero(mask)
                    for level, endpoint in endpoints.items():
                        local_columns = [
                            report_names.index(name) for name in endpoint["node_names"]
                        ]
                        subset["endpoints"][level] = score_matrix_metric_suite(
                            report_truth,
                            report_raw,
                            local_columns,
                            rows=rows,
                            k_values=reporting_cfg.get("k_values", [1, 3]),
                        )
                    payload["charter_report"]["subsets"][subset_name] = subset

            # Rewrite the raw artifact as a superset. ``y_report`` is full-width
            # and uses NaN only for explicitly excluded partial nodes, so every
            # downstream comparison can keep the original row/node alignment.
            np.savez_compressed(
                outdir / f"predictions_{task}.npz",
                enzyme_ids=np.asarray(dataset.enzyme_ids, dtype=object),
                node_names=np.asarray(result.node_names, dtype=object),
                y_true=result.Y_true,
                y_score=result.Y_score,
                y_calibration_score=y_calibration_score,
                y_calibrated_cross_fitted=y_cross_fitted,
                y_calibrated_cross_fitted_legacy_probability_l2=(
                    y_cross_fitted_legacy
                ),
                y_cross_fitted_prevalence=y_prevalence,
                y_report=y_report,
                y_deployment=y_deployment,
                y_deployment_legacy_probability_l2=y_deployment_legacy,
                complete_mask=complete,
                reportable_node_mask=reportable,
            )
            write_json(
                {
                    "task": task,
                    "node_names": report_names,
                    "calibrators": {
                        name: {
                            "coef": cal.calibrators[name].coef,
                            "intercept": cal.calibrators[name].intercept,
                            "fitted": cal.calibrators[name].fitted,
                            "n_positives": cal.calibrators[name].n_positives,
                            "n_negatives": getattr(
                                cal.calibrators[name], "n_negatives", None
                            ),
                            "target_positive": getattr(
                                cal.calibrators[name], "target_positive", None
                            ),
                            "target_negative": getattr(
                                cal.calibrators[name], "target_negative", None
                            ),
                            "optimizer_iterations": getattr(
                                cal.calibrators[name], "optimizer_iterations", None
                            ),
                            "optimizer_warning": getattr(
                                cal.calibrators[name], "optimizer_warning", ""
                            ),
                            "reason": cal.calibrators[name].reason,
                        }
                        for name in report_names
                    },
                    "score_input": (
                        "decision_function"
                        if model_family == "logistic"
                        else "raw_probability"
                    ),
                    "target_encoding": (
                        "t+=(N+ + 1)/(N+ + 2); t-=1/(N- + 2)"
                        if model_family == "logistic"
                        else "hard binary 0/1 (legacy)"
                    ),
                    "penalty": (
                        "none (sklearn LogisticRegression C=infinity)"
                        if model_family == "logistic"
                        else "L2 C=1 (legacy sklearn default)"
                    ),
                    "transform": "p = 1 / (1 + exp(-(coef * score + intercept)))",
                    "passthrough_rule": (
                        "fitted=false uses smoothed training prevalence"
                        if model_family == "logistic"
                        else "fitted=false means the raw score is returned unchanged"
                    ),
                    "cross_fitted_fit_diagnostics": cal.diagnostics,
                    **{
                        key: value
                        for key, value in deployment.items()
                        if key != "per_node"
                    },
                },
                outdir / f"calibrators_{task}.json",
            )
            write_json(
                {
                    "task": task,
                    "status": "archived_legacy_comparison_only",
                    "node_names": report_names,
                    "score_input": "raw_probability",
                    "target_encoding": "hard binary 0/1",
                    "penalty": "L2 C=1 (sklearn historical default)",
                    "calibrators": {
                        name: {
                            "coef": legacy_cal.calibrators[name].coef,
                            "intercept": legacy_cal.calibrators[name].intercept,
                            "fitted": legacy_cal.calibrators[name].fitted,
                            "n_positives": legacy_cal.calibrators[name].n_positives,
                            "reason": legacy_cal.calibrators[name].reason,
                        }
                        for name in report_names
                    },
                    "transform": (
                        "p = 1 / (1 + exp(-(coef * raw_probability + intercept)))"
                    ),
                    **{
                        key: value
                        for key, value in legacy_deployment.items()
                        if key != "per_node"
                    },
                },
                outdir / f"calibrators_{task}_legacy_probability_l2.json",
            )

        write_json(payload, outdir / f"metrics_{task}.json")
        summary[task] = {
            "n_nodes_evaluated": len(result.node_names),
            "skipped_fits": len(result.skipped),
            "endpoints": {
                level: {
                    "status": endpoint["status"],
                    "n_nodes": endpoint.get("n_nodes"),
                    "macro_aupr": endpoint.get("macro_aupr"),
                    "macro_aupr_baseline": endpoint.get("macro_aupr_baseline"),
                    "micro_aupr": endpoint.get("micro_aupr"),
                    "micro_aupr_baseline": endpoint.get("micro_aupr_baseline"),
                }
                for level, endpoint in payload.get("charter_report", {})
                .get("endpoints", {})
                .items()
            },
        }
        if task in eligibility:
            summary[task]["label_eligibility"] = eligibility[task].summary()
        summary[task]["evaluation_contract"] = evaluation_contract
        if evaluation_contract["regime"] == "temporal_holdout":
            summary[task]["training_oof_status"] = "diagnostic_only"
        if payload.get("charter_report", {}).get("subsets"):
            summary[task]["subsets"] = payload["charter_report"]["subsets"]

        print(f"== {task}")
        print(json.dumps(summary[task], indent=1))

        # Single-shot held-out scoring. Runs after the CV block and never feeds
        # back into it: the models are refit on the training partition only, and
        # evaluate_holdout has no tuning path by construction.
        if dataset.n_holdout and report_columns:
            X_holdout = _holdout_features(config, dataset.holdout_ids)
            holdout_space = (
                holdout_spaces[task]
                if task in holdout_spaces
                else dataset.holdout_task(task)
            )
            if model_family == "multitask_mlp":
                fitted = fit_final_multitask_model(spec, features.X, space)
                holdout_result = evaluate_multitask_holdout(
                    fitted, X_holdout, holdout_space, task=task
                )
            else:
                fitted = fit_final_models(
                    spec,
                    features.X,
                    space,
                    folds,
                    inner_splits=5,
                    n_jobs=fit_jobs,
                )
                holdout_result = evaluate_holdout(
                    fitted, X_holdout, holdout_space, task=task
                )
            holdout_payload = holdout_result.to_dict()
            holdout_payload["evaluation_contract"] = evaluation_contract
            holdout_payload["result_scope"] = "final_supplementary_temporal_test"
            holdout_payload["holdout_ids"] = list(dataset.holdout_ids)
            holdout_truth = holdout_result.Y_true[:, report_columns]
            holdout_raw = holdout_result.Y_score[:, report_columns]
            holdout_calibrated = np.full_like(holdout_raw, np.nan, dtype=float)
            for j, name in enumerate(report_names):
                finite = np.isfinite(holdout_raw[:, j])
                holdout_calibrated[finite, j] = cal.calibrators[name].transform(
                    holdout_raw[finite, j]
                )
            if np.isnan(holdout_calibrated).any():
                holdout_payload["charter_report"] = {
                    "status": "not_reportable",
                    "reason": "one or more final training nodes had no holdout model",
                }
                holdout_endpoints: Dict[str, Any] = {}
            else:
                holdout_report_scores = holdout_calibrated
                holdout_endpoints = {}
                for level in endpoint_levels:
                    local_columns = (
                        [
                            j
                            for j, value in enumerate(report_levels)
                            if value == level
                        ]
                        if task == "acceptor"
                        else list(range(len(report_names)))
                    )
                    if not local_columns:
                        continue
                    # Same score-field rule as the grouped block above. The
                    # holdout calibrators are one full-training map per node
                    # rather than 52 fold-local ones. Positive-slope maps
                    # preserve within-node ranking; any decreasing map is
                    # already flagged in deployment_calibration. All maps still
                    # rescale nodes against each other, and micro/ranking@k read
                    # across nodes.
                    holdout_endpoints[level] = {
                        "status": endpoints[level]["status"],
                        "node_names": [report_names[j] for j in local_columns],
                        **aggregate_over_columns(
                            holdout_truth,
                            holdout_raw,
                            report_names,
                            local_columns,
                            threshold_metrics=False,
                        ),
                        "ranking": score_matrix_metric_suite(
                            holdout_truth,
                            holdout_raw,
                            local_columns,
                            k_values=reporting_cfg.get("k_values", [1, 3]),
                        ),
                        "calibrated_decision": {
                            "score_field": "holdout_calibrated_scores",
                            **score_matrix_metric_suite(
                                holdout_truth,
                                holdout_report_scores,
                                local_columns,
                                k_values=reporting_cfg.get("k_values", [1, 3]),
                                include_resolution_metrics=False,
                            ),
                        },
                    }
                holdout_hierarchy = score_matrix_metric_suite(
                    holdout_truth,
                    holdout_report_scores,
                    list(range(len(report_names))),
                    node_names=report_names,
                    hierarchy_ancestors=report_ancestors,
                    include_resolution_metrics=False,
                    include_hierarchical=(task == "acceptor"),
                )
                holdout_payload["charter_report"] = {
                    "score_stage": (
                        "independent holdout raw scores -> full-training OOF Platt "
                        "maps -> independent calibrated calls; metric-only "
                        "unambiguous-ancestor expansion for hierarchical PRF"
                    ),
                    "endpoints": holdout_endpoints,
                    "hierarchical": holdout_hierarchy,
                    "uncertainty_note": (
                        "supplemental locked temporal panel; primary group-bootstrap "
                        "intervals are reported on the grouped OOF evaluation"
                    ),
                }
            write_json(holdout_payload, outdir / f"holdout_{task}.json")
            summary[task]["holdout"] = {
                "n_enzymes": dataset.n_holdout,
                "nodes_without_a_model": len(holdout_result.skipped),
                "endpoints": {
                    level: {
                        "status": endpoint["status"],
                        "macro_aupr": endpoint.get("macro_aupr"),
                        "macro_aupr_baseline": endpoint.get("macro_aupr_baseline"),
                        "micro_aupr": endpoint.get("micro_aupr"),
                        "micro_aupr_baseline": endpoint.get(
                            "micro_aupr_baseline"
                        ),
                    }
                    for level, endpoint in holdout_endpoints.items()
                },
            }
            print(f"-- {task} holdout (n={dataset.n_holdout})")
            print(json.dumps(summary[task]["holdout"], indent=1))

    write_json(summary, outdir / "summary.json")
    print(f"\nresults: {outdir}")
    return {
        "min_seq_id": split_cfg.get("min_seq_id"),
        "grouping": grouping,
        "folds": folds.summary(),
        "results_dir": str(outdir),
        "summary": summary,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run one config, or one config per identity threshold.

    ``splits.min_seq_id`` may be a list. Each value is a separate, independently
    hashed run -- the threshold changes the partition, so the results are not
    comparable within a single manifest and must not share a directory. The list
    form exists so the identity-sensitivity curve (R2/R3 #2) is produced by the
    same code path as the single-threshold run rather than by a wrapper script
    that could drift from it.
    """
    config = load_config(args.config)
    split_cfg = config.get("splits", {})
    raw = split_cfg.get("min_seq_id", 0.7)
    thresholds = [float(v) for v in raw] if isinstance(raw, (list, tuple)) else [float(raw)]

    if len(thresholds) > 1 and split_cfg.get("grouping") != "cluster":
        # Under cluster+orthogroup the union is OG-dominated: on the v8 set the
        # partition moves 54 -> 49 groups across 0.95 -> 0.50 and the largest
        # component never changes. A curve on those folds is flat because the
        # folds barely respond, not because the model is threshold-robust.
        print(
            f"[WARNING] identity curve requested with grouping="
            f"{split_cfg.get('grouping')!r}. The threshold only partitions the "
            "cluster side, so an OG-containing grouping will produce a nearly "
            "flat curve. Use grouping='cluster' for the sensitivity axis."
        )

    rows: List[Dict[str, Any]] = []
    for i, threshold in enumerate(thresholds):
        if len(thresholds) > 1:
            print(f"\n{'=' * 70}\n[{i + 1}/{len(thresholds)}] min_seq_id={threshold:.2f}\n{'=' * 70}")
        run_cfg = copy.deepcopy(config)
        run_cfg.setdefault("splits", {})["min_seq_id"] = threshold
        rows.append(_evaluate_config(run_cfg, args))

    if len(thresholds) > 1:
        curve = [
            {
                "min_seq_id": row["min_seq_id"],
                "grouping": row["grouping"],
                "n_groups": row["folds"]["n_groups"],
                "n_folds": row["folds"]["n_folds"],
                "fold_hash": row["folds"]["fold_hash"],
                "results_dir": row["results_dir"],
                **{
                    f"{task}_{metric}": row["summary"].get(task, {}).get(metric)
                    for task in TASKS
                    for metric in (
                        "macro_aupr", "micro_aupr",
                        "macro_aupr_baseline", "micro_aupr_baseline",
                        "macro_mcc", "micro_mcc",
                    )
                },
            }
            for row in rows
        ]
        out_tsv = Path(args.results_dir) / "identity_curve.tsv"
        write_rows_tsv(curve, out_tsv)
        write_json({"curve": curve}, out_tsv.with_suffix(".json"))
        print(f"\nidentity curve: {out_tsv}")
        for row in curve:
            print(
                f"  min_seq_id={row['min_seq_id']:.2f}  groups={row['n_groups']:4d}  "
                f"donor macro={row['donor_macro_aupr']}  "
                f"acceptor macro={row['acceptor_macro_aupr']}"
            )
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Layer-depth profile: performance vs transformer layer, per task.

    This is a **reported artifact**, not a selection step (plan 2.11b). It is the
    most direct rebuttal available to the claim that the classifier "may be doing
    little more than similarity-based transfer": if performance tracked sequence
    similarity alone, layer depth would be largely irrelevant. A structured depth
    profile that peaks at intermediate layers is positive evidence that the model
    exploits learned representational features rather than nearest-neighbour
    structure.

    Comparing depths is a separate sensitivity analysis. `evaluate` requires one
    fixed representation per config and never selects a layer per node or fold.
    """
    dataset = load_dataset(args.db, args.fasta, min_positives=args.min_positives)
    cache = EmbeddingCache.load(args.cache)
    X = cache.matrix_for(dataset.enzyme_ids)
    if X.ndim != 3:
        raise SystemExit(
            f"{args.cache} has no layer axis (shape {X.shape}). The sweep needs an "
            "all-layer cache; build one with embed_esmc.py without --layer."
        )

    clustering = cluster_connected_components(
        dataset.sequences, args.min_seq_id, max_component_fraction=None
    )
    groups = build_groups("cluster", dataset.enzyme_ids, cluster_of=clustering.cluster_of)
    folds = make_folds(args.scheme, groups, n_splits=args.n_splits)
    print(
        f"cache={cache.plm} layers={X.shape[1]} d={X.shape[2]} | "
        f"{args.scheme} folds={len(folds)} groups={folds.n_groups} | n_jobs={args.n_jobs}",
        flush=True,
    )

    spec = build_model("logistic")
    spec.pipeline.set_params(
        layer__layer=-1,
        clf__penalty="l2",
        clf__solver="lbfgs",
        clf__C=0.1,
    )
    spec.param_grid = []
    out = Path(args.out)
    pred_dir = out.parent / f"{out.with_suffix('').name}_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    done_layers: set = set()

    # Resume support. A long sweep that dies at layer 79 must not discard 79
    # layers of work, and an overnight run has no one watching it.
    if args.resume and out.exists():
        import csv as _csv

        with open(out, "r", encoding="utf-8") as handle:
            rows = [dict(r) for r in _csv.DictReader(handle, delimiter="\t")]
        for row in rows:
            for key in ("layer", "n_nodes", "skipped_fits"):
                if row.get(key) not in (None, ""):
                    row[key] = int(row[key])
            for key in list(row):
                if key.startswith(("macro_", "micro_")) and row[key] not in (None, ""):
                    row[key] = float(row[key])
                elif key.startswith(("macro_", "micro_")):
                    row[key] = None
        by_layer: Dict[int, int] = {}
        for row in rows:
            by_layer[row["layer"]] = by_layer.get(row["layer"], 0) + 1
        # A layer counts as done only if its scores are on disk too. Resuming a
        # sweep written before the prediction files existed would otherwise keep
        # rows whose scores can never be re-aggregated, which is the exact hole
        # these files exist to close.
        done_layers = {
            layer
            for layer, n in by_layer.items()
            if n == len(TASKS)
            and all((pred_dir / f"layer{layer:03d}_{t}.npz").exists() for t in TASKS)
        }
        rows = [r for r in rows if r["layer"] in done_layers]
        print(
            f"resume: {len(done_layers)} layer(s) already complete "
            f"({len(by_layer) - len(done_layers)} to redo)",
            flush=True,
        )

    layers = list(range(0, X.shape[1], max(1, args.layer_stride)))
    if X.shape[1] - 1 not in layers:
        layers.append(X.shape[1] - 1)  # always include the final layer as reference
    for layer in layers:
        if layer in done_layers:
            continue
        start = time.perf_counter()
        for task in TASKS:
            space = dataset.task(task)
            result = evaluate(
                spec, X[:, layer, :], space, folds, task=task,
                tune=False, n_jobs=args.n_jobs,
            )
            row = {
                "plm": cache.plm,
                "layer": layer,
                "task": task,
                "macro_aupr": result.aggregates.get("macro_aupr"),
                "macro_aupr_baseline": result.aggregates.get("macro_aupr_baseline"),
                "micro_aupr": result.aggregates.get("micro_aupr"),
                "micro_aupr_baseline": result.aggregates.get("micro_aupr_baseline"),
                "macro_auroc": result.aggregates.get("macro_auroc"),
                # Threshold metrics at the declared 0.5 operating point, plus the
                # in-sample ceiling. `_max` is a diagnostic; the depth claim is
                # read off the threshold-free columns.
                "macro_mcc": result.aggregates.get("macro_mcc"),
                "micro_mcc": result.aggregates.get("micro_mcc"),
                "macro_mcc_max": result.aggregates.get("macro_mcc_max"),
                "micro_mcc_max": result.aggregates.get("micro_mcc_max"),
                "n_nodes": len(result.node_names),
                "skipped_fits": len(result.skipped),
            }
            # Per ontology level as well: signal may peak at different depths for
            # broad chemistry than for fine substrate class. Macro and micro
            # both, since the levels differ enormously in how evenly their
            # positives are spread across nodes.
            for level in ("pathway", "superclass", "class"):
                columns = [
                    j for j, name in enumerate(result.node_names)
                    if name.startswith(level + "::")
                ]
                level_metrics = aggregate_over_columns(
                    result.Y_true, result.Y_score, result.node_names, columns
                )
                for key in (
                    "macro_aupr", "macro_aupr_baseline",
                    "micro_aupr", "micro_aupr_baseline",
                    "macro_mcc", "micro_mcc",
                ):
                    row[f"{key}_{level}"] = level_metrics.get(key)
            rows.append(row)

            # The scores themselves, so that adding a metric later is a
            # re-aggregation and not another 60-minute sweep. This file is the
            # reason the sweep is cheap to revisit; it costs ~70 KB per cell.
            np.savez_compressed(
                pred_dir / f"layer{layer:03d}_{task}.npz",
                enzyme_ids=np.asarray(dataset.enzyme_ids, dtype=object),
                node_names=np.asarray(result.node_names, dtype=object),
                y_true=result.Y_true,
                y_score=result.Y_score,
                layer=layer,
            )
        # Written after every layer, not at the end: an interrupted overnight run
        # keeps everything it finished, and progress is visible on disk even when
        # stdout is buffered.
        write_rows_tsv(rows, out)
        print(
            f"  layer {layer:2d}/{X.shape[1] - 1}  "
            + "  ".join(
                f"{r['task']}={r['macro_aupr']:.4f}" for r in rows[-len(TASKS):]
                if r["macro_aupr"] is not None
            )
            + f"   ({time.perf_counter() - start:.0f}s)",
            flush=True,
        )

    write_rows_tsv(rows, out)
    write_json(
        {
            "cache": str(args.cache),
            "plm": cache.plm,
            "embedding_provenance": cache.provenance(),
            "folds": folds.summary(),
            "similarity": similarity_provenance(),
            "predictions_dir": str(pred_dir),
            "note": "reported depth profile; no per-node or per-fold layer selection",
            "rows": rows,
        },
        out.with_suffix(".json"),
    )
    # Both averages, since they answer different questions: macro weights every
    # label equally, micro pools over (enzyme, node) pairs and so follows the
    # common labels. The depth claim should hold under either.
    for task in TASKS:
        for metric in ("macro_aupr", "micro_aupr"):
            task_rows = [
                r for r in rows if r["task"] == task and r.get(metric) is not None
            ]
            if not task_rows:
                continue
            best = max(task_rows, key=lambda r: r[metric])
            final = [r for r in task_rows if r["layer"] == X.shape[1] - 1]
            label = metric.split("_")[0] + "-AUPR"
            print(
                f"\n{task}: best layer {best['layer']} {label} {best[metric]:.4f}"
                + (
                    f"  |  final layer {final[0]['layer']} {final[0][metric]:.4f}"
                    if final else ""
                )
            )
    print(f"\nwrote {out} and {out.with_suffix('.json')}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="cluster threshold scan (plan 2.1)")
    scan.add_argument("--db", required=True)
    scan.add_argument("--fasta", required=True)
    scan.add_argument("--thresholds", default="0.9,0.8,0.7,0.6,0.5")
    scan.add_argument("--out", default=None)
    scan.set_defaults(func=cmd_scan)

    labels = sub.add_parser("labels", help="report the label space at the floor")
    labels.add_argument("--db", required=True)
    labels.add_argument("--fasta", required=True)
    labels.add_argument("--min_positives", type=int, default=5)
    labels.add_argument("--out", default=None)
    labels.set_defaults(func=cmd_labels)

    ev = sub.add_parser("evaluate", help="run both tasks through the harness")
    ev.add_argument("--config", required=True)
    ev.add_argument("--results_dir", default=str(REPO_ROOT / "data" / "ml" / "results"))
    ev.add_argument(
        "--bootstrap-jobs",
        type=int,
        default=1,
        help="parallel workers for independent group-bootstrap draws",
    )
    ev.add_argument(
        "--n_jobs",
        type=int,
        default=None,
        help=(
            "override model.n_jobs, the (node, fold) fitting workers. The core "
            "count is a property of the machine, not of the estimand -- "
            "model.n_jobs is excluded from the config hash -- so the same config "
            "can fill a 40-core host or a 64-core scheduler allocation without "
            "writing to a different results directory."
        ),
    )
    ev.set_defaults(func=cmd_evaluate)

    sw = sub.add_parser("sweep", help="layer-depth profile (plan 2.11b, reported)")
    sw.add_argument("--db", required=True)
    sw.add_argument("--fasta", required=True)
    sw.add_argument("--cache", required=True, help="all-layer embedding cache")
    sw.add_argument("--out", required=True, help="output TSV (JSON written alongside)")
    sw.add_argument("--min_positives", type=int, default=5)
    sw.add_argument("--min_seq_id", type=float, default=0.7)
    sw.add_argument("--scheme", default="group_kfold",
                    choices=["group_kfold", "leave_one_group_out"])
    sw.add_argument("--n_splits", type=int, default=5)
    sw.add_argument("--n_jobs", type=int, default=min(40, os.cpu_count() or 1),
                    help="parallel label nodes; BLAS is already single-threaded here")
    sw.add_argument("--layer_stride", type=int, default=1,
                    help="sweep every Nth layer; 1 = every layer")
    sw.add_argument("--resume", action="store_true",
                    help="skip layers already complete in --out")
    sw.set_defaults(func=cmd_sweep)

    args = parser.parse_args(argv)
    load_project_env()  # optional host overrides; see .env.example
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
