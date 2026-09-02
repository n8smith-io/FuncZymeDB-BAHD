#!/usr/bin/env python3
"""When global-configuration LR and a similarity baseline disagree, which is right?

This is the retrospective, truth-anchored form of the question the prospective
assay is meant to settle.  It runs on the matched LOUGO@70 out-of-fold scores,
where the label is known and the enzyme's whole union group was held out, so a
"win" is a genuine held-out win rather than a recall of training data.

Design
------
For one endpoint and one baseline, every evaluable enzyme is assigned its
top-1 predicted node under each method.  Enzymes where the two methods choose
the *same* node carry no information about which method is better and are set
aside.  On the disagreement subset each enzyme falls into one of four cells:

* ``both``    - the enzyme carries both predicted labels (possible because the
  truth is multi-label), so the disagreement is not adjudicable;
* ``lr``      - only the LR label is true;
* ``baseline``- only the baseline label is true;
* ``neither`` - neither label is true.

The decisive cells are ``lr`` and ``baseline``.  The reported statistic is the
LR win fraction among decisive enzymes, tested against the 0.5 no-preference
null two ways:

* an exact two-sided binomial (sign) test, which treats enzymes as independent
  and is therefore anti-conservative here; and
* a union-group bootstrap that resamples the 52 LOUGO@70 groups, which is the
  charter's declared resampling unit and is the interval that should be quoted.

Both are emitted because the assay panel is small enough that the difference
between them matters for design.

Why this is the power input for the prospective panel
----------------------------------------------------
A prospective assay of `n` disagreement enzymes is exactly a sign test on this
same win fraction.  The decisive-cell rate observed here estimates how many of
`n` assayed enzymes will actually adjudicate, and the win fraction estimates
the effect size.  ``--panel-size`` reports, for the observed rates, the power
of that prospective test.  This is a design calculation, not a result.

Outputs
-------
data/ml/eval/disagreement_adjudication.tsv
    One row per endpoint, baseline, and stratum with the four cell counts,
    the LR win fraction, both uncertainty readings, and group concentration.
data/ml/eval/disagreement_adjudication_events.tsv
    One row per disagreeing enzyme with both top-1 calls and the outcome.
data/ml/eval/disagreement_adjudication.json
    Analysis contract, provenance, and the prospective power table.
"""

from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = REPO_ROOT / "data/ml/eval/bounded_global_lr/56f957c2c612"
DEFAULT_OUTPUT = REPO_ROOT / "data/ml/eval/disagreement_adjudication"

BASELINES: Mapping[str, Tuple[str, str]] = {
    "mmseqs2": (
        "MMseqs2",
        "data/ml/eval/bounded_global_lr/56f957c2c612/mmseqs2_transfer_predictions_{task}_regime2_union_0.7.npz",
    ),
    "foldseek": (
        "Foldseek",
        "data/ml/eval/bounded_global_lr/56f957c2c612/foldseek_transfer_predictions_{task}_lddt.npz",
    ),
}

# endpoint key -> (task, node prefix)
ENDPOINTS: Mapping[str, Tuple[str, str]] = {
    "donor": ("donor", "donor::"),
    "pathway": ("acceptor", "pathway::"),
    "superclass": ("acceptor", "superclass::"),
    "class": ("acceptor", "class::"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--panel-size",
        type=int,
        default=10,
        help="prospective assay panel size for the power calculation",
    )
    return parser.parse_args()


def load(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {
        "enzyme_ids": np.asarray(data["enzyme_ids"], dtype=str),
        "node_names": np.asarray(data["node_names"], dtype=str),
        "y_true": np.asarray(data["y_true"], dtype=int),
        "y_score": np.asarray(data["y_score"], dtype=float),
    }


def assert_matched(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], path: Path) -> None:
    if not np.array_equal(a["enzyme_ids"], b["enzyme_ids"]):
        raise ValueError(f"{path} has different enzyme rows from the LR arm")
    if not np.array_equal(a["node_names"], b["node_names"]):
        raise ValueError(f"{path} has different nodes from the LR arm")
    if not np.array_equal(a["y_true"], b["y_true"]):
        raise ValueError(f"{path} has a different truth matrix from the LR arm")


def read_groups(path: Path) -> Dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        return {
            row["enzyme_id"]: row["group"]
            for row in csv.DictReader(handle, delimiter="\t")
        }


def top1(scores: np.ndarray, columns: np.ndarray, node_names: np.ndarray) -> np.ndarray:
    """Deterministic top-1 node index per row.

    Ties are broken by node name so that neither arm gains from array order.
    """
    order = np.lexsort((node_names[columns],))
    ordered = columns[order]
    sub = scores[:, ordered]
    return ordered[np.argmax(sub, axis=1)]


def binomial_two_sided(wins: int, decisive: int) -> float:
    if decisive == 0:
        return float("nan")
    total = 0.0
    observed = comb(decisive, wins)
    for i in range(decisive + 1):
        if comb(decisive, i) <= observed:
            total += comb(decisive, i)
    return min(1.0, total / (2.0 ** decisive))


def group_bootstrap_win_fraction(
    groups: np.ndarray,
    is_lr_win: np.ndarray,
    is_decisive: np.ndarray,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, int]:
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    draws: List[float] = []
    for _ in range(n_boot):
        picked = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index[g] for g in picked])
        decisive = int(is_decisive[rows].sum())
        if decisive == 0:
            continue
        draws.append(float(is_lr_win[rows].sum()) / decisive)
    if not draws:
        return float("nan"), float("nan"), 0
    values = np.asarray(draws, dtype=float)
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
        values.size,
    )


def sign_test_power(n: int, p: float, alpha: float = 0.05) -> float:
    """Power of an exact two-sided sign test on `n` decisive trials."""
    if n <= 0 or not np.isfinite(p):
        return float("nan")
    reject = [
        k
        for k in range(n + 1)
        if binomial_two_sided(k, n) <= alpha and k / n > 0.5
    ]
    if not reject:
        return 0.0
    return float(
        sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in reject)
    )


def run(args: argparse.Namespace) -> Dict[str, Any]:
    group_map = read_groups(ARTIFACT / "groups.tsv")
    rows: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    power: List[Dict[str, Any]] = []

    for endpoint, (task, prefix) in ENDPOINTS.items():
        lr = load(ARTIFACT / f"predictions_{task}.npz")
        node_names = lr["node_names"]
        columns = np.flatnonzero(np.char.startswith(node_names, prefix))
        if columns.size < 2:
            raise ValueError(f"{endpoint} has fewer than two nodes; no top-1 contest")
        truth = lr["y_true"]
        enzyme_ids = lr["enzyme_ids"]
        groups = np.asarray([group_map[e] for e in enzyme_ids], dtype=str)

        # An enzyme is evaluable only if it carries at least one true label at
        # this resolution; otherwise no top-1 call can be right.
        evaluable = truth[:, columns].sum(axis=1) > 0
        lr_top = top1(lr["y_score"], columns, node_names)

        for key, (label, template) in BASELINES.items():
            base = load(REPO_ROOT / template.format(task=task))
            assert_matched(lr, base, Path(template))
            base_top = top1(base["y_score"], columns, node_names)

            disagree = evaluable & (lr_top != base_top)
            rows_idx = np.flatnonzero(disagree)
            lr_correct = truth[rows_idx, lr_top[rows_idx]] == 1
            base_correct = truth[rows_idx, base_top[rows_idx]] == 1

            lr_only = lr_correct & ~base_correct
            base_only = base_correct & ~lr_correct
            both = lr_correct & base_correct
            neither = ~lr_correct & ~base_correct
            decisive = lr_only | base_only

            n_decisive = int(decisive.sum())
            wins = int(lr_only.sum())
            fraction = wins / n_decisive if n_decisive else float("nan")

            lower, upper, used = group_bootstrap_win_fraction(
                groups[rows_idx],
                lr_only.astype(float),
                decisive.astype(float),
                args.n_boot,
                args.seed,
            )
            decisive_groups = np.unique(groups[rows_idx][decisive])
            if decisive_groups.size:
                counts = np.asarray(
                    [
                        int((groups[rows_idx][decisive] == g).sum())
                        for g in decisive_groups
                    ]
                )
                largest_share = float(counts.max() / counts.sum())
            else:
                largest_share = float("nan")

            rows.append(
                {
                    "endpoint": endpoint,
                    "baseline_key": key,
                    "baseline": label,
                    "n_evaluable": int(evaluable.sum()),
                    "n_disagree": int(disagree.sum()),
                    "disagreement_rate": float(
                        disagree.sum() / max(int(evaluable.sum()), 1)
                    ),
                    "n_lr_only": wins,
                    "n_baseline_only": int(base_only.sum()),
                    "n_both_correct": int(both.sum()),
                    "n_neither_correct": int(neither.sum()),
                    "n_decisive": n_decisive,
                    "decisive_rate_of_disagreements": float(
                        n_decisive / max(int(disagree.sum()), 1)
                    ),
                    "lr_win_fraction": fraction,
                    "group_boot_lower": lower,
                    "group_boot_upper": upper,
                    "group_boot_draws_used": used,
                    "sign_test_p_enzyme_unit": binomial_two_sided(wins, n_decisive),
                    "n_decisive_union_groups": int(decisive_groups.size),
                    "largest_group_share_of_decisive": largest_share,
                }
            )

            for offset, row in enumerate(rows_idx):
                if lr_only[offset]:
                    outcome = "lr"
                elif base_only[offset]:
                    outcome = "baseline"
                elif both[offset]:
                    outcome = "both"
                else:
                    outcome = "neither"
                events.append(
                    {
                        "endpoint": endpoint,
                        "baseline_key": key,
                        "enzyme_id": enzyme_ids[row],
                        "union_group": groups[row],
                        "lr_top1": node_names[lr_top[row]],
                        "baseline_top1": node_names[base_top[row]],
                        "outcome": outcome,
                    }
                )

            if np.isfinite(fraction):
                decisive_rate = n_decisive / max(int(disagree.sum()), 1)
                expected = args.panel_size * decisive_rate
                power.append(
                    {
                        "endpoint": endpoint,
                        "baseline": label,
                        "panel_size": args.panel_size,
                        "observed_lr_win_fraction": fraction,
                        "observed_decisive_rate": decisive_rate,
                        "expected_decisive_of_panel": expected,
                        "power_if_all_decisive": sign_test_power(
                            args.panel_size, fraction
                        ),
                        "power_at_expected_decisive": sign_test_power(
                            int(round(expected)), fraction
                        ),
                    }
                )

    return {"rows": rows, "events": events, "power": power}


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> int:
    args = parse_args()
    result = run(args)
    write_tsv(args.output.with_suffix(".tsv"), result["rows"])
    write_tsv(
        args.output.parent / f"{args.output.name}_events.tsv", result["events"]
    )
    contract = {
        "analysis": "disagreement-conditioned head-to-head adjudication",
        "reference_arm": "global-configuration group-aware LR (56f957c2c612)",
        "regime": "LOUGO@70 out-of-fold direct scores",
        "adjudicable_unit": "enzyme whose top-1 nodes differ between the arms",
        "decisive_definition": "exactly one arm's top-1 node is a true label",
        "excluded": (
            "agreeing enzymes carry no information about which arm is better; "
            "both-correct and neither-correct enzymes are counted but are not "
            "decisive"
        ),
        "quotable_interval": "union-group bootstrap (charter resampling unit)",
        "sign_test_caveat": (
            "the enzyme-unit binomial p-value ignores union-group structure and "
            "is anti-conservative; it is reported only because the prospective "
            "assay is itself a sign test"
        ),
        "power_table_is_design_not_result": True,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "panel_size": args.panel_size,
        "power": result["power"],
    }
    path = args.output.with_suffix(".json")
    path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output.with_suffix('.tsv')}")
    print(f"wrote {args.output.parent / (args.output.name + '_events.tsv')}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
