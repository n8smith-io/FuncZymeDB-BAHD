#!/usr/bin/env python3
"""Compare distance distributions for benchmark and reference populations.

The four conditions use the nearest other characterized sequence, the
nearest outside the orthogroup, the nearest outside the union group, or
the nearest characterized match for each uncharacterized reference sequence.
Compute and cache measurements for the applicability-domain analyses.

Pairwise comparisons report Cliff's delta with bootstrap intervals, plus
Holm-adjusted distribution tests. Equivalence requires the entire effect
interval to fall within the stated negligible-effect margin; a nonsignificant
difference alone is not evidence of equivalence. Sequence-level resampling
does not account for shared targets or phylogenetic dependence, so these
intervals are approximate.

Identity comparisons report both available alignments and a conservative
missing-alignment sensitivity analysis. Missing alignments remain distinct
from measured identity scores in the source cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RUN = REPO_ROOT / "data/ml/results/8fb217da69cb"
DEFAULT_CACHE = REPO_ROOT / "data/ml/applicability_stats.json"

# Romano et al. (2006), the bands Cliff's delta is conventionally read in.
NEGLIGIBLE = 0.147
SMALL, MEDIUM = 0.33, 0.474

CONDITIONS = ("random", "loogo", "lougo", "deploy")
PAIRS = [(a, b) for i, a in enumerate(CONDITIONS) for b in CONDITIONS[i + 1:]]

LABELS = {
    "random": "characterized, nothing removed (random split)",
    "loogo": "characterized, outside own orthogroup (LOOGO)",
    "lougo": "characterized, outside own union group (LOUGO@70)",
    "deploy": "uncharacterized, nearest characterized (deployment)",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--characterized",
                   default=REPO_ROOT / "data/ml/embeddings/esmc_600m_all_layers.npz",
                   type=Path)
    p.add_argument("--reference",
                   default=REPO_ROOT / "data/ml/embeddings/esmc_600m_layer35_reference.npz",
                   type=Path)
    p.add_argument("--layer", type=int, default=35,
                   help="layer in the characterized cache; must match the layer "
                        "the reference cache was written at")
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN,
                   help="supplies enzyme order and the persisted union groups")
    p.add_argument("--og-db", type=Path,
                   default=REPO_ROOT / "data/database/BAHDv8.pfam.og.json",
                   help="OG-annotated snapshot, for the leave-one-OG-out arm")
    p.add_argument("--orthology-db", type=Path,
                   default=REPO_ROOT / "data/orthology/BAHDv8_OG.json",
                   help="FuncPred-OG database; supplies the orthogroup of every "
                        "uncharacterized BAHD, which the characterized "
                        "snapshot cannot")
    p.add_argument("--pid-cache", type=Path,
                   default=REPO_ROOT / "data/ml/applicability_pid.json",
                   help="written by code/ml/applicability_pid.py")
    p.add_argument("--output", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--bootstrap", type=int, default=5000,
                   help="resamples for the Cliff's delta and median intervals")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# -- the cosine half -----------------------------------------------------


def cosine_conditions(args) -> tuple[Dict[str, np.ndarray], dict]:
    """Nearest-neighbour cosine distance under each of the four conditions.

    One similarity matrix, four masks. Computing them together is what makes
    them comparable: the scaler, the layer and the enzyme order are shared, so
    any difference between the returned vectors is the removal rule alone.
    """
    sys.path.insert(0, str(REPO_ROOT / "code"))
    sys.path.insert(1, str(REPO_ROOT / "code" / "ml"))
    from ml.data import load_orthogroup_map
    from ml.splitters import groups_from_orthogroups

    pred = np.load(args.run_dir / "predictions_acceptor.npz", allow_pickle=True)
    ids = [str(x) for x in pred["enzyme_ids"]]
    groups = pd.read_csv(args.run_dir / "groups.tsv", sep="\t")
    union = np.array([dict(zip(groups.enzyme_id, groups.group))[i] for i in ids])

    og_map = load_orthogroup_map(args.og_db)
    og = groups_from_orthogroups(ids, [og_map.get(i, "NA") for i in ids])

    emb = np.load(args.characterized, allow_pickle=True)
    pos = {str(e): i for i, e in enumerate(emb["ids"])}
    C = emb["array"][[pos[i] for i in ids]][:, args.layer, :].astype(np.float64)

    ref = np.load(args.reference, allow_pickle=True)
    meta = json.loads(str(ref["metadata"]))
    written_at = int(meta.get("shared_shard_provenance", {}).get("layer", -1))
    if written_at != args.layer:
        raise SystemExit(
            f"reference cache was written at layer {written_at}, not "
            f"{args.layer}; re-embed before mixing layers")
    U = ref["array"][:, 0, :].astype(np.float64)

    # Scaler fit on the characterized set only: at deployment the uncharacterized
    # sequences are what you are scoring, so their statistics are not available
    # to standardise with. Fitting on the union would leak the test population
    # into the transform.
    mu, sd = C.mean(0), C.std(0)
    Cs, Us = (C - mu) / sd, (U - mu) / sd
    Cn = Cs / np.linalg.norm(Cs, axis=1, keepdims=True)
    Un = Us / np.linalg.norm(Us, axis=1, keepdims=True)

    S = Cn @ Cn.T
    eye = np.eye(len(ids), dtype=bool)
    out = {}
    for name, mask in (("random", eye),
                       ("loogo", og[:, None] == og[None, :]),
                       ("lougo", union[:, None] == union[None, :])):
        masked = np.where(mask, -np.inf, S)
        out[name] = 1.0 - masked.max(1)
    out["deploy"] = 1.0 - (Un @ Cn.T).max(1)

    info = {"n_char": len(ids), "n_unchar": int(U.shape[0]), "layer": args.layer,
            "n_og_groups": len(set(og)), "n_union_groups": len(set(union)),
            "characterized": str(args.characterized),
            "reference": str(args.reference)}
    return out, info


# -- the identity half ---------------------------------------------------


def identity_conditions(args) -> tuple[Dict[str, np.ndarray], dict]:
    """1 - pinned identity per condition, plus the count with no identity at all.

    Sequences without an alignment at the pinned coverage are dropped from the
    returned arrays and counted separately. They are not imputed here; the
    worst-case imputation is applied downstream, as a declared sensitivity
    analysis rather than as the primary number.
    """
    if not args.pid_cache.exists():
        raise SystemExit(
            f"no identity cache at {args.pid_cache}; run\n"
            f"    code/utils/run_detached.sh applicability_pid "
            f"python code/ml/applicability_pid.py")
    payload = json.loads(args.pid_cache.read_text())
    if str(payload.get("run_dir")) != str(args.run_dir):
        raise SystemExit(
            f"identity cache was built against {payload.get('run_dir')}, not "
            f"{args.run_dir}; the conditions would use different groups")
    if "random" not in payload:
        raise SystemExit(
            f"{args.pid_cache} predates the random/LOOGO conditions; rebuild it "
            f"with code/ml/applicability_pid.py")

    out, missing, totals = {}, {}, {}
    for name, section in (("random", "random"), ("loogo", "loogo"),
                          ("lougo", "test"), ("deploy", "deploy")):
        values = list(payload[section].values())
        out[name] = np.array([1.0 - v for v in values if v is not None])
        missing[name] = sum(1 for v in values if v is None)
        totals[name] = len(values)
    info = {"n_missing": missing, "n_total": totals,
            "coverage": float(payload["pid_params"]["coverage"]),
            "pid_params": payload["pid_params"],
            "mmseqs_version": payload.get("mmseqs_version")}
    return out, info


# -- what the characterized set offers each deployment sequence ----------


def og_composition(args) -> dict:
    """Cross-tabulate the uncharacterized family by orthogroup and by alignment.

    The distribution panels answer "how far is the nearest characterized
    enzyme". This answers the prior question of *what relation* it stands in,
    and it is the one that says which of the two regimes each deployment
    sequence is in:

      Shares an orthogroup with a characterized enzyme. At deployment that
        OG-mate is in the training set. The LOUGO@70 fold removes exactly that
        relationship, so the benchmark is measuring a strictly harder task than
        these sequences will actually face, and its number is a floor for them.
      No characterized OG-mate. Nothing an OG-aware split would have withheld
        is available at deployment either, so the benchmark condition is the
        matched one -- this is the half a LOUGO@70 number describes directly.

    Alignability crosses the split rather than nesting inside it: 726 sequences
    share an orthogroup with a characterized enzyme and still clear no alignment
    at the pinned 80% coverage, because orthogroup membership is inferred from a
    tree over full proteomes and coverage is a property of the pair. Both facts
    are therefore reported as a 2x2, not as a sequence of filters.

    Sequences the orthology database never placed in a BAHD orthogroup count as
    "no characterized OG-mate", which is what they are, and are also reported
    separately so the count is not mistaken for a placed-but-charless group.
    """
    payload = json.loads(args.orthology_db.read_text())
    og_map = payload["og_map"]
    with_char = {og for og, entry in payload["orthogroups"].items()
                 if entry["char_enz"]}

    pid = json.loads(args.pid_cache.read_text())
    deploy = pid["deploy"]
    cells = {("shares_og", "alignable"): 0, ("shares_og", "unalignable"): 0,
             ("no_char_og", "alignable"): 0, ("no_char_og", "unalignable"): 0}
    unplaced = 0
    for enzyme_id, identity in deploy.items():
        entry = og_map.get(enzyme_id)
        if entry is None:
            unplaced += 1
        shares = entry is not None and entry["OG"] in with_char
        cells[("shares_og" if shares else "no_char_og",
               "alignable" if identity is not None else "unalignable")] += 1

    groups = {}
    for group in ("shares_og", "no_char_og"):
        alignable = cells[(group, "alignable")]
        unalignable = cells[(group, "unalignable")]
        groups[group] = {"alignable": alignable, "unalignable": unalignable,
                         "total": alignable + unalignable}
    return {
        "n_unchar": len(deploy),
        "n_orthogroups_with_characterized": len(with_char),
        "n_orthogroups": len(payload["orthogroups"]),
        "unplaced_in_any_orthogroup": unplaced,
        "orthology_db": str(args.orthology_db),
        **groups,
    }


def deployment_og_regime(args) -> Dict[str, str]:
    """Exact deployment regime for every uncharacterized sequence ID."""
    payload = json.loads(args.orthology_db.read_text())
    og_map = payload["og_map"]
    with_char = {
        og for og, entry in payload["orthogroups"].items() if entry["char_enz"]
    }
    pid = json.loads(args.pid_cache.read_text())
    return {
        enzyme_id: (
            "shares_og"
            if enzyme_id in og_map and og_map[enzyme_id]["OG"] in with_char
            else "no_char_og"
        )
        for enzyme_id in pid["deploy"]
    }


# -- tests ---------------------------------------------------------------


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b), computed through the rank-sum rather than pairwise.

    The pairwise form is n_a * n_b comparisons -- 3 million for one of these
    pairs and 30 billion inside a bootstrap. The Mann-Whitney U statistic is the
    same quantity up to an affine map, and searchsorted gets it in n log n.
    """
    s = np.sort(b)
    lower = np.searchsorted(s, a, side="left").sum()
    upper = np.searchsorted(s, a, side="right").sum()
    greater = lower                      # b strictly below a
    less = len(a) * len(b) - upper       # b strictly above a
    return (greater - less) / (len(a) * len(b))


def magnitude(d: float) -> str:
    d = abs(d)
    if d < NEGLIGIBLE:
        return "negligible"
    if d < SMALL:
        return "small"
    if d < MEDIUM:
        return "medium"
    return "large"


def bootstrap_intervals(a, b, n_boot: int, rng) -> dict:
    """Percentile intervals for Cliff's delta and the median difference.

    Both populations are resampled independently, which is the right structure
    for two unpaired samples but assumes the sequences within each are
    exchangeable. They are not -- see the module docstring -- so these are
    approximate.
    """
    deltas = np.empty(n_boot)
    medians = np.empty(n_boot)
    na, nb = len(a), len(b)
    for i in range(n_boot):
        ra = a[rng.integers(0, na, na)]
        rb = b[rng.integers(0, nb, nb)]
        deltas[i] = cliffs_delta(ra, rb)
        medians[i] = np.median(ra) - np.median(rb)
    return {
        "delta_ci": [float(np.percentile(deltas, 2.5)),
                     float(np.percentile(deltas, 97.5))],
        "median_diff_ci": [float(np.percentile(medians, 2.5)),
                           float(np.percentile(medians, 97.5))],
    }


def verdict(delta: float, ci: Sequence[float]) -> str:
    """Equivalence, difference, or neither -- read off the interval, not the p.

    Four outcomes rather than two, because two of them would misreport the case
    this figure actually lands in.

      equivalent          the whole interval sits inside the negligible band --
                          the two-one-sided-test criterion at margin 0.147.
      different           the interval clears zero *and* the estimate leaves the
                          band, so a real and non-trivial gap.
      nonzero, negligible the interval clears zero but the estimate is inside
                          the band and the interval is not wholly within it.
                          The direction is established; the size is not worth
                          acting on. Calling this "different" would overstate a
                          gap the reader cannot see, and calling it
                          "inconclusive" would hide a known sign.
      inconclusive        the interval spans zero and also leaves the band: the
                          sample cannot separate equivalence from difference.
    """
    if ci[0] > -NEGLIGIBLE and ci[1] < NEGLIGIBLE:
        return "equivalent"
    if ci[0] > 0 or ci[1] < 0:
        return "different" if abs(delta) >= NEGLIGIBLE else "nonzero, negligible"
    return "inconclusive"


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return [float(x) for x in adjusted]


def compare(values: Dict[str, np.ndarray], n_boot: int, rng) -> List[dict]:
    """Every pair of conditions, one row each."""
    rows = []
    for a_name, b_name in PAIRS:
        a, b = values[a_name], values[b_name]
        delta = cliffs_delta(a, b)
        ks = stats.ks_2samp(a, b)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        row = {
            "a": a_name, "b": b_name, "n_a": len(a), "n_b": len(b),
            "median_a": float(np.median(a)), "median_b": float(np.median(b)),
            "median_diff": float(np.median(a) - np.median(b)),
            "cliffs_delta": float(delta), "magnitude": magnitude(delta),
            "ks_d": float(ks.statistic), "ks_p": float(ks.pvalue),
            "mwu_p": float(mw.pvalue),
        }
        row.update(bootstrap_intervals(a, b, n_boot, rng))
        row["verdict"] = verdict(delta, row["delta_ci"])
        rows.append(row)
    for key, adj in (("ks_p", "ks_p_holm"), ("mwu_p", "mwu_p_holm")):
        for row, value in zip(rows, holm([r[key] for r in rows])):
            row[adj] = value
    return rows


def censored(values: Dict[str, np.ndarray], info: dict) -> Dict[str, np.ndarray]:
    """Identity vectors with every undefined identity imputed to 1 - 0 = 1.0.

    An unalignable pair is more distant than any measured one, not less, so this
    is the conservative direction for every comparison the figure makes: it can
    only make the deployment population look harder relative to the benchmark.
    """
    return {name: np.concatenate([v, np.ones(info["n_missing"][name])])
            for name, v in values.items()}


def summarise(values: Dict[str, np.ndarray]) -> Dict[str, dict]:
    return {name: {"n": len(v), "median": float(np.median(v)),
                   "q25": float(np.percentile(v, 25)),
                   "q75": float(np.percentile(v, 75)),
                   "mean": float(np.mean(v))}
            for name, v in values.items()}


def print_table(title: str, rows: List[dict]) -> None:
    print(f"\n=== {title} ===")
    head = (f"{'pair':<20}{'median a':>9}{'median b':>10}{'diff':>8}"
            f"{'delta':>8}{'95% CI':>19}{'KS p (Holm)':>13}   verdict")
    print(head)
    print("-" * (len(head) + 12))
    for r in rows:
        ci = f"[{r['delta_ci'][0]:+.3f}, {r['delta_ci'][1]:+.3f}]"
        print(f"{r['a'] + ' vs ' + r['b']:<20}{r['median_a']:>9.3f}"
              f"{r['median_b']:>10.3f}{r['median_diff']:>+8.3f}"
              f"{r['cliffs_delta']:>+8.3f}{ci:>19}{r['ks_p_holm']:>13.2e}"
              f"   {r['verdict']} ({r['magnitude']})")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    cos, cos_info = cosine_conditions(args)
    pid, pid_info = identity_conditions(args)
    regimes = deployment_og_regime(args)

    # Preserve the sequence-level provenance needed to stack each histogram
    # bin by deployment regime.  The cosine cache order is the reference NPZ
    # order; the identity order is the PID cache order after undefined hits are
    # removed, exactly matching ``identity_conditions`` above.
    reference = np.load(args.reference, allow_pickle=True)
    cosine_deploy_ids = [str(x) for x in reference["ids"]]
    pid_cache = json.loads(args.pid_cache.read_text())
    identity_deploy_ids = [
        enzyme_id for enzyme_id, value in pid_cache["deploy"].items()
        if value is not None
    ]
    if len(cosine_deploy_ids) != len(cos["deploy"]):
        raise ValueError("reference IDs do not align with cosine deployment values")
    if len(identity_deploy_ids) != len(pid["deploy"]):
        raise ValueError("PID IDs do not align with identity deployment values")

    tests = {
        "cosine": compare(cos, args.bootstrap, rng),
        "identity": compare(pid, args.bootstrap, rng),
        "identity_worst_case": compare(censored(pid, pid_info), args.bootstrap,
                                       rng),
    }

    payload = {
        "run_dir": str(args.run_dir),
        "og_db": str(args.og_db),
        "pid_cache": str(args.pid_cache),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "negligible_margin": NEGLIGIBLE,
        "conditions": {k: LABELS[k] for k in CONDITIONS},
        "cosine_info": cos_info,
        "identity_info": pid_info,
        "og_composition": og_composition(args),
        "deployment_regime": {
            "cosine": [regimes[enzyme_id] for enzyme_id in cosine_deploy_ids],
            "identity": [regimes[enzyme_id] for enzyme_id in identity_deploy_ids],
        },
        # The figure draws from these, so the vectors and the tests can never
        # disagree about which numbers they describe.
        "cosine": {k: [float(x) for x in v] for k, v in cos.items()},
        "identity": {k: [float(x) for x in v] for k, v in pid.items()},
        "summary": {"cosine": summarise(cos), "identity": summarise(pid),
                    "identity_worst_case": summarise(censored(pid, pid_info))},
        "tests": tests,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload))
    print(f"wrote {args.output}")

    for name in CONDITIONS:
        s = payload["summary"]["cosine"][name]
        t = payload["summary"]["identity"][name]
        print(f"{name:<7} cosine n={s['n']:>5} median {s['median']:.3f} "
              f"IQR {s['q25']:.3f}-{s['q75']:.3f}   |   "
              f"1-identity n={t['n']:>5} median {t['median']:.3f} "
              f"IQR {t['q25']:.3f}-{t['q75']:.3f} "
              f"({pid_info['n_missing'][name]} unalignable)")
    comp = payload["og_composition"]
    print(f"\northogroup relation of the {comp['n_unchar']:,} uncharacterized "
          f"({comp['n_orthogroups_with_characterized']} of "
          f"{comp['n_orthogroups']} orthogroups hold a characterized enzyme)")
    for group, label in (("shares_og", "shares an OG with a characterized"),
                         ("no_char_og", "no characterized OG-mate")):
        g = comp[group]
        print(f"  {label:<36} {g['total']:>5,} "
              f"({g['total']/comp['n_unchar']*100:4.1f}%)   "
              f"alignable {g['alignable']:>5,}  unalignable {g['unalignable']:>5,}")
    print(f"  {'never placed in a BAHD orthogroup':<36} "
          f"{comp['unplaced_in_any_orthogroup']:>5,}")

    print_table("embedding cosine", tests["cosine"])
    print_table("1 - identity, alignable only", tests["identity"])
    print_table("1 - identity, unalignable imputed to 1.0",
                tests["identity_worst_case"])
    print("\nverdicts use Cliff's delta with a negligible margin of "
          f"{NEGLIGIBLE}; intervals are {args.bootstrap} independent-resample "
          "bootstraps and are approximate under phylogenetic dependence.")


if __name__ == "__main__":
    main()
