#!/usr/bin/env python3
"""
concordance.py

BLAST vs MMseqs2 agreement on orthogroup assignment (plan 0.5).

The revision moves every sequence-identity computation in the paper onto
MMseqs2, so that the clustering threshold, the wet-lab identity ceiling, the
held-out-vs-training distribution, the identity/agreement curve and the
similarity baseline are all on one definition (plan 0.6). FuncPred-OG's
orthogroup mapping is the one place that change touches a *published result*
rather than a new analysis: the submitted manuscript's orthogroup assignments
came from BLAST.

So the switch is measured, not assumed. This runs both backends over the same
queries against the same target set and reports the fraction that land in the
same orthogroup. Plan 0.5 sets the bar at 99%: above it, the switch carries a
one-line Methods justification; below it, the disagreement is resolved before
anything downstream is rebuilt.

Both are run at `-s 7.5`. MMseqs2's defaults are tuned for speed and
under-recover relative to BLAST, and disagreement caused by leaving them in
place would be an artifact of tuning rather than a property of either tool.

The coverage floor is reported as a separate arm rather than folded in. It is
the one parameter with no BLAST equivalent, so running MMseqs2 both with and
without it separates "the tools disagree" from "the coverage floor rejected an
assignment BLAST was willing to make" -- two findings with different remedies.

Usage:
python code/orthology/concordance.py \
  --query_fasta data/database/BAHDv8.pfam.fa \
  --target_fasta data/orthology/unchar_BAHD.fa \
  --orthogroups data/orthology/BAHD_orthogroups.tsv \
  --output_dir results/orthology/concordance \
  --person NS

Add --self_map to run the harder check: map all 8,897 reference proteins back
onto themselves and compare each backend's call against OrthoFinder's own
assignment. That measures the mapping step against ground truth rather than
measuring two backends against each other, and it is the number worth quoting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "code" / "ml"
for _path in (str(Path(__file__).resolve().parent), str(ML_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import og_assignment as oa  # noqa: E402
from provenance import Manifest, write_json, write_rows_tsv  # noqa: E402

AGREEMENT_BAR = 0.99


def compare(
    left: Dict[str, oa.Assignment],
    right: Dict[str, oa.Assignment],
    left_name: str,
    right_name: str,
) -> Dict[str, Any]:
    """Agreement between two assignment tables over their shared queries.

    Reported two ways, and the difference between them is the point. The
    headline number is over queries *both* backends assigned, which is the
    like-for-like comparison. The second is over all queries, counting a
    one-sided assignment as a disagreement -- because a backend that assigns
    fewer sequences is not thereby more accurate, and a high agreement rate on
    a shrinking denominator is exactly how that would be hidden.
    """
    queries = sorted(set(left) | set(right))
    both_assigned = 0
    agree_both = 0
    agree_all = 0
    rows: List[Dict[str, Any]] = []

    for query in queries:
        left_assignment = left.get(query)
        right_assignment = right.get(query)
        left_og = left_assignment.orthogroup if left_assignment else oa.NA
        right_og = right_assignment.orthogroup if right_assignment else oa.NA
        left_ok = bool(left_assignment) and left_assignment.status == "ok"
        right_ok = bool(right_assignment) and right_assignment.status == "ok"

        if left_ok and right_ok:
            both_assigned += 1
            if left_og == right_og:
                agree_both += 1
                agree_all += 1
                continue
        elif left_og == right_og:
            # Both unassigned, for the same or different reasons.
            agree_all += 1
            continue

        rows.append(
            {
                "query": query,
                f"{left_name}_og": left_og,
                f"{right_name}_og": right_og,
                f"{left_name}_status": left_assignment.status if left_assignment else "absent",
                f"{right_name}_status": right_assignment.status if right_assignment else "absent",
                f"{left_name}_best_hit": left_assignment.best_hit if left_assignment else "",
                f"{right_name}_best_hit": right_assignment.best_hit if right_assignment else "",
                f"{left_name}_fident": left_assignment.fident if left_assignment else "",
                f"{right_name}_fident": right_assignment.fident if right_assignment else "",
                f"{left_name}_margin": left_assignment.og_margin if left_assignment else "",
                f"{right_name}_margin": right_assignment.og_margin if right_assignment else "",
            }
        )

    n = len(queries) or 1
    summary = {
        "comparison": f"{left_name}_vs_{right_name}",
        "n_queries": len(queries),
        "n_assigned_by_both": both_assigned,
        "agreement_where_both_assigned": round(agree_both / (both_assigned or 1), 4),
        "agreement_over_all_queries": round(agree_all / n, 4),
        "n_disagreements": len(rows),
        f"n_assigned_{left_name}": sum(1 for a in left.values() if a.status == "ok"),
        f"n_assigned_{right_name}": sum(1 for a in right.values() if a.status == "ok"),
    }
    summary["meets_plan_bar"] = (
        summary["agreement_where_both_assigned"] >= AGREEMENT_BAR
    )
    return {"summary": summary, "disagreements": rows}


IDENTITY_BANDS = (
    (0.9, 1.01, ">=90%"),
    (0.7, 0.9, "70-90%"),
    (0.6, 0.7, "60-70%"),
    (0.5, 0.6, "50-60%"),
    (0.0, 0.5, "<50%"),
)


def stratify_by_identity(
    disagreements: List[Dict[str, Any]],
    reference: Dict[str, oa.Assignment],
    left_name: str,
) -> Dict[str, Any]:
    """Agreement as a function of best-hit identity.

    A bare agreement rate treats every disagreement as equivalent. It is not:
    two tools picking different near-equal hits at 40% identity is expected
    behaviour in a family this size, and an orthogroup assigned on that evidence
    is weak regardless of which tool made it. Banding separates "the backends
    disagree about well-supported assignments", which would block the switch,
    from "they disagree only in the remote-homology tail", which does not.
    """
    disagreeing = {row["query"] for row in disagreements}
    bands: Dict[str, Any] = {}
    for low, high, label in IDENTITY_BANDS:
        members = [
            query
            for query, assignment in reference.items()
            if assignment.fident is not None and low <= assignment.fident < high
        ]
        n_disagree = sum(1 for query in members if query in disagreeing)
        bands[label] = {
            "n_queries": len(members),
            "n_disagreements": n_disagree,
            "agreement": (
                round(1 - n_disagree / len(members), 4) if members else None
            ),
        }
    return {"reference_arm": left_name, "bands": bands}


def against_truth(
    assignments: Dict[str, oa.Assignment], og_of: Dict[str, str]
) -> Dict[str, Any]:
    """Backend calls vs OrthoFinder's own assignment, for reference proteins.

    Only meaningful when the queries are themselves members of the orthogroup
    table, and only honest when the self-hit was excluded from the search --
    otherwise every sequence trivially recovers its own orthogroup.
    """
    evaluable = correct = 0
    for query, assignment in assignments.items():
        truth = og_of.get(query)
        if truth is None:
            continue
        evaluable += 1
        if assignment.orthogroup == truth:
            correct += 1
    return {
        "n_evaluable": evaluable,
        "n_recovered": correct,
        "recovery_rate": round(correct / (evaluable or 1), 4),
    }


def against_truth_rows(
    assignments: Dict[str, oa.Assignment], og_of: Dict[str, str]
) -> List[Dict[str, Any]]:
    """Per-reference self-map recovery with all assignment evidence exposed."""
    rows: List[Dict[str, Any]] = []
    for query in sorted(og_of):
        assignment = assignments.get(query, oa.Assignment(query=query))
        truth = og_of[query]
        rows.append(
            {
                "query": query,
                "orthofinder_og": truth,
                "recovered_og": assignment.orthogroup,
                "correct": int(assignment.orthogroup == truth),
                "status": assignment.status,
                "best_hit": assignment.best_hit,
                "fident": assignment.fident,
                "bits": assignment.bits,
                "og_margin": assignment.og_margin,
                "qcov": assignment.qcov,
                "tcov": assignment.tcov,
                "n_competing_ogs": assignment.n_competing_ogs,
            }
        )
    return rows


def stratify_truth_recovery(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Recovery curves over PID, margin, and bidirectional alignment coverage."""
    dimensions = {
        "fident": ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)),
        "og_margin": ((-float("inf"), 10), (10, 50), (50, 200), (200, float("inf"))),
        "qcov": ((0.0, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01)),
        "tcov": ((0.0, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01)),
    }
    out: Dict[str, Any] = {}
    for field, bins in dimensions.items():
        out[field] = {}
        for low, high in bins:
            members = [
                row
                for row in rows
                if row[field] is not None and low <= float(row[field]) < high
            ]
            out[field][f"[{low},{high})"] = {
                "n": len(members),
                "recovery_rate": (
                    sum(int(row["correct"]) for row in members) / len(members)
                    if members
                    else None
                ),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure BLAST/MMseqs2 agreement on orthogroup assignment before "
            "switching FuncPred-OG onto MMseqs2 (plan 0.5)."
        )
    )
    parser.add_argument("--query_fasta", required=True,
                        help="Sequences to assign. Ignored with --self_map.")
    parser.add_argument("--target_fasta", required=True,
                        help="Reference proteome FASTA carrying orthogroup membership.")
    parser.add_argument("--orthogroups", required=True,
                        help="OrthoFinder orthogroup TSV.")
    parser.add_argument("--output_dir", required=True,
                        help="Directory for the summary, disagreement table and manifest.")
    parser.add_argument("--self_map", action="store_true",
                        help=("Map the reference proteins back onto themselves, "
                              "excluding self-hits, and score against OrthoFinder. "
                              "Slower, and the number worth quoting."))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--arms", default=None,
                        help=("Comma-separated subset of arms to run "
                              "(mmseqs,mmseqs_nocov,blast,blast_full). Default: all. "
                              "Use --arms mmseqs with --self_map: an all-vs-all BLAST "
                              "over the full reference set is prohibitively slow, and "
                              "the ground-truth recovery rate does not need it."))
    parser.add_argument("--person", required=True,
                        help="Who ran this. Initials or name.")
    args = parser.parse_args()

    table = oa.load_orthogroup_table(args.orthogroups)
    targets = oa.read_fasta(args.target_fasta)
    if args.self_map:
        queries = targets
        exclude_self = True
    else:
        queries = oa.read_fasta(args.query_fasta)
        exclude_self = False

    print(f"queries {len(queries)}  targets {len(targets)}  "
          f"orthogroups {table.n_orthogroups}")

    arms: Dict[str, oa.SearchParams] = {
        "mmseqs": oa.SearchParams(backend="mmseqs", threads=args.threads),
        "mmseqs_nocov": oa.SearchParams(backend="mmseqs", threads=args.threads,
                                        coverage=None),
        "blast": oa.SearchParams(backend="blast", threads=args.threads,
                                 coverage=None),
        # -max_target_seqs is not a post-hoc "report the N best" cutoff: BLAST
        # applies it during traversal, so a capped run can discard a strong hit
        # and report a much weaker one as best (Shah et al. 2018, Bioinformatics
        # 35:1613). In a family this large that is not a hypothetical -- it is
        # the single biggest source of BLAST/MMseqs2 disagreement here. This arm
        # lifts the cap to the whole target set, which separates "the tools
        # disagree" from "the previous BLAST parameters were truncating".
        "blast_full": oa.SearchParams(backend="blast", threads=args.threads,
                                      coverage=None, max_seqs=len(targets)),
    }

    if args.arms:
        wanted = [name.strip() for name in args.arms.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in arms]
        if unknown:
            parser.error(
                f"Unknown arm(s): {', '.join(unknown)}. "
                f"Available: {', '.join(arms)}"
            )
        arms = {name: arms[name] for name in wanted}

    results: Dict[str, Dict[str, oa.Assignment]] = {}
    arm_provenance: Dict[str, Any] = {}
    for name, params in arms.items():
        print(f"running {name} ...", flush=True)
        try:
            results[name] = oa.assign_orthogroups(
                queries, targets, table.og_of, params, exclude_self=exclude_self
            )
        except (oa.BackendNotFound, oa.MMseqsNotFound) as exc:
            print(f"  skipped {name}: {exc}")
            continue
        arm_provenance[name] = oa.provenance(params)
        # Printed, not just filed in the manifest: the binary that ran is the
        # single most consequential thing about an arm, and a stale blastp on
        # PATH changed this comparison by ten percentage points without
        # producing any other visible symptom.
        record = arm_provenance[name]
        print(f"  tool: {record.get('mmseqs_binary') or record.get('blastp_binary')} "
              f"({record.get('mmseqs_version') or record.get('blast_version')})")
        print(f"  {oa.assignment_summary(results[name])}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "person": args.person,
        "mode": "self_map" if args.self_map else "query_map",
        "n_queries": len(queries),
        "n_targets": len(targets),
        "orthogroup_table": table.summary(),
        "arms": {
            name: oa.assignment_summary(res) for name, res in results.items()
        },
        "provenance": arm_provenance,
        "comparisons": {},
    }

    for left, right in (
        ("blast", "mmseqs"),
        ("blast", "mmseqs_nocov"),
        ("blast_full", "mmseqs"),
        ("blast", "blast_full"),
    ):
        if left in results and right in results:
            comparison = compare(results[left], results[right], left, right)
            summary = comparison["summary"]
            summary["by_identity"] = stratify_by_identity(
                comparison["disagreements"], results[right], right
            )
            report["comparisons"][f"{left}_vs_{right}"] = summary
            write_rows_tsv(
                comparison["disagreements"],
                output_dir / f"disagreements_{left}_vs_{right}.tsv",
            )

    if args.self_map:
        report["vs_orthofinder"] = {
            name: against_truth(res, table.og_of) for name, res in results.items()
        }
        report["vs_orthofinder_diagnostics"] = {}
        for name, result in results.items():
            truth_rows = against_truth_rows(result, table.og_of)
            report["vs_orthofinder_diagnostics"][name] = {
                "strata": stratify_truth_recovery(truth_rows),
                "n_best_hit_unassigned": sum(
                    row["status"] == "best_hit_unassigned" for row in truth_rows
                ),
                "n_no_hit": sum(row["status"] == "no_hit" for row in truth_rows),
            }
            write_rows_tsv(
                truth_rows, output_dir / f"self_map_vs_orthofinder_{name}.tsv"
            )

    write_json(report, output_dir / "concordance.json")

    manifest = Manifest(
        config={
            "analysis": "og_assignment_concordance",
            "query_fasta": args.query_fasta if not args.self_map else args.target_fasta,
            "target_fasta": args.target_fasta,
            "orthogroups": args.orthogroups,
            "self_map": args.self_map,
            "arms": {name: params.to_dict() for name, params in arms.items()},
        },
        extra={"person": args.person, "report": report},
    )
    write_json(manifest.to_dict(), output_dir / "manifest.json")

    print(f"\nWrote {output_dir}/concordance.json")
    for name, comparison in report["comparisons"].items():
        bar = "PASS" if comparison["meets_plan_bar"] else "BELOW BAR"
        print(f"  {name}: {comparison['agreement_where_both_assigned']:.4f} "
              f"where both assigned ({bar}, plan 0.5 bar {AGREEMENT_BAR})")
        for label, band in comparison["by_identity"]["bands"].items():
            if band["n_queries"]:
                print(f"      {label:>7} identity: {band['agreement']:.4f} "
                      f"({band['n_disagreements']}/{band['n_queries']} disagree)")
    if args.self_map:
        for name, truth in report["vs_orthofinder"].items():
            print(f"  {name} vs OrthoFinder: {truth['recovery_rate']:.4f} "
                  f"({truth['n_recovered']}/{truth['n_evaluable']})")


if __name__ == "__main__":
    main()
