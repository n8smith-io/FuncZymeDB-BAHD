#!/usr/bin/env python3
"""Render Supplementary Figure 2 from the held-out OG transfer scores and Figure 3 tree."""
import argparse
import json
from pathlib import Path
import sys

from Bio import Phylo
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/viz"))
import manuscript_style as S
import palette as P
from plot_main_figure3 import TREE_DIR, read_ranges
from manuscript_bootstrap import N_BOOT, SEED
from metrics import make_group_bootstrap_draws
from plot_supplementary_performance import interval

PANELS = (("donor", "macro"),
          ("superclass", "macro"),
          ("superclass", "micro"))
RANKS = (1, 2, 3)
METHODS = ("FuncPred-OG", "OG-only transfer")
COLORS = (P.plasma_middle_colors(3)[0], P.plasma_colors(1, lo=.90, hi=.90)[0])
CLADES = tuple(f"Clade {i}" for i in (1, 3, 4, 5, 6, 7))


def tree_clades(ids, tree_path, ranges_path):
    tree = Phylo.read(tree_path, "newick")
    tips = tree.get_terminals()
    by_id = {tip.name: tip for tip in tips}
    if len(by_id) != len(tips) or len(set(ids)) != len(ids) or set(ids) != set(by_id):
        raise ValueError("The Figure 3 tree must contain each held-out enzyme exactly once")
    mapping = {}
    for ancestor, _, label in read_ranges(ranges_path, tree, by_id):
        group = "Clade " + label.removeprefix("C:")
        if group not in CLADES:
            raise ValueError(f"Unknown clade in Figure 3: {label}")
        for tip in ancestor.get_terminals():
            if tip.name in mapping:
                raise ValueError(f"Overlapping clade assignments for {tip.name}")
            mapping[tip.name] = group
    return np.array([mapping.get(eid, "Unassigned") for eid in ids])


def hit_calls(held, hits):
    """Rank retained hits by decreasing identity, then increasing E-value and hit ID."""
    ids = pd.Index(held["enzyme_ids"])
    if hits.duplicated(["query", "hit"]).any() or (hits["query"] == hits.hit).any():
        raise ValueError("Duplicate or self hit in held-out evidence")
    if not np.isfinite(hits[["identity", "evalue"]]).all().all() or (hits.evalue < 0).any():
        raise ValueError("Ranking requires finite identities and finite, nonnegative E-values")
    hits = hits.sort_values(["query", "identity", "evalue", "hit"], ascending=[True, False, True, True])
    predictions = {}
    for method, table in zip(METHODS, (hits, hits[hits.og_match == 1])):
        query = ids.get_indexer(table["query"])
        target = ids.get_indexer(table.hit)
        if min(query.min(), target.min()) < 0:
            raise ValueError("Unknown enzyme ID in retained hits")
        rank = table.groupby("query", sort=False).cumcount().to_numpy() + 1
        for level in ("donor", "superclass"):
            truth = held[f"{level}_truth"]
            for k in ((1,) if level == "donor" else RANKS):
                calls = np.zeros_like(truth, dtype=bool)
                take = rank == k
                calls[query[take]] = truth[target[take]].astype(bool)
                predictions[level, method, k] = calls
    return predictions


def precision_draws(truth, calls, weights, average):
    correct = (truth * calls).sum(axis=1)
    total = calls.sum(axis=1)
    if average == "micro":
        numerator = weights @ correct
        denominator = weights @ total
    else:
        per_query = np.divide(correct, total, out=np.zeros(len(truth)), where=total > 0)
        numerator = weights @ per_query
        denominator = weights @ (total > 0)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def estimate_rows(held, groups, report, hits):
    predictions = hit_calls(held, hits)
    ids = held["enzyme_ids"]
    boot = make_group_bootstrap_draws(ids, n_boot=N_BOOT, random_state=SEED, paired=True)
    if boot.provenance["draw_digest_sha256"] != report["bootstrap"]["draw_digest_sha256"]:
        raise ValueError("Bootstrap draws differ from the original aggregate report")
    weights = np.vstack([np.ones(len(ids)), boot.weights[:, boot.group_index]])
    rows = []
    for group in ("All", *CLADES):
        mask = np.ones(len(ids), dtype=bool) if group == "All" else groups == group
        n = int(mask.sum())
        for level, average in PANELS:
            truth = held[f"{level}_truth"][mask]
            positives = truth.sum(axis=0)
            eligible = positives >= 2
            truth = truth[:, eligible]
            evaluated = truth.any(axis=1)
            truth = truth[evaluated]
            draw_weights = weights[:, mask][:, evaluated]
            for k in ((1,) if level == "donor" else RANKS):
                calls = [predictions[level, method, k][mask][:, eligible][evaluated] for method in METHODS]
                a, b = [precision_draws(truth, c, draw_weights, average) for c in calls]
                row = dict(endpoint=level, metric=f"{average}_precision_at_{k}", average=average,
                           k=k, group=group, n_enzymes=n, n_evaluated=len(truth),
                           n_labels=int(eligible.sum()), status="estimated" if np.isfinite([a[0], b[0]]).any()
                           else "no eligible calls")
                for name, c in zip(("funcpred_og", "og_only"), calls):
                    row[name + "_n_called"] = int(c.any(axis=1).sum())
                    row[name + "_label_calls"] = int(c.sum())
                    row[name + "_correct_calls"] = int((truth * c).sum())
                row["valid_draws"] = int(np.isfinite((a - b)[1:]).sum())
                for name, values in zip(("funcpred_og", "og_only", "difference"), (a, b, a - b)):
                    row[f"{name}_valid_draws"] = int(np.isfinite(values[1:]).sum())
                    ci = interval(values[0], values[1:]) if row[f"{name}_valid_draws"] else dict.fromkeys(("point", "lower", "upper"))
                    row.update({f"{name}_{key}": value for key, value in ci.items()})
                rows.append(row)
    return pd.DataFrame(rows), boot.provenance


def draw_panel(ax, frame, xlabel, *, show_groups):
    n_ranks = frame.k.nunique()
    groups = frame.drop_duplicates("group")
    ax.set(xlim=(-.03, 1.03), ylim=(len(frame) - .5, -.5), xticks=[0, .2, .4, .6, .8, 1],
           yticks=[], xlabel=xlabel)
    if show_groups:
        # Both acceptor panels share these group and hit-rank columns.
        row_pos = blended_transform_factory(ax.figure.transFigure, ax.transData)
        header_y = ax.get_position().y1 + .006
        ax.figure.text(.45 / S.PAGE[0], header_y, "Group", weight="bold")
        for i, row in enumerate(groups.itertuples()):
            center = i * n_ranks + (n_ranks - 1) / 2
            ax.text(.45 / S.PAGE[0], center, f"{row.group} ({row.n_evaluated}, {row.n_labels})",
                    transform=row_pos, va="center", weight="bold" if row.group == "All" else "normal")
        if n_ranks > 1:
            rank_x = 1.90 / S.PAGE[0]
            ax.figure.text(rank_x, header_y, "Hit rank", ha="center", weight="bold")
            for y, rank in enumerate(frame.k):
                ax.text(rank_x, y, str(rank), transform=row_pos, va="center", ha="center")
    for end in range(n_ranks, len(frame), n_ranks):
        ax.axhline(end - .5, color=P.RULE, lw=.7, zorder=0)
    S.style_axes(ax, "x")
    for y, row in enumerate(frame.itertuples()):
        if row.status != "estimated":
            ax.text(.5, y, "NE", ha="center", va="center", color=P.MUTED_INK)
            continue
        for method, color, offset in zip(("funcpred_og", "og_only"), COLORS, (-.20, .20)):
            point, low, high = [getattr(row, f"{method}_{key}") for key in ("point", "lower", "upper")]
            if not np.isfinite(point):
                ax.text(.5, y + offset, "NE", ha="center", va="center", color=color)
                continue
            gid = f"{row.endpoint}-{row.metric}-{method}-{y}"
            S.draw_interval(ax, low, point, high, y + offset, color, gid, half_height=.14)
        if row.difference_lower > 0 or row.difference_upper < 0:
            transform = ax.get_yaxis_transform()
            gid = f"{row.endpoint}-{row.metric}-paired-{y}"
            ax.plot([1.017, 1.035, 1.035, 1.017], [y-.20, y-.20, y+.20, y+.20],
                    transform=transform, clip_on=False, color=P.INK, lw=.65, gid=gid)
            ax.annotate(S.paired_ci_label(row.difference_lower, row.difference_upper),
                        xy=(1.035, y), xycoords=transform, xytext=(3, 0),
                        textcoords="offset points", va="center", ha="left",
                        annotation_clip=False, gid=gid+"-label")


def render(frame, ids, groups, output, sources, provenance):
    S.configure()
    fig = S.plt.figure(figsize=S.PAGE)
    # Page coordinates in inches, matching the label margin in Figures S5 and S6.
    layout = (
        (2.20, 8.22, 5.06, 1.72, "Donor-type macro precision (hit rank 1)"),
        (2.20, 2.54, 1.87, 4.78, "Acceptor superclass macro precision"),
        (5.29, 2.54, 1.87, 4.78, "Acceptor superclass micro precision"),
    )
    for i, ((level, average), (left, bottom, width, height, xlabel)) in enumerate(zip(PANELS, layout)):
        title_x = .45 if i < 2 else left
        top = bottom + height + .30
        letter = "ABC"[i]
        fig.text(title_x / S.PAGE[0], top / S.PAGE[1], letter, fontstyle="italic",
                 fontweight="bold", gid="panel-"+letter)
        ax = fig.add_axes([left / S.PAGE[0], bottom / S.PAGE[1], width / S.PAGE[0], height / S.PAGE[1]])
        subset = frame[(frame.endpoint == level) & (frame.average == average)]
        draw_panel(ax, subset, xlabel, show_groups=i != 2)
    fig.legend(handles=[Line2D([], [], color=color, ls="none", marker="o", markeredgecolor="white",
                               markeredgewidth=.65, markersize=4.5, label=method)
                        for method, color in zip(METHODS, COLORS)],
               loc="center right", bbox_to_anchor=(1 - .45 / S.PAGE[0], 10.32 / S.PAGE[1]),
               ncol=2, frameon=False)
    body = (
        "(A) Donor-type macro precision for the first hit. (B) Acceptor superclass macro precision "
        "and (C) micro precision for hits ranked first, second and third. "
        f"Each of {len(ids)} enzymes served once as the held-out query. OG-only transfer used aligned "
        "orthogroup members. FuncPred-OG also included hits with higher sequence identity than the least "
        "similar aligned member, or used the best hit when no member aligned. Hits were ranked by decreasing "
        "sequence identity. For equal identities, the lower E-value ranked first, with remaining ties ordered "
        "by hit identifier. Each rank was scored using only that hit’s labels. "
        "Labels required at least two positive enzymes in the group. Parentheses give the numbers of enzymes "
        "with eligible annotations and eligible labels, respectively. Among queries with an eligible annotation "
        "and a label call at that rank, macro precision averages the fraction of correct calls per query. "
        "Micro precision pools correct and total calls across those queries. Points show estimates and capped "
        f"bands give marginal 95% percentile intervals from {N_BOOT:,} enzyme bootstrap samples. "
        "Clade intervals use samples with defined precision among the resampled clade members. "
        "Brackets give paired 95% percentile intervals "
        "for FuncPred-OG minus OG-only precision when the interval excludes zero (unadjusted for multiple comparisons)."
    )
    if frame[["funcpred_og_point", "og_only_point"]].isna().any().any():
        body += " NE indicates undefined precision."
    caption = S.caption(fig, "S2", "Precision of OG-only and FuncPred-OG substrate label transfer by BAHD clade",
                        body, top=1.92)
    S.save(fig, output, {"n_enzymes": len(ids), "unassigned": ids[groups == "Unassigned"].tolist(),
                         "n_boot": N_BOOT, "bootstrap": provenance}, caption, sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-dir", type=Path, default=ROOT / "data/ml/eval/figure4_og_bootstrap")
    parser.add_argument("--tree-dir", type=Path, default=TREE_DIR / "database")
    parser.add_argument("--output", type=Path, default=S.OUT / "supplementary_figure2.pdf")
    args = parser.parse_args()
    tree, ranges = (args.tree_dir / name for name in ("figure3.itol.tree", "figure3_clade_only_labels.itol.txt"))
    stats, scores = (args.stats_dir / name for name in ("statistics.json", "held_out_scores.npz"))
    report = json.loads(stats.read_text())
    hit_path = args.stats_dir / "selected_hits.tsv"
    hits = pd.read_csv(hit_path, sep="\t")
    with np.load(scores) as held:
        ids = held["enzyme_ids"]
        if (report["n_enzymes"] != len(ids) or report["enzymes_per_draw"] != len(ids)
                or report["n_boot"] != N_BOOT or report["resampling_unit"] != "held-out enzyme"
                or any(report[k]["coverage"] != 0 for k in ("reference_search", "transfer_search"))):
            raise ValueError("Held-out scores do not match the manuscript transfer protocol")
        groups = tree_clades(ids, tree, ranges)
        with threadpool_limits(limits=1, user_api="blas"):
            frame, provenance = estimate_rows(held, groups, report, hits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prefix = args.output.with_suffix("")
    values = prefix.with_name(prefix.name + "_intervals.tsv")
    members = prefix.with_name(prefix.name + "_membership.tsv")
    frame.to_csv(values, sep="\t", index=False, na_rep="NA")
    pd.DataFrame(dict(enzyme_id=ids, clade=groups)).to_csv(members, sep="\t", index=False)
    render(frame, ids, groups, args.output, [tree, ranges, stats, scores, hit_path, values, members, Path(__file__)], provenance)


if __name__ == "__main__":
    main()
