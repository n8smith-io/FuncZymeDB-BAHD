#!/usr/bin/env python3
"""
Tests for the orthology stage.

These target the decisions that are easy to get wrong and invisible when they
are wrong -- an assignment that silently falls through to a weaker hit, a
bootstrap that scores an enzyme against its own annotation, an agreement rate
computed on a denominator that quietly shrank. None of them invoke MMseqs2:
the search is a subprocess with pinned parameters, and what needs testing is
the logic wrapped around it.

Run:
python -m pytest code/tests/test_orthology.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ORTHOLOGY_DIR = REPO_ROOT / "code" / "orthology"
ML_DIR = REPO_ROOT / "code" / "ml"
PHYLO_DIR = REPO_ROOT / "code" / "phylo"
for _path in (str(ORTHOLOGY_DIR), str(ML_DIR), str(PHYLO_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import bootstrap_support as bs  # noqa: E402
import concordance as conc  # noqa: E402
import og_assignment as oa  # noqa: E402
import og_clade_analysis as ogc  # noqa: E402
import sparsity_evaluation as se  # noqa: E402
from data import LabelSpace  # noqa: E402


# -- orthogroup table ----------------------------------------------------


def write_og_table(tmp_path, rows):
    path = tmp_path / "orthogroups.tsv"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Orthogroup\tSpA\tSpB\n")
        for row in rows:
            handle.write("\t".join(row) + "\n")
    return path


def test_orthogroup_table_parses_comma_separated_cells(tmp_path):
    path = write_og_table(
        tmp_path,
        [("OG0", "a1, a2", "b1"), ("OG1", "", "b2, b3")],
    )
    table = oa.load_orthogroup_table(path)
    assert table.og_of == {
        "a1": "OG0", "a2": "OG0", "b1": "OG0", "b2": "OG1", "b3": "OG1"
    }
    assert table.n_orthogroups == 2
    assert table.summary()["largest_orthogroup"] == 3


def test_a_protein_in_two_orthogroups_is_fatal(tmp_path):
    """A partition violation means the upstream OrthoFinder export is broken.

    Picking one of the two silently would make every downstream count wrong in
    a way nothing else would surface.
    """
    path = write_og_table(tmp_path, [("OG0", "a1", ""), ("OG1", "a1", "")])
    with pytest.raises(ValueError, match="appears in both"):
        oa.load_orthogroup_table(path)


# -- assignment ----------------------------------------------------------


def hit(query, target, bits, fident=0.5):
    return oa.Hit(query=query, target=target, fident=fident, evalue=1e-50, bits=bits)


def test_best_hit_wins_and_margin_is_to_the_next_different_orthogroup():
    hits = {
        "q": [
            hit("q", "t1", 900),   # OG0
            hit("q", "t2", 880),   # OG0 as well -- must not set the margin
            hit("q", "t3", 400),   # OG1
        ]
    }
    og_of = {"t1": "OG0", "t2": "OG0", "t3": "OG1"}
    assignment = oa.assign_from_hits(hits, og_of)["q"]
    assert assignment.orthogroup == "OG0"
    assert assignment.best_hit == "t1"
    assert assignment.og_margin == 500  # 900 - 400, not 900 - 880
    assert assignment.n_competing_ogs == 1


def test_unassigned_best_hit_does_not_fall_through_to_a_weaker_hit():
    """The trap this guards against.

    Walking down the ranked list until something carries an orthogroup trades
    the best available evidence for a weaker hit that happens to be annotated,
    and the result is indistinguishable from a real assignment in the output.
    """
    hits = {"q": [hit("q", "t_unplaced", 900), hit("q", "t_placed", 200)]}
    assignment = oa.assign_from_hits(hits, {"t_placed": "OG1"})["q"]
    assert assignment.status == "best_hit_unassigned"
    assert assignment.orthogroup == oa.NA
    assert assignment.best_hit == "t_unplaced"


def test_a_query_with_no_hits_is_reported_not_dropped():
    assignments = oa.assign_from_hits({}, {"t": "OG0"}, query_ids=["q1", "q2"])
    assert set(assignments) == {"q1", "q2"}
    assert all(a.status == "no_hit" for a in assignments.values())
    assert oa.assignment_summary(assignments)["assignment_rate"] == 0.0


def test_search_params_carry_the_pinned_sensitivity():
    """MMseqs2 defaults are speed-tuned and under-recover relative to BLAST."""
    assert oa.SearchParams().sensitivity == 7.5
    assert oa.SearchParams().coverage == 0.8
    assert oa.SearchParams().without_coverage_floor().coverage is None
    assert oa.SearchParams().without_coverage_floor().sensitivity == 7.5


# -- concordance ---------------------------------------------------------


def assigned(query, og):
    return oa.Assignment(query=query, orthogroup=og, best_hit="t", status="ok")


def unassigned(query, status="no_hit"):
    return oa.Assignment(query=query, status=status)


def test_agreement_is_reported_on_both_denominators():
    left = {"a": assigned("a", "OG0"), "b": assigned("b", "OG1"),
            "c": assigned("c", "OG2")}
    right = {"a": assigned("a", "OG0"), "b": assigned("b", "OG9"),
             "c": unassigned("c")}
    summary = conc.compare(left, right, "blast", "mmseqs")["summary"]
    # Where both assigned: a and b, of which a agrees.
    assert summary["n_assigned_by_both"] == 2
    assert summary["agreement_where_both_assigned"] == 0.5
    # Over all queries c also counts against, since a one-sided assignment is
    # not agreement.
    assert summary["agreement_over_all_queries"] == round(1 / 3, 4)
    assert summary["n_disagreements"] == 2


def test_a_backend_that_assigns_less_does_not_look_better():
    """The failure mode the two denominators exist to catch.

    A backend that assigns only its easiest queries can score 100% on the
    both-assigned denominator while covering a fraction of the set.
    """
    left = {q: assigned(q, f"OG{i}") for i, q in enumerate("abcdefghij")}
    right = {"a": assigned("a", "OG0"), **{q: unassigned(q) for q in "bcdefghij"}}
    summary = conc.compare(left, right, "blast", "mmseqs")["summary"]
    assert summary["agreement_where_both_assigned"] == 1.0
    assert summary["meets_plan_bar"] is True
    assert summary["agreement_over_all_queries"] == 0.1  # the honest number
    assert summary["n_assigned_mmseqs"] == 1


def test_identity_banding_locates_where_the_disagreement_lives():
    """A bare agreement rate hides whether disagreement is benign.

    Two backends picking different near-equal hits at 40% identity is expected;
    disagreeing about a 95%-identity assignment would not be. The bands are what
    tell those apart.
    """
    reference = {
        "hi1": oa.Assignment(query="hi1", orthogroup="OG0", fident=0.95, status="ok"),
        "hi2": oa.Assignment(query="hi2", orthogroup="OG1", fident=0.92, status="ok"),
        "lo1": oa.Assignment(query="lo1", orthogroup="OG2", fident=0.41, status="ok"),
        "lo2": oa.Assignment(query="lo2", orthogroup="OG3", fident=0.33, status="ok"),
    }
    bands = conc.stratify_by_identity(
        [{"query": "lo1"}, {"query": "lo2"}], reference, "mmseqs"
    )["bands"]
    assert bands[">=90%"] == {"n_queries": 2, "n_disagreements": 0, "agreement": 1.0}
    assert bands["<50%"] == {"n_queries": 2, "n_disagreements": 2, "agreement": 0.0}
    assert bands["60-70%"]["agreement"] is None  # empty band, not 100%


def test_recovery_against_orthofinder_ignores_queries_outside_the_table():
    assignments = {"a": assigned("a", "OG0"), "b": assigned("b", "OG9"),
                   "outside": assigned("outside", "OG0")}
    truth = conc.against_truth(assignments, {"a": "OG0", "b": "OG1"})
    assert truth == {"n_evaluable": 2, "n_recovered": 1, "recovery_rate": 0.5}


# -- bootstrap -----------------------------------------------------------


def test_transfer_abstains_when_no_characterized_member_survives():
    """Abstention is a coverage failure, not a wrong answer."""
    outcome = bs.transfer_labels("e1", [], {"e1": {"L1"}}, {})
    assert outcome.abstained is True
    assert outcome.union_hit is False
    assert outcome.n_donors == 0


def test_transfer_scores_union_and_best_hit_separately():
    true_sets = {
        "target": {"L1"},
        "near": {"L2"},          # most similar, but wrong
        "far": {"L1", "L3"},     # less similar, but carries the truth
    }
    identity_to = {"target": {"near": 0.9, "far": 0.4}}
    outcome = bs.transfer_labels("target", ["near", "far"], true_sets, identity_to)
    # The union of {L2} and {L1, L3} contains L1, so the tool's displayed
    # output would have been right.
    assert outcome.union_hit is True
    # The single best-matching member would not have been.
    assert outcome.best_hit_donor == "near"
    assert outcome.best_hit_hit is False
    assert outcome.union_precision == pytest.approx(1 / 3)
    assert outcome.union_recall == 1.0


def test_a_pair_below_the_coverage_floor_ranks_below_any_measured_pair():
    """Absent identity means "below the floor", which must not read as 0.0.

    If it read as zero it would tie with a genuinely-measured 0.0 and the
    best-hit choice would depend on dict ordering.
    """
    true_sets = {"target": {"L1"}, "measured": {"L1"}, "unmeasured": {"L9"}}
    outcome = bs.transfer_labels(
        "target", ["unmeasured", "measured"], true_sets,
        {"target": {"measured": 0.0}},
    )
    assert outcome.best_hit_donor == "measured"


def test_a_lone_characterized_member_always_abstains_when_masked():
    """Masking the sole characterized member removes the only annotation donor."""
    rows, summary = bs.run_bootstrap(
        ["solo", "pair_a", "pair_b"],
        {"solo": "OG0", "pair_a": "OG1", "pair_b": "OG1"},
        {"solo": {"L1"}, "pair_a": {"L1"}, "pair_b": {"L1"}},
        {},
        n_replicates=60,
        mask_fraction=1 / 3,
        seed=1,
    )
    by_id = {row["enzyme_id"]: row for row in rows}
    # Masking the only characterized member of OG0 always leaves nothing.
    assert by_id["solo"]["coverage"] == 0.0
    assert by_id["solo"]["support_union"] is None
    # A two-member orthogroup is sometimes scorable and recovers when it is.
    assert by_id["pair_a"]["coverage"] > 0.0
    assert by_id["pair_a"]["support_union"] == 1.0
    assert summary["by_surviving_donors"]["0"]["abstention_rate"] == 1.0


def test_support_is_zero_when_the_orthogroup_carries_the_wrong_label():
    rows, _ = bs.run_bootstrap(
        ["a", "b"],
        {"a": "OG0", "b": "OG0"},
        {"a": {"L1"}, "b": {"L2"}},
        {},
        n_replicates=40,
        mask_fraction=0.5,
        seed=2,
    )
    by_id = {row["enzyme_id"]: row for row in rows}
    assert by_id["a"]["support_union"] == 0.0
    assert by_id["b"]["support_union"] == 0.0


def test_og_support_table_leaves_never_scored_orthogroups_null():
    """A never-scorable orthogroup must be shown as unsupported, not as zero."""
    rows = [
        {"enzyme_id": "solo", "orthogroup": "OG0", "n_replicates_scored": 0,
         "support_union": None, "support_best_hit": None, "mean_jaccard": None,
         "coverage": 0.0},
        {"enzyme_id": "a", "orthogroup": "OG1", "n_replicates_scored": 10,
         "support_union": 0.8, "support_best_hit": 0.6, "mean_jaccard": 0.5,
         "coverage": 1.0},
    ]
    table = {row["orthogroup"]: row for row in bs.og_support_table(rows)}
    assert table["OG0"]["support_union"] is None
    assert table["OG0"]["n_members_scored"] == 0
    assert table["OG1"]["support_union"] == 0.8


def test_occupancy_bins_break_out_the_single_member_case():
    assert bs.occupancy_bin(0) == "0"
    assert bs.occupancy_bin(1) == "1"
    assert bs.occupancy_bin(4) == "3-4"
    assert bs.occupancy_bin(500) == "10+"


def test_bootstrap_is_deterministic_under_a_fixed_seed():
    args = (
        ["a", "b", "c", "d"],
        {"a": "OG0", "b": "OG0", "c": "OG1", "d": "OG1"},
        {"a": {"L1"}, "b": {"L1"}, "c": {"L2"}, "d": {"L3"}},
        {},
    )
    first, _ = bs.run_bootstrap(*args, n_replicates=50, seed=7)
    second, _ = bs.run_bootstrap(*args, n_replicates=50, seed=7)
    assert first == second


# -- charter sparse-annotation contrast ---------------------------------


def charter_sparsity_fixture():
    ids = ["query", "same", "outside"]
    og_of = {"query": "OG0", "same": "OG0", "outside": "OG1"}
    assignments = {
        enzyme: oa.Assignment(
            query=enzyme,
            orthogroup=og_of[enzyme],
            best_hit=f"ref_{enzyme}",
            fident=0.75,
            bits=500.0,
            og_margin=100.0,
            status="ok",
        )
        for enzyme in ids
    }
    hits = {
        # The global best lies outside OG0. The same-OG donor still has a
        # measured hit and must be the bounded arm's best donor.
        "query": [hit("query", "outside", 100, 0.9), hit("query", "same", 80, 0.8)],
        "same": [hit("same", "query", 80, 0.8), hit("same", "outside", 40, 0.4)],
        "outside": [hit("outside", "query", 100, 0.9), hit("outside", "same", 40, 0.4)],
    }
    acceptor = LabelSpace(
        node_names=["class::inside", "class::outside"],
        Y=np.array([[1, 0], [1, 0], [0, 1]], dtype=np.uint8),
        levels=["class", "class"],
    )
    donor = LabelSpace(
        node_names=["aromatic", "aliphatic"],
        Y=np.array([[1, 0], [1, 0], [0, 1]], dtype=np.uint8),
        levels=["donor", "donor"],
    )
    return ids, og_of, assignments, hits, {"acceptor": acceptor, "donor": donor}


def test_exact_sequence_aliases_are_one_masking_unit_with_unioned_labels():
    acceptor = LabelSpace(
        node_names=["class::a", "class::b"],
        Y=np.array([[1, 0], [0, 1], [1, 0]], dtype=np.uint8),
        levels=["class", "class"],
    )
    donor = LabelSpace(
        node_names=["donor::aromatic", "donor::aliphatic"],
        Y=np.array([[1, 0], [0, 1], [1, 0]], dtype=np.uint8),
        levels=["donor", "donor"],
    )
    fake = SimpleNamespace(
        enzyme_ids=["alias_b", "alias_a", "unique"],
        sequences={"alias_b": "MSEQ", "alias_a": "MSEQ", "unique": "OTHER"},
        task=lambda task: acceptor if task == "acceptor" else donor,
    )
    units = se.collapse_sequence_units(fake)
    assert units.enzyme_ids == ["alias_a", "unique"]
    assert units.aliases["alias_a"] == ["alias_a", "alias_b"]
    assert units.spaces["acceptor"].Y[0].tolist() == [1, 1]
    assert units.spaces["donor"].Y[0].tolist() == [1, 1]


def test_exact_sequence_aliases_cannot_silently_map_to_different_ogs():
    ids, og_of, assignments, hits, spaces = charter_sparsity_fixture()
    fake = SimpleNamespace(
        enzyme_ids=["alias_b", "alias_a"],
        sequences={"alias_b": "MSEQ", "alias_a": "MSEQ"},
        task=lambda task: LabelSpace(
            node_names=list(spaces[task].node_names),
            Y=spaces[task].Y[:2],
            levels=list(spaces[task].levels),
        ),
    )
    units = se.collapse_sequence_units(fake)
    conflicting = {
        "alias_a": oa.Assignment(query="alias_a", orthogroup="OG0", status="ok"),
        "alias_b": oa.Assignment(query="alias_b", orthogroup="OG1", status="ok"),
    }
    with pytest.raises(ValueError, match="map to different OGs"):
        se.collapse_assignments(units, conflicting)


def test_controlled_zero_occupancy_removes_only_same_og_donors():
    ids, og_of, assignments, hits, spaces = charter_sparsity_fixture()
    result = se.simulate_occupancy(
        "0", ids, og_of, assignments, hits, spaces, n_replicates=2, seed=7
    )
    query = ids.index("query")
    assert result.n_replicates == 1
    assert not result.coverage["og_bounded"][:, query].any()
    assert result.coverage["unbounded"][:, query].all()
    # Outside-OG evidence is available to unbounded but never leaks into the
    # bounded score matrix.
    assert np.all(result.scores["acceptor"]["unbounded"][:, query, 1] == 0.9)
    assert np.all(result.scores["acceptor"]["og_bounded"][:, query] == 0.0)


def test_matched_occupancy_contrast_uses_one_hit_table_and_only_changes_eligibility():
    ids, og_of, assignments, hits, spaces = charter_sparsity_fixture()
    result = se.simulate_occupancy(
        "1", ids, og_of, assignments, hits, spaces, n_replicates=3, seed=9
    )
    query = ids.index("query")
    # The same hit contributes the identical PID score in both arms.
    assert np.all(result.scores["acceptor"]["unbounded"][:, query, 0] == 0.8)
    assert np.all(result.scores["acceptor"]["og_bounded"][:, query, 0] == 0.8)
    # Only unbounded can additionally use the outside-OG global best.
    assert np.all(result.scores["acceptor"]["unbounded"][:, query, 1] == 0.9)
    assert np.all(result.scores["acceptor"]["og_bounded"][:, query, 1] == 0.0)
    # Characterized-relay routing inherits OG1 from the same global best and
    # therefore admits that donor, without changing its score or rank.
    assert np.all(
        result.scores["acceptor"]["relay_og_bounded"][:, query, 1] == 0.9
    )
    assert np.all(
        result.scores["acceptor"]["relay_og_bounded"][:, query, 0] == 0.0
    )
    query_events = [row for row in result.events if row["enzyme_id"] == "query"]
    assert all(row["unbounded_best_donor"] == "outside" for row in query_events)
    assert all(row["bounded_best_donor"] == "same" for row in query_events)
    assert all(
        row["relay_bounded_best_donor"] == "outside" for row in query_events
    )
    assert all(row["relay_og"] == "OG1" for row in query_events)
    assert all(row["mapping_concordant"] == 0 for row in query_events)
    assert all(row["decisive_outside_global_best"] == 1 for row in query_events)


def test_global_thinning_uses_one_retained_library_for_every_query_in_a_replicate():
    ids, og_of, assignments, hits, spaces = charter_sparsity_fixture()
    result = se.simulate_occupancy(
        "global_0.67",
        ids,
        og_of,
        assignments,
        hits,
        spaces,
        n_replicates=4,
        seed=2,
        global_fraction=0.67,
    )
    for replicate in range(4):
        events = [row for row in result.events if row["replicate"] == replicate]
        assert {row["global_retained_library_size"] for row in events} == {2}
        assert {row["global_retained_fraction"] for row in events} == {0.67}


# -- percent identity aggregation ----------------------------------------


def test_pairs_are_symmetrised_by_maximum():
    """A pair's identity must not depend on which sequence was the query.

    MMseqs2 can report (a,b), (b,a), or one of them, with slightly different
    values; the maximum matches what max_identity_to_set already does.
    """
    pairs = ogc.symmetric_identities(
        {("a", "b"): 0.70, ("b", "a"): 0.72, ("c", "c"): 1.0, ("b", "c"): 0.40}
    )
    assert pairs == {("a", "b"): 0.72, ("b", "c"): 0.40}  # self-pair dropped


def test_pairs_below_the_coverage_floor_are_excluded_not_scored_zero():
    """The central semantic of the switch onto similarity.py.

    Scoring an unmeasured pair as zero would invent a measurement the aligner
    declined to make and would drag every divergent group's mean downward.
    """
    records = [("a", "AAA", True), ("b", "BBB", True), ("c", "CCC", True)]
    mean, measured, possible = ogc.mean_pairwise_pid(
        records, {("a", "b"): 0.8}  # a-c and b-c fell below the floor
    )
    assert measured == 1
    assert possible == 3          # the exclusion stays visible
    assert mean == 0.8            # not 0.8/3


def test_a_group_with_no_measurable_pair_reports_none_not_zero():
    records = [("a", "AAA", True), ("b", "BBB", True)]
    mean, measured, possible = ogc.mean_pairwise_pid(records, {})
    assert mean is None
    assert (measured, possible) == (0, 1)


def test_the_same_protein_in_both_sets_is_not_compared_with_itself():
    """A char/unchar duplicate would score a guaranteed 100% and inflate the mean."""
    records = [
        ("Atha_X", "MSEQ", True),
        ("Atha_X_ref", "MSEQ", False),   # same sequence, same species prefix
        ("Bdis_Y", "OTHER", False),
    ]
    _, _, possible = ogc.mean_pairwise_pid(records, {})
    assert possible == 2  # 3 pairs minus the self-duplicate


def test_a_singleton_group_has_no_pairs():
    assert ogc.mean_pairwise_pid([("a", "AAA", True)], {}) == (None, 0, 0)


# -- FuncPred-OG leave-one-OG-out condition ------------------------------


FUNCPRED_DIR = REPO_ROOT / "code" / "funcpred"
if str(FUNCPRED_DIR) not in sys.path:
    sys.path.insert(0, str(FUNCPRED_DIR))

import FP_OG  # noqa: E402


def og_fixture():
    return {
        "orthogroups": {
            "OG1": {"char_enz": ["q", "sib"], "unchar_enz": ["u1"]},
            "OG2": {"char_enz": ["far"], "unchar_enz": []},
        },
        "og_map": {
            "q": {"OG": "OG1"},
            "sib": {"OG": "OG1"},
            "u1": {"OG": "OG1"},
            "far": {"OG": "OG2"},
        },
    }


def test_query_og_exclusion_removes_the_whole_group_not_just_the_query():
    """The ML fold holds out the query's entire group; one arm cannot hold out less."""
    all_hits = {"q": {"query_id": "q", "hit_id": "q"}}
    exclusions = FP_OG.build_query_exclusions(all_hits, og_fixture(), None, set())
    assert exclusions.for_query("q") == frozenset({"q", "sib"})
    assert exclusions.group_for("q") == "OG1"


def test_group_map_overrides_the_orthogroup_partition():
    """cluster+orthogroup merges groups, so the map -- not the OG -- is authoritative."""
    all_hits = {"q": {"query_id": "q", "hit_id": "q"}}
    group_map = {"q": "G1", "sib": "G1", "far": "G1"}
    exclusions = FP_OG.build_query_exclusions(all_hits, og_fixture(), group_map, set())
    assert exclusions.for_query("q") == frozenset({"q", "sib", "far"})


def test_a_novel_query_inherits_the_group_of_the_sequence_that_placed_it():
    """Otherwise a query absent from the map is scored with nothing held out."""
    all_hits = {"novel": {"query_id": "novel", "hit_id": "sib"}}
    exclusions = FP_OG.build_query_exclusions(all_hits, og_fixture(), None, set())
    assert exclusions.group_for("novel") == "OG1"
    assert exclusions.for_query("novel") == frozenset({"novel", "q", "sib"})


def test_the_test_set_filter_and_the_group_exclusion_stack():
    all_hits = {"q": {"query_id": "q", "hit_id": "q"}}
    exclusions = FP_OG.build_query_exclusions(all_hits, og_fixture(), None, {"far"})
    assert exclusions.for_query("q") == frozenset({"q", "sib", "far"})
    # A query with no resolvable group still gets the global filter.
    assert exclusions.for_query("unknown") == frozenset({"far"})


def test_an_orthogroup_emptied_by_exclusion_reports_no_characterized_enzyme():
    """FuncPred-OG declining to answer is the coverage result, not a dropped row."""
    og_json = og_fixture()
    all_hits = {"q": {"query_id": "q", "hit_id": "q", "pident": "1.0",
                      "evalue": "0", "bitscore": "100"}}
    exclusions = FP_OG.build_query_exclusions(all_hits, og_json, None, set())
    rows = FP_OG.build_output_rows(
        all_hits,
        {"q": [{"query_id": "q", "hit_id": "sib", "pident": "0.9",
                "evalue": "0", "bitscore": "90"}]},
        og_json,
        {"enzymes": {}, "compounds": {}},
        "mmseqs",
        exclusions=exclusions,
    )
    assert [row["Inference_Status"] for row in rows] == ["no_characterized_enzyme_in_og"]
    assert rows[0]["Excluded_Group"] == "OG1"
    assert rows[0]["Excluded_Members"] == 2


def test_group_exclusion_does_not_touch_orthogroup_assignment():
    """The group's sequences still exist unannotated, so they still place the query."""
    og_json = og_fixture()
    hits_by_query = {"q": [{"query_id": "q", "hit_id": "q", "pident": "1.0",
                            "evalue": "0", "bitscore": "100"}]}
    top = FP_OG.select_top_hits(hits_by_query, set())
    assert top["q"]["hit_id"] == "q"
    exclusions = FP_OG.build_query_exclusions(top, og_json, None, set())
    # ...but it is barred from the characterized side.
    assert FP_OG.filter_hits_by_query(hits_by_query, exclusions) == {}


def test_self_holdout_keeps_the_orthogroup_neighbour_the_group_holdout_removes():
    """The two conditions differ by exactly one thing: is a sibling left to copy."""
    all_hits = {"q": {"query_id": "q", "hit_id": "q"}}
    self_only = FP_OG.build_query_exclusions(
        all_hits, og_fixture(), None, set(), scope="self"
    )
    grouped = FP_OG.build_query_exclusions(
        all_hits, og_fixture(), None, set(), scope="group"
    )
    assert self_only.for_query("q") == frozenset({"q"})
    assert "sib" in grouped.for_query("q")


def test_characterized_hit_threshold_uses_identity_and_retains_all_within_og_hits():
    from bahd_query import select_characterized_hits

    groups = {"a": "OG1", "b": "OG1", "c": "OG2", "d": "OG2", "e": "OG2"}
    hits = [{"hit_id": key, "pident": pid, "bitscore": 100 - i, "evalue": 0}
            for i, (key, pid) in enumerate(zip(groups, [90, 60, 80, 60, 95]))]
    assert [h["hit_id"] for h in select_characterized_hits(hits, "OG1", groups)] == ["e", "a", "c", "b"]
    assert [h["hit_id"] for h in select_characterized_hits(hits, None, groups)] == ["e"]
    assert select_characterized_hits([], "OG1", groups) == []


def test_unrestricted_fallback_breaks_identity_ties_by_evalue_then_id():
    from bahd_query import select_characterized_hits

    hits = [{"hit_id": target, "pident": pid, "bitscore": bits, "evalue": evalue}
            for target, pid, bits, evalue in [("c", 79, 120, 0), ("b", 80, 110, 1e-20),
                                              ("z", 80, 95, 1e-30), ("a", 80, 100, 1e-30)]]
    selected = select_characterized_hits(hits, "OG1", {})
    assert [hit["hit_id"] for hit in selected] == ["a"]


def test_output_marks_only_neighbors_without_a_shared_mapped_og():
    placement = {"hit_id": "u1", "pident": 1, "evalue": 0}
    hits = [{"hit_id": target, "pident": pid, "bitscore": 90, "evalue": 0}
            for target, pid in [("sib", .8), ("far", .9), ("unknown", .85)]]
    annotations = {"enzymes": {h["hit_id"]: {"common_name": "enzyme"} for h in hits}}
    rows = FP_OG.build_output_rows({"q": placement}, {"q": hits}, og_fixture(), annotations, "mmseqs")
    by_hit = {r["Characterized_Hit"]: r for r in rows}
    assert by_hit["sib"]["Characterized_Hit_Warning"] == ""
    assert by_hit["far"]["Characterized_Hit_Warning"] == "⚠ Characterized hit is outside the query OG"
    assert by_hit["unknown"]["Characterized_Hit_Warning"] == "⚠ Characterized hit has no mapped OG"
    assert [by_hit[e]["Characterized_Hit_OG_Match"] for e in ("sib", "far", "unknown")] == [1, 0, 0]


def test_figure4_masks_use_reference_placement_and_exclude_the_query():
    from figure4_og_bootstrap import transfer_masks

    ids = ["q", "within", "above", "equal", "unplaced"]
    group_of = {"q": "other", "ref": "mapped", "within": "mapped", "above": "other"}
    hits = {"q": [SimpleNamespace(target=t, fident=p, evalue=0, bits=100)
                  for t, p in [("q", 1.), ("within", .6), ("above", .8), ("equal", .6)]],
            "unplaced": [SimpleNamespace(target=t, fident=p, evalue=0, bits=100)
                         for t, p in [("equal", .7), ("above", .8)]]}
    identity, masks, queries, _ = transfer_masks(ids, hits, {"q": {"hit_id": "ref"}}, group_of)
    assert np.all(identity.diagonal() == -1)
    assert masks["OG-only transfer"][0].tolist() == [False, True, False, False, False]
    assert masks["FuncPred-OG"][0].tolist() == [False, True, True, False, False]
    assert masks["FuncPred-OG"][-1].tolist() == [False, False, True, False, False]
    assert not masks["OG-only transfer"][-1].any()
    assert queries[-1]["n_selected"] == 1
