#!/usr/bin/env python3
"""
Tests for the visualization stage.

These target the palette rules that a figure cannot report on itself. A chart
with unreadable colours renders without complaint and looks fine to whoever made
it, so the guarantees -- that identity steps stay separable, that zero is held
off the ramp, that the curated category colours are loaded rather than
invented -- are asserted here instead of eyeballed.

The schematic and distribution scripts are not exercised end to end: both drive
MMseqs2 or read the pinned database, and what needs testing is the logic wrapped
around them.

Run:
python -m pytest code/tests/test_viz.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VIZ_DIR = REPO_ROOT / "code" / "viz"
ML_DIR = REPO_ROOT / "code" / "ml"
if str(VIZ_DIR) not in sys.path:
    sys.path.insert(0, str(VIZ_DIR))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import pandas as pd  # noqa: E402

from calibration_source import CalibrationStage, NodeMap, positive_slope_stage  # noqa: E402
import palette  # noqa: E402
import plot_applicability_domain as applicability  # noqa: E402
import plot_endpoint_summary as endpoint_summary  # noqa: E402
import plot_mlp_architecture_panel as mlp_panel  # noqa: E402
import plot_taxonomy_branch_coverage as branch  # noqa: E402
import plot_taxonomy_enzyme_distribution as ted  # noqa: E402
import summary_figure_stats as endpoint_stats  # noqa: E402


def test_positive_slope_stage_rebuilds_closure_on_the_induced_ontology():
    names = ["class::child", "superclass::parent", "pathway::disabled"]
    maps = {
        name: NodeMap(
            name=name,
            level=name.split("::", 1)[0],
            coef=-1.0 if name.endswith("disabled") else 1.0,
            intercept=0.0,
            fitted=True,
            n_positives=2,
            raw_min=0.0,
            raw_max=1.0,
        )
        for name in names
    }
    platt = np.array([[0.8, 0.3, 0.1], [0.2, 0.4, 0.5]])
    stage = CalibrationStage(
        task="acceptor",
        run_dir=Path("run"),
        enzyme_ids=["e1", "e2"],
        node_names=names,
        levels=["class", "superclass", "pathway"],
        Y_true=np.array([[1, 1, 1], [0, 0, 0]]),
        Y_raw=platt.copy(),
        Y_platt=platt,
        Y_rollup=platt.copy(),
        maps=maps,
        descendants={
            "class::child": set(),
            "superclass::parent": {"class::child"},
            "pathway::disabled": {"class::child", "superclass::parent"},
        },
        skeleton=[
            ("class::child", "superclass::parent"),
            ("superclass::parent", "pathway::disabled"),
        ],
        binding_edges=[],
        node_rollup={},
        ece={},
        violations={},
        n_folds=2,
    )
    restricted = positive_slope_stage(stage)
    assert restricted.node_names == names[:2]
    assert restricted.skeleton == [("class::child", "superclass::parent")]
    assert restricted.violations["violations"] == 1
    np.testing.assert_allclose(restricted.Y_rollup[:, 1], [0.8, 0.4])
    assert len(restricted.binding_edges) == 1


# -- the ramp ------------------------------------------------------------


def test_plasma_colors_span_the_ramp():
    colors = palette.plasma_colors(5)
    assert len(colors) == 5
    assert colors[0] == "#0D0887"  # plasma at 0.0
    assert colors[-1] == "#F0F921"  # plasma at 1.0
    assert all(c.startswith("#") and len(c) == 7 for c in colors)


def test_plasma_middle_colors_drops_the_endpoints():
    assert palette.plasma_middle_colors(4) == palette.plasma_colors(6)[1:-1]


def test_identity_steps_are_capped_at_the_separable_limit():
    """Five steps off plasma fail CVD separation, so asking for them raises.

    Measured worst adjacent pair at n=5: delta-E 4.4 under protanopia and 14.2
    under normal vision, against floors of 8 and 15. Returning those colours
    would produce a chart two readers in a hundred cannot decode, and nothing
    downstream would notice.
    """
    palette.plasma_middle_colors(palette.MAX_IDENTITY_STEPS)
    with pytest.raises(ValueError, match="not separable"):
        palette.plasma_middle_colors(palette.MAX_IDENTITY_STEPS + 1)
    # The reference sheets exist to show the degradation, so they can opt out.
    assert len(palette.plasma_middle_colors(6, allow_unsafe=True)) == 6


def test_zero_is_held_off_the_ramp():
    """"No measurement" must not render as "the smallest measurement"."""
    norm = palette.sequential_norm([0, 5, 80])
    assert palette.sequential_fill(0, norm) == palette.ZERO_COLOR
    assert palette.sequential_fill(80, norm) != palette.ZERO_COLOR
    assert palette.sequential_fill(float("nan"), norm) == palette.ZERO_COLOR


def test_sequential_norm_anchors_at_zero():
    """Panels of one figure must share a scale, so the floor is 0, not the min."""
    norm = palette.sequential_norm([12, 40, 81])
    assert norm.vmin == 0.0
    assert norm.vmax == 81.0


def test_sequential_norm_survives_an_empty_series():
    norm = palette.sequential_norm([])
    assert norm.vmin == 0.0 and norm.vmax == 1.0


def test_readable_ink_flips_across_the_ramp():
    """Plasma runs dark to bright, so in-mark labels have to switch colour."""
    assert palette.readable_ink("#0D0887") == "#FFFFFF"
    assert palette.readable_ink("#F0F921") == palette.INK


# -- curated category colours --------------------------------------------


def test_curated_choices_are_read_not_generated():
    pathways = palette.pathway_colors()
    superclasses = palette.superclass_colors()
    assert pathways["Terpenoids"].startswith("#")
    assert superclasses["Flavonoids"].startswith("#")
    # Unclassified is a deliberate off-ramp grey, not a searched colour.
    assert superclasses["Unclassified"].lower() == palette.UNCLASSIFIED_GREY.lower()


def test_missing_choices_file_is_fatal():
    """A silent fallback would recolour every categorical figure at once."""
    with pytest.raises(FileNotFoundError, match="tracked in git"):
        palette.load_color_choices(REPO_ROOT / "data" / "viz" / "not_here.json")


# -- evaluation figure binning -------------------------------------------


def test_applicability_histogram_grid_spans_the_full_distance_scale():
    bins = applicability.aligned_bins(1.0)
    assert bins[0] == 0.0
    assert bins[-1] == 1.0
    assert np.allclose(np.diff(bins), applicability.BIN_WIDTH)


def test_applicability_effect_sizes_are_reoriented_to_lougo_as_reference():
    """Flipping a pair must flip the interval and swap its ends together.

    The cache stores each comparison once, in a fixed condition order, and the
    panels always read "LOUGO@70 versus X". Negating the point estimate while
    leaving the interval alone would print a positive delta beside an interval
    that excludes it -- and the deployment row is exactly the one that has to be
    flipped.
    """
    payload = {
        "negligible_margin": 0.147,
        "tests": {"cosine": [
            # stored as random vs lougo: the benchmark is the harder side, so
            # the stored delta is negative and the panel's must be positive.
            {"a": "random", "b": "lougo", "cliffs_delta": -0.83,
             "delta_ci": [-0.87, -0.79], "magnitude": "large",
             "verdict": "different", "ks_p_holm": 1e-70},
            {"a": "lougo", "b": "deploy", "cliffs_delta": 0.10,
             "delta_ci": [0.04, 0.16], "magnitude": "negligible",
             "verdict": "nonzero, negligible", "ks_p_holm": 4e-3},
        ]},
    }
    flipped = applicability.effect(payload, "cosine", "random")
    assert flipped["delta"] == pytest.approx(0.83)
    assert flipped["ci"] == pytest.approx([0.79, 0.87])
    assert flipped["ci"][0] < flipped["delta"] < flipped["ci"][1]

    kept = applicability.effect(payload, "cosine", "deploy")
    assert kept["delta"] == pytest.approx(0.10)
    assert kept["ci"] == pytest.approx([0.04, 0.16])
    # The doubled "negligible, nonzero, negligible" reading is what this guards.
    assert applicability.read(kept) == "nonzero but negligible"
    assert applicability.read(flipped) == "large, different"

    with pytest.raises(KeyError):
        applicability.effect(payload, "cosine", "loogo")


def test_empirical_quantile_bins_preserve_ties_and_exclude_missing_values():
    values = np.array([1, 1, 1, 2, 2, 3, 4, 5, np.nan], dtype=float)
    bins = endpoint_stats.empirical_quantile_bins(
        values, max_bins=4, min_items=2
    )
    assigned = [index for block in bins for index in block["indices"]]
    assert sorted(assigned) == list(range(8))
    for value in np.unique(values[np.isfinite(values)]):
        memberships = {
            bin_index
            for bin_index, block in enumerate(bins)
            if any(values[index] == value for index in block["indices"])
        }
        assert len(memberships) == 1


# -- endpoint-summary panel A --------------------------------------------


def _arm_row(
    label, family, estimand,
    presentation_status=endpoint_stats.SELECTION_ELIGIBLE,
):
    return {
        "panel": "arms", "row_label": label, "family": family,
        "estimand": estimand, "presentation_status": presentation_status,
        "n_seeds": 1,
        "metric": "macro_aupr", "n": 337, "n_nodes": 2,
        "point": 0.5, "lower": 0.4, "upper": 0.6,
    }


def test_panel_a_groups_seeded_aggregates_apart_from_single_fits():
    """Same interval, different estimand, so the rows are grouped not merged."""
    df = pd.DataFrame([
        _arm_row("LR", "esmc", endpoint_stats.SINGLE_FIT),
        _arm_row("RF 10-seed", "esmc", endpoint_stats.SEED_MEAN),
        _arm_row("6B LR", "other_plm", endpoint_stats.SINGLE_FIT),
        _arm_row("MMseqs2", "transfer", endpoint_stats.SINGLE_FIT),
    ])
    slots = endpoint_summary.arm_rows(df)
    order = [text for kind, text in slots if kind == "row"]
    assert order == ["LR", "RF 10-seed", "6B LR", "MMseqs2"]
    headings = [text for kind, text in slots if kind == "head"]
    assert len(headings) == 4
    # Every data row sits under a heading, never above the first one.
    assert slots[0][0] == "head"
    # The two ESMC-600M tiers are adjacent but not merged: same colour, but the
    # single fits and the seed aggregates do not share a spread.
    assert headings[0].endswith("single fit")
    assert headings[1].endswith("ten-seed mean")


def test_surface_and_retired_arms_are_not_in_the_registry():
    """The surface representatives and the retired arm remain excluded.

    Anything sharing panel A's axes gets compared to the candidates whatever the
    caption says, so exclusion is enforced at the source rather than by colour.
    """
    drawn = {label for label, _family, _hash in endpoint_stats.RUN_ARMS}
    for banned in ("ESMC-600M nested all-layer LR",
                   "ESMC-600M L34 logistic (C=0.1)",
                   "ESMC-6B L76 logistic (C=0.1)",
                   "ESMC-6B L76 logistic (C=1.0)",
                   "ESMC-6B L75 kNN (cosine, k=10)"):
        assert banned not in drawn
    # Nor by config hash under a different display label.
    hashes = {config for _label, _family, config in endpoint_stats.RUN_ARMS}
    assert hashes.isdisjoint({"931551bf8245", "5ed0017ceadb", "9465ea61cb19",
                              "60bb997d879c", "3740e84f0c33"})


def test_exploratory_multitask_arm_is_absent_from_primary_endpoint_tiers():
    """Cross-label coupling belongs in the MLP supplement, not panel A."""
    df = pd.DataFrame([
        _arm_row("Independent MLP", "esmc", endpoint_stats.SEED_MEAN),
        _arm_row(
            endpoint_stats.EXPLORATORY_ARM_LABEL,
            "esmc",
            endpoint_stats.SEED_MEAN,
            endpoint_stats.EXPLORATORY_SENSITIVITY,
        ),
    ])
    with pytest.raises(SystemExit, match="shared-trunk"):
        endpoint_summary.arm_rows(df)
    assert endpoint_stats.EXPLORATORY_ARM_KEY not in endpoint_stats.SEEDED_ARMS


def test_primary_endpoint_registry_has_one_fixed_independent_mlp():
    mlp_keys = [key for key in endpoint_stats.SEEDED_ARMS if "-mlp-" in key]
    assert mlp_keys == [endpoint_stats.PRIMARY_MLP_ARM_KEY]
    assert endpoint_stats.PRIMARY_MLP_ARM_KEY == (
        "esmc600m-layer35-mlp-d1_w256_relu"
    )
    assert len(endpoint_stats.MLP_PANEL_ARMS) == 8


@pytest.mark.study_inputs
def test_supplementary_mlp_panel_contains_all_cells_and_shared_sensitivity():
    assert mlp_panel.PRIMARY_ARM_KEY == endpoint_stats.PRIMARY_MLP_ARM_KEY
    assert mlp_panel.SHARED_ARM_KEY == endpoint_stats.EXPLORATORY_ARM_KEY
    rows = mlp_panel.load_seed_rows(
        REPO_ROOT / "data/ml/eval/seeded_panel.json",
        REPO_ROOT / "data/ml/eval/multitask_mlp_seed_sweep.json",
    )
    assert len(rows) == 9 * 10 * 4
    assert {row["arm_key"] for row in rows} == {
        spec["key"] for spec in mlp_panel.ARM_SPECS
    }
    assert {row["seed"] for row in rows} == set(range(10))
    shared = [row for row in rows if row["arm_key"] == mlp_panel.SHARED_ARM_KEY]
    assert shared
    assert {row["selection_status"] for row in shared} == {
        "post-panel exploratory; not selection-eligible"
    }


def test_an_unclassifiable_arm_is_an_error_not_a_missing_row():
    """A silently dropped comparator is the one failure this panel cannot have."""
    df = pd.DataFrame([
        _arm_row("LR", "esmc", endpoint_stats.SINGLE_FIT),
        _arm_row("Something new", "esm3_only", endpoint_stats.SINGLE_FIT),
    ])
    with pytest.raises(SystemExit, match="Something new"):
        endpoint_summary.arm_rows(df)


def test_seeded_rows_are_labelled_as_a_seed_mean_estimand():
    """The stats writer must label the estimand; the plot keys the marker off it."""
    assert endpoint_stats.SEED_MEAN != endpoint_stats.SINGLE_FIT
    assert endpoint_summary.SEED_MEAN == endpoint_stats.SEED_MEAN
    assert endpoint_summary.SINGLE_FIT == endpoint_stats.SINGLE_FIT
    seeded_tiers = [t for t in endpoint_summary.TIERS
                    if t[2] == endpoint_stats.SEED_MEAN]
    assert seeded_tiers, "panel A has nowhere to put the ten-seed aggregates"
    # Every seeded arm in the registry is an ESMC-600M layer-35 head, which is
    # why one tier suffices; a new feature input needs a new tier.
    assert {t[1] for t in seeded_tiers} == {"esmc"}


# -- taxonomy summary ----------------------------------------------------


def _lineage(family: str, **clades: str) -> dict:
    row = {f"CLADE{i}": "NA" for i in range(1, 9)}
    row.update(clades)
    row["FAMILY"] = family
    return row


def test_deepest_clade_ignores_the_na_padding():
    """Lineages terminating above the eudicot ranks pad CLADE1..n with NA."""
    row = _lineage("Poaceae", CLADE8="Archaeplastida", CLADE7="Viridiplantae",
                   CLADE2="Monocots")
    assert ted.deepest_clade(row) == "Monocots"


def test_deepest_clade_of_a_fully_resolved_lineage():
    row = _lineage("Solanaceae", CLADE8="Archaeplastida", CLADE2="Asterids",
                   CLADE1="Lamiids")
    assert ted.deepest_clade(row) == "Lamiids"


def test_subspecies_strings_resolve_to_the_parent_binomial():
    """The lineage table is curated at species level; the database is not."""
    lineages = {"Cistus creticus": _lineage("Cistaceae", CLADE1="Malvids")}
    resolved = ted.resolve_species("Cistus creticus subsp. creticus", lineages)
    assert resolved is not None
    assert resolved["FAMILY"] == "Cistaceae"
    assert ted.resolve_species("Nicotiana tabacum", lineages) is None


def test_summarise_keeps_families_with_no_entries():
    """A clade with zero characterized entries is the point of the figure.

    Dropping it would turn "breadth with no functional evidence behind it" into
    a clade that simply does not appear, which is the opposite of the claim.
    """
    from collections import Counter

    lineages = {
        "Solanum lycopersicum": _lineage("Solanaceae", CLADE1="Lamiids"),
        "Mentha spicata": _lineage("Lamiaceae", CLADE1="Lamiids"),
        "Selaginella moellendorffii": _lineage("Selaginellaceae", CLADE4="Lycophyta"),
    }
    per_family = Counter({"Solanaceae": 9, "Lamiaceae": 2})
    records = ted.summarise(lineages, per_family, {"Solanaceae": {"Solanum lycopersicum"}})

    by_clade = {record["clade"]: record for record in records}
    assert by_clade["Lamiids"]["total"] == 11
    assert by_clade["Lamiids"]["families"] == ["Solanaceae", "Lamiaceae"]  # count order
    assert by_clade["Lycophyta"]["total"] == 0
    assert by_clade["Lycophyta"]["species_available"] == 1
    assert records[0]["clade"] == "Lamiids"  # ordered by total, descending


# -- taxonomy branch tree -------------------------------------------------


def _ranked_lineage(family: str, order: str, **clades: str) -> dict:
    row = _lineage(family, **clades)
    row["ORDER"] = order
    return row


def _tree_fixture() -> dict:
    """Three lineages that between them cover every awkward case in the table.

    Solanum is fully resolved to CLADE1; Sarcandra stops at Angiosperms, which
    is an internal node for the other two; Marchantia carries Bryophytes across
    the two CLADE columns the table pads it into.
    """
    return {
        "Solanum lycopersicum": _ranked_lineage(
            "Solanaceae", "Solanales", CLADE8="Archaeplastida",
            CLADE7="Viridiplantae", CLADE6="Embryophytes", CLADE5="Tracheophytes",
            CLADE4="Angiosperms", CLADE3="Dicots", CLADE2="Asterids",
            CLADE1="Lamiids",
        ),
        "Sarcandra glabra": _ranked_lineage(
            "Chloranthaceae", "Chloranthales", CLADE8="Archaeplastida",
            CLADE7="Viridiplantae", CLADE6="Embryophytes", CLADE5="Tracheophytes",
            CLADE4="Angiosperms",
        ),
        "Marchantia polymorpha": _ranked_lineage(
            "Marchantiaceae", "Marchantiales", CLADE8="Archaeplastida",
            CLADE7="Viridiplantae", CLADE6="Embryophytes", CLADE5="Bryophytes",
            CLADE4="Bryophytes", CLADE3="Marchantiophyta",
        ),
    }


def test_rank_is_the_source_column_not_the_depth_in_the_tree():
    """Angiosperms sits at one x whichever lineage reached it.

    This is the whole reason the figure exists: the distribution panel files a
    lineage under its deepest resolved clade, which puts Angiosperms and Lamiids
    on the same footing. Here the rank is read off the column, so a lineage that
    terminates early produces a long branch instead of a promoted tip.
    """
    fixture = _tree_fixture()
    resolved = dict(branch.lineage_steps(fixture["Solanum lycopersicum"],
                                         branch.FAMILY_RANK))
    early = dict(branch.lineage_steps(fixture["Sarcandra glabra"],
                                      branch.FAMILY_RANK))
    assert resolved["Angiosperms"] == early["Angiosperms"] == 4
    assert resolved["Lamiids"] == 7
    # The order attaches four ranks below its parent rather than one.
    assert early["Chloranthales"] == branch.ORDER_RANK
    assert "Dicots" not in early


def test_a_clade_padded_across_two_columns_is_one_node():
    steps = branch.lineage_steps(_tree_fixture()["Marchantia polymorpha"],
                                 branch.FAMILY_RANK)
    names = [name for name, _ in steps]
    assert names.count("Bryophytes") == 1
    assert dict(steps)["Bryophytes"] == 3  # held at the shallower column
    assert names[-2:] == ["Marchantiales", "Marchantiaceae"]


def test_angiosperms_is_an_internal_node_carrying_its_whole_subtree():
    from collections import Counter

    root = branch.build_tree(
        _tree_fixture(),
        Counter({"Solanum lycopersicum": 9, "Sarcandra glabra": 0}),
        branch.FAMILY_RANK,
    )
    angiosperms = root.children["Viridiplantae"].children["Embryophytes"] \
        .children["Tracheophytes"].children["Angiosperms"]
    assert not angiosperms.is_tip
    assert angiosperms.entries == 9
    # Both species count as available; only one of them is characterized.
    assert (angiosperms.sampled, angiosperms.available) == (1, 2)
    assert branch.value_of(angiosperms, "coverage") == pytest.approx(0.5)
    assert branch.value_of(angiosperms, "density") == pytest.approx(4.5)
    # An uncharacterized species still has to reach a tip, or its branch would
    # be missing from a figure that exists to show the absence.
    assert {child.name for child in angiosperms.ordered_children()} == {
        "Chloranthales", "Dicots"
    }


def test_a_rank_skipping_child_is_drawn_before_its_resolved_siblings():
    from collections import Counter

    root = branch.build_tree(_tree_fixture(), Counter(), branch.FAMILY_RANK)
    angiosperms = root.children["Viridiplantae"].children["Embryophytes"] \
        .children["Tracheophytes"].children["Angiosperms"]
    assert [child.name for child in angiosperms.ordered_children()] == [
        "Chloranthales", "Dicots"
    ]


def test_every_entry_reaches_a_tip_at_both_offered_tip_ranks():
    """The bar track only reaches tips; an entry stranded above one vanishes."""
    from collections import Counter

    counts = Counter({"Solanum lycopersicum": 9, "Sarcandra glabra": 4,
                      "Marchantia polymorpha": 1})
    for rank in branch.TIP_RANKS.values():
        root = branch.build_tree(_tree_fixture(), counts, rank)
        tips = branch.assign_positions(root)
        assert sum(tip.entries for tip in tips) == root.entries == 14


def test_branch_thickness_is_constant_in_inches_on_both_axes():
    """One thickness, converted per axis, or the blocks are not square-cornered.

    The tree's two axes are on unrelated scales -- ranks across, rows down -- so
    a thickness given in data units would be a different visual weight
    horizontally and vertically, and would drift again between the order and
    family versions, which have different row counts.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10.0, 5.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])  # exactly 10 x 5 inches
    ax.set_xlim(0, 20)      # 2 x-units per inch
    ax.set_ylim(50, 0)      # 10 y-units per inch, and inverted, as the tree is
    thick_x, thick_y = branch.thickness_in_data(ax, 0.1)
    plt.close(fig)

    assert thick_x == pytest.approx(0.2)
    assert thick_y == pytest.approx(1.0)
    # An inverted axis must not produce a negative thickness.
    assert thick_y > 0


def test_coverage_colour_is_not_rescaled_to_the_panel():
    """A fraction means the same thing in every figure that draws one."""
    norm = branch.value_norm("coverage", [0.1, 0.4])
    assert (norm.vmin, norm.vmax) == (0.0, 1.0)
    # Density has no natural ceiling, so it takes the observed one -- but on a
    # square-root ramp, or a two-species family with 31 entries flattens the rest.
    dense = branch.value_norm("density", [0.5, 2.0, 15.5])
    assert dense.vmax == pytest.approx(15.5)
    assert dense(2.0) > 2.0 / 15.5


def test_branch_share_is_global_and_dissipates_from_the_root():
    from collections import Counter

    root = branch.build_tree(
        _tree_fixture(),
        Counter({"Solanum lycopersicum": 9, "Marchantia polymorpha": 1}),
        branch.FAMILY_RANK,
    )
    assert branch.value_of(root, "share") == pytest.approx(1.0)
    marchantiales = root.children["Viridiplantae"].children["Embryophytes"] \
        .children["Bryophytes"].children["Marchantiophyta"] \
        .children["Marchantiales"]
    assert branch.value_of(marchantiales, "share") == pytest.approx(0.1)
    norm = branch.value_norm("share", [0.1, 1.0])
    assert (norm.vmin, norm.vmax) == (0.0, 1.0)


def test_the_two_tip_ranks_are_the_same_tree():
    """Collapsing family tips to order tips must not restate the claim.

    The figure is drawn at order tips; the family version is the same tree with
    one more rank. If the shared nodes disagreed, the two would be different
    figures wearing one caption.
    """
    from collections import Counter

    counts = Counter({"Solanum lycopersicum": 9, "Sarcandra glabra": 4,
                      "Marchantia polymorpha": 1})

    def totals(rank):
        root = branch.build_tree(_tree_fixture(), counts, rank)
        seen = {}

        def visit(node, key):
            seen[key] = (node.rank, node.entries, node.sampled, node.available)
            for child in node.ordered_children():
                visit(child, key + (child.name,))

        visit(root, (root.name,))
        return seen

    by_family = totals(branch.FAMILY_RANK)
    by_order = totals(branch.ORDER_RANK)
    assert set(by_order) < set(by_family)
    assert all(by_order[key] == by_family[key] for key in by_order)
    # The only nodes the family tree adds are families.
    assert {by_family[key][0] for key in set(by_family) - set(by_order)} == {
        branch.FAMILY_RANK
    }


def test_the_family_split_behind_an_order_tip_is_reported():
    """An order tip that is really one family has to be able to say so."""
    from collections import Counter

    split = branch.family_split(
        _tree_fixture(),
        Counter({"Solanum lycopersicum": 9, "Sarcandra glabra": 4}),
    )
    assert split["Solanales"] == Counter({"Solanaceae": 9})
    assert split["Chloranthales"]["Chloranthaceae"] == 4
    # A family with no entry still appears, at zero: that is the absence.
    assert split["Marchantiales"]["Marchantiaceae"] == 0


def test_species_are_classified_by_which_side_of_a_transfer_they_stand_on():
    """`GENOME_DOWNLOAD` is the reference-proteome test the OG builder uses."""
    reference = {"GENOME_DOWNLOAD": "Yes"}
    absent = {"GENOME_DOWNLOAD": "NA"}
    assert branch.classify_species(reference, True) == branch.BOTH
    assert branch.classify_species(absent, True) == branch.CHARACTERIZED
    assert branch.classify_species(reference, False) == branch.REFERENCE
    # Neither a genome to search nor an entry to search with: no evidence at all,
    # and in the real table these are stale synonyms inflating the denominator.
    assert branch.classify_species(absent, False) == branch.NEITHER
    # The column is read case- and whitespace-insensitively, as the OG builder
    # reads it; a stray " yes" must not silently drop a proteome.
    assert branch.classify_species({"GENOME_DOWNLOAD": " yes "}, False) == branch.REFERENCE
    assert branch.classify_species({}, False) == branch.NEITHER


def test_species_classes_accumulate_up_the_tree_and_sum_to_the_species_count():
    from collections import Counter

    fixture = _tree_fixture()
    fixture["Solanum lycopersicum"]["GENOME_DOWNLOAD"] = "Yes"
    fixture["Sarcandra glabra"]["GENOME_DOWNLOAD"] = "Yes"
    fixture["Marchantia polymorpha"]["GENOME_DOWNLOAD"] = "NA"

    root = branch.build_tree(
        fixture, Counter({"Solanum lycopersicum": 9, "Marchantia polymorpha": 1}),
        branch.FAMILY_RANK,
    )
    assert root.species[branch.BOTH] == 1          # Solanum: entry + genome
    assert root.species[branch.CHARACTERIZED] == 1  # Marchantia: entry only
    assert root.species[branch.REFERENCE] == 1      # Sarcandra: genome only
    assert sum(root.species.values()) == root.available == 3
    # And the counts are subtree sums, not root-only bookkeeping.
    angiosperms = root.children["Viridiplantae"].children["Embryophytes"] \
        .children["Tracheophytes"].children["Angiosperms"]
    assert sum(angiosperms.species.values()) == angiosperms.available == 2
    assert angiosperms.species[branch.CHARACTERIZED] == 0
