"""Contract tests for lineage-aware, method-agnostic assay ranking."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTION_DIR = REPO_ROOT / "code" / "ml" / "prediction"
if str(PREDICTION_DIR) not in sys.path:
    sys.path.insert(0, str(PREDICTION_DIR))

import filter_unchar_funcpred_candidates as candidates  # noqa: E402
import similarity  # noqa: E402


def _prediction_rows() -> pd.DataFrame:
    common = {
        "mode_alias": "selected",
        "species": "species",
        "species_code": "sp",
        "top1_acceptor_class": "Flavonoids",
        "top3_acceptor_classes": "Flavonoids | Alkaloids | Fatty acids",
        "top3_acceptor_class_probabilities": "0.95 | 0.03 | 0.02",
        "top1_donor": "aromatic",
        "top1_donor_probability": 0.96,
    }
    return pd.DataFrame(
        [
            {**common, "fasta_id": "deep_1", "top1_acceptor_class_probability": 0.95},
            {**common, "fasta_id": "deep_2", "top1_acceptor_class_probability": 0.94},
            {**common, "fasta_id": "shallow", "top1_acceptor_class_probability": 0.97},
            {**common, "fasta_id": "has_char", "top1_acceptor_class_probability": 0.98},
        ]
    )


def test_candidate_eligibility_requires_charless_and_deep_og():
    orthology = {
        "og_map": {
            "deep_1": {"OG": "OG_deep"},
            "deep_2": {"OG": "OG_deep"},
            "shallow": {"OG": "OG_family"},
            "has_char": {"OG": "OG_characterized"},
        },
        "orthogroups": {
            "OG_deep": {
                "narrowest_common_lineage": "Viridiplantae",
                "lineages": {"clade7": ["Viridiplantae"]},
                "char_enz": [],
                "unchar_enz": ["deep_1", "deep_2"],
                "species": ["a", "b", "c"],
            },
            "OG_family": {
                "narrowest_common_lineage": "Rosaceae",
                "lineages": {"family": ["Rosaceae"]},
                "char_enz": [],
                "unchar_enz": ["shallow"],
                "species": ["a"],
            },
            "OG_characterized": {
                "narrowest_common_lineage": "Embryophytes",
                "lineages": {"clade6": ["Embryophytes"]},
                "char_enz": ["known"],
                "unchar_enz": ["has_char"],
                "species": ["a", "b"],
            },
        },
    }

    selected, counts = candidates.select_candidates(
        _prediction_rows(),
        orthology,
        {"Flavonoids": {"unique_acceptor_compounds": 2}},
        threshold=0.9,
        donor_threshold=0.9,
        include_below_threshold=False,
        min_unique_compounds=0,
        min_lineage_depth=1,
    )

    assert selected["fasta_id"].tolist() == ["deep_1", "deep_2"]
    assert set(selected["og_narrowest_common_lineage"]) == {"Viridiplantae"}
    assert set(selected["og_narrowest_common_lineage_level"]) == {"clade7"}
    assert set(selected["og_lineage_depth"]) == {7}
    assert set(selected["n_og_species"]) == {3}
    assert counts["in_og_without_characterized_members"] == 3
    assert counts["at_or_above_min_lineage_depth"] == 2


def test_ranking_puts_one_per_og_first_then_favors_lineage_depth():
    rows = pd.DataFrame(
        [
            {
                "fasta_id": "deep_second",
                "orthogroup": "OG_deep",
                "top1_acceptor_class_probability": 0.91,
                "top2_acceptor_probability": 0.80,
                "top1_donor_probability": 0.97,
                "og_lineage_depth": 7,
                "n_og_species": 8,
                "n_uncharacterized_og_members": 10,
                "closest_characterized_percent_identity": 25.0,
            },
            {
                "fasta_id": "deep_first",
                "orthogroup": "OG_deep",
                "top1_acceptor_class_probability": 0.95,
                "top2_acceptor_probability": 0.90,
                "top1_donor_probability": 0.97,
                "og_lineage_depth": 7,
                "n_og_species": 8,
                "n_uncharacterized_og_members": 10,
                "closest_characterized_percent_identity": 30.0,
            },
            {
                "fasta_id": "shallower_first",
                "orthogroup": "OG_shallow",
                "top1_acceptor_class_probability": 0.99,
                "top2_acceptor_probability": 0.50,
                "top1_donor_probability": 0.99,
                "og_lineage_depth": 2,
                "n_og_species": 3,
                "n_uncharacterized_og_members": 4,
                "closest_characterized_percent_identity": 20.0,
            },
            {
                "fasta_id": "pid_boundary",
                "orthogroup": "OG_boundary",
                "top1_acceptor_class_probability": 1.0,
                "top2_acceptor_probability": 0.10,
                "top1_donor_probability": 1.0,
                "og_lineage_depth": 8,
                "n_og_species": 20,
                "n_uncharacterized_og_members": 30,
                "closest_characterized_percent_identity": 70.0,
            },
        ]
    )

    ranked = candidates.rank_candidate_rows(
        rows,
        max_characterized_pid=70.0,
        prediction_method="accepted embedding-neighbor baseline",
        prediction_artifact_hash="abc123",
        method_complexity_tier=2,
        score_semantics="neighbor_vote_fraction",
    )

    assert ranked["fasta_id"].tolist() == [
        "deep_first",
        "shallower_first",
        "deep_second",
    ]
    assert ranked["candidate_rank"].tolist() == [1, 2, 3]
    assert ranked["within_og_rank"].tolist() == [1, 1, 2]
    assert ranked["is_top_ranked_in_og"].tolist() == [True, True, False]
    assert set(ranked["prediction_method"]) == {
        "accepted embedding-neighbor baseline"
    }
    assert set(ranked["prediction_artifact_hash"]) == {"abc123"}
    assert set(ranked["method_complexity_tier"]) == {2}
    assert "pid_boundary" not in set(ranked["fasta_id"])


def test_pinned_identity_evidence_retains_coverage_and_bitscore(monkeypatch):
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        Path(command[4]).write_text(
            "query\ttarget\t0.42\t0.91\t0.88\t321\t123.5\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(similarity.subprocess, "run", fake_run)
    evidence = similarity.pairwise_alignment_evidence(
        {"query": "AAAA"},
        {"target": "AAAT"},
        binary="/fake/mmseqs",
        threads=3,
    )

    assert evidence[("query", "target")] == {
        "identity": 0.42,
        "query_coverage": 0.91,
        "target_coverage": 0.88,
        "alignment_length": 321.0,
        "bitscore": 123.5,
    }
    command = commands[0]
    assert command[command.index("--format-output") + 1] == (
        "query,target,fident,qcov,tcov,alnlen,bits"
    )
    assert command[command.index("--threads") + 1] == "3"
