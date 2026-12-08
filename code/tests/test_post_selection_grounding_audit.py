"""Verify consistency of the saved model and candidate-review provenance."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code/ml"))

import post_selection_grounding_audit as audit  # noqa: E402


def test_shared_ground_requires_complete_matching_records() -> None:
    base = {
        "complete": True,
        "database_sha256": "db",
        "n_enzymes": 337,
        "fold_hash": "fold",
        "n_groups": 52,
        "eligible_acceptor_nodes": 65,
        "eligible_donor_nodes": 2,
    }
    matched = audit.shared_ground([base, dict(base)])
    assert matched["all_arms_complete"]
    assert matched["all_complete_arms_match"]

    incomplete = audit.shared_ground([base, {**base, "complete": False}])
    assert not incomplete["all_arms_complete"]

    mismatched = audit.shared_ground(
        [base, {**base, "eligible_acceptor_nodes": 62}]
    )
    assert not mismatched["all_complete_arms_match"]


@pytest.mark.study_inputs
def test_charless_freeze_is_still_five_distinct_orthogroups() -> None:
    record = audit.freeze_record()
    assert record["complete"]
    assert record["selection_count"] == 5
    assert len(record["ordered_fasta_ids"]) == 5
    assert len(set(record["orthogroups"])) == 5
    assert record["post_selection_substitution"]["orthogroup_preserved"]
