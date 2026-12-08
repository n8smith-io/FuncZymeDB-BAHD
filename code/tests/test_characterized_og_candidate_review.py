"""Verify the characterized-OG review table and workbook formatting."""

import csv
import sys
from zipfile import ZipFile
from pathlib import Path

import pytest
from xml.etree import ElementTree as ET


ML_DIR = Path(__file__).resolve().parents[2] / "code" / "ml"
sys.path.insert(0, str(ML_DIR))

from candidate_review_workbook import (  # noqa: E402
    candidate_is_common_review_option,
    ordered_decision_rows,
    write_decision_workbook,
)
from export_characterized_og_candidate_review import (  # noqa: E402
    COLUMNS,
    CHARLESS_REVIEW_COLUMNS,
    assign_review_ranks,
)


def test_review_ranks_match_charless_table_contract():
    rows = [
        {
            "fasta_id": "og1_lower",
            "orthogroup": "OG1",
            "predicted_acceptor_superclass_1": "Flavonoids",
            "predicted_acceptor_superclass_1_score": "0.7",
        },
        {
            "fasta_id": "og1_higher",
            "orthogroup": "OG1",
            "predicted_acceptor_superclass_1": "Phenolic acids",
            "predicted_acceptor_superclass_1_score": "0.9",
        },
        {
            "fasta_id": "og2_highest_flavonoid",
            "orthogroup": "OG2",
            "predicted_acceptor_superclass_1": "Flavonoids",
            "predicted_acceptor_superclass_1_score": "0.8",
        },
    ]
    assign_review_ranks(rows)
    by_id = {row["fasta_id"]: row for row in rows}
    assert by_id["og1_higher"]["rank_within_og"] == 1
    assert by_id["og1_lower"]["rank_within_og"] == 2
    assert by_id["og2_highest_flavonoid"]["superclass_group_rank"] == 1
    assert by_id["og1_lower"]["superclass_group_rank"] == 2
    assert [row["fasta_id"] for row in rows] == [
        "og2_highest_flavonoid", "og1_lower", "og1_higher"
    ]


def test_char_og_sheet_keeps_locked_charless_columns_as_exact_prefix():
    assert COLUMNS[:len(CHARLESS_REVIEW_COLUMNS)] == CHARLESS_REVIEW_COLUMNS
    assert len(COLUMNS) > len(CHARLESS_REVIEW_COLUMNS)


def test_common_decision_view_uses_locked_filters_and_score_order():
    rows = [
        {"fasta_id": "low", "core_95pct_qc_pass": "1", "og_lineage_depth": "2",
         "predicted_acceptor_superclass_1_score": "0.2"},
        {"fasta_id": "high", "core_95pct_qc_pass": "1", "og_lineage_depth": "0",
         "predicted_acceptor_superclass_1_score": "0.9"},
        {"fasta_id": "failed", "core_95pct_qc_pass": "0", "og_lineage_depth": "4",
         "predicted_acceptor_superclass_1_score": "0.99"},
    ]
    assert candidate_is_common_review_option(rows[0])
    assert not candidate_is_common_review_option(rows[2])
    assert [row["fasta_id"] for row in ordered_decision_rows(rows)] == [
        "failed", "high", "low"
    ]


@pytest.mark.study_inputs
def test_generated_workbook_has_locked_filter_and_sort_state(tmp_path):
    row = {column: "" for column in COLUMNS}
    row.update({
        "fasta_id": "candidate",
        "og_lineage_depth": "3",
        "predicted_acceptor_superclass_1_score": "0.75",
        "core_95pct_qc_pass": "1",
    })
    output = tmp_path / "review.xlsx"
    template = (
        Path(__file__).resolve().parents[2]
        / "results/candidate_sets/characterized_og_donor_superclass_expansion"
        / "charless_og_candidate_selections.xlsx"
    )
    audit = write_decision_workbook(
        output,
        template_path=template,
        sheet_name="char_og_candidate_review",
        columns=COLUMNS,
        rows=[row],
    )
    assert audit["eligible_rows"] == 1
    with ZipFile(output) as workbook:
        assert workbook.testzip() is None
        root = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    auto_filter = root.find("m:autoFilter", namespace)
    assert auto_filter is not None
    assert auto_filter.find("m:sortState/m:sortCondition", namespace).get(
        "descending"
    ) == "1"
