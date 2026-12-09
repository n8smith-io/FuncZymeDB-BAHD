from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))
import plot_unchar_species_prediction_coverage as coverage


def test_reference_labels_and_terminal_stops():
    root = Path(__file__).resolve().parents[2]
    codes, _ = coverage.load_species_mappings(root / "data/orthology/BAHDv8_species_lineages.tsv")
    assert (codes["Csat"], codes["Ljap"], codes["Osat"]) == (
        "Cucumis sativus", "Lotus japonicus", "Oryza sativa"
    )
    assert coverage.normalize_sequence(" aa*bb* ") == "AA*BB"


def test_annotation_requires_a_characterized_hit_with_activity(tmp_path):
    table = tmp_path / "website.tsv"
    table.write_text("QueryID\tSearch_Backend\tHitID\tHitAssociatedCompounds\n"
                     "Abcd_1\tMMSeqs2\toutside_hit\tsubstrate\n"
                     "Abcd_2\tMMSeqs2\t\t\n"
                     "Abcd_3\tMMSeqs2\thit\t\n")
    queries = {"Abcd_1": "A", "Abcd_2": "B", "Abcd_3": "C"}
    assert coverage.load_og_hits(table, queries, {"Abcd": "species"}) == {"species": {"A"}}
    with pytest.raises(ValueError, match="query IDs"):
        coverage.load_og_hits(table, {"Abcd_1": "A"}, {"Abcd": "species"})
