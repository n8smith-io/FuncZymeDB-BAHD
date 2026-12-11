"""The publication workbook uses AP terminology without changing analysis data."""
import sys
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))
from manuscript_supplements import align_benchmark_language, align_supplement_language


def test_benchmark_publication_metrics_and_labels_are_idempotent():
    book = Workbook()
    book.remove(book.active)
    tables = {
        "7A_Paired_AP": [
            ("endpoint", "metric", "n_nodes", "mean_nodes_per_draw", "difference", "method_id"),
            ("superclass", "macro_aupr", 21, 20.5, .1, "original model identifier"),
            ("superclass", "micro_aupr", 21, 21, .2, "original model identifier"),
        ],
        "7B_Benchmark_estimates": [
            ("endpoint", "metric", "n_nodes", "point", "lower", "upper"),
            ("donor", "macro_aupr", 2, .9, .8, 1),
            ("donor", "precision_at_1", 2, .7, .6, .8),
            ("superclass", "macro_aupr", 21, .17, .1, .2),
            ("superclass", "micro_aupr", 21, .26, .2, .3),
            ("superclass", "precision_at_3", 21, .2, .1, .3),
            ("superclass", "recall_at_3", 21, .5, .4, .6),
            ("superclass", "hit_rate_at_3", 21, .6, .5, .7),
        ],
        "7C_Label_retention": [("endpoint", "node", "retained_draws"), ("donor", "donor::aromatic", 20000)],
        "7D_Label_support_AP": [("endpoint", "mode", "class_size", "aupr"),
                               ("superclass", "ESMC-600M logistic (L35, C=0.1)", 2, .1)],
        "7E_Label_support_trends": [("endpoints", "x_transform", "method", "slope"),
                                  ("superclass + donor", "log10(class_size)", "MMseqs2 sequence NN", .3)],
        "7G_Calculations": [("quantity", "calculation"), ("recall_at_3", "obsolete")],
    }
    for name, rows in tables.items():
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    align_benchmark_language(book)
    assert list(book["7B_Benchmark_estimates"].values) == [
        ("endpoint", "metric", "n_labels", "point", "lower", "upper"),
        ("donor type", "macro-AP", 2, .9, .8, 1),
        ("acceptor superclass", "macro-AP", 21, .17, .1, .2),
        ("acceptor superclass", "micro-AP", 21, .26, .2, .3),
    ]
    assert list(book["7A_Paired_AP"].values)[1] == (
        "acceptor superclass", "macro-AP", 21, 20.5, .1, "original model identifier")
    assert list(book["7D_Label_support_AP"].values) == [
        ("endpoint", "method", "positive_enzymes", "ap"),
        ("acceptor superclass", "ESMC-600M layer 35 LR (C=0.1)", 2, .1),
    ]
    assert list(book["7C_Label_retention"].values)[0] == ("endpoint", "label", "retained_draws")
    assert list(book["7E_Label_support_trends"].values)[1] == (
        "acceptor superclass + donor type", "log10(positive_enzymes)", "MMseqs2 NN", .3)
    assert all("recall_at_3" not in r for r in book["7G_Calculations"].values)
    first = {s.title: list(s.values) for s in book}
    align_benchmark_language(book)
    assert {s.title: list(s.values) for s in book} == first


def test_assay_compound_spelling_is_normalized_idempotently():
    book = Workbook()
    book.remove(book.active)
    for name in ("8D_Selected_panel", "8E_Donor_outcomes", "8I_Calibration"):
        book.create_sheet(name)
    tables = {
        "8F_Acceptor_outcomes": [("evidence",), ("Acetyl-isoquercitrin",)],
        "8G_Chromatograms": [("acceptor", "quantifier_mz"), ("Isoquercitin", 300.0269)],
        "8H_Assay_evidence": [
            ("product", "note"),
            ("Acetyl-isoquercitrin", "Tentative benzoyl-isoquercitrin signal"),
        ],
        "8K_Substrate_panel": [("acceptors",), ("Isoquercitin, Naringin",)],
    }
    for name, rows in tables.items():
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    align_supplement_language(book, 8)
    assert book["8F_Acceptor_outcomes"]["A2"].value == "Acetyl-isoquercetin"
    assert list(book["8G_Chromatograms"].values)[1] == ("Isoquercetin", 300.0269)
    assert list(book["8H_Assay_evidence"].values)[1] == (
        "Acetyl-isoquercetin", "Tentative benzoyl-isoquercetin signal")
    assert book["8K_Substrate_panel"]["A2"].value == "Isoquercetin, Naringin"
    first = {s.title: list(s.values) for s in book}
    align_supplement_language(book, 8)
    assert {s.title: list(s.values) for s in book} == first
