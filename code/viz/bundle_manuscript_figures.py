"""Rebuild results/manuscript_figs_files.zip with the fz environment.

Use the curated supplementary tables in scratch/revised_supplements as inputs.
Apply the original manuscript workbook layouts before packaging the tables.
"""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
from matplotlib.textpath import TextPath
from manuscript_supplements import format_supplement

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "manuscript_figures"
SUPPLEMENTS = ROOT / "scratch/revised_supplements"
COVER = "supplementary_figures_cover_page.pdf"
BUNDLE = "manuscript_figs_files.zip"
MAIN = {
    1: "BAHD_counts",
    2: "BAHD_reactions",
    3: "BAHD_tree",
    4: "BAHD_OGs",
    5: "homology_guard",
    6: "model_eval",
    7: "FP-AI",
}
SUPP = {
    1: "shared_labels",
    2: "transfer_performance_by_clade",
    3: "feature_separation",
    4: "kNN_neighborhood_sensitivity",
    5: "donor_type_model_comparison",
    6: "acceptor_superclass_model_comparison",
    7: "lougo70_superclass_scores",
    8: "label_support_vs_performance",
    9: "embedding_layer_and_regularization",
    10: "prediction_coverage_by_species",
    11: "BAHD_tree_assayed_enzymes",
}


def cover_page(destination):
    titles = []
    for number in SUPP:
        pdf = FIGURES / f"supplementary_figure{number}.pdf"
        page = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True)
        match = re.search(rf"Supplementary Figure {number}:\s+.*?\.(?=\s|$)", page, re.S)
        if not match:
            raise ValueError(f"Missing title in {pdf}")
        titles.append(" ".join(match.group().split()))
    fig = plt.figure(figsize=(8.5, 11))
    max_width = max(TextPath((0, 0), line, size=10).get_extents().width for line in titles)
    size = min(10, 10 * 540 / max_width)
    for index, line in enumerate(titles):
        fig.text(36 / 612, (744 - index * 24) / 792, line, fontsize=size)
    fig.savefig(destination)
    plt.close(fig)
    extracted = subprocess.check_output(["pdftotext", "-layout", destination, "-"], text=True)
    if [s.strip() for s in extracted.splitlines() if s.strip()] != titles:
        raise ValueError("Cover titles did not round-trip as individual lines")


def write_bundle(archive, cover, books):
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
        for number, name in MAIN.items():
            out.write(FIGURES / f"figure{number}.pdf", f"figs/fig{number}_{name}.pdf")
        for number, name in SUPP.items():
            out.write(FIGURES / f"supplementary_figure{number}.pdf",
                      f"supp_figs/supp_fig{number}_{name}.pdf")
        out.write(cover, f"supp_figs/{COVER}")
        for book in books:
            out.write(book, f"supp_files/{book.name}")
    with ZipFile(archive) as out:
        if out.testzip() is not None:
            raise ValueError("Archive integrity check failed")


def main():
    books = []
    for i in range(1, 9):
        book, = SUPPLEMENTS.glob(f"Supp_File_{i}_*.xlsx")
        books.append(book)
    with TemporaryDirectory(dir=RESULTS) as temp:
        stage = Path(temp)
        cover_page(stage / COVER)
        for number, book in enumerate(books, 1):
            print(f"Formatting {book.name}", flush=True)
            format_supplement(number, book, stage / book.name)
        archive = stage / BUNDLE
        write_bundle(archive, stage / COVER, [stage / book.name for book in books])
        for book in books:
            (stage / book.name).replace(book)
        (stage / COVER).replace(FIGURES / COVER)
        archive.replace(RESULTS / archive.name)


if __name__ == "__main__":
    main()
