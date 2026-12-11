"""Present current supplementary tables in the format of the original manuscript files.

Files 1–6 supply their own Excel templates in scratch/Supp_File_*.xlsx. Only
presentation is taken from them. Both the initial curated tables and the
published sheet/column names are accepted so the bundle can be rebuilt.
"""
from ast import literal_eval
from collections import defaultdict
from copy import copy, deepcopy
import csv
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
import sys
from textwrap import wrap

from openpyxl import load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.views import Selection

ORIGINALS = Path(__file__).resolve().parents[2] / "scratch"
DATABASE = ORIGINALS.parent / "data/database"
sys.path.insert(0, str(ORIGINALS.parent / "code/ml"))
from candidate_review_workbook import candidate_is_common_review_option
from orthogroup_lineage import ORTHOLOGY_DB, lineage_metadata

MOSS_OLD = "Physcomitrella patens"
MOSS_NAME = "Physcomitrium patens"
MOSS_NOTE = (f"The original publications used both '{MOSS_OLD}' and '{MOSS_NAME}'. "
             f"Entries reported under either name are counted together as '{MOSS_NAME}'.")
YAM_NAME = "Dioscorea dumetorum"
YAM_NOTE = f"The correct name for this organism is '{YAM_NAME}'. The source spelling was 'Disocorea dumentorum'."

# Corresponding tabs, in the order in which they appeared in each original.
CURATED_TABS = {
    1: ("1A_Activities", "1B_Compounds", "1C_Network_edges"),
    2: ("2A_Species",),
    3: ("3_Exclusive_acceptors",),
    4: ("4A_Reference_species", "4B_Species_lineages"),
    5: ("5A_Clades", "5B_Orthogroups"),
    6: ("6A_genes_primers", "6B_tested_substrates", "6C_Solyc12g010980",
        "6D_Solyc02g093180", "6E_GRMZM2G095327", "6F_OS10G35950"),
}
COMPOUNDS = {
    "canonical_name": "COMPOUND_NAME", "pubchem_id": "CID", "inchi_key": "INCHIKEY",
    "chebi_id": "CHEBI", "smiles": "SMILES", "aromatic": "AROMATIC", "aliphatic": "ALIPHATIC",
    "compound_notes": "COMPOUND_NOTES", "verified_by": "VERIFIED_BY",
    "class_results": "NPC_class", "superclass_results": "NPC_superclass", "pathway_results": "NPC_pathway",
}
EDGES = {
    "acceptor": "superclass", "weight": "unique_compounds", "compounds": "superclass_compounds",
    "reactions": "reaction_ids", "enzymes": "enzyme_ids", "dois": "reaction_dois",
}
COUNTS = {
    "name": "Species", "phytozome14": "In_Phytozome_14", "total": "Total_Enzyme_Entries",
    "unique": "Unique_Sequence_Entries", "redundant": "Redundant_Sequence_Entries",
    "no_seq": "No_Sequence_Entries",
    "Entries_Without_Retained_BAHD_Sequence": "No_Sequence_Entries",
}
PID = {
    "n_char": "n_characterized", "pair_count_char": "pair_count_characterized",
    "mean_pid_char": "mean_pid_characterized",
}
ALIASES = {
    "1B_Compounds": COMPOUNDS, "1C_Network_edges": EDGES, "2A_Species": COUNTS,
    "5A_Clades": PID, "5B_Orthogroups": PID, "6B_tested_substrates": {"Protein": "Proten"},
}

CAPTIONS = {
    1: ("BAHD activities, compounds, and reactions. (A) Fully curated dataset of BAHD activities. "
        "(B) Reconciled BAHD compounds with synonyms, substrate and product roles, PubChem CID, InChIKey, "
        "ChEBI, SMILES, and NPClassifier annotations. VERIFIED_SMILES and SMILES_MATCH are shown when "
        "the compound name or synonym and the reported SMILES identify a matching curation record. "
        "(C) Edge list linking acceptor NPClassifier superclasses to donor substrates across characterized "
        "BAHD activities. Pathway-level assignments are marked (p)."),
    2: ("Species counts and representative sequence choices in FuncZymeDB. "
        "(A) Enzyme entries by species and Phytozome 14 membership. Unique and redundant entries "
        "are counted among sequences that passed the BAHD Pfam filter (PF02458). Entries without "
        "a retained BAHD sequence include those without a linked protein and those whose protein "
        "did not pass the filter. (B) Each row pairs an additional enzyme entry with the FASTA "
        "identifier chosen for their identical protein sequence before filtering. Rows marked "
        "‘Passed’ contribute one redundant entry each to (A)."),
    3: ("Unique acceptors associated exclusively with Phytozome 14 BAHD entries lacking a retained "
        "BAHD sequence, with corresponding enzyme-entry counts, IDs, and species. Entries without a "
        "retained BAHD sequence include entries without a linked protein and those whose protein did "
        "not pass the PF02458 filter."),
    4: ("Species used for orthogroup inference and species represented in the curated activity data, "
        "with taxonomic lineages. (A) Reference proteomes used for orthogroup inference. "
        "(B) Species represented in the reference proteomes or the curated FZ-BAHD activity data."),
    5: ("Pairwise sequence identity and functional overlap of BAHD clades (A) and orthologous groups (B). "
        "Mean identity is the fraction of identical aligned residues, averaged over unordered pairs with "
        "a reported MMseqs2 alignment. The higher identity was used when both directions were reported. "
        "Contributing and possible pair counts are given separately. Acceptor-category and donor-type overlap are mean "
        "pairwise Jaccard similarities based on the 337 unique characterized BAHD sequences and their Figure 3 annotations, from 0 (no shared annotations) to "
        "1 (identical sets). The scatterplots show characterized-enzyme identity and acceptor overlap "
        "with one point per group. P is from the two-sided t test of zero regression slope. (C) Orthogroups plotted in Figure 4C. "
        "(D) Orthogroups without a measured identity."),
    6: ("OG-guided validation: tested enzymes, primers, substrate combinations and orthology-based predictions. "
        "(A) Gene identifiers, coding sequences, and cloning primer names. "
        "(B) Tested substrate combinations, retention times, precursor and quantifier ions, and ionization "
        "modes. N.D., not detected. (C) Orthology-based substrate prediction for Solyc12g010980. "
        "(D) Solyc02g093180. (E) GRMZM2G095327. (F) OS10G35950. Predictions report FuncPred-OG "
        "MMseqs2 assignments and characterized hits for the translated coding sequences."),
    7: ("Benchmark performance and the relationship between label frequency and average precision. "
        "(A) Model-minus-baseline differences in held-out macro-AP and acceptor-superclass micro-AP "
        "under LOUGO@70, with unadjusted paired 95% percentile intervals. "
        "(B) Donor-type macro-AP and acceptor-superclass macro-AP and micro-AP estimates with marginal "
        "95% percentile intervals for Supplementary Figures 5 and 6. Both tables use 20,000 "
        "bootstrap resamples of the 52 union groups. "
        "(C) Number and fraction of bootstrap draws in which each label had both positive and negative "
        "enzymes and contributed to macro-AP. (D) Points in Supplementary Figure 8. Each row gives "
        "the positive enzyme count and held-out AP for one label and method under leave-one-union-group-out "
        "evaluation (LOUGO@70) or leave-one-enzyme-out cross-validation (LOOCV). (E) Theil–Sen slopes for AP per "
        "tenfold increase in positive count, with Spearman rank correlations between positive enzyme count "
        "and per-label AP. Fits pool donor types and acceptor superclasses within each method and evaluation. "
        "(F) Numerical checks of the bootstrap implementation against direct recalculation. "
        "(G) Definitions of benchmark metrics, paired differences and intervals."),
    8: ("FuncPred-AI predictions, enzyme selection and assay results. (A) Candidate review for "
        "orthogroups (OGs) without characterized members. The saved view applies sequence and structure "
        "quality filters and ranks candidates by their highest acceptor-superclass score. Green marks "
        "the five assayed proteins. Red marks the maize candidate replaced by wheat during ordering. "
        "(B) Candidate review for OGs with characterized members, including predicted activities and "
        "activities already recorded in each OG. Three enzymes were selected to test potential new activities. "
        "(C) Calibrated donor and acceptor scores for reference proteins. Tables A–C use the corrected reference taxonomy for OG lineages and review eligibility. "
        "(D) The eight selected enzymes and the donor and acceptor panels chosen for testing. "
        "(E) Donor-type outcomes. (F) Acceptor-superclass outcomes, including follow-up assays. "
        "Calibrated scores rank substrate labels; supported activity and prior occurrence in the OG "
        "are recorded separately. Earlier evidence calls are retained for provenance. "
        "(G) Substrates and ions for the Figure 7 chromatograms. (H) Evidence supporting the assay calls. "
        "(I) Label-specific Platt calibration parameters. (J) Coverage by species in Supplementary Figure 10. "
        "Terminal stops are removed before identical proteins are counted once per species. The stage3 columns give the final, mutually "
        "exclusive counts: characterized sequences take precedence (stage3_characterized). Among the remaining "
        "sequences, stage3_og_ai received both a website MMseqs2 hit with associated compounds and a FuncPred-AI score, "
        "stage3_og_only received only an OG annotation, stage3_ai_only received only an AI score, and "
        "stage3_unknown received neither. stage3_total sums all five categories. An AI score counts as coverage "
        "regardless of its value."),
    9: ("Taxonomic coverage and FuncPred-AI scores across plant species. (A) Species and BAHD entry "
        "counts by clade. (B) Reference species, training representation, and score summaries. "
        "(C) Permutation tests for training status and phylogenetic similarity. (D) Species-level "
        "score distributions by label. (E) Label-wise differences by training status. "
        "(F) Species-weighted cumulative score distributions. (G) Calculations and species-tree sources."),
}


def set_caption(book, number):
    """Update the Legend sheet with the caption for the supplementary file."""
    if "Legend" not in book:
        legend = book.create_sheet("Legend", 0)
        legend.sheet_format.defaultColWidth = 8.85546875
        legend.merge_cells("E7:O22")
        cell = legend["E7"]
        cell.alignment = Alignment(horizontal="left", wrap_text=True)
        cell.font = Font(name="Aptos Narrow", size=11)
    if number in CAPTIONS:
        bold = InlineFont(rFont="Aptos Narrow", sz=11, color="FF000000", b=True)
        normal = InlineFont(rFont="Aptos Narrow", sz=11, color="FF000000", b=False)
        prefix = f"Supplementary File {number}:"
        caption = CAPTIONS[number]
        # Originals 2–5 emphasize only the file label; 1 and 6 also emphasize
        # the title and panel letters. Use that multi-panel style for 7 and 8.
        if number in (1, 6, 7, 8, 9):
            title, caption = caption.split(". ", 1)
            prefix += f" {title}."
            parts = [TextBlock(bold, prefix + " (A)")]
            for part in re.split(r"(\([B-J]\))", caption.removeprefix("(A)")):
                if part:
                    parts.append(TextBlock(bold if re.fullmatch(r"\([B-J]\)", part) else normal, part))
        else:
            parts = [TextBlock(bold, prefix), TextBlock(normal, " " + caption)]
        book["Legend"]["E7"] = CellRichText(parts)
    if number in (7, 8) and "E7:O22" in {str(r) for r in book["Legend"].merged_cells.ranges}:
        book["Legend"].unmerge_cells("E7:O22")
        book["Legend"].merge_cells("E7:O35")
    legend = book["Legend"]
    book.move_sheet(legend, offset=-book.index(legend))
    book.active = legend
    for sheet in book:
        sheet.sheet_view.tabSelected = sheet is book.active


def size_columns(sheet, columns):
    """Give new fields modest widths. Keep original data-column widths elsewhere."""
    samples = list(sheet.iter_rows(min_row=1, max_row=min(sheet.max_row, 24), values_only=True))
    for col in columns:
        width = max(len(str(row[col - 1] or "")) for row in samples)
        sheet.column_dimensions[get_column_letter(col)].width = min(65, max(12, width + 2))


def style_new_sheet(sheet):
    """Apply the workbook's publication formatting to a generated sheet."""
    if sheet.freeze_panes:
        sheet.freeze_panes = None
        sheet.sheet_view.selection = [Selection()]
    sheet.auto_filter.ref = None
    for cell in sheet[1]:
        cell.style = "Normal"
    size_columns(sheet, range(1, sheet.max_column + 1))
    if sheet.title in {"Calculations", "7G_Calculations", "9G_Calculations"}:
        col = sheet.max_column
        sheet.column_dimensions[get_column_letter(col)].width = 95
        for (cell,) in sheet.iter_rows(min_row=2, min_col=col, max_col=col):
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            sheet.row_dimensions[cell.row].height = min(409, 16 * max(1, len(wrap(str(cell.value), 90))))


def update_column_labels(sheet, columns, labels):
    """Replace mapped display values in selected columns without changing other cells."""
    for header in sheet[1]:
        if header.value in columns:
            for (cell,) in sheet.iter_rows(min_row=2, min_col=header.column, max_col=header.column):
                if cell.value in labels:
                    cell.value = labels[cell.value]


def rename_headers(sheet, names):
    """Rename mapped headers and widen those columns if necessary."""
    for cell in sheet[1]:
        if cell.value in names:
            cell.value = names[cell.value]
            dim = sheet.column_dimensions[cell.column_letter]
            dim.width = max(dim.width, min(65, len(cell.value) + 2))


BENCHMARK_METRICS = {"macro_aupr": "macro-AP", "micro_aupr": "micro-AP",
                     "macro-AP": "macro-AP", "micro-AP": "micro-AP"}
BENCHMARK_CALCULATIONS = (
    ("AP", "Non-interpolated average precision (sklearn.metrics.average_precision_score) "
           "calculated from pooled held-out predictions."),
    ("macro-AP", "Unweighted mean of per-label AP for donor types or acceptor superclasses. "
                 "Within each bootstrap draw, include only labels with both positive and negative "
                 "enzymes; use the same labels for every method."),
    ("micro-AP", "Pool all evaluated enzyme–label pairs for acceptor superclasses within the "
                 "same resampled groups."),
    ("prevalence", "Positive enzyme fraction for a label; mean positive fraction across evaluable "
                   "labels for macro-AP, or positive fraction across pooled pairs for micro-AP."),
    ("group bootstrap", "20,000 resamples of 52 union groups with replacement. Each enzyme receives "
                        "a weight equal to the number of times its group is sampled. The same draws "
                        "are used for all methods and endpoints."),
    ("difference", "Model AP minus baseline AP within the same bootstrap draw, metric and endpoint."),
    ("marginal 95% interval", "2.5th and 97.5th percentiles of the metric's bootstrap distribution."),
    ("paired 95% interval", "2.5th and 97.5th percentiles of finite within-draw AP differences "
                           "(linear quantiles); unadjusted for multiple comparisons."),
    ("ci_excludes_zero", "ci_lower > 0 or ci_upper < 0."),
    ("macro-AP comparisons", "Eight models against four similarity baselines for donor type and "
                             "acceptor superclass."),
    ("micro-AP comparisons", "Eight models against four similarity baselines for acceptor superclass."),
    ("ten seeds", "For random forests and MLPs, average seed-specific AP within each draw "
                  "before subtracting baseline AP."),
    ("label support", "Number of positive enzymes per label. Theil–Sen fits use the log10 of this "
                      "count; Spearman rank correlations describe the association with per-label AP. "
                      "Fits pool both endpoints within each method and evaluation scheme. "
                      "Figure trend bands use 2,000 paired label-bootstrap draws."),
    ("method identifiers", "Method and baseline columns use display names. The method_id and "
                           "baseline_id columns preserve the original analysis registry identifiers."),
)


def align_benchmark_language(book):
    """Limit the manuscript workbook to reported AP metrics, leaving analysis TSVs intact."""
    for name in ("7A_Paired_AP", "7B_Benchmark_estimates"):
        sheet = book[name]
        metric_col = next(c.column for c in sheet[1] if c.value == "metric")
        for row in range(sheet.max_row, 1, -1):
            metric = sheet.cell(row, metric_col)
            if metric.value not in BENCHMARK_METRICS:
                sheet.delete_rows(row)
            else:
                metric.value = BENCHMARK_METRICS[metric.value]
        rename_headers(sheet, {"n_nodes": "n_labels", "mean_nodes_per_draw": "mean_labels_per_draw"})
    rename_headers(book["7C_Label_retention"], {"node": "label"})
    rename_headers(book["7D_Label_support_AP"], {"aupr": "ap", "class_size": "positive_enzymes",
                                                "mode": "method"})
    for name in ("7D_Label_support_AP", "7E_Label_support_trends"):
        update_column_labels(book[name], {"method"}, {
            "ESMC-600M logistic (L35, C=0.1)": "ESMC-600M layer 35 LR (C=0.1)",
            "ESMC-600M kNN (cosine, k=5)": "ESMC-600M layer 35 cosine kNN (k=5)",
            "ESMC-600M kNN (Euclidean, k=5)": "ESMC-600M layer 35 Euclidean kNN (k=5)",
            "Foldseek NN (lDDT)": "Foldseek NN (lDDT)",
            "Foldseek structure NN (lDDT)": "Foldseek NN (lDDT)",
            "MMseqs2 sequence NN": "MMseqs2 NN",
        })
    update_column_labels(book["7E_Label_support_trends"], {"x_transform"},
                         {"log10(class_size)": "log10(positive_enzymes)"})
    update_column_labels(book["7E_Label_support_trends"], {"endpoints"},
                         {"superclass + donor": "acceptor superclass + donor type"})
    for sheet in book:
        update_column_labels(sheet, {"endpoint"}, {"superclass": "acceptor superclass", "donor": "donor type"})
    calc = book["7G_Calculations"]
    calc.delete_rows(2, calc.max_row - 1)
    for row in BENCHMARK_CALCULATIONS:
        calc.append(row)


def align_supplement_language(book, number):
    """Apply manuscript-facing terminology without changing source IDs or measurements."""
    if number == 3:
        sheet = book.worksheets[1]
        rename_headers(sheet, {
            "Phytozome14_NoSequence_Enzyme_Entry_Count": "Phytozome14_No_Retained_BAHD_Sequence_Entry_Count",
            "Phytozome14_NoSequence_Enzyme_Entry_IDs": "Phytozome14_No_Retained_BAHD_Sequence_Entry_IDs",
            "Phytozome14_NoSequence_Species_Count": "Phytozome14_No_Retained_BAHD_Sequence_Species_Count",
            "Phytozome14_NoSequence_Species": "Phytozome14_No_Retained_BAHD_Sequence_Species",
            "Exclusive_To_Phytozome14_NoSequence_Entries": "Exclusive_To_Phytozome14_No_Retained_BAHD_Sequence_Entries",
        })
    elif number == 5 and "5C_Fig4C_measured" in book:
        rename_headers(book["5C_Fig4C_measured"], {"y": "plot_y_position"})
    elif number == 6:
        rename_headers(book["6B_tested_substrates"], {"Proten": "Protein"})
    elif number == 7:
        align_benchmark_language(book)
    elif number == 8:
        # Normalize assay display names, including product names and prose
        # notes in the externally supplied workbook. Keep source records intact.
        for name in ("8F_Acceptor_outcomes", "8G_Chromatograms", "8H_Assay_evidence", "8K_Substrate_panel"):
            if name not in book:
                continue
            for row in book[name].iter_rows():
                for cell in row:
                    if isinstance(cell.value, str):
                        normalized = re.sub(r"\b([Ii])soquercit(?:rin|in)\b", r"\1soquercetin", cell.value)
                        if normalized != cell.value:
                            cell.value = normalized
        for name in ("8D_Selected_panel", "8E_Donor_outcomes", "8F_Acceptor_outcomes"):
            sheet = book[name]
            update_column_labels(sheet, {"candidate_panel"},
                                 {"charless_og": "uncharacterized OG", "characterized_og": "characterized OG"})
            rename_headers(sheet, {"platt_probability": "calibrated_score",
                                   "counts_as_confirmed_or_probable": "supported_activity"})
        rename_headers(book["8E_Donor_outcomes"], {"superclass": "donor_type"})
        rename_headers(book["8I_Calibration"], {"node": "label"})
        update_column_labels(book["8D_Selected_panel"],
                             {f"acceptor_superclass_{i}_evidence" for i in (1, 2, 3)},
                             {"charless_OG_no_characterized_member": "uncharacterized OG",
                              "OG-known": "recorded in OG", "OG-new": "new to OG"})


def format_benchmarks(book):
    """Refresh the benchmark sheets and align their terminology with the manuscript."""
    import pandas as pd

    for name in ("Support quartiles", "Support nodes"):
        if name in book:
            del book[name]
    for old, new in (("Paired AP", "7A_Paired_AP"), ("Figure values", "7B_Benchmark_estimates"),
                     ("Node retention", "7C_Label_retention"), ("Validation", "7F_Validation"),
                     ("Calculations", "7G_Calculations")):
        if old in book:
            book[old].title = new
    figures = ORIGINALS.parent / "results/manuscript_figures"
    for index, (suffix, title) in enumerate((("points", "7D_Label_support_AP"),
                                             ("trends", "7E_Label_support_trends"))):
        if title in book:
            del book[title]
        sheet = book.create_sheet(title, book.index(book["7C_Label_retention"]) + 1 + index)
        frame = pd.read_csv(figures / f"supplementary_figure8_{suffix}.tsv", sep="\t", keep_default_na=False)
        sheet.append(list(frame.columns))
        for row in frame.itertuples(index=False, name=None):
            sheet.append(row)

    # Already-formatted workbooks can be bundled again. Keep registry IDs intact.
    labels = {"MMseqs2 sequence NN": "MMseqs2 NN", "MMseqs2 sequence NN (identity)": "MMseqs2 NN (identity)",
              "Foldseek structure NN (lDDT)": "Foldseek NN (lDDT)"}
    for sheet in book:
        update_column_labels(sheet, {"method", "baseline", "mode", "method_label", "baseline_label"}, labels)
    align_supplement_language(book, 7)


REVIEW_BOOKS = {
    "8A_Uncharacterized_OGs": "charless_og_candidate_selections.xlsx",
    "8B_Characterized_OGs": "characterized_og_candidate_selections.xlsx",
}


def restore_selection_sheets(book):
    """Restore the saved candidate-review sheets used in the published workbook."""
    directory = ORIGINALS.parent / "results/candidate_sets/characterized_og_donor_superclass_expansion"
    with (DATABASE.parent / "orthology/BAHDv8_species_lineages.tsv").open() as stream:
        reference_species = {r["FOUR_LETTER_NAME"]: r["BINOMIAL_NAME"]
                             for r in csv.DictReader(stream, delimiter="\t") if r["GENOME_DOWNLOAD"] == "Yes"}
    _, groups = lineage_metadata(json.loads(ORTHOLOGY_DB.read_text()))
    eligible = set()
    for title, filename in REVIEW_BOOKS.items():
        source = load_workbook(directory / filename)
        original, = source.worksheets
        position = book.index(book[title])
        del book[title]
        sheet = book.create_sheet(title, position)
        sheet.views = deepcopy(original.views)
        sheet.sheet_format = copy(original.sheet_format)
        sheet.sheet_properties = copy(original.sheet_properties)
        sheet.auto_filter = deepcopy(original.auto_filter)
        for dims, target in ((original.row_dimensions, sheet.row_dimensions),
                             (original.column_dimensions, sheet.column_dimensions)):
            for key, dim in dims.items():
                target[key] = copy(dim)
                target[key].parent = sheet
        header = [cell.value for cell in original[1]]
        styles = {}
        for row in original.iter_rows():
            values = dict(zip(header, (cell.value for cell in row), strict=True))
            if row[0].row > 1:
                query = values["fasta_id"]
                values.update(groups[values["orthogroup"]])
                values["species"] = reference_species[query.split("_", 1)[0]]
                if candidate_is_common_review_option(values):
                    eligible.add(query)
                if original.auto_filter.filterColumn:
                    sheet.row_dimensions[row[0].row].hidden = query not in eligible
            for cell in row:
                dest = sheet.cell(cell.row, cell.column, values[header[cell.column - 1]])
                if cell.style_id not in styles:
                    for field in ("font", "fill", "border", "alignment", "number_format", "protection"):
                        setattr(dest, field, copy(getattr(cell, field)))
                    styles[cell.style_id] = dest._style
                dest._style = styles[cell.style_id]
        source.close()
    scores = book["8C_Reference_scores"]
    columns = [cell.value for cell in scores[1]]
    query_column = columns.index("fasta_id")
    eligible_column = columns.index("eligible_for_review")
    for row in scores.iter_rows(min_row=2):
        row[eligible_column].value = row[query_column].value in eligible


def finish_analysis_book(book, number):
    """Used by both standalone analysis writers and the final manuscript bundle."""
    if "Contents" in book:
        del book["Contents"]
    if number == 7:
        format_benchmarks(book)
    if number == 8:
        restore_selection_sheets(book)
        if "8J_Species_coverage" in book:
            sheet = book["8J_Species_coverage"]
            counts = ORIGINALS.parent / "results/manuscript_figures/supplementary_figure10_counts.tsv"
            with counts.open() as stream:
                rows = csv.reader(stream, delimiter="\t")
                if next(rows) != [c.value for c in sheet[1]]:
                    raise ValueError("Supplementary File 8J header differs from the Figure S10 counts.")
                sheet.delete_rows(2, sheet.max_row - 1)
                for species, code, *values in rows:
                    sheet.append([species, code, *map(int, values)])
        if "8F_Acceptor_outcomes" in book:
            update_column_labels(book["8F_Acceptor_outcomes"], {"evidence_source"},
                                 {f"Fig_EnzyAssay.pdf, Figure 6{p}": f"Fig_EnzyAssay.pdf, Figure 7{p}"
                                  for p in "DEFGHI"})
        align_supplement_language(book, number)
    for sheet in book:
        if sheet.title != "Legend" and sheet.title not in REVIEW_BOOKS:
            style_new_sheet(sheet)
    if number != 8 or "8K_Substrate_panel" not in book:
        set_caption(book, number)


def add_compound_fields(records, curation):
    """Attach a manual check only to the same name/structure pair that was reviewed."""
    checks = defaultdict(set)
    for row in curation:
        if row["VERIFIED_SMILES"] in (None, "", "-", "NA") or not row["SMILES"]:
            continue
        for name in row["COMPOUND_NAME"].split(";"):
            checks[name.strip().casefold(), row["SMILES"].strip()].add(
                (row["VERIFIED_SMILES"], row["SMILES_MATCH"]))
    for row in records:
        names = [row["COMPOUND_NAME"], *(row["alternative_names"] or "").split(" | ")]
        smiles = (row["SMILES"] or "").strip()
        matches = set()
        for name in names:
            matches.update(checks.get((name.strip().casefold(), smiles), ()))
        row["VERIFIED_SMILES"], row["SMILES_MATCH"] = matches.pop() if len(matches) == 1 else (None, None)
        row["COMPOUND_TYPE"] = " ; ".join(
            role.upper() for role in ("donor", "acceptor", "product") if row[f"is_{role}"])


def prepare_rows(key, header, rows):
    """Map input headers and prepare data rows for the original worksheet layout."""
    names = [ALIASES.get(key, {}).get(name, name) for name in header]
    records = [dict(zip(names, row, strict=True)) for row in rows]
    if key == "1B_Compounds":
        fields = ("VERIFIED_SMILES", "SMILES_MATCH", "COMPOUND_TYPE")
        with (DATABASE / "BAHDv8_compound_data.tsv").open(newline="") as stream:
            add_compound_fields(records, csv.DictReader(stream, delimiter="\t"))
        names.extend(field for field in fields if field not in names)
    if key in {"2A_Species", "4A_Reference_species", "4B_Species_lineages"}:
        # Discard the display footer when a published workbook is used as input.
        while records and records[-1][names[0]] in (f"* {MOSS_NOTE}", f"† {YAM_NOTE}"):
            records.pop()
        if key != "2A_Species" and records and re.fullmatch(r"\d+ total species", str(records[-1][names[0]])):
            records.pop()
            if records and not any(records[-1].values()):
                records.pop()
    if key == "1C_Network_edges" and "reactions" in header:
        for row in records:
            for field in ("superclass_compounds", "reaction_ids", "reaction_dois", "enzyme_ids"):
                items = literal_eval(row[field])
                if field == "reaction_ids":
                    row["reaction_count"] = len(items)
                row[field] = ",".join(items)
        names.append("reaction_count")
        records.sort(key=lambda r: (-r["unique_compounds"], r["superclass"].lower(), r["donor"].lower()))
    if key == "4A_Reference_species":
        for row in records:
            if row["Species"] == "Disocorea_dumentorum":
                row["Species"] = YAM_NAME.replace(" ", "_")
    if key == "4B_Species_lineages":
        if "#" not in names:
            names.insert(0, "#")
        records = [r for r in records if r["BINOMIAL_NAME"] != MOSS_OLD]
        for index, row in enumerate(records, 1):
            row["#"] = index
            if row["BINOMIAL_NAME"] == "Disocorea dumentorum":
                row["BINOMIAL_NAME"] = YAM_NAME
                row["GENUS"], row["SPECIES"] = YAM_NAME.split()
    if key == "2A_Species":
        # A second bundle build reads the published table, including its summary.
        for index, row in enumerate(records):
            if row["Species"] == "Totals":
                if (index == 0 or any(records[index - 1].values()) or index + 3 != len(records)
                        or any(records[index + 1].values())
                        or not str(records[-1]["Species"]).endswith(" total species")):
                    raise ValueError("Unexpected rows around the species table footer")
                records = records[:index - 1]
                break
        for row in records:
            row["In_Phytozome_14"] = int(row["In_Phytozome_14"])
        # Earlier workbooks counted the two source names separately.
        by_species = {row["Species"]: row for row in records}
        if MOSS_OLD in by_species:
            old = by_species[MOSS_OLD]
            current = by_species[MOSS_NAME]
            for field in ("Total_Enzyme_Entries", "Unique_Sequence_Entries",
                          "Redundant_Sequence_Entries", "No_Sequence_Entries"):
                current[field] += old[field]
            records.remove(old)
            records.sort(key=lambda row: (-row["Total_Enzyme_Entries"], row["Species"]))
    return names, records


def identity_scatterplot(sheet, template, records, key):
    """Replot the original File 5 identity/Jaccard comparison on the current pairs."""
    from matplotlib.figure import Figure
    from scipy.stats import linregress

    level, group, overlap = (("Clade", "clade", "clade_acceptor_jaccard") if key == "5A_Clades"
                             else ("OG", "og", "acceptor_jaccard"))
    points = []
    for row in records:
        pair = row["mean_pid_characterized"], row[overlap]
        if any(v in (None, "", "NA") for v in pair):
            continue
        x, y = map(float, pair)
        if isfinite(x) and isfinite(y):
            points.append((x, y, row[group]))
    fig = Figure(figsize=(7.1, 5.9), layout="constrained")
    ax = fig.subplots()
    ax.set_title(f"{level} scatterplot with regression line", fontsize=12, weight="bold")
    ax.set(xlabel="Mean pairwise sequence identity (fraction)", ylabel="Acceptor Jaccard similarity")
    ax.tick_params(labelsize=9)
    for x, y, label in points:
        ax.plot(x, y, "o", ms=3.5, color="#3168B4")
        ax.annotate(label, (x, y), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6.5)
    if len({p[0] for p in points}) >= 2:
        xs, ys, _ = zip(*points)
        fit = linregress(xs, ys)
        ax.margins(x=.12, y=.16)
        ax.axline((xs[0], fit.intercept + fit.slope * xs[0]), slope=fit.slope, color="orangered",
                  linestyle="--", linewidth=1)
        summary = f"n = {len(xs)}, R = {fit.rvalue:.4f}, R² = {fit.rvalue**2:.4f}"
        if fit.stderr > 0:
            summary += f"\nt({len(xs) - 2}) = {fit.slope / fit.stderr:.3f}, P = {fit.pvalue:.4g}"
        else:
            summary += f", P = {fit.pvalue:.4g}"
        ax.text(.025, .98, summary, transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=150)
    image = Image(stream)
    # Keep the original in-sheet placement clear of any added rows or columns.
    anchor = deepcopy(template._images[0].anchor)
    if group == "clade":
        shift = max(0, sheet.max_row + 1 - anchor._from.row)
        anchor._from.row += shift
        anchor.to.row += shift
    else:
        shift = max(0, sheet.max_column - anchor._from.col)
        anchor._from.col += shift
        anchor.to.col += shift
    image.anchor = anchor
    sheet.add_image(image)


def fill_original_tab(book, template, source_book, incoming, key):
    """Populate a template worksheet with the curated values."""
    old_header = [c.value for c in template[1]]
    rows = iter(source_book[incoming].values)
    names, records = prepare_rows(key, next(rows), rows)
    # 5A has an intentional empty first column. 6C–F previously contained images only.
    order = [h for h in old_header if h in names or (h is None and key == "5A_Clades")]
    order.extend(h for h in names if h not in order)
    sheet = book.create_sheet("Replacement", book.index(template))
    sheet.sheet_format = copy(template.sheet_format)
    sheet.sheet_view.zoomScale = template.sheet_view.zoomScale
    for letter, dim in template.column_dimensions.items():
        sheet.column_dimensions[letter] = copy(dim)
        sheet.column_dimensions[letter].parent = sheet
    sheet.append(order)
    styles = {}
    for i, name in enumerate(order, 1):
        if name in old_header:
            col = old_header.index(name) + 1
            sheet.cell(1, i)._style = template.cell(1, col)._style
            if template.cell(2, col).has_style:
                styles[i] = template.cell(2, col)._style
    footnotes = {}
    for index, record in enumerate(records, 2):
        sheet.append([record.get(name) for name in order])
        for col, style in styles.items():
            sheet.cell(index, col)._style = style
        if key in {"2A_Species", "4A_Reference_species", "4B_Species_lineages"}:
            field = "BINOMIAL_NAME" if key == "4B_Species_lineages" else "Species"
            name = record[field].rstrip("*†").replace("_", " ")
            if name == YAM_NAME or (name == MOSS_NAME and key != "4A_Reference_species"):
                marker, note = ("†", YAM_NOTE) if name == YAM_NAME else ("*", MOSS_NOTE)
                footnotes[marker] = note
                fields = [field, "GENUS", "SPECIES"] if name == YAM_NAME and key == "4B_Species_lineages" else [field]
                for name_field in fields:
                    cell = sheet.cell(index, order.index(name_field) + 1)
                    cell.value = cell.value.removesuffix(marker) + marker
                    if marker == "*":
                        cell.fill = PatternFill("solid", fgColor="FFFFF2CC")
        if key in {"6A_genes_primers", "6B_tested_substrates"}:
            # Preserve the second header and the emphasis on individual assay records.
            for cell in sheet[index]:
                original = template[cell.coordinate]
                if cell.value == original.value:
                    cell._style = original._style
    if key == "2A_Species":
        sheet.cell(1, order.index("No_Sequence_Entries") + 1).value = "Entries_Without_Retained_BAHD_Sequence"
        size_columns(sheet, [order.index("No_Sequence_Entries") + 1])
        last = len(records) + 1
        sheet.cell(last + 2, 1, "Totals")
        for col in "BCDEF":
            sheet[f"{col}{last + 2}"] = f"=SUM({col}2:{col}{last})"
        sheet.cell(last + 4, 1, f"{len(records)} total species")
    elif footnotes:
        sheet.cell(sheet.max_row + 2, 1, f"{len(records)} total species")
    for marker, note in sorted(footnotes.items()):
        sheet.append([f"{marker} {note}"])
    size_columns(sheet, [i for i, h in enumerate(order, 1) if h not in old_header])
    if key in {"5A_Clades", "5B_Orthogroups"}:
        identity_scatterplot(sheet, template, records, key)
    title = template.title
    book.remove(template)
    sheet.title = title


def add_representative_choices(book):
    """Append representative-sequence records from the database to the workbook."""
    with (DATABASE / "BAHDv8.json").open() as stream:
        entries = json.load(stream)["enzymes"]
    with (DATABASE / "BAHDv8.pfam.og.json").open() as stream:
        filtered = json.load(stream)["enzymes"]
    sheet = book.create_sheet("2B_Representative_choices")
    sheet.append(["Species of additional entry", "Additional enzyme entry ID",
                  "Chosen representative FASTA ID", "PF02458 filter result"])
    rows = []
    for entry_id, entry in entries.items():
        representative = entry["fasta_id"]
        if representative in (None, "", "NA", entry_id):
            continue
        retained = filtered[entry_id]["fasta_id"]
        if retained != filtered[representative]["fasta_id"] or retained not in (representative, "NA"):
            raise ValueError(f"Inconsistent filtered sequence for {entry_id} and {representative}")
        result = "Passed" if retained == representative else "Did not pass"
        rows.append((entry["organism"], entry_id, representative, result))
    for row in sorted(rows, key=lambda row: (row[0], row[2], row[1])):
        sheet.append(row)
    style_new_sheet(sheet)


def format_supplement(number, source, destination):
    """Format one source workbook and save the result to the requested destination."""
    if number >= 7:
        book = load_workbook(source, rich_text=True)
        finish_analysis_book(book, number)
    else:
        template_path, = ORIGINALS.glob(f"Supp_File_{number}_*.xlsx")
        book = load_workbook(template_path, rich_text=True)
        source_book = load_workbook(source, read_only=True)
        try:
            formatted_tabs = set()
            for key, template in zip(CURATED_TABS[number], book.worksheets[1:], strict=True):
                title = template.title
                incoming = key if key in source_book else title
                if number == 2 and "2A_Enzyme_Entry_Counts" in source_book:
                    incoming = "2A_Enzyme_Entry_Counts"
                fill_original_tab(book, template, source_book, incoming, key)
                formatted_tabs.add(incoming)
            if number == 2:
                book[title].title = "2A_Enzyme_Entry_Counts"
                add_representative_choices(book)
            for source_tab in (() if number in (1, 2) else source_book):
                if source_tab.title in formatted_tabs or source_tab.title in {"Legend", "Contents"}:
                    continue
                sheet = book.create_sheet(source_tab.title)
                for row in source_tab.values:
                    sheet.append(row)
                style_new_sheet(sheet)
            align_supplement_language(book, number)
            set_caption(book, number)
        finally:
            source_book.close()
    book.save(destination)
    book.close()
