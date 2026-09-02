"""Write candidate-review TSV rows as an auditable Excel decision sheet.

The locked charless-OG workbook is the visual template and the scientific
decision contract: retain core-95%-QC rows with nonnegative lineage depth and
review them by descending top-superclass score.  Arm-specific evidence may be
appended after the shared columns, but it must not silently change that common
eligibility and ordering rule.

This module writes the small OOXML subset used by the review workbook directly
so candidate export does not add a spreadsheet-library dependency to ``fz``.
Styles and theme assets are copied from the locked workbook.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
ET.register_namespace("", MAIN_NS)
ET.register_namespace("r", REL_NS)

NUMERIC = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$")


def candidate_is_common_review_option(row: Mapping[str, object]) -> bool:
    """Return the eligibility rule shared with the locked charless-OG sheet."""
    try:
        return int(float(str(row.get("core_95pct_qc_pass", "")))) == 1 and float(
            str(row.get("og_lineage_depth", ""))
        ) >= 0
    except (TypeError, ValueError):
        return False


def decision_score_sort_key(row: Mapping[str, object]) -> tuple[float, str]:
    """Descending top-superclass score with a deterministic ID tie break."""
    try:
        score = float(str(row.get("predicted_acceptor_superclass_1_score", "")))
    except (TypeError, ValueError):
        score = float("-inf")
    return (-score, str(row.get("fasta_id", "")))


def ordered_decision_rows(rows: Iterable[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Return the common saved decision-sheet view order."""
    return sorted(rows, key=decision_score_sort_key)


def excel_column(index: int) -> str:
    """Convert a one-based column number to its Excel column label."""
    if index < 1:
        raise ValueError("Excel columns are one-based.")
    label = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(65 + remainder) + label
    return label


def _shared_string_table(
    columns: Sequence[str], rows: Sequence[Mapping[str, object]]
) -> tuple[list[str], dict[str, int], int]:
    strings: list[str] = []
    indexes: dict[str, int] = {}
    count = 0

    def add(value: str) -> None:
        nonlocal count
        count += 1
        if value not in indexes:
            indexes[value] = len(strings)
            strings.append(value)

    for column in columns:
        add(column)
    for row in rows:
        for column in columns:
            value = str(row.get(column, ""))
            if value and not NUMERIC.fullmatch(value):
                add(value)
    return strings, indexes, count


def _shared_strings_xml(strings: Sequence[str], count: int) -> bytes:
    root = ET.Element(
        f"{{{MAIN_NS}}}sst", count=str(count), uniqueCount=str(len(strings))
    )
    for value in strings:
        item = ET.SubElement(root, f"{{{MAIN_NS}}}si")
        text = ET.SubElement(item, f"{{{MAIN_NS}}}t")
        if value[:1].isspace() or value[-1:].isspace():
            text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        text.text = value
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _cell(
    parent: ET.Element,
    *,
    reference: str,
    value: str,
    string_indexes: Mapping[str, int],
) -> None:
    if not value:
        return
    attributes = {"r": reference}
    if not NUMERIC.fullmatch(value):
        attributes["t"] = "s"
    cell = ET.SubElement(parent, f"{{{MAIN_NS}}}c", attributes)
    stored = ET.SubElement(cell, f"{{{MAIN_NS}}}v")
    stored.text = str(string_indexes[value]) if attributes.get("t") == "s" else value


def _worksheet_xml(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    string_indexes: Mapping[str, int],
) -> tuple[bytes, dict[str, object]]:
    last_column = excel_column(len(columns))
    last_row = len(rows) + 1
    data_range = f"A1:{last_column}{last_row}"
    root = ET.Element(f"{{{MAIN_NS}}}worksheet")
    ET.SubElement(root, f"{{{MAIN_NS}}}dimension", ref=data_range)
    views = ET.SubElement(root, f"{{{MAIN_NS}}}sheetViews")
    view = ET.SubElement(
        views,
        f"{{{MAIN_NS}}}sheetView",
        tabSelected="1",
        zoomScale="90",
        zoomScaleNormal="90",
        workbookViewId="0",
    )
    ET.SubElement(view, f"{{{MAIN_NS}}}selection", activeCell="A2", sqref="A2")
    ET.SubElement(
        root,
        f"{{{MAIN_NS}}}sheetFormatPr",
        baseColWidth="10",
        defaultColWidth="11",
        defaultRowHeight="16",
    )
    widths = ET.SubElement(root, f"{{{MAIN_NS}}}cols")
    for index, width in ((1, 30.832), (2, 18.664), (12, 7.664), (21, 27.332)):
        if index <= len(columns):
            ET.SubElement(
                widths,
                f"{{{MAIN_NS}}}col",
                min=str(index),
                max=str(index),
                width=str(width),
                customWidth="1",
            )
    data = ET.SubElement(root, f"{{{MAIN_NS}}}sheetData")
    header = ET.SubElement(data, f"{{{MAIN_NS}}}row", r="1")
    for index, column in enumerate(columns, start=1):
        _cell(
            header,
            reference=f"{excel_column(index)}1",
            value=column,
            string_indexes=string_indexes,
        )

    hidden_rows = 0
    for row_number, row in enumerate(rows, start=2):
        eligible = candidate_is_common_review_option(row)
        attributes = {"r": str(row_number)}
        if not eligible:
            attributes["hidden"] = "1"
            hidden_rows += 1
        element = ET.SubElement(data, f"{{{MAIN_NS}}}row", attributes)
        for column_index, column in enumerate(columns, start=1):
            _cell(
                element,
                reference=f"{excel_column(column_index)}{row_number}",
                value=str(row.get(column, "")),
                string_indexes=string_indexes,
            )

    filters = ET.SubElement(root, f"{{{MAIN_NS}}}autoFilter", ref=data_range)
    depth_index = columns.index("og_lineage_depth")
    depth_values = sorted(
        {
            int(float(str(row["og_lineage_depth"])))
            for row in rows
            if candidate_is_common_review_option(row)
        }
    )
    depth_column = ET.SubElement(
        filters, f"{{{MAIN_NS}}}filterColumn", colId=str(depth_index)
    )
    depth_filters = ET.SubElement(depth_column, f"{{{MAIN_NS}}}filters")
    for value in depth_values:
        ET.SubElement(depth_filters, f"{{{MAIN_NS}}}filter", val=str(value))

    core_index = columns.index("core_95pct_qc_pass")
    core_column = ET.SubElement(
        filters, f"{{{MAIN_NS}}}filterColumn", colId=str(core_index)
    )
    core_filters = ET.SubElement(core_column, f"{{{MAIN_NS}}}filters")
    ET.SubElement(core_filters, f"{{{MAIN_NS}}}filter", val="1")

    sort = ET.SubElement(filters, f"{{{MAIN_NS}}}sortState", ref=data_range)
    score_column = excel_column(
        columns.index("predicted_acceptor_superclass_1_score") + 1
    )
    ET.SubElement(
        sort,
        f"{{{MAIN_NS}}}sortCondition",
        descending="1",
        ref=f"{score_column}2:{score_column}{last_row}",
    )
    audit = {
        "filter_range": data_range,
        "og_lineage_depth_filter_values": depth_values,
        "core_95pct_qc_pass_filter_values": [1],
        "sort_column": "predicted_acceptor_superclass_1_score",
        "sort_direction": "descending",
        "eligible_rows": len(rows) - hidden_rows,
        "filtered_out_rows": hidden_rows,
    }
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), audit


def _workbook_xml(sheet_name: str, data_range: str) -> bytes:
    root = ET.Element(f"{{{MAIN_NS}}}workbook")
    views = ET.SubElement(root, f"{{{MAIN_NS}}}bookViews")
    ET.SubElement(views, f"{{{MAIN_NS}}}workbookView")
    sheets = ET.SubElement(root, f"{{{MAIN_NS}}}sheets")
    ET.SubElement(
        sheets,
        f"{{{MAIN_NS}}}sheet",
        name=sheet_name,
        sheetId="1",
        attrib={f"{{{REL_NS}}}id": "rId1"},
    )
    names = ET.SubElement(root, f"{{{MAIN_NS}}}definedNames")
    name = ET.SubElement(
        names,
        f"{{{MAIN_NS}}}definedName",
        name="_xlnm._FilterDatabase",
        localSheetId="0",
        hidden="1",
    )
    quoted_name = "'" + sheet_name.replace("'", "''") + "'"
    first, last = data_range.split(":")
    first_absolute = re.sub(r"([A-Z]+)(\d+)", r"$\1$\2", first)
    last_absolute = re.sub(r"([A-Z]+)(\d+)", r"$\1$\2", last)
    name.text = f"{quoted_name}!{first_absolute}:{last_absolute}"
    ET.SubElement(root, f"{{{MAIN_NS}}}calcPr", calcId="191028")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _write_zip_member(output: ZipFile, name: str, payload: bytes) -> None:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    output.writestr(info, payload)


def write_decision_workbook(
    output_path: Path,
    *,
    template_path: Path,
    sheet_name: str,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Write one decision sheet, copying visual assets from ``template_path``."""
    if len(sheet_name) > 31:
        raise ValueError("Excel sheet names may not exceed 31 characters.")
    required = {
        "fasta_id",
        "og_lineage_depth",
        "predicted_acceptor_superclass_1_score",
        "core_95pct_qc_pass",
    }
    missing = required - set(columns)
    if missing:
        raise ValueError(f"Decision sheet is missing required columns: {sorted(missing)}")
    ordered = ordered_decision_rows(rows)
    strings, indexes, string_count = _shared_string_table(columns, ordered)
    worksheet, audit = _worksheet_xml(columns, ordered, indexes)
    workbook = _workbook_xml(sheet_name, str(audit["filter_range"]))
    replacements = {
        "xl/workbook.xml": workbook,
        "xl/worksheets/sheet1.xml": worksheet,
        "xl/sharedStrings.xml": _shared_strings_xml(strings, string_count),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent, suffix=".xlsx", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with ZipFile(template_path) as source, ZipFile(
            temporary_path, "w", compression=ZIP_DEFLATED
        ) as output:
            replacements["docProps/app.xml"] = source.read(
                "docProps/app.xml"
            ).replace(b"charless_og_candidate_review", sheet_name.encode("utf-8"))
            for item in source.infolist():
                if item.filename in replacements:
                    _write_zip_member(output, item.filename, replacements[item.filename])
                else:
                    _write_zip_member(output, item.filename, source.read(item.filename))
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return {"sheet": sheet_name, **audit}
