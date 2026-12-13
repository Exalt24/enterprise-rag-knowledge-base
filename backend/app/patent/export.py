"""Write a claim chart as a Word file and as an Excel file, so a practitioner can open it where the rest of the file work happens.

The markdown chart stays the reference output. These two files carry the same rows, the same quoted words and the same disclaimer, and nothing else is added. Rules, each with a test:

  * the draft disclaimer is at the top of the Word file and on the first sheet of the Excel file, so a chart cannot leave without it;
  * the columns, their order and every row are the markdown chart's; the report hash is the chart's own;
  * text from a patent page is data: characters Word cannot store are removed, and a cell that starts with = + - or @ is written as text in Excel and never as a formula;
  * python-docx and openpyxl are imported when a file is written, so the markdown chart still needs only the standard library.
"""
from __future__ import annotations

import re
from pathlib import Path

from .chart import DISCLAIMER, Chart

HEADER = ("#", "Claim element", "Status", "Document and passage", "Words from the passage", "Terms not found")
STATUSES = ("DISCLOSED", "PARTIAL", "NOT FOUND", "UNCLEAR")
FILL = {"DISCLOSED": "C6E0B4", "PARTIAL": "FFE699", "NOT FOUND": "F4B6B6", "UNCLEAR": "D9D9D9"}
WIDTHS = (5, 48, 16, 26, 70, 30)
DOCX_CM = (0.9, 5.0, 2.6, 3.4, 10.4, 3.4)
_XML_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")
_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Text that both file formats can store: no control characters, runs of white space made one space."""
    return _SPACES.sub(" ", _XML_BAD.sub("", str(text))).strip()


def table_rows(chart: Chart) -> list[tuple[str, ...]]:
    """One tuple per claim element, in the markdown chart's column order."""
    rows = []
    for r in chart.rows:
        f = r.best
        where = f"{f.doc} {f.ref}".strip() if f.ref else (f.doc or "none")
        note = f" ({f.note})" if f.note else ""
        quote = f'"{clean(f.quote)}"' if f.quote else ""
        rows.append((str(r.element.index), clean(r.element.text), f"{f.status}{note}", clean(where), quote, clean(", ".join(f.missing))))
    return rows


def header_lines(chart: Chart) -> list[str]:
    """The lines above the table: documents read, the cutoff, what was left out and what has no date."""
    lines = [f"Documents read: {', '.join(chart.docs_used) or 'none'}."]
    if chart.cutoff:
        lines.append(f"Cutoff date: {chart.cutoff}.")
    lines += [f"Left out, priority date {d} is after the cutoff: {n}." for n, d in chart.docs_excluded]
    lines += [f"No priority date found, check before relying on it: {n}." for n in chart.docs_undated]
    return [clean(x) for x in lines]


def totals_line(chart: Chart) -> str:
    counts = {s: sum(1 for r in chart.rows if r.best.status == s) for s in STATUSES}
    return "Totals: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f". Report hash {chart.sha256[:16]}."


def write_docx(chart: Chart, path: str | Path) -> Path:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(1.5)
    doc.add_heading("Claim chart (draft)", level=1)
    doc.add_paragraph(DISCLAIMER)
    for line in header_lines(chart):
        doc.add_paragraph(line)
    table = doc.add_table(rows=1, cols=len(HEADER))
    table.style = "Table Grid"
    for cell, name in zip(table.rows[0].cells, HEADER):
        cell.text = ""
        cell.paragraphs[0].add_run(name).bold = True
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)
    for row in table_rows(chart):
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value
        status = row[2].split(" (")[0]
        if status in FILL:
            shade = OxmlElement("w:shd")
            shade.set(qn("w:val"), "clear")
            shade.set(qn("w:fill"), FILL[status])
            cells[2]._tc.get_or_add_tcPr().append(shade)
    table.autofit = False
    for col, cm in zip(table.columns, DOCX_CM):
        col.width = Cm(cm)
    for row in table.rows:
        for cell, cm in zip(row.cells, DOCX_CM):
            cell.width = Cm(cm)
    doc.add_paragraph(totals_line(chart))
    out = Path(path)
    doc.save(str(out))
    return out


def _text_cell(ws, row: int, col: int, value: str):
    """Write a value as text: openpyxl turns a string that starts with = into a formula, and a patent page is not trusted to avoid that."""
    cell = ws.cell(row=row, column=col, value=value)
    if value.startswith(("=", "+", "-", "@")):
        cell.data_type = "s"
        cell.quotePrefix = True
    return cell


def write_xlsx(chart: Chart, path: str | Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Chart"
    top = [DISCLAIMER] + header_lines(chart)
    for i, line in enumerate(top, 1):
        _text_cell(ws, i, 1, line)
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(HEADER))
        ws.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[1].height = 32
    head = len(top) + 2
    for c, name in enumerate(HEADER, 1):
        cell = _text_cell(ws, head, c, name)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="D9E1F2")
    for r, row in enumerate(table_rows(chart), head + 1):
        for c, value in enumerate(row, 1):
            cell = _text_cell(ws, r, c, value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        status = row[2].split(" (")[0]
        if status in FILL:
            ws.cell(row=r, column=3).fill = PatternFill("solid", fgColor=FILL[status])
    for c, w in enumerate(WIDTHS, 1):
        ws.column_dimensions[chr(64 + c)].width = w
    ws.freeze_panes = ws.cell(row=head + 1, column=1)
    last = head + len(chart.rows)
    ws.auto_filter.ref = f"A{head}:{chr(64 + len(HEADER))}{max(last, head)}"
    _text_cell(ws, last + 2, 1, totals_line(chart))
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    out = Path(path)
    wb.save(str(out))
    return out
