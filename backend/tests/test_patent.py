"""Offline tests for app/patent: claim splitting, page reading, the chart rules and the fetch limits. No network: pages come from a saved excerpt of a real Google Patents page
(tests/patent_fixtures) and from small pages written here, and the fetch tests pass their own opener.

Every rule is checked on a good input and on a hostile or broken one.
"""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from app.patent import (PatentDoc, PatentPageError, Passage, build_chart, dependencies, fetch_pages, normalise_number, page_url, parse_google_patents, render_markdown,
                        split_claims, split_elements, write_docx, write_xlsx)
from app.patent.__main__ import main
from app.patent.chart import DISCLAIMER, match_element, stem, terms
from app.patent.claims import Element

FIXTURE = Path(__file__).parent / "patent_fixtures" / "US8838291B2.excerpt.html"


def doc(number: str, texts: list[str], date: str = "2005-01-01") -> PatentDoc:
    d = PatentDoc(number=number, title="t", priority_date=date)
    for i, t in enumerate(texts, 1):
        d.passages.append(Passage(f"[{i:04d}]", "description", t))
    return d


def page(paras: list[str], claims: list[str] | None = None, date: str = "2009-05-05") -> str:
    p = "".join(f'<div class="description-paragraph" num="p-{i:04d}">{t}</div>' for i, t in enumerate(paras, 1))
    c = "".join(f'<div class="claim"><div class="claim-text">{t}</div></div>' for t in (claims or []))
    return f'<html><head><meta name="DC.title" content="Some Title"><meta name="DC.date" content="{date}" scheme="dateSubmitted"></head><body>{p}{c}</body></html>'


# ---------------------------------------------------------------- claims
CLAIMS = """1. A device comprising: a housing; a sensor in the housing; and a controller coupled to the sensor.
2. The device of claim 1, wherein the sensor is optical.
3. The device according to claim 1 or 2, wherein the housing is sealed.
4. A method comprising: reading the sensor at least 3 times."""


def test_split_claims_numbers_and_dependencies():
    cs = split_claims(CLAIMS)
    assert [c.number for c in cs] == [1, 2, 3, 4]
    assert [c.independent for c in cs] == [True, False, False, True]
    assert cs[2].depends_on == (1, 2)


def test_a_number_inside_a_sentence_does_not_start_a_claim():
    cs = split_claims("1. A device comprising a housing of 2. mm thickness and a lid.\n2. The device of claim 1.")
    assert [c.number for c in cs] == [1, 2]
    assert "2. mm" in cs[0].text


def test_a_line_starting_with_a_number_and_no_full_stop_is_not_a_claim():
    assert [c.number for c in split_claims("1. A device with a gap of\n2 mm in the lid.")] == [1]
    assert split_claims("1 A device\n2 The device") == []


def test_numbers_out_of_order_are_not_claims():
    cs = split_claims("1. A device.\n5. A stray line.\n2. The device of claim 1.")
    assert [c.number for c in cs] == [1, 2]
    assert "5. A stray line." in cs[0].text


def test_no_claims_gives_an_empty_list():
    assert split_claims("") == [] and split_claims("just some prose") == []


@pytest.mark.parametrize("text,expected", [
    ("The device of claim 1, wherein", (1,)),
    ("according to claims 1 or 2", (1, 2)),
    ("as in any of claims 1 to 3", (1, 2, 3)),
    ("of claims 2 through 4", (2, 3, 4)),
    ("of claim 1 and claim 3", (1, 3)),
    ("A device comprising a claimant", ()),
    ("A method of making the device", ()),
])
def test_dependencies(text, expected):
    assert dependencies(text) == expected


def test_a_range_is_bounded():
    assert dependencies("claims 1 to 900") == (1, 900)


def test_a_claim_cannot_depend_on_a_later_one():
    cs = split_claims("1. The device of claim 2.\n2. A device comprising a lid.")
    assert cs[0].independent


def test_elements_split_on_semicolons_and_keep_the_claims_words():
    els = split_elements(split_claims(CLAIMS)[0].text)
    assert [e.kind for e in els] == ["preamble", "element", "element", "element"]
    assert els[0].text == "A device"
    assert els[3].text == "a controller coupled to the sensor"


def test_elements_split_on_line_breaks_and_wherein_is_its_own_element():
    els = split_elements("1. A kit including a pump\nand a hose; wherein the hose is flexible.")
    assert [e.text for e in els] == ["A kit", "a pump", "a hose", "the hose is flexible"]


def test_a_claim_with_no_opener_is_one_element_and_empty_is_none():
    assert [e.kind for e in split_elements("A lonely claim text")] == ["element"]
    assert split_elements("   ") == []


def test_consisting_of_opens_the_elements():
    assert split_elements("1. A mix consisting of water; and salt.")[1].text == "water"


# ---------------------------------------------------------------- corpus
def test_the_saved_page_is_read_into_numbered_passages():
    d = parse_google_patents(FIXTURE.read_text(encoding="utf-8"), "US8838291B2")
    assert d.title == "Communication and safety device for boundary aided systems"
    assert d.priority_date == "2010-07-07"
    refs = [p.ref for p in d.passages]
    assert "[0042]" in refs and "claim 1" in refs and "abstract" in refs
    assert [p.kind for p in d.passages].count("claim") == 3


def test_claim_text_keeps_its_own_words_and_inner_tags_are_dropped():
    d = parse_google_patents(FIXTURE.read_text(encoding="utf-8"), "US8838291B2")
    c2 = next(p for p in d.passages if p.ref == "claim 2")
    assert c2.text.startswith("2. A robotic garden tool according to claim 1")
    assert "<" not in c2.text


def test_a_page_with_nothing_in_it_is_refused_not_read_as_empty():
    with pytest.raises(PatentPageError):
        parse_google_patents("<html><body>Enable JavaScript to continue</body></html>", "US1B2")


def test_a_huge_page_is_refused():
    with pytest.raises(PatentPageError, match="larger than the limit"):
        parse_google_patents(page(["a real paragraph"]) + "x" * (6 * 1024 * 1024), "US1B2")


def test_paragraph_numbers_become_references():
    d = parse_google_patents(page(["First paragraph", "Second paragraph"]), "US1B2")
    assert [p.ref for p in d.of_kind("description")] == ["[0001]", "[0002]"]


def test_claim_numbers_come_from_the_claim_text():
    d = parse_google_patents(page([], ["5. A thing comprising a lid.", "6. The thing of claim 5."]), "US1B2")
    assert [p.ref for p in d.of_kind("claim")] == ["claim 5", "claim 6"]


@pytest.mark.parametrize("raw,expected", [("US 8,838,291 B2", "US8838291B2"), ("ep2547192b1", "EP2547192B1"), ("WO2011/123456A1", "WO2011123456A1")])
def test_publication_numbers_are_normalised(raw, expected):
    assert normalise_number(raw) == expected


@pytest.mark.parametrize("raw", ["", "8838291", "https://evil.example/x", "US88;rm -rf", "../../etc/passwd"])
def test_a_bad_number_is_refused(raw):
    with pytest.raises(PatentPageError):
        normalise_number(raw)


# ---------------------------------------------------------------- chart
def test_stems_meet():
    assert stem("detecting") == stem("detected") == stem("detects") == "detect"
    assert stem("ies") == "ies"


def test_filler_and_claim_boilerplate_are_not_terms():
    assert terms("said sensor is configured to detect the boundary") == ["sensor", "detect", "boundary"]


def test_an_element_found_in_one_passage_is_disclosed():
    d = doc("US1A", ["A sensor unit detects the boundary wire and generates a boundary signal for the controller."])
    f = match_element(Element(1, "element", "a sensor unit configured to detect the boundary and to generate a boundary signal"), d)
    assert f.status == "DISCLOSED" and f.ref == "[0001]" and "sensor unit detects" in f.quote and f.missing == ()


def test_half_the_terms_is_partial_and_the_missing_terms_are_named():
    d = doc("US1A", ["The sensor unit reads the boundary wire.", "Nothing relevant here at all."])
    f = match_element(Element(1, "element", "a sensor unit configured to detect a radio transceiver battery"), d)
    assert f.status in ("PARTIAL", "NOT FOUND")
    assert "battery" in f.missing and "radio" in f.missing


def test_unrelated_text_is_not_found_with_no_quote():
    f = match_element(Element(1, "element", "a hydraulic piston and a gearbox housing"), doc("US1A", ["Baking bread needs flour and water."]))
    assert f.status == "NOT FOUND" and f.quote == "" and f.ref == ""


def test_an_element_with_too_few_terms_is_unclear_not_found():
    assert match_element(Element(1, "element", "the said one"), doc("US1A", ["anything"])).status == "UNCLEAR"


def test_a_figure_in_the_element_must_be_in_the_passage():
    el = Element(1, "element", "a battery configured to power the tool for at least 90 minutes")
    without = match_element(el, doc("US1A", ["A battery powers the tool for some minutes."]))
    with_it = match_element(el, doc("US1A", ["A battery powers the tool for 90 minutes."]))
    assert without.status == "PARTIAL" and "90" in without.note
    assert with_it.status == "DISCLOSED"


def test_a_rare_term_counts_for_more_than_a_common_one():
    passages = ["the tool has a lid", "the tool has a lid and a handle", "the tool has a lid and a base", "the tool has a lid and a cable", "a gyroscope reading"]
    d = doc("US1A", passages)
    common = match_element(Element(1, "element", "the tool has a lid gyroscope"), d)
    assert common.ref == "[0005]"


def test_cutoff_excludes_later_documents_and_flags_undated_ones():
    early, late, undated = doc("US1A", ["a robotic garden tool with a boundary wire"], "2005-01-01"), doc("US2A", ["a robotic garden tool with a boundary wire"], "2015-06-01"), doc("US3A", ["boundary wire"], "")
    ch = build_chart("1. A robotic garden tool comprising: a boundary wire.", [early, late, undated], "2010-01-01")
    assert ch.docs_used == ["US1A", "US3A"] and ch.docs_excluded == [("US2A", "2015-06-01")] and ch.docs_undated == ["US3A"]
    assert all(r.best.doc != "US2A" for r in ch.rows)


def test_no_cutoff_keeps_every_document():
    ch = build_chart("1. A tool comprising: a wire.", [doc("US1A", ["a wire"], "2020-01-01")], "")
    assert ch.docs_used == ["US1A"] and not ch.docs_excluded


def test_every_document_excluded_gives_not_found_rows():
    ch = build_chart("1. A tool comprising: a wire.", [doc("US1A", ["a wire"], "2020-01-01")], "2010-01-01")
    assert ch.rows[-1].best.status == "NOT FOUND" and "cutoff" in ch.rows[-1].best.note


def test_the_best_document_is_chosen_per_element():
    a, b = doc("US1A", ["a motor and a gearbox"]), doc("US2A", ["a sensor detecting the boundary wire"])
    ch = build_chart("1. A tool comprising: a motor gearbox; a sensor detecting the boundary wire.", [a, b], "")
    by = {r.element.text: r.best.doc for r in ch.rows if r.element.kind == "element"}
    assert by["a motor gearbox"] == "US1A" and by["a sensor detecting the boundary wire"] == "US2A"


def test_the_same_input_gives_the_same_chart_byte_for_byte():
    d = parse_google_patents(FIXTURE.read_text(encoding="utf-8"), "US8838291B2")
    claim = split_claims(CLAIMS)[0].text
    one, two = render_markdown(build_chart(claim, [d], "2012-01-01")), render_markdown(build_chart(claim, [d], "2012-01-01"))
    assert one == two and build_chart(claim, [d]).sha256 == build_chart(claim, [d]).sha256


def test_the_rendered_chart_carries_the_disclaimer_and_never_the_legal_verdict_words():
    d = parse_google_patents(FIXTURE.read_text(encoding="utf-8"), "US8838291B2")
    md = render_markdown(build_chart("1. A robotic garden tool comprising: a control unit; a battery for at least 90 minutes.", [d], ""))
    assert DISCLAIMER in md
    body = md.replace(DISCLAIMER, "").lower()
    assert "anticipates" not in body and "patentable" not in body and "novel" not in body


def test_a_pipe_in_a_quote_cannot_break_the_table():
    d = doc("US1A", ["the unit a|b detects a boundary wire signal"])
    md = render_markdown(build_chart("1. A tool comprising: a unit detecting a boundary wire signal.", [d], ""))
    assert all(line.count("|") - line.count("\\|") == 7 for line in md.splitlines() if line.startswith("| 1 "))


def test_the_real_page_charts_a_claim_against_its_own_text():
    d = parse_google_patents(FIXTURE.read_text(encoding="utf-8"), "US8838291B2")
    own = next(p for p in d.passages if p.ref == "claim 1").text
    ch = build_chart(own, [d], "")
    assert all(r.best.status == "DISCLOSED" for r in ch.rows if r.element.kind == "element")


# ---------------------------------------------------------------- fetch
class Opener:
    def __init__(self, html: str = "", error: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.html, self.error = html, error

    def __call__(self, req, timeout):
        self.calls.append(req.full_url)
        if self.error:
            raise self.error
        return self.html.encode("utf-8")


def test_a_page_is_fetched_once_and_then_read_from_the_cache(tmp_path):
    op = Opener(page(["a paragraph"]))
    first = fetch_pages(["US 1,234,567 B2"], tmp_path, op, pause=0, sleep=lambda s: None)
    second = fetch_pages(["US1234567B2"], tmp_path, op, pause=0, sleep=lambda s: None)
    assert list(first) == ["US1234567B2"] and first == second and len(op.calls) == 1
    assert op.calls[0] == "https://patents.google.com/patent/US1234567B2/en" == page_url("US1234567B2")


def test_there_is_a_pause_between_new_pages_and_none_for_the_first(tmp_path):
    slept: list[float] = []
    fetch_pages(["US1A", "US2A", "US3A"], tmp_path, Opener(page(["x"])), pause=2.0, sleep=slept.append)
    assert slept == [2.0, 2.0]


def test_more_than_the_cap_of_new_pages_is_refused_before_any_request(tmp_path):
    op = Opener(page(["x"]))
    with pytest.raises(PatentPageError):
        fetch_pages([f"US{i}A" for i in range(1, 13)], tmp_path, op, pause=0, sleep=lambda s: None)
    assert op.calls == []


def test_an_http_error_and_a_dead_network_are_reported_not_retried(tmp_path):
    op = Opener(error=urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO(b"")))
    with pytest.raises(PatentPageError, match="answered 404"):
        fetch_pages(["US1A"], tmp_path, op, pause=0, sleep=lambda s: None)
    assert len(op.calls) == 1
    with pytest.raises(PatentPageError, match="reached"):
        fetch_pages(["US2A"], tmp_path, Opener(error=urllib.error.URLError("down")), pause=0, sleep=lambda s: None)


def test_a_hostile_number_never_reaches_the_network(tmp_path):
    op = Opener(page(["x"]))
    with pytest.raises(PatentPageError):
        fetch_pages(["https://evil.example/x"], tmp_path, op, pause=0, sleep=lambda s: None)
    assert op.calls == []


# ---------------------------------------------------------------- command line
def test_the_command_line_writes_the_chart_and_the_json(tmp_path, capsys):
    claims = tmp_path / "claims.txt"
    claims.write_text(CLAIMS, encoding="utf-8")
    out, js = tmp_path / "chart.md", tmp_path / "chart.json"
    assert main(["chart", "--claims", str(claims), "--prior", str(FIXTURE), "--before", "2012-01-01", "--out", str(out), "--json", str(js)]) == 0
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["cutoff"] == "2012-01-01" and data["documents"] and data["rows"][0]["kind"] == "preamble"
    assert "Claim chart (draft)" in out.read_text(encoding="utf-8")


def test_the_command_line_refuses_a_claim_that_is_not_there(tmp_path, capsys):
    claims = tmp_path / "claims.txt"
    claims.write_text(CLAIMS, encoding="utf-8")
    assert main(["elements", "--claims", str(claims), "--claim", "9"]) == 2
    assert "claim 9 is not in" in capsys.readouterr().err


def test_the_command_line_prints_elements(tmp_path, capsys):
    claims = tmp_path / "claims.txt"
    claims.write_text(CLAIMS, encoding="utf-8")
    assert main(["elements", "--claims", str(claims)]) == 0
    assert "a controller coupled to the sensor" in capsys.readouterr().out


# ---------------------------------------------------------------- Word and Excel files
def sample_chart(cutoff: str = "2012-01-01"):
    real = parse_google_patents(FIXTURE.read_text(encoding="utf-8"), "US8838291B2")
    late = doc("US9999999B2", ["a boundary wire and a control unit"], date="2020-01-01")
    claim = "1. A robotic garden tool comprising: a control unit; a sensor unit detecting a boundary; a battery for at least 90 minutes."
    return build_chart(claim, [real, late], cutoff)


def docx_table(path):
    from docx import Document
    d = Document(str(path))
    return d, [[c.text for c in row.cells] for row in d.tables[0].rows]


def test_the_word_file_carries_the_disclaimer_the_header_and_every_row(tmp_path):
    ch = sample_chart()
    d, table = docx_table(write_docx(ch, tmp_path / "chart.docx"))
    assert table[0] == ["#", "Claim element", "Status", "Document and passage", "Words from the passage", "Terms not found"]
    assert len(table) == len(ch.rows) + 1
    assert DISCLAIMER in [p.text for p in d.paragraphs][:3]
    for row, src in zip(table[1:], ch.rows):
        assert row[1] == src.element.text and row[2].startswith(src.best.status) and row[0] == str(src.element.index)


def test_the_word_file_quotes_the_same_words_as_the_markdown_chart(tmp_path):
    ch = sample_chart()
    _d, table = docx_table(write_docx(ch, tmp_path / "chart.docx"))
    found = [r for r in ch.rows if r.best.quote]
    assert found
    md = render_markdown(ch)
    for r in found:
        cell = table[1 + ch.rows.index(r)][4]
        assert cell.startswith('"') and " ".join(r.best.quote.split()) in cell and " ".join(r.best.quote.split()) in " ".join(md.split())


def test_the_word_file_lists_the_left_out_document_and_the_report_hash(tmp_path):
    ch = sample_chart()
    d, _t = docx_table(write_docx(ch, tmp_path / "chart.docx"))
    text = "\n".join(p.text for p in d.paragraphs)
    assert "Left out, priority date 2020-01-01 is after the cutoff: US9999999B2." in text
    assert "Report hash " + ch.sha256[:16] in text


def test_the_excel_file_carries_the_disclaimer_the_header_and_every_row(tmp_path):
    from openpyxl import load_workbook
    ch = sample_chart()
    ws = load_workbook(write_xlsx(ch, tmp_path / "chart.xlsx"))["Chart"]
    assert ws["A1"].value == DISCLAIMER
    head = next(r for r in range(1, 12) if ws.cell(row=r, column=1).value == "#")
    assert [ws.cell(row=head, column=c).value for c in range(1, 7)] == ["#", "Claim element", "Status", "Document and passage", "Words from the passage", "Terms not found"]
    for i, src in enumerate(ch.rows, 1):
        assert ws.cell(row=head + i, column=2).value == src.element.text
        assert str(ws.cell(row=head + i, column=3).value).startswith(src.best.status)
    assert ws.freeze_panes == f"A{head + 1}" and ws.auto_filter.ref.startswith(f"A{head}:F")
    assert any("Report hash " + ch.sha256[:16] in str(c.value) for row in ws.iter_rows() for c in row if c.value)


def test_a_quote_that_starts_with_an_equals_sign_is_text_in_excel_never_a_formula(tmp_path):
    from openpyxl import load_workbook
    ch = build_chart("1. A tool comprising: a unit detecting a boundary wire signal.", [doc("US1A", ["the unit detects a boundary wire signal"])], "")
    elem = "=SUM(1,2) a unit detecting a boundary wire signal"
    ch.rows[1].element = Element(ch.rows[1].element.index, "element", elem)
    ws = load_workbook(write_xlsx(ch, tmp_path / "chart.xlsx"))["Chart"]
    cells = [c for row in ws.iter_rows() for c in row if c.value == elem]
    assert cells and all(c.data_type == "s" for c in cells)
    assert not any(c.data_type == "f" for row in ws.iter_rows() for c in row)


def test_a_control_character_from_a_page_cannot_break_the_word_file(tmp_path):
    d = doc("US1A", ["the unit detects a boundary wire\x0b signal\x00 here"])
    ch = build_chart("1. A tool comprising: a unit detecting a boundary wire signal.", [d], "")
    _d, table = docx_table(write_docx(ch, tmp_path / "chart.docx"))
    cells = " ".join(" ".join(r) for r in table)
    assert "\x0b" not in cells and "\x00" not in cells and "boundary wire signal" in cells


def test_the_command_line_writes_the_word_and_excel_files(tmp_path, capsys):
    from openpyxl import load_workbook
    claims = tmp_path / "claims.txt"
    claims.write_text(CLAIMS, encoding="utf-8")
    dx, xl = tmp_path / "c.docx", tmp_path / "c.xlsx"
    assert main(["chart", "--claims", str(claims), "--prior", str(FIXTURE), "--out", str(tmp_path / "c.md"), "--docx", str(dx), "--xlsx", str(xl)]) == 0
    assert docx_table(dx)[1][0][1] == "Claim element" and load_workbook(xl)["Chart"]["A1"].value == DISCLAIMER


def test_the_command_line_names_a_missing_library_and_exits_2(tmp_path, capsys, monkeypatch):
    claims = tmp_path / "claims.txt"
    claims.write_text(CLAIMS, encoding="utf-8")

    def gone(*a, **k):
        raise ImportError("no docx", name="docx")

    monkeypatch.setattr("app.patent.__main__.write_docx", gone)
    assert main(["chart", "--claims", str(claims), "--prior", str(FIXTURE), "--out", str(tmp_path / "c.md"), "--docx", str(tmp_path / "c.docx")]) == 2
    assert "docx is not installed" in capsys.readouterr().err
