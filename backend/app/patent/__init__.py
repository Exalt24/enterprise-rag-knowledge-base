"""A claim chart helper: read claims and Google Patents pages, match each claim element to the closest passage in each prior art document, and write a draft chart for a person.

    claims.py   split a claim set into claims, find dependencies, cut a claim into elements
    corpus.py   read a Google Patents page into passages that keep their paragraph or claim number
    fetch.py    fetch and cache those pages, one at a time, with a cap
    chart.py    match, grade, render
    export.py   the same chart as a Word file and an Excel file
    __main__.py the command line

Method, limits and numbers: docs/patent.md.
"""
from .chart import Chart, Finding, build_chart, render_markdown
from .claims import Claim, Element, dependencies, split_claims, split_elements
from .corpus import PatentDoc, PatentPageError, Passage, normalise_number, parse_google_patents
from .export import write_docx, write_xlsx
from .fetch import fetch_pages, page_url

__all__ = ["Chart", "Finding", "build_chart", "render_markdown", "Claim", "Element", "dependencies", "split_claims", "split_elements", "PatentDoc", "PatentPageError", "Passage",
           "normalise_number", "parse_google_patents", "fetch_pages", "page_url", "write_docx", "write_xlsx"]
