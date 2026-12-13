"""Command line for the claim chart helper.

    python -m app.patent elements --claims claims.txt [--claim 1]
    python -m app.patent chart --claims claims.txt [--claim 1] --prior US8838291B2 EP2547192B1 --cache cache/ [--before 2012-01-01] --out chart.md [--json chart.json] [--docx chart.docx] [--xlsx chart.xlsx]

`--prior` takes publication numbers (read from Google Patents, one page at a time, then kept in `--cache`) or paths to saved pages. The chart is a draft for a person to check; the
exit code is 0 when it was written and 2 for input it cannot use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chart import build_chart, render_markdown
from .claims import split_claims, split_elements
from .corpus import PatentPageError, normalise_number, parse_google_patents
from .export import write_docx, write_xlsx
from .fetch import fetch_pages


def _claim_text(path: str, number: int) -> str:
    claims = split_claims(Path(path).read_text(encoding="utf-8"))
    for c in claims:
        if c.number == number:
            return c.text
    raise PatentPageError(f"claim {number} is not in {path} ({len(claims)} claims were read)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.patent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("elements", help="print the elements of one claim")
    e.add_argument("--claims", required=True)
    e.add_argument("--claim", type=int, default=1)
    c = sub.add_parser("chart", help="chart one claim against prior art")
    c.add_argument("--claims", required=True)
    c.add_argument("--claim", type=int, default=1)
    c.add_argument("--prior", nargs="+", required=True)
    c.add_argument("--cache", default="patent-cache")
    c.add_argument("--before", default="", help="cutoff date YYYY-MM-DD; documents with a later priority date are left out")
    c.add_argument("--out", required=True)
    c.add_argument("--json", dest="json_out")
    c.add_argument("--docx", dest="docx_out", help="also write the chart as a Word file (needs python-docx)")
    c.add_argument("--xlsx", dest="xlsx_out", help="also write the chart as an Excel file (needs openpyxl)")
    a = ap.parse_args(argv)
    try:
        text = _claim_text(a.claims, a.claim)
        if a.command == "elements":
            for el in split_elements(text):
                print(f"{el.index}\t{el.kind}\t{el.text}")
            return 0
        files = [p for p in a.prior if Path(p).suffix.lower() == ".html" and Path(p).exists()]
        numbers = [p for p in a.prior if p not in files]
        pages = fetch_pages(numbers, Path(a.cache)) if numbers else {}
        docs = [parse_google_patents(Path(p).read_text(encoding="utf-8"), Path(p).stem) for p in files]
        docs += [parse_google_patents(pages[normalise_number(n)], normalise_number(n)) for n in numbers]
        chart = build_chart(text, docs, a.before)
    except (PatentPageError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    md = render_markdown(chart)
    Path(a.out).write_text(md, encoding="utf-8", newline="\n")
    if a.json_out:
        rows = [{"index": r.element.index, "kind": r.element.kind, "element": r.element.text, "status": r.best.status, "score": r.best.score, "document": r.best.doc,
                 "ref": r.best.ref, "quote": r.best.quote, "missing": list(r.best.missing), "note": r.best.note} for r in chart.rows]
        Path(a.json_out).write_text(json.dumps({"sha256": chart.sha256, "cutoff": chart.cutoff, "documents": chart.docs_used, "rows": rows}, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    try:
        if a.docx_out:
            write_docx(chart, a.docx_out)
        if a.xlsx_out:
            write_xlsx(chart, a.xlsx_out)
    except ImportError as exc:
        print(f"error: {exc.name} is not installed, so the Word or Excel file was not written (pip install python-docx openpyxl)", file=sys.stderr)
        return 2
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
