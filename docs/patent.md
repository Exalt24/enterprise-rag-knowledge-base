# Claim chart helper

`backend/app/patent/` reads a set of claims and a few prior art documents from Google Patents and writes a draft claim chart: for each element of a claim, the passage in each document that comes closest, with its paragraph or claim number and the words copied from it. It is a first draft for a person who knows patent practice to check. It matches words and says so at the top of every chart; it never says a claim is anticipated, novel or patentable.

Reading, matching and the Markdown chart are plain Python on the standard library (`html.parser`, `urllib`) with a command line, and need no Qdrant, no model and no account. The Word and Excel files use `python-docx` and `openpyxl`, which are imported only when one of those files is asked for. One small Node script runs a Google Patents search in a real browser.

## What it does

| Step | Where | Rule |
|---|---|---|
| Split the claims | `claims.py` | A claim starts at a line with its number and a full stop, numbers run 1, 2, 3 in order, and "of claim 1", "claims 1 or 2" and "claims 1 to 3" are read as dependencies. |
| Cut a claim into elements | `claims.py` | The words before "comprising", "including" or "consisting of" are the preamble; the rest is split at semicolons and line breaks, and "wherein" is dropped from the front of an element. Every element is the claim's own words. |
| Read a patent page | `corpus.py` | Title and priority date from the page's meta tags, the abstract, each description paragraph with its number, each claim. A page with no description and no claims is refused, never read as an empty patent. |
| Fetch pages | `fetch.py` | Only `patents.google.com/patent/<number>/en`, only for a checked publication number, one page at a time with a two second pause, ten new pages at most per run, saved in a cache folder so a page is asked for once. |
| Match and grade | `chart.py` | Terms are light word stems without filler; a term that is rare in the document counts for more. Three quarters of the weighted terms in one passage is DISCLOSED, close to half is PARTIAL, less is NOT FOUND, an element with under two usable terms is UNCLEAR. A figure in the element ("at least 90") must appear in the passage or the status stops at PARTIAL. |
| Date cutoff | `chart.py` | A document with a priority date after `--before` is listed and left out of the findings; one with no date is kept and flagged. |
| Render | `chart.py` | Markdown table plus a JSON file; the same input gives the same bytes. |
| Export | `export.py` | The same rows as a Word file and an Excel file. Both carry the draft disclaimer at the top, the documents read, the cutoff, any document left out, the quoted words and the report hash. Status cells are shaded. Excel text that starts with `=`, `+`, `-` or `@` is stored as text and never as a formula, and control characters from a page are removed so Word can open the file. |

## Run it

```bash
cd backend
node app/patent/google_patents_search.cjs "robotic garden tool" "boundary wire" --before 2012-01-01 --limit 4 > hits.json
python -m app.patent elements --claims ../docs/patent-sample/claims.txt
python -m app.patent chart --claims ../docs/patent-sample/claims.txt --prior EP2547192B1 US8838291B2 US8942862B2 \
    --cache patent-cache --before 2012-01-01 --out chart.md --json chart.json --docx chart.docx --xlsx chart.xlsx
```

`--docx` and `--xlsx` are optional. If `python-docx` or `openpyxl` is missing the command says which one and exits 2. `--prior` also takes the path of a saved `.html` page. The search script prints the publication numbers it found; the chart command reads those pages.

## A real run

[patent-sample/](patent-sample/) holds the files from one run on 2026-12-13. `claims.txt` is a claim set I wrote for the run (a robotic garden tool, five elements). The Google Patents search above returned four results with a priority date before 2012 (`google_patents_hits.json`), three were charted and the output is `chart.md` and `chart.json`. Result: 3 elements DISCLOSED, 2 PARTIAL, none NOT FOUND. The two PARTIAL rows are the useful ones to read: the battery element asks for "at least 90 minutes" and no passage has the figure, so it stops at PARTIAL and names it, and the communication element finds only some of its terms (stop and lost are missing).

The same run was repeated on 2026-12-13 with `--docx` and `--xlsx` to write [chart.docx](patent-sample/chart.docx) and [chart.xlsx](patent-sample/chart.xlsx). The Markdown and JSON came out byte for byte the same as the first run (report hash 2edc5722dd62feb1). The Word file is a landscape page with a 6 column table of 5 rows under a header row that repeats on each page, and the Excel file is one sheet with the disclaimer in the first row, the same 5 rows, a frozen header and a filter. Both were opened in LibreOffice and converted to PDF to read: the Word file came out as 2 pages and the Excel file as 1 page, with the PARTIAL rows shaded yellow and the figure note ("figure not found in the passage: 90") intact.

## Tests

- `backend/tests/test_patent.py`: 64 tests on claim splitting, dependency reading, the page reader, the grading rules, the cutoff, the fetch limits, the Word and Excel files (read back with `python-docx` and `openpyxl`) and the command line. They run offline against `backend/tests/patent_fixtures/US8838291B2.excerpt.html`, an excerpt (abstract, four description paragraphs, three claims) of the real Google Patents page for US8838291B2, and against small pages written in the tests.
- `backend/tests/mutation_check_patent.py`: breaks 42 guards one at a time in a copy of the code (the claim-start rule, the dependency range, the figure check, the date cutoff, the fetch cap and pause, the disclaimer in the Markdown, Word and Excel output, the formula guard, the control character filter and others) and requires the tests to go red each time. 42 of 42 were caught: 31 for the chart and 11 for the Word and Excel export.

## Limits

- Google Patents only. Espacenet and USPTO Patent Public Search refuse automated browsers (a 403 and a 401 when tried on 2026-12-13), so they are not used and nothing here works around that. For those two a person searches by hand and can save the page.
- Word matching is not reading. A claim element can use different words from the passage that discloses it, and a passage can share every word and mean something else. The chart is where a person starts, with the quoted words in front of them.
- Claims that use "means for" language, Markush groups and claims split across lines in an unusual way are cut by the simple rules above and may need a manual fix.
- No drawings and no figures: text only.
