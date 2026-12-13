# LIFESPAN: permanent (the repo's own mutation check for app/patent, run by hand and in CI)
"""Mutation control for app/patent: break each guard one at a time and prove the tests notice.

It copies app/patent and its tests to a temporary folder, so the real source is never touched, breaks one guard in the copy, runs tests/test_patent.py there and demands that the run
goes red. The unbroken copy must pass first and each break must match exactly one place in its file.

    python tests/mutation_check_patent.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
CL, CP, CH, FE, EX = "app/patent/claims.py", "app/patent/corpus.py", "app/patent/chart.py", "app/patent/fetch.py", "app/patent/export.py"

MUTANTS = [
    (CL, "claim start needs the full stop", r'(\d{1,3})\s*\.\s+(?=\S)", re.MULTILINE)', r'(\d{1,3})\s*\.?\s+(?=\S)", re.MULTILINE)'),
    (CL, "claim numbers not in order", "if n == expected:", "if True:"),
    (CL, "dependency only from the first number", "for m in _DEPENDS.finditer(text):", "for m in list(_DEPENDS.finditer(text))[:1]:"),
    (CL, "range not expanded", "if len(nums) == 2 and re.search", "if False and re.search"),
    (CL, "a claim may depend on a later claim", "deps = tuple(d for d in dependencies(body) if d < n)", "deps = tuple(d for d in dependencies(body))"),
    (CL, "no preamble", "if preamble:", "if False:"),
    (CL, "line breaks do not split", r'_SPLIT = re.compile(r";\s*|\n+")', r'_SPLIT = re.compile(r";\s*")'),
    (CL, "wherein kept in the element", "_LEAD_FILLER.sub(\"\", part.strip", "(lambda s: s)(part.strip"),
    (CP, "empty page read as empty patent", "if not rd.description and not rd.claims:", "if False:"),
    (CP, "no size limit", "if len(html.encode(\"utf-8\", \"ignore\")) > MAX_HTML_BYTES:", "if False:"),
    (CP, "number not checked", "if not _NUMBER.fullmatch(s):", "if False:"),
    (CP, "claim number from position not text", "n = int(m.group(1)) if m else i", "n = i"),
    (CP, "paragraph number lost", 'ref = "[" + re.sub(r"^p-", "", num) + "]" if num else "[?]"', 'ref = "[?]"'),
    (CH, "stem does not drop the final e", 'return word[:-1] if word.endswith("e") and len(word) > 4 else word', "return word"),
    (CH, "filler words kept", "if w in STOP or len(w) < 3:", "if len(w) < 3:"),
    (CH, "rare terms weigh the same", "score = sum(idf.get(t, 1.0) for t in hit) / total if total else 0.0", "score = len(hit) / len(et)"),
    (CH, "disclosed threshold lowered", "DISCLOSED_AT = 0.75", "DISCLOSED_AT = 0.2"),
    (CH, "partial threshold lowered", "PARTIAL_AT = 0.45", "PARTIAL_AT = 0.0"),
    (CH, "figure not required", "if lost and status == \"DISCLOSED\":", "if False:"),
    (CH, "too few terms still matched", "if len(et) < MIN_TERMS:", "if False:"),
    (CH, "cutoff ignored", "if cutoff and d.priority_date and d.priority_date > cutoff:", "if False:"),
    (CH, "undated not flagged", "if cutoff and not d.priority_date:", "if False:"),
    (CH, "worst document chosen", "best = max(per, key=lambda f: (_RANK[f.status], f.score))", "best = min(per, key=lambda f: (_RANK[f.status], f.score))"),
    (CH, "pipe not escaped", 'replace("|", "\\\\|")', 'replace("|", "|")'),
    (CH, "disclaimer dropped", 'lines = ["# Claim chart (draft)", "", DISCLAIMER, ""]', 'lines = ["# Claim chart (draft)", ""]'),
    (CH, "no quote for a found passage", "return Finding(status, round(score, 3), doc.number, p.ref, _window(p.text, hit), tuple(hit), tuple(missing), note)", "return Finding(status, round(score, 3), doc.number, p.ref, '', tuple(hit), tuple(missing), note)"),
    (EX, "Word file without the disclaimer", "    doc.add_paragraph(DISCLAIMER)\n", "    pass\n"),
    (EX, "Excel file without the disclaimer", "    top = [DISCLAIMER] + header_lines(chart)", "    top = header_lines(chart) + [DISCLAIMER]"),
    (EX, "Word header row dropped", "    for cell, name in zip(table.rows[0].cells, HEADER):\n        cell.text = \"\"\n        cell.paragraphs[0].add_run(name).bold = True", "    for cell, name in zip(table.rows[0].cells, HEADER):\n        cell.text = \"\""),
    (EX, "rows cut to the first", "    for row in table_rows(chart):\n        cells = table.add_row().cells", "    for row in table_rows(chart)[:1]:\n        cells = table.add_row().cells"),
    (EX, "quote left out of the rows", "quote = f'\"{clean(f.quote)}\"' if f.quote else \"\"", "quote = \"\""),
    (EX, "status column shows the score", "f\"{f.status}{note}\"", "f\"{f.score}{note}\""),
    (EX, "formula not guarded", "    if value.startswith((\"=\", \"+\", \"-\", \"@\")):", "    if False:"),
    (EX, "control characters kept", "_XML_BAD.sub(\"\", str(text))", "str(text)"),
    (EX, "left out documents not listed", "    lines += [f\"Left out, priority date {d} is after the cutoff: {n}.\" for n, d in chart.docs_excluded]\n", ""),
    (EX, "report hash dropped", "f\". Report hash {chart.sha256[:16]}.\"", "\".\""),
    (EX, "header frozen nowhere", "    ws.freeze_panes = ws.cell(row=head + 1, column=1)\n", ""),
    (FE, "no cap on new pages", "if len(fresh) > MAX_PAGES_PER_RUN:", "if False:"),
    (FE, "no pause between pages", "        if not first:\n            sleep(pause)", "        if False:\n            sleep(pause)"),
    (FE, "cache ignored", "        if path.exists():\n            out[n] = path.read_text", "        if False:\n            out[n] = path.read_text"),
    (FE, "http error not reported", "except urllib.error.HTTPError as e:", "except ZeroDivisionError as e:"),
    (FE, "number not checked before the request", "wanted = [normalise_number(n) for n in numbers]", "wanted = [n.upper() for n in numbers]"),
]


def run(folder: Path) -> int:
    out = subprocess.run([sys.executable, "-m", "pytest", "tests/test_patent.py", "-q", "-x", "-p", "no:cacheprovider"], cwd=folder, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=180)
    return out.returncode


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="patmut_"))
    try:
        work = tmp / "backend"
        (work / "app").mkdir(parents=True)
        shutil.copytree(BACKEND / "app" / "patent", work / "app" / "patent", ignore=shutil.ignore_patterns("__pycache__"))
        (work / "app" / "__init__.py").write_text("", encoding="utf-8")
        shutil.copytree(BACKEND / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        if run(work) != 0:
            print("the unbroken copy does not pass")
            return 2
        caught = 0
        for rel, name, old, new in MUTANTS:
            path = work / rel
            original = path.read_text(encoding="utf-8")
            if original.count(old) != 1:
                print(f"NOT UNIQUE  {name}  (matches {original.count(old)})")
                return 2
            path.write_text(original.replace(old, new), encoding="utf-8", newline="")
            ok = run(work) != 0
            path.write_text(original, encoding="utf-8", newline="")
            caught += ok
            print(("caught  " if ok else "MISSED  ") + name)
        print(f"\n{caught} of {len(MUTANTS)} breaks caught")
        return 0 if caught == len(MUTANTS) else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
