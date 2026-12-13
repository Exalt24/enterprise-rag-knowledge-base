"""Build a claim chart: for each element of a claim, the passage in each prior art document that comes closest, with its reference and the words quoted.

This is a first draft for a person to check. It matches words, so it can say an element's terms appear in a passage and cannot say the passage discloses the element in the legal
sense. The report says so at the top and never uses the words "anticipates", "novel" or "patentable". Rules, each with a test:

  * terms are lower case word stems without filler words and claim boilerplate; a rare term in the document counts for more than a common one;
  * DISCLOSED needs most of the weighted terms in one passage, PARTIAL needs about half, anything lower is NOT FOUND; an element with fewer than two usable terms is UNCLEAR;
  * a figure in the element ("at least 3", "50 percent") must appear in the passage, or the status stops at PARTIAL and the missing figure is named;
  * a document whose priority date is after the cutoff is listed and left out of the findings, because it is not prior art for that date; a document with no date is kept and flagged;
  * the same documents and claim always give the same chart, byte for byte.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

from .claims import Element, split_elements
from .corpus import PatentDoc, Passage

STOP = frozenset("""a an the of to in on at by for with from as and or nor but not no is are was were be been being it its this that these those said such than then so if
which who whom whose wherein whereby thereof thereto therein herein comprising comprises comprise comprised including includes include included having has have had configured
adapted arranged operable capable according claim claims least one two more each any all other another further first second third plurality set may can could would should
also when while upon between within via using used use based""".split())
DISCLOSED_AT = 0.75
PARTIAL_AT = 0.45
MIN_TERMS = 2
QUOTE_WINDOW = 220
_WORD = re.compile(r"[a-z][a-z0-9]*")
_FIGURE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
DISCLAIMER = ("Draft for a patent practitioner to review. A matching word is not a legal opinion that an element is disclosed, and nothing here says a claim is anticipated, "
              "novel or patentable.")


def stem(word: str) -> str:
    """A light stem so 'detecting', 'detected' and 'detects' meet. It is deliberately simple: a wrong merge is visible in the quoted words."""
    for suf, keep in (("ations", 4), ("ation", 4), ("ings", 3), ("ing", 3), ("ied", 3), ("ies", 3), ("ed", 3), ("es", 3), ("s", 3)):
        if word.endswith(suf) and len(word) - len(suf) >= keep:
            base = word[: -len(suf)]
            return base + "y" if suf in ("ied", "ies") else _drop_e(base)
    return _drop_e(word)


def _drop_e(word: str) -> str:
    """'generate' and 'generates' both end as 'generat'."""
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def terms(text: str) -> list[str]:
    out: list[str] = []
    for w in _WORD.findall(text.lower()):
        if w in STOP or len(w) < 3:
            continue
        s = stem(w)
        if s not in out:
            out.append(s)
    return out


def figures(text: str) -> list[str]:
    return [f.replace(",", ".") for f in _FIGURE.findall(text)]


@dataclass(frozen=True)
class Finding:
    status: str  # DISCLOSED, PARTIAL, NOT FOUND or UNCLEAR
    score: float
    doc: str
    ref: str
    quote: str
    matched: tuple[str, ...]
    missing: tuple[str, ...]
    note: str = ""


@dataclass
class ChartRow:
    element: Element
    best: Finding
    per_doc: list[Finding] = field(default_factory=list)


@dataclass
class Chart:
    claim_text: str
    cutoff: str
    rows: list[ChartRow]
    docs_used: list[str]
    docs_excluded: list[tuple[str, str]]
    docs_undated: list[str]

    @property
    def sha256(self) -> str:
        body = self.claim_text + "|" + self.cutoff + "|" + "|".join(f"{r.element.index}:{r.best.status}:{r.best.doc}:{r.best.ref}:{r.best.score:.3f}" for r in self.rows)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _idf(passages: list[Passage]) -> dict[str, float]:
    df: dict[str, int] = {}
    for p in passages:
        for t in set(terms(p.text)):
            df[t] = df.get(t, 0) + 1
    n = max(len(passages), 1)
    return {t: math.log(1 + n / c) for t, c in df.items()}


def _window(text: str, matched: list[str]) -> str:
    low = text.lower()
    pos = -1
    for t in matched:
        i = low.find(t)
        if i >= 0 and (pos < 0 or i < pos):
            pos = i
    if pos < 0 or len(text) <= QUOTE_WINDOW * 2:
        return text if len(text) <= QUOTE_WINDOW * 2 else text[: QUOTE_WINDOW * 2] + " ..."
    start = max(0, pos - QUOTE_WINDOW // 2)
    end = min(len(text), start + QUOTE_WINDOW * 2)
    return ("... " if start else "") + text[start:end].strip() + (" ..." if end < len(text) else "")


def match_element(element: Element, doc: PatentDoc) -> Finding:
    et = terms(element.text)
    if len(et) < MIN_TERMS:
        return Finding("UNCLEAR", 0.0, doc.number, "", "", (), tuple(et), "fewer than two usable terms in the element")
    passages = [p for p in doc.passages if p.kind != "title"]
    if not passages:
        return Finding("NOT FOUND", 0.0, doc.number, "", "", (), tuple(et), "the document has no passages")
    idf = _idf(passages)
    total = sum(idf.get(t, 1.0) for t in et)
    best: tuple[float, Passage, list[str]] | None = None
    for p in passages:
        pt = set(terms(p.text))
        hit = [t for t in et if t in pt]
        score = sum(idf.get(t, 1.0) for t in hit) / total if total else 0.0
        if best is None or score > best[0] or (score == best[0] and len(hit) > len(best[2])):
            best = (score, p, hit)
    assert best is not None
    score, p, hit = best
    missing = [t for t in et if t not in hit]
    want = figures(element.text)
    lost = [f for f in want if f not in figures(p.text)]
    status = "DISCLOSED" if score >= DISCLOSED_AT else "PARTIAL" if score >= PARTIAL_AT else "NOT FOUND"
    note = ""
    if lost and status == "DISCLOSED":
        status, note = "PARTIAL", "figure not found in the passage: " + ", ".join(lost)
    if status == "NOT FOUND":
        return Finding(status, round(score, 3), doc.number, "", "", tuple(hit), tuple(missing), note)
    return Finding(status, round(score, 3), doc.number, p.ref, _window(p.text, hit), tuple(hit), tuple(missing), note)


_RANK = {"DISCLOSED": 3, "PARTIAL": 2, "NOT FOUND": 1, "UNCLEAR": 0}


def build_chart(claim_text: str, docs: list[PatentDoc], cutoff: str = "") -> Chart:
    """The chart of one claim against the prior art documents given. `cutoff` is a date (YYYY-MM-DD); a document with a later priority date is excluded."""
    used: list[PatentDoc] = []
    excluded: list[tuple[str, str]] = []
    undated: list[str] = []
    for d in docs:
        if cutoff and d.priority_date and d.priority_date > cutoff:
            excluded.append((d.number, d.priority_date))
        else:
            used.append(d)
            if cutoff and not d.priority_date:
                undated.append(d.number)
    rows: list[ChartRow] = []
    for el in split_elements(claim_text):
        per = [match_element(el, d) for d in used]
        if per:
            best = max(per, key=lambda f: (_RANK[f.status], f.score))
        else:
            best = Finding("NOT FOUND", 0.0, "", "", "", (), (), "no prior art document within the cutoff")
        rows.append(ChartRow(el, best, per))
    return Chart(claim_text, cutoff, rows, [d.number for d in used], excluded, undated)


def _cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("|", "\\|").strip()


def render_markdown(chart: Chart) -> str:
    lines = ["# Claim chart (draft)", "", DISCLAIMER, ""]
    lines.append(f"Documents read: {', '.join(chart.docs_used) or 'none'}.")
    if chart.cutoff:
        lines.append(f"Cutoff date: {chart.cutoff}.")
    for n, d in chart.docs_excluded:
        lines.append(f"Left out, priority date {d} is after the cutoff: {n}.")
    for n in chart.docs_undated:
        lines.append(f"No priority date found, check before relying on it: {n}.")
    lines += ["", "| # | Claim element | Status | Document and passage | Words from the passage | Terms not found |", "|---|---|---|---|---|---|"]
    for r in chart.rows:
        f = r.best
        where = f"{f.doc} {f.ref}".strip() if f.ref else (f.doc or "none")
        quote = f'"{_cell(f.quote)}"' if f.quote else ""
        note = f" ({f.note})" if f.note else ""
        lines.append(f"| {r.element.index} | {_cell(r.element.text)} | {f.status}{note} | {_cell(where)} | {quote} | {_cell(', '.join(f.missing))} |")
    counts = {s: sum(1 for r in chart.rows if r.best.status == s) for s in ("DISCLOSED", "PARTIAL", "NOT FOUND", "UNCLEAR")}
    lines += ["", "Totals: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f". Report hash {chart.sha256[:16]}.", ""]
    return "\n".join(lines)
