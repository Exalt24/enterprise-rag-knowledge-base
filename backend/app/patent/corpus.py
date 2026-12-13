"""Read a patent page from Google Patents into numbered passages.

The page's own structure is used, not a guess: the title and dates are in its meta tags, the abstract and the description paragraphs carry their paragraph numbers, and each claim
is a `claim-text` block. Every passage keeps the reference a person can look up ("[0042]", "claim 3", "abstract"). A page with no description and no claims is refused, never read
as an empty patent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

MAX_HTML_BYTES = 5 * 1024 * 1024
_NUMBER = re.compile(r"[A-Z]{2}\d[\dA-Z]*")


class PatentPageError(Exception):
    """A page that cannot be used, with the reason a person can act on."""


@dataclass(frozen=True)
class Passage:
    ref: str
    kind: str  # "title", "abstract", "description" or "claim"
    text: str


@dataclass
class PatentDoc:
    number: str
    title: str = ""
    priority_date: str = ""
    passages: list[Passage] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[Passage]:
        return [p for p in self.passages if p.kind == kind]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(" ", " ")).strip()


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, list[str]] = {}
        self.description: list[tuple[str, str]] = []
        self.abstract: list[str] = []
        self.claims: list[tuple[int, str]] = []
        self._stack: list[tuple[str, str]] = []  # (tag, role) of open elements that matter
        self._buf: list[str] = []
        self._claim_no = 0
        self._para_no = ""
        self._in_title = False
        self._title: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        classes = a.get("class", "").split()
        if tag == "meta" and a.get("name"):
            self.meta.setdefault(a["name"], []).append(a.get("content", ""))
            if a.get("name") == "DC.date":
                self.meta.setdefault("DC.date|" + a.get("scheme", ""), []).append(a.get("content", ""))
        if tag == "div" and "description-paragraph" in classes:
            self._open("description", a.get("num", ""))
        elif tag == "div" and "abstract" in classes:
            self._open("abstract", "")
        elif tag == "div" and "claim-text" in classes and not self._inside("claim"):
            self._open("claim", "")
        elif self._stack:
            self._stack.append((tag, ""))
        if tag == "br" and self._stack:
            self._buf.append(" ")

    def _open(self, role: str, num: str) -> None:
        if self._inside(role):
            self._stack.append(("div", ""))
            return
        self._stack.append(("div", role))
        self._buf = []
        self._para_no = num

    def _inside(self, role: str) -> bool:
        return any(r == role for _, r in self._stack)

    def handle_endtag(self, tag: str) -> None:
        if not self._stack:
            return
        _, role = self._stack.pop()
        if role in ("description", "abstract", "claim"):
            text = clean("".join(self._buf))
            self._buf = []
            if not text:
                return
            if role == "description":
                self.description.append((self._para_no, text))
            elif role == "abstract":
                self.abstract.append(text)
            else:
                self.claims.append((0, text))

    def handle_data(self, data: str) -> None:
        if self._stack and any(r for _, r in self._stack):
            self._buf.append(data)


def parse_google_patents(html: str, number: str) -> PatentDoc:
    if len(html.encode("utf-8", "ignore")) > MAX_HTML_BYTES:
        raise PatentPageError("the page is larger than the limit and was not read")
    rd = _Reader()
    rd.feed(html)
    rd.close()
    title = clean((rd.meta.get("DC.title") or [""])[0])
    prio = (rd.meta.get("DC.date|dateSubmitted") or [""])[0]
    doc = PatentDoc(number=number, title=title, priority_date=prio)
    if title:
        doc.passages.append(Passage("title", "title", title))
    for t in rd.abstract:
        doc.passages.append(Passage("abstract", "abstract", t))
    for num, t in rd.description:
        ref = "[" + re.sub(r"^p-", "", num) + "]" if num else "[?]"
        doc.passages.append(Passage(ref, "description", t))
    for i, (_, t) in enumerate(rd.claims, 1):
        m = re.match(r"^\s*(\d{1,3})\s*\.\s*", t)
        n = int(m.group(1)) if m else i
        doc.passages.append(Passage(f"claim {n}", "claim", t))
    if not rd.description and not rd.claims:
        raise PatentPageError(f"{number}: the page has no description and no claims (not a patent page, or one that did not load)")
    return doc


def normalise_number(raw: str) -> str:
    """A publication number as Google Patents writes it: country and digits, no spaces or commas ('US 8,838,291 B2' becomes 'US8838291B2')."""
    s = re.sub(r"[\s,/-]", "", raw).upper()
    if not _NUMBER.fullmatch(s):
        raise PatentPageError(f"{raw!r} is not a publication number such as US8838291B2 or EP2547192B1")
    return s
