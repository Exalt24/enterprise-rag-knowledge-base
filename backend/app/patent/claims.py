"""Read patent claims: split a claim set into numbered claims, say which depend on which, and cut one claim into its elements.

A claim chart is built element by element, so the cut matters more than any score after it. The rules are written down here and each has a test:

  * a claim starts at a line that begins with its number and a full stop ("1. A device ..."); a number inside a sentence never starts one;
  * a claim that says "according to claim 3", "of claims 1 or 2" or "as in any of claims 1 to 4" depends on those claims and is not independent;
  * an independent claim is cut into a preamble and elements: the words before "comprising", "including" or "consisting of" are the preamble, the rest is split at
    semicolons and line breaks. A "wherein" clause is its own element. Nothing is paraphrased; every element is the claim's own words.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CLAIM_START = re.compile(r"^\s*(\d{1,3})\s*\.\s+(?=\S)", re.MULTILINE)
_DEPENDS = re.compile(r"\bclaims?\s+(\d{1,3})(?:\s*(?:,|or|and|to|-|through)\s*(\d{1,3}))*", re.IGNORECASE)
_NUMBERS_AFTER = re.compile(r"\d{1,3}")
_OPENERS = re.compile(r"\b(comprising|comprises|comprise|including|includes|consisting of|consists of|having)\b[:,]?", re.IGNORECASE)
_SPLIT = re.compile(r";\s*|\n+")
_LEAD_FILLER = re.compile(r"^(?:and|or|wherein|whereby)\s+(?=\S)", re.IGNORECASE)

MAX_CLAIMS = 500
MAX_CLAIM_CHARS = 20_000


@dataclass(frozen=True)
class Claim:
    number: int
    text: str
    depends_on: tuple[int, ...]

    @property
    def independent(self) -> bool:
        return not self.depends_on


@dataclass(frozen=True)
class Element:
    index: int
    kind: str  # "preamble" or "element"
    text: str


def _normalise(text: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", text.replace(" ", " ")).strip()


def dependencies(text: str) -> tuple[int, ...]:
    """The claim numbers a claim refers to, from its own words; a range such as 'claims 1 to 3' counts 1, 2 and 3."""
    found: list[int] = []
    for m in _DEPENDS.finditer(text):
        span = _NUMBERS_AFTER.findall(m.group(0))
        nums = [int(n) for n in span]
        joined = m.group(0).lower()
        if len(nums) == 2 and re.search(r"\b(to|through)\b|\d\s*-\s*\d", joined) and nums[0] < nums[1] <= nums[0] + 50:
            nums = list(range(nums[0], nums[1] + 1))
        for n in nums:
            if n not in found:
                found.append(n)
    return tuple(found)


def split_claims(text: str) -> list[Claim]:
    """Cut a claim set into numbered claims. Numbers must run 1, 2, 3 in order; a line starting with another number is part of the claim before it."""
    if len(text) > MAX_CLAIMS * MAX_CLAIM_CHARS:
        raise ValueError("claim text is too long")
    starts = [(m.start(), m.end(), int(m.group(1))) for m in _CLAIM_START.finditer(text)]
    claims: list[Claim] = []
    chosen: list[tuple[int, int, int]] = []
    expected = 1
    for s, e, n in starts:
        if n == expected:
            chosen.append((s, e, n))
            expected += 1
    for i, (s, e, n) in enumerate(chosen):
        stop = chosen[i + 1][0] if i + 1 < len(chosen) else len(text)
        body = text[e:stop].strip()
        if len(body) > MAX_CLAIM_CHARS:
            body = body[:MAX_CLAIM_CHARS]
        deps = tuple(d for d in dependencies(body) if d < n)
        claims.append(Claim(n, body, deps))
        if len(claims) >= MAX_CLAIMS:
            break
    return claims


def split_elements(claim_text: str) -> list[Element]:
    """The preamble and the elements of one claim, each in the claim's own words."""
    text = _normalise(re.sub(r"^\s*\d{1,3}\s*\.\s+", "", claim_text))
    m = _OPENERS.search(text)
    if not m:
        return [Element(0, "element", text)] if text else []
    out: list[Element] = []
    preamble = text[: m.start()].strip(" ,:")
    if preamble:
        out.append(Element(0, "preamble", preamble))
    for part in _SPLIT.split(text[m.end():]):
        part = _LEAD_FILLER.sub("", part.strip(" ,.:"))
        if len(part) >= 3:
            out.append(Element(len(out), "element", part))
    return out
