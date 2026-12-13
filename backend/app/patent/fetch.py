"""Fetch a patent page from Google Patents, politely, and keep it on disk.

One page at a time, a pause between pages, a cap on how many one run reads, a name in the User-Agent, only patents.google.com and only a publication number, and a saved copy so a
page is never asked for twice. A page that does not load is reported, never retried in a loop.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .corpus import MAX_HTML_BYTES, PatentPageError, normalise_number

HOST = "https://patents.google.com/patent/"
MAX_PAGES_PER_RUN = 10
PAUSE_SECONDS = 2.0
USER_AGENT = "Mozilla/5.0 (a small research script reading a few public patent pages; one request at a time)"

Opener = Callable[[urllib.request.Request, float], bytes]


def _open(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (the URL is built here from a checked number)
        return r.read(MAX_HTML_BYTES + 1)


def page_url(number: str) -> str:
    return f"{HOST}{normalise_number(number)}/en"


def fetch_pages(numbers: list[str], cache_dir: Path, opener: Opener = _open, pause: float = PAUSE_SECONDS, sleep: Callable[[float], None] = time.sleep) -> dict[str, str]:
    """The HTML of each publication number, from the cache when it is there. More than MAX_PAGES_PER_RUN new pages in one run is refused."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = [normalise_number(n) for n in numbers]
    fresh = [n for n in dict.fromkeys(wanted) if not (cache_dir / f"{n}.html").exists()]
    if len(fresh) > MAX_PAGES_PER_RUN:
        raise PatentPageError(f"{len(fresh)} new pages asked for; the limit is {MAX_PAGES_PER_RUN} in one run")
    out: dict[str, str] = {}
    first = True
    for n in dict.fromkeys(wanted):
        path = cache_dir / f"{n}.html"
        if path.exists():
            out[n] = path.read_text(encoding="utf-8")
            continue
        if not first:
            sleep(pause)
        first = False
        req = urllib.request.Request(page_url(n), headers={"User-Agent": USER_AGENT, "Accept-Language": "en"})
        try:
            raw = opener(req, 30.0)
        except urllib.error.HTTPError as e:
            raise PatentPageError(f"{n}: Google Patents answered {e.code}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise PatentPageError(f"{n}: the page could not be reached ({e})") from e
        if len(raw) > MAX_HTML_BYTES:
            raise PatentPageError(f"{n}: the page is larger than the limit")
        html = raw.decode("utf-8", "replace")
        path.write_text(html, encoding="utf-8", newline="\n")
        out[n] = html
    return out
