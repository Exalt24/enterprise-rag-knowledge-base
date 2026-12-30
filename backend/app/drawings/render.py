"""Render the pages of a drawing PDF to RGB images."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pypdfium2 as pdfium
from PIL import Image

from . import DPI

#: An ARCH E sheet (48 x 36 in) at 110 DPI is about 21 million pixels. A page above this is refused, not shrunk, because shrinking changes the symbol size.
MAX_PIXELS = 30_000_000
MAX_PAGES = 200


class DrawingError(Exception):
    """A file that cannot be used, with the reason a person can act on."""


def render_pages(source: str | Path | bytes, dpi: int = DPI) -> Iterator[tuple[int, Image.Image]]:
    """Yield (page number from 1, RGB image) for each page of a PDF given as a path or bytes."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DrawingError("no such file: %s" % path.name)
        source = path.read_bytes()
    try:
        document = pdfium.PdfDocument(source)
    except pdfium.PdfiumError as exc:
        raise DrawingError("not a PDF that can be opened: %s" % exc) from None
    try:
        if len(document) > MAX_PAGES:
            raise DrawingError("%d pages, the limit is %d" % (len(document), MAX_PAGES))
        for index in range(len(document)):
            page = document[index]
            width, height = page.get_size()
            pixels = width * dpi / 72 * height * dpi / 72
            if pixels > MAX_PIXELS:
                raise DrawingError("page %d would be %d pixels at %d DPI, the limit is %d" % (index + 1, int(pixels), dpi, MAX_PIXELS))
            yield index + 1, page.render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        document.close()
