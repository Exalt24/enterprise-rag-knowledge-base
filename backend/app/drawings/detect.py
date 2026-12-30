"""Find symbols on a page image, whichever model reads the tiles.

A drawing sheet is far larger than a detector's input, so the page is cut into overlapping tiles at full size and the results are joined. A detector is anything with
`detect_tile(image) -> list[Detection]` in tile pixels: `OnnxDetector` here, or `roboflow.RoboflowDetector` for a model hosted on Roboflow.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import CLASSES, DPI

TILE = 640
#: Tiles share this many pixels. It is wider than the largest symbol the generator draws, so a symbol cut by one tile edge is whole in the next tile.
OVERLAP = 256
EDGE = 3.0
MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "millwork-yolox-nano.onnx"
COLOURS = {"door": (214, 40, 40), "window": (20, 90, 220), "cabinet": (20, 140, 60)}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float

    def moved(self, dx: float, dy: float) -> "Detection":
        return replace(self, x0=self.x0 + dx, y0=self.y0 + dy, x1=self.x1 + dx, y1=self.y1 + dy)

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


class TileDetector(Protocol):
    def detect_tile(self, image: Image.Image) -> list[Detection]: ...


def intersection(a, b) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def iou(a, b) -> float:
    both = intersection(a, b)
    union = a.area + b.area - both
    return both / union if union > 0 else 0.0


def merge(detections: list[Detection], max_iou: float = 0.45, max_inside: float = 0.75) -> list[Detection]:
    """Keep the most confident of the boxes that describe one symbol: same label and either a high IoU or one box mostly inside the other."""
    kept: list[Detection] = []
    for d in sorted(detections, key=lambda d: -d.confidence):
        same = any(
            k.label == d.label and (iou(k, d) > max_iou or (min(k.area, d.area) > 0 and intersection(k, d) / min(k.area, d.area) > max_inside))
            for k in kept
        )
        if not same:
            kept.append(d)
    return kept


def tile_origins(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


def cut_by_edge(d: Detection, left: int, top: int, width: int, height: int) -> bool:
    """True for a box (in tile pixels) that touches a tile edge inside the page and is small enough that a neighbouring tile holds all of it."""
    narrow, short = d.x1 - d.x0 < OVERLAP - EDGE, d.y1 - d.y0 < OVERLAP - EDGE
    return (
        (narrow and left > 0 and d.x0 <= EDGE)
        or (narrow and left + TILE < width and d.x1 >= TILE - EDGE)
        or (short and top > 0 and d.y0 <= EDGE)
        or (short and top + TILE < height and d.y1 >= TILE - EDGE)
    )


def detect_page(page: Image.Image, detector: TileDetector) -> list[Detection]:
    """All symbols on one page, in page pixels, ordered top to bottom then left to right."""
    width, height = page.size
    found: list[Detection] = []
    for top in tile_origins(height):
        for left in tile_origins(width):
            tile = Image.new("RGB", (TILE, TILE), (255, 255, 255))
            tile.paste(page.crop((left, top, min(left + TILE, width), min(top + TILE, height))), (0, 0))
            for d in detector.detect_tile(tile):
                if not cut_by_edge(d, left, top, width, height):
                    found.append(d.moved(left, top))
    return sorted(merge(found), key=lambda d: (round(d.y0), round(d.x0), d.label))


class OnnxDetector:
    """The bundled YOLOX-nano model on ONNX Runtime, CPU by default."""

    def __init__(self, model_path: str | Path = MODEL_PATH, confidence: float | None = None, providers: tuple[str, ...] = ("CPUExecutionProvider",)):
        import onnxruntime

        model_path = Path(model_path)
        card = model_path.with_suffix(".json")
        self.card = json.loads(card.read_text(encoding="utf-8")) if card.is_file() else {}
        self.confidence = confidence if confidence is not None else float(self.card.get("confidence", 0.4))
        self.session = onnxruntime.InferenceSession(str(model_path), providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name

    def detect_tile(self, image: Image.Image) -> list[Detection]:
        # YOLOX takes BGR pixels from 0 to 255, channels first
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1)[None]
        rows = self.session.run(None, {self.input_name: np.ascontiguousarray(pixels)})[0][0]
        scores = rows[:, 4:5] * rows[:, 5:]
        best = scores.argmax(axis=1)
        confidence = scores[np.arange(len(rows)), best]
        out = []
        for i in np.flatnonzero(confidence >= self.confidence):
            cx, cy, w, h = (float(v) for v in rows[i, :4])
            out.append(Detection(CLASSES[int(best[i])], float(confidence[i]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        return merge(out)


def counts(detections: list[Detection]) -> dict[str, int]:
    out = {label: 0 for label in CLASSES}
    for d in detections:
        out[d.label] = out.get(d.label, 0) + 1
    return out


def overlay(page: Image.Image, detections: list[Detection]) -> Image.Image:
    """A copy of the page with a coloured box on every detection and a key with the counts. Labels on the boxes would hide the neighbouring symbols, so there are none."""
    image = page.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    for d in detections:
        draw.rectangle((d.x0, d.y0, d.x1, d.y1), outline=COLOURS.get(d.label, (130, 60, 160)), width=4)
    font = ImageFont.load_default(size=22)
    x = 20.0
    for label, number in counts(detections).items():
        colour = COLOURS.get(label, (130, 60, 160))
        draw.rectangle((x, image.height - 40, x + 22, image.height - 18), outline=colour, width=4)
        text = "%s %d" % (label, number)
        draw.text((x + 30, image.height - 42), text, fill=colour, font=font)
        x += 60 + draw.textlength(text, font=font)
    return image


def page_report(number: int, detections: list[Detection], dpi: int = DPI) -> dict:
    """One page of the JSON report. Boxes are given in image pixels and in PDF points from the top left, so they can be placed back on the drawing."""
    k = 72.0 / dpi
    items = []
    for d in detections:
        item = asdict(d)
        item["confidence"] = round(d.confidence, 4)
        for key in ("x0", "y0", "x1", "y1"):
            item[key] = round(item[key], 1)
        item["points"] = [round(v * k, 2) for v in (d.x0, d.y0, d.x1, d.y1)]
        items.append(item)
    return {"page": number, "counts": counts(detections), "detections": items}
