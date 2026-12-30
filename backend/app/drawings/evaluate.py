"""Precision and recall on synthetic sheets the model did not train on.

A detection is right when it has the label of a still unmatched true box and overlaps it with an IoU of at least 0.5. Each sheet goes through the same path as a user's
PDF: rendered from the PDF, tiled, detected and merged.
"""
from __future__ import annotations

from . import CLASSES, DPI
from .detect import Detection, TileDetector, detect_page, iou
from .render import render_pages
from .synth import make_sheet

#: Seed ranges. Training uses 0 upward (see train.py), so none of these sheets was ever trained on.
SPLITS = {"validation": (10_000, "train"), "test": (20_000, "train"), "shifted": (30_000, "shifted")}


def truth_boxes(sheet, dpi: int = DPI) -> list[Detection]:
    return [Detection(CLASSES[c], 1.0, x0, y0, x1, y1) for c, x0, y0, x1, y1 in sheet.pixel_boxes(dpi)]


def match(found: list[Detection], truth: list[Detection], min_iou: float = 0.5) -> dict[str, list[int]]:
    """{label: [true positives, false positives, false negatives]} for one page. Each true box is matched once, to the most confident detection first."""
    out = {label: [0, 0, 0] for label in CLASSES}
    unmatched = list(truth)
    for d in sorted(found, key=lambda d: -d.confidence):
        candidates = [(iou(d, t), i) for i, t in enumerate(unmatched) if t.label == d.label]
        best = max(candidates, default=(0.0, -1))
        row = out.setdefault(d.label, [0, 0, 0])
        if best[0] >= min_iou:
            unmatched.pop(best[1])
            row[0] += 1
        else:
            row[1] += 1
    for t in unmatched:
        out[t.label][2] += 1
    return out


def scores(tally: dict[str, list[int]]) -> dict[str, dict]:
    def one(tp: int, fp: int, fn: int) -> dict:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"symbols": tp + fn, "true_positives": tp, "false_positives": fp, "false_negatives": fn,
                "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

    out = {label: one(*row) for label, row in tally.items()}
    out["all"] = one(*[sum(row[i] for row in tally.values()) for i in range(3)])
    return out


def add(total: dict[str, list[int]], page: dict[str, list[int]]) -> None:
    for label, row in page.items():
        old = total.setdefault(label, [0, 0, 0])
        total[label] = [a + b for a, b in zip(old, row)]


def evaluate(detector: TileDetector, split: str, sheets: int) -> dict:
    first, style = SPLITS[split]
    total: dict[str, list[int]] = {label: [0, 0, 0] for label in CLASSES}
    for seed in range(first, first + sheets):
        sheet = make_sheet(seed, style)
        ((_, page),) = list(render_pages(sheet.pdf))
        add(total, match(detect_page(page, detector), truth_boxes(sheet)))
    return {"split": split, "style": style, "sheets": sheets, "seeds": [first, first + sheets - 1], "iou": 0.5, "scores": scores(total)}
