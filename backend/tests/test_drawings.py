"""Drawing symbol counts (app/drawings): the generator, the tiling and merging, the bundled model on synthetic sheets, the scoring and the command line.

Runs on CPU with the model that is committed beside the code. No GPU, no download, no Roboflow account.
"""
from __future__ import annotations

import json
import random

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("reportlab")

from PIL import Image

from app.drawings import CLASSES, DPI
from app.drawings.__main__ import main
from app.drawings.detect import MODEL_PATH, OVERLAP, TILE, Detection, OnnxDetector, detect_page, iou, merge, tile_origins
from app.drawings.evaluate import evaluate, match, scores
from app.drawings.render import DrawingError, render_pages
from app.drawings.synth import make_sheet


def test_the_same_seed_gives_the_same_sheet():
    one, two = make_sheet(3), make_sheet(3)
    assert one.pdf == two.pdf and one.boxes == two.boxes
    assert make_sheet(4).pdf != one.pdf


@pytest.mark.parametrize("style", ["train", "shifted"])
def test_every_box_is_on_the_page_and_no_wider_than_the_tile_overlap(style):
    seen = set()
    for seed in range(40):
        for c, x0, y0, x1, y1 in make_sheet(seed, style).pixel_boxes(DPI):
            seen.add(CLASSES[c])
            assert 0 <= x0 < x1 <= 1870 and 0 <= y0 < y1 <= 1210
            # a wider symbol could be cut by every tile and lost
            assert x1 - x0 < OVERLAP and y1 - y0 < OVERLAP
    assert seen == set(CLASSES)


def test_tiles_cover_the_page_and_overlap_enough():
    for length in (100, TILE, TILE + 1, 1210, 1870, 5280):
        origins = tile_origins(length)
        assert origins[0] == 0 and origins[-1] == max(0, length - TILE)
        assert all(0 < b - a <= TILE - OVERLAP for a, b in zip(origins, origins[1:]))


class PerfectDetector:
    """Stands in for a model: reports exactly the parts of the true boxes that fall on the tile it is given. The tile is recognised by the order detect_page asks in."""

    def __init__(self, truth, width, height):
        self.truth = truth
        self.queue = [(left, top) for top in tile_origins(height) for left in tile_origins(width)]

    def detect_tile(self, image):
        left, top = self.queue.pop(0)
        out = []
        for d in self.truth:
            x0, y0, x1, y1 = max(d.x0 - left, 0), max(d.y0 - top, 0), min(d.x1 - left, TILE), min(d.y1 - top, TILE)
            if x1 - x0 > 1 and y1 - y0 > 1:
                # a cut box is given a higher score than a whole one, the worst case for the merge
                cut = (x1 - x0) * (y1 - y0) < d.area - 1
                out.append(Detection(d.label, 0.99 if cut else 0.9, x0, y0, x1, y1))
        return out


def test_tiling_gives_back_every_symbol_exactly_once_on_random_pages():
    """Random page sizes and random symbols that do not touch each other: whatever the tiles cut, the page result is the truth."""
    for seed in range(150):
        rng = random.Random(seed)
        width, height = rng.randint(300, 3000), rng.randint(300, 2200)
        truth = []
        for _ in range(rng.randint(1, 60)):
            w, h = rng.randint(12, OVERLAP - 8), rng.randint(12, OVERLAP - 8)
            if w >= width or h >= height:
                continue
            x, y = rng.randint(0, width - w), rng.randint(0, height - h)
            d = Detection(rng.choice(CLASSES), 0.9, x, y, x + w, y + h)
            if all(x >= t.x1 + 2 or x + w + 2 <= t.x0 or y >= t.y1 + 2 or y + h + 2 <= t.y0 for t in truth):
                truth.append(d)
        found = detect_page(Image.new("RGB", (width, height), "white"), PerfectDetector(truth, width, height))
        assert sorted((d.label, d.x0, d.y0, d.x1, d.y1) for d in found) == sorted((d.label, d.x0, d.y0, d.x1, d.y1) for d in truth), "seed %d" % seed


def test_merge_keeps_neighbours_and_other_labels():
    a = Detection("cabinet", 0.9, 0, 0, 50, 50)
    beside = Detection("cabinet", 0.8, 50, 0, 100, 50)
    other = Detection("window", 0.7, 0, 0, 50, 50)
    again = Detection("cabinet", 0.6, 2, 2, 50, 50)
    assert merge([a, beside, other, again]) == [a, beside, other]


def test_matching_counts_a_wrong_label_as_one_miss_and_one_false_alarm():
    truth = [Detection("door", 1, 0, 0, 10, 10), Detection("cabinet", 1, 20, 20, 30, 30)]
    found = [Detection("window", 0.9, 0, 0, 10, 10), Detection("cabinet", 0.9, 20, 20, 30, 30), Detection("cabinet", 0.8, 20, 20, 30, 30)]
    tally = match(found, truth)
    assert tally == {"door": [0, 0, 1], "window": [0, 1, 0], "cabinet": [1, 1, 0]}
    assert scores(tally)["all"]["precision"] == round(1 / 3, 4) and scores(tally)["all"]["recall"] == 0.5
    assert iou(truth[0], truth[1]) == 0.0


def test_the_bundled_model_on_held_out_sheets():
    """A floor under the recorded numbers, on a few of the test sheets, so a broken model file or preprocessing change fails here."""
    result = evaluate(OnnxDetector(), "test", 6)["scores"]["all"]
    recorded = json.loads(MODEL_PATH.with_name("evaluation.json").read_text(encoding="utf-8"))["splits"][0]["scores"]["all"]
    assert result["symbols"] > 100
    assert result["precision"] >= recorded["precision"] - 0.05 and result["recall"] >= recorded["recall"] - 0.05


def test_command_line_writes_a_report_and_marked_pages(tmp_path, capsys):
    plan = tmp_path / "plan.pdf"
    assert main(["sample", "--seed", "20001", "--out", str(plan)]) == 0
    assert main(["detect", str(plan), "--out", str(tmp_path / "out")]) == 0
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    (page,) = report["pages"]
    assert page["page"] == 1 and sum(page["counts"].values()) == len(page["detections"]) > 0
    assert (tmp_path / "out" / "page-001.png").is_file()
    assert "page 1:" in capsys.readouterr().out


def test_a_file_that_is_not_a_pdf_is_refused(tmp_path, capsys):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(DrawingError):
        list(render_pages(bad))
    assert main(["detect", str(bad), "--out", str(tmp_path / "out")]) == 2
    assert "error:" in capsys.readouterr().err
