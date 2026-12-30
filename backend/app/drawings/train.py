"""Train the YOLOX-nano symbol detector on synthetic sheets and export it to ONNX.

Needs a GPU machine, the packages in requirements-drawings-train.txt and a checkout of Megvii's YOLOX (Apache-2.0) with its COCO nano weights. Nothing here runs in the
service or in CI, which only load the exported model.

    python -m app.drawings.train --yolox ../YOLOX --weights yolox_nano.pth --work runs/drawings
    python -m app.drawings.train --choose-threshold
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from . import CLASSES, DPI
from .detect import MODEL_PATH, TILE, OnnxDetector
from .render import render_pages
from .synth import make_sheet

MAX_BOXES = 120


def build_pages(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(grey page, boxes as [class, x0, y0, x1, y1]) for training seeds 0..count-1, a range the evaluation never touches."""
    pages = []
    for seed in range(count):
        sheet = make_sheet(seed, "train")
        ((_, image),) = list(render_pages(sheet.pdf))
        pages.append((np.asarray(image.convert("L")), np.array(sheet.pixel_boxes(DPI), dtype=np.float32)))
    return pages


def crop(page: np.ndarray, boxes: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """A 640 px training tile cut around the page at a random scale, flipped, turned and degraded like a poor export."""
    scale = math.exp(rng.uniform(math.log(0.75), math.log(1.3)))
    side = int(round(TILE / scale))
    height, width = page.shape
    if rng.random() < 0.85 and len(boxes):  # most tiles are centred near a symbol, the rest show background
        _, x0, y0, x1, y1 = boxes[rng.randrange(len(boxes))]
        left = int((x0 + x1) / 2 - rng.uniform(0.1, 0.9) * side)
        top = int((y0 + y1) / 2 - rng.uniform(0.1, 0.9) * side)
    else:
        left, top = rng.randint(-32, max(1, width - side + 32)), rng.randint(-32, max(1, height - side + 32))
    image = Image.fromarray(page).crop((left, top, left + side, top + side))
    # crop pads outside the page with black, the paper is white
    mask = Image.new("L", (side, side), 0)
    mask.paste(255, (max(0, -left), max(0, -top), min(side, width - left), min(side, height - top)))
    paper = Image.new("L", (side, side), 255)
    paper.paste(image, (0, 0), mask)
    image = paper.resize((TILE, TILE), Image.BILINEAR)

    out = boxes.copy()
    out[:, [1, 3]] = (out[:, [1, 3]] - left) * TILE / side
    out[:, [2, 4]] = (out[:, [2, 4]] - top) * TILE / side
    before = (out[:, 3] - out[:, 1]) * (out[:, 4] - out[:, 2])
    out[:, 1:] = out[:, 1:].clip(0, TILE)
    after = (out[:, 3] - out[:, 1]) * (out[:, 4] - out[:, 2])
    out = out[(after > 0.6 * before) & (out[:, 3] - out[:, 1] > 4) & (out[:, 4] - out[:, 2] > 4)]

    if rng.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    pixels = np.asarray(image, dtype=np.float32)
    if rng.random() < 0.3:  # faded or heavy printing
        pixels = 255 - (255 - pixels) * rng.uniform(0.6, 1.2)
    if rng.random() < 0.2:
        pixels = pixels + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 10), pixels.shape)
    pixels = pixels.clip(0, 255).astype(np.float32)

    for turns in range(rng.randrange(4)):
        pixels = np.rot90(pixels)  # anticlockwise: (x, y) goes to (y, TILE - x)
        out[:, 1:] = np.stack([out[:, 2], TILE - out[:, 3], out[:, 4], TILE - out[:, 1]], axis=1)
    if rng.random() < 0.5:
        pixels = pixels[:, ::-1]
        out[:, [1, 3]] = TILE - out[:, [3, 1]]
    return np.ascontiguousarray(pixels), out


def targets_of(boxes: np.ndarray) -> np.ndarray:
    """YOLOX training targets: [class, centre x, centre y, width, height] padded with zeros."""
    out = np.zeros((MAX_BOXES, 5), dtype=np.float32)
    boxes = boxes[:MAX_BOXES]
    out[: len(boxes), 0] = boxes[:, 0]
    out[: len(boxes), 1] = (boxes[:, 1] + boxes[:, 3]) / 2
    out[: len(boxes), 2] = (boxes[:, 2] + boxes[:, 4]) / 2
    out[: len(boxes), 3] = boxes[:, 3] - boxes[:, 1]
    out[: len(boxes), 4] = boxes[:, 4] - boxes[:, 2]
    return out


def build_model(weights: str):
    import torch
    from torch import nn
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    # the published nano configuration: exps/default/yolox_nano.py
    model = YOLOX(YOLOPAFPN(0.33, 0.25, in_channels=[256, 512, 1024], act="silu", depthwise=True),
                  YOLOXHead(len(CLASSES), 0.25, in_channels=[256, 512, 1024], act="silu", depthwise=True))
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps, m.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(loaded, strict=False)
    print("loaded %d of %d tensors from the COCO weights" % (len(loaded), len(own)))
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.drawings.train", allow_abbrev=False)
    parser.add_argument("--choose-threshold", action="store_true", help="only pick the confidence on the validation sheets, after training")
    parser.add_argument("--yolox", help="checkout of github.com/Megvii-BaseDetection/YOLOX")
    parser.add_argument("--weights", help="yolox_nano.pth from that repository's releases")
    parser.add_argument("--work", help="folder for the trained checkpoint")
    parser.add_argument("--pages", type=int, default=700)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.choose_threshold:
        choose_threshold()
        return
    if not (args.yolox and args.weights and args.work):
        parser.error("training needs --yolox, --weights and --work")

    sys.path.insert(0, str(Path(args.yolox).resolve()))
    import torch

    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 5.5 * 2**30 / total))
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    started = time.time()
    pages = build_pages(args.pages)
    print("rendered %d training sheets with %d symbols in %.0f s" % (len(pages), sum(len(b) for _, b in pages), time.time() - started))

    model = build_model(args.weights).to(device).train()
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    rate = 0.02 * args.batch / 64 * 2
    optimiser = torch.optim.SGD([{"params": decay, "weight_decay": 5e-4}, {"params": plain, "weight_decay": 0.0}], lr=rate, momentum=0.9, nesterov=True)
    warm = 300
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
    average = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = random.Random(args.seed)
    workers = ThreadPoolExecutor(8)
    started = time.time()
    for step in range(args.steps):
        if step == int(args.steps * 0.85):
            model.head.use_l1 = True  # YOLOX adds the L1 box loss for the last stretch
        jobs = [(pages[rng.randrange(len(pages))], random.Random(rng.getrandbits(64))) for _ in range(args.batch)]
        tiles = list(workers.map(lambda job: crop(job[0][0], job[0][1], job[1]), jobs))
        images, labels = [t[0] for t in tiles], [targets_of(t[1]) for t in tiles]
        x = torch.from_numpy(np.stack(images)).to(device).unsqueeze(1).expand(-1, 3, -1, -1)
        y = torch.from_numpy(np.stack(labels)).to(device)
        loss = model(x, y)["total_loss"]
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimiser.step()
        schedule.step()
        keep = min(0.998, step / (step + 50))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    average[k].mul_(keep).add_(v, alpha=1 - keep)
                else:
                    average[k].copy_(v)
        if step % 250 == 0 or step == args.steps - 1:
            print("step %5d loss %.3f lr %.5f peak %.2f GB, %.0f s" % (step, float(loss), schedule.get_last_lr()[0], torch.cuda.max_memory_reserved() / 2**30, time.time() - started), flush=True)

    model.load_state_dict(average)
    model.eval()
    torch.save({"model": model.state_dict()}, work / "millwork-yolox-nano.pth")
    model.head.decode_in_inference = True
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.cpu(), torch.zeros(1, 3, TILE, TILE), str(MODEL_PATH), input_names=["images"], output_names=["predictions"], opset_version=17, dynamo=False)

    card = {
        "architecture": "YOLOX-nano", "classes": list(CLASSES), "tile": TILE, "dpi": DPI, "confidence": 0.5,
        "trained_on": "%d synthetic sheets from synth.py, seeds 0 to %d" % (args.pages, args.pages - 1), "steps": args.steps, "batch": args.batch,
        "seed": args.seed, "gpu": torch.cuda.get_device_name(0), "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "training_seconds": round(time.time() - started),
        "yolox_commit": subprocess.run(["git", "-C", args.yolox, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "licence": "YOLOX code and COCO nano weights: Apache-2.0, Copyright Megvii Inc.",
    }
    MODEL_PATH.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print("exported %s; now run with --choose-threshold" % MODEL_PATH.name)


def choose_threshold(sheets: int = 100) -> None:
    """Pick the confidence with the best F1 on the validation sheets and record it in the model card."""
    from .detect import detect_page
    from .evaluate import SPLITS, add, match, scores, truth_boxes

    card_path = MODEL_PATH.with_suffix(".json")
    detector = OnnxDetector(MODEL_PATH, confidence=0.25)
    first, style = SPLITS["validation"]
    pages = []
    for seed in range(first, first + sheets):
        sheet = make_sheet(seed, style)
        ((_, page),) = list(render_pages(sheet.pdf))
        pages.append((detect_page(page, detector), truth_boxes(sheet)))
    results = []
    # merging keeps the most confident box first, so filtering the merged list gives the same result as detecting at the higher threshold
    for confidence in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        total: dict[str, list[int]] = {}
        for found, truth in pages:
            add(total, match([d for d in found if d.confidence >= confidence], truth))
        results.append((scores(total)["all"]["f1"], confidence))
        print("validation confidence %.2f f1 %.4f" % (confidence, results[-1][0]), flush=True)
    best = max(results)[1]
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["confidence"] = best
    card["confidence_chosen_on"] = "%d validation sheets, best F1" % sheets
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
