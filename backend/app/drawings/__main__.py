"""Command line for drawing symbol counts.

    python -m app.drawings sample   --seed 7 --out plan.pdf
    python -m app.drawings detect   plan.pdf --out out/ [--confidence 0.5]
    python -m app.drawings detect   plan.pdf --out out/ --roboflow project/version     (needs ROBOFLOW_API_KEY)
    python -m app.drawings evaluate --sheets 200 [--out eval.json]

`detect` writes `report.json` and one marked-up PNG per page into the output folder and prints the counts. It exits 2 for a file or a service it cannot use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import DPI
from .detect import MODEL_PATH, OnnxDetector, counts, detect_page, overlay, page_report
from .render import DrawingError, render_pages
from .roboflow import BASE_URL, RoboflowDetector, RoboflowError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.drawings", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="write a synthetic floor plan to try the detector on")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--style", choices=["train", "shifted"], default="train")
    s.add_argument("--out", required=True)
    d = sub.add_parser("detect", help="count doors, windows and cabinets in a PDF")
    d.add_argument("pdf")
    d.add_argument("--out", required=True, help="folder for report.json and the marked-up pages")
    d.add_argument("--confidence", type=float, help="drop detections below this (the local model has its own default)")
    d.add_argument("--model", default=str(MODEL_PATH), help="local ONNX model")
    d.add_argument("--roboflow", metavar="PROJECT/VERSION", help="use a model hosted on Roboflow instead")
    d.add_argument("--roboflow-url", default=BASE_URL, help="a self-hosted Roboflow Inference server")
    e = sub.add_parser("evaluate", help="precision and recall on synthetic sheets the model never saw")
    e.add_argument("--sheets", type=int, default=200)
    e.add_argument("--model", default=str(MODEL_PATH))
    e.add_argument("--out", help="also write the result as JSON")
    args = parser.parse_args(argv)

    try:
        if args.command == "sample":
            from .synth import make_sheet

            sheet = make_sheet(args.seed, args.style)
            Path(args.out).write_bytes(sheet.pdf)
            print("wrote %s with %d symbols" % (args.out, len(sheet.boxes)))
            return 0
        if args.command == "evaluate":
            from .evaluate import evaluate

            detector = OnnxDetector(args.model)
            result = {"confidence": detector.confidence, "splits": [evaluate(detector, split, args.sheets) for split in ("test", "shifted")]}
            text = json.dumps(result, indent=2)
            print(text)
            if args.out:
                Path(args.out).write_text(text + "\n", encoding="utf-8")
            return 0

        if args.roboflow:
            options = {} if args.confidence is None else {"confidence": args.confidence}
            detector = RoboflowDetector(args.roboflow, base_url=args.roboflow_url, **options)
        else:
            detector = OnnxDetector(args.model, confidence=args.confidence)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        pages = []
        for number, page in render_pages(args.pdf):
            found = detect_page(page, detector)
            overlay(page, found).save(out / ("page-%03d.png" % number))
            pages.append(page_report(number, found))
            print("page %d: %s" % (number, ", ".join("%d %s" % (n, label) for label, n in counts(found).items())))
        report = {"file": Path(args.pdf).name, "dpi": DPI, "model": args.roboflow or Path(args.model).name, "pages": pages}
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0
    except (DrawingError, RoboflowError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
