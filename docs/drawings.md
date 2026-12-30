# Count doors, windows and cabinets on drawing PDFs

![A synthetic floor plan with a box on each of its 5 doors, 12 windows and 7 cabinets](drawings-detections.png)

*A held-out synthetic sheet (test seed 20001) as `detect` marks it up.*

`app/drawings/` renders each PDF page to an image at 110 DPI, cuts it into 640 px tiles that overlap by 256 px, runs a YOLOX-nano detector (ONNX, 3.7 MB, committed in [`model/`](../backend/app/drawings/model/)) on each tile and joins the results. It writes a JSON report with every box in pixels and in PDF points, and a marked-up PNG per page. It is a command line tool beside the other document tools; it is not part of the web app.

The model was trained and measured on synthetic floor plans that `synth.py` draws.

## Run it

```bash
cd backend
pip install -r requirements-drawings.txt
python -m app.drawings sample --seed 20001 --out plan.pdf
python -m app.drawings detect plan.pdf --out out/
```

```
page 1: 5 door, 12 window, 7 cabinet
```

On a Ryzen 7 9800X3D, one 17 by 11 inch sheet takes about 0.14 seconds on CPU after the first (10 sheet average, rendering not counted).

## Measured precision and recall

`python -m app.drawings evaluate --sheets 200`, on 2026-12-30. A detection counts when the label is right and the box overlaps the true one with IoU 0.5 or more. The confidence threshold (0.75) was chosen on 100 separate validation sheets. The full output is in [`model/evaluation.json`](../backend/app/drawings/model/evaluation.json).

**Held-out sheets from the same generator** (seeds 20000 to 20199, never trained on):

| symbol | count | precision | recall |
|---|---|---|---|
| door | 1,127 | 100% | 100% |
| window | 1,885 | 99.8% | 100% |
| cabinet | 3,764 | 100% | 100% |
| all | 6,776 | 99.9% | 100% |

These are near perfect because the test sheets are drawn the same way as the training sheets. A company's own drawing style needs its own labelled sheets to measure and train on.

**A drawing style the model never saw** (seeds 30000 to 30199: smaller scale, hatched walls, dashed door swings, thick door leaves, one diagonal per cabinet, extra window lines):

| symbol | count | precision | recall |
|---|---|---|---|
| door | 1,155 | 100% | 99.7% |
| window | 2,906 | 99.7% | 99.9% |
| cabinet | 4,280 | 88.7% | 99.8% |
| all | 8,341 | 93.8% | 99.8% |

Cabinet precision drops because short pieces of hatched wall look like a cabinet drawn with one diagonal: on the first 40 of these sheets, 84 of the 90 false cabinets were as thin as a wall. The fix would be training sheets with hatched walls.

## A model hosted on Roboflow instead

```bash
export ROBOFLOW_API_KEY=...
python -m app.drawings detect plan.pdf --out out/ --roboflow project/version
```

[`roboflow.py`](../backend/app/drawings/roboflow.py) sends the same tiles to Roboflow's Serverless Cloud API (or a self-hosted Inference server with `--roboflow-url`), with the key in a Bearer header, retries on 429 and 5xx, and no redirects. It was written from the pages saved in [`vendor-contract/roboflow/`](vendor-contract/roboflow/) and is tested against a stand-in server on this machine.

It was also run live once, on 2026-12-30, with a free account: one synthetic sheet through two public models from Roboflow Universe (`floor-plan-f2lla/1` and `floor-plan-wnhb5/4`, both published by other people). Both answered and the client read their boxes. That checked the request and the answer, not accuracy. The YOLOX model above runs locally.

## Retraining

Needs a GPU, `requirements-drawings-train.txt` and a checkout of [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (commit `6ddff48`) with its `yolox_nano.pth` release weights.

```bash
python -m app.drawings.train --yolox ../YOLOX --weights yolox_nano.pth --work runs/drawings
python -m app.drawings.train --choose-threshold
```

The committed model: 700 synthetic sheets, 2,800 steps at batch 16, starting from the COCO weights, 487 seconds on an RTX 5070 Ti with a peak of 4.5 GB of GPU memory.

## Limits

- Three symbol types, in plan view only, drawn the way `synth.py` draws them. Elevations, sections, schedules and text callouts are not read.
- Scale matters: the model learned symbols at about 11 to 22 points per foot rendered at 110 DPI. A much larger or smaller drawing scale needs rescaling or retraining.
- A symbol wider than the 256 px tile overlap (about 2.3 inches on paper) can be cut and missed.
- Measured on vector PDFs; scanned sheets would need their own check.

## Licences

YOLOX and its COCO nano weights are Apache-2.0 (Copyright Megvii Inc.). pypdfium2 (Apache-2.0 or BSD-3), ONNX Runtime (MIT), ReportLab (BSD). No AGPL code is used.
