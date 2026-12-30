"""Make synthetic floor plan PDFs with the boxes of every door, window and cabinet.

All of it is synthetic data. A sheet is a rectangle of walls split into rooms, with doors in the inner walls, windows in the outer walls and cabinet runs along room
walls. It also carries things the detector must not count: stairs, toilets, sinks, tables, desks, shafts drawn as a crossed square, columns, dimension lines, grid
bubbles, notes and a title block.

`style="train"` is what the model learned from. `style="shifted"` changes the drawing habits (smaller scale, dashed door swings, thick door leaves, one diagonal per
cabinet, extra window lines) so the evaluation can show what happens on a drawing style the model never saw.

Geometry is kept in PDF points with the origin at the top left, which maps straight onto the rendered image.
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass, field

from reportlab.pdfgen import canvas

from . import CLASSES

PAGE_W, PAGE_H = 1224.0, 792.0  # 17 x 11 in


@dataclass
class Sheet:
    pdf: bytes
    #: (class index, x0, y0, x1, y1) in points, origin top left
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)

    def pixel_boxes(self, dpi: int) -> list[tuple[int, float, float, float, float]]:
        k = dpi / 72.0
        return [(c, x0 * k, y0 * k, x1 * k, y1 * k) for c, x0, y0, x1, y1 in self.boxes]


def _overlaps(a, b, pad: float = 0.0) -> bool:
    return a[0] < b[2] + pad and a[2] > b[0] - pad and a[1] < b[3] + pad and a[3] > b[1] - pad


class _Plan:
    def __init__(self, seed: int, style: str):
        if style not in ("train", "shifted"):
            raise ValueError("unknown style %r" % style)
        self.rng = random.Random("%s:%d" % (style, seed))
        self.shifted = style == "shifted"
        self.buffer = io.BytesIO()
        self.c = canvas.Canvas(self.buffer, pagesize=(PAGE_W, PAGE_H), invariant=1)
        self.boxes: list[tuple[int, float, float, float, float]] = []
        self.taken: list[tuple[float, float, float, float]] = []
        r = self.rng
        #: points per foot, so the drawing scale
        self.ppf = r.uniform(11.0, 14.0) if self.shifted else r.uniform(13.5, 22.0)
        self.wall = self.ppf * r.uniform(0.4, 0.75)
        self.thin = r.uniform(0.5, 1.1)
        self.wall_style = "hatch" if self.shifted else r.choice(["solid", "grey", "double", "double"])
        self.font = r.choice(["Helvetica", "Courier", "Times-Roman"])

    # drawing primitives, top left origin
    def line(self, x0, y0, x1, y1, width=None, dash=None):
        c = self.c
        c.setLineWidth(self.thin if width is None else width)
        c.setDash(*(dash or ([], 0)))
        c.line(x0, PAGE_H - y0, x1, PAGE_H - y1)
        c.setDash([], 0)

    def rect(self, x0, y0, x1, y1, fill=None, stroke=True, width=None, dash=None):
        c = self.c
        c.setLineWidth(self.thin if width is None else width)
        c.setDash(*(dash or ([], 0)))
        if fill is not None:
            c.setFillGray(fill)
        c.rect(x0, PAGE_H - y1, x1 - x0, y1 - y0, stroke=1 if stroke else 0, fill=1 if fill is not None else 0)
        c.setFillGray(0)
        c.setDash([], 0)

    def circle(self, x, y, radius, fill=None):
        self.c.setLineWidth(self.thin)
        if fill is not None:
            self.c.setFillGray(fill)
        self.c.circle(x, PAGE_H - y, radius, stroke=1, fill=1 if fill is not None else 0)
        self.c.setFillGray(0)

    def ellipse(self, x0, y0, x1, y1):
        self.c.setLineWidth(self.thin)
        self.c.ellipse(x0, PAGE_H - y1, x1, PAGE_H - y0, stroke=1, fill=0)

    def text(self, x, y, value, size=8):
        self.c.setFont(self.font, size)
        self.c.drawString(x, PAGE_H - y, value)

    def arc(self, cx, cy, radius, sx, sy, dash=None):
        """Quarter circle around the hinge (cx, cy) in the quadrant whose signs are sx, sy (top left frame)."""
        start = {(1, -1): 0, (-1, -1): 90, (-1, 1): 180, (1, 1): 270}[(sx, sy)]
        c = self.c
        c.setLineWidth(self.thin * 0.8)
        c.setDash(*(dash or ([], 0)))
        c.arc(cx - radius, PAGE_H - cy - radius, cx + radius, PAGE_H - cy + radius, startAng=start, extent=90)
        c.setDash([], 0)

    # walls
    def wall_rect(self, x0, y0, x1, y1):
        if self.wall_style == "solid":
            self.rect(x0, y0, x1, y1, fill=0.0)
        elif self.wall_style == "grey":
            self.rect(x0, y0, x1, y1, fill=0.6)
        else:
            horizontal = (x1 - x0) >= (y1 - y0)
            width = self.thin * 1.6
            if horizontal:
                self.line(x0, y0, x1, y0, width)
                self.line(x0, y1, x1, y1, width)
            else:
                self.line(x0, y0, x0, y1, width)
                self.line(x1, y0, x1, y1, width)
            if self.wall_style == "hatch":
                step = self.wall * 0.9
                length, depth = (x1 - x0, y1 - y0) if horizontal else (y1 - y0, x1 - x0)
                t = 0.0
                while t + depth <= length:
                    if horizontal:
                        self.line(x0 + t, y1, x0 + t + depth, y0, self.thin * 0.6)
                    else:
                        self.line(x0, y0 + t, x1, y0 + t + depth, self.thin * 0.6)
                    t += step

    def wall_run(self, horizontal: bool, at: float, start: float, end: float, openings: list[tuple[float, float]]):
        """A wall whose centre line is at `at`, drawn from start to end with the openings left empty."""
        half = self.wall / 2
        cursor = start
        for a, b in sorted(openings) + [(end, end)]:
            if a - cursor > 0.5:
                if horizontal:
                    self.wall_rect(cursor, at - half, a, at + half)
                else:
                    self.wall_rect(at - half, cursor, at + half, a)
            cursor = max(cursor, b)

    # symbols that are counted
    def door(self, horizontal: bool, at: float, a: float, b: float, side: int):
        """A door in the opening a..b of the wall centred on `at`, swinging towards `side` (+1 down or right, -1 up or left)."""
        r = self.rng
        width = b - a
        double = width > self.ppf * 4.2
        leaf = width / 2 if double else width
        face = at + side * self.wall / 2
        thick = self.ppf * 0.16 if (self.shifted or r.random() < 0.3) else 0.0
        dash = ([3, 2], 0) if self.shifted else None
        hinges = [(a, 1), (b, -1)] if double else [r.choice([(a, 1), (b, -1)])]
        for hinge, toward in hinges:
            if horizontal:
                if thick:
                    x0, x1 = sorted((hinge, hinge + toward * thick))
                    y0, y1 = sorted((face, face + side * leaf))
                    self.rect(x0, y0, x1, y1)
                else:
                    self.line(hinge, face, hinge, face + side * leaf, self.thin * 1.3)
                self.arc(hinge, face, leaf, toward, side, dash)
            else:
                if thick:
                    y0, y1 = sorted((hinge, hinge + toward * thick))
                    x0, x1 = sorted((face, face + side * leaf))
                    self.rect(x0, y0, x1, y1)
                else:
                    self.line(face, hinge, face + side * leaf, hinge, self.thin * 1.3)
                self.arc(face, hinge, leaf, side, toward, dash)
        self.add("door", self.door_box(horizontal, at, a, b, side))

    def door_box(self, horizontal: bool, at: float, a: float, b: float, side: int):
        """The area of a door: the opening through the wall plus the swing of its leaf or leaves."""
        width = b - a
        leaf = width / 2 if width > self.ppf * 4.2 else width
        low, high = sorted((at - side * self.wall / 2, at + side * (self.wall / 2 + leaf)))
        return (a, low, b, high) if horizontal else (low, a, high, b)

    def window(self, horizontal: bool, at: float, a: float, b: float):
        r = self.rng
        half = self.wall / 2
        lines = [-half, half] + ([-half * 0.35, 0.0, half * 0.35] if self.shifted else r.choice([[0.0], [-half * 0.25, half * 0.25]]))
        for offset in lines:
            if horizontal:
                self.line(a, at + offset, b, at + offset)
            else:
                self.line(at + offset, a, at + offset, b)
        for end in (a, b):
            if horizontal:
                self.line(end, at - half, end, at + half, self.thin * 1.4)
            else:
                self.line(at - half, end, at + half, end, self.thin * 1.4)
        pad = 1.5
        box = (a - pad, at - half - pad, b + pad, at + half + pad) if horizontal else (at - half - pad, a - pad, at + half + pad, b + pad)
        self.add("window", box)

    def cabinet(self, box, upper: bool, along_x: bool, tag: str | None):
        x0, y0, x1, y1 = box
        dash = ([4, 2], 0) if upper else None
        self.rect(x0, y0, x1, y1, dash=dash)
        mark = "diagonal" if self.shifted else self.cabinet_mark
        if mark == "cross":
            self.line(x0, y0, x1, y1, self.thin * 0.7, dash)
            self.line(x0, y1, x1, y0, self.thin * 0.7, dash)
        elif mark == "swing":  # two lines to the middle of one long side, the elevation habit for a door front
            if along_x:
                self.line(x0, y0, (x0 + x1) / 2, y1, self.thin * 0.7, dash)
                self.line(x1, y0, (x0 + x1) / 2, y1, self.thin * 0.7, dash)
            else:
                self.line(x0, y0, x1, (y0 + y1) / 2, self.thin * 0.7, dash)
                self.line(x0, y1, x1, (y0 + y1) / 2, self.thin * 0.7, dash)
        else:
            self.line(x0, y1, x1, y0, self.thin * 0.7, dash)
        if tag:
            self.text((x0 + x1) / 2 - 7, (y0 + y1) / 2 + 2, tag, 5)
        self.add("cabinet", box)

    def add(self, name, box):
        self.boxes.append((CLASSES.index(name), *box))
        self.taken.append(box)

    def free(self, box, pad=2.0) -> bool:
        return not any(_overlaps(box, other, pad) for other in self.taken)

    # the sheet
    def build(self) -> Sheet:
        r = self.rng
        self.cabinet_mark = r.choice(["cross", "cross", "swing"])
        left, top = r.uniform(70, 100), r.uniform(70, 100)
        right, bottom = r.uniform(930, 1010), r.uniform(660, 710)
        rooms, inner = self.split(left, top, right, bottom)

        openings: dict[tuple, list[tuple[float, float]]] = {}
        doors, windows = [], []
        reserved: list[tuple[float, float, float, float]] = []
        outer = [(True, top, left, right, 1), (True, bottom, left, right, -1), (False, left, top, bottom, 1), (False, right, top, bottom, -1)]
        for horizontal, at, start, end, inward in outer:
            joints = [w[1] if w[0] != horizontal else None for w in inner]
            joints = sorted(j for j in joints if j is not None)
            cursor = start + self.wall * 2
            while cursor < end - self.ppf * 4:
                width = self.ppf * r.uniform(2.2, 6.0)
                a, b = cursor, cursor + width
                clear = b < end - self.wall * 2 and not any(a - self.wall * 1.5 < j < b + self.wall * 1.5 for j in joints)
                if clear and r.random() < 0.6:
                    windows.append((horizontal, at, a, b))
                    half = self.wall / 2
                    reserved.append((a, at - half, b, at + half) if horizontal else (at - half, a, at + half, b))
                    openings.setdefault((horizontal, at, start, end), []).append((a, b))
                cursor = b + self.ppf * r.uniform(1.0, 5.0)
        if r.random() < 0.8:  # an entrance door in an outer wall
            horizontal, at, start, end, inward = r.choice(outer)
            width = self.ppf * r.choice([3.0, 3.5, 5.5])
            for _ in range(20):
                a = r.uniform(start + self.wall * 2, end - width - self.wall * 2)
                swing = self.door_box(horizontal, at, a, a + width, inward)
                if not any(_overlaps(swing, other, 2.0) for other in reserved) and not any(
                        _overlaps((a, 0, a + width, 1), (o[0], 0, o[1], 1), self.wall * 2) for o in openings.get((horizontal, at, start, end), [])):
                    reserved.append(swing)
                    doors.append((horizontal, at, a, a + width, inward, (horizontal, at, start, end)))
                    openings.setdefault((horizontal, at, start, end), []).append((a, a + width))
                    break

        for horizontal, at, start, end in inner:
            span = end - start - self.wall * 3
            width = self.ppf * (r.uniform(4.6, 6.0) if r.random() < 0.15 else r.uniform(2.4, 3.5))
            if span <= width:
                continue
            for _ in range(20):  # a swing that would cross another symbol is moved, and dropped when no spot is free
                a = r.uniform(start + self.wall * 1.5, end - self.wall * 1.5 - width)
                side = r.choice([1, -1])
                swing = self.door_box(horizontal, at, a, a + width, side)
                if not any(_overlaps(swing, other, 2.0) for other in reserved):
                    reserved.append(swing)
                    doors.append((horizontal, at, a, a + width, side, (horizontal, at, start, end)))
                    openings.setdefault((horizontal, at, start, end), []).append((a, a + width))
                    break

        for horizontal, at, start, end, _ in outer:
            self.wall_run(horizontal, at, start - self.wall / 2, end + self.wall / 2, openings.get((horizontal, at, start, end), []))
        for horizontal, at, start, end in inner:
            self.wall_run(horizontal, at, start, end, openings.get((horizontal, at, start, end), []))
        for horizontal, at, a, b in windows:
            self.window(horizontal, at, a, b)
        for horizontal, at, a, b, side, _ in doors:
            self.door(horizontal, at, a, b, side)

        for room in rooms:
            self.furnish(room)
        self.annotate(left, top, right, bottom, rooms)
        self.c.showPage()
        self.c.save()
        return Sheet(self.buffer.getvalue(), self.boxes)

    def split(self, left, top, right, bottom):
        r = self.rng
        rooms = [(left, top, right, bottom)]
        inner = []
        minimum = self.ppf * 9
        for _ in range(r.randint(3, 7)):
            rooms.sort(key=lambda q: (q[2] - q[0]) * (q[3] - q[1]), reverse=True)
            x0, y0, x1, y1 = rooms[0]
            vertical = (x1 - x0) > (y1 - y0)
            span = (x1 - x0) if vertical else (y1 - y0)
            if span < minimum * 2:
                break
            cut = (x0 if vertical else y0) + r.uniform(minimum, span - minimum)
            rooms.pop(0)
            if vertical:
                inner.append((False, cut, y0, y1))
                rooms += [(x0, y0, cut, y1), (cut, y0, x1, y1)]
            else:
                inner.append((True, cut, x0, x1))
                rooms += [(x0, y0, x1, cut), (x0, cut, x1, y1)]
        return rooms, inner

    def furnish(self, room):
        r = self.rng
        inset = self.wall / 2 + 1
        x0, y0, x1, y1 = room[0] + inset, room[1] + inset, room[2] - inset, room[3] - inset
        f = self.ppf

        for side in r.sample(["top", "bottom", "left", "right"], k=r.choice([0, 1, 1, 2])):
            upper = r.random() < 0.3
            depth = f * (1.1 if upper else 2.0)
            along_x = side in ("top", "bottom")
            length = (x1 - x0) if along_x else (y1 - y0)
            cursor = r.uniform(0, length * 0.3)
            for _ in range(r.randint(2, 6)):
                width = f * r.choice([1.5, 2.0, 2.5, 3.0])
                if cursor + width > length:
                    break
                if along_x:
                    by = y0 if side == "top" else y1 - depth
                    box = (x0 + cursor, by, x0 + cursor + width, by + depth)
                else:
                    bx = x0 if side == "left" else x1 - depth
                    box = (bx, y0 + cursor, bx + depth, y0 + cursor + width)
                if self.free(box, -0.5):
                    tag = ("%s%d" % ("W" if upper else "B", int(width / f * 12))) if r.random() < 0.4 else None
                    self.cabinet(box, upper, along_x, tag)
                cursor += width

        for _ in range(r.randint(2, 5)):
            kind = r.choice(["table", "desk", "toilet", "sink", "stairs", "shaft", "column", "bed", "counter"])
            w, h = {
                "table": (f * 4, f * 4), "desk": (f * 5, f * 2.5), "toilet": (f * 1.6, f * 2.4), "sink": (f * 2, f * 1.6), "stairs": (f * 8, f * 3.5),
                "shaft": (f * 3.5, f * 3.5), "column": (f * 1.0, f * 1.0), "bed": (f * 5, f * 6.5), "counter": (f * 6, f * 2),
            }[kind]
            if x1 - x0 < w + 4 or y1 - y0 < h + 4:
                continue
            bx, by = r.uniform(x0 + 2, x1 - w - 2), r.uniform(y0 + 2, y1 - h - 2)
            box = (bx, by, bx + w, by + h)
            if not self.free(box, 4.0):
                continue
            self.taken.append(box)
            self.distractor(kind, box)

    def distractor(self, kind, box):
        r = self.rng
        x0, y0, x1, y1 = box
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        if kind == "table":
            self.circle(cx, cy, w * 0.3)
            for dx, dy in ((0, -0.42), (0, 0.42), (-0.42, 0), (0.42, 0)):
                self.circle(cx + dx * w, cy + dy * h, w * 0.08)
        elif kind == "desk":
            self.rect(x0, y0, x1, y0 + h * 0.65)
            self.circle(cx, y1 - h * 0.15, h * 0.15)
        elif kind == "toilet":
            self.rect(x0, y0, x1, y0 + h * 0.3)
            self.ellipse(x0 + w * 0.12, y0 + h * 0.3, x1 - w * 0.12, y1)
        elif kind == "sink":
            self.rect(x0, y0, x1, y1)
            self.ellipse(x0 + w * 0.15, y0 + h * 0.18, x1 - w * 0.15, y1 - h * 0.18)
        elif kind == "stairs":
            self.rect(x0, y0, x1, y1)
            steps = r.randint(7, 11)
            for i in range(1, steps):
                self.line(x0 + w * i / steps, y0, x0 + w * i / steps, y1)
            self.line(x0 + 3, cy, x1 - 3, cy)
            self.text(x1 - 16, cy - 2, "UP", 6)
        elif kind == "shaft":  # crossed like a cabinet, but square, large and double framed
            self.rect(x0, y0, x1, y1, width=self.thin * 2)
            self.rect(x0 + 3, y0 + 3, x1 - 3, y1 - 3)
            self.line(x0 + 3, y0 + 3, x1 - 3, y1 - 3)
            self.line(x0 + 3, y1 - 3, x1 - 3, y0 + 3)
        elif kind == "column":
            if r.random() < 0.5:
                self.rect(x0, y0, x1, y1, fill=0.0)
            else:
                self.circle(cx, cy, w / 2, fill=0.5)
        elif kind == "bed":
            self.rect(x0, y0, x1, y1)
            self.rect(x0 + w * 0.1, y0 + h * 0.06, x0 + w * 0.45, y0 + h * 0.2)
            self.rect(x0 + w * 0.55, y0 + h * 0.06, x0 + w * 0.9, y0 + h * 0.2)
            self.line(x0, y0 + h * 0.3, x1, y0 + h * 0.3)
        else:  # a plain counter: a long rectangle with no cabinet mark
            self.rect(x0, y0, x1, y1)

    def annotate(self, left, top, right, bottom, rooms):
        r = self.rng
        names = ["OFFICE", "KITCHEN", "STORAGE", "LOBBY", "BREAK RM", "CONF 101", "RECEPTION", "COPY", "CLOSET", "WORK RM"]
        for x0, y0, x1, y1 in rooms:
            self.text((x0 + x1) / 2 - 20, (y0 + y1) / 2, r.choice(names), r.uniform(7, 10))
            if r.random() < 0.5:
                self.text((x0 + x1) / 2 - 12, (y0 + y1) / 2 + 11, "%d SF" % r.randint(60, 600), 6)
        y = top - r.uniform(28, 42)
        cuts = sorted({left, right, *[q[0] for q in rooms], *[q[2] for q in rooms]})
        self.line(left, y, right, y)
        for a, b in zip(cuts, cuts[1:]):
            self.line(a, y - 6, a, y + 12)
            self.line(a - 3, y + 3, a + 3, y - 3, self.thin * 1.5)
            if b - a > 30:
                feet = (b - a) / self.ppf
                self.text((a + b) / 2 - 10, y - 3, "%d'-%d\"" % (int(feet), int(feet % 1 * 12)), 7)
        self.line(right, y - 6, right, y + 12)
        for i, x in enumerate(cuts[: r.randint(2, 4)]):
            self.circle(x, bottom + 34, 9)
            self.text(x - 3, bottom + 37, "ABCDEF"[i], 8)
            self.line(x, bottom + 12, x, bottom + 25, self.thin * 0.6, ([6, 2, 1, 2], 0))
        self.rect(1040, 30, 1194, 762, width=1.5)
        for i, value in enumerate(["SAMPLE MILLWORK CO.", "SAMPLE PROJECT", "FLOOR PLAN", "SHEET A-%d" % r.randint(101, 420), "SCALE AS NOTED", "SYNTHETIC SHEET"]):
            self.line(1040, 80 + i * 40, 1194, 80 + i * 40)
            self.text(1048, 72 + i * 40, value, 8)
        for i in range(r.randint(3, 8)):
            self.text(1048, 360 + i * 14, "%d. VERIFY IN FIELD." % (i + 1), 7)


def make_sheet(seed: int, style: str = "train") -> Sheet:
    """One sheet. The same seed and style always give the same PDF bytes and boxes."""
    return _Plan(seed, style).build()
