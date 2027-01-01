"""Builds RustBM's missile models, nine of its block models and their textures: python art/shapes.py

A shape is a stack of eight-sided sections and boxes; each face gets its own painted patch on the model's sheet.
The display settings (size in hand, in the menu and in flight) of a model that is there already stay as they are.
"""
import colorsys
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "content" / "assets" / "rustbm"
PX = 2  # pixels per model unit
TAN = math.tan(math.pi / 8)
OPPOSITE = ("east", "west"), ("north", "south")


def ramp(colour):
    """Five tones of a colour, dark to light; shadows turn to blue, lights to yellow."""
    h, l, s = colorsys.rgb_to_hls(*(int(colour[i:i + 2], 16) / 255 for i in (0, 2, 4)))
    tones = []
    for step, turn in ((.42, .03), (.68, .015), (1, 0), (1.25, -.012), (1.55, -.025)):
        light = min(.95, l * step + (.04 if step > 1 else 0))
        tones.append([round(c * 255) for c in colorsys.hls_to_rgb((h + turn * (1 if .1 < h < .66 else -1)) % 1, light, s * (1 if step <= 1 else .9))])
    return np.array(tones, np.uint8)


SIGNS = {
    "bolt": ["..##.", ".##..", "#####", "..##.", ".#..."],
    "atom": ["##.##", "##.##", "..#..", ".###.", ".###."],
    "skull": [".###.", "#.#.#", "#####", ".###.", ".#.#."],
    "flame": ["..#..", ".##..", ".####", "#####", ".###."],
    "snow": ["#.#.#", ".###.", "#####", ".###.", "#.#.#"],
    "up": ["..#..", ".###.", "#.#.#", "..#..", "..#.."],
    "out": ["#...#", ".#.#.", ".....", ".#.#.", "#...#"],
    "cross": ["..#..", "..#..", "#####", "..#..", "..#.."],
    "eye": [".###.", "#...#", "#.#.#", "#...#", ".###."],
    "aim": ["..#..", ".#.#.", "#.#.#", ".#.#.", "..#.."],
    "drop": ["..#..", ".##..", ".###.", "#####", ".###."],
}


class Paint:
    """How a face is painted: a colour, a style and a second colour for the style's marks."""

    def __init__(self, colour, style="plain", mark="20242c", sign=None):
        self.key = colour, style, mark, sign
        self.tones, self.style, self.mark, self.sign = ramp(colour), style, ramp(mark), sign

    def draw(self, w, h):
        y, x = np.mgrid[:h, :w]
        tone = np.full((h, w), 2)
        noise = (x * 7 + y * 13 + x * y * 5 + w * 3) % 17
        tone[noise == 0] = 1
        tone[noise == 9] = 3
        if self.style == "flat":
            return np.dstack([self.tones[np.full((h, w), 3)], np.full((h, w), 255, np.uint8)])
        if w > 2:
            tone[:, 0], tone[:, -1] = 3, 1
        if h > 2:
            tone[0], tone[-1] = 4, 0
        out = self.tones[tone].copy()
        cx, cy = (w - 1) / 2, (h - 1) / 2
        ring = np.maximum(abs(x - cx), abs(y - cy))
        far = np.hypot((x - cx) / max(w, 1), (y - cy) / max(h, 1)) * 2
        if self.style == "panel" and w > 4 and h > 4:
            edge = ((x == 1) | (x == w - 2) | (y == 1) | (y == h - 2)) & (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
            out[edge] = self.tones[1]
            for a in (1, w - 2):
                for b in (1, h - 2):
                    out[b, a] = self.tones[4]
            if h > 16:
                out[h // 2], out[h // 2 + 1] = self.tones[0], self.tones[3]
        elif self.style == "ribs":
            out[y % 4 == 3], out[y % 4 == 0] = self.tones[0], self.tones[4]
        elif self.style == "flutes":
            out[x % 3 == 2] = self.tones[1]
            out[x % 3 == 0] = self.tones[3]
        elif self.style == "hazard":
            out[(x + y) % 6 < 3] = self.mark[2]
        elif self.style == "band":
            inside = (y >= h // 2 - 1) & (y <= h // 2)
            out[inside] = self.mark[3]
        elif self.style == "vent":
            slit = (y % 3 == 1) & (x > 0) & (x < w - 1)
            out[slit] = self.mark[0]
        elif self.style == "coil":
            out[:] = self.tones[np.array([4, 2, 0])[y % 3]]
        elif self.style == "grid":
            out[:] = self.mark[1]
            out[(x % 3 == 0) | (y % 3 == 0)] = self.tones[2]
            out[(x % 3 == 0) & (y % 3 == 0)] = self.tones[4]
        elif self.style == "glow":
            out[:] = self.tones[np.clip((4.6 - far * 2.6).astype(int), 1, 4)]
        elif self.style == "jet":
            out[:] = self.tones[1]
            out[far < .95], out[far < .72] = [214, 92, 30], [255, 176, 64]
            out[far < .36] = [255, 244, 190]
        elif self.style == "crystal":
            out[:] = self.tones[np.clip(4 - ((x * 2 + y) % 9) // 2, 1, 4)]
        elif self.style == "glass":
            out[(x + y) % 7 < 2] = self.tones[4]
        elif self.style == "bore":
            out[ring < min(w, h) / 2 - 1] = self.mark[0]
        elif self.style == "screen":
            out[:] = ramp("3a414d")[1]
            inner = (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
            out[inner] = self.tones[0]
            out[inner & (y % 3 == 2) & ((x * 5 + y * 3) % 7 < 4)] = self.tones[3]
        elif self.style == "map":
            inner = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2)
            out[inner] = self.mark[1]
            out[inner & ((x % 6 == 2) | (y % 6 == 2))] = self.mark[2]
            land = np.sin(x * .55 + 1) + np.cos(y * .48) + np.sin((x + y) * .3) > .75
            out[inner & land] = self.tones[3]
            out[inner & (abs(ring - min(w, h) * .2) < .6)] = [240, 84, 60]
        elif self.style == "keys":
            out[:] = self.tones[1]
            out[(x % 2 == 1) & (y % 2 == 1) & (x < w - 1) & (y < h - 1)] = self.mark[4]
        if self.sign and w >= 5 and h >= 7:
            top, left = h // 2 - 2, (w - 5) // 2
            out[max(0, top - 1):top + 6] = self.tones[1]
            for b, row in enumerate(SIGNS[self.sign]):
                for a, c in enumerate(row):
                    if c == "#":
                        out[top + b, left + a] = self.mark[3]
        return np.dstack([out, np.full((h, w), 255, np.uint8)])


def flat(paint):
    """A lid's paint: the slabs of a section overlap there, so a border or a pattern would show as a star."""
    return paint if paint.style in ("jet", "glow", "bore") else Paint(paint.key[0], "flat")


P = Paint
STEEL, DARK, JET = P("8d949e", "panel"), P("3f454f"), P("555b66", "jet")


class Model:
    def __init__(self):
        self.boxes = []

    def box(self, lo, hi, paint, top=None, bottom=None, turn=None, skip=(), **own):
        """One box. own: a paint for a single face, such as north=. turn: (axis, degrees, origin)."""
        lo, hi = [round(v, 4) for v in lo], [round(v, 4) for v in hi]
        assert all(-16 <= a < b <= 32 for a, b in zip(lo, hi)), (lo, hi)
        paints = {side: own.get(side, paint) for side in ("north", "south", "east", "west")}
        paints |= {"up": top or paint, "down": bottom or top or paint}
        self.boxes.append((lo, hi, {k: v for k, v in paints.items() if k not in skip}, turn))

    def oct(self, y0, y1, r, paint, top=None, bottom=None, at=(8, 8)):
        """An eight-sided section: r is the distance from the middle to a side."""
        a, (cx, cz) = r * TAN, at
        top, bottom = (flat(p or paint) for p in (top, bottom or top))
        for n, turn in enumerate((None, ("y", 45, [cx, 8, cz]))):
            d = .02 * n
            self.box((cx - r, y0 + d, cz - a), (cx + r, y1 - d, cz + a), paint, top, bottom, turn, OPPOSITE[1])
            self.box((cx - a, y0 + d + .01, cz - r), (cx + a, y1 - d - .01, cz + r), paint, top, bottom, turn, OPPOSITE[0])

    def around(self, lo, hi, paint, count=4, start=0, top=None, **own):
        """The same box at each of 4 sides (or 4 corners with start=45, or all 8)."""
        for n in range(count):
            angle = start + n * 360 // count
            quarter, rest = divmod(angle, 90)
            (x0, y0, z0), (x1, y1, z1) = lo, hi
            for _ in range(quarter % 4):
                x0, z0, x1, z1 = z0, 16 - x1, z1, 16 - x0
            self.box((x0, y0, z0), (x1, y1, z1), paint, top, turn=("y", rest, [8, 8, 8]) if rest else None, **own)

    def fins(self, steps, paint, start=0, thick=.6):
        """Two crossed plates for each (y0, y1, half width): four fins."""
        t = thick / 2
        turn = ("y", start, [8, 8, 8]) if start else None
        for y0, y1, r in steps:
            self.box((8 - r, y0, 8 - t), (8 + r, y1, 8 + t), paint, turn=turn)
            self.box((8 - t, y0 + .01, 8 - r), (8 + t, y1 - .01, 8 + r), paint, turn=turn)

    def hoop(self, y0, y1, r, paint, thick=.7):
        """An open eight-sided ring."""
        a = r * TAN + .05
        self.around((8 + r - thick, y0, 8 - a), (8 + r, y1, 8 + a), paint, 8)

    def save(self, kind, name, texture):
        size, patches = 64, {}
        for lo, hi, paints, _ in self.boxes:
            for side, paint in paints.items():
                x, y, z = (max(1, round((b - a) * PX)) for a, b in zip(lo, hi))
                w, h = {"u": (x, z), "d": (x, z), "n": (x, y), "s": (x, y), "e": (z, y), "w": (z, y)}[side[0]]
                patches.setdefault((paint.key, w, h), paint)
        while True:
            places, x, y, row = {}, 0, 0, 0
            for key in sorted(patches, key=lambda k: (-k[2], -k[1], str(k[0]))):
                _, w, h = key
                if x + w > size:
                    x, y, row = 0, y + row, 0
                places[key] = x, y
                x, row = x + w, max(row, h)
            if y + row <= size and max(k[1] for k in patches) <= size:
                break
            size *= 2
        sheet = np.zeros((size, size, 4), np.uint8)
        for (key, w, h), (x, y) in places.items():
            sheet[y:y + h, x:x + w] = patches[key, w, h].draw(w, h)
        Image.fromarray(sheet).save(ASSETS / "textures" / f"{texture}.png", optimize=True)
        elements = []
        for lo, hi, paints, turn in self.boxes:
            faces = {}
            for side, paint in paints.items():
                x, y, z = (max(1, round((b - a) * PX)) for a, b in zip(lo, hi))
                w, h = {"u": (x, z), "d": (x, z), "n": (x, y), "s": (x, y), "e": (z, y), "w": (z, y)}[side[0]]
                u, v = places[paint.key, w, h]
                faces[side] = {"uv": [round(c * 16 / size, 4) for c in (u, v, u + w, v + h)], "texture": "#all"}
            element = {"from": lo, "to": hi, "faces": faces}
            if turn:
                element["rotation"] = {"origin": turn[2], "axis": turn[0], "angle": turn[1]}
            elements.append(element)
        path = ASSETS / "models" / kind / f"{name}.json"
        old = json.loads(path.read_text(encoding="utf-8"))
        old["textures"] = {"all": f"rustbm:{texture}", "particle": f"rustbm:{texture}"}
        old["elements"] = elements
        path.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8", newline="\n")
        return size


def cone(m, y, r, paint, steps=4, top=32, tip=None):
    """A stepped point from y to the top of the model."""
    for n in range(steps):
        a, b = (y + (top - y) * k / steps for k in (n, n + 1))
        m.oct(a, b, max(.5, r * (1 - ((n + .6) / steps) ** 1.5)), tip if tip and n == steps - 1 else paint)


def bell(m, y, r, paint=DARK):
    """The engine under a body that starts at y."""
    m.oct(y - 1.5, y, r * .55, paint)
    m.oct(-16, y - 1.5, r * .8, P("59606c", "ribs"), bottom=JET)


def condensed(m):
    hull, band = P("7c8a4e", "panel"), P("d9c48a", "band", "9c3b2e")
    bell(m, -12, 4)
    m.oct(-12, 14, 3.6, hull)
    m.oct(14, 17, 4, band)
    m.oct(17, 26, 3.6, P("7c8a4e", "panel", "e9d9a0", "aim"))
    m.oct(26, 30, 2.8, P("9c3b2e")), m.oct(30, 32, 1.6, P("c9cdd3"))
    m.fins([(-14, -6, 7.5), (-6, -2, 5.5)], P("5b6738"), 45)


def shrapnel(m):
    hull = P("8a8f98", "panel")
    bell(m, -12, 3.5)
    m.oct(-12, 8, 3.2, hull)
    m.oct(8, 24, 3.8, P("5c626d", "flutes"))
    for y in (10, 15, 20):
        m.around((11.6, y, 7.3), (12.6, y + 1.6, 8.7), P("d08a3c"), 8)
    m.oct(24, 28, 3, P("d08a3c", "band")), m.oct(28, 32, 1.5, hull)
    m.fins([(-15, -9, 6.5)], P("d08a3c"))


def incendiary(m):
    tank = P("c9521f", "panel", "ffd36b", "flame")
    bell(m, -12, 3.6)
    m.oct(-12, -2, 3.2, P("4a4f59", "panel"))
    m.oct(-2, 20, 4, tank, P("8b3413")), m.oct(8, 10, 4.3, P("f0b03c", "hazard", "2a2420"))
    m.oct(20, 23, 2.4, P("4a4f59", "vent")), m.oct(23, 27, 3.2, P("e9a13b"))
    m.oct(27, 30, 1.4, DARK), m.oct(30, 32, 2, P("4a4f59"), P("ff9a3d", "glow"))
    m.fins([(-14, -7, 6.8), (-7, -4, 4.8)], P("8b3413"))


def chemical(m):
    bell(m, -12, 3.4)
    m.oct(-12, 24, 2.6, P("6b7466", "panel"))
    for y in (-8, 2, 12):
        m.oct(y, y + 8, 4.2, P("9fb53a", "ribs"), P("c9dc5c"))
    m.around((10.4, -8, 7.5), (13, 20, 8.5), P("4b5348"), 2)
    m.oct(24, 28, 3.2, P("9fb53a", "panel", "25301a", "skull")), m.oct(28, 32, 1.8, P("dbe879", "glass"))
    m.fins([(-15, -10, 7)], P("4b5348"), 45)


def anvil(m):
    iron = P("4c5059", "panel")
    bell(m, -12, 3.4)
    m.oct(-12, 18, 2.9, P("787e89", "panel")), m.oct(2, 5, 3.3, P("d0b25a", "band"))
    m.box((4.5, 18, 5.5), (11.5, 20, 10.5), iron), m.box((6, 20, 6.5), (10, 25, 9.5), iron)
    m.box((3, 25, 5), (13, 30, 11), iron, P("9097a3")), m.box((1.5, 26.5, 6.5), (3, 29.5, 9.5), P("6b707b"))
    m.box((5, 30, 7), (11, 32, 9), P("6b707b"))
    m.fins([(-15, -8, 6.5)], P("4c5059"), 45, 1)


def repulsive(m):
    hull, lit = P("3d6fc2", "panel", "d6e8ff", "out"), P("8fd0ff", "glow")
    bell(m, -12, 3.6)
    m.oct(-12, 22, 2.8, hull)
    for y in (-4, 6, 16):
        m.oct(y, y + 1.5, 4.2, lit)
        m.around((11.2, y - 1, 7), (12.6, y + 2.5, 9), P("dfe5ee"), 4, 45)
    m.oct(22, 24, 4.6, P("dfe5ee"), lit), m.oct(24, 29, 2, hull), m.oct(29, 32, 3, lit)
    m.fins([(-15, -9, 7)], P("2b4f8e"))


def attractive(m):
    red, tip = P("c23a3a", "panel"), P("dfe3ea")
    bell(m, -12, 3.6)
    m.oct(-12, 14, 3.1, P("7e2630", "panel", "ffd0c8", "aim")), m.oct(0, 3, 3.5, P("dfe3ea", "band", "c23a3a"))
    m.box((3, 14, 5.8), (13, 18.5, 10.2), red)
    for x in (3, 9.8):
        m.box((x, 18.5, 5.8), (x + 3.2, 28, 10.2), red), m.box((x, 28, 5.8), (x + 3.2, 32, 10.2), tip, P("ffb0a0", "glow"))
    m.box((7.5, 18.5, 7.5), (8.5, 24, 8.5), P("ffb0a0", "glow"))
    m.fins([(-15, -9, 7), (-9, -6, 5)], P("7e2630"), 45)


def homing(m):
    hull = P("e4e7ec", "panel")
    bell(m, -12, 2.8)
    m.oct(-12, 22, 2.4, hull), m.oct(-3, 0, 2.7, P("2f8f6b", "band")), m.oct(12, 20, 2.7, P("e4e7ec", "panel", "2f8f6b", "aim"))
    m.oct(22, 25, 2.8, P("3b424c", "vent")), m.oct(25, 29, 2.3, P("4fe0a8", "glass")), m.oct(29, 32, 1.3, P("a6ffdc", "glow"))
    m.fins([(-15, -7, 6.8), (-7, -3, 4.6)], P("2f8f6b")), m.fins([(16, 19, 5.2)], P("2f8f6b"), 45)


def fragmentation(m):
    bell(m, -12, 4.5)
    m.oct(-12, 0, 4, P("6a5a48", "panel"))
    m.oct(0, 24, 2, P("2e2a27"))
    for n, y in enumerate((0, 6, 12, 18)):
        m.around((9.4, y + .3, 6.3), (12.6, y + 5.7, 9.7), P(("a8743f", "8c5f35")[n % 2], "panel"), 4, 45 * (n % 2))
    m.oct(24, 27, 4, P("e0c070", "hazard")), cone(m, 27, 3.5, P("6a5a48"), 3)
    m.fins([(-15, -6, 7.2)], P("8c5f35"))


def contagious(m):
    bell(m, -12, 4)
    m.oct(-12, 22, 2.8, P("4f7a3a", "panel"))
    m.around((10.6, -6, 6.5), (13.6, 12, 9.5), P("a7d84a", "glass"), 4, top=P("33402c"))
    m.around((10.9, -7.5, 6.8), (13.3, 14, 9.2), P("33402c"), 4)
    m.oct(14, 20, 3.4, P("4f7a3a", "panel", "d8ff8a", "skull"))
    m.oct(22, 24, 4, P("33402c")), m.oct(24, 29, 3.3, P("a7d84a", "glow")), m.oct(29, 32, 1.6, P("33402c"))
    m.fins([(-15, -10, 7)], P("33402c"), 45)


def sonic(m):
    hull, horn = P("3c8f99", "panel"), P("d8dde4", "flutes")
    bell(m, -12, 4)
    m.oct(-12, 16, 3, hull), m.oct(2, 6, 3.5, P("22292f", "vent", "7fe7f2"))
    for y, r in ((16, 2.2), (19, 3.2), (22, 4.4), (25, 5.6)):
        m.oct(y, y + 3, r, horn, P("22292f", "bore"))
    m.oct(28, 29, 6.4, P("7fe7f2"), P("22292f", "bore")), m.oct(29, 32, 1.4, P("7fe7f2", "glow"))
    m.fins([(-15, -8, 6.5)], P("276870"), 45)


def breaching(m):
    bell(m, -12, 4.6)
    m.oct(-12, 10, 4, P("b0802f", "panel")), m.oct(-1, 2, 4.4, P("e8b93c", "hazard"))
    m.oct(10, 13, 4.8, P("555b66", "ribs"))
    for n in range(7):
        r = 4.3 - n * .55
        m.box((8 - r, 13 + n * 2.7, 8 - r), (8 + r, 15.7 + n * 2.7, 8 + r), P(("aab1bd", "868d99")[n % 2], "ribs"),
              turn=("y", (0, 22.5, 45, -22.5)[n % 4], [8, 8, 8]) if n % 4 else None)
    m.fins([(-15, -7, 7.5)], P("7a5720"), 0, 1)


def rejuvenation(m):
    white = P("eef2ee", "panel", "3fae6a", "cross")
    bell(m, -12, 4)
    m.oct(-12, 6, 3.4, white), m.oct(6, 8, 4, P("3fae6a"))
    m.oct(8, 20, 2.4, P("8ff0b4", "glow")), m.around((10.6, 8, 7.4), (11.8, 20, 8.6), P("eef2ee"), 4, 45)
    m.oct(20, 22, 4, P("3fae6a")), cone(m, 22, 3.5, white, 4, tip=P("8ff0b4"))
    m.hoop(-14, -9, 6.6, P("3fae6a")), m.fins([(-13, -10, 6.2)], P("eef2ee"))


def cluster(m, hull="5f7f9e", mark="f2e2a8", load="c9cfd8", sign="out"):
    bell(m, -12, 4.6)
    m.oct(-12, 4, 3.8, P(hull, "panel", mark, sign)), m.oct(4, 6, 4.8, P(mark, "hazard"))
    m.oct(6, 24, 1.3, DARK)
    for y in (6.5, 15.5):
        m.around((10, y, 7), (12, y + 6, 9), P(load, "panel"), 4, 0), m.around((10.5, y + 6, 7.5), (11.5, y + 8, 8.5), P(mark), 4, 0)
    m.oct(24, 26, 4.8, P(mark, "hazard")), cone(m, 26, 4.4, P(hull), 3)
    m.fins([(-15, -8, 7), (-8, -5, 5.4)], P(hull), 45)


def nuclear_cluster(m):
    cluster(m, "4d5245", "f0c62e", "d8b02a", "atom")
    m.hoop(13.8, 15.2, 5.2, P("f0c62e"))


def thermobaric(m):
    bell(m, -12, 3.4)
    m.oct(-12, 24, 2.4, P("52565f", "panel"))
    for x in (4.1, 11.9):
        m.oct(-10, 14, 2.1, P("d9713a", "panel"), P("f3b070"), at=(x, 8)), m.oct(14, 17, 1.3, P("f3b070"), at=(x, 8))
    m.box((2.5, 0, 5.4), (13.5, 1.5, 10.6), DARK), m.box((2.5, 9, 5.4), (13.5, 10.5, 10.6), DARK)
    m.oct(20, 26, 3.3, P("d9713a", "panel", "ffe0a0", "flame")), cone(m, 26, 2.9, P("52565f"), 3)
    m.fins([(-15, -10, 5)], P("52565f"), 45)


def nuclear(m):
    hull = P("d9b32b", "panel")
    bell(m, -12, 3.6)
    m.oct(-12, 0, 3, P("3a3f47", "panel")), m.oct(0, 2, 3.7, P("d9b32b", "hazard"))
    m.oct(2, 20, 4.3, P("d9b32b", "panel", "1c1e22", "atom")), m.oct(20, 22, 3.7, P("d9b32b", "hazard"))
    m.oct(22, 26, 4, hull), m.oct(26, 29.5, 3, hull), m.oct(29.5, 32, 1.7, P("3a3f47"))
    m.fins([(-15, -9, 4.6)], P("3a3f47"), 45), m.hoop(-15, -11, 4.6, P("d9b32b"))


def emp(m):
    bell(m, -12, 3)
    m.oct(-12, 2, 2.9, P("2f4c86", "panel", "8fe9ff", "bolt")), m.oct(2, 26, 1.5, P("232a38"))
    for y in (3, 8, 13, 18, 23):
        m.oct(y, y + 2.5, 3.3, P("c77c3c", "coil"), P("8fe9ff"))
    m.around((11.2, 2, 7.6), (12, 26, 8.4), P("8a93a3"), 4, 45)
    m.oct(26, 28, 3.6, P("2f4c86")), m.oct(28, 32, 1.9, P("8fe9ff", "glow"))
    m.fins([(-15, -8, 4.6)], P("2f4c86"))


def exothermic(m):
    bell(m, -12, 3.4)
    m.oct(-12, 24, 2.2, P("ff8a30", "glow"))
    for y in (-10, -4, 2, 8, 14, 20):
        m.oct(y, y + 3, 3.6, P("8e2f22", "panel"), P("ffb14a"))
    m.oct(24, 27, 2.9, P("8e2f22")), m.oct(27, 32, 1.5, P("ffb14a", "glow"))
    m.fins([(-15, -9, 4.7), (6, 9, 4.7)], P("5c1f1a"), 45)


def endothermic(m):
    ice = P("a5e3f7", "crystal")
    bell(m, -12, 3.2)
    m.oct(-12, 18, 2.7, P("dfeaf2", "panel", "3f8fc0", "snow")), m.oct(0, 2, 3.2, P("3f8fc0"))
    for n, (y, r) in enumerate(((16, 3.1), (20, 2.7), (24, 2), (28, 1.1))):
        m.box((8 - r, y, 8 - r), (8 + r, y + 4, 8 + r), ice, turn=("y", 45, [8, 8, 8]) if n % 2 else None)
    for n, h in enumerate((7, 5, 8, 6)):
        m.box((10.6, 4, 7.3), (12, 4 + h, 8.7), ice, turn=("y", 45, [8, 8, 8])) if n == 0 else None
    m.around((10.5, 6, 7.2), (12, 11, 8.8), ice, 4)
    m.fins([(-15, -8, 4.6)], ice, 45, 1)


def anti_gravitational(m):
    hull, lit = P("6d4bb0", "panel", "e6d4ff", "up"), P("d9b6ff", "glow")
    m.oct(-16, -13, 1.6, lit), m.oct(-13, 28, 2.1, hull)
    for y, r in ((-12, 5.2), (0, 4.4), (12, 3.8)):
        m.hoop(y, y + 2, r, P("e4dff0", "ribs")), m.fins([(y + .5, y + 1.5, r - .3)], lit, 45, .5)
    m.oct(23, 25, 3.2, P("e4dff0")), m.oct(28, 32, 1.1, lit)


def ender(m):
    hull, lit = P("2b2140", "panel", "c05cf0", "eye"), P("58e0b0", "glow")
    bell(m, -12, 3.2)
    m.oct(-12, 16, 2.7, hull)
    for y in (-6, 2, 10):
        m.around((10.4, y, 7.5), (11.7, y + 3, 8.5), P("c05cf0", "crystal"), 4, 45 if y == 2 else 0)
    m.oct(16, 18, 3.6, P("171223")), m.oct(18, 27, 2.2, lit)
    m.around((10.4, 18, 7.2), (11.6, 28, 8.8), P("171223"), 4, 45), m.oct(28, 30, 3, P("171223")), m.oct(30, 32, 1.2, P("c05cf0", "glow"))
    m.fins([(-15, -9, 4.6)], P("c05cf0", "crystal"))


def hypersonic(m):
    hull = P("dfe3e9", "panel")
    m.oct(-16, -12, 2.4, P("59606c", "ribs"), bottom=JET), m.oct(-12, 6, 2, hull), m.oct(6, 9, 2.2, P("e2503a", "band", "2a2e36"))
    m.oct(9, 19, 1.6, hull), m.oct(19, 27, 1, P("2a2e36")), m.oct(27, 32, .5, P("e2503a"))
    m.box((3.7, -14, 7.5), (12.3, -4, 8.5), P("2a2e36", "panel")), m.box((4.8, -4, 7.5), (11.2, 4, 8.5), P("2a2e36", "panel"))
    m.box((6, 4, 7.5), (10, 11, 8.5), P("2a2e36"))
    for x in (3.7, 11.5):
        m.box((x, -15, 5.5), (x + .8, -6, 10.5), P("e2503a"))
    for z in (4.6, 9.4):
        m.box((6.9, -13, z), (9.1, 1, z + 2), P("aeb5c0", "panel"), P("2a2e36", "bore"), JET)


def antimatter(m):
    bell(m, -12, 5)
    m.oct(-12, 2, 4, P("3b3450", "panel", "ff6ad5", "atom")), m.oct(2, 4, 6, P("c9c4da", "ribs"))
    m.oct(7, 19, 2.6, P("ff6ad5", "glow")), m.oct(9, 17, 3.3, P("ff9be4", "crystal"))
    m.around((12.4, 4, 7.2), (13.8, 22, 8.8), P("c9c4da", "panel"), 4, 45), m.oct(22, 24, 6, P("c9c4da", "ribs"))
    cone(m, 24, 4.6, P("3b3450"), 3, tip=P("ff6ad5"))
    m.fins([(-15, -5, 7.8), (-5, -1, 5.8)], P("3b3450"))


def red_matter(m):
    bell(m, -12, 5)
    m.oct(-12, 0, 3.4, P("25262c", "panel")), m.oct(0, 2, 5, P("8f1420"))
    for y, r in ((3, 3.2), (6, 4.6), (15, 4.6), (18, 3.2)):
        m.oct(y, y + 3, r, P("d81e2e", "glow"))
    m.oct(9, 15, 5.4, P("ff3b3b", "glow")), m.hoop(11, 13, 7.6, P("3a3c45", "ribs"), 1)
    m.around((13.2, 11.5, 7.6), (15.2, 12.5, 8.4), P("3a3c45"), 2)
    m.oct(21, 23, 5, P("8f1420")), m.oct(23, 29, 2.6, P("25262c", "panel")), m.oct(29, 32, 1.3, P("ff3b3b", "glow"))
    m.fins([(-15, -8, 7.8), (-8, -4, 5)], P("8f1420"), 45)


def anti_ballistic(m):
    hull, blue = P("eceff3", "panel"), P("2c5fa8")
    bell(m, -12, 3.6)
    m.oct(-12, 0, 3.4, blue), m.oct(0, 2, 2.8, DARK), m.oct(2, 22, 2.4, hull), m.oct(8, 14, 2.7, P("eceff3", "panel", "2c5fa8", "aim"))
    for y, r in ((-14, 5.6), (17, 4.2)):
        m.around((8 + r - 1.8, y, 5.8), (8 + r - 1, y + 4, 10.2), P("aeb6c2", "grid"), 4), m.fins([(y + 1.5, y + 2.5, r - 1.5)], DARK)
    cone(m, 22, 2.4, blue, 4, tip=P("eceff3"))


MISSILES = {f.__name__: f for f in (
    condensed, shrapnel, incendiary, chemical, anvil, repulsive, attractive, homing, fragmentation, contagious, sonic, breaching,
    rejuvenation, cluster, nuclear_cluster, thermobaric, nuclear, emp, exothermic, endothermic, anti_gravitational, ender,
    hypersonic, antimatter, red_matter, anti_ballistic)}


def cruise_launcher(m):
    olive, tilt = P("66733f", "panel"), ("x", 22.5, [8, 7, 8])
    m.box((1, 0, 1), (15, 2, 15), P("4a5057", "panel"))
    m.box((1.5, 2, 5), (3, 9, 11), olive), m.box((13, 2, 5), (14.5, 9, 11), olive)
    m.box((3.5, 4, 1), (12.5, 11, 15), olive, P("66733f", "vent"), turn=tilt, north=P("d8b23a", "bore"), south=P("4a5057", "bore"))
    m.box((3, 3.5, 3), (13, 4.5, 13), P("d8b23a", "hazard"), turn=tilt), m.box((6.5, 11, 4), (9.5, 12.5, 7), P("4fd1e8", "screen"), turn=tilt)


def emp_tower(m):
    coil = P("c77c3c", "coil")
    m.oct(0, 3, 7.4, P("4b515c", "panel")), m.oct(3, 8, 5, P("2f4c86", "panel", "8fe9ff", "bolt")), m.oct(8, 28, 1.4, P("2a303b"))
    for y, r in ((10, 5.6), (15, 4.7), (20, 3.8), (25, 2.9)):
        m.oct(y, y + 2.5, r, coil, P("8a5528"))
    m.around((13.4, 3, 7.3), (14.8, 7, 8.7), P("8fe9ff", "glow"), 4, 45), m.oct(28, 32, 2, P("8fe9ff", "glow"))


def gun_turret(m):
    m.oct(0, 2.5, 7.2, P("4b515c", "panel")), m.oct(2.5, 4, 5.4, P("d8b23a", "hazard"))
    m.oct(4, 9, 5.8, P("7a828f", "panel")), m.oct(9, 12, 4.2, P("69717d", "panel")), m.oct(12, 14, 1.6, P("ff5a48", "glow"))
    m.around((12.5, 5.2, 6.2), (15, 7.8, 9.8), P("3a3f48"), 4, east=P("3a3f48", "bore"))


def missile_coordinator(m):
    wood = P("4d5563", "panel")
    m.box((3, 0, 3), (13, 1.5, 13), P("3a404b", "panel")), m.oct(1.5, 7, 2.6, P("69717d", "ribs"))
    m.box((1, 7, 1), (15, 9, 15), wood, P("58c98a", "map", "1d3b4a"))
    for lo, hi in (((1, 9, 1), (15, 10, 1.8)), ((1, 9, 14.2), (15, 10, 15)), ((1, 9, 1.8), (1.8, 10, 14.2)), ((14.2, 9, 1.8), (15, 10, 14.2))):
        m.box(lo, hi, P("8d949e"))
    m.box((11.5, 10, 12), (13.5, 11.5, 14), DARK), m.box((12.2, 11.5, 12.7), (12.8, 16, 13.3), P("8d949e")), m.box((11.8, 15, 12.3), (13.2, 16, 13.7), P("ff5a48", "glow"))
    m.box((4, 9, 10), (5.2, 11.5, 11.2), P("ff5a48")), m.box((9, 9, 5), (10.2, 10.6, 6.2), P("f0c62e"))


def radar_station(m):
    grey, tilt = P("8d949e", "panel"), ("x", -22.5, [8, 9, 8])
    m.box((1.5, 0, 1.5), (14.5, 2, 14.5), P("4b515c", "panel")), m.oct(2, 4.5, 4, grey, P("555b66")), m.oct(4.5, 8, 1.6, P("59606c", "ribs"))
    m.box((1, 5, 6.5), (15, 15, 7.6), P("c4cad3", "grid", "24543f"), P("8d949e"), turn=tilt, south=grey)
    m.box((4.5, 7, 7.6), (11.5, 12.5, 9.8), grey, turn=tilt, south=P("59606c", "vent"))
    m.box((7.4, 9.4, 4.8), (8.6, 10.6, 6.5), P("5ef08c", "glow"), turn=tilt)
    m.box((2, 2, 11), (6, 6, 14), P("66733f", "panel"), south=P("5ef08c", "screen"))


def pad(m, hull, clamp, count, height):
    m.oct(0, 1.5, 7.9, P(hull, "panel")), m.oct(1.5, 2.5, 6.4, P("d8b23a", "hazard"), P(hull)), m.oct(2.5, 3, 4.4, P("343941"), P("59606c", "grid", "1b1d21"))
    m.around((13, 1.5, 6.7), (15, height, 9.3), P(clamp, "panel"), count, 45 if count == 4 else 0)
    m.around((11.8, height, 6.9), (15, height + 1.5, 9.1), P("3f454f"), count, 45 if count == 4 else 0)


def launcher_platform_t1(m):
    pad(m, "66733f", "7d8b50", 2, 11)


def launcher_platform_t2(m):
    pad(m, "7b838f", "9aa2ae", 4, 5)
    m.box((7, 0, 0), (9, 2, 16), P("3f454f", "ribs"))


def launcher_control_panel_t3(m):
    shell = P("596273", "panel")
    m.box((3, 0, 6), (13, 4, 12), shell, north=P("596273", "vent")), m.box((2, 4, 10), (14, 15, 12), shell, north=P("4fd1e8", "screen"))
    m.box((3, 4, 5), (13, 5.2, 10.5), P("3f454f"), P("3f454f", "keys", "9fe6f2"), turn=("x", -22.5, [8, 4, 10]))
    m.box((1, 2, 9.5), (2, 13, 12.5), P("3f8fc0")), m.box((14, 2, 9.5), (15, 13, 12.5), P("3f8fc0"))
    m.box((5, 15, 10.4), (11, 16, 11.6), P("f0c62e", "hazard"))


def rocket_launcher(m):
    tube, end = P("66733f", "panel"), P("3f454f", "bore", "101216")
    for x in (5.2, 8.2):
        for y in (3.2, 6.2):
            m.box((x, y, -8), (x + 2.6, y + 2.6, 27), tube, north=end, south=end)
    for z in (-6, 9, 23):
        m.box((4.7, 2.7, z), (11.3, 9.3, z + 2), P("3f454f"))
    m.box((7.3, -1, -2), (8.7, 2.7, 0), P("2c3037")), m.box((7.3, -1, 11.5), (8.7, 2.7, 13.5), P("2c3037"))
    m.box((7, 9.3, 1), (9, 12, 6), P("3f454f"), north=P("5ef08c", "glass"), south=P("5ef08c", "glass"))
    m.box((6, 1.2, 17), (10, 2.7, 24), P("2c3037", "ribs")), m.box((11.3, 4, 2), (12, 8, 7), P("d8b23a", "hazard"))


BLOCKS = {f.__name__: f for f in (
    cruise_launcher, emp_tower, gun_turret, missile_coordinator, radar_station, launcher_platform_t1, launcher_platform_t2,
    launcher_control_panel_t3, rocket_launcher)}


def main():
    for name, build in MISSILES.items():
        m = Model()
        build(m)
        print(name, len(m.boxes), m.save("item", f"{name}_missile", f"item/{name}_missile_model"))
    for name, build in BLOCKS.items():
        m = Model()
        build(m)
        for kind in ("block", "item") if name == "rocket_launcher" else ("block",):
            print(name, len(m.boxes), m.save(kind, name, f"block/{name}"))


if __name__ == "__main__":
    main()
