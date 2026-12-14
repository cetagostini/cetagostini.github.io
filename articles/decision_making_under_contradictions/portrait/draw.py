#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: decision-making under
contradictions.

What it shows: three systems of nested rings, each drawn in its own hand (pencil rings,
dashes, dots), sit round a small brown-washed node without overlapping one another. The
node rests in the gap they leave, the same short distance from the outer ring of each,
and the inner rings of every system lean toward it.

Hidden meaning: the article's three measurement views (regression, experiment,
attribution) each circle their own optimum in their own units, so they never agree and
cannot be averaged. The minimax-regret allocation is the point whose worst-case distance
from any view is smallest: it lies inside none of them, yet sits equally close to all
three, and the loudest view (the largest system, many rings of dots) pulls it no closer
than the quieter two.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, ellipses and one
radial gradient; no embedded raster, no filters, no text) and exports it with
rsvg-convert to the article's image, images/decision_making_under_contradictions.jpg
(800 x 800). The composition lives in shape_data.py; seeded RNGs add the hand wobble, so
reruns are byte-identical.

Needs numpy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/decision_making_under_contradictions/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from shape_data import CLEARANCE, LEAN, NODE, SEED, SPECKS, SYSTEMS

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "decision_making_under_contradictions.jpg"  # the article's image
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "brown": "#DCCFC0",
    "brown-strong": "#6B5A48",
    "ink-muted": "#6B665C",
}
BG = TOKENS["bg"]  # paper
INK = TOKENS["green"]  # every ring, dash and dot (opacity varies per mark)
WASH = TOKENS["brown"]  # the node: the one warm accent
RIM = TOKENS["brown-strong"]  # watercolour edge of the node, warm specks
DUST = TOKENS["ink-muted"]  # pencil specks

rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------- geometry utils
def f1(v):
    return f"{v:.1f}"


def path_d(pts, close=False):
    head, *rest = pts
    d = f"M{f1(head[0])} {f1(head[1])}" + "".join(f"L{f1(x)} {f1(y)}" for x, y in rest)
    return d + ("Z" if close else "")


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-9, 1, n)


def normals(pts):
    t = unit(np.gradient(pts, axis=0))
    return np.c_[-t[:, 1], t[:, 0]]


def arclen(pts):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]


def resample(pts, step=2.0):
    pts = np.asarray(pts, float)
    s = arclen(pts)
    t = np.r_[np.arange(0, s[-1], step), s[-1]]
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def noise(s, amp, period):
    """Seeded hand wobble along arc length s: one slow wave plus a faint tremor."""
    lo, hi = period
    return (amp * np.sin(2 * np.pi * s / rng.uniform(lo, hi) + rng.uniform(0, 2 * np.pi))
            + 0.3 * amp * np.sin(2 * np.pi * s / rng.uniform(lo / 5, hi / 5) + rng.uniform(0, 2 * np.pi)))


def wobble(pts, amp, period=(60, 160)):
    return pts + normals(pts) * noise(arclen(pts), amp, period)[:, None]


def ribbon(pts, w0, taper=(9.0, 11.0), press=0.2, w_min=0.3):
    """Closed outline of a pencil stroke: ends tapered over `taper` px, slow pressure wobble."""
    s = arclen(pts)
    L = max(s[-1], 1e-6)
    tap = np.clip(np.minimum(s / taper[0], (L - s) / taper[1]), 0, 1) ** 0.6
    pr = 1 + press * np.sin(2 * np.pi * s / rng.uniform(60, 180) + rng.uniform(0, 2 * np.pi))
    w = (np.broadcast_to(w0, s.shape) * tap * pr + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * w, (pts - nrm * w)[::-1]]), close=True)


def pencil(pts, w=2.2, a=0.85, wob=0.6, taper=(9.0, 11.0), again=0.45, period=(60, 160)):
    """One hand-drawn line: a wobbling, tapered ribbon, plus (again > 0) a lighter second
    pass that starts and stops a little off the first, as when a pencil goes over a line twice."""
    p = resample(np.asarray(pts, float), 2.0)
    if len(p) < 3:
        return []
    p = wobble(p, wob, period)
    out = [(a, ribbon(p, w, taper))]
    n = len(p)
    if again and n > 10:
        q = p[rng.integers(0, n // 5 + 1): n - rng.integers(0, n // 5 + 1)]
        if len(q) > 4:
            q = q + normals(q) * (rng.normal(0, 0.8) + noise(arclen(q), wob * 0.8, period))[:, None]
            out.append((a * again, ribbon(q, w * 0.5, taper)))
    return [f'<path d="{d}" fill-opacity="{al:.2f}"/>' for al, d in out]


def speck(x, y, r, col, a):
    rx, ry, rot = r * rng.uniform(0.8, 1.4), r * rng.uniform(0.5, 0.9), rng.uniform(0, 180)
    return (f'<ellipse cx="{f1(x)}" cy="{f1(y)}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{col}" '
            f'fill-opacity="{a:.2f}" transform="rotate({rot:.0f} {f1(x)} {f1(y)})"/>')


# ----------------------------------------------------------------- ring systems
def placed():
    """Each system's outer centre and its unit direction from the node: the outer ring
    clears the node by CLEARANCE whatever the system's size."""
    cx, cy, r = NODE
    out = []
    for s in SYSTEMS:
        a = math.radians(s["angle"])
        u = np.array([math.cos(a), math.sin(a)])
        out.append((s, np.array([cx, cy]) + (s["radius"] + r + CLEARANCE) * u, u))
    return out


def circle(c, r, squash=0.0):
    """A hand-drawn circle 2 px per point, slightly uneven, starting anywhere; squash
    flattens it by up to that fraction along a random axis."""
    n = max(int(2 * math.pi * r / 2.0), 40)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.008 * np.sin(2 * th + rng.uniform(0, 6)) + 0.005 * np.sin(3 * th + rng.uniform(0, 6)))
    rr *= 1 - squash * rng.uniform(0.3, 1.0) * np.sin(th - rng.uniform(0, np.pi)) ** 2
    return np.c_[c[0] + rr * np.cos(th), c[1] + rr * np.sin(th)]


def ring(c, r, f, hand):
    """One ring at fraction f of its system's radius, in that system's hand; the outer
    ring (f = 1) is the firmest and stays round, since it is the one the node is measured
    against."""
    outer = f == 1.0
    pts = circle(c, r, squash=0.0 if outer else 0.04)
    a = 0.48 + 0.4 * f
    if hand == "pencil":  # one continuous pass that overlaps its start, gone over twice
        pts = np.vstack([pts, pts[: int(len(pts) * 0.06)]])
        return pencil(pts, w=3.0 if outer else 1.35 + 1.15 * f, a=0.86 if outer else a, wob=0.6, taper=(14, 24),
                      again=0.55)
    loop = np.vstack([pts, pts[:1]])
    if hand == "dashes":
        k = max(int(2 * math.pi * r / 23), 6)
        period = arclen(loop)[-1] / k
        marks = []
        p = resample(loop, 1.0)
        s = arclen(p)
        for i in range(k):
            m = (s >= i * period) & (s <= (i + rng.uniform(0.5, 0.66)) * period)
            marks += pencil(p[m], w=(3.2 if outer else 2.2 + 0.7 * f) * rng.uniform(0.88, 1.12),
                            a=0.9 if outer else min(a * 1.05, 1.0), wob=0.12, taper=(2.5, 2.5), again=0)
        return marks
    rad, al = (2.5, 0.9) if outer else (1.35 + 0.8 * f, a)  # dots
    return [speck(x + rng.normal(0, 0.35), y + rng.normal(0, 0.35), rad * rng.uniform(0.75, 1.25), INK,
                  min(al * rng.uniform(0.9, 1.1), 1.0))
            for x, y in resample(loop, 6.8 + 1.6 * f)[:-1]]


def systems():
    marks = []
    for s, c, u in placed():
        R = s["radius"]
        for f in s["rings"]:
            marks += ring(c - u * (1 - f) * LEAN * R, f * R, f, s["hand"])  # inner rings lean toward the node
        marks.append(speck(*(c - u * LEAN * R), 3.4, INK, 0.85))  # the system's own centre
    return marks


# ----------------------------------------------------------------- node and specks
def specks():
    cx, cy, _ = NODE
    n, r0, r1 = SPECKS
    marks = []
    for _ in range(n):
        r, th = rng.uniform(r0, r1), rng.uniform(0, 2 * math.pi)
        marks.append(speck(cx + r * math.cos(th), cy + r * math.sin(th), rng.uniform(0.6, 1.5),
                           DUST if rng.random() < 0.6 else RIM, rng.uniform(0.18, 0.42)))
    return marks


def node():
    cx, cy, r = NODE
    return [f'<circle cx="{f1(cx)}" cy="{f1(cy)}" r="{r}" fill="{WASH}"/>',
            f'<circle cx="{f1(cx)}" cy="{f1(cy)}" r="{r}" fill="url(#wash)"/>']


# ----------------------------------------------------------------- assemble
def drawn(name, part):
    """Marks of one component from its own generator: retuning one part of the picture
    leaves the hand-drawn marks of the others as they were."""
    global rng
    rng = np.random.default_rng([SEED, *name.encode()])
    return part()


def build():
    cx, cy, r = NODE
    defs = f"""<defs>
  <radialGradient id="wash" cx="{f1(cx - 3)}" cy="{f1(cy - 4)}" r="{f1(r + 2)}" gradientUnits="userSpaceOnUse">
    <stop offset="0.55" stop-color="{RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{RIM}" stop-opacity="0.2"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Three ring systems drawn in pencil, dashes and dots around a small brown node resting "
        "in the gap between them</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="specks">', *drawn("specks", specks), "</g>",
        f'<g id="systems" fill="{INK}">', *drawn("systems", systems), "</g>",
        '<g id="node">', *node(), "</g>",
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def main():
    SVG.write_text(build())
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "portrait.png"
        subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H), "-o", str(png), str(SVG)], check=True)
        Image.open(png).convert("RGB").save(IMAGE, quality=93, optimize=True, progressive=True)
    print(SVG, f"{SVG.stat().st_size / 1024:.0f} KiB ->", IMAGE)


if __name__ == "__main__":
    main()
