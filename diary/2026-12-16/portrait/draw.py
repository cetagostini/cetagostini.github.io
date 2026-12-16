#!/usr/bin/env python3
"""Diary portrait, drawn as a vector in the site palette: one library, branching out.

A pencil tangle on the left (people, reviews, the back and forth) runs in loose strands
into a single warm node, the first library. From it, marker arrows with open chevrons
branch out to three outlined nodes; a fourth arrow and node are dashed, work still open.
Small dashes, rings and specks ride each arrow and thin out as they travel.

Writes portrait.svg next to this file (paths, circles and ellipses only; no embedded
raster, no filters, no text) and exports it with rsvg-convert to the diary entry's image,
images/pymc_marketing_story.jpg (800 x 800). The composition lives in shape_data.py.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python diary/2026-12-16/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import BRANCHES, OPEN_BRANCH, PARTICLES, SEED, STRANDS, TANGLE

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SVG = HERE / "portrait.svg"  # vector source
IMAGE = ROOT / "images" / "pymc_marketing_story.jpg"  # the diary entry's image:
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "green-soft": "#A1BC98",
    "brown": "#DCCFC0",
    "brown-strong": "#6B5A48",
    "ink-muted": "#6B665C",
}
BG = TOKENS["bg"]
INK = TOKENS["green"]
SAGE = TOKENS["green-soft"]
ACCENT = TOKENS["brown"]
UMBER = TOKENS["brown-strong"]
MUTED = TOKENS["ink-muted"]

SEED_INT = 1216
rng = np.random.default_rng(SEED_INT)  # drawn() hands every element its own stream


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


def noise(n, amp, sigma):
    """Slow hand wander: smoothed white noise with standard deviation `amp` px."""
    z = gaussian_filter1d(rng.normal(size=n), sigma, mode="nearest")
    return amp * (z - z.mean()) / z.std()


def ribbon(pts, w, taper=(0.15, 0.2), press_amp=0.2):
    """Closed outline of a pencil stroke: tapered ends and a slow ±press_amp pressure drift."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / ta, (1 - s) / tb), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    half = (w * tap * press + 0.2) / 2
    nrm = normals(pts)
    left, right = pts + nrm * half[:, None], pts - nrm * half[:, None]
    return path_d(np.vstack([left, right[::-1]]), close=True)


def pencil_weight():
    """Dark, mid or light pencil in the 40 / 40 / 20 shares of the portrait guide."""
    u = rng.random()
    if u < 0.4:
        return rng.uniform(1.5, 2.0), rng.uniform(0.58, 0.8)
    if u < 0.8:
        return rng.uniform(1.1, 1.5), rng.uniform(0.36, 0.52)
    return rng.uniform(0.8, 1.1), rng.uniform(0.2, 0.32)


def quad(p0, p1, bend, n=80):
    """Quadratic curve from p0 to p1 whose control point sits `bend` px off the midpoint."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    ctrl = (p0 + p1) / 2 + bend * np.array([-d[1], d[0]]) / np.linalg.norm(d)
    s = np.linspace(0, 1, n)[:, None]
    return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s**2 * p1


def trimmed(a, ra, b, rb, gap):
    """Endpoints of a link between two circles, stopping `gap` px short of each rim."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = unit(b - a)
    return a + u * (ra + gap), b - u * (rb + gap)


def marker_circle(cx, cy, r, dashed=False):
    """Marker node: start and end overlap slightly, radius wobbles under 2%."""
    th = np.linspace(0, 2 * np.pi + 0.18, 120) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.012 * np.sin(3 * th + rng.uniform(0, 6.3)))
    pts = np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]
    if dashed:
        return (f'<path d="{path_d(pts)}" fill="none" stroke="{MUTED}" stroke-opacity="0.45" '
                f'stroke-width="2.1" stroke-dasharray="6.2 4.8" stroke-linecap="round"/>')
    return (f'<path d="{path_d(pts)}" fill="none" stroke="{INK}" stroke-width="2.9" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')


def chevron(tip, direction):
    """Open arrowhead: arms 10.5 px, 37° either side of the shaft."""
    out = []
    for sgn in (1, -1):
        a = math.radians(180 + sgn * 37)
        c, s = math.cos(a), math.sin(a)
        arm = np.array([direction[0] * c - direction[1] * s, direction[0] * s + direction[1] * c]) * 10.5
        out.append(tip + arm)
    return f"M{f1(out[0][0])} {f1(out[0][1])}L{f1(tip[0])} {f1(tip[1])}L{f1(out[1][0])} {f1(out[1][1])}"


# ----------------------------------------------------------------- pencil
def tangle():
    """Pencil mass: wandering loops steered round the centre, turned back before the edge."""
    cx, cy, rx, ry, count = TANGLE
    svg = []
    strokes = []
    for _ in range(int(count)):
        n = 260
        turns = rng.uniform(0.9, 1.8)
        th = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi * turns, n) * rng.choice([-1, 1])
        rad = np.clip(0.6 + noise(n, 0.28, 24), 0.12, 0.98)  # radius wanders, stays inside the edge
        jitter = np.c_[noise(n, 9.0, 14), noise(n, 9.0, 14)]
        pts = np.c_[cx + rx * rad * np.cos(th), cy + ry * rad * np.sin(th)] + jitter
        strokes.append((pencil_weight(), pts))
    strokes.sort(key=lambda s: s[0][1])  # light strokes first, dark on top
    for (w, op), pts in strokes:
        svg.append(f'<path d="{ribbon(pts, w)}" fill="{INK}" fill-opacity="{op:.2f}"/>')
    return svg


def strands():
    """Loose pencil strands leaving the tangle and gathering into the warm node."""
    cx, cy, rx, _, _ = TANGLE
    sx, sy, sr = SEED
    count, spread = STRANDS
    svg = []
    for _ in range(int(count)):
        start = np.array([cx + rx * rng.uniform(0.25, 0.7), cy + rng.uniform(-spread, spread)])
        end = np.array([sx - sr - rng.uniform(4, 14), sy + rng.uniform(-9, 9)])
        pts = quad(start, end, rng.uniform(-18, 10), n=90)
        pts += np.c_[noise(90, 1.6, 8), noise(90, 1.6, 8)]
        w, op = pencil_weight()
        svg.append(f'<path d="{ribbon(pts, w, taper=(0.2, 0.35))}" fill="{INK}" fill-opacity="{op * 0.9:.2f}"/>')
    return svg


# ----------------------------------------------------------------- marker
def seed_node():
    x, y, r = SEED
    th = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    rr = r * (1 + 0.015 * np.sin(2 * th + rng.uniform(0, 6.3)))
    disc = path_d(np.c_[x + rr * np.cos(th), y + rr * np.sin(th)], close=True)
    return [f'<path d="{disc}" fill="{ACCENT}"/>',
            f'<circle cx="{f1(x - r * 0.25)}" cy="{f1(y - r * 0.25)}" r="{f1(r * 0.55)}" fill="{UMBER}" fill-opacity="0.06"/>']


def arrows():
    sx, sy, sr = SEED
    svg = []
    for bx, by, br, bend in BRANCHES:
        a, b = trimmed((sx, sy), sr, (bx, by), br, rng.uniform(7, 11))
        pts = quad(a, b, bend)
        svg.append(f'<path d="{path_d(pts)}" fill="none" stroke="{INK}" stroke-width="2.3" '
                   f'stroke-linecap="round" stroke-linejoin="round"/>')
        svg.append(f'<path d="{chevron(pts[-1], unit(pts[-1] - pts[-4]))}" fill="none" stroke="{INK}" '
                   f'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>')
        svg.append(marker_circle(bx, by, br))
    ox, oy, orad, obend = OPEN_BRANCH
    a, b = trimmed((sx, sy), sr, (ox, oy), orad, 9)
    pts = quad(a, b, obend)
    svg.append(f'<path d="{path_d(pts)}" fill="none" stroke="{SAGE}" stroke-width="2.1" '
               f'stroke-dasharray="11 7.5" stroke-linecap="round"/>')
    svg.append(f'<path d="{chevron(pts[-1], unit(pts[-1] - pts[-4]))}" fill="none" stroke="{SAGE}" '
               f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>')
    svg.append(marker_circle(ox, oy, orad, dashed=True))
    return svg


def particles():
    """Dashes, rings and specks riding each arrow, thinning out with distance from the seed."""
    sx, sy, sr = SEED
    count, scatter = PARTICLES
    svg = []
    targets = [(bx, by, br, bend, 1.0) for bx, by, br, bend in BRANCHES]
    targets.append((*OPEN_BRANCH, 0.55))
    for bx, by, br, bend, weight in targets:
        a, b = trimmed((sx, sy), sr, (bx, by), br, 10)
        path = quad(a, b, bend, n=200)
        tang = unit(np.gradient(path, axis=0))
        nrm = np.c_[-tang[:, 1], tang[:, 0]]
        for _ in range(int(count * weight)):
            t = rng.uniform(0.05, 0.92) ** 1.4  # denser near the seed
            i = int(t * 199)
            off = rng.normal(0, scatter * (0.5 + t))
            p = path[i] + nrm[i] * off
            fade = 1 - 0.6 * t
            colour = UMBER if rng.random() < 0.3 else INK
            kind = rng.random()
            if kind < 0.5:
                length = rng.uniform(3, 12)
                q0, q1 = p - tang[i] * length / 2, p + tang[i] * length / 2
                svg.append(f'<path d="M{f1(q0[0])} {f1(q0[1])}L{f1(q1[0])} {f1(q1[1])}" stroke="{colour}" '
                           f'stroke-opacity="{rng.uniform(0.3, 0.75) * fade:.2f}" '
                           f'stroke-width="{rng.uniform(1.8, 3.2):.1f}" stroke-linecap="round"/>')
            elif kind < 0.75:
                svg.append(f'<ellipse cx="{f1(p[0])}" cy="{f1(p[1])}" rx="{rng.uniform(1.8, 3.2):.1f}" '
                           f'ry="{rng.uniform(1.2, 2.4):.1f}" fill="none" stroke="{colour}" '
                           f'stroke-opacity="{rng.uniform(0.3, 0.6) * fade:.2f}" stroke-width="1.4"/>')
            else:
                svg.append(f'<circle cx="{f1(p[0])}" cy="{f1(p[1])}" r="{rng.uniform(0.75, 2.0):.1f}" '
                           f'fill="{colour}" fill-opacity="{rng.uniform(0.3, 0.7) * fade:.2f}"/>')
    return svg


# ----------------------------------------------------------------- assemble
def drawn(part, k):
    """Draw one element from its own seeded stream, so retuning one keeps the others' hand."""
    global rng
    rng = np.random.default_rng([SEED_INT, k])
    return part()


def build():
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A pencil tangle gathering into one warm node that branches out into marker arrows</title>",
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="pencil">', *drawn(tangle, 1), *drawn(strands, 2), "</g>",
        '<g id="particles">', *drawn(particles, 3), "</g>",
        '<g id="marker">', *drawn(arrows, 4), *drawn(seed_node, 5), "</g>",
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def main():
    SVG.write_text(build())
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "portrait.png"
        subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H), "-o", str(png), str(SVG)], check=True)
        Image.open(png).convert("RGB").save(IMAGE, quality=93, optimize=True, progressive=True, keep_rgb=True)
    print(SVG, f"{SVG.stat().st_size / 1024:.0f} KiB ->", IMAGE)


if __name__ == "__main__":
    main()
