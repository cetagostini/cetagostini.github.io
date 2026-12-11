#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: cross-city media spillovers.

A border road, two trucks, dashed routes crossing it, ripples where the routes touch the
border, and a toy car among scattered pencil dust. Writes portrait.svg next to this file
(plain SVG shapes: paths, circles, ellipses, one clip path; no embedded raster, no
filters) and exports it with rsvg-convert to the article's image,
images/cross_city_media_spillovers.png (800 x 800). All geometry comes from shape_data.py,
which measure.py writes from reference.png.

Needs numpy, scipy, matplotlib and Pillow (the article's conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/cross_city_media_spillovers/portrait/measure.py
    conda run -n cross_city_media_spillovers python articles/cross_city_media_spillovers/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import ARCS, CAR_ANGLE, CAR_BODY, CAR_ORIGIN, CAR_WHEELS, DASHES, DOTS, REF_BG, ROAD, SPECKS, TRUCKS

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parent / "images" / "cross_city_media_spillovers.png"  # the article's image:
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "green-soft": "#A1BC98",
    "brown-strong": "#6B5A48",
    "surface": "#FFFFFF",
}
BG = TOKENS["bg"]
PENCIL = TOKENS["green"]  # road, ripples, car (opacity varies per stroke)
TRUCK = TOKENS["green-soft"]
TRUCK_EDGE = TOKENS["surface"]  # paper-cut halo around the trucks

rng = np.random.default_rng(7)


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


def ribbon(pts, w0, taper=(0.15, 0.2), press_amp=0.2, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / ta, (1 - s) / tb), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    w = np.broadcast_to(w0, (n,)) * tap * press + w_min
    nrm = normals(pts)
    half = w[:, None] / 2
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    s = np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.column_stack([np.interp(s, seg, pts[:, k]) for k in range(pts.shape[1])])


def chaikin(pts, rounds=2):
    """Corner-cutting for a closed polygon: rounds hard corners like a pencil would."""
    p = np.asarray(pts, float)
    for _ in range(rounds):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], axis=1).reshape(-1, 2)
    return p


def wobble(n, amp, waves=(2, 6)):
    s = np.linspace(0, 1, n)
    return amp * np.sin(2 * np.pi * (s * rng.uniform(*waves) + rng.uniform()))


def hex_rgb(col):
    return tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))


def mark_paint(col):
    """Map a sampled mark colour onto a site token plus the opacity that keeps its
    measured lightness: warm marks -> --brown-strong, grey-green -> --green."""
    rgb = hex_rgb(col)
    tok = TOKENS["brown-strong"] if rgb[0] - rgb[1] >= 7 else TOKENS["green"]
    lum = lambda c: sum(c) / 3  # noqa: E731
    alpha = (lum(REF_BG) - lum(rgb)) / (lum(REF_BG) - lum(hex_rgb(tok)))
    return tok, min(max(alpha, 0.15), 1.0)


# ----------------------------------------------------------------- loose marks
def marks():
    svg = []
    for cx, cy, ang, L, Wd, col in DASHES:  # hand-drawn route dashes
        tok, a = mark_paint(col)
        w = min(max(Wd / 1.25, 2.2), 3.8)  # a merged fork reads as one wide blob otherwise
        half = max(L / 1.15 - w, 0.8) / 2
        r = math.radians(ang)
        dx, dy = half * math.cos(r), half * math.sin(r)
        svg.append(f'<path d="M{f1(cx - dx)} {f1(cy - dy)}L{f1(cx + dx)} {f1(cy + dy)}" stroke="{tok}" '
                   f'stroke-opacity="{a:.2f}" stroke-width="{w:.1f}" stroke-linecap="round"/>')
    for cx, cy, ang, L, Wd, col in DOTS:  # soft tan dots
        tok, a = mark_paint(col)
        svg.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{L / 2:.1f}" ry="{Wd / 2:.1f}" fill="{tok}" '
                   f'fill-opacity="{a:.2f}" transform="rotate({ang} {cx} {cy})"/>')
    return svg


def specks():
    svg = []
    for cx, cy, ang, L, Wd, col in SPECKS:  # pencil dust around the car
        tok, a = mark_paint(col)
        svg.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{max(L / 2, 0.8):.1f}" ry="{max(Wd / 2, 0.7):.1f}" '
                   f'fill="{tok}" fill-opacity="{a:.2f}" transform="rotate({ang} {cx} {cy})"/>')
    return svg


# ----------------------------------------------------------------- road, ripples, trucks
def road():
    pts = resample(ROAD, 2.0)
    c, w = pts[:, :2], pts[:, 2] * 0.62
    c = np.c_[gaussian_filter1d(c[:, 0], 2, mode="nearest"), gaussian_filter1d(c[:, 1], 2, mode="nearest")]
    nrm = normals(c)
    svg = [f'<path d="{ribbon(c, w, taper=(0.02, 0.03), press_amp=0.08)}" fill-opacity="0.62"/>']
    for side in (-1, 1):  # the two pencil edges of the band
        edge = c + nrm * (side * (w / 2 - 0.4) + wobble(len(c), 0.35, (8, 16)))[:, None]
        svg.append(f'<path d="{ribbon(edge, 1.1, taper=(0.03, 0.05), press_amp=0.3)}" fill-opacity="0.75"/>')
    return svg


def ripples():
    svg = []
    for cx, cy, r, a0, a1 in ARCS:
        th = np.radians(np.linspace(a0, a1, max(int(abs(a1 - a0) * r / 120), 20)))
        rr = r + wobble(len(th), 0.6, (1, 2))
        pts = np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]
        svg.append(f'<path d="{ribbon(pts, 2.0, taper=(0.3, 0.3), press_amp=0.15)}" fill-opacity="0.72"/>')
        pts2 = np.c_[cx + (rr + 0.9) * np.cos(th), cy + (rr + 0.9) * np.sin(th)]
        svg.append(f'<path d="{ribbon(pts2[3:-3], 0.8, taper=(0.3, 0.3))}" fill-opacity="0.3"/>')
    return svg


def trucks():
    return [f'<path d="{path_d(poly, close=True)}" fill="{TRUCK}" stroke="{TRUCK_EDGE}" stroke-opacity="0.85" '
            f'stroke-width="2" stroke-linejoin="round" paint-order="stroke"/>' for poly in TRUCKS]


# ----------------------------------------------------------------- toy car
_ca = math.radians(CAR_ANGLE)
U_AX = np.array([math.cos(_ca), math.sin(_ca)])
V_AX = np.array([math.sin(_ca), -math.cos(_ca)])


def car_xy(local):
    local = np.atleast_2d(np.asarray(local, float))
    return np.asarray(CAR_ORIGIN) + local[:, :1] * U_AX + local[:, 1:2] * V_AX


def car():
    body = chaikin(car_xy(CAR_BODY), 2)
    lo, hi = body.min(0) - 4, body.max(0) + 4
    span = np.linalg.norm(hi - lo)
    mid = (lo + hi) / 2
    t = np.linspace(-span / 2, span / 2, 40)
    hatch = []
    for ang, gap, a in ((58, 2.4, 0.68), (-36, 2.8, 0.6), (8, 4.5, 0.45)):  # loose cross-hatching
        off = -span / 2
        while off < span / 2:
            la = math.radians(ang + rng.normal(0, 5))
            d = U_AX * math.cos(la) + V_AX * math.sin(la)
            n = np.array([-d[1], d[0]])
            pts = mid + n * off + np.outer(t, d) + n * wobble(len(t), 0.9, (1, 3))[:, None]
            hatch.append(f'<path d="{path_d(pts)}" stroke-opacity="{a * rng.uniform(0.7, 1.2):.2f}"/>')
            off += gap * rng.uniform(0.6, 1.4)
    svg = [f'<clipPath id="carbody"><path d="{path_d(body, close=True)}"/></clipPath>',
           f'<g clip-path="url(#carbody)" fill="none" stroke="{PENCIL}" stroke-width="0.9">', *hatch, "</g>"]
    ring = np.vstack([body, body[:6]])
    for w, a, off in ((2.9, 0.88, 0.0), (1.3, 0.55, 1.4)):
        pts = ring + normals(ring) * (off + wobble(len(ring), 0.4, (3, 6)))[:, None]
        svg.append(f'<path d="{ribbon(pts, w, taper=(0.02, 0.04), press_amp=0.15)}" fill="{PENCIL}" '
                   f'fill-opacity="{a}"/>')
    for u, v, r in CAR_WHEELS:
        (wx, wy), = car_xy([(u, v)])
        svg += [
            f'<circle cx="{f1(wx)}" cy="{f1(wy)}" r="{r:.1f}" fill="{BG}"/>',
            f'<circle cx="{f1(wx)}" cy="{f1(wy)}" r="{r - 2.4:.1f}" fill="none" stroke="{PENCIL}" '
            f'stroke-opacity="0.85" stroke-width="4.4"/>',
            f'<circle cx="{f1(wx)}" cy="{f1(wy)}" r="2.3" fill="none" stroke="{PENCIL}" stroke-opacity="0.8" '
            f'stroke-width="1.3"/>',
            f'<circle cx="{f1(wx)}" cy="{f1(wy)}" r="0.9" fill="{PENCIL}" fill-opacity="0.8"/>',
        ]
    return svg


# ----------------------------------------------------------------- assemble
def build():
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Toy car at a city border, trucks and routes spilling over</title>",
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="marks">', *marks(), "</g>",
        f'<g id="road" fill="{PENCIL}">', *road(), *ripples(), "</g>",
        '<g id="trucks">', *trucks(), "</g>",
        '<g id="car">', *car(), "</g>",
        '<g id="specks">', *specks(), "</g>",
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def main():
    SVG.write_text(build())
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "portrait.png"
        subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H), "-o", str(png), str(SVG)], check=True)
        Image.open(png).convert("RGB").save(IMAGE, optimize=True)
    print(SVG, f"{SVG.stat().st_size / 1024:.0f} KiB ->", IMAGE)


if __name__ == "__main__":
    main()
