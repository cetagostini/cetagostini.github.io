#!/usr/bin/env python3
"""Diary portrait, drawn as a vector in the site palette: the billable hour coming loose.

A hand-inked clock face (one brush ring that overshoots where it closes, uneven hour
marks, tapered hands) whose two o'clock mark has come off the dial and drifts toward a
sage dot on a dotted orbit; a brown paper cut behind the lower right of the dial, a thin
brown orbit carrying a grainy dot on the left, and pencil dust below.

Writes portrait.svg next to this file (plain SVG shapes: paths and circles plus one
linear gradient; no embedded raster, no filters, no text) and exports it with
rsvg-convert to the diary entry's image, images/hours_for_article_image.jpg (800 x 800).
The composition lives in shape_data.py.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python diary/2026-08-09/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import (CLOCK, DRIFT, DUST, GRAIN_DOT, HANDS, HUB, LEFT_ORBIT, LOOSE_HOUR, PAPER, PAPER_ARC,
                        RING_MISS, RING_OVERSHOOT, RING_START, SAGE_DOT, TICK_MAJOR, TICK_MINOR, TOP_ORBIT)

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SVG = HERE / "portrait.svg"  # vector source
IMAGE = ROOT / "images" / "hours_for_article_image.jpg"  # the diary entry's image:
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "green-soft": "#A1BC98",
    "brown": "#DCCFC0",
    "brown-strong": "#6B5A48",
}
BG = TOKENS["bg"]
INK = TOKENS["green"]  # dial, marks, hands, arc over the paper, grainy dot
SAGE = TOKENS["green-soft"]  # the dot the loose hour drifts toward
PAPER_FILL = TOKENS["brown"]  # paper cut
UMBER = TOKENS["brown-strong"]  # left orbit, dust, paper edge

SEED = 809
rng = np.random.default_rng(SEED)  # drawn() hands every element its own stream from SEED
CX, CY, R = CLOCK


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


def cap(c, half, fwd, nrm):
    """Half disc closing a stroke end, swept from +nrm through fwd to -nrm."""
    phi = np.linspace(0, np.pi, 9)[1:-1, None]
    return c + half * (np.cos(phi) * nrm + np.sin(phi) * fwd)


def ribbon(pts, w, taper=(0.15, 0.2), press_amp=0.2, w_min=0.25, rag=0.0, caps=False):
    """Closed outline of an ink stroke: tapered ends (a zero taper keeps the end full),
    slow pressure wobble, optional ragged edges and round caps."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.ones(n)
    if ta > 0:
        tap = np.minimum(tap, s / ta)
    if tb > 0:
        tap = np.minimum(tap, (1 - s) / tb)
    tap = np.clip(tap, 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    half = (np.broadcast_to(w, (n,)) * tap * press + w_min) / 2
    nrm = normals(pts)
    lo = hi = 0.0
    if rag:  # ink catching the paper tooth, independently on each edge, ~3 px grain
        sigma = 3.0 / np.linalg.norm(np.diff(pts, axis=0), axis=1).mean()
        lo, hi = noise(n, rag, sigma), noise(n, rag, sigma)
    left = pts + nrm * np.maximum(half + lo, 0.15)[:, None]
    right = pts - nrm * np.maximum(half + hi, 0.15)[:, None]
    parts = [left]
    if caps:
        parts.append(cap(pts[-1], half[-1], unit(pts[-1] - pts[-2]), nrm[-1]))
    parts.append(right[::-1])
    if caps:
        parts.append(cap(pts[0], half[0], unit(pts[0] - pts[1]), -nrm[0]))
    return path_d(np.vstack(parts), close=True)


def clock_dir(ang):
    a = math.radians(ang)
    return np.array([math.sin(a), -math.cos(a)])


def clock_xy(ang, r):
    a = np.radians(ang)
    return np.c_[CX + r * np.sin(a), CY - r * np.cos(a)]


def orbit(cx, cy, r, a0, a1, s):
    a = np.radians(a0 + (a1 - a0) * np.asarray(s, float))
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def turn(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


def wobbly_disc(cx, cy, r, amp, n=90):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r + amp * (np.sin(2 * th + rng.uniform(0, 6.3)) + 0.6 * np.sin(5 * th + rng.uniform(0, 6.3)))
    return path_d(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)], close=True)


# ----------------------------------------------------------------- dial
def ring():
    """One brush pass round the dial: lands just outside its own line, comes round and
    closes a little inside it, then lifts. A few dry streaks let the paper through."""
    n = 900
    s = np.linspace(0, 1, n)
    ang = RING_START + (360 + RING_OVERSHOOT) * s
    th = np.radians(ang)
    landing = np.clip(1 - s / 0.035, 0, 1) ** 2
    closing = np.clip((s - 0.93) / 0.07, 0, 1) ** 1.5
    rr = (R * (1 + 0.011 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.004 * np.sin(3 * th + rng.uniform(0, 6.3)))
          + noise(n, 0.6, 16) + 1.8 * landing + RING_MISS * closing)
    pts = clock_xy(ang, rr)
    w = 4.8 * (1 + 0.16 * np.sin(2 * np.pi * (1.3 * s + rng.uniform())) + 0.07 * np.sin(2 * np.pi * (6.1 * s + rng.uniform())))
    svg = [f'<path d="{ribbon(pts, w, taper=(0.0, 0.022), press_amp=0.0, w_min=0.5, rag=0.3, caps=True)}" '
           f'fill-opacity="0.95"/>']
    nrm = normals(pts)
    for _ in range(3):  # dry-brush streaks: paper showing through near one edge
        i0, L = rng.integers(60, n - 160), rng.integers(40, 90)
        off = rng.choice([-1, 1]) * rng.uniform(0.8, 1.3) + noise(L, 0.2, 8)
        p = pts[i0:i0 + L] + nrm[i0:i0 + L] * off[:, None]
        svg.append(f'<path d="{ribbon(p, 0.5, taper=(0.4, 0.4), w_min=0.1)}" fill="{BG}" fill-opacity="0.45"/>')
    return svg


def mark(mid, u, length, w, bend):
    """Brush hour mark along u: lands full at the outer end, drags inward and lifts a
    little thinner, round at both ends, with a slight bow."""
    t = np.linspace(0.5, -0.5, 26)[:, None]
    nrm = np.array([-u[1], u[0]])
    pts = mid + t * length * u + nrm * (bend * np.cos(np.pi * t))
    wid = w * (1 - 0.3 * (0.5 - t[:, 0]) ** 2)
    return ribbon(pts, wid, taper=(0.0, 0.2), press_amp=0.06, w_min=0.45 * w, rag=0.12, caps=True)


def ticks():
    svg = []
    for h in range(12):
        if h == LOOSE_HOUR:
            continue
        r_in, r_out, w = TICK_MAJOR if h % 3 == 0 else TICK_MINOR
        ang = 30 * h + rng.normal(0, 1.2)
        length = (r_out - r_in) * rng.uniform(0.86, 1.1)
        mid = clock_xy(ang, (r_in + r_out) / 2 + rng.normal(0, 2.0))[0]
        u = turn(clock_dir(ang), rng.normal(0, 4.5))
        d = mark(mid, u, length, w * rng.uniform(0.9, 1.1), rng.normal(0, 0.6))
        svg.append(f'<path d="{d}" fill-opacity="{rng.uniform(0.84, 0.95):.2f}"/>')
    for ang, r, tilt, length, w, a in DRIFT:
        mid = clock_xy(ang, r)[0]
        d = mark(mid, turn(clock_dir(ang), tilt), length, w, rng.normal(0, 0.8))
        svg.append(f'<path d="{d}" fill-opacity="{a:.2f}"/>')
    return svg


def hands():
    svg = []
    c = np.array([CX, CY])
    for ang, length, tail, w0, w1 in HANDS:
        u = clock_dir(ang)
        nrm = np.array([-u[1], u[0]])
        t = np.linspace(0, 1, 70)
        pts = c + np.outer(-tail + (length + tail) * t, u) + np.outer(rng.choice([-1, 1]) * 0.9 * np.sin(np.pi * t), nrm)
        d = ribbon(pts, w0 + (w1 - w0) * t**2.2, taper=(0.0, 0.1), press_amp=0.05, w_min=0.6, rag=0.1, caps=True)
        svg.append(f'<path d="{d}" fill-opacity="0.95"/>')
    svg.append(f'<path d="{wobbly_disc(CX, CY, HUB, 0.3)}" fill-opacity="0.97"/>')
    # paler middle, where the wash dried thinner
    svg.append(f'<circle cx="{f1(CX - 1.2)}" cy="{f1(CY - 1.4)}" r="{HUB * 0.5:.1f}" fill="{BG}" fill-opacity="0.2"/>')
    return svg


# ----------------------------------------------------------------- paper and orbits
def paper():
    corners = np.asarray(PAPER, float)
    edges = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        n = int(np.linalg.norm(b - a) / 2)
        p = a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a)
        nrm = unit(np.array([a[1] - b[1], b[0] - a[0]]))
        edges.append(p + np.outer(noise(n, 0.35, 9) + 0.15 * rng.normal(size=n), nrm))
    poly = np.vstack(edges)
    poly = np.c_[gaussian_filter1d(poly[:, 0], 1.0, mode="wrap"), gaussian_filter1d(poly[:, 1], 1.0, mode="wrap")]
    d = path_d(poly, close=True)
    svg = [f'<path d="{d}" fill="{PAPER_FILL}" fill-opacity="0.74"/>',
           f'<path d="{d}" fill="url(#paperwash)"/>',
           f'<path d="{d}" fill="none" stroke="{UMBER}" stroke-opacity="0.09" stroke-width="1.1"/>']
    tl, tr, br, bl = corners

    def inside(u, v):  # bilinear point in the quad: u along the top edge, v down the left one
        return (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl

    t = np.linspace(0, 1, 8)[:, None]
    for _ in range(14):  # fibres
        p = inside(*rng.uniform(0.06, 0.94, 2))
        a = rng.uniform(0, math.pi)
        u, nrm = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        pts = p + t * rng.uniform(6, 15) * u + nrm * rng.normal(0, 1.2) * np.sin(np.pi * t)
        svg.append(f'<path d="{path_d(pts)}" fill="none" stroke="{UMBER}" stroke-opacity="{rng.uniform(0.07, 0.13):.2f}" '
                   f'stroke-width="0.6" stroke-linecap="round"/>')
    for _ in range(40):  # grain
        x, y = inside(*rng.uniform(0.03, 0.97, 2))
        svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{rng.uniform(0.35, 0.8):.1f}" fill="{UMBER}" '
                   f'fill-opacity="{rng.uniform(0.06, 0.14):.2f}"/>')
    return svg


def paper_arc():
    cx, cy, r, a0, a1 = PAPER_ARC
    n = 150
    s = np.linspace(0, 1, n)
    pts = orbit(cx, cy, r + noise(n, 0.5, 10), a0, a1, s)
    return [f'<path d="{ribbon(pts, 2.4, taper=(0.3, 0.28), press_amp=0.15)}" fill="{INK}" fill-opacity="0.9"/>']


def left_orbit_xy(s):
    cx, cy, r, bulge, a0, a1 = LEFT_ORBIT
    return orbit(cx, cy, r + bulge * np.sin(np.pi * np.asarray(s, float)), a0, a1, s)


def left_orbit():
    n = 220
    s = np.linspace(0, 1, n)
    pts = left_orbit_xy(s)
    pts = pts + normals(pts) * noise(n, 0.5, 12)[:, None]
    return [f'<path d="{ribbon(pts, 1.8, taper=(0.35, 0.3), press_amp=0.25)}" fill="{UMBER}" fill-opacity="0.4"/>']


def top_orbit_xy(s):
    cx, cy, r0, r1, a0, a1 = TOP_ORBIT
    s = np.asarray(s, float)
    return orbit(cx, cy, r0 + (r1 - r0) * np.sin(np.pi * s / 2), a0, a1, s)


def top_trail():
    """Dotted orbit: specks swell toward the sage dot, a heavy one just past it, then thin out."""
    s_dot, r_dot = SAGE_DOT
    dot = top_orbit_xy(s_dot)[0]
    svg = []
    s, past = 0.0, False
    while s < 1:
        p = top_orbit_xy(s)[0] + rng.normal(0, 0.6, 2)
        gap = np.linalg.norm(p - dot) - r_dot
        if gap > 6:
            heavy = s > s_dot and not past
            past = past or s > s_dot
            swell = math.exp(-(((s - 0.62) / 0.32) ** 2))
            r = 3.3 if heavy else 0.9 + 2.0 * swell * rng.uniform(0.85, 1.15)
            a = 0.85 if heavy else 0.34 + 0.4 * swell
            svg.append(f'<circle cx="{f1(p[0])}" cy="{f1(p[1])}" r="{r:.1f}" fill="{INK}" fill-opacity="{a:.2f}"/>')
        s += rng.uniform(10.5, 14) / 270 * (1.25 - 0.35 * math.sin(math.pi * s))
    for k, rr, a in ((-70, 31, 0.4), (-38, 36, 0.3), (12, 33, 0.35)):  # a few loose specks round the dot
        q = dot + rr * np.array([math.cos(math.radians(k)), math.sin(math.radians(k))])
        svg.append(f'<circle cx="{f1(q[0])}" cy="{f1(q[1])}" r="1.0" fill="{INK}" fill-opacity="{a}"/>')
    return svg


def dust():
    cx, cy, r0, r1, a0, a1, band, count = DUST
    svg = []
    for _ in range(int(count)):
        s = rng.beta(2.2, 2.0)
        r = r0 + (r1 - r0) * s + rng.normal(0, band / 2) * math.sin(math.pi * s)
        p = orbit(cx, cy, r, a0, a1, s)[0]
        size = min(0.5 + rng.gamma(1.6, 0.4), 2.6)
        tok = UMBER if rng.random() < 0.45 else INK
        svg.append(f'<circle cx="{f1(p[0])}" cy="{f1(p[1])}" r="{size:.1f}" fill="{tok}" '
                   f'fill-opacity="{rng.uniform(0.28, 0.62):.2f}"/>')
    return svg


# ----------------------------------------------------------------- the two orbiting dots
def sage_dot():
    s, r = SAGE_DOT
    x, y = top_orbit_xy(s)[0]
    return [f'<path d="{wobbly_disc(x, y, r, 0.35)}" fill="{SAGE}" fill-opacity="0.8"/>',
            f'<path d="{wobbly_disc(x, y, r - 0.6, 0.3)}" fill="none" stroke="{INK}" stroke-opacity="0.14" '
            f'stroke-width="1.2"/>']


def grain_dot():
    """Watercolour dot: uneven pigment, darker pooled rim, granulation specks, a few strays."""
    s, r = GRAIN_DOT
    x, y = left_orbit_xy(s)[0]
    disc = wobbly_disc(x, y, r, 0.6)
    svg = [f'<path d="{disc}" fill="{BG}"/>', f'<path d="{disc}" fill="{INK}" fill-opacity="0.7"/>']
    for _ in range(3):  # pigment pools
        q = np.array([x, y]) + rng.normal(0, r * 0.3, 2)
        svg.append(f'<circle cx="{f1(q[0])}" cy="{f1(q[1])}" r="{rng.uniform(3.5, 6.5):.1f}" fill="{INK}" '
                   f'fill-opacity="{rng.uniform(0.18, 0.3):.2f}"/>')
    th = np.linspace(0, 2 * np.pi, 140, endpoint=False)
    rim = np.c_[x + (r - 0.9 + noise(140, 0.45, 2)) * np.cos(th), y + (r - 0.9 + noise(140, 0.45, 2)) * np.sin(th)]
    svg.append(f'<path d="{path_d(rim, close=True)}" fill="none" stroke="{INK}" stroke-opacity="0.65" '
               f'stroke-width="1.8"/>')
    for _ in range(46):  # granulation, dark and light
        rr, a = r * math.sqrt(rng.uniform(0, 0.85)), rng.uniform(0, 2 * math.pi)
        tok, op = (INK, rng.uniform(0.35, 0.7)) if rng.random() < 0.65 else (BG, rng.uniform(0.15, 0.35))
        svg.append(f'<circle cx="{f1(x + rr * math.cos(a))}" cy="{f1(y + rr * math.sin(a))}" '
                   f'r="{rng.uniform(0.4, 1.2):.1f}" fill="{tok}" fill-opacity="{op:.2f}"/>')
    for k, rr, size in ((-75, 31, 1.7), (178, 27, 1.1), (118, 33, 1.4), (25, 38, 0.9)):  # strays
        q = np.array([x, y]) + rr * np.array([math.cos(math.radians(k)), math.sin(math.radians(k))])
        svg.append(f'<circle cx="{f1(q[0])}" cy="{f1(q[1])}" r="{size}" fill="{INK}" fill-opacity="0.5"/>')
    return svg


# ----------------------------------------------------------------- assemble
def drawn(part, k):
    """Draw one element from its own seeded stream, so retuning one keeps the others' hand."""
    global rng
    rng = np.random.default_rng([SEED, k])
    return part()


def build():
    x0, y0 = PAPER[0]
    x1, y1 = PAPER[2]
    defs = f"""<defs>
  <linearGradient id="paperwash" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{UMBER}" stop-opacity="0"/>
    <stop offset="1" stop-color="{UMBER}" stop-opacity="0.07"/>
  </linearGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Hand-inked clock whose two o'clock mark drifts off the dial toward a sage dot</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="paper">', *drawn(paper, 1), "</g>",
        '<g id="orbits">', *drawn(left_orbit, 2), *drawn(top_trail, 3), *drawn(dust, 4), *drawn(paper_arc, 5), "</g>",
        f'<g id="clock" fill="{INK}">', *drawn(ring, 6), *drawn(ticks, 7), *drawn(hands, 8), "</g>",
        '<g id="dots">', *drawn(sage_dot, 9), *drawn(grain_dot, 10), "</g>",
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
