#!/usr/bin/env python3
"""Article portrait, drawn as code in the site palette: one real estimate among its placebos.

What it shows: a soft brown paper-cut strip lies across the page. Out of a single point at
its left end fans a sheaf of faint pencil walks that wander along the strip, a few brushing
its edge, and fray out before its far end. One line leaves the sheaf: faint while it runs
with the others, it lifts out of the strip in a firm S-curve and glides into a small
brown-washed node high above. Further along, one of the faint walks also climbs over the
edge in the same gesture, only a little, and ends in a dashed ghost node.

Hidden meaning: the strip is the region of practical equivalence (effects too small to
matter), the walks are placebo tests (the same estimator run where nothing happened), and
the firm line is the real estimate. A placebo that slips out of the band is a false alarm:
it makes the same gesture as a real effect, only smaller. The real estimate earns trust
because it rises far beyond the reach of its own fakes, not merely past the band.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, a rect and two
gradients; no embedded raster, no filters, no text) and exports it with rsvg-convert to the
article's image, images/placebo_bayesian_quasi_experiments.jpg (800 x 800). The composition
parameters live in shape_data.py; the seeded RNG makes reruns byte-identical.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/placebo_bayesian_quasi_experiments/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import (BAND_HH, BAND_U, ESCAPE, GHOST_R, HERO_CTRL, HERO_NOISE, KNOT, N_PLACEBO, NODE, NODE_R,
                        PLACEBO_LEN, PULL, SEED, SMOOTH, SPECK_RING, SPECKS, SPREAD, STEP, TILT)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "placebo_bayesian_quasi_experiments.jpg"  # the article's image
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "green-soft": "#A1BC98",
    "brown": "#DCCFC0",
    "brown-strong": "#6B5A48",
    "ink-muted": "#6B665C",
    "surface": "#FFFFFF",
}
BG = TOKENS["bg"]
PENCIL = TOKENS["green"]  # swarm and real estimate (opacity varies per stroke)
WASH = TOKENS["brown"]  # the band and the filled node
RIM = TOKENS["brown-strong"]  # watercolour edge of that node, sparse dust
GHOST = TOKENS["ink-muted"]  # dashed node at the end of the false alarm

rng = np.random.default_rng(SEED)
_a = math.radians(TILT)
ALONG = np.array([math.cos(_a), math.sin(_a)])  # band axis: time since the intervention
UP = np.array([ALONG[1], -ALONG[0]])  # across the band, toward larger effects
ORIGIN = np.asarray(KNOT, float)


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


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], max(int(round(seg[-1] / step)), 1) + 1)
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def canvas(u, v):
    """Band coordinates (u along, v across) -> canvas points."""
    return ORIGIN + np.outer(u, ALONG) + np.outer(v, UP)


def wobble(n, amp, sigma=None):
    """Slow hand tremor: smoothed noise scaled to +-amp."""
    z = gaussian_filter1d(rng.normal(size=n), sigma or max(n / 12, 2), mode="nearest")
    return amp * z / (np.abs(z).max() + 1e-9)


def ribbon(pts, w0, taper=(0.15, 0.2), press_amp=0.2, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / max(ta, 1e-6), (1 - s) / max(tb, 1e-6)), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    w = np.broadcast_to(w0, (n,)) * tap * press + w_min
    half = w[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


# ----------------------------------------------------------------- the band
def band():
    """Paper-cut strip around zero effect: hand-cut edges, ends cut a little off square."""
    (u0, u1), hh = BAND_U, BAND_HH
    corners = [(u0 + 3, -hh), (u1 - 4, -hh * 0.96), (u1 + 4, hh * 1.02), (u0 - 3, hh)]  # scissor-cut ends
    loop = []
    for (ua, va), (ub, vb) in zip(corners, corners[1:] + corners[:1]):
        loop.append(resample(canvas([ua, ub], [va, vb]), 3.0)[:-1])
    edge = np.vstack(loop)
    nrm = normals(np.vstack([edge, edge[:1]]))[:-1]
    edge += nrm * (wobble(len(edge), 0.8, 3) + wobble(len(edge), 2.2, 40))[:, None]  # scissors drift, hand shakes
    return [f'<path d="{path_d(edge, close=True)}" fill="{WASH}" fill-opacity="0.62"/>']


# ----------------------------------------------------------------- the placebos
def walk(length):
    """One placebo effect path: a mean-reverting random walk that starts at zero."""
    n = int(round(length / STEP)) + 1
    keep = 1 - PULL * length / (n - 1)
    kick = SPREAD * math.sqrt(1 - keep**2)
    v = np.zeros(n)
    for i in range(1, n):
        v[i] = keep * v[i - 1] + kick * rng.normal()
    v = gaussian_filter1d(v, SMOOTH, mode="nearest")
    return np.linspace(0, length, n), v - v[0]


def swarm():
    """Fake interventions: each strand fans out of the knot and wanders along the band, a few
    brushing its edge; one strand (the false alarm) climbs out of it and ends in a ghost node."""
    lim = BAND_HH + 4  # a few fakes brush past the edge and fall back
    svg = []
    for _ in range(N_PLACEBO):
        u, v = walk(rng.uniform(*PLACEBO_LEN))
        v = lim * np.tanh(v / lim)
        pts = resample(canvas(u, v) + rng.normal(0, 1.2, 2), 3.0)
        w, a = rng.uniform(0.9, 1.8), rng.uniform(0.18, 0.4)
        svg.append(f'<path d="{ribbon(pts, w, taper=(0.06, 0.22))}" fill-opacity="{a:.2f}"/>')
    ua, ub, rise = ESCAPE
    u, v = walk(ub)
    v = (BAND_HH - 8) * np.tanh(v / (BAND_HH - 8))
    s = np.clip((u - ua) / (ub - ua), 0, 1)
    v += (BAND_HH + rise - v[-1]) * (s * s * (3 - 2 * s))
    ghost = canvas([ub + GHOST_R + 4], [v[-1]])[0]
    pts = resample(canvas(u, v), 2.0)
    svg.append(f'<path d="{ribbon(pts, 1.9, taper=(0.06, 0.1))}" fill-opacity="0.55"/>')
    return svg, ghost


# ----------------------------------------------------------------- the real estimate
def hero():
    """The real estimate: starts in the swarm with the same wander, then climbs to the node;
    the pencil presses harder and steadier as the evidence builds."""
    rel = np.asarray(NODE) - ORIGIN
    ue, ve = rel @ ALONG, rel @ UP
    t = np.linspace(0, 1, 400)
    (a1, b1), (a2, b2) = HERO_CTRL
    bern = (3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3)
    u = bern[0] * a1 * ue + bern[1] * a2 * ue + bern[2] * ue
    v = bern[0] * b1 * ve + bern[1] * b2 * ve + bern[2] * ve
    _, wander = walk(ue)
    v += np.interp(u, np.linspace(0, ue, len(wander)), wander) * HERO_NOISE / SPREAD * (1 - t) ** 2
    pts = resample(canvas(u, v), 2.0)
    pts = pts[np.linalg.norm(pts - np.asarray(NODE), axis=1) > NODE_R + 6]
    pts += normals(pts) * wobble(len(pts), 2.2, 18)[:, None]  # the hand, not a ruler
    s = np.linspace(0, 1, len(pts))
    width = 1.2 + 4.2 * s**0.7
    out = [f'<path d="{ribbon(pts, width, taper=(0.04, 0.03), press_amp=0.12)}" fill="url(#resolve)"/>']
    for off, wf, a, start in ((1.7, 0.42, 0.45, 0.4), (-2.6, 0.34, 0.3, 0.5), (4.2, 0.26, 0.2, 0.6)):
        q = pts[int(start * len(pts)):]
        q = q + normals(q) * (off + wobble(len(q), 0.9, 10))[:, None]
        out.append(f'<path d="{ribbon(q, width[-1] * wf, taper=(0.3, 0.12))}" fill-opacity="{a}"/>')
    return out


def nodes(ghost):
    """Brown-washed node for the real estimate, dashed ghost node for the false alarm."""
    nx, ny = NODE
    gx, gy = ghost
    return [
        f'<circle cx="{f1(nx)}" cy="{f1(ny)}" r="{NODE_R}" fill="{WASH}"/>',
        f'<circle cx="{f1(nx)}" cy="{f1(ny)}" r="{NODE_R}" fill="url(#nodewash)"/>',
        f'<circle cx="{f1(gx)}" cy="{f1(gy)}" r="{GHOST_R}" fill="none" stroke="{GHOST}" stroke-opacity="0.5" '
        f'stroke-width="1.8" stroke-dasharray="4.4 3.6" stroke-linecap="round"/>',
    ]


def specks():
    svg = []
    (cx, cy), (r0, r1) = SPECK_RING
    for _ in range(SPECKS):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(r0, r1)
        x, y = cx + rad * math.cos(ang), cy + rad * math.sin(ang) * 0.9
        col = RIM if rng.random() < 0.4 else PENCIL
        svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{rng.uniform(0.7, 1.6):.1f}" fill="{col}" '
                   f'fill-opacity="{rng.uniform(0.18, 0.42):.2f}"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    strands, ghost = swarm()
    nx, ny = NODE
    defs = [
        f'<linearGradient id="resolve" x1="{f1(KNOT[0])}" y1="{f1(KNOT[1])}" x2="{f1(nx)}" y2="{f1(ny)}" '
        'gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{PENCIL}" stop-opacity="0.3"/>'
        f'<stop offset="0.45" stop-color="{PENCIL}" stop-opacity="0.85"/>'
        f'<stop offset="1" stop-color="{PENCIL}" stop-opacity="0.95"/></linearGradient>',
        f'<radialGradient id="nodewash" cx="{f1(nx - 2)}" cy="{f1(ny - 3)}" r="{NODE_R + 1.5}" '
        f'gradientUnits="userSpaceOnUse"><stop offset="0.5" stop-color="{RIM}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{RIM}" stop-opacity="0.22"/></radialGradient>',
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A sheaf of faint pencil walks fans along a soft paper band; one firm line lifts far out of it to "
        "a filled node, while one faint walk slips just over the edge to a dashed ghost node</title>",
        "<defs>", *defs, "</defs>",
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="band">', *band(), "</g>",
        f'<g id="placebos" fill="{PENCIL}">', *strands, "</g>",
        f'<g id="estimate" fill="{PENCIL}">', *hero(), "</g>",
        '<g id="nodes">', *nodes(ghost), "</g>",
        '<g id="specks">', *specks(), "</g>",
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
