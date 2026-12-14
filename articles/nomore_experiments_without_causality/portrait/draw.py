#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: Media Mix Model calibration is useless
without causal knowledge.

What it shows: a thread of three pencil strands tied in one loose overhand knot. At one end the
strands close into a single line that runs dead straight, ruled and ticked like a measure, to a
small brown-washed node holding it taut. At the other end they fray and fade, and the thread
goes on as a dashed line to a dashed ghost node. Where the thread passes under itself the pencil
breaks, so each crossing shows which strand lies on top; at one crossing both passes break and
only ghost dashes go through.

Hidden meaning: an experiment pulls one end and reads it precisely, but what it reads is the
whole knot. The three strands are the paths a channel's effect travels, directly and through the
channels it feeds; they leave the knot as one measured line, the lift test's single number. The
other end is held by causes nobody measured. Pulling harder only cinches a knot, the way
calibrating a model with the wrong causal graph makes its posterior tighter rather than truer.
What the pull means is written in the crossings, which strand passes over which: the causal
graph. Leave one unknown, as here, and the same drawing is either a knot that pulling cinches or
a loop that would slip free: one experiment, two causal stories.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, a rect and one radial
gradient; no embedded raster, no filters, no text) and exports it with rsvg-convert to the
article's image, images/nomore_experiments_without_causality.jpg (800 x 800). The composition
lives in shape_data.py; the seeded RNG makes reruns byte-identical.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/nomore_experiments_without_causality/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import (CINCH, FRAY, GHOST, GHOST_GAP, GHOST_R, HOOK, LOBE, MERGE, NODE, NODE_R, OPEN, PLACE, SCALE,
                        SEED, SLACK, SPACING, SPECK_SPREAD, SPECKS, STRANDS, TAUT_FROM, TENSION, TICK_GAP, TICKS,
                        TILT, TURN, UNDER_GAP, UNSEEN_CROSSING)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "nomore_experiments_without_causality.jpg"  # the article's image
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
PENCIL = TOKENS["green"]  # strands, the ruled stretch and its ticks (opacity varies per mark)
WASH = TOKENS["brown"]  # the node holding the pulled end: the one warm accent
RIM = TOKENS["brown-strong"]  # watercolour edge of that node, warm specks
GHOST_INK = TOKENS["ink-muted"]  # the dashed thread and node nobody measured
GHOST_OPACITY = 0.45

STEP = 1.5  # px between samples along the thread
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


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], max(int(round(seg[-1] / step)), 1) + 1)
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def rotation(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def cubic(p0, p1, p2, p3, n=160):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * p1 + 3 * t**2 * (1 - t) * p2 + t**3 * p3


def wobble(n, amp, sigma):
    """Slow hand tremor: smoothed noise scaled to +-amp."""
    z = gaussian_filter1d(rng.normal(size=n), sigma, mode="nearest")
    return amp * z / (np.abs(z).max() + 1e-9)


def ribbon(pts, w0, taper=(0.15, 0.2), press_amp=0.2, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / max(ta, 1e-6), (1 - s) / max(tb, 1e-6)), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    half = (w0 * tap * press + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


def hand_circle(cx, cy, r):
    """Marker circle: slightly uneven radius, start and end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.18, 120) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.012 * np.sin(2 * th + rng.uniform(0, 6)) + 0.006 * np.sin(3 * th))
    return path_d(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)])


# ----------------------------------------------------------------- the knot frame
FRAME = rotation(TURN)
ORIGIN = np.asarray(PLACE, float)


def to_canvas(q):
    """Knot units (y up) -> canvas px (y down)."""
    return (np.atleast_2d(q) * SCALE * (1, -1)) @ FRAME.T + ORIGIN


def to_knot(p):
    return ((np.atleast_2d(p) - ORIGIN) @ FRAME) / SCALE * (1, -1)


def knot():
    """Centreline in knot units: a trefoil whose bottom lobe is cut open; lopsided, leaning and
    drawn in a little toward the exit, where the pull bites."""
    t = np.linspace(math.pi + OPEN, 3 * math.pi - OPEN, 3000)
    p = np.c_[np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t)]
    amount, toward = LOBE
    p *= 1 + amount * np.cos(np.arctan2(p[:, 1], p[:, 0]) - math.radians(toward))[:, None]
    p = p @ rotation(TILT).T
    share, radius = CINCH
    exit_ = np.array([0.0, p[:, 1].min()])
    p += (exit_ - p) * (share * np.exp(-(np.linalg.norm(p - exit_, axis=1) / radius) ** 2))[:, None]
    return p


def thread():
    """The whole thread in canvas px, loose end first, and the canvas point where it pulls taut."""
    p = knot()
    entry, entry_dir = p[0], unit(p[4] - p[0])
    exit_, exit_dir = p[-1], unit(p[-1] - p[-5])
    ghost = to_knot(GHOST)[0]
    away = unit(entry - ghost)
    loose = ghost + away * GHOST_GAP  # the dashed stretch runs straight on into the pencil
    slack = cubic(loose, loose + away * SLACK, entry - entry_dir * HOOK, entry)
    taut = np.asarray(TAUT_FROM, float)
    pull = unit(to_knot(NODE)[0] - taut)
    bend = cubic(exit_, exit_ + exit_dir * HOOK, taut - pull, taut, n=120)
    line = resample(to_canvas(np.vstack([slack[:-1], p, bend[1:]])), STEP)
    return line, to_canvas(taut)[0]


def self_crossings(p, skip=30):
    """Sample indices (i, j), i < j, where the polyline crosses itself."""
    a, d = p[:-1], np.diff(p, axis=0)
    hits = []
    for i in range(len(a) - skip):
        j = np.arange(i + skip, len(a))
        den = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
        den = np.where(np.abs(den) < 1e-12, np.nan, den)
        w = a[j] - a[i]
        u = (w[:, 0] * d[j, 1] - w[:, 1] * d[j, 0]) / den
        v = (w[:, 0] * d[i, 1] - w[:, 1] * d[i, 0]) / den
        hits += [(i, int(k)) for k in j[(u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)]]
    return hits


def over_under(line):
    """Mask of samples to draw: walking along the thread, crossings go over, under, over...;
    every under-pass leaves a gap in the pencil. At the unseen crossing both passes leave one,
    and the sample ranges of those two holes are returned for the ghost dashes."""
    pairs = self_crossings(line)
    passes = sorted(k for pair in pairs for k in pair)
    blind = min(pairs, key=lambda ij: np.linalg.norm(line[ij[0]] - UNSEEN_CROSSING))
    keep = np.ones(len(line), bool)
    half = int(round(UNDER_GAP / STEP))
    holes = []
    for k in sorted({*passes[1::2], *blind}):
        keep[max(k - half, 0):k + half + 1] = False
        if k in blind:
            holes.append((max(k - half - 3, 0), k + half + 4))
    return keep, holes


def runs(mask):
    """(start, stop) index ranges where mask is True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


# ----------------------------------------------------------------- the marks
def strands(line, keep):
    """Three pencil strands side by side: frayed at the loose end, closing into one line at the
    exit. Pencil gets darker and firmer toward the pull."""
    n = len(line)
    nrm = normals(line)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    s = arc / arc[-1]
    close = np.clip((arc[-1] - arc) / MERGE, 0, 1) ** 0.8
    spread, fade = FRAY
    fray = 1 + spread * np.clip(1 - arc / fade, 0, 1) ** 1.5
    gauge = SPACING * close * fray * (1 + wobble(n, 0.3, 50))  # the hand keeps the strands only roughly apart
    starts = rng.uniform(0, 0.03, STRANDS)  # frayed: each strand starts at its own point, one at the very end
    starts[rng.integers(STRANDS)] = 0
    svg = []
    for k in range(STRANDS):
        off = (k - (STRANDS - 1) / 2) * gauge + wobble(n, 1.1, 30) * close
        pts = line + nrm * off[:, None]
        tone = rng.uniform(0.82, 1.08)
        mask = keep.copy()
        start = int(starts[k] * n)
        mask[:start] = False
        for i0, i1 in runs(mask):
            if i1 - i0 < 5:
                continue
            mid = s[(i0 + i1) // 2]
            a = float(np.interp(mid, TENSION["at"], TENSION["opacity"])) * tone * rng.uniform(0.92, 1.06)
            w = float(np.interp(mid, TENSION["at"], TENSION["width"]))
            seg = pts[i0:i1] + normals(pts[i0:i1]) * wobble(i1 - i0, 0.35, 6)[:, None]
            cut = min(0.05, 6 / (i1 - i0))  # a pencil lifted at a crossing ends short, not in a long fade
            taper = (0.3 if i0 <= start else cut, cut)
            svg.append(f'<path d="{ribbon(seg, w, taper, press_amp=0.3)}" fill-opacity="{min(a, 0.92):.2f}"/>')
    return svg


def unseen(line, holes):
    """The crossing nobody observed: both passes go on only as ghost dashes, neither on top."""
    style = (f'fill="none" stroke="{GHOST_INK}" stroke-opacity="{GHOST_OPACITY}" stroke-width="2.0" '
             f'stroke-linecap="round" stroke-dasharray="5 4.5"')
    return [f'<path d="{path_d(line[i0:i1])}" {style}/>' for i0, i1 in sorted(holes)]


def ghost_end(line):
    """Dashed thread from the ghost node that holds the loose end to where the pencil starts."""
    g = np.asarray(GHOST, float)
    d = unit(line[0] - g)
    style = f'fill="none" stroke="{GHOST_INK}" stroke-opacity="{GHOST_OPACITY}" stroke-linecap="round"'
    return [f'<path d="{path_d([g + d * (GHOST_R + 7), line[0] - d * 3])}" {style} stroke-width="2.0" '
            f'stroke-dasharray="9 7"/>',
            f'<path d="{hand_circle(*g, GHOST_R)}" {style} stroke-width="2.1" stroke-dasharray="6.2 4.8"/>']


def taut_end(taut):
    """The pulled end: one ruled line with tick marks, a measure, up to the brown-washed node."""
    node = np.asarray(NODE, float)
    d = unit(node - taut)
    end = node - d * (NODE_R + 6)
    side = np.array([-d[1], d[0]])
    minor, major, every = TICKS
    svg = [f'<path d="{path_d([taut - d, end])}" stroke-width="2.7"/>']
    length = np.linalg.norm(end - taut)
    for k, t in enumerate(np.arange(TICK_GAP, length - TICK_GAP / 2, TICK_GAP)):
        p = taut + d * t
        h = major if k % every == 0 else minor
        svg.append(f'<path d="{path_d([p, p + side * h])}" stroke-width="1.3" stroke-opacity="0.8"/>')
    return svg


def node():
    x, y = NODE
    return [f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{NODE_R}" fill="{WASH}"/>',
            f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{NODE_R}" fill="url(#nodewash)"/>']


def specks(line):
    """Pencil dust round the knot."""
    centre = line[len(line) // 3: 2 * len(line) // 3].mean(0)
    svg = []
    for _ in range(SPECKS):
        x, y = centre + rng.normal(0, SPECK_SPREAD, 2)
        col = RIM if rng.random() < 0.4 else PENCIL
        svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{rng.uniform(0.7, 1.6):.1f}" fill="{col}" '
                   f'fill-opacity="{rng.uniform(0.16, 0.4):.2f}"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    line, taut = thread()
    keep, holes = over_under(line)
    nx, ny = NODE
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A loose knot in a thread of three pencil strands, one crossing left open: one end runs "
        "straight and ticked to a brown-washed node, the other frays into a dashed line held by a dashed "
        "ghost node</title>",
        f'<defs><radialGradient id="nodewash" cx="{f1(nx - 2)}" cy="{f1(ny - 3)}" r="{NODE_R + 1.5}" '
        f'gradientUnits="userSpaceOnUse"><stop offset="0.5" stop-color="{RIM}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{RIM}" stop-opacity="0.22"/></radialGradient></defs>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="specks">', *specks(line), "</g>",
        '<g id="ghost">', *ghost_end(line), *unseen(line, holes), "</g>",
        f'<g id="knot" fill="{PENCIL}">', *strands(line, keep), "</g>",
        f'<g id="measure" fill="none" stroke="{PENCIL}" stroke-linecap="round">', *taut_end(taut), "</g>",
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
