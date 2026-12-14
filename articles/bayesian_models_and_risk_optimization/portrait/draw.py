#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: how sure are you about this?

What it shows: a loose sheaf of pencil paths leaves one hollow node at the lower left and
arcs over toward a small brown-washed node with a stem mark. Every path is a shot simulated
from a posterior over launch angle and speed, so the arrivals have a dense core and thin
tails, and each path runs past the aim line in proportion to the density of its arrival: the
tips of the sheaf trace that density, a low bell lying on its side, with the target just
beyond its peak. A faint dashed line under the target marks the risk threshold; the few shots
that arrive below it keep falling as dashed brown-strong strokes.

Hidden meaning: a plan is not a point but a distribution of outcomes. Aimed well, most of it
lands on the target, yet the decision rests on the spread and above all on the tail: the
article optimizes a budget on the whole posterior predictive, pricing the shortfall below a
threshold instead of trusting the mean. The sheaf is tight at the node and fans out with
distance, as uncertainty does when a plan reaches beyond what the data has seen.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles and one radial
gradient; no embedded raster, no filters, no text) and exports it with rsvg-convert to the
article's image, images/bayesian_models_and_risk_optimization.jpg (800 x 800). The
composition and the posterior live in shape_data.py; this script throws the shots and adds
the hand: seeded pencil wobble and pressure.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/bayesian_models_and_risk_optimization/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import (
    AIM_DEG, AIM_X, AIM_Y, ANGLE_SD, ANGLE_SPEED_CORR, BELL_DEPTH, BOLD_SHARE, CORE, N_DENSITY, N_PATHS, N_SPECKS,
    RISK_RUN, SEED, SPECK_BOX, SPEED_SD, START, TARGET_GAP, TARGET_R, THRESHOLD_Q, THRESHOLD_SPAN,
)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "bayesian_models_and_risk_optimization.jpg"  # the article's image
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "brown": "#DCCFC0",
    "brown-strong": "#6B5A48",
    "ink-muted": "#6B665C",
}
BG = TOKENS["bg"]
PENCIL = TOKENS["green"]  # the sheaf and the start node (opacity varies per stroke)
WASH = TOKENS["brown"]  # the target node
ACCENT = TOKENS["brown-strong"]  # stem, the tail below the threshold, specks
GHOST = TOKENS["ink-muted"]  # the dashed threshold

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
    s = np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def wobble(n, amp, waves=(2, 6)):
    s = np.linspace(0, 1, n)
    return amp * np.sin(2 * np.pi * (s * rng.uniform(*waves) + rng.uniform()))


def jitter(pts, amp, waves=(2, 6)):
    """Hand wobble: a slow sideways drift plus a faint tremor along the stroke."""
    off = wobble(len(pts), amp, waves) + wobble(len(pts), 0.35 * amp, (9, 16))
    return pts + normals(pts) * off[:, None]


def ribbon(pts, w0, taper=(0.15, 0.2), press_amp=0.2, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / max(ta, 1e-6), (1 - s) / max(tb, 1e-6)), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    w = np.broadcast_to(w0, (n,)) * tap * press + w_min
    nrm = normals(pts)
    half = w[:, None] / 2
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


def pencil(pts, w, a, color=PENCIL, taper=(0.12, 0.16), press=0.2, wob=0.5):
    return (f'<path d="{ribbon(jitter(pts, wob), w, taper, press)}" fill="{color}" '
            f'fill-opacity="{a:.2f}"/>')


def dashed(pts, w, a, color, dash):
    return (f'<path d="{path_d(pts)}" fill="none" stroke="{color}" stroke-opacity="{a:.2f}" '
            f'stroke-width="{w:.1f}" stroke-dasharray="{dash}" stroke-linecap="round"/>')


def hand_circle(cx, cy, r):
    """Marker circle: slightly uneven radius, start and end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.18, 120) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.012 * np.sin(2 * th + rng.uniform(0, 6)) + 0.006 * np.sin(3 * th))
    return path_d(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)])


# ----------------------------------------------------------------- the posterior of the shot
S = np.asarray(START[:2], float)
RS = START[2]
TH0 = math.radians(AIM_DEG)


def height_at(theta, speed, x):
    """Canvas y of a shot launched from S at `theta` with `speed` when it reaches x (gravity = 1)."""
    t = (x - S[0]) / (speed * np.cos(theta))
    return S[1] - speed * np.sin(theta) * t + 0.5 * t * t


def solve_speed():
    """Launch speed that carries the mean angle through (AIM_X, AIM_Y)."""
    dx, rise = AIM_X - S[0], S[1] - AIM_Y
    return math.sqrt(dx * dx / (2 * math.cos(TH0) ** 2 * (dx * math.tan(TH0) - rise)))


V0 = solve_speed()


def shots(n):
    """n posterior draws of (launch angle, launch speed)."""
    z = rng.standard_normal((n, 2))
    theta = TH0 + math.radians(ANGLE_SD) * z[:, 0]
    mix = ANGLE_SPEED_CORR * z[:, 0] + math.sqrt(1 - ANGLE_SPEED_CORR ** 2) * z[:, 1]
    return theta, V0 * (1 + SPEED_SD * mix)


def arrivals():
    """Sorted arrival heights at AIM_X of N_DENSITY shots, and their smoothed density
    (peak = 1) on a half-pixel grid of canvas heights."""
    h = np.sort(height_at(*shots(N_DENSITY), AIM_X))
    edges = np.arange(0.0, H + 0.5, 0.5)
    count, _ = np.histogram(h, edges)
    bw = 1.06 * h.std() * len(h) ** -0.2  # Silverman's rule
    dens = gaussian_filter1d(count.astype(float), bw / 0.5)
    return h, (edges[:-1] + edges[1:]) / 2, dens / dens.max()


ARRIVALS, GRID, DENSITY = arrivals()
THRESHOLD = float(np.quantile(ARRIVALS, 1 - THRESHOLD_Q))  # canvas y grows downward: the lowest arrivals
PATHS = shots(N_PATHS)  # the shots that get drawn


# ----------------------------------------------------------------- the sheaf
STEP = 3.0  # px between path samples


def flight(theta, speed, x_end):
    """The shot as a polyline from the rim of the start node to x_end, one point every STEP px."""
    xs = np.linspace(S[0], x_end, 600)
    pts = np.c_[xs, height_at(theta, speed, xs)]
    return resample(pts[np.linalg.norm(pts - S, axis=1) > RS + rng.uniform(4, 8)], STEP)


def sheaf():
    tails, core, risk = [], [], []
    for theta, speed in zip(*PATHS):
        h = height_at(theta, speed, AIM_X)
        q = np.searchsorted(ARRIVALS, h) / len(ARRIVALS)
        if h > THRESHOLD:  # arrives below the line: it keeps falling
            pts = flight(theta, speed, AIM_X + 4 * RISK_RUN)
            pts = pts[:int(np.argmax(pts[:, 0] >= AIM_X)) + int(RISK_RUN / STEP)]
            # dashed from the line's start, or from where the shot sinks under the line
            above = np.flatnonzero(pts[:, 1] <= THRESHOLD)
            k = max(above.max() + 1 if above.size else 0, int(np.argmax(pts[:, 0] >= THRESHOLD_SPAN[0])))
            risk += [pencil(pts[:k + 1], 1.0, 0.3, taper=(0.05, 0.0), wob=0.45),
                     dashed(pts[k:], 2.0, 0.78, ACCENT, f"{rng.uniform(6, 7.5):.1f} 5")]
            continue
        # the rest stop where the density of their arrival says, so the tips trace the bell;
        # a tip never sinks under the line
        pts = flight(theta, speed, AIM_X + BELL_DEPTH * np.interp(h, GRID, DENSITY) + rng.normal(0, 1.5))
        sunk = pts[:, 1] > THRESHOLD  # every shot leaves the node under the line and clears it on the way up
        up = int(np.argmax(~sunk))
        pts = pts[:up + int(np.argmax(sunk[up:])) if sunk[up:].any() else len(pts)]  # cut where it would sink
        if CORE[0] < q < CORE[1]:  # the bulk of the posterior, a few strokes pressed harder
            bold = rng.random() < BOLD_SHARE
            core.append(pencil(pts, rng.uniform(1.5, 1.9) if bold else rng.uniform(1.0, 1.4),
                               rng.uniform(0.6, 0.75) if bold else rng.uniform(0.28, 0.5), taper=(0.05, 0.05), wob=0.5))
        else:  # thin tails
            tails.append(pencil(pts, rng.uniform(0.8, 1.1), rng.uniform(0.16, 0.3), taper=(0.05, 0.05), wob=0.5))
    return tails + core + risk


def threshold():
    line = jitter(resample([(THRESHOLD_SPAN[0], THRESHOLD), (THRESHOLD_SPAN[1], THRESHOLD)], 4.0), 0.6, (1, 3))
    return [dashed(line, 1.6, 0.55, GHOST, "10 8")]


# ----------------------------------------------------------------- nodes
# level with where the mean shot's tip ends, just past it
TARGET = np.array([AIM_X + BELL_DEPTH + TARGET_GAP + TARGET_R, height_at(TH0, V0, AIM_X + BELL_DEPTH)])


def start_node():
    return [f'<path d="{hand_circle(*S, RS)}" fill="none" stroke="{PENCIL}" stroke-width="2.9" '
            f'stroke-linecap="round"/>']


def target_node():
    cx, cy = TARGET
    r = TARGET_R
    stem = resample([(cx + 0.5, cy - r + 1.5), (cx + 1.6, cy - r - 4.5), (cx + 5.0, cy - r - 9.5)], 0.8)
    return [f'<circle cx="{f1(cx)}" cy="{f1(cy)}" r="{r:.1f}" fill="{WASH}"/>',
            f'<circle cx="{f1(cx)}" cy="{f1(cy)}" r="{r:.1f}" fill="url(#wash)"/>',
            pencil(stem, 2.6, 0.9, color=ACCENT, taper=(0.0, 0.6), press=0.05, wob=0.05)]


# ----------------------------------------------------------------- paper
def specks():
    x0, y0, x1, y1 = SPECK_BOX
    svg = []
    while len(svg) < N_SPECKS:
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if np.linalg.norm(p - TARGET) < 2.2 * TARGET_R or abs(p[1] - THRESHOLD) < 6:
            continue
        col = ACCENT if rng.random() < 0.55 else PENCIL
        svg.append(f'<circle cx="{f1(p[0])}" cy="{f1(p[1])}" r="{rng.uniform(0.8, 1.8):.1f}" fill="{col}" '
                   f'fill-opacity="{rng.uniform(0.25, 0.5):.2f}"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    cx, cy = TARGET
    defs = f"""<defs>
  <radialGradient id="wash" cx="{cx - 3:.1f}" cy="{cy - 4:.1f}" r="{TARGET_R + 2:.1f}" gradientUnits="userSpaceOnUse">
    <stop offset="0.55" stop-color="{ACCENT}" stop-opacity="0"/>
    <stop offset="1" stop-color="{ACCENT}" stop-opacity="0.25"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A loose sheaf of pencil paths leaves one node and fans toward a small brown target node; "
        "the few that end below a dashed line are dashed</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="threshold">', *threshold(), "</g>",
        '<g id="sheaf">', *sheaf(), "</g>",
        '<g id="start">', *start_node(), "</g>",
        '<g id="target">', *target_node(), "</g>",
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
