#!/usr/bin/env python3
"""Article portrait, drawn as code in the site palette: a quasi-experiment that looks
certain until the glass cracks.

An Erlenmeyer flask of sage serum sits on a pencil time series. Left of the flask the
observed series crosses two paper-cut placebo windows, and in both a dashed forecast
already drifts off it. The series becomes the serum's surface; at the intervention a
crack splits the glass from the base up, the serum right of the crack stands higher (the
claimed lift) and the observed series leaves at that level for a filled node, while the
dashed counterfactual carries on at the old level, inside its narrow credible band, to a
ghost node.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, rects, clip paths
and gradients; no embedded raster, no filters, no text) and exports it with rsvg-convert to
the article's image, images/placebo_bayesian_quasi_experiments.jpg (800 x 800). The
composition parameters live in shape_data.py; the seeded RNG makes reruns byte-identical.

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

from shape_data import (BAND, BUBBLES, CF_TREND, CF_X1, CHIPS, CRACK, CRACK_BRANCHES, CRACK_W, DRIFT, FLASK, GRIT,
                        JITTER, LEVEL_POST, LEVEL_PRE, MENISCUS, NODE_R, PLACEBO, POST_RISE, POST_X1, RISING, SEED,
                        SERIES_STEP, SERIES_X0, SPECK_RING, SPECKS, SWING, WINDOW_HH)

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
PENCIL = TOKENS["green"]  # flask, series and nodes (opacity varies per stroke)
SERUM = TOKENS["green-soft"]
WASH = TOKENS["brown"]  # placebo windows, credible band and the observed node
RIM = TOKENS["brown-strong"]  # watercolour edge of that node
CRACK_INK = TOKENS["brown-strong"]  # the one accent: crack, glass grit, dust
GHOST = TOKENS["ink-muted"]  # dashed counterfactual, placebo forecasts, ghost node
GLINT = TOKENS["surface"]  # light on the glass and along the crack

rng = np.random.default_rng(SEED)
F = FLASK
CX = F["cx"]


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


def chaikin(p, rounds=1):
    """Corner cutting for an open polyline (end points stay put)."""
    p = np.asarray(p, float)
    for _ in range(rounds):
        q = np.empty((2 * (len(p) - 1), 2))
        q[0::2] = 0.75 * p[:-1] + 0.25 * p[1:]
        q[1::2] = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p


def quad(p0, c, p2, n=16):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0) + 2 * t * (1 - t) * np.asarray(c) + t**2 * np.asarray(p2)


def fillet(pts, radii):
    """Polyline whose interior corners become quadratic arcs of the given radii."""
    pts = np.asarray(pts, float)
    out = [pts[:1]]
    for a, b, c, r in zip(pts[:-2], pts[1:-1], pts[2:], radii):
        ra, rc = min(r, np.linalg.norm(a - b) / 2), min(r, np.linalg.norm(c - b) / 2)
        out.append(quad(b + unit(a - b) * ra, b, b + unit(c - b) * rc))
    out.append(pts[-1:])
    return resample(np.vstack(out), 2.0)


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


def pencil(pts, w, a, passes=((0.0, 1.0, 1.0, 0.0),), wob=0.5, taper=(0.15, 0.2)):
    """Layered pencil passes over one curve: (offset px, width x, opacity x, max trim).
    Passes further from the line wander more, like a hand searching for it."""
    out = []
    nrm = normals(pts)
    for off, wf, af, trim in passes:
        q = pts + nrm * (off + wobble(len(pts), wob * (1 + abs(off) / 2.5)))[:, None]
        i0 = int(rng.uniform(0, trim) * len(q))
        i1 = len(q) - int(rng.uniform(0, trim) * len(q))
        out.append(f'<path d="{ribbon(q[i0:i1], w * wf, taper=taper)}" fill-opacity="{a * af:.2f}"/>')
    return out


def dashes(pts, dash=11.0, gap=7.5, jitter=0.25):
    """Hand-inked dashes along a curve: lengths and gaps vary a little."""
    pts = resample(pts, 1.0)
    out, s = [], rng.uniform(0, gap)
    while s < len(pts) - 2:
        e = min(s + dash * rng.uniform(1 - jitter, 1 + jitter), len(pts) - 1)
        out.append(pts[int(s):int(e) + 1])
        s = e + gap * rng.uniform(1 - jitter, 1 + jitter)
    return out


def hand_circle(cx, cy, r, overlap=0.2, n=80):
    """Marker circle: slightly uneven radius, start and end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + overlap, n) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.03 * np.sin(2 * th + rng.uniform(0, 6)) + 0.015 * np.sin(3 * th))
    return np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]


# ----------------------------------------------------------------- flask
def flask_side(s):
    """One side of the flask (s = +1 right, -1 left), from the rim to the middle of the base."""
    v = [(F["lip_hw"], F["lip_y"]), (F["neck_hw"], F["neck_top"]), (F["neck_hw"], F["shoulder_y"]),
         (F["base_hw"], F["base_y"]), (0.0, F["base_y"])]
    return fillet([(CX + s * x, y) for x, y in v], [F["r_lip"], F["r_shoulder"], F["r_base"]])


def wall_x(y, s):
    """x of the straight cone wall at height y."""
    t = (y - F["shoulder_y"]) / (F["base_y"] - F["shoulder_y"])
    return CX + s * (F["neck_hw"] + t * (F["base_hw"] - F["neck_hw"]))


def crack_x(y):
    c = np.asarray(CRACK)[::-1]  # increasing y for interp
    return float(np.interp(y, c[:, 1], c[:, 0]))


LEFT, RIGHT = flask_side(-1), flask_side(1)
OUTLINE = np.vstack([LEFT[::-1], RIGHT])  # base middle -> left rim -> right rim -> base middle
ENTRY = np.array([wall_x(LEVEL_PRE, -1), LEVEL_PRE - MENISCUS])  # the series meets the glass
EXIT = np.array([wall_x(LEVEL_POST, 1), LEVEL_POST - MENISCUS])  # and leaves it, lifted
SPLIT = np.array([crack_x(LEVEL_PRE), LEVEL_PRE])  # where the counterfactual starts


def flask():
    svg = []
    for side in (LEFT, RIGHT):
        svg += pencil(side, 2.7, 0.9, passes=((0.0, 1.0, 1.0, 0.0), (1.7, 0.5, 0.5, 0.18), (-2.6, 0.4, 0.32, 0.3),
                                               (4.4, 0.35, 0.22, 0.4)), taper=(0.04, 0.12))
    base = np.c_[np.linspace(CX - F["base_hw"] - 6, CX + F["base_hw"] + 9, 130), np.full(130, F["base_y"] + 1.4)]
    svg += pencil(base, 1.4, 0.55, taper=(0.1, 0.1))  # a quick ruled stroke that runs past the corners
    th = np.linspace(0, 2 * np.pi + 0.35, 140) + 2.6  # mouth: a loop that overshoots its start
    rim = np.c_[CX + F["lip_hw"] * np.cos(th), F["lip_y"] + F["rim_ry"] * np.sin(th)]
    svg += pencil(rim, 2.2, 0.85, passes=((0.0, 1.0, 1.0, 0.0), (1.2, 0.45, 0.45, 0.25)), taper=(0.08, 0.1))
    return svg


def glint():
    """Light catching the glass: a surface-white stroke down the left of the cone, seen on the serum."""
    y = np.linspace(LEVEL_PRE + 12, F["base_y"] - 30, 50)
    stroke = ribbon(np.c_[wall_x(y, -1) + 15, y], 3.2, taper=(0.3, 0.3))
    return f'<path d="{stroke}" fill="{GLINT}" fill-opacity="0.8"/>'


def paper_cut(center, size, angle):
    """Soft rectangle with hand-cut edges, turned by angle degrees."""
    (cx, cy), (w, h), ang = center, size, math.radians(angle)
    u, v = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    corners = [np.array([cx, cy]) + sx * w / 2 * u + sy * h / 2 * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    edge = np.vstack([resample([a, b], 3.0)[:-1] for a, b in zip(corners, corners[1:] + corners[:1])])
    edge += normals(np.vstack([edge, edge[:1]]))[:-1] * wobble(len(edge), 0.7)[:, None]
    return path_d(edge, close=True)


# ----------------------------------------------------------------- serum
def surface(x, level, s):
    """Flat serum surface that climbs the glass a little at the wall on side s."""
    return level - MENISCUS * np.exp(-np.abs(x - wall_x(level, s)) / 6)


def serum():
    lo, hi = OUTLINE.min(0), OUTLINE.max(0)
    xl = np.linspace(lo[0] - 10, SPLIT[0], 60)
    xr = np.linspace(crack_x(LEVEL_POST), hi[0] + 10, 60)
    step = [(x, y) for x, y in CRACK if LEVEL_POST < y < LEVEL_PRE][::-1]  # liquid wall along the crack
    poly = np.vstack([np.c_[xl, surface(xl, LEVEL_PRE, -1)], step, np.c_[xr, surface(xr, LEVEL_POST, 1)],
                      [[hi[0] + 10, F["base_y"] + 20], [lo[0] - 10, F["base_y"] + 20]]])
    span = np.linalg.norm(hi - lo)
    mid = (lo + hi) / 2
    t = np.linspace(-span / 2, span / 2, 60)
    hatch, off = [], -span / 2
    while off < span / 2:  # loose pencil hatching over the wash
        la = math.radians(-34 + rng.normal(0, 3))
        d = np.array([math.cos(la), math.sin(la)])
        n = np.array([-d[1], d[0]])
        pts = mid + n * off + np.outer(t, d) + n * wobble(len(t), 0.8)[:, None]
        hatch.append(f'<path d="{path_d(pts)}" stroke-opacity="{rng.uniform(0.18, 0.34):.2f}"/>')
        off += 6.5 * rng.uniform(0.7, 1.3)
    defs = [f'<clipPath id="glass"><path d="{path_d(OUTLINE, close=True)}"/></clipPath>',
            f'<clipPath id="outside"><path clip-rule="evenodd" d="M0 0H{W}V{H}H0Z{path_d(OUTLINE, close=True)}"/>'
            "</clipPath>",
            f'<clipPath id="liquid"><path d="{path_d(poly, close=True)}"/></clipPath>']
    body = ['<g clip-path="url(#glass)"><g clip-path="url(#liquid)">',
            f'<rect x="{f1(lo[0])}" y="{f1(LEVEL_POST - 10)}" width="{f1(hi[0] - lo[0])}" '
            f'height="{f1(hi[1] - LEVEL_POST + 20)}" fill="{SERUM}" fill-opacity="0.55"/>',
            f'<g fill="none" stroke="{PENCIL}" stroke-width="0.9" stroke-linecap="round">', *hatch, "</g>",
            "</g></g>"]
    return defs, body


def bubbles():
    svg = []
    for cx, cy, r in BUBBLES + RISING:
        svg.append(f'<path d="{ribbon(hand_circle(cx, cy, r), 1.4, taper=(0.1, 0.1))}" fill-opacity="0.7"/>')
    return svg


# ----------------------------------------------------------------- the series
def series_pre():
    n = int(round((ENTRY[0] - SERIES_X0) / SERIES_STEP)) + 1
    x = np.linspace(SERIES_X0, ENTRY[0], n)
    t = np.linspace(0, 1, n)
    calm = np.clip(0.3 + 5 * t, 0, 1)  # the pencil lands gently
    y = ENTRY[1] + DRIFT * (1 - t) ** 1.3 + calm * (wobble(n, SWING, 2.2) + rng.normal(0, JITTER, n))
    y -= (y[-1] - ENTRY[1]) * t**3  # meet the glass exactly at the serum level
    return np.c_[x, y]


def series_post():
    n = int(round((POST_X1 - EXIT[0]) / SERIES_STEP)) + 1
    x = np.linspace(EXIT[0], POST_X1, n)
    t = np.linspace(0, 1, n)
    noise = wobble(n, SWING * 0.6, 2.2) + rng.normal(0, JITTER, n)
    noise = (noise - noise[0]) * np.clip(t * 5, 0, 1)
    return np.c_[x, EXIT[1] - POST_RISE * t + noise]


def counterfactual():
    x = np.linspace(SPLIT[0], CF_X1, 140)
    t = (x - SPLIT[0]) / (CF_X1 - SPLIT[0])
    wob = wobble(len(x), 1.5, 16)
    return np.c_[x, SPLIT[1] + CF_TREND * t + wob - wob[0]], t


def band(cf, t):
    """Narrow credible band around the counterfactual, a soft wash outside the glass."""
    hw = BAND[0] + (BAND[1] - BAND[0]) * np.sqrt(t)
    upper = cf - np.c_[np.zeros_like(hw), hw + wobble(len(hw), 0.7)]
    lower = cf + np.c_[np.zeros_like(hw), hw + wobble(len(hw), 0.7)]
    return [f'<path d="{path_d(np.vstack([upper, lower[::-1]]), close=True)}" fill="url(#bandfade)" '
            'clip-path="url(#outside)"/>']


def placebo_forecasts(pre):
    """Fake interventions in earlier, untreated windows: a paper-cut window, and inside it a
    dashed forecast that drifts off the observed series all the same."""
    smooth = gaussian_filter1d(pre[:, 1], 2, mode="nearest")
    out = []
    for xs, length, end, tilt in PLACEBO:
        x = np.linspace(xs, xs + length, 60)
        u = np.linspace(0, 1, 60)
        y = np.interp(x, pre[:, 0], smooth) + end * (3 * u**2 - 2 * u**3)
        y += np.interp(xs, pre[:, 0], pre[:, 1]) - y[0]
        window = paper_cut((xs + length / 2, y[0] + end / 2), (length + 14, 2 * WINDOW_HH), tilt)
        out.append((np.c_[x, y], window))
    return out


def nodes(obs_node, cf_node):
    """Filled brown node where the observed series ends, dashed ghost node for the counterfactual."""
    ox, oy = obs_node
    gx, gy = cf_node
    return [
        f'<circle cx="{f1(ox)}" cy="{f1(oy)}" r="{NODE_R}" fill="{WASH}"/>',
        f'<circle cx="{f1(ox)}" cy="{f1(oy)}" r="{NODE_R}" fill="url(#nodewash)"/>',
        f'<circle cx="{f1(gx)}" cy="{f1(gy)}" r="{NODE_R - 1}" fill="none" stroke="{GHOST}" stroke-opacity="0.5" '
        f'stroke-width="1.9" stroke-dasharray="5.2 4.2" stroke-linecap="round"/>',
    ]


def series():
    pre = series_pre()
    post = series_post()
    cf, t = counterfactual()
    obs_node = post[-1] + np.array([NODE_R + 2, 0])
    cf_node = cf[-1] + np.array([NODE_R + 2, 0])
    windows = []
    ghost = [f'<g fill="none" stroke="{GHOST}" stroke-linecap="round" stroke-width="2.1">']
    for d in dashes(cf, dash=12, gap=8):
        ghost.append(f'<path d="{path_d(d)}" stroke-opacity="{rng.uniform(0.55, 0.7):.2f}"/>')
    for forecast, window in placebo_forecasts(pre):
        windows.append(f'<path d="{window}" fill="{WASH}" fill-opacity="0.62"/>')
        for d in dashes(forecast, dash=8, gap=6):
            ghost.append(f'<path d="{path_d(d)}" stroke-opacity="{rng.uniform(0.5, 0.62):.2f}" stroke-width="1.9"/>')
    ghost.append("</g>")
    xl = np.linspace(ENTRY[0], SPLIT[0], 60)
    xr = np.linspace(crack_x(LEVEL_POST), EXIT[0], 30)
    svg = []
    for pts in (pre, post):
        pts = resample(chaikin(pts, 1), 2.0)
        svg += pencil(pts, 2.4, 0.88, passes=((0.0, 1.0, 1.0, 0.0), (1.2, 0.45, 0.35, 0.15)), taper=(0.03, 0.03))
    for pts in (np.c_[xl, surface(xl, LEVEL_PRE, -1)], np.c_[xr, surface(xr, LEVEL_POST, 1)]):
        svg += pencil(pts, 2.0, 0.82, taper=(0.05, 0.05))
    return windows + band(cf, t), ghost, svg, nodes(obs_node, cf_node), obs_node


# ----------------------------------------------------------------- crack, grit, dust
def crack():
    main = resample(CRACK, 1.2)
    lit = main[(main[:, 1] < F["base_y"] - 6) & (main[:, 1] > LEVEL_POST + 8)]  # light edge, seen on the serum
    width = np.linspace(*CRACK_W, len(main))
    svg = [f'<path d="{ribbon(lit + np.array([-2.2, 0]), 1.3, taper=(0.2, 0.2), w_min=0.2)}" fill="{GLINT}" '
           f'fill-opacity="0.9"/>',
           f'<path d="{ribbon(main, width, taper=(0.02, 0.25), press_amp=0.12, w_min=0.4)}" fill-opacity="0.92"/>']
    for br in CRACK_BRANCHES:
        svg.append(f'<path d="{ribbon(resample(br, 1.2), 1.4, taper=(0.02, 0.75), w_min=0.2)}" fill-opacity="0.85"/>')
    for cx, cy, r in CHIPS:  # glass grit under the base
        a0 = rng.uniform(0, 2 * np.pi)
        tri = np.c_[cx + r * np.cos(a0 + np.array([0, 2.3, 4.1])), cy + r * np.sin(a0 + np.array([0, 2.3, 4.1]))]
        svg.append(f'<path d="{path_d(tri, close=True)}" fill-opacity="{rng.uniform(0.55, 0.8):.2f}"/>')
    return svg


def specks():
    svg = []
    c = np.asarray(CRACK)
    for _ in range(GRIT):  # glass dust shaken off along the crack
        x, y = c[rng.integers(len(c))] + rng.normal(0, [9, 4])
        svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{rng.uniform(0.6, 1.3):.1f}" fill="{CRACK_INK}" '
                   f'fill-opacity="{rng.uniform(0.3, 0.6):.2f}"/>')
    (cx, cy), (r0, r1) = SPECK_RING
    for _ in range(SPECKS):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(r0, r1)
        x, y = cx + rad * math.cos(ang), cy + rad * math.sin(ang) * 0.9
        col = CRACK_INK if rng.random() < 0.5 else PENCIL
        svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{rng.uniform(0.7, 1.6):.1f}" fill="{col}" '
                   f'fill-opacity="{rng.uniform(0.18, 0.45):.2f}"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    serum_defs, serum_body = serum()
    wash, ghost, lines, node_marks, (ox, oy) = series()
    defs = [
        f'<linearGradient id="bandfade" x1="{f1(SPLIT[0])}" y1="0" x2="{f1(CF_X1)}" y2="0" '
        'gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{WASH}" stop-opacity="0.95"/><stop offset="0.75" stop-color="{WASH}" '
        f'stop-opacity="0.8"/><stop offset="1" stop-color="{WASH}" stop-opacity="0"/></linearGradient>',
        f'<radialGradient id="nodewash" cx="{f1(ox - 2)}" cy="{f1(oy - 3)}" r="{NODE_R + 1.5}" '
        f'gradientUnits="userSpaceOnUse"><stop offset="0.5" stop-color="{RIM}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{RIM}" stop-opacity="0.22"/></radialGradient>',
        *serum_defs,
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A flask of serum on a time series, cracked at the intervention: past the crack the serum stands higher "
        "while the dashed counterfactual keeps the old level; two placebo windows already drift</title>",
        "<defs>", *defs, "</defs>",
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="washes">', *wash, "</g>",
        '<g id="serum">', *serum_body, "</g>",
        glint(),
        '<g id="counterfactual">', *ghost, "</g>",
        f'<g id="series" fill="{PENCIL}">', *lines, "</g>",
        f'<g id="flask" fill="{PENCIL}">', *flask(), *bubbles(), "</g>",
        f'<g id="crack" fill="{CRACK_INK}">', *crack(), "</g>",
        '<g id="nodes">', *node_marks, "</g>",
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
