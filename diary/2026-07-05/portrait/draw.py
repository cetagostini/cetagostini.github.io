#!/usr/bin/env python3
"""Diary portrait for 2026-07-05 ('new site who dis'), drawn as a vector in the site palette:
a pencil-sketched retro computer whose screen shows tiny people linked by a causal graph, with
dashed ghost trails leaking out of the screen (DAGs everywhere).

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, ellipses, one radial
gradient; no embedded raster, no filters, no text) and exports it with rsvg-convert to the
entry's image, images/laptopv0.001.jpg (800 x 800). The composition lives in shape_data.py;
the hand wobble comes from a seeded RNG, so reruns are byte-identical.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python diary/2026-07-05/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import (BEZEL, BEZEL_STROKES, BUN, BUTTON_DOT, BUTTONS, CASE_BODY, CASE_SIDES, CASE_TOP,
                        CASE_TOP_STROKES, DRIVE, DRIVE_DOT, EDGES, FIGURES, HAIR, HEAD, KEYBOARD, LED, MONITOR_C,
                        MONITOR_TILT, NECK, NECK_FILL, NECK_HATCH, NODES, POSES, SCREEN, SCREEN_STROKES, SEED, SHADOW,
                        SPECKS, TRAILS, WASH_SHIFT)

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SVG = HERE / "portrait.svg"  # vector source
IMAGE = ROOT / "images" / "laptopv0.001.jpg"  # the diary entry's image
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
INK = TOKENS["green"]  # all pencil lines (opacity varies per stroke)
WASH = TOKENS["brown"]  # screen glass and highlighted nodes
WASH_RIM = TOKENS["brown-strong"]  # faint watercolour edge on node washes, pencil dust
GHOST = TOKENS["ink-muted"]  # dashed "unobserved" nodes and edges
GHOST_OPACITY = 0.45
TRAIL = TOKENS["green-soft"]  # dashed trails leaving the screen, the power light

SCREEN_WASH = 0.34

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


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = arclen(pts)
    s = np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def catmull(pts, step=1.0):
    """Centripetal Catmull-Rom through hand-placed waypoints."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(len(p) - 3):
        p0, p1, p2, p3 = p[i:i + 4]
        t1 = np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        t = np.linspace(t1, t2, max(int(np.linalg.norm(p2 - p1) / step), 2), endpoint=False)[:, None]
        a1 = (t1 - t) / t1 * p0 + t / t1 * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / t2 * a1 + t / t2 * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(p[-2][None])
    return np.vstack(out)


def superellipse(cx, cy, a, b, n, step=2.0):
    """Closed CRT-glass outline, starting at the right middle and running clockwise."""
    t = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    pts = np.c_[cx + a * np.sign(c) * np.abs(c) ** (2 / n), cy + b * np.sign(s) * np.abs(s) ** (2 / n)]
    return resample(np.vstack([pts, pts[:1]]), step)[:-1]


def rounded_rect(cx, cy, hw, hh, r, step=2.0):
    """Closed rounded rectangle, starting at the right middle and running clockwise."""
    corners = [(cx + hw - r, cy + hh - r, 0.0), (cx - hw + r, cy + hh - r, 90.0),
               (cx - hw + r, cy - hh + r, 180.0), (cx + hw - r, cy - hh + r, 270.0)]
    pts = [(cx + hw, cy)]
    for ox, oy, a0 in corners:
        th = np.radians(np.linspace(a0, a0 + 90, 24))
        pts.extend(zip(ox + r * np.cos(th), oy + r * np.sin(th)))
    pts.append((cx + hw, cy))
    return resample(np.array(pts), step)[:-1]


def ring_idx(ring, s0, s1):
    return np.arange(round(s0 * len(ring)), round(s1 * len(ring))) % len(ring)


def drift(n, amp, corr):
    """Smooth random offset: the slow sway of a hand drawing a long line."""
    pad = int(3 * corr) + 1
    z = gaussian_filter1d(rng.normal(size=n + 2 * pad), corr)[pad:pad + n]
    m = np.abs(z).max()
    return amp * z / m if m > 0 else z


def ribbon(pts, w0, taper=(8.0, 12.0), press_amp=0.2, w_min=0.3):
    """Closed outline of an ink stroke: tapered ends (px), slow pressure wobble."""
    s = arclen(pts)
    L = max(s[-1], 1e-6)
    ta, tb = taper
    tap = np.clip(np.minimum(s / ta, (L - s) / tb), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s / L * rng.uniform(0.5, 1.6) + rng.uniform()))
    half = (w0 * tap * press + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


def stroke(pts, w, a, taper=(8.0, 12.0), press=0.2):
    return f'<path d="{ribbon(pts, w, taper, press)}" fill-opacity="{a:.2f}"/>'


def echo(pts, w, a, n=1, share=(0.35, 0.75), off=(1.4, 3.2)):
    """Faint extra passes along part of a line, the way a pencil goes back over itself."""
    svg = []
    for _ in range(n):
        k = int(rng.uniform(*share) * len(pts))
        i0 = int(rng.integers(0, max(len(pts) - k, 1)))
        seg = pts[i0:i0 + k]
        if len(seg) < 6:
            continue
        o = rng.uniform(*off) * rng.choice((-1, 1))
        seg = seg + normals(seg) * (o + drift(len(seg), 0.8, 18))[:, None]
        svg.append(stroke(seg, w * 0.42, a * 0.42, (12, 16), 0.3))
    return svg


def pen(pts, w, a, amp=0.6, corr=12, taper=(8.0, 12.0), press=0.2, echoes=0):
    """One hand-drawn stroke through waypoints, as a filled ribbon (inherits the group fill)."""
    pts = resample(catmull(pts), 1.5)
    if amp:
        pts = pts + normals(pts) * drift(len(pts), amp, corr)[:, None]
    return [stroke(pts, w, a, taper, press), *echo(pts, w, a, echoes)]


def edge(p, q, w, a, bow=0.0, over=(1.5, 5.0), echoes=1):
    """Straight-ish pencil edge between two corners, overshooting them a little."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    u = unit(q - p)
    p, q = p - u * rng.uniform(*over), q + u * rng.uniform(*over)
    mid = (p + q) / 2 + np.array([-u[1], u[0]]) * bow
    return pen([p, mid, q], w, a, amp=1.2, corr=30, taper=(6, 10), press=0.3, echoes=echoes)


def hand_circle(cx, cy, r, wob=0.03, n=64):
    """Marker circle: slightly uneven radius, start/end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.3, n) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + wob * np.sin(2 * th + rng.uniform(0, 6)) + wob / 2 * np.sin(3 * th + rng.uniform(0, 6)))
    return path_d(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)])


def chevron(tip, back_dir, size=6.5, spread=math.radians(36)):
    u = unit(np.asarray(back_dir, float))
    arms = []
    for sgn in (-1, 1):
        c, s = math.cos(sgn * spread), math.sin(sgn * spread)
        arms.append(tip + size * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c]))
    return f"M{f1(arms[0][0])} {f1(arms[0][1])}L{f1(tip[0])} {f1(tip[1])}L{f1(arms[1][0])} {f1(arms[1][1])}"


def trim(pts, d0, d1):
    """Cut a polyline back from both ends by straight-line distance (stop short of the nodes)."""
    i0 = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1) >= d0)) if d0 else 0
    i1 = len(pts) - int(np.argmax(np.linalg.norm(pts[::-1] - pts[-1], axis=1) >= d1)) if d1 else len(pts)
    return pts[i0:i1]


def hatch(box, ang, gap, w=1.0, a=(0.25, 0.45)):
    """Parallel pencil hatching inside an axis-aligned box."""
    x0, y0, x1, y1 = box
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    n = np.array([-d[1], d[0]])
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    span = math.hypot(x1 - x0, y1 - y0) / 2
    t = np.arange(-span, span, 0.5)[:, None]
    svg = []
    off = -span
    while off < span:
        pts = c + n * off + t * d
        keep = pts[(pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
        if len(keep) > 6:
            svg += pen([keep[0], keep[-1]], w, rng.uniform(*a), amp=0.3, corr=6, taper=(2, 3))
        off += gap * rng.uniform(0.8, 1.2)
    return svg


# ----------------------------------------------------------------- computer
MX, MY = MONITOR_C
BEZEL_RING = superellipse(MX, MY, *BEZEL)
SCREEN_RING = superellipse(MX, MY + SCREEN[3], *SCREEN[:3])


def ring_strokes(ring, spec, w, a, amp=1.5, echoes=1):
    svg = []
    out = -normals(ring)
    for s0, s1, off in spec:
        idx = ring_idx(ring, s0, s1)
        pts = ring[idx] + out[idx] * (off + drift(len(idx), amp, 30))[:, None]
        svg += [stroke(pts, w, a, (14, 22), 0.34), *echo(pts, w, a, echoes)]
    return svg


def case():
    cx, cy, hw, hh = CASE_TOP
    top = rounded_rect(cx, cy, hw, hh, hh * 0.85)
    svg = [f'<path d="{path_d(CASE_BODY, close=True)}" fill="{BG}"/>', f'<g fill="{INK}">']
    svg += ring_strokes(top, CASE_TOP_STROKES, 2.8, 0.88, amp=0.8)
    for pts, w, a in CASE_SIDES:
        svg += pen(pts, w, a, amp=0.9, corr=20, echoes=1)
    for pts, w, a in DRIVE:
        svg += pen(pts, w, a, amp=0.3, taper=(3, 4))
    svg.append("</g>")
    for x, y, r in BUTTONS:
        svg.append(f'<path d="{hand_circle(x, y, r, 0.05)}" fill="none" stroke="{INK}" stroke-width="2.2" '
                   f'stroke-linecap="round"/>')
    for x, y, r in (BUTTON_DOT, DRIVE_DOT):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{INK}" fill-opacity="0.85"/>')
    return svg


def neck():
    svg = [f'<path d="{path_d(NECK_FILL, close=True)}" fill="{BG}"/>', f'<g fill="{INK}">']
    for pts, w, a in NECK:
        svg += pen(pts, w, a, amp=0.6, corr=16)
    svg += hatch(*NECK_HATCH)
    svg.append("</g>")
    return svg


def monitor():
    svg = [f'<path d="{path_d(BEZEL_RING, close=True)}" fill="{BG}"/>']
    dx, dy, grow = WASH_SHIFT
    a, b, n = SCREEN[:3]
    wash = superellipse(MX + dx, MY + SCREEN[3] + dy, a + grow, b + grow, n)
    wash = wash + normals(wash) * drift(len(wash), 1.6, 40)[:, None]
    svg.append(f'<path d="{path_d(wash, close=True)}" fill="{WASH}" fill-opacity="{SCREEN_WASH}"/>')
    svg.append(f'<g fill="{INK}">')
    svg += ring_strokes(BEZEL_RING, BEZEL_STROKES, 3.8, 0.95, echoes=2)
    svg += ring_strokes(SCREEN_RING, SCREEN_STROKES, 3.0, 0.9, amp=0.9)
    svg.append("</g>")
    x, y, r = LED
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{TRAIL}"/>')
    return svg


def keyboard():
    kb = KEYBOARD
    by, bx0, bx1 = kb["back"]
    fy, fx0, fx1 = kb["front"]
    lip = kb["lip"]
    body = [(bx0, by), (bx1, by), (fx1, fy), (fx1 - 2, fy + lip), (fx0 + 2, fy + lip), (fx0, fy)]
    svg = [f'<path d="{path_d(body, close=True)}" fill="{BG}"/>', f'<g fill="{INK}">']
    svg += edge((bx0, by), (bx1, by), 3.0, 0.9, bow=-1.5)
    svg += edge((bx0, by), (fx0, fy), 3.2, 0.9, bow=1.0, echoes=0)
    svg += edge((bx1, by), (fx1, fy), 3.2, 0.9, bow=-1.0, echoes=0)
    svg += edge((fx0, fy), (fx1, fy), 2.2, 0.7, bow=-0.8, over=(0.5, 2.0), echoes=0)
    lip_line = [(fx0 - 0.5, fy - 1), (fx0 + 1.5, fy + lip * 0.75), (fx0 + 9, fy + lip),
                ((fx0 + fx1) / 2, fy + lip + 1), (fx1 - 9, fy + lip), (fx1 - 1.5, fy + lip * 0.75), (fx1 + 0.5, fy - 1)]
    svg += pen(lip_line, 3.4, 0.9, amp=0.9, corr=30, echoes=1)
    space_row, share = kb["space"]
    for row, (v, n) in enumerate(kb["rows"]):
        y = by + v * (fy - by)
        x0 = bx0 + v * (fx0 - bx0) + 18 + 6 * v
        x1 = bx1 + v * (fx1 - bx1) - 18 - 6 * v
        spans = [(x0, x1, n)]
        if row == space_row:
            sw = share * (x1 - x0)
            m = (x0 + x1) / 2
            k = round(n * (1 - share) / 2)
            spans = [(x0, m - sw / 2 - 6, k), (m + sw / 2 + 6, x1, k)]
            sp = rounded_rect(m, y, sw / 2, 4.0, 3.8)
            svg.append(stroke(np.vstack([sp, sp[:8]]), 2.0, 0.85, (4, 6), 0.25))
        for a, b, k in spans:
            pitch = (b - a) / k
            for i in range(k):
                xc = a + (i + 0.5) * pitch + rng.normal(0, 0.9)
                half = pitch * rng.uniform(0.22, 0.38)
                yc = y + rng.normal(0, 0.6)
                tilt = rng.normal(0, 0.7)
                pts = np.c_[np.linspace(xc - half, xc + half, 8), np.linspace(yc - tilt, yc + tilt, 8)]
                svg.append(stroke(pts, 2.3 + 0.8 * v, rng.uniform(0.55, 0.78), (2.5, 3.5), 0.2))
    cx, cy, hw, rows = SHADOW
    for r in range(rows):
        half = hw * (1 - r / rows) * rng.uniform(0.85, 1.0)
        x = cx + rng.normal(0, 12)
        svg += pen([(x - half, cy + 4 * r), (x, cy + 4 * r + 0.8), (x + half, cy + 4 * r)], 1.2,
                   rng.uniform(0.18, 0.32), amp=0.6, corr=24, taper=(30, 30))
    svg.append("</g>")
    return svg


# ----------------------------------------------------------------- screen: people + graph
def loop(cx, cy, rx, ry, turns=(1.06, 1.16), n=70):
    """Small hand loop (a head, a bun): drawn a bit more than once round, radius drifting."""
    turns = rng.uniform(*turns)
    th = rng.uniform(1.7, 2.3) + np.linspace(0, 2 * np.pi * turns, n)
    k = (1 + rng.uniform(-0.1, 0.1) * np.linspace(0, 1, n)) * (1 + 0.04 * np.sin(2 * th + rng.uniform(0, 6.3)))
    return np.c_[cx + rx * k * np.cos(th), cy + ry * k * np.sin(th)]


def figure(x, y, s, lean, pose, wide, hair):
    c, sn = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    rot = np.array([[c, -sn], [sn, c]])

    def place(local, xs=1.0):
        return np.array([x, y]) + s * (np.asarray(local, float) * (xs, 1.0)) @ rot.T

    svg = [stroke(place(loop(0, 0, *HEAD)), 2.1, 0.92, (3, 6), 0.2)]
    for line in POSES[pose]:
        svg += pen(place(line, wide), 2.1, 0.92, amp=0.35, corr=8, taper=(3.0, 5.0))
    if hair == "bun":
        bx, by, br = BUN
        svg.append(stroke(place(loop(bx, by, br, br * 0.9, (1.2, 1.35), 40)), 1.6, 0.85, (2, 3), 0.2))
    elif hair:
        for line in HAIR[hair]:
            svg += pen(place(line), 1.5, 0.82, amp=0.2, corr=6, taper=(2.0, 3.0))
    return svg


def node_xy(ref):
    return np.array(NODES[ref][:2]) if isinstance(ref, str) else np.asarray(ref, float)


def gap(ref):
    return NODES[ref][2] + 3 if isinstance(ref, str) else 0


def edges():
    svg = [f'<g fill="{INK}">']
    soft = []
    for path, style in EDGES:
        pts = resample(trim(catmull([node_xy(p) for p in path]), gap(path[0]), gap(path[-1])), 1.5)
        pts = pts + normals(pts) * drift(len(pts), 0.5, 14)[:, None]
        if style == "arrow":
            svg.append(stroke(pts, 1.6, 0.78, (5, 4)))
            soft.append(f'<path d="{chevron(pts[-1], pts[-6] - pts[-1])}" fill="none" stroke="{INK}" '
                        f'stroke-opacity="0.88" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>')
        elif style == "dash":
            soft.append(f'<path d="{path_d(pts)}" fill="none" stroke="{TRAIL}" stroke-width="1.6" '
                        f'stroke-dasharray="4.5 3.5" stroke-linecap="round"/>')
        else:
            soft.append(f'<path d="{path_d(pts)}" fill="none" stroke="{GHOST}" stroke-opacity="{GHOST_OPACITY}" '
                        f'stroke-width="1.4" stroke-dasharray="3.5 3" stroke-linecap="round"/>')
    svg.append("</g>")
    return svg + soft


def node(cx, cy, r, kind):
    if kind == "o":
        return [f'<path d="{hand_circle(cx, cy, r)}" fill="none" stroke="{INK}" stroke-opacity="0.9" '
                f'stroke-width="1.7" stroke-linecap="round"/>']
    if kind == "fill":
        return [f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{WASH}"/>',
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="url(#wash)"/>',
                f'<path d="{hand_circle(cx, cy, r - 0.3, 0.05)}" fill="none" stroke="{WASH_RIM}" '
                f'stroke-opacity="0.4" stroke-width="1.1"/>']
    return [f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{GHOST}" stroke-opacity="{GHOST_OPACITY}" '
            f'stroke-width="1.5" stroke-dasharray="3 2.6" stroke-linecap="round"/>']


def screen():
    svg = edges()
    svg.append(f'<g fill="{INK}">')
    for fig in FIGURES:
        svg += figure(*fig)
    svg.append("</g>")
    for cx, cy, r, kind in NODES.values():
        svg += node(cx, cy, r, kind)
    return svg


# ----------------------------------------------------------------- leaving the screen
def trails():
    svg = []
    for path, (nx, ny, nr, kind) in TRAILS:
        pts = resample(trim(catmull([node_xy(p) for p in path]), gap(path[0]), 0), 1.5)
        pts = pts + normals(pts) * drift(len(pts), 1.0, 20)[:, None]
        svg.append(f'<path d="{path_d(pts)}" fill="none" stroke="{TRAIL}" stroke-width="2.1" '
                   f'stroke-dasharray="7 5.5" stroke-linecap="round"/>')
        if kind == "ghost":
            svg.append(f'<path d="{chevron(pts[-1], pts[-8] - pts[-1], size=8.5)}" fill="none" stroke="{TRAIL}" '
                       f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>')
        svg += node(nx, ny, nr, kind)
    return svg


def specks():
    svg = []
    for cx, cy, spread, n in SPECKS:
        for _ in range(n):
            x, y = cx + rng.normal(0, spread / 2), cy + rng.normal(0, spread / 2.5)
            rx, ry = rng.uniform(0.8, 1.7), rng.uniform(0.7, 1.2)
            tok = WASH_RIM if rng.random() < 0.7 else INK
            svg.append(f'<ellipse cx="{f1(x)}" cy="{f1(y)}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{tok}" '
                       f'fill-opacity="{rng.uniform(0.25, 0.5):.2f}" transform="rotate({rng.uniform(0, 180):.0f} '
                       f'{f1(x)} {f1(y)})"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    defs = f"""<defs>
  <radialGradient id="wash" cx="0.42" cy="0.38" r="0.62">
    <stop offset="0.5" stop-color="{WASH_RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{WASH_RIM}" stop-opacity="0.3"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Pencil sketch of a retro computer whose screen shows tiny people linked by a causal graph, "
        "dashed trails leaking out of the screen</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="specks">', *specks(), "</g>",
        '<g id="case">', *case(), "</g>",
        '<g id="neck">', *neck(), "</g>",
        f'<g transform="rotate({MONITOR_TILT[0]} {MONITOR_TILT[1]} {MONITOR_TILT[2]})">',
        '<g id="monitor">', *monitor(), "</g>",
        '<g id="screen">', *screen(), "</g>",
        '<g id="trails">', *trails(), "</g>",
        "</g>",
        f'<g id="keyboard" transform="rotate({KEYBOARD["tilt"][0]} {KEYBOARD["tilt"][1]} {KEYBOARD["tilt"][2]})">',
        *keyboard(), "</g>",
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
