#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: decision-making under
contradictions.

A traveller with a backpack, seen from behind, stops at a fork and scratches his head. The
signpost in front of him has three arrow boards pointing three different ways, each
painted with a pictogram instead of a place name: a flask (experiment), a scatter with its
fitted line (regression) and a chain of touchpoint nodes (attribution), the article's
three measurement views. Roads leave the junction to the left, to the right (that one
broken) and back the way he came, while an unsigned dashed trail climbs to a small
colosseum on a paper-cut sun: one destination, contradictory directions.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, ellipses, clip
paths, radial gradients and one gradient mask; no embedded raster, no filters, no text)
and exports it with rsvg-convert to the article's image,
images/decision_making_under_contradictions.jpg (800 x 800). The composition lives in
shape_data.py; a seeded RNG adds the hand wobble, so reruns are byte-identical.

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

from shape_data import (ARM_DOWN, ARM_UP, BOARDS, CAP, COLOSSEUM, EARS, FINGER_GAPS, GLYPH_SCALE, HALO, HAND, HAND_DOWN,
                        HEAD, HILLS, HORIZON, JUNCTION, LEGS, N_ARCHES, NECK, PACK, PACK_FLAP, PACK_HANDLE, PACK_POCKET,
                        POST_BASE, POST_HALF, POST_TOP, ROAD_K, ROADS, RUIN, SEED, SHADOW, SHOES, SUN, TIERS, TORSO,
                        TRAIL, TRAVELLER, TUFTS, VIGNETTE)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "decision_making_under_contradictions.jpg"  # the article's image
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
BG = TOKENS["bg"]  # paper, and the knock-out fill that hides what a shape stands in front of
INK = TOKENS["green"]  # all pencil linework (opacity varies per stroke)
TRAIL_INK = TOKENS["green-soft"]  # the unsigned dashed trail, and the traveller's shirt
WASH = TOKENS["brown"]  # boards, pole, backpack, sun, road surface
RIM = TOKENS["brown-strong"]  # watercolour edges, nails, crumbs
DUST = TOKENS["ink-muted"]  # pencil specks
MASK = TOKENS["surface"]  # luminance of the vignette mask (only its opacity varies)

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


def spline(pts, closed=False, n=12):
    """Catmull-Rom curve through hand-placed points."""
    p = np.asarray(pts, float)
    p = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    segs = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
            for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:])]
    return np.vstack(segs if closed else [*segs, p[-2:-1]])


def ellipse(cx, cy, rx, ry, rot=0.0, n=90):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = rx * np.cos(th), ry * np.sin(th)
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return np.c_[cx + x * c - y * s, cy + x * s + y * c]


def inset(poly, d):
    """Offset a convex polygon inward by d."""
    p = np.asarray(poly, float)
    t = unit(np.roll(p, -1, axis=0) - p)  # edge i runs from p[i] along t[i]
    n = np.c_[-t[:, 1], t[:, 0]]
    n *= np.sign(np.einsum("ij,ij->i", p.mean(0) - p, n))[:, None]
    q = p + n * d
    out = []
    for i in range(len(p)):  # vertex i: previous edge meets edge i
        s, _ = np.linalg.solve(np.c_[t[i - 1], -t[i]], q[i] - q[i - 1])
        out.append(q[i - 1] + s * t[i - 1])
    return np.array(out)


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


def pencil(pts, w=2.2, a=0.85, wob=0.6, taper=(9.0, 11.0), again=0.45, over=0.0, period=(60, 160)):
    """One hand-drawn line: a wobbling, tapered ribbon, plus (again > 0) a lighter second
    pass that starts and stops a little off the first, as when a pencil goes over a line twice."""
    p = np.asarray(pts, float)
    if over:  # let the stroke run past its corners, the way a quick sketch does
        p = np.vstack([p[:1] - unit(p[1] - p[0]) * over, p[1:-1], p[-1:] + unit(p[-1] - p[-2]) * over])
    p = resample(p, 2.0)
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


def ring(pts, **kw):
    """Pencil around a closed outline: starts anywhere, overlaps its start a little."""
    p = np.roll(np.asarray(pts, float), -int(rng.integers(len(pts))), axis=0)
    return pencil(np.vstack([p, p[: max(3, len(p) // 14)]]), **kw)


def broken(pts, seg=(50, 150), gap=(3, 9)):
    """Split a line into runs with small dry-brush gaps."""
    p = resample(pts, 2.0)
    s = arclen(p)
    runs, a = [], 0.0
    while a < s[-1]:
        b = a + rng.uniform(*seg)
        m = (s >= a) & (s <= b)
        if m.sum() > 3:
            runs.append(p[m])
        a = b + rng.uniform(*gap)
    return runs


def hatch(cid, polys, ang, gap, a, w=0.9, wob=0.5):
    """Parallel pencil hatching clipped to the union of polys."""
    allp = np.vstack(polys)
    lo, hi = allp.min(0), allp.max(0)
    mid, R = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2 + 4
    lines, off = [], -R + rng.uniform(0, gap)
    while off < R:
        la = math.radians(ang + rng.normal(0, 3))
        d = np.array([math.cos(la), math.sin(la)])
        pts = mid + np.array([-d[1], d[0]]) * off + np.outer(np.linspace(-R, R, max(int(R / 3), 8)), d)
        lines.append(f'<path d="{path_d(wobble(pts, wob, (30, 80)))}" '
                     f'stroke-opacity="{a * rng.uniform(0.7, 1.15):.2f}"/>')
        off += gap * rng.uniform(0.75, 1.3)
    clip = "".join(f'<path d="{path_d(p, True)}"/>' for p in polys)
    return [f'<clipPath id="{cid}">{clip}</clipPath>',
            f'<g clip-path="url(#{cid})" fill="none" stroke="{INK}" stroke-width="{w}" stroke-linecap="round">',
            *lines, "</g>"]


def chevron(tip, back_dir, size=10.0, spread=math.radians(37)):
    u = unit(np.asarray(back_dir, float))
    arms = []
    for sgn in (-1, 1):
        c, s = math.cos(sgn * spread), math.sin(sgn * spread)
        arms.append(tip + size * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c]))
    return np.array([arms[0], tip, arms[1]])


def speck(x, y, r, col, a):
    rx, ry, rot = r * rng.uniform(0.8, 1.4), r * rng.uniform(0.5, 0.9), rng.uniform(0, 180)
    return (f'<ellipse cx="{f1(x)}" cy="{f1(y)}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{col}" '
            f'fill-opacity="{a:.2f}" transform="rotate({rot:.0f} {f1(x)} {f1(y)})"/>')


def fill(poly, col, a=1.0):
    return f'<path d="{path_d(poly, True)}" fill="{col}"' + (f' fill-opacity="{a:.2f}"/>' if a < 1 else "/>")


def depth(y):
    """Ground scale at height y: 0 on the horizon, 1 at the fork."""
    return max(y - HORIZON, 0.0) / (JUNCTION[1] - HORIZON)


# ----------------------------------------------------------------- destination
def sun():
    cx, cy, r = SUN
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    rr = r * (1 + 0.018 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.01 * np.sin(5 * th + rng.uniform(0, 6.3)))
    disc = np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]
    svg = [fill(disc + rng.normal(0, 2.5, 2), WASH, 0.3),  # misregistered second sheet
           fill(disc, WASH, 0.62),
           f'<path d="{path_d(disc, True)}" fill="url(#sunrim)"/>']
    hx, hy, hr, a0, a1 = HALO  # dotted pencil arc, dots swelling toward its middle
    n = int(math.radians(a1 - a0) * hr / 8.5)
    for t in np.linspace(0, 1, n):
        th = math.radians(a0 + t * (a1 - a0) + rng.normal(0, 0.8))
        r = hr + rng.normal(0, 1.0)
        svg.append(speck(hx + r * math.cos(th), hy + r * math.sin(th), 0.7 + 1.1 * math.sin(math.pi * t),
                         DUST, 0.3 + 0.3 * math.sin(math.pi * t)))
    return svg


def colosseum():
    bx, by, wd = COLOSSEUM
    x0 = bx - wd / 2
    fx, fh = np.array(RUIN).T

    def top(f):
        return np.interp(f, fx, fh)

    def bow(f):  # the near side of the ring sits a touch higher than its ends
        return 3.0 * (1 - (2 * f - 1) ** 2)

    f = np.linspace(0, 1, 60)
    crest = np.c_[x0 + f * wd, by - top(f) - bow(f)]
    sil = np.vstack([[x0, by], crest, [x0 + wd, by]])
    svg = [fill(sil, BG, 0.9)]
    pitch = wd / N_ARCHES
    rows = (0.0, *TIERS, max(fh))
    for r in range(3):
        lo, hi = rows[r], rows[r + 1]
        for i in range(N_ARCHES):
            fc = (i + 0.5) / N_ARCHES
            half = 0.27 * pitch
            if top(fc + half / wd) < hi - 1 or top(fc - half / wd) < hi - 1:
                continue
            xc = x0 + fc * wd
            yb = by - lo - bow(fc) - 2.0
            if r == 2:  # attic: small square windows, every other bay
                if i % 2:
                    continue
                ys = by - hi - bow(fc) + 4.0
                hole = np.array([[xc - half * 0.7, yb - 3], [xc + half * 0.7, yb - 3],
                                 [xc + half * 0.7, ys + 2], [xc - half * 0.7, ys + 2]])
            else:
                spring = by - hi - bow(fc) + 3.0 + half
                th = np.linspace(math.pi, 2 * math.pi, 12)
                hole = np.vstack([[xc - half, yb], np.c_[xc + half * np.cos(th), spring + half * np.sin(th)],
                                  [xc + half, yb]])
            svg.append(fill(hole, INK, 0.16))
            svg += ring(hole, w=0.9, a=0.5, wob=0.12, taper=(1.5, 1.5), again=0)
    lines = [*pencil(crest, w=1.6, a=0.7, wob=0.3, taper=(4, 4), again=0.4),
             *pencil([[x0, by], crest[0]], w=1.6, a=0.7, wob=0.2, taper=(3, 3), again=0),
             *pencil([crest[-1], [x0 + wd, by]], w=1.4, a=0.6, wob=0.2, taper=(3, 3), again=0)]
    for h in TIERS:  # cornices, only where the wall still stands that high
        m = top(f) > h + 1
        if m.sum() > 2:
            lines += pencil(np.c_[x0 + f[m] * wd, by - h - bow(f[m])], w=1.1, a=0.55, wob=0.2, taper=(3, 3),
                            again=0)
    # the horizon this destination sits on
    lines += pencil([[x0 - 70, by + 2], [x0 - 20, by + 1], [x0 + wd + 30, by + 1], [x0 + wd + 80, by + 3]],
                    w=1.3, a=0.45, wob=0.6, taper=(30, 40), again=0.5)
    return svg + lines


def hills():
    """A faint far ridge on the other side of the fork, broken like a quick pencil line."""
    svg = []
    for piece in broken(spline(HILLS, n=14), seg=(60, 170), gap=(8, 22)):
        svg += pencil(piece, w=1.2, a=0.38, wob=0.5, taper=(16, 20), again=0.4)
    return svg


# ----------------------------------------------------------------- ground
def roads():
    bands, edges, cracks = [], [], []
    jx, jy = JUNCTION
    for rd in ROADS:
        c = wobble(resample(spline(rd["pts"], n=16), 2.0), 1.2, (140, 280))
        w = ROAD_K * (c[:, 1] - HORIZON)
        nrm = normals(c)
        s = arclen(c) / arclen(c)[-1]
        keep = np.ones(len(c), bool)
        if rd["gap"]:
            keep = (s < rd["gap"][0]) | (s > rd["gap"][1])
        open_ = np.hypot(c[:, 0] - jx, c[:, 1] - jy) > 34  # edges stay off the fork itself
        cuts = np.flatnonzero(np.diff(keep.astype(int))) + 1
        for run in np.split(np.arange(len(c)), cuts):
            if not keep[run[0]] or len(run) < 4:
                continue
            cc, ww, nn = c[run], w[run], nrm[run]
            sides = [cc + nn * (ww / 2)[:, None], cc - nn * (ww / 2)[:, None]]
            bands.append(fill(np.vstack([sides[0], sides[1][::-1]]), WASH))
            for side in sides:
                vis = open_[run]
                for seg in np.split(np.arange(len(run)), np.flatnonzero(np.diff(vis.astype(int))) + 1):
                    if vis[seg[0]] and len(seg) > 3:
                        for piece in broken(side[seg]):
                            edges += pencil(piece, w=1.9, a=0.7, wob=0.5, taper=(10, 14), again=0.4)
        if rd["gap"]:  # crumbled ends on both sides of the broken stretch
            for g in rd["gap"]:
                i = int(np.searchsorted(s, g))
                p, n, half = c[i], nrm[i], w[i] / 2
                t = unit(np.array([n[1], -n[0]]))
                k = np.linspace(-1, 1, 9)
                jag = p + np.outer(k * half, n) + np.outer(rng.normal(0, 2.2, 9) * (1 - 0.6 * k**2), t)
                cracks += pencil(jag, w=1.3, a=0.55, wob=0.2, taper=(4, 4), again=0)
            i0, i1 = (int(np.searchsorted(s, g)) for g in rd["gap"])
            for _ in range(16):
                i = int(rng.integers(i0, i1))
                p = c[i] + nrm[i] * rng.uniform(-0.55, 0.55) * w[i]
                cracks.append(speck(*p, rng.uniform(1.0, 2.6), RIM, rng.uniform(0.35, 0.7)))
    return ['<g opacity="0.13">', *bands, "</g>", f'<g fill="{INK}">', *edges, *cracks, "</g>"]


def trail():
    """The unsigned way to the destination: a dashed green-soft line whose dashes shorten
    with distance, ending in a small chevron below the colosseum."""
    c = wobble(resample(spline(TRAIL, n=16), 1.0), 1.5, (120, 240))
    s = arclen(c)
    svg, a = [], 0.0
    while True:
        k = depth(np.interp(a, s, c[:, 1]))
        dash, gap = 4 + 14 * k, 3 + 8 * k
        if a + dash > s[-1] - 6:
            break
        m = (s >= a) & (s <= a + dash)
        if m.sum() > 2:
            svg += pencil(c[m], w=1.8 + 1.8 * k, a=1.0, wob=0.2, taper=(2, 2), again=0)
        a += dash + gap
    tip = c[-1]
    svg += pencil(chevron(tip, c[-12] - tip, size=9), w=2.0, a=1.0, wob=0.1, taper=(2, 2), again=0)
    return [f'<g fill="{TRAIL_INK}">', *svg, "</g>"]


def tufts():
    svg = []
    for x, y in TUFTS:
        k = 0.35 + 0.75 * depth(y)
        for _ in range(int(rng.integers(3, 6))):
            bx = x + rng.normal(0, 4) * k
            ang = math.radians(-90 + rng.normal(0, 22))
            ln = rng.uniform(6, 13) * k
            p0 = np.array([bx, y + rng.normal(0, 1.2)])
            p1 = p0 + ln * np.array([math.cos(ang), math.sin(ang)])
            svg += pencil([p0, (p0 + p1) / 2 + rng.normal(0, 0.8, 2), p1], w=1.1 * k + 0.4,
                          a=rng.uniform(0.35, 0.6), wob=0.1, taper=(1, 5), again=0)
    return svg


def dust():
    svg = []
    jx, jy = JUNCTION
    for _ in range(26):  # pencil specks kicked up around the fork
        r, th = rng.uniform(30, 150), rng.uniform(0, 2 * math.pi)
        x, y = jx + r * math.cos(th) * 1.4, jy + r * math.sin(th) * 0.45
        svg.append(speck(x, y, rng.uniform(0.7, 1.7), DUST if rng.random() < 0.6 else RIM, rng.uniform(0.25, 0.55)))
    return svg


# ----------------------------------------------------------------- signpost
def post_x(y):
    (bx, by), (tx, ty) = POST_BASE, POST_TOP
    return bx + (y - by) / (ty - by) * (tx - bx)


def post():
    b, t = np.array(POST_BASE), np.array(POST_TOP)
    ax = unit(t - b)
    nx = np.array([-ax[1], ax[0]]) * POST_HALF
    pole = np.array([b - nx, t - nx, t + nx, b + nx])
    cap = np.array([t - nx * 1.45, t - nx * 1.45 + ax * CAP, t + nx * 1.45 + ax * CAP, t + nx * 1.45])
    shadow = ellipse(b[0] - 4, b[1] + 3, 26, 5)
    svg = [fill(shadow, WASH, 0.7), fill(pole, BG), fill(pole, WASH, 0.55), fill(cap, BG), fill(cap, WASH, 0.7)]
    lines = []
    for side in (-1, 1):
        lines += pencil([b + side * nx, t + side * nx], w=2.3, a=0.85, wob=0.5, taper=(6, 3), again=0.45)
    for f in (-0.35, 0.3):  # wood grain
        for piece in broken([b + f * nx + ax * 20, t + f * nx - ax * 8], seg=(40, 110), gap=(6, 18)):
            lines += pencil(piece, w=0.8, a=0.3, wob=0.4, taper=(6, 6), again=0)
    lines += ring(cap, w=1.9, a=0.85, wob=0.15, taper=(2, 2), again=0.3)
    return svg + lines


def glyph(kind, c, gx, gy):
    """Pictogram painted on a board in place of a place name. Glyph units (GLYPH_SCALE px):
    x along the board's reading direction gx, y up along gy, about 34 x 22."""
    def P(pts):
        pts = np.asarray(pts, float) * GLYPH_SCALE
        return c + pts[:, :1] * gx + pts[:, 1:] * gy

    def dot(x, y, r, a):
        (px, py), = P([(x, y)])
        return f'<circle cx="{f1(px)}" cy="{f1(py)}" r="{r}" fill="{INK}" fill-opacity="{a}"/>'

    ink, marks = [], []
    if kind == "regression":  # a scatter on two axes and the line fitted through it
        marks += [dot(x, y, 1.7, 0.75) for x, y in ((-10, -4), (-7, -9), (-3.5, -1), (0, -4.5), (3, 4), (6.5, 0.5),
                                                     (10, 8.5), (13, 3.5))]
        ink += pencil(P([(-15.5, 11), (-15.5, -11), (16.5, -11)]), w=1.1, a=0.55, wob=0.05, taper=(1.5, 1.5),
                      again=0)
        ink += pencil(P([(-12.5, -9), (15, 9)]), w=1.3, a=0.85, wob=0.05, taper=(2, 2), again=0)
    elif kind == "experiment":  # a flask, half full
        body = [(-2.8, 10), (-2.8, 3), (-10.5, -8), (-9.5, -10), (9.5, -10), (10.5, -8), (2.8, 3), (2.8, 10)]
        marks.append(fill(P([(-6.8, -2.6), (6.8, -2.6), (10.5, -8), (9.5, -10), (-9.5, -10), (-10.5, -8)]),
                          TRAIL_INK, 0.85))
        ink += pencil(P(body), w=1.3, a=0.8, wob=0.08, taper=(2, 2), again=0)
        ink += pencil(P([(-5.2, 10.2), (5.2, 10.2)]), w=1.3, a=0.8, wob=0.05, taper=(1.5, 1.5), again=0)
        marks += [dot(-1.5, 1.0, 1.1, 0.55), dot(1.2, 5.0, 0.9, 0.5)]
    else:  # attribution: touchpoints chained to the conversion
        r = 3.7 * GLYPH_SCALE
        for i, x in enumerate((-14.0, 0.0, 14.0)):
            (px, py), = P([(x, 0.0)])
            if i == 2:
                marks.append(f'<circle cx="{f1(px)}" cy="{f1(py)}" r="{r:.1f}" fill="{RIM}" fill-opacity="0.5"/>')
            ink += ring(ellipse(px, py, r, r, n=28), w=1.2, a=0.8, wob=0.05, taper=(1, 1), again=0)
        for x0, x1 in ((-9.6, -4.6), (4.4, 9.4)):
            ink += pencil(P([(x0, 0.0), (x1, 0.0)]), w=1.1, a=0.75, wob=0.03, taper=(1, 1), again=0)
            ink += pencil(chevron(P([(x1, 0.0)])[0], -gx, size=3.2), w=1.0, a=0.75, wob=0.0, taper=(1, 1),
                          again=0)
    return ink, marks


def board(mount_y, ang, reach, h, tail, kind):
    m = np.array([post_x(mount_y), mount_y])
    a = math.radians(ang)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    tip = 0.55 * h
    loc = np.array([(-tail, -h / 2), (reach - tip, -h / 2), (reach, 0.0), (reach - tip, h / 2), (-tail, h / 2)])
    poly = m + loc[:, :1] * u + loc[:, 1:] * v
    svg = [fill(poly, BG), fill(poly, WASH, 0.42), fill(poly, "url(#boardrim)")]
    # pencil shading along the lower edge, whichever way the board points
    cut = 1 - 0.26 / 0.5  # where the band's top edge meets the arrow's slanted side
    low = np.array([(-tail, 0.26 * h), (reach - cut * tip, 0.26 * h), (reach - tip, h / 2), (-tail, h / 2)])
    low[:, 1] *= np.sign(v[1])
    svg += hatch(f"board{int(mount_y)}", [m + low[:, :1] * u + low[:, 1:] * v], ang + 58, 3.4, 0.2, w=0.8)
    gx = u if u[0] >= 0 else -u  # the pictogram reads left to right whichever way the board points
    ink, marks = glyph(kind, m + u * (0.58 * (reach - tip) + 4), gx, np.array([gx[1], -gx[0]]))
    svg += marks
    lines = ink
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        lines += pencil([p, q], w=2.4, a=0.88, wob=0.35, taper=(4, 4), again=0.45, over=2.2)
    lines += ring(inset(poly, 5.5), w=1.0, a=0.38, wob=0.3, taper=(3, 3), again=0)
    nails = [speck(*(m + v * k * h * 0.24), 1.7, RIM, 0.75) for k in (-1, 1)]
    return svg, lines, nails


def signpost():
    svg = post()
    for spec in BOARDS:
        fills, lines, nails = board(*spec)
        svg += fills + [f'<g fill="{INK}">', *lines, "</g>", *nails]
    return svg


# ----------------------------------------------------------------- traveller
def traveller():
    ox, oy, sc = TRAVELLER

    def X(pts):
        return np.array([ox, oy]) + sc * np.asarray(pts, float)

    def limb(skel, widths):
        """Tube along a skeleton; returns the filled outline and the drawn line, which runs
        down one side, round the far end (hand or ankle) and back up, open at the body."""
        c = resample(spline(X(skel), n=14), 1.5)
        knots = arclen(np.asarray(X(skel)))
        half = sc * np.interp(arclen(c) / arclen(c)[-1], knots / knots[-1], widths) / 2
        nrm = normals(c)
        a, b = c + nrm * half[:, None], c - nrm * half[:, None]
        th = np.linspace(0, math.pi, 12)[1:-1]
        cap = c[-1] + half[-1] * (np.outer(np.cos(th), nrm[-1]) + np.outer(np.sin(th), unit(c[-1] - c[-2])))
        line = np.vstack([a, cap, b[::-1]])
        return line, [line]

    svg = []

    def part(poly, sides=None, close=True, w=2.2, a=0.85, wash=None):
        svg.append(fill(poly, BG))
        if wash:
            svg.append(fill(poly, *wash))
        group = []
        if close:
            group += ring(poly, w=w, a=a, wob=0.35, taper=(5, 5), again=0.4)
        for side in sides or ():
            group += pencil(side, w=w, a=a, wob=0.35, taper=(6, 8), again=0.4)
        svg.extend([f'<g fill="{INK}">', *group, "</g>"])

    cx, cy, rx, ry = SHADOW
    svg.append(fill(ellipse(*X([(cx, cy)])[0], rx * sc, ry * sc), WASH, 0.7))
    legs = []
    for skel, wd in LEGS:
        poly, sides = limb(skel, wd)
        legs.append(poly)
        part(poly, sides, close=False)
    svg += hatch("trousers", legs, 62, 4.2, 0.32, w=0.9)
    for sx, sy, srx, sry in SHOES:
        shoe = ellipse(*X([(sx, sy)])[0], srx * sc, sry * sc, n=60)
        part(shoe, wash=(INK, 0.22))
    shirt = (TRAIL_INK, 0.45)
    part(spline(X(TORSO), closed=True), wash=shirt)
    poly, sides = limb(*ARM_DOWN)
    part(poly, sides, close=False, wash=shirt)
    hand = spline(X(HAND_DOWN), n=8)
    svg.append(fill(hand, BG))
    svg.extend([f'<g fill="{INK}">', *pencil(hand, w=1.9, a=0.85, wob=0.2, taper=(3, 3), again=0.3), "</g>"])
    svg.append(fill(X([NECK[0][0], NECK[1][0], NECK[1][1], NECK[0][1]]), BG))
    svg.extend([f'<g fill="{INK}">', *[s for n in NECK for s in pencil(X(n), w=1.8, a=0.8, wob=0.2,
                                                                         taper=(3, 3), again=0)], "</g>"])
    # head, seen from behind: hair from a crown whorl, a hairline above the nape, two ears
    hcx, hcy, hrx2, hry2, tilt = HEAD
    head = ellipse(*X([(hcx, hcy)])[0], hrx2 * sc, hry2 * sc, tilt, n=90)
    ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    centre = X([(hcx, hcy)])[0]

    def on_head(loc):
        loc = np.asarray(loc, float) * sc
        return centre + np.c_[loc[:, 0] * ct - loc[:, 1] * st, loc[:, 0] * st + loc[:, 1] * ct]

    for ex, ey, side in EARS:
        e = X([(ex, ey)])[0]
        ear = spline([e + sc * np.array([0, -5.5]), e + sc * np.array([4.2 * side, -2]),
                      e + sc * np.array([3.5 * side, 3.5]), e + sc * np.array([0, 5.5])], n=8)
        svg.append(fill(np.vstack([ear, e]), BG))
        svg.extend([f'<g fill="{INK}">', *pencil(ear, w=1.6, a=0.8, wob=0.1, taper=(2, 2), again=0), "</g>"])
    part(head, w=2.2)
    # hair combed down from the crown along the skull, stopping at uneven lengths above the nape
    al = np.radians(np.linspace(-108, 108, 40))
    hairline = np.c_[np.linspace(1, -1, 9) * 0.95 * hrx2, (0.3 + 0.16 * (1 - np.linspace(1, -1, 9) ** 2)) * hry2]
    mass = on_head(np.vstack([np.c_[hrx2 * np.sin(al), -hry2 * np.cos(al)], hairline]))
    hair = [fill(mass, INK, 0.13)]
    for phi0 in np.sort(rng.uniform(-88, 88, 21)):
        t = np.linspace(0, 1, 16)
        th = np.radians(rng.uniform(0, 22) + t * (rng.uniform(78, 120) - 10))
        phi = np.radians(phi0 + t * rng.normal(0, 14))  # strands drift sideways a little
        strand = on_head(np.c_[0.97 * hrx2 * np.sin(th) * np.sin(phi), -0.97 * hry2 * np.cos(th)])
        hair += pencil(strand, w=rng.uniform(0.9, 1.4), a=rng.uniform(0.35, 0.72), wob=0.25, taper=(3, 7),
                       again=0)
    svg += [f'<clipPath id="skull"><path d="{path_d(head, True)}"/></clipPath>',
            f'<g clip-path="url(#skull)" fill="{INK}">', *hair, "</g>"]
    flyaway = []
    for ang, ln in ((-112, 6.0), (-80, 7.5), (-58, 5.5)):  # tufts he has been scratching up
        a0 = math.radians(ang)
        root = np.array([hrx2 * math.cos(a0) * 0.9, hry2 * math.sin(a0) * 0.9])
        tipp = root + ln * np.array([math.cos(a0 + rng.normal(0, 0.3)), math.sin(a0 + rng.normal(0, 0.3))])
        flyaway += pencil(on_head([root, (root + tipp) / 2 + rng.normal(0, 0.8, 2), tipp]), w=1.2, a=0.7,
                          wob=0.05, taper=(1, 4), again=0)
    svg.extend([f'<g fill="{INK}">', *flyaway, "</g>"])
    # backpack
    part(spline(X(PACK), closed=True), w=2.4, wash=(WASH, 0.95))
    svg.append(fill(spline(X(PACK), closed=True), "url(#packrim)"))
    detail = []
    detail += pencil(spline(X(PACK_FLAP), n=10), w=1.7, a=0.7, wob=0.2, taper=(4, 4), again=0.3)
    detail += ring(spline(X(PACK_POCKET), closed=True, n=8), w=1.5, a=0.62, wob=0.2, taper=(3, 3), again=0)
    detail += pencil(spline(X(PACK_HANDLE), n=8), w=1.6, a=0.75, wob=0.1, taper=(3, 3), again=0)
    svg.extend([f'<g fill="{INK}">', *detail, "</g>"])
    # the arm that goes up to scratch his head, fingers raking the hair
    poly, sides = limb(*ARM_UP)
    part(poly, sides, close=False, wash=shirt)
    hand = spline(X(HAND), n=8)
    svg.append(fill(hand, BG))
    knuckles = [s for gap in FINGER_GAPS for s in pencil(X(gap), w=1.2, a=0.6, wob=0.05, taper=(2, 3), again=0)]
    svg.extend([f'<g fill="{INK}">', *pencil(hand, w=1.9, a=0.85, wob=0.2, taper=(3, 3), again=0.3), *knuckles,
                "</g>"])
    return svg


# ----------------------------------------------------------------- assemble
def build():
    scx, scy, sr = SUN
    vx, vy, vr = VIGNETTE
    defs = f"""<defs>
  <radialGradient id="groundfade" cx="{vx}" cy="{vy}" r="{vr}" gradientUnits="userSpaceOnUse">
    <stop offset="0.6" stop-color="{MASK}" stop-opacity="1"/>
    <stop offset="1" stop-color="{MASK}" stop-opacity="0"/>
  </radialGradient>
  <mask id="vignette" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">
    <rect width="{W}" height="{H}" fill="url(#groundfade)"/>
  </mask>
  <radialGradient id="sunrim" cx="{scx}" cy="{scy}" r="{sr}" gradientUnits="userSpaceOnUse">
    <stop offset="0.6" stop-color="{RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{RIM}" stop-opacity="0.16"/>
  </radialGradient>
  <radialGradient id="packrim" cx="0.45" cy="0.4" r="0.62">
    <stop offset="0.5" stop-color="{RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{RIM}" stop-opacity="0.22"/>
  </radialGradient>
  <radialGradient id="boardrim" cx="0.5" cy="0.5" r="0.7">
    <stop offset="0.55" stop-color="{RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{RIM}" stop-opacity="0.14"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Traveller with a backpack at a fork, scratching his head under a signpost whose three arrows "
        "point three ways, while an unsigned dashed trail climbs to a small colosseum</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="sun">', *sun(), "</g>",
        f'<g id="colosseum" fill="{INK}">', *colosseum(), "</g>",
        f'<g id="hills" fill="{INK}">', *hills(), "</g>",
        '<g id="ground" mask="url(#vignette)">',
        '<g id="roads">', *roads(), "</g>",
        '<g id="trail">', *trail(), "</g>",
        f'<g id="tufts" fill="{INK}">', *tufts(), "</g>",
        '<g id="dust">', *dust(), "</g>",
        "</g>",
        f'<g id="signpost" fill="{INK}">', *signpost(), "</g>",
        '<g id="traveller">', *traveller(), "</g>",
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
