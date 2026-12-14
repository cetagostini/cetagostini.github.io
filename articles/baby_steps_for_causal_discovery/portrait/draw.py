#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: baby steps for causal discovery.

A toddler in loose pencil sits beside a chunky calculator cut-out and reaches toward the
small causal graph rising out of its screen: one node found (the warm accent), a few
arrows, and a dashed ghost node and edges not discovered yet. Writes portrait.svg next to
this file (plain SVG shapes: paths, circles, ellipses, a rect and one radial gradient; no
embedded raster, no filters, no text) and exports it with rsvg-convert to the article's image,
images/baby_steps_for_causal_discovery.jpg (800 x 800). The composition is authored in
shape_data.py; nothing is traced.

Needs numpy, scipy, matplotlib (with contourpy) and Pillow (the cross_city_media_spillovers
conda env has them) plus rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/baby_steps_for_causal_discovery/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import contourpy
import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d

from shape_data import (ARROWS, CALC_ANGLE, CALC_CENTER, CALC_SIZE, EAR, EYE, FACE_WEIGHT, FILLED, FLOOR, GHOST_EDGES,
                        GHOST_NODE, KEY_GAP, KEYS, NODES, OUTLINE, SCREEN, SEED, SPLIT, STREAM, TALL_KEY, TENTATIVE,
                        TODDLER, TUFT)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "baby_steps_for_causal_discovery.jpg"  # the article's image:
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
PENCIL = TOKENS["green"]  # toddler, floor and particles (opacity varies per stroke)
NODE_INK = TOKENS["green"]  # graph circles and arrows
NODE_FILL = TOKENS["brown"]  # the found node: the one warm accent
NODE_RIM = TOKENS["brown-strong"]  # faint watercolour edge on that wash
WARM = TOKENS["brown-strong"]  # tan dust among the particles
GHOST = TOKENS["ink-muted"]  # dashed node and edge not discovered yet
GHOST_OPACITY = 0.45
TENTATIVE_INK = TOKENS["green-soft"]  # hypothesised arrow
CUTOUT = TOKENS["green-soft"]  # calculator body
CUTOUT_EDGE = TOKENS["surface"]  # paper-cut halo around it

STEP = 2.5
N_STROKES = 74  # wandering pencil lines inside the toddler
N_LOOPS = 4  # scribbled loops that give the head its volume
FIELD_GAIN = (0.02, 0.1)  # per-stroke pull toward the contour-following flow
WALL = 9  # px from the outline where lines start curving back
CELL = 16  # coverage lattice, px
GROUP_WEIGHT = {"head": 1.0, "body": 0.7, "leg": 0.6, "arm": 0.6}

rng: np.random.Generator  # one per component, set by drawn() before that component draws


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
    half = (w0 * tap * press + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


def resample(pts, step, closed=False):
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, seg[-1], step) if closed else np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def catmull(pts, n=14, closed=False):
    """Catmull-Rom spline through the control points, open or closed."""
    p = np.asarray(pts, float)
    p = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3)
           for p0, p1, p2, p3 in zip(p, p[1:], p[2:], p[3:])]
    return np.vstack(out if closed else [*out, p[-2]])


def bezier(p0, c, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * c + t**2 * p2


def wobble(n, amp, waves=(2, 6)):
    s = np.linspace(0, 1, n)
    return amp * np.sin(2 * np.pi * (s * rng.uniform(*waves) + rng.uniform()))


def drift(n, amp, wavelength, step=2.0):
    """Sideways drift of a pencil pass over points step px apart: one sine per wavelength
    px, so short passes stay smooth instead of rippling."""
    return amp * np.sin(2 * np.pi * (np.arange(n) * step / wavelength + rng.uniform()))


def pencil_style():
    """Dark, mid or light pencil weight: (width, opacity)."""
    r = rng.random()
    if r < 0.45:
        return rng.uniform(1.5, 2.0), rng.uniform(0.58, 0.8)
    if r < 0.82:
        return rng.uniform(1.1, 1.5), rng.uniform(0.36, 0.52)
    return rng.uniform(0.8, 1.1), rng.uniform(0.2, 0.32)


# ----------------------------------------------------------------- toddler silhouette
def sd_circle(x, y, cx, cy, r):
    return np.hypot(x - cx, y - cy) - r


def sd_ellipse(x, y, cx, cy, rx, ry, ang):
    a = math.radians(ang)
    u = (x - cx) * math.cos(a) + (y - cy) * math.sin(a)
    v = (y - cy) * math.cos(a) - (x - cx) * math.sin(a)
    k0 = np.hypot(u / rx, v / ry)
    k1 = np.hypot(u / rx**2, v / ry**2)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def sd_cone(x, y, x0, y0, r0, x1, y1, r1):
    bx, by = x1 - x0, y1 - y0
    h = np.clip(((x - x0) * bx + (y - y0) * by) / (bx * bx + by * by), 0, 1)
    return np.hypot(x - x0 - h * bx, y - y0 - h * by) - (r0 + (r1 - r0) * h)


def sd_poly(x, y, poly, margin=40.0):
    """Exact distance to a closed polygon, computed within margin px of its bounding box
    (farther out only 'at least margin away' matters for the blends)."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    out = np.full(x.shape, margin)
    lo, hi = poly.min(0) - margin, poly.max(0) + margin
    sel = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
    px, py = x[sel], y[sel]
    d2 = np.full(px.shape, np.inf)
    for (ax, ay), (bx, by) in zip(poly, np.roll(poly, -1, axis=0)):
        ex, ey = bx - ax, by - ay
        h = np.clip(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey), 0, 1)
        d2 = np.minimum(d2, (px - ax - h * ex) ** 2 + (py - ay - h * ey) ** 2)
    inside = MPath(poly).contains_points(np.c_[px, py])
    out[sel] = np.where(inside, -1.0, 1.0) * np.sqrt(d2)
    return out


def make_sd(kind, geo):
    if kind == "spline":
        poly = catmull(geo, 8, closed=True)
        return lambda x, y: sd_poly(x, y, poly)
    f = {"circle": sd_circle, "ellipse": sd_ellipse, "cone": sd_cone}[kind]
    return lambda x, y: f(x, y, *geo)


SHAPES = [(group, make_sd(kind, geo), k) for group, kind, geo, k in TODDLER]
GROUPS = list(dict.fromkeys(g for g, *_ in TODDLER))


def smin(a, b, k):
    """Polynomial smooth union: parts melt into each other over k px."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def toddler_sdf(x, y):
    """Signed distance (negative inside) of the whole figure, plus one field per group."""
    whole, per_group = None, {}
    for group, sd, k in SHAPES:
        d = sd(x, y)
        whole = d if whole is None else smin(whole, d, k)
        per_group[group] = d if group not in per_group else smin(per_group[group], d, k)
    return whole, per_group


YY, XX = np.mgrid[0:H, 0:W] + 0.5  # pixel centres
SDF, SDF_GROUP = toddler_sdf(XX, YY)
MASK = SDF < 0
LABEL = np.argmin(np.stack([SDF_GROUP[g] for g in GROUPS]), axis=0)  # nearest part per pixel
_ex, _ey, _erx, _ery, _ea = EAR
EAR_CLEAR = sd_ellipse(XX, YY, _ex, _ey, _erx + 5, _ery + 5, _ea) < 0  # strokes steer round the ear
DIST = ndi.distance_transform_edt(MASK & ~EAR_CLEAR)
GY, GX = np.gradient(ndi.gaussian_filter(DIST, 4))
_th = np.arctan2(GX, -GY)  # tangent of the distance contours: strokes follow the form
_coh = np.clip(np.hypot(GX, GY) * 1.3, 0, 1)
FC, FS = _coh * np.cos(2 * _th), _coh * np.sin(2 * _th)  # doubled-angle line field
_weight = MASK * np.array([GROUP_WEIGHT[g] for g in GROUPS])[LABEL]
_weight[(LABEL == GROUPS.index("head")) & (XX > SPLIT["head"])] *= FACE_WEIGHT
_cells = np.add.reduceat(np.add.reduceat(_weight, np.arange(0, H, CELL), 0), np.arange(0, W, CELL), 1)
WANT = _cells / CELL**2  # how much pencil each lattice cell should carry


def samp(F, x, y):
    h, w = F.shape
    x = min(max(x - 0.5, 0.0), w - 1.001)
    y = min(max(y - 0.5, 0.0), h - 1.001)
    i, j = int(y), int(x)
    fy, fx = y - i, x - j
    return (F[i, j] * (1 - fx) * (1 - fy) + F[i, j + 1] * fx * (1 - fy)
            + F[i + 1, j] * (1 - fx) * fy + F[i + 1, j + 1] * fx * fy)


def inward(x, y):
    g = np.array([samp(GX, x, y), samp(GY, x, y)])
    n = np.linalg.norm(g)
    return g / n if n > 1e-9 else np.zeros(2)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def trace(p, ang, length, k_sd, k_len, k_bias, bounce, gain):
    """Pencil line: smoothly wandering curvature, steered along the form, curving back
    before it reaches the outline (bounce=1 glides along it, 2 turns back)."""
    pts = [p]
    rho = math.exp(-STEP / k_len)
    kap = rng.normal(0, k_sd)
    for _ in range(int(length / STEP)):
        x, y = pts[-1]
        dist = samp(DIST, x, y)
        n_in = inward(x, y)
        kap = rho * kap + math.sqrt(1 - rho * rho) * rng.normal(0, k_sd)
        ang += (kap + k_bias) * STEP
        c2, s2 = samp(FC, x, y), samp(FS, x, y)
        phi = 0.5 * math.atan2(s2, c2)
        if math.cos(phi - ang) < 0:
            phi += math.pi
        ang += wrap(phi - ang) * gain * math.hypot(c2, s2)
        d = np.array([math.cos(ang), math.sin(ang)])
        out = d @ n_in
        if dist < WALL and out < 0:
            back = d - bounce * out * n_in
            ang += wrap(math.atan2(back[1], back[0]) - ang) * 0.45 * (1 - dist / WALL) ** 1.5
            d = np.array([math.cos(ang), math.sin(ang)])
        q = pts[-1] + d * STEP
        if samp(DIST, *q) < 1.0:  # last resort: slide, never leave the silhouette
            out = d @ n_in
            if out < 0:
                d = unit(d - out * n_in)
                ang = math.atan2(d[1], d[0])
                q = pts[-1] + d * STEP
        if samp(DIST, *q) < 0.5:
            break
        pts.append(q)
    return np.array(pts)


def loop(inside, group):
    """Hand-scribbled loop: an ellipse drawn 0.9-1.5 times round with drifting radius."""
    for _ in range(80):
        y0, x0 = inside[rng.integers(len(inside))]
        c = np.array([x0 + 0.5, y0 + 0.5])
        if GROUPS[LABEL[y0, x0]] != group or c[0] > SPLIT[group] - 10 or samp(DIST, *c) < 30:
            continue  # loops stay in the skull, off the face
        ra = rng.uniform(24, 56)
        rb = ra * rng.uniform(0.55, 0.95)
        rot = rng.uniform(0, math.pi)
        turns = rng.uniform(0.9, 1.5)
        th = np.linspace(0, 2 * math.pi * turns, int(2 * math.pi * turns * ra / STEP)) + rng.uniform(0, 6.3)
        grow = 1 + rng.uniform(-0.25, 0.25) * np.linspace(0, 1, len(th))
        wob = 1 + 0.09 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.05 * np.sin(5 * th + rng.uniform(0, 6.3))
        ex, ey = ra * np.cos(th) * grow * wob, rb * np.sin(th) * grow * wob
        pts = c + np.c_[ex * math.cos(rot) - ey * math.sin(rot), ex * math.sin(rot) + ey * math.cos(rot)]
        if min(samp(DIST, x, y) for x, y in pts[::3]) >= 3:
            return pts
    return None


def body_strokes():
    strokes = []
    cov = np.zeros_like(WANT)
    last = np.array(WANT.shape) - 1
    inside = np.argwhere(DIST > 6)
    for _ in range(N_STROKES):
        cand = inside[rng.integers(len(inside), size=12)]
        cell = cand // CELL
        y0, x0 = cand[np.argmin(cov[cell[:, 0], cell[:, 1]] / (WANT[cell[:, 0], cell[:, 1]] + 0.15))]
        p = np.array([x0 + 0.5, y0 + 0.5])
        pts = trace(p, rng.uniform(0, 2 * math.pi), rng.uniform(160, 480),
                    k_sd=rng.uniform(1 / 120, 1 / 45), k_len=rng.uniform(50, 160), k_bias=rng.normal(0, 1 / 260),
                    gain=rng.uniform(*FIELD_GAIN), bounce=rng.uniform(1.2, 2.0))
        if len(pts) < 12 or np.ptp(pts, axis=0).max() < 30:
            continue  # too short, or crumpled in a crevice
        for x, y in pts[::3]:
            cov[min(max(int(y // CELL), 0), last[0]), min(max(int(x // CELL), 0), last[1])] += 0.5
        pts = np.c_[gaussian_filter1d(pts[:, 0], 2.5), gaussian_filter1d(pts[:, 1], 2.5)]
        strokes.append((*pencil_style()[::-1], pts))
    for _ in range(N_LOOPS):
        pts = loop(inside, "head")
        if pts is not None:
            strokes.append((*pencil_style()[::-1], pts))
    return [f'<path d="{ribbon(pts, w)}" fill-opacity="{a:.2f}"/>'
            for a, w, pts in sorted(strokes, key=lambda s: s[0])]  # light strokes first, dark on top


def contour_runs(field, keep=None, min_len=6):
    """Zero contour of a signed-distance field, resampled every 2 px, cut into runs of
    the same toddler group and side (front past SPLIT, or back); with keep, only where
    keep(points) holds. Runs shorter than min_len points are dropped.
    Returns [(group, front, points, inward normals)]."""
    gen = contourpy.contour_generator(x=np.arange(W) + 0.5, y=np.arange(H) + 0.5, z=field)
    runs = []
    for line in gen.lines(0.0):
        closed = np.allclose(line[0], line[-1])
        pts = resample(line[:-1] if closed else line, 2.0, closed=closed)
        if len(pts) < 8:
            continue
        nrm = normals(pts)
        probe = pts + 2.5 * nrm
        if np.mean([samp(field, x, y) for x, y in probe[::5]]) > 0:
            nrm = -nrm  # normals point into the figure
        _, parts = toddler_sdf(pts[:, 0], pts[:, 1])
        lab = np.argmin(np.stack([parts[g] for g in GROUPS]), axis=0)
        split = np.array([SPLIT.get(g, -np.inf) for g in GROUPS])[lab]
        key = lab * 2 + (pts[:, 0] > split)
        if keep is not None:
            key = np.where(keep(pts), key, -1)
        cut = np.flatnonzero(key != np.roll(key, 1))
        if closed and len(cut):
            shift = cut[0]
            pts, nrm, key = (np.roll(a, -shift, axis=0) for a in (pts, nrm, key))
            cut = np.flatnonzero(key != np.roll(key, 1))
        bounds = list(cut) + [len(pts)] if len(cut) else [0, len(pts)]
        if bounds[0] != 0:
            bounds = [0] + bounds
        for i0, i1 in zip(bounds, bounds[1:]):
            if key[i0] >= 0 and i1 - i0 >= min_len:
                runs.append((GROUPS[key[i0] // 2], bool(key[i0] % 2), pts[i0:i1], nrm[i0:i1]))
    return runs


def outline_strokes():
    """Layered pencil passes along the silhouette, firm on the front and looser on the
    back, open where two parts meet, plus a lighter pair where the arm, chin and leg
    cross in front of the body."""
    svg = []
    for group, front, pts, nrm in contour_runs(SDF, min_len=12):
        n = len(pts)
        if front:
            n_pass, depth = OUTLINE[group]
            short = min(1.0, n / 40)  # a short run (under 80 px) gets fewer, shallower passes
            n_pass, depth = max(1, round(n_pass * short)), depth * short
            for j in range(n_pass):
                f = j / max(n_pass - 1, 1)
                off, amp = depth * f**1.3, 0.7 + 2.4 * f
                w, a = 2.1 - 1.2 * f, 0.88 - 0.66 * f
                path = pts + nrm * (off + drift(n, amp, rng.uniform(55, 130)))[:, None]
                trim = (1, 3) if j == 0 else (0.04 * n, 0.3 * n)  # the edge pass runs nearly end to end
                i0, i1 = int(rng.uniform(*trim)), n - int(rng.uniform(*trim))
                if i1 - i0 > 8:
                    svg.append(f'<path d="{ribbon(path[i0:i1], w, taper=(0.06, 0.12))}" fill-opacity="{a:.2f}"/>')
        else:
            for j, (w, a) in enumerate(((1.5, 0.62), (1.1, 0.4), (1.0, 0.28))):
                off = 0.0 if j == 0 else rng.uniform(2, 10)
                amp = rng.uniform(0.5, 1.0) if j == 0 else rng.uniform(2, 4.5)
                path = pts + nrm * (off + drift(n, amp, rng.uniform(80, 200)))[:, None]
                keep = 0.92 if j == 0 else rng.uniform(0.35, 0.75)
                i0 = int(rng.uniform(0, 1 - keep) * n)
                i1 = i0 + int(keep * n)
                if i1 - i0 > 8:
                    svg.append(f'<path d="{ribbon(path[i0:i1], w, taper=(0.1, 0.15))}" fill-opacity="{a:.2f}"/>')
    for group in ("head", "arm", "leg"):
        rest = np.min(np.stack([SDF_GROUP[g] for g in GROUPS if g != group]), axis=0)
        def inside_rest(pts, rest=rest):
            return np.array([samp(rest, x, y) < -3 for x, y in pts])
        for _, _, pts, nrm in contour_runs(SDF_GROUP[group], inside_rest, min_len=16):
            n = len(pts)
            for w, a, off in ((1.5, 0.6, 0.0), (1.0, 0.32, 2.4)):
                i0, i1 = int(rng.uniform(0.05, 0.2) * n), n - int(rng.uniform(0.05, 0.25) * n)
                if i1 - i0 > 6:
                    path = pts + nrm * (off + drift(n, 0.6, rng.uniform(55, 130)))[:, None]
                    svg.append(f'<path d="{ribbon(path[i0:i1], w, taper=(0.15, 0.2))}" fill-opacity="{a:.2f}"/>')
    return svg


def details():
    """Hair curl, ear and eye: a few dark passes each."""
    ex, ey, erx, ery = EYE
    svg = [f'<ellipse cx="{ex}" cy="{ey}" rx="{erx}" ry="{ery}" fill-opacity="0.8" '
           f'transform="rotate(-20 {ex} {ey})"/>']
    curl = resample(catmull(TUFT), 1.5)
    for w, a, off in ((1.9, 0.8, 0.0), (1.3, 0.52, 1.6), (0.9, 0.3, -1.8)):
        path = curl + normals(curl) * (off + wobble(len(curl), 0.5))[:, None]
        svg.append(f'<path d="{ribbon(path, w, taper=(0.1, 0.3))}" fill-opacity="{a:.2f}"/>')
    cx, cy, rx, ry, ang = EAR
    a = math.radians(ang)
    for w, al, scale, t0, t1 in ((1.8, 0.78, 1.0, -40, -265), (1.2, 0.45, 1.06, -60, -240), (1.3, 0.55, 0.45, -100, -230)):
        th = np.radians(np.linspace(t0, t1, 50))
        u, v = rx * scale * np.cos(th), ry * scale * np.sin(th)
        pts = np.c_[cx + u * math.cos(a) - v * math.sin(a), cy + u * math.sin(a) + v * math.cos(a)]
        svg.append(f'<path d="{ribbon(pts, w, taper=(0.2, 0.25))}" fill-opacity="{al:.2f}"/>')
    return svg


def floor():
    line = resample(catmull(FLOOR), 2.0)
    svg = []
    for w, a, off, i0, i1 in ((1.5, 0.42, 0.0, 0.0, 1.0), (1.0, 0.24, 2.2, 0.08, 0.7), (0.9, 0.2, -1.6, 0.45, 0.96)):
        n = len(line)
        path = line + normals(line) * (off + wobble(n, 0.8, (3, 7)))[:, None]
        svg.append(f'<path d="{ribbon(path[int(i0 * n):int(i1 * n)], w, taper=(0.2, 0.25))}" '
                   f'fill-opacity="{a:.2f}"/>')
    return svg


# ----------------------------------------------------------------- calculator cut-out
_ca = math.radians(CALC_ANGLE)
U_AX = np.array([math.cos(_ca), math.sin(_ca)])
V_AX = np.array([-math.sin(_ca), math.cos(_ca)])


def calc_xy(local):
    local = np.atleast_2d(np.asarray(local, float))
    return np.asarray(CALC_CENTER, float) + local[:, :1] * U_AX + local[:, 1:2] * V_AX


def rounded_box(u0, v0, u1, v1, r, jitter=0.0):
    """Rounded rectangle in the calculator frame, edges a touch uneven like cut paper."""
    pts = []
    for cx, cy, a0 in ((u1 - r, v0 + r, -90), (u1 - r, v1 - r, 0), (u0 + r, v1 - r, 90), (u0 + r, v0 + r, 180)):
        th = np.radians(np.linspace(a0, a0 + 90, 9))
        pts.append(np.c_[cx + r * np.cos(th), cy + r * np.sin(th)])
    pts = resample(np.vstack(pts), 3.0, closed=True)
    if jitter:
        pts = pts + normals(pts) * wobble(len(pts), jitter, (3, 7))[:, None]
    return calc_xy(pts)


def calculator():
    w, h, r = CALC_SIZE
    body = rounded_box(-w / 2, -h / 2, w / 2, h / 2, r, jitter=0.8)
    svg = [f'<path d="{path_d(body, close=True)}" fill="{CUTOUT}" stroke="{CUTOUT_EDGE}" stroke-opacity="0.85" '
           f'stroke-width="2" stroke-linejoin="round" paint-order="stroke"/>']
    u0, v0, u1, v1, rs = SCREEN
    svg.append(f'<path d="{path_d(rounded_box(u0, v0, u1, v1, rs, jitter=0.4), close=True)}" fill="{BG}"/>')
    ku, kv, cols, rows, kw, kh, kr = KEYS
    gu, gv = KEY_GAP
    for row in range(rows):
        for col in range(cols):
            if (col, row) == (TALL_KEY[0], TALL_KEY[1] + 1):
                continue
            tall = (col, row) == TALL_KEY
            a0 = ku + col * (kw + gu) + rng.normal(0, 0.5)
            b0 = kv + row * (kh + gv) + rng.normal(0, 0.5)
            b1 = b0 + kh + (kh + gv if tall else 0)
            key = rounded_box(a0, b0, a0 + kw, b1, kr, jitter=0.35)
            svg.append(f'<path d="{path_d(key, close=True)}" fill="{BG}"/>')
    ring = rounded_box(-w / 2, -h / 2, w / 2, h / 2, r)
    n = len(ring)
    for wd, a, off in ((1.3, 0.5, 3.2), (1.0, 0.3, 5.5)):  # a loose pencil pass round the cut-out
        path = ring - normals(ring) * (off + wobble(n, 1.0, (2, 4)))[:, None]
        i0 = int(rng.integers(n))
        path = np.roll(path, -i0, axis=0)[:int(n * rng.uniform(0.45, 0.7))]
        svg.append(f'<path d="{ribbon(path, wd, taper=(0.15, 0.2))}" fill="{PENCIL}" fill-opacity="{a}"/>')
    return svg


# ----------------------------------------------------------------- particles
def stream():
    """Specks and dashes lifting off the calculator's top edge and drifting toward the
    graph, thinning out and turning into small rings as they near the nodes."""
    _, h, _ = CALC_SIZE
    e0, e1 = STREAM["edge"]
    targets = STREAM["targets"]
    svg = []
    for _ in range(STREAM["n"]):
        src = calc_xy([(rng.uniform(e0, e1), -h / 2 - 7)])[0]
        tx, ty, tr = ALL_NODES[targets[rng.integers(len(targets))]]
        dst = np.array([tx, ty]) + unit(src - np.array([tx, ty])) * (tr + 16)
        ctrl = np.array([src[0], dst[1] + STREAM["lift"]])
        t = 0.88 * rng.random()  # spread along the drift, never quite at the node
        p = (1 - t) ** 2 * src + 2 * t * (1 - t) * ctrl + t**2 * dst
        tan = unit(2 * (1 - t) * (ctrl - src) + 2 * t * (dst - ctrl))
        x, y = p + np.array([-tan[1], tan[0]]) * rng.normal(0, 4 + 10 * t)
        if (any(math.hypot(x - nx, y - ny) < nr + 6 for nx, ny, nr in ALL_NODES.values())
                or np.hypot(*(EDGE_PTS - (x, y)).T).min() < 6):
            continue  # keep the graph itself clean
        kind = rng.random()
        warm = rng.random() < 0.22
        tok = WARM if warm else PENCIL
        if kind < 0.1 + 0.55 * t:  # small ring, more of them near the graph
            rx = rng.uniform(2.6, 4.6)
            a = rng.uniform(0.4, 0.75)
            svg.append(f'<ellipse cx="{f1(x)}" cy="{f1(y)}" rx="{rx:.1f}" ry="{rx * rng.uniform(0.6, 0.9):.1f}" '
                       f'fill="none" stroke="{PENCIL}" stroke-opacity="{a:.2f}" stroke-width="1.4" '
                       f'transform="rotate({rng.uniform(-40, 40):.0f} {f1(x)} {f1(y)})"/>')
        elif kind < 0.72:  # dash along the drift
            ang = math.atan2(tan[1], tan[0]) + rng.normal(0, 0.18)
            L, wd = rng.uniform(3, 12), rng.uniform(1.8, 3.2)
            dx, dy = L / 2 * math.cos(ang), L / 2 * math.sin(ang)
            a = rng.uniform(0.35, 0.8) * (0.65 if warm else 1) * (1 - 0.35 * t)
            svg.append(f'<path d="M{f1(x - dx)} {f1(y - dy)}L{f1(x + dx)} {f1(y + dy)}" stroke="{tok}" '
                       f'stroke-opacity="{a:.2f}" stroke-width="{wd:.1f}" stroke-linecap="round"/>')
        else:  # speck
            a = rng.uniform(0.25, 0.6) * (1 - 0.35 * t)
            svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{rng.uniform(0.8, 2.0):.1f}" fill="{tok}" '
                       f'fill-opacity="{a:.2f}"/>')
    return svg


# ----------------------------------------------------------------- graph
def chevron(tip, back_dir, size=10.5, spread=math.radians(37)):
    u = unit(np.asarray(back_dir, float))
    arms = []
    for sgn in (-1, 1):
        c, s = math.cos(sgn * spread), math.sin(sgn * spread)
        arms.append(tip + size * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c]))
    return f"M{f1(arms[0][0])} {f1(arms[0][1])}L{f1(tip[0])} {f1(tip[1])}L{f1(arms[1][0])} {f1(arms[1][1])}"


def hand_circle(cx, cy, r):
    """Marker circle: slightly uneven radius, start/end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.18, 120) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.012 * np.sin(2 * th + rng.uniform(0, 6)) + 0.006 * np.sin(3 * th))
    return path_d(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)])


ALL_NODES = {**NODES, "y": FILLED, "g": GHOST_NODE}


def edge(a, b, bend, gap=8.0):
    """Quadratic curve between two nodes, stopping short of both circles."""
    (ax, ay, ar), (bx, by, br) = ALL_NODES[a], ALL_NODES[b]
    pa, pb = np.array([ax, ay], float), np.array([bx, by], float)
    mid = (pa + pb) / 2
    ctrl = mid + bend * unit(np.array([-(pb - pa)[1], (pb - pa)[0]]))
    p0 = pa + (ar + gap) * unit(ctrl - pa)
    p2 = pb + (br + gap) * unit(ctrl - pb)
    return p0, ctrl, p2


EDGE_PTS = np.vstack([bezier(*edge(*e), n=40) for e in ARROWS + GHOST_EDGES + TENTATIVE])


def graph():
    svg = [f'<g fill="none" stroke="{NODE_INK}" stroke-width="2.9" stroke-linecap="round" stroke-linejoin="round">']
    for cx, cy, r in NODES.values():
        svg.append(f'<path d="{hand_circle(cx, cy, r)}"/>')
    for a, b, bend in ARROWS:
        p0, c, p2 = edge(a, b, bend)
        svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" stroke-width="2.3"/>')
        svg.append(f'<path d="{chevron(p2, c - p2)}" stroke-width="2.3"/>')
    svg.append("</g>")
    fx, fy, fr = FILLED
    svg.append(f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="{NODE_FILL}"/>')
    svg.append(f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="url(#wash)"/>')
    gx, gy, gr = GHOST_NODE
    svg.append(f'<circle cx="{gx}" cy="{gy}" r="{gr}" fill="none" stroke="{GHOST}" stroke-opacity="{GHOST_OPACITY}" '
               f'stroke-width="2.1" stroke-dasharray="6.2 4.8" stroke-linecap="round"/>')
    for a, b, bend in GHOST_EDGES:
        p0, c, p2 = edge(a, b, bend)
        svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" fill="none" stroke="{GHOST}" '
                   f'stroke-opacity="{GHOST_OPACITY}" stroke-width="2.1" stroke-dasharray="9 7" stroke-linecap="round"/>')
    for a, b, bend in TENTATIVE:
        p0, c, p2 = edge(a, b, bend)
        svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" fill="none" stroke="{TENTATIVE_INK}" stroke-width="2.1" '
                   f'stroke-dasharray="11 7.5" stroke-linecap="round"/>')
        svg.append(f'<path d="{chevron(p2, c - p2, size=10)}" fill="none" stroke="{TENTATIVE_INK}" stroke-width="2.1" '
                   f'stroke-linecap="round" stroke-linejoin="round"/>')
    return svg


# ----------------------------------------------------------------- assemble
def drawn(name, *parts):
    """Marks of one component, from its own generator: retuning one part of the picture
    leaves the hand-drawn marks of the others as they were."""
    global rng
    rng = np.random.default_rng([SEED, *name.encode()])
    return [mark for part in parts for mark in part()]


def build():
    fx, fy, fr = FILLED
    defs = f"""<defs>
  <radialGradient id="wash" cx="{fx - 3}" cy="{fy - 4}" r="{fr + 2}" gradientUnits="userSpaceOnUse">
    <stop offset="0.55" stop-color="{NODE_RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{NODE_RIM}" stop-opacity="0.2"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Pencil toddler reaching for the first node of a causal graph rising from a calculator</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<g id="floor" fill="{PENCIL}">', *drawn("floor", floor), "</g>",
        '<g id="calculator">', *drawn("calculator", calculator), "</g>",
        '<g id="stream">', *drawn("stream", stream), "</g>",
        f'<g id="toddler" fill="{PENCIL}" stroke="none">',
        *drawn("tangle", body_strokes), *drawn("outline", outline_strokes, details), "</g>",
        '<g id="graph">', *drawn("graph", graph), "</g>",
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
