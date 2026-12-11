#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: how sure are you about this shot?

A boy in profile balances an apple on his head while, at the left, a bow sits at full draw.
From the arrowhead fans a posterior of possible flight paths over a soft credible band: one
solid path, the chosen aim, ends on the apple; pencil and dashed ghost paths graze it or
sail over the top; the low tail of the fan, the risk, reaches for his forehead, and a bead
of sweat sits at his temple.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, gradients and
masks; no embedded raster, no filters, no text) and exports it with rsvg-convert to the
article's image, images/bayesian_models_and_risk_optimization.jpg (800 x 800). The
composition (outlines, the shot and its uncertainty) lives in shape_data.py; this script
adds the hand: seeded pencil wobble, pressure, hair strands.

Needs numpy, scipy, matplotlib and Pillow (the cross_city_media_spillovers conda env has
them) plus rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/bayesian_models_and_risk_optimization/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image
from scipy import ndimage as ndi

from shape_data import (
    AIM_DEG, ANGLE_SD, ANGLE_SPEED_CORR, APPLE, APPLE_SQUASH, BACK_FROM, BAND_Z, BOW_BEND, BOW_DRAW, BOW_GRIP,
    BOW_HALF, BOY_AT, BOY_SCALE, BROW, BUST, BUST_FADE, COLLAR, COLLAR_DEPTH, EAR, EYE, FACE_TOP, FAN_FADE, GAP, HAIR,
    HAIR_FALL, HAIR_LEN, HAIR_SPACING, HAIR_SWIRL, HAIR_WHORL, LAUNCH, LEAF, MOUTH, N_PATHS, N_SPECKS, NOSTRIL,
    PATH_REACH, SEED, SHOULDER, SPECK_BOX, SPEED_SD, STEM, SWEAT,
)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "bayesian_models_and_risk_optimization.jpg"  # the article's image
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
PENCIL = TOKENS["green"]  # boy, bow, flight paths (opacity varies per stroke)
SOFT = TOKENS["green-soft"]  # leaf, fletching
WASH = TOKENS["brown"]  # the apple, the credible band
ACCENT = TOKENS["brown-strong"]  # stem, grip wrap, the risky tail, specks
GHOST = TOKENS["ink-muted"]  # dashed ghost paths
SHINE = TOKENS["surface"]  # apple highlight, sweat drop; white in the masks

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


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def spline(anchors, closed=False, step=2.0):
    """Centripetal Catmull-Rom through the anchors, resampled every `step` px."""
    P = np.asarray(anchors, float)
    P = np.vstack([P[-1], P, P[0], P[1]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for p0, p1, p2, p3 in zip(P, P[1:], P[2:], P[3:]):
        t1 = np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        t = np.linspace(t1, t2, max(int(np.linalg.norm(p2 - p1)), 2), endpoint=False)[:, None]
        a1 = ((t1 - t) * p0 + t * p1) / t1
        a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
        a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
        b1 = ((t2 - t) * a1 + t * a2) / t2
        b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
        out.append(((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1))
    out.append((P[1] if closed else P[-2])[None])
    return resample(np.vstack(out), step)


def bezier(p0, c, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * c + t ** 2 * p2


def nearest(pts, p):
    return int(np.argmin(np.linalg.norm(pts - np.asarray(p, float), axis=1)))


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


def chevron(tip, back_dir, size=11.0, spread=math.radians(36)):
    u = unit(np.asarray(back_dir, float))
    arms = []
    for sgn in (-1, 1):
        c, s = math.cos(sgn * spread), math.sin(sgn * spread)
        arms.append(tip + size * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c]))
    return f"M{f1(arms[0][0])} {f1(arms[0][1])}L{f1(tip[0])} {f1(tip[1])}L{f1(arms[1][0])} {f1(arms[1][1])}"


# ----------------------------------------------------------------- the boy's geometry, on the canvas
ORIGIN = np.asarray(BOY_AT, float)


def place(pts):
    return np.asarray(pts, float) * BOY_SCALE + ORIGIN


AX, AY = place(APPLE[:2])
AR = APPLE[2] * BOY_SCALE
BUST_LINE = spline(place(BUST))
SILHOUETTE = np.vstack([BUST_LINE, [[BUST_LINE[-1][0], H + 40], [BUST_LINE[0][0], H + 40]]])
HAIR_LINE = spline(place(HAIR), closed=True)


def apple_outline():
    th = np.linspace(-np.pi, np.pi, 260, endpoint=False)
    top, bot = wrap(th + np.pi / 2), wrap(th - np.pi / 2)
    rr = AR * (1 - 0.16 * np.exp(-(top / 0.3) ** 2) - 0.05 * np.exp(-(bot / 0.35) ** 2)
               - 0.05 * np.sin(th) + 0.03 * np.cos(2 * th))
    return np.c_[AX + rr * np.cos(th), AY + rr * np.sin(th) * APPLE_SQUASH]


APPLE_LINE = apple_outline()
yy, xx = np.mgrid[0:H, 0:W]
_grid = np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]
_hair = MPath(HAIR_LINE).contains_points(_grid).reshape(H, W)
TO_HAIR = ndi.distance_transform_edt(~_hair)
TO_BOY = ndi.distance_transform_edt(~(MPath(SILHOUETTE).contains_points(_grid).reshape(H, W) | _hair))
TO_APPLE = ndi.distance_transform_edt(~MPath(APPLE_LINE).contains_points(_grid).reshape(H, W))


def dist_at(F, p):
    x, y = int(min(max(p[0], 0), W - 1)), int(min(max(p[1], 0), H - 1))
    return F[y, x]


# ----------------------------------------------------------------- the shot
TH0 = math.radians(AIM_DEG)
DIR0 = np.array([math.cos(TH0), -math.sin(TH0)])  # launch direction (y down)
NRM0 = np.array([math.sin(TH0), math.cos(TH0)])  # across the arrow, toward the lower bow tip
A = np.asarray(LAUNCH, float)


def solve_speed(theta):
    """Launch speed (gravity = 1) that carries a launch at `theta` through the apple's centre."""
    dx, dy = AX - A[0], AY - A[1]
    return math.sqrt(dx * dx / (2 * math.cos(theta) ** 2 * (dy + dx * math.tan(theta))))


def flight(theta, speed, solid=True):
    """Parabolic flight path from the arrowhead, cut where it would reach the apple or the boy."""
    t = np.linspace(0, (PATH_REACH - A[0]) / (speed * math.cos(theta)), 900)
    pts = resample(np.c_[A[0] + speed * math.cos(theta) * t,
                         A[1] - speed * math.sin(theta) * t + 0.5 * t * t], 2.0)
    if not solid:
        return pts, None
    for i, p in enumerate(pts):
        if dist_at(TO_APPLE, p) < GAP:
            return pts[:i], "apple"
        if dist_at(TO_BOY, p) < GAP:
            return pts[:i], "boy"
        if p[1] > H:
            break
    return pts, "over"


def band():
    """Soft wash between the aim +- BAND_Z sds: the credible band of the shot."""
    v0 = solve_speed(TH0)
    edges = [flight(TH0 + sgn * math.radians(BAND_Z * ANGLE_SD), v0, solid=False)[0] for sgn in (1, -1)]
    up, lo = (resample(e[e[:, 0] <= AX + 30], 4.0) for e in edges)
    up, lo = jitter(up, 0.8, (2, 4)), jitter(lo, 0.8, (2, 4))
    return [f'<path d="{path_d(np.vstack([up, lo[::-1]]), close=True)}" fill="url(#bandwash)"/>']


def fan():
    v0 = solve_speed(TH0)
    z = rng.standard_normal((N_PATHS, 2))
    th = TH0 + math.radians(ANGLE_SD) * z[:, 0]
    v = v0 * (1 + SPEED_SD * (ANGLE_SPEED_CORR * z[:, 0] + math.sqrt(1 - ANGLE_SPEED_CORR ** 2) * z[:, 1]))
    over, near, risk = [], [], []
    for zi, theta, speed in zip(z[:, 0], th, v):
        pts, hit = flight(theta, speed)
        group = {"apple": near, "boy": risk, "over": over}[hit]
        if hit == "boy":  # the tail that matters
            style = dict(w=1.6, a=rng.uniform(0.42, 0.55), color=ACCENT, dash=f"{rng.uniform(5, 7):.1f} 5.5")
        elif abs(zi) < 1.0:  # the bulk of the posterior: pencil
            style = None
        else:  # thin tails: ghosts
            style = dict(w=1.5, a=0.45, color=GHOST, dash=f"{rng.uniform(6, 9):.1f} 6")
        # pencil paths leave the arrowhead at their own spot; dashed ones only show up further out
        pts = pts[int(rng.uniform(3, 9) if style is None else rng.uniform(15, 35)):]
        if len(pts) < 8:
            continue
        pts = resample(pts, 4.0)  # smooth arcs: 4 px segments are plenty
        if style is None:
            group.append(pencil(pts, rng.uniform(0.9, 1.3), rng.uniform(0.25, 0.45), taper=(0.08, 0.04), wob=0.4))
        else:
            group.append(dashed(pts, **style))
    best = flight(TH0, v0)[0][4:]
    chosen = [pencil(best, 2.5, 0.95, taper=(0.06, 0.0), press=0.12, wob=0.3),
              f'<path d="{chevron(best[-1], best[-8] - best[-1])}" fill="none" stroke="{PENCIL}" '
              f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>']
    return over, risk, near, chosen


# ----------------------------------------------------------------- the boy
def bust():
    line = BUST_LINE
    svg = [f'<path d="{path_d(SILHOUETTE, close=True)}" fill="{BG}"/>']  # paper cut-out: hides what flies behind
    face = line[:nearest(line, place(FACE_TOP))]
    for off, w, a in ((0.0, 2.3, 0.86), (1.8, 1.1, 0.42), (3.6, 0.9, 0.24)):
        pts = face + normals(face) * off
        i0 = 0 if off == 0 else int(rng.uniform(0.1, 0.4) * len(pts))
        svg.append(pencil(pts[i0:], w, a, taper=(0.05, 0.1), wob=0.45))
    back = line[nearest(line, place(BACK_FROM)):]
    for off, w, a in ((0.0, 2.1, 0.8), (-2.0, 1.0, 0.36)):
        pts = back + normals(back) * off
        svg.append(pencil(pts, w, a, taper=(0.1, 0.05), wob=0.5))
    return svg


def face():
    e = place(EYE)
    return [
        pencil(spline(e + [(-8.0, -1.0), (0.0, -7.5), (9.0, -4.5)]), 1.7, 0.78, wob=0.2),  # lid, wide open
        pencil(spline(e + [(-6.0, 4.5), (1.0, 5.5), (7.0, 3.5)]), 0.9, 0.35, taper=(0.3, 0.3), wob=0.1),
        f'<circle cx="{f1(e[0] - 2.2)}" cy="{f1(e[1] - 1.8)}" r="3.1" fill="{PENCIL}" fill-opacity="0.92"/>',  # looking up
        pencil(spline(place(BROW)), 2.0, 0.75, wob=0.3),
        pencil(spline(place(EAR)), 1.9, 0.75, wob=0.3),
        pencil(spline(place(EAR)[:3] + [(2.0, 12.0), (-6.0, 12.0), (-9.0, 4.0)]), 1.2, 0.5, wob=0.2),  # inner fold
        pencil(spline(place(NOSTRIL)), 1.3, 0.6, wob=0.1),
        pencil(spline(place(MOUTH)), 1.2, 0.6, wob=0.1),
        *sweat(),
    ]


def sweat():
    """Teardrop at the temple, point up."""
    x, y, hw, hh, tilt = SWEAT
    t = np.linspace(0, 2 * np.pi, 60)
    local = np.c_[hw * np.sin(t) * np.sin(t / 2), -hh * np.cos(t)]
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    drop = place(np.c_[x + local[:, 0] * c - local[:, 1] * s, y + local[:, 0] * s + local[:, 1] * c])
    return [f'<path d="{path_d(drop, close=True)}" fill="{SHINE}" fill-opacity="0.9"/>',
            pencil(drop, 1.2, 0.7, taper=(0.02, 0.02), press=0.1, wob=0.1)]


def collar():
    top = spline(place(COLLAR))
    line = BUST_LINE
    sweater = np.vstack([line[:nearest(line, top[0])], top, line[nearest(line, top[-1]):],
                         [[line[-1][0], H + 40], [line[0][0], H + 40]]])
    depth = COLLAR_DEPTH * BOY_SCALE
    low = top + np.array([0, depth])
    svg = [f'<path d="{path_d(sweater, close=True)}" fill="{SOFT}" fill-opacity="0.22"/>',
           pencil(top, 1.7, 0.72, wob=0.4), pencil(low, 1.3, 0.5, wob=0.6)]
    for p in top[6:-6:4]:  # ribbing
        svg.append(pencil(np.array([p + [0, 2.5], p + [rng.normal(0, 0.6), depth - 2]]), 0.9,
                          rng.uniform(0.25, 0.42), taper=(0.3, 0.3), wob=0))
    svg.append(pencil(spline(place(SHOULDER)), 1.6, 0.55, taper=(0.1, 0.3), wob=0.7))
    return svg


def tuft(p, ang, L, w, a):
    tip = p + L * np.array([math.cos(ang), math.sin(ang)])
    bend = np.array([-math.sin(ang), math.cos(ang)]) * rng.normal(0, 0.18 * L)
    return pencil(bezier(p, (p + tip) / 2 + bend, tip, 16), w, a, taper=(0.1, 0.7), press=0.1, wob=0.15)


def hair_flow(p, whorl):
    """Strand direction: away from the whorl, turning around it close in, falling further out."""
    r = p - whorl
    d = math.hypot(r[0], r[1]) + 1e-6
    rad = r / d
    swirl = np.array([-rad[1], rad[0]]) * HAIR_SWIRL * math.exp(-d / 28)
    return unit(rad + swirl + np.array([0.0, HAIR_FALL * min(d / 90, 1.2)]))


def hair():
    """Pencil strands seeded evenly over the hair and combed along hair_flow; their ends,
    a few px past the outline at most, make the ragged edge."""
    whorl = place(HAIR_WHORL)
    lo, hi = HAIR_LINE.min(0), HAIR_LINE.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], HAIR_SPACING), np.arange(lo[1], hi[1], HAIR_SPACING))
    seeds = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-0.5, 0.5, (gx.size, 2)) * HAIR_SPACING
    seeds = seeds[MPath(HAIR_LINE).contains_points(seeds)]
    strands = []
    for p in seeds[rng.permutation(len(seeds))]:
        margin = rng.uniform(0, 6)
        f = hair_flow(p, whorl)
        ang = math.atan2(f[1], f[0]) + rng.normal(0, 0.25)
        k = rng.normal(0, 1 / 60)
        pts = [p]
        for _ in range(int(rng.uniform(*HAIR_LEN) / 2)):
            f = hair_flow(pts[-1], whorl)
            ang += 0.3 * wrap(math.atan2(f[1], f[0]) - ang) + 2 * k
            q = pts[-1] + 2 * np.array([math.cos(ang), math.sin(ang)])
            if dist_at(TO_HAIR, q) > margin:
                break
            pts.append(q)
        if len(pts) < 4:
            continue
        a = rng.uniform(0.5, 0.78) if rng.random() < 0.35 else rng.uniform(0.2, 0.42)
        strands.append((a, pencil(np.array(pts), rng.uniform(0.9, 1.6), a, taper=(0.2, 0.45), wob=0.25)))
    svg = [f'<path d="{path_d(HAIR_LINE, close=True)}" fill="{BG}"/>',
           *[s for _, s in sorted(strands, key=lambda s: s[0])]]
    top = HAIR_LINE[nearest(HAIR_LINE, place(HAIR[1])):nearest(HAIR_LINE, place(HAIR[10]))]
    nrm = -normals(top)
    for i in np.sort(rng.choice(len(top), 6, replace=False)):  # flyaways
        out = math.atan2(nrm[i][1], nrm[i][0])
        grow = math.atan2(*(top[i] - whorl)[::-1])
        svg.append(tuft(top[i] - 2 * nrm[i], out + 0.55 * wrap(grow - out) + rng.normal(0, 0.25),
                        rng.uniform(6, 13), rng.uniform(0.9, 1.3), rng.uniform(0.4, 0.65)))
    return svg


# ----------------------------------------------------------------- the apple
def leaf():
    base, tip, hw = place(LEAF[0]), place(LEAF[1]), LEAF[2] * BOY_SCALE
    s = np.linspace(0, 1, 40)[:, None]
    ax = tip - base
    n = np.array([-ax[1], ax[0]]) / np.linalg.norm(ax)
    bulge = np.sin(np.pi * s ** 0.8)
    upper = base + s * ax + n * hw * bulge
    lower = base + s * ax - n * hw * bulge * 0.75
    rib = base + s[2:-4] * ax + n * 1.5 * np.sin(np.pi * s[2:-4])
    return [f'<path d="{path_d(np.vstack([upper, lower[::-1]]), close=True)}" fill="{SOFT}" fill-opacity="0.95"/>',
            pencil(np.vstack([upper, lower[::-1][1:]]), 1.1, 0.7, taper=(0.02, 0.02), wob=0.2),
            pencil(rib, 0.9, 0.6, taper=(0.1, 0.3), wob=0.1)]


def nest():
    """A few strands pressed up around the apple's base, in front of it."""
    svg = []
    for k in range(5):
        x = AX + (k - 2) * AR * 0.3 + rng.normal(0, 2)
        p = np.array([x, AY + AR * 0.84 + rng.uniform(0, 4)])
        ang = -math.pi / 2 + (x - AX) / AR * 1.1 + rng.normal(0, 0.2)
        svg.append(tuft(p, ang, rng.uniform(6, 11), rng.uniform(0.9, 1.3), rng.uniform(0.5, 0.75)))
    return svg


def apple():
    body = path_d(APPLE_LINE, close=True)
    ring = np.vstack([APPLE_LINE, APPLE_LINE[:12]])
    th = np.radians(np.linspace(-160, -112, 20))
    shine = np.c_[AX + 0.68 * AR * np.cos(th), AY + 0.68 * AR * np.sin(th) * APPLE_SQUASH]
    svg = [f'<path d="{body}" fill="{WASH}"/>',
           f'<path d="{body}" fill="url(#appleshade)"/>',
           pencil(shine, 3.2, 0.85, color=SHINE, taper=(0.4, 0.4), wob=0.1),
           pencil(ring, 2.4, 0.9, taper=(0.03, 0.05), wob=0.5),
           pencil(ring[30:-60] + normals(ring[30:-60]) * 1.8, 1.0, 0.4, wob=0.7),
           pencil(spline(place(STEM)), 3.0, 0.9, color=ACCENT, taper=(0.0, 0.5), wob=0.1)]
    return svg + leaf() + nest()


# ----------------------------------------------------------------- the bow
def bow():
    grip = A - BOW_GRIP * DIR0
    s = np.linspace(-1, 1, 140)
    u = -BOW_BEND * s ** 2 + 8 * np.clip((np.abs(s) - 0.8) / 0.2, 0, 1) ** 2  # recurved tips
    stave = grip + np.outer(u, DIR0) + np.outer(BOW_HALF * s, NRM0)
    nock = grip - BOW_DRAW * DIR0
    svg = [pencil(stave, 2.6 + 3.6 * (1 - s ** 2), 0.9, taper=(0.03, 0.03), press=0.08, wob=0.4),
           pencil(stave + normals(stave) * 3.0, 1.0, 0.38, taper=(0.1, 0.1), wob=0.6)]
    for tip in (stave[3], stave[-4]):  # the drawn string
        svg.append(pencil(resample([tip, nock], 2.0), 1.2, 0.7, taper=(0.0, 0.0), press=0.1, wob=0.15))
    for k in range(4):  # grip wrap
        c = grip + (k - 1.5) * 4.2 * NRM0 - 1.0 * DIR0
        svg.append(pencil(resample([c - 4 * DIR0 + 1.2 * NRM0, c + 4 * DIR0 - 1.2 * NRM0], 1.0), 1.4, 0.6,
                          color=ACCENT, taper=(0.2, 0.2), wob=0))
    head0 = A - 13 * DIR0
    svg.append(pencil(resample([nock - 4 * DIR0, head0 + 2 * DIR0], 2.0), 2.0, 0.9, taper=(0.0, 0.0), wob=0.2))
    head = [A, head0 + 5 * NRM0, A - 10 * DIR0, head0 - 5 * NRM0]
    svg.append(f'<path d="{path_d(head, close=True)}" fill="{PENCIL}" fill-opacity="0.92" '
               f'stroke="{PENCIL}" stroke-width="1" stroke-linejoin="round"/>')
    for sgn in (-1, 1):  # fletching
        vane = [nock + 2 * DIR0, nock + 6 * DIR0 + sgn * 7.5 * NRM0, nock + 24 * DIR0 + sgn * 4.5 * NRM0,
                nock + 27 * DIR0]
        svg.append(f'<path d="{path_d(vane, close=True)}" fill="{SOFT}" fill-opacity="0.9" stroke="{PENCIL}" '
                   f'stroke-opacity="0.55" stroke-width="0.9" stroke-linejoin="round"/>')
    return svg


# ----------------------------------------------------------------- paper
def specks():
    x0, y0, x1, y1 = SPECK_BOX
    svg = []
    while len(svg) < N_SPECKS:
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if dist_at(TO_APPLE, p) < 14 or dist_at(TO_BOY, p) < 10:
            continue
        col = ACCENT if rng.random() < 0.55 else PENCIL
        svg.append(f'<circle cx="{f1(p[0])}" cy="{f1(p[1])}" r="{rng.uniform(0.8, 1.9):.1f}" fill="{col}" '
                   f'fill-opacity="{rng.uniform(0.25, 0.55):.2f}"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    wash = band()
    over, risk, near, chosen = fan()
    fade0, fade1 = (place([(0.0, y) for y in BUST_FADE])[:, 1])
    defs = f"""<defs>
  <linearGradient id="bandwash" x1="{A[0]:.1f}" y1="0" x2="{AX + 30:.1f}" y2="0" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{WASH}" stop-opacity="0.1"/>
    <stop offset="0.3" stop-color="{WASH}" stop-opacity="0.55"/>
    <stop offset="0.75" stop-color="{WASH}" stop-opacity="0.55"/>
    <stop offset="1" stop-color="{WASH}" stop-opacity="0"/>
  </linearGradient>
  <radialGradient id="appleshade" cx="{AX - 0.3 * AR:.1f}" cy="{AY - 0.35 * AR:.1f}" r="{1.25 * AR:.1f}" gradientUnits="userSpaceOnUse">
    <stop offset="0.45" stop-color="{ACCENT}" stop-opacity="0"/>
    <stop offset="1" stop-color="{ACCENT}" stop-opacity="0.32"/>
  </radialGradient>
  <linearGradient id="bustfade" x1="0" y1="{fade0:.1f}" x2="0" y2="{fade1:.1f}" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{SHINE}"/><stop offset="1" stop-color="{SHINE}" stop-opacity="0"/>
  </linearGradient>
  <mask id="bust" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">
    <rect width="{W}" height="{H}" fill="url(#bustfade)"/>
  </mask>
  <linearGradient id="fanfade" x1="{FAN_FADE[0]}" y1="0" x2="{FAN_FADE[1]}" y2="0" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{SHINE}"/><stop offset="1" stop-color="{SHINE}" stop-opacity="0"/>
  </linearGradient>
  <mask id="misses" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">
    <rect width="{W}" height="{H}" fill="url(#fanfade)"/>
  </mask>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A boy balancing an apple on his head while a fan of possible arrow paths from a drawn bow "
        "spreads toward it</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="band">', *wash, "</g>",
        '<g id="misses" mask="url(#misses)">', *over, "</g>",
        '<g id="risk">', *risk, "</g>",
        '<g id="near">', *near, "</g>",
        '<g id="boy" mask="url(#bust)">', *bust(), *collar(), "</g>",
        '<g id="face">', *face(), "</g>",
        '<g id="hair">', *hair(), "</g>",
        '<g id="apple">', *apple(), "</g>",
        '<g id="bow">', *bow(), "</g>",
        '<g id="aim">', *chosen, "</g>",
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
