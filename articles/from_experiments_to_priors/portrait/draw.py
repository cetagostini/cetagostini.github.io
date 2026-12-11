#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: from experiments to priors.

The mountain is a probability density. A narrow, snow-capped pencil bell (the prior an
experiment buys you) rises in front of a wide, dashed ghost bell over a fading brown wash
(the vague default prior). A dotted footpath climbs from the experiment at its foot (a
brown-washed treated node beside a dashed counterfactual one) to two hikers at the summit:
one still climbing on a pole, the other with a hand on the blank summit sign. A rug of
draws sits on the axis under the peak. Writes portrait.svg next to this file (plain SVG
shapes: paths, circles, a clip path, gradients; no embedded raster, no filters, no text)
and exports it with rsvg-convert to the article's image, images/from_experiments_to_priors.jpg
(800 x 800). The composition lives in shape_data.py; it is authored, not traced.

Needs numpy, scipy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/from_experiments_to_priors/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from shape_data import (BODY, CREASE, GROUND_X, GROUND_Y, HATCH, HIKER_SCALE, HIKERS, NARROW, RUG, SEED, SIGN, SNOW,
                        TRAIL, VAGUE, WIDE)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "from_experiments_to_priors.jpg"  # the article's image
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
PENCIL = TOKENS["green"]  # all linework (opacity varies per stroke)
WASH = TOKENS["brown"]  # wash under the vague prior and the lee face, the sign board
ACCENT = TOKENS["brown-strong"]  # pom-poms
GHOST = TOKENS["ink-muted"]  # the dashed vague prior and the counterfactual node
GHOST_OPACITY = 0.45
SNOW_FILL = TOKENS["surface"]

PEAK_Y = GROUND_Y - NARROW["height"]
SNOW_Y = PEAK_Y + SNOW["depth"] * NARROW["height"]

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


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def chaikin(pts, rounds=2, closed=True):
    """Corner cutting: rounds hard corners like a pencil would (open curves keep their ends)."""
    p = np.asarray(pts, float)
    for _ in range(rounds):
        q = np.roll(p, -1, axis=0) if closed else p[1:]
        a = p if closed else p[:-1]
        cut = np.stack([0.75 * a + 0.25 * q, 0.25 * a + 0.75 * q], axis=1).reshape(-1, 2)
        p = cut if closed else np.vstack([p[:1], cut, p[-1:]])
    return p


def bezier(p0, c, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * c + t**2 * p2


def rounded_rect(u0, u1, v0, v1, r, n=7):
    """Rectangle with round corners, as a closed polygon."""
    pts = []
    for cu, cv, a0 in ((u1 - r, v0 + r, -90), (u1 - r, v1 - r, 0), (u0 + r, v1 - r, 90), (u0 + r, v0 + r, 180)):
        th = np.radians(a0 + np.linspace(0, 90, n))
        pts.append(np.c_[cu + r * np.cos(th), cv + r * np.sin(th)])
    return np.vstack(pts)


def tremor(n, amp, sigma):
    """Smooth hand tremor: low-pass noise scaled to +-amp px."""
    z = gaussian_filter1d(rng.normal(0, 1, n), sigma, mode="nearest")
    return amp * z / (np.abs(z).max() + 1e-9)


def hand_circle(cx, cy, r, n=90):
    """Marker circle: slightly uneven radius, start/end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.3, n) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.03 * np.sin(2 * th + rng.uniform(0, 6)) + 0.015 * np.sin(3 * th))
    return np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]


def stroke(pts, w, a, taper=(0.12, 0.16), press_amp=0.15):
    return f'<path d="{ribbon(resample(pts, 1.0), w, taper=taper, press_amp=press_amp)}" fill-opacity="{a:.2f}"/>'


def loop_stroke(poly, w, a):
    """Pencil outline round a closed shape, overlapping a little where it starts."""
    ring = resample(np.vstack([poly, poly[:1]]), 1.0)
    ring = np.vstack([ring, ring[1:max(int(len(ring) * 0.07), 3)]])
    return f'<path d="{ribbon(ring, w, taper=(0.04, 0.06), press_amp=0.15)}" fill-opacity="{a:.2f}"/>'


def filled(poly, fill, w=1.5, a=0.86):
    return [f'<path d="{path_d(poly, close=True)}" fill="{fill}"/>', loop_stroke(poly, w, a)]


# ----------------------------------------------------------------- the two densities
def density(x, d):
    """Canvas y of a normal density standing on the ground line. With a "cut" (in sigmas) it is
    truncated there and rescaled to keep its peak, so the curve lands on the ground."""
    z = (np.asarray(x, float) - d["mu"]) / d["sigma"]
    floor = math.exp(-0.5 * d.get("cut", math.inf) ** 2)
    bump = np.clip((np.exp(-0.5 * z * z) - floor) / (1 - floor), 0, None)
    return GROUND_Y - d["height"] * bump


def slope(x, d):
    z = (x - d["mu"]) / d["sigma"]
    floor = math.exp(-0.5 * d.get("cut", math.inf) ** 2)
    return d["height"] * z / d["sigma"] * math.exp(-0.5 * z * z) / (1 - floor)


def flank_x(y, d, side):
    """x where density d reaches canvas height y, on the left (-1) or right (+1) flank."""
    floor = math.exp(-0.5 * d.get("cut", math.inf) ** 2)
    rel = (GROUND_Y - y) / d["height"] * (1 - floor) + floor
    return d["mu"] + side * d["sigma"] * math.sqrt(-2 * math.log(rel))


def mountain_poly(step=2.0):
    m, s = NARROW["mu"], NARROW["sigma"] * NARROW["cut"]
    x = np.r_[np.arange(m - s, m + s, step), m + s]
    top = np.c_[x, density(x, NARROW)]
    return np.vstack([top, [[top[-1, 0], GROUND_Y + 1.0], [top[0, 0], GROUND_Y + 1.0]]])


def ghost_prior():
    x = np.arange(WIDE["x"][0], WIDE["x"][1] + 1, 2.0)
    pts = np.c_[x, density(x, WIDE) + tremor(len(x), 0.8, 14)]
    return [f'<path d="{path_d(pts)}" fill="none" stroke="url(#ghostfade)" stroke-width="2.1" '
            f'stroke-dasharray="9 7" stroke-linecap="round"/>']


def snow_line():
    """Drippy lower edge of the snow cap, right flank -> left flank."""
    xr, xl = flank_x(SNOW_Y, NARROW, 1), flank_x(SNOW_Y, NARROW, -1)
    k = SNOW["teeth"]
    xs = np.linspace(xr, xl, 2 * k + 1)
    xs[1:-1] += rng.uniform(-3, 3, 2 * k - 1)
    ys = np.full_like(xs, SNOW_Y)
    for i in range(1, 2 * k):
        env = math.sin(math.pi * i / (2 * k)) ** 0.6  # drips shrink toward the flanks
        ys[i] += (rng.uniform(*SNOW["drip"]) if i % 2 else rng.uniform(-4.0, 0.0)) * env
    return chaikin(np.c_[xs, ys], 2, closed=False)


def snow_at(line, x):
    return np.interp(x, line[::-1, 0], line[::-1, 1])


def vague_wash():
    """Soft brown wash under the wide bell, a little off register, fading out at both edges."""
    dx, dy = VAGUE["shift"]
    x = np.arange(WIDE["x"][0], WIDE["x"][1] + 1, 3.0)
    top = np.c_[x + dx, density(x, WIDE) + dy]
    poly = np.vstack([top, [[top[-1, 0], GROUND_Y + 1.0], [top[0, 0], GROUND_Y + 1.0]]])
    return f'<path d="{path_d(poly, close=True)}" fill="url(#washfade)"/>'


def crease(line):
    """Ridge running from the snow line down to the ground; the lee face lies to its right."""
    m, s = NARROW["mu"], NARROW["sigma"]
    xt = m + CREASE["top"] * s
    top, bot = np.array([xt, snow_at(line, xt) - 1.0]), np.array([m + CREASE["bottom"] * s, GROUND_Y])
    pts = resample(bezier(top, (top + bot) / 2 + [CREASE["bow"], 0.0], bot), 2.0)
    return pts + normals(pts) * tremor(len(pts), 1.4, 8)[:, None]


def lee_face(line, ridge):
    """Shadow side: crease -> ground -> right flank -> snow line back to the crease."""
    foot = NARROW["mu"] + NARROW["cut"] * NARROW["sigma"]
    x = np.arange(foot, line[0, 0], -2.0)
    flank = np.c_[x, density(x, NARROW)]
    xs = line[:, 0]
    snow = line[(xs <= line[0, 0]) & (xs > ridge[0, 0])]
    return np.vstack([ridge, [[foot, GROUND_Y + 1.0]], flank, snow])


def snow_cap(line):
    x = np.linspace(line[-1, 0], line[0, 0], 90)
    return np.vstack([np.c_[x, density(x, NARROW)], line])


def hatching():
    """Lee-side shading: parallel down-left strokes hung from the right flank."""
    lo, hi = HATCH["length"]
    y_top = SNOW_Y + 6
    x = np.linspace(flank_x(y_top, NARROW, 1), NARROW["mu"] + 0.97 * NARROW["cut"] * NARROW["sigma"], 500)
    svg = []
    for p in resample(np.c_[x, density(x, NARROW)], HATCH["gap"]):
        frac = min(max((p[1] - y_top) / (GROUND_Y - y_top), 0.0), 1.0)
        ang = math.radians(HATCH["angle"] + rng.normal(0, 2.5))
        d = np.array([-math.cos(ang), math.sin(ang)])
        a = p + d * rng.uniform(0.5, 3.0)
        L = min((lo + (hi - lo) * frac**0.7) * rng.uniform(0.5, 1.0), (GROUND_Y - 3 - a[1]) / d[1])
        if L < 4:
            continue
        b = a + d * L
        mid = (a + b) / 2 + rng.normal(0, 0.6, 2)
        svg.append(f'<path d="{path_d([a, mid, b])}" stroke-opacity="{rng.uniform(0.25, 0.55):.2f}" '
                   f'stroke-width="{rng.uniform(0.8, 1.2):.2f}"/>')
    return svg


def outline():
    m, s = NARROW["mu"], NARROW["sigma"] * NARROW["cut"]
    x = np.r_[np.arange(m - s, m + s, 1.5), m + s]
    pts = np.c_[x, density(x, NARROW)]
    nrm = normals(pts)
    n = len(pts)
    svg = []
    # (offset px, tremor px, width, opacity, share of the curve)
    for off, amp, w, a, span in ((0.0, 0.9, 2.7, 0.9, 1.0), (2.2, 1.4, 1.0, 0.45, 0.7),
                                 (-2.6, 1.8, 0.9, 0.3, 0.5), (4.0, 2.2, 0.8, 0.22, 0.35)):
        p = pts + nrm * (off + tremor(n, amp, 16))[:, None]
        L = int(span * n)
        i0 = int(rng.integers(0, n - L + 1))
        svg.append(f'<path d="{ribbon(p[i0:i0 + L], w, taper=(0.08, 0.08), press_amp=0.25)}" '
                   f'fill-opacity="{a:.2f}"/>')
    return svg


def ground():
    x = np.arange(GROUND_X[0], GROUND_X[1], 2.0)
    svg = []
    for off, amp, w, a, span in ((0.0, 0.9, 2.1, 0.75, 1.0), (1.3, 1.4, 0.9, 0.32, 0.6)):
        pts = np.c_[x, GROUND_Y + off + tremor(len(x), amp, 30)]
        L = int(span * len(x))
        i0 = int(rng.integers(0, len(x) - L + 1))
        svg.append(f'<path d="{ribbon(pts[i0:i0 + L], w, taper=(0.06, 0.06))}" fill-opacity="{a:.2f}"/>')
    return svg


def trail():
    """Dotted footpath switchbacking up the lit face, from the experiment at the foot of the
    mountain (a brown-washed treated node beside a dashed counterfactual) to the climber."""
    climber = HIKERS[0]
    x_end = NARROW["mu"] + climber["dx"] - climber["facing"] * climber["stride"] * HIKER_SCALE
    way = [(NARROW["mu"] + dx, GROUND_Y - up) for dx, up in TRAIL["way"]]
    way.append((x_end, float(density(x_end, NARROW)) + 3.0))
    pts = resample(chaikin(np.array(way), 3, closed=False), 1.5)
    pts = pts + normals(pts) * tremor(len(pts), 1.2, 10)[:, None]
    r = TRAIL["node_r"]
    nx, ny = way[0][0], way[0][1] - r
    gx, gy = nx + TRAIL["ghost"][0], ny + TRAIL["ghost"][1]
    return [f'<path d="{path_d(pts)}" fill="none" stroke="{PENCIL}" stroke-opacity="0.6" stroke-width="2.3" '
            f'stroke-dasharray="0.1 6.5" stroke-linecap="round"/>',
            f'<circle cx="{f1(gx)}" cy="{f1(gy)}" r="{r}" fill="none" stroke="{GHOST}" '
            f'stroke-opacity="{GHOST_OPACITY}" stroke-width="1.9" stroke-dasharray="4.6 3.6" stroke-linecap="round"/>',
            f'<circle cx="{f1(nx + 1.4)}" cy="{f1(ny + 1.2)}" r="{r}" fill="{WASH}"/>',
            f'<path d="{ribbon(hand_circle(nx, ny, r, n=70), 1.9, taper=(0.04, 0.06))}" fill="{PENCIL}" '
            f'fill-opacity="0.85"/>']


def rug():
    m, s = NARROW["mu"], NARROW["sigma"]
    cut = NARROW["cut"] * s
    svg = []
    for x in np.sort(np.clip(rng.normal(m, s, RUG["n"]), m - cut, m + cut)):
        y0 = GROUND_Y + RUG["gap"]
        L = rng.uniform(*RUG["len"])
        svg.append(f'<path d="M{f1(x)} {f1(y0)}L{f1(x + rng.normal(0, 0.5))} {f1(y0 + L)}" '
                   f'stroke-opacity="{rng.uniform(0.35, 0.65):.2f}"/>')
    return svg


# ----------------------------------------------------------------- summit sign
def sign():
    m = NARROW["mu"]
    bw, bh, t = SIGN["board_w"], SIGN["board_h"], math.radians(SIGN["tilt"])
    cx, cy = m, PEAK_Y - SIGN["lift"] - bh / 2
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    board = rounded_rect(-bw / 2, bw / 2, -bh / 2, bh / 2, SIGN["corner"])
    board = (board + tremor(len(board), 0.5, 2)[:, None]) @ rot.T + [cx, cy]
    svg = []
    for side in (-1, 1):
        x = m + side * SIGN["post_dx"]
        foot = np.array([x + rng.normal(0, 0.5), float(density(x, NARROW)) + 1.5])
        svg.append(stroke(np.array([[x + 0.4 * side, cy], foot]), 2.6, 0.86, taper=(0.02, 0.1), press_amp=0.08))
    svg.append(f'<path d="{path_d(board, close=True)}" fill="{BG}"/>')
    svg.append(f'<path d="{path_d(board + [1.6, 1.4], close=True)}" fill="{WASH}" fill-opacity="0.9"/>')
    svg.append(loop_stroke(board, 1.8, 0.88))
    svg.append(loop_stroke(board + rng.normal(0, 0.6, 2), 0.8, 0.32))
    return svg


# ----------------------------------------------------------------- hikers
def ik(a, b, l1, l2, bend):
    """Two-bone joint between a and b, bowed toward `bend`."""
    d = b - a
    L = min(max(np.linalg.norm(d), 1e-6), l1 + l2 - 0.05)
    u = d / np.linalg.norm(d)
    along = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - along * along, 0.0))
    perp = np.array([-u[1], u[0]])
    if perp @ bend < 0:
        perp = -perp
    return a + u * along + perp * h


def hiker(spec):
    """Side-view hiker standing on the mountain: beanie, backpack, boots, one busy arm."""
    k = HIKER_SCALE
    f = spec["facing"]
    x0 = NARROW["mu"] + spec["dx"]
    lean = math.radians(spec["lean"])
    up = np.array([f * math.sin(lean), -math.cos(lean)])
    fwd = np.array([f * math.cos(lean), math.sin(lean)])

    def on_ground(x):
        return np.array([x, float(density(x, NARROW))])

    stride = spec["stride"] * k
    front, back = on_ground(x0 + f * stride), on_ground(x0 - f * stride)
    hip = np.array([x0, max(front[1], back[1]) - BODY["hip_h"] * k])

    def at(u, v):
        return hip + k * (np.multiply.outer(u, fwd) + np.multiply.outer(v, up))

    def local(pts):
        pts = np.asarray(pts, float)
        return at(pts[:, 0], pts[:, 1])

    svg = []
    for foot, a in ((back, 0.78), (front, 0.9)):  # far leg lighter
        tang = unit(np.array([1.0, slope(foot[0], NARROW)])) * f
        lift = np.array([tang[1], -tang[0]]) * f  # out of the slope
        ankle = foot + lift * 3.4 * k
        knee = ik(hip, ankle, BODY["thigh"] * k, BODY["shin"] * k, np.array([f, -0.3]))
        svg.append(stroke(chaikin(np.array([hip, knee, ankle]), 2, closed=False), 4.6, a,
                          taper=(0.02, 0.04), press_amp=0.06))
        svg.append(stroke(np.array([foot - tang * 3.2 + lift * 2.4, foot + tang * 7.0 + lift * 2.2]), 4.8, a,
                          taper=(0.2, 0.35), press_amp=0.05))
    u0, u1, v0, v1, corner = BODY["pack"]
    svg += filled(local(rounded_rect(u0, u1, v0, v1, corner)), TOKENS[spec["pack"]], w=1.7)
    svg.append(stroke(local(BODY["flap"]), 1.2, 0.7))
    svg += filled(local(chaikin(BODY["jacket"], 2)), TOKENS[spec["jacket"]], w=1.7)
    svg.append(stroke(local(BODY["strap"]), 1.3, 0.75))
    shoulder = at(*BODY["shoulder"])
    reach = (BODY["upper_arm"] + BODY["forearm"]) * k
    if spec["arm"] == "pole":  # gripped mid-shaft, planted uphill
        hand = at(10.5, 10.5)
        tip = on_ground(x0 + f * (stride + 8.0 * k))
        grip = hand + unit(hand - tip) * 9.0 * k
        svg.append(stroke(np.array([grip, tip]), 1.6, 0.88, taper=(0.03, 0.05)))
    else:  # a hand on the summit sign
        board = np.array([NARROW["mu"], PEAK_Y - SIGN["lift"] - SIGN["board_h"] / 2])
        hand = shoulder + unit(board - shoulder) * (reach - 2.5)
    elbow = ik(shoulder, hand, BODY["upper_arm"] * k, BODY["forearm"] * k, np.array([-f, 1.0]))
    svg.append(stroke(chaikin(np.array([shoulder, elbow, hand]), 2, closed=False), 2.9, 0.9,
                      taper=(0.04, 0.04)))
    svg.append(f'<circle cx="{f1(hand[0])}" cy="{f1(hand[1])}" r="{1.6 * k:.1f}" fill-opacity="0.9"/>')
    r = BODY["head_r"] * k
    head = at(*BODY["head"])
    svg.append(f'<circle cx="{f1(head[0])}" cy="{f1(head[1])}" r="{r:.1f}" fill="{BG}"/>')
    svg.append(stroke(hand_circle(*head, r), 1.8, 0.9, taper=(0.04, 0.04)))
    gaze = math.radians(spec["gaze"])
    eye = head + (fwd * math.cos(gaze) + up * math.sin(gaze)) * 0.48 * r
    svg.append(f'<circle cx="{f1(eye[0])}" cy="{f1(eye[1])}" r="1.15" fill-opacity="0.85"/>')
    phi = np.radians(np.linspace(30, 150, 26))
    crown = head + up * 1.6
    dome = crown + np.multiply.outer((r + 0.6) * np.cos(phi), fwd) + np.multiply.outer((r + 0.8) * np.sin(phi), up)
    svg += filled(dome, TOKENS[spec["beanie"]], w=1.5)
    pom_r = BODY["pom_r"] * k
    pom = crown + up * (r + 0.8 + pom_r * 0.8) - fwd * 0.8
    svg.append(f'<circle cx="{f1(pom[0])}" cy="{f1(pom[1])}" r="{pom_r:.1f}" fill="{ACCENT}" '
               f'fill-opacity="0.55"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    line = snow_line()
    ridge = crease(line)
    body = mountain_poly()
    lee = lee_face(line, ridge + [CREASE["wash_shift"], 0.0])
    wx0, wx1 = WIDE["x"]
    defs = f"""<defs>
  <clipPath id="lee"><path d="{path_d(lee, close=True)}"/></clipPath>
  <linearGradient id="washfade" x1="{wx0}" y1="0" x2="{wx1}" y2="0" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{WASH}" stop-opacity="0"/>
    <stop offset="0.24" stop-color="{WASH}" stop-opacity="{VAGUE['opacity']}"/>
    <stop offset="0.76" stop-color="{WASH}" stop-opacity="{VAGUE['opacity']}"/>
    <stop offset="1" stop-color="{WASH}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="ghostfade" x1="{wx0}" y1="0" x2="{wx1}" y2="0" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{GHOST}" stop-opacity="0"/>
    <stop offset="0.16" stop-color="{GHOST}" stop-opacity="{GHOST_OPACITY}"/>
    <stop offset="0.84" stop-color="{GHOST}" stop-opacity="{GHOST_OPACITY}"/>
    <stop offset="1" stop-color="{GHOST}" stop-opacity="0"/>
  </linearGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Two hikers reach a blank summit sign on a mountain drawn as a narrow bell curve, in front "
        "of a wide dashed bell; a dotted trail climbs to them from a small experiment node at its foot</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="vague-wash">', vague_wash(), "</g>",
        '<g id="mountain">',
        f'<path d="{path_d(body, close=True)}" fill="{BG}"/>',
        f'<path d="{path_d(lee, close=True)}" fill="{WASH}" fill-opacity="0.24"/>',
        f'<path d="{path_d(snow_cap(line), close=True)}" fill="{SNOW_FILL}" fill-opacity="0.85"/>',
        "</g>",
        '<g id="vague-prior">', *ghost_prior(), "</g>",
        f'<g id="shade" clip-path="url(#lee)" fill="none" stroke="{PENCIL}" stroke-linecap="round">',
        *hatching(), "</g>",
        f'<g id="lines" fill="{PENCIL}">', *ground(), *outline(),
        stroke(ridge, 1.2, 0.45, taper=(0.1, 0.3)), stroke(line, 1.3, 0.55, taper=(0.1, 0.1)), "</g>",
        f'<g id="rug" stroke="{PENCIL}" stroke-width="1.3" stroke-linecap="round">', *rug(), "</g>",
        '<g id="trail">', *trail(), "</g>",
        f'<g id="sign" fill="{PENCIL}">', *sign(), "</g>",
        *(f'<g id="hiker-{i}" fill="{PENCIL}">\n' + "\n".join(hiker(s)) + "\n</g>" for i, s in enumerate(HIKERS)),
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
