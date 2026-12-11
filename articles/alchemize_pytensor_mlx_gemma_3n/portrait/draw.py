#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: a scribbled head speaking a
causal graph.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, ellipses, one
gradient mask; no embedded raster, no filters) and exports it with rsvg-convert to the
article's image, images/alchemize_pytensor_mlx_gemma_3n.jpg (800 x 800). All measured
geometry comes from shape_data.py, which measure.py writes from reference.jpg.

Needs numpy, scipy, matplotlib and Pillow (the cross_city_media_spillovers conda env has
them) plus rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/alchemize_pytensor_mlx_gemma_3n/portrait/measure.py
    conda run -n cross_city_media_spillovers python articles/alchemize_pytensor_mlx_gemma_3n/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d

from shape_data import FLOW_ANGLE, FLOW_COH, FLOW_DENS, FLOW_STEP, REF_BG, SIL, SIL_FACE, SPRAY

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "alchemize_pytensor_mlx_gemma_3n.jpg"  # the article's image:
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
INK = TOKENS["green"]  # head pencil lines (opacity varies per stroke)
NODE_INK = TOKENS["green"]  # graph circles and arrows
NODE_FILL = TOKENS["brown"]  # observed/treated node wash
NODE_RIM = TOKENS["brown-strong"]  # faint watercolour edge on that wash
GHOST = TOKENS["ink-muted"]  # dashed "unobserved" node and its link
GHOST_OPACITY = 0.45
GHOST_ARROW = TOKENS["green-soft"]

STEP = 2.5
N_STROKES = 72  # wandering pencil lines inside the head
FIELD_GAIN = (0.015, 0.09)  # per-stroke range of the pull toward the reference pencil flow
WALL = 14  # px from the outline where lines start curving back
N_LOOPS = 4  # extra scribbled loops in the skull

rng = np.random.default_rng(20)
SIL = np.asarray(SIL, float)
N_FACE = SIL_FACE  # SIL[:N_FACE]: crown -> forehead -> face -> neck -> chest
N_BACK = N_FACE + 4  # SIL[N_BACK:]: shoulder -> nape -> back of head -> crown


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


def ribbon(pts, w0, taper=(0.15, 0.2), press_amp=0.22, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / ta, (1 - s) / tb), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    w = (w0 * tap * press + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * w, (pts - nrm * w)[::-1]]), close=True)


def bezier(p0, c, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * c + t**2 * p2


def resample(pts, step):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, seg[-1], step)
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


# ----------------------------------------------------------------- head fields
yy, xx = np.mgrid[0:H, 0:W]
MASK = MPath(SIL).contains_points(np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]).reshape(H, W)
# lines may overshoot the skull and the back a little; the face edge stays exact
ROOM = ndi.binary_dilation(MASK, structure=np.ones((3, 3)), iterations=9) & ~((xx > 215) & (yy > 150))
DIST = ndi.distance_transform_edt(MASK | ROOM)
GY, GX = np.gradient(ndi.gaussian_filter(DIST, 5))
_th, _coh = np.radians(2 * np.asarray(FLOW_ANGLE, float)), np.asarray(FLOW_COH, float) / 9
FC, FS = _coh * np.cos(_th), _coh * np.sin(_th)  # doubled-angle line field
WANT = np.asarray(FLOW_DENS, float) / 9  # how much pencil each lattice cell should carry


def samp(F, x, y):
    h, w = F.shape
    x = min(max(x, 0.0), w - 1.001)
    y = min(max(y, 0.0), h - 1.001)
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
    """Pencil line: smoothly wandering curvature, steered by the reference pencil flow,
    curving back before it reaches the outline (bounce=1 glides along it, 2 turns back)."""
    pts = [p]
    rho = math.exp(-STEP / k_len)
    kap = rng.normal(0, k_sd)
    for _ in range(int(length / STEP)):
        x, y = pts[-1]
        dist = samp(DIST, x, y)
        n_in = inward(x, y)
        kap = rho * kap + math.sqrt(1 - rho * rho) * rng.normal(0, k_sd)
        ang += (kap + k_bias) * STEP
        c2, s2 = samp(FC, x / FLOW_STEP, y / FLOW_STEP), samp(FS, x / FLOW_STEP, y / FLOW_STEP)
        phi = 0.5 * math.atan2(s2, c2)
        if math.cos(phi - ang) < 0:
            phi += math.pi
        ang += wrap(phi - ang) * gain * math.hypot(c2, s2)
        d = np.array([math.cos(ang), math.sin(ang)])
        out = d @ n_in
        if dist < WALL and out < 0:
            back = d - bounce * out * n_in
            ang += wrap(math.atan2(back[1], back[0]) - ang) * 0.35 * (1 - dist / WALL) ** 1.5
            d = np.array([math.cos(ang), math.sin(ang)])
        q = pts[-1] + d * STEP
        if samp(DIST, *q) < 1.0:  # last resort: slide, never leave the silhouette
            out = d @ n_in
            if out < 0:
                d = unit(d - out * n_in)
                ang = math.atan2(d[1], d[0])
                q = pts[-1] + d * STEP
        if q[0] < -12 or q[1] > 735 or q[1] < 60:
            break
        if q[1] > 635 and rng.random() < (q[1] - 635) / 2500:
            break
        pts.append(q)
    return np.array(pts)


def loop(inside):
    """Hand-scribbled loop: an ellipse drawn 1-1.6 times with drifting radius."""
    for _ in range(60):
        c = inside[rng.integers(len(inside))][::-1].astype(float)
        if samp(DIST, *c) < 35 or c[1] > 420 or c[0] > 230:
            continue
        ra = rng.uniform(32, 80)
        rb = ra * rng.uniform(0.5, 0.95)
        rot = rng.uniform(0, math.pi)
        turns = rng.uniform(0.9, 1.6)
        th = np.linspace(0, 2 * math.pi * turns, int(2 * math.pi * turns * ra / STEP)) + rng.uniform(0, 6.3)
        grow = 1 + rng.uniform(-0.25, 0.25) * np.linspace(0, 1, len(th))
        wob = 1 + 0.09 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.05 * np.sin(5 * th + rng.uniform(0, 6.3))
        ex, ey = ra * np.cos(th) * grow * wob, rb * np.sin(th) * grow * wob
        pts = c + np.c_[ex * math.cos(rot) - ey * math.sin(rot), ex * math.sin(rot) + ey * math.cos(rot)]
        if min(samp(DIST, x, y) for x, y in pts[::3]) >= 2:
            return pts
    return None


def pencil_style():
    r = rng.random()
    if r < 0.4:
        return rng.uniform(1.5, 2.0), rng.uniform(0.58, 0.8)
    if r < 0.82:
        return rng.uniform(1.1, 1.5), rng.uniform(0.36, 0.52)
    return rng.uniform(0.8, 1.1), rng.uniform(0.2, 0.32)


def head_strokes():
    svg = []
    cov = np.zeros_like(WANT)
    last = np.array(WANT.shape) - 1
    inside = np.argwhere(MASK & (yy < 690))
    strokes = []
    for _ in range(N_STROKES):
        cand = inside[rng.integers(len(inside), size=12)][:, ::-1].astype(float)
        cell = np.rint(cand / FLOW_STEP).astype(int)
        p = cand[np.argmin(cov[cell[:, 1], cell[:, 0]] / (WANT[cell[:, 1], cell[:, 0]] + 0.15))]
        pts = trace(p, rng.uniform(0, 2 * math.pi), rng.uniform(180, 600),
                    k_sd=rng.uniform(1 / 160, 1 / 55), k_len=rng.uniform(60, 200), k_bias=rng.normal(0, 1 / 300),
                    gain=rng.uniform(*FIELD_GAIN),
                    bounce=rng.uniform(1.2, 2.0))
        if len(pts) < 12:
            continue
        for x, y in pts[::4]:  # 10 px of line = half a lattice cell
            cov[min(max(round(y / FLOW_STEP), 0), last[0]), min(max(round(x / FLOW_STEP), 0), last[1])] += 0.5
        pts = np.c_[gaussian_filter1d(pts[:, 0], 2.5), gaussian_filter1d(pts[:, 1], 2.5)]
        strokes.append((*pencil_style()[::-1], pts))
    for _ in range(N_LOOPS):
        pts = loop(inside)
        if pts is not None:
            strokes.append((*pencil_style()[::-1], pts))
    for a, w, pts in sorted(strokes, key=lambda s: s[0]):  # light strokes first, dark ones on top
        svg.append(f'<path d="{ribbon(pts, w)}" fill-opacity="{a:.2f}"/>')
    return svg


def outline_strokes():
    """Layered pencil lines tracing the profile, plus looser passes over the skull."""
    svg = []
    face = resample(SIL[20:N_FACE], 2.0)
    nf = normals(face)
    s = np.linspace(0, 1, len(face))
    layers = [(0.0, 0.8, 1.9, 0.85), (2.2, 1.1, 1.4, 0.62), (4.5, 1.5, 1.2, 0.5),
              (7.2, 2.0, 1.1, 0.4), (11.0, 2.6, 1.0, 0.3), (15.5, 3.2, 0.9, 0.22)]
    for off, amp, w, a in layers:
        wob = amp * np.sin(2 * np.pi * (s * rng.uniform(3, 7) + rng.uniform()))
        pts = face + nf * (off + wob)[:, None]
        i0 = int(rng.uniform(0, 0.25) * len(pts))
        i1 = len(pts) - int(rng.uniform(0.0, 0.3) * len(pts))
        svg.append(f'<path d="{ribbon(pts[i0:i1], w, taper=(0.05, 0.12))}" fill-opacity="{a:.2f}"/>')
    back = resample(np.vstack([SIL[N_BACK + 8:], SIL[:20]]), 2.0)
    nb = normals(back)
    sb = np.linspace(0, 1, len(back))
    for _ in range(2):
        off = rng.uniform(0, 12)
        wob = rng.uniform(4, 8) * np.sin(2 * np.pi * (sb * rng.uniform(2, 5) + rng.uniform()))
        pts = back + nb * (off + wob)[:, None]
        L = int(rng.uniform(0.25, 0.5) * len(pts))
        i0 = int(rng.integers(0, len(pts) - L))
        svg.append(f'<path d="{ribbon(pts[i0:i0 + L], 1.0)}" fill-opacity="0.30"/>')
    return svg


# ----------------------------------------------------------------- speech + graph
def _lum(rgb):
    return sum(rgb) / 3


def mark_paint(col):
    """Map a sampled speech-mark colour onto a site token plus the opacity that keeps
    its measured lightness: warm marks -> --brown-strong, grey-green -> --green."""
    rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
    tok = TOKENS["brown-strong"] if rgb[0] - rgb[1] >= 7 else TOKENS["green"]
    trgb = tuple(int(tok[i:i + 2], 16) for i in (1, 3, 5))
    alpha = (_lum(REF_BG) - _lum(rgb)) / (_lum(REF_BG) - _lum(trgb))
    return tok, min(max(alpha, 0.2), 1.0)


def spray():
    svg = []
    for cx, cy, ang, kind, L, Wd, col in SPRAY:
        tok, alpha = mark_paint(col)
        if kind == "o":
            rx, ry = max(L / 2.55, 2.6), max(Wd / 2.4, 1.6)
            svg.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx:.1f}" ry="{ry:.1f}" fill="none" '
                       f'stroke="{tok}" stroke-opacity="{alpha:.2f}" stroke-width="1.4" '
                       f'transform="rotate({ang} {cx} {cy})"/>')
        else:
            w = max(Wd / 1.25, 1.8)
            half = max(L / 1.15 - w, 0.6) / 2
            r = math.radians(ang)
            dx, dy = half * math.cos(r), half * math.sin(r)
            svg.append(f'<path d="M{f1(cx - dx)} {f1(cy - dy)}L{f1(cx + dx)} {f1(cy + dy)}" '
                       f'stroke="{tok}" stroke-opacity="{alpha:.2f}" stroke-width="{w:.1f}" stroke-linecap="round"/>')
    return svg


NODES = {
    "A": (584.0, 230.0, 22.5), "B": (720.7, 220.0, 22.5), "C": (527.3, 367.2, 22.5),
    "E": (758.3, 351.6, 22.5), "G": (559.4, 507.2, 21.8), "H": (685.6, 607.3, 21.8),
}
FILLED = (641.4, 380.6, 19.3)
GHOST_NODE = (730.6, 485.2, 17.5)
# quadratic arrows: tip/start, control, end; heads at "0", "2" or both
ARROWS = [
    ((686.0, 218.9), (650.7, 216.5), (616.9, 227.2), "0"),
    ((704.8, 246.4), (665.3, 295.0), (647.0, 355.0), "02"),
    ((734.4, 246.9), (752.4, 281.4), (756.5, 320.2), "2"),
    ((574.5, 258.7), (547.0, 295.6), (532.2, 339.1), "0"),
    ((728.1, 365.5), (698.4, 374.3), (667.9, 379.5), "0"),
    ((617.1, 372.1), (587.0, 363.8), (556.0, 367.7), "0"),
    ((537.7, 393.8), (556.7, 434.4), (559.3, 479.2), "02"),
    ((651.0, 405.0), (677.2, 441.1), (711.7, 469.3), "02"),
    ((587.8, 520.1), (635.8, 540.6), (665.1, 583.8), "02"),
]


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


def graph():
    svg = [f'<g fill="none" stroke="{NODE_INK}" stroke-width="2.9" stroke-linecap="round" stroke-linejoin="round">']
    for cx, cy, r in NODES.values():
        svg.append(f'<path d="{hand_circle(cx, cy, r)}"/>')
    for p0, c, p2, heads in ARROWS:
        p0, c, p2 = map(np.asarray, (p0, c, p2))
        svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" stroke-width="2.3"/>')
        if "0" in heads:
            svg.append(f'<path d="{chevron(p0, c - p0)}" stroke-width="2.3"/>')
        if "2" in heads:
            svg.append(f'<path d="{chevron(p2, c - p2)}" stroke-width="2.3"/>')
    svg.append("</g>")
    fx, fy, fr = FILLED
    svg.append(f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="{NODE_FILL}"/>')
    svg.append(f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="url(#wash)"/>')
    gx, gy, gr = GHOST_NODE
    svg.append(f'<circle cx="{gx}" cy="{gy}" r="{gr}" fill="none" stroke="{GHOST}" stroke-opacity="{GHOST_OPACITY}" '
               f'stroke-width="2.1" stroke-dasharray="6.2 4.8" stroke-linecap="round"/>')
    ef = bezier(np.array([755.5, 379.0]), np.array([753.5, 425.0]), np.array([727.5, 459.0]))
    svg.append(f'<path d="{path_d(ef)}" fill="none" stroke="{GHOST}" stroke-opacity="{GHOST_OPACITY}" '
               f'stroke-width="2.1" stroke-dasharray="9 7" stroke-linecap="round"/>')
    p0, c, p2 = np.array([612.0, 527.0]), np.array([668.0, 527.0]), np.array([704.0, 499.5])
    svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" fill="none" stroke="{GHOST_ARROW}" stroke-width="2.1" '
               f'stroke-dasharray="11 7.5" stroke-linecap="round"/>')
    svg.append(f'<path d="{chevron(p2, c - p2, size=10)}" fill="none" stroke="{GHOST_ARROW}" stroke-width="2.1" '
               f'stroke-linecap="round" stroke-linejoin="round"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    fx, fy, fr = FILLED
    defs = f"""<defs>
  <radialGradient id="wash" cx="{fx - 3}" cy="{fy - 4}" r="{fr + 2}" gradientUnits="userSpaceOnUse">
    <stop offset="0.55" stop-color="{NODE_RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{NODE_RIM}" stop-opacity="0.2"/>
  </radialGradient>
  <linearGradient id="fade" x1="0" y1="600" x2="0" y2="745" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#000"/>
  </linearGradient>
  <mask id="bust" maskUnits="userSpaceOnUse" x="-20" y="0" width="840" height="800">
    <rect x="-20" y="0" width="840" height="800" fill="url(#fade)"/>
  </mask>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Scribbled head speaking a causal graph</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<g id="head" fill="{INK}" stroke="none" mask="url(#bust)">',
        *head_strokes(),
        *outline_strokes(),
        "</g>",
        '<g id="speech" opacity="0.85">',
        *spray(),
        "</g>",
        '<g id="graph">',
        *graph(),
        "</g>",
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
