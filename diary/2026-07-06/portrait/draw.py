#!/usr/bin/env python3
"""Diary portrait for 2026-07-06 ("merlin vieira saar"), drawn as a vector in the site
palette: a lightning bolt woven from wandering pencil strands, the spark that gave an old
laptop a second life.

Solid and dashed strands fill a lightning-bolt silhouette, dense in the core and loose at
the edges; short sparks ending in small hollow nodes stray past the outline, a few darker
strands carry chevron arrows and pass through four larger brown-washed hub nodes, and
three soft brown dabs sit underneath. Nothing is traced: every strand is a seeded random
walk (smoothly wandering curvature plus a bounded hand tremor), pulled toward an
orientation field that follows the bolt's zig-zag (plus slow noise) and turned back before
it leaves the outline. The outline, the field's skeleton and the hand-placed marks live
in shape_data.py.

Writes portrait.svg next to this file (plain SVG shapes: a background rect, paths,
circles, one radial gradient; no embedded raster, no filters, no text) and exports it with
rsvg-convert to the diary entry's image, images/merlinv0.001.jpg (800 x 800). Seeded:
rerunning gives byte-identical files.

Needs numpy, scipy, matplotlib and Pillow (the cross_city_media_spillovers conda env has
them) plus rsvg-convert:

    conda run -n cross_city_media_spillovers python diary/2026-07-06/portrait/draw.py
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

from shape_data import BOLT, CURRENTS, HUBS, SPINE, SPINE_SIGMA, TIPS, WASHES

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = ROOT / "images" / "merlinv0.001.jpg"  # the diary entry's image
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
INK = TOKENS["green"]  # strands, rings, arrows (opacity varies per stroke)
GHOST = TOKENS["green-soft"]  # dashed strands
GHOST_DARK = TOKENS["ink-muted"]  # the odd darker dashed strand
WASH = TOKENS["brown"]  # dabs and hub fills
WASH_RIM = TOKENS["brown-strong"]  # faint watercolour edge on those washes, pencil specks

STEP = 2.5  # px per random-walk step
OUT_STEP = 3.0  # px between path points in the SVG
SLACK = 12  # px strands may overshoot the outline before they end
N_STRANDS = 82  # wandering strands filling the bolt
DASHED = 0.4  # share of strands drawn as dashed ghost lines: the ones lying furthest out
N_SPARKS = 36  # short strands poking out past the outline
N_LOOPS = 3  # dashed loops in the outer zone
K_MAX = 1 / 32  # rad/px, tightest a strand curls (no eye-like little circles)
NOISE_AMP = 0.45  # rad, slow wobble laid over the skeleton's directions
CELL = 16  # px, coverage lattice used to spread the strands

rng = np.random.default_rng(2026)
BOLT_XY = np.asarray(BOLT, float)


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


def ribbon(pts, w0, taper=(0.08, 0.12), press_amp=0.18, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    n = len(pts)
    s = np.linspace(0, 1, n)
    ta, tb = taper
    tap = np.clip(np.minimum(s / ta, (1 - s) / tb), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    w = (w0 * tap * press + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * w, (pts - nrm * w)[::-1]]), close=True)


def resample(pts, step):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.r_[np.arange(0, seg[-1], step), seg[-1]]
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def smooth(pts, sigma):
    return np.c_[gaussian_filter1d(pts[:, 0], sigma, mode="nearest"),
                 gaussian_filter1d(pts[:, 1], sigma, mode="nearest")]


def catmull_rom(way, step=1.5):
    p = np.asarray(way, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t = np.linspace(0, 1, max(int(np.linalg.norm(p2 - p1) / step), 2), endpoint=False)[:, None]
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                          + (3 * p1 - p0 - 3 * p2 + p3) * t**3))
    return np.vstack([*out, p[-2]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def chevron(tip, back_dir, size=10.5, spread=math.radians(37)):
    u = unit(np.asarray(back_dir, float))
    arms = []
    for sgn in (-1, 1):
        c, s = math.cos(sgn * spread), math.sin(sgn * spread)
        arms.append(tip + size * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c]))
    return f"M{f1(arms[0][0])} {f1(arms[0][1])}L{f1(tip[0])} {f1(tip[1])}L{f1(arms[1][0])} {f1(arms[1][1])}"


def hand_circle(cx, cy, r):
    """Marker circle: slightly uneven radius, start/end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.18, 72) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.02 * np.sin(2 * th + rng.uniform(0, 6)) + 0.01 * np.sin(3 * th))
    return path_d(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)])


# ----------------------------------------------------------------- bolt fields
yy, xx = np.mgrid[0:H, 0:W]
PX, PY = xx + 0.5, yy + 0.5
MASK = MPath(BOLT_XY).contains_points(np.c_[PX.ravel(), PY.ravel()]).reshape(H, W)
SDF = ndi.distance_transform_edt(MASK) - ndi.distance_transform_edt(~MASK)  # px, + inside
ROOM = SDF + SLACK  # strands live where this is positive
GY, GX = np.gradient(ndi.gaussian_filter(SDF, 4))
# how roomy the bolt is around a point (1 in the blocks, ~0.2 near the tip): in narrow
# parts strands wander less and follow the field harder, so the spike runs into its tip
ROOMY = np.clip(ndi.maximum_filter(np.clip(SDF, 0, None), size=61) / 50, 0.2, 1)


def seg_dist(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ab = b - a
    t = np.clip(((PX - a[0]) * ab[0] + (PY - a[1]) * ab[1]) / (ab @ ab), 0, 1)
    return np.hypot(PX - a[0] - t * ab[0], PY - a[1] - t * ab[1])


def flow_field():
    """Doubled-angle line field: each leg of the skeleton votes for its direction (the
    last leg for the direction to the tip), weighted by distance; slow noise on top."""
    c2, s2, wsum = np.zeros((H, W)), np.zeros((H, W)), np.zeros((H, W))
    tip = np.asarray(SPINE[-1][1])
    for k, (a, b) in enumerate(SPINE):
        w = np.exp(-0.5 * (seg_dist(a, b) / SPINE_SIGMA) ** 2)
        if k == len(SPINE) - 1:
            th = np.arctan2(tip[1] - PY, tip[0] - PX)
        else:
            th = np.full((H, W), math.atan2(b[1] - a[1], b[0] - a[0]))
        c2 += w * np.cos(2 * th)
        s2 += w * np.sin(2 * th)
        wsum += w
    coh = np.hypot(c2, s2) / np.maximum(wsum, 1e-9)
    noise = ndi.gaussian_filter(rng.normal(size=(H // 8, W // 8)), 4)
    th = 0.5 * np.arctan2(s2, c2) + NOISE_AMP * ndi.zoom(noise / noise.std(), 8, order=3)
    return coh * np.cos(2 * th), coh * np.sin(2 * th)


FC, FS = flow_field()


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


def field_angle(x, y, ang):
    """Field direction at (x, y) on the side of `ang`, and how coherent the field is there."""
    c2, s2 = samp(FC, x, y), samp(FS, x, y)
    phi = 0.5 * math.atan2(s2, c2)
    if math.cos(phi - ang) < 0:
        phi += math.pi
    return phi, math.hypot(c2, s2)


# ----------------------------------------------------------------- strand walkers
def trace(p, ang, length, k_sd, k_len, gain, wall, bounce=1.6, tremor=(0.0, 10.0)):
    """Pencil strand: a heading that drifts with smoothly wandering curvature, is pulled
    toward the flow field and curves back as it nears the outline (bounce=1 glides along
    it, 2 turns back), plus a bounded hand tremor on top (sd in rad, correlation length in
    px), so the line kinks without curling into tight loops. Ends where it strays past
    the slack."""
    pts = [np.asarray(p, float)]
    rho = math.exp(-STEP / k_len)
    kap = rng.normal(0, k_sd)
    w_sd, w_len = tremor
    rho_w = math.exp(-STEP / w_len)
    wig = rng.normal(0, w_sd)
    for _ in range(int(length / STEP)):
        x, y = pts[-1]
        roomy = samp(ROOMY, x, y)
        kap = rho * kap + math.sqrt(1 - rho * rho) * rng.normal(0, k_sd)
        ang += min(max(kap, -K_MAX), K_MAX) * roomy * STEP
        phi, coh = field_angle(x, y, ang)
        ang += wrap(phi - ang) * gain * (4 - 3 * roomy) * coh
        d = np.array([math.cos(ang), math.sin(ang)])
        dist, n_in = samp(ROOM, x, y), inward(x, y)
        out = d @ n_in
        if dist < wall and out < 0 and roomy > 0.3:  # in the tip: run out rather than U-turn
            back = d - bounce * out * n_in
            ang += wrap(math.atan2(back[1], back[0]) - ang) * 0.35 * (1 - dist / wall) ** 1.5
        wig = rho_w * wig + math.sqrt(1 - rho_w * rho_w) * rng.normal(0, w_sd * roomy)
        q = pts[-1] + STEP * np.array([math.cos(ang + wig), math.sin(ang + wig)])
        if samp(ROOM, *q) < 0:
            break
        pts.append(q)
    return np.array(pts)


def walk(p, ang, length, k_sd, k_len):
    """Free strand (no outline): the same wandering curvature, nothing else."""
    pts = [np.asarray(p, float)]
    rho = math.exp(-STEP / k_len)
    kap = rng.normal(0, k_sd)
    for _ in range(int(length / STEP)):
        kap = rho * kap + math.sqrt(1 - rho * rho) * rng.normal(0, k_sd)
        ang += kap * STEP
        pts.append(pts[-1] + STEP * np.array([math.cos(ang), math.sin(ang)]))
    return np.array(pts)


def pencil_style(dark=0.45):
    """(width, opacity) of a solid strand: dark with probability `dark`, else mostly mid, a few faint."""
    r = rng.random()
    if r < dark:
        return rng.uniform(1.5, 2.0), rng.uniform(0.8, 1.0)
    if r < dark + (1 - dark) * 0.75:
        return rng.uniform(1.1, 1.4), rng.uniform(0.48, 0.64)
    return rng.uniform(0.9, 1.1), rng.uniform(0.28, 0.38)


def ghost_style():
    """(colour, width, opacity) of a dashed strand."""
    if rng.random() < 0.7:
        return GHOST, rng.uniform(1.4, 1.8), rng.uniform(0.85, 1.0)
    return GHOST_DARK, rng.uniform(1.1, 1.4), rng.uniform(0.4, 0.55)


# ----------------------------------------------------------------- generate
def strands():
    """Streamlines through the least covered spots, both ways from the seed, so the core
    fills first and the edges stay loose. Returns smoothed point arrays."""
    ny, nx = H // CELL + 1, W // CELL + 1
    cy, cx = np.mgrid[0:ny, 0:nx] * CELL
    want = np.clip(SDF[np.minimum(cy, H - 1), np.minimum(cx, W - 1)] / 30, 0, 1) ** 1.5
    cov = np.zeros_like(want)
    core = np.argwhere(SDF > 5)[:, ::-1].astype(float) + 0.5
    out = []
    while len(out) < N_STRANDS:
        cand = core[rng.integers(len(core), size=14)]
        cell = np.rint(cand / CELL).astype(int)
        p = cand[np.argmin(cov[cell[:, 1], cell[:, 0]] / (want[cell[:, 1], cell[:, 0]] + 0.1))]
        ang, _ = field_angle(*p, rng.uniform(0, 2 * math.pi))
        ang += rng.normal(0, 0.3)
        kw = dict(k_sd=rng.uniform(1 / 55, 1 / 30), k_len=rng.uniform(12, 36), gain=rng.uniform(0.025, 0.06),
                  wall=rng.uniform(12, 34), bounce=rng.uniform(1.5, 2.2),
                  tremor=(rng.uniform(0.2, 0.45), rng.uniform(8, 20)))
        length = rng.uniform(120, 380)
        split = rng.uniform(0.3, 0.7)
        fwd = trace(p, ang, length * split, **kw)
        bwd = trace(p, ang + math.pi, length * (1 - split), **kw)
        pts = np.vstack([bwd[::-1], fwd[1:]])
        if len(pts) < 16:
            continue
        for x, y in pts[::4]:
            cov[min(max(round(y / CELL), 0), ny - 1), min(max(round(x / CELL), 0), nx - 1)] += 0.5
        out.append(smooth(pts, 2.0))
    return out


def bundles():
    """A few straighter strands leaving each sharp corner, so prongs and tip read crisp."""
    out = []
    n = len(BOLT_XY)
    for i, count, (l0, l1) in TIPS:
        a, prev, nxt = BOLT_XY[i], BOLT_XY[i - 1], BOLT_XY[(i + 1) % n]
        bis = unit(unit(prev - a) + unit(nxt - a))
        for _ in range(count):
            start = a + bis * rng.uniform(3, 14) + np.array([-bis[1], bis[0]]) * rng.normal(0, 1.5)
            ang = math.atan2(bis[1], bis[0]) + rng.normal(0, 0.12)
            pts = trace(start, ang, rng.uniform(l0, l1), k_sd=rng.uniform(1 / 150, 1 / 70),
                        k_len=rng.uniform(30, 90), gain=rng.uniform(0.04, 0.1), wall=rng.uniform(10, 20))
            if len(pts) >= 16:
                out.append(smooth(pts, 2.0))
    return out


def loops():
    """Dashed loops in the outer zone: an ellipse along the local flow, drawn 0.9-1.4
    times, drifting; kept off the hubs and dabs so none reads as an eye."""
    out = []
    zone = np.argwhere((SDF > 16) & (SDF < 36))[:, ::-1].astype(float) + 0.5
    keep_off = [(x, y) for x, y, _ in HUBS] + [(x, y) for x, y, *_ in WASHES]
    while len(out) < N_LOOPS:
        c = zone[rng.integers(len(zone))]
        if min(math.hypot(c[0] - x, c[1] - y) for x, y in keep_off) < 60:
            continue
        ra = rng.uniform(26, 48)
        rb = ra * rng.uniform(0.3, 0.45)
        rot, _ = field_angle(*c, 0.0)
        turns = rng.uniform(0.9, 1.4)
        th = np.linspace(0, 2 * math.pi * turns, int(2 * math.pi * turns * ra / STEP)) + rng.uniform(0, 6.3)
        grow = 1 + rng.uniform(-0.2, 0.2) * np.linspace(0, 1, len(th))
        wob = 1 + 0.08 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.05 * np.sin(5 * th + rng.uniform(0, 6.3))
        ex, ey = ra * np.cos(th) * grow * wob, rb * np.sin(th) * grow * wob
        pts = c + np.c_[ex * math.cos(rot) - ey * math.sin(rot), ex * math.sin(rot) + ey * math.cos(rot)]
        if min(samp(SDF, x, y) for x, y in pts[::3]) >= -6:
            out.append(pts)
    return out


def sparks():
    """Short strands leaving the outline, each ending in a mark."""
    ring = resample(np.vstack([BOLT_XY, BOLT_XY[:1]]), 1.0)
    out = []
    while len(out) < N_SPARKS:
        e = ring[rng.integers(len(ring))]
        n_in = inward(*e)
        start = e + n_in * rng.uniform(2, 12)
        ang = math.atan2(-n_in[1], -n_in[0]) + rng.normal(0, 0.55)
        pts = walk(start, ang, rng.uniform(14, 42), k_sd=rng.uniform(1 / 60, 1 / 25), k_len=rng.uniform(15, 40))
        if samp(SDF, *pts[-1]) < -3:
            out.append(smooth(pts, 1.5))
    return out


def current(way):
    """Emphasized strand: a spline through the waypoints with a little hand wobble that
    fades out toward both ends."""
    pts = resample(catmull_rom(way), 1.5)
    nrm = normals(pts)
    s = np.linspace(0, 1, len(pts))
    sig = 14.0  # samples; scaled so the wobble's sd is ~2.2 px
    off = gaussian_filter1d(rng.normal(0, 1, len(pts)), sig) * math.sqrt(2 * math.sqrt(math.pi) * sig) * 2.2
    return pts + nrm * (off * np.clip(np.minimum(s, 1 - s) / 0.15, 0, 1))[:, None]


def blob(cx, cy, rx, ry, rot, scale=1.0):
    th = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    rr = scale * (1 + 0.08 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.05 * np.sin(3 * th + rng.uniform(0, 6.3))
                  + 0.03 * np.sin(5 * th + rng.uniform(0, 6.3)))
    ex, ey = rx * rr * np.cos(th), ry * rr * np.sin(th)
    r = math.radians(rot)
    return path_d(np.c_[cx + ex * math.cos(r) - ey * math.sin(r), cy + ex * math.sin(r) + ey * math.cos(r)], close=True)


# ----------------------------------------------------------------- marks
class Marks:
    """Small end marks (hollow node, dot, tiny arrow), kept apart from each other and the hubs."""

    def __init__(self):
        self.taken = [(x, y, r + 9) for x, y, r in HUBS]
        self.svg = []

    def free(self, p, r):
        return all(math.hypot(p[0] - x, p[1] - y) > r + rr for x, y, rr in self.taken)

    def add(self, pts, kind, at=-1):
        end = pts[at]
        back = pts[max(len(pts) - 6, 0)] - pts[-1]
        if not self.free(end, 6):
            return
        self.taken.append((end[0], end[1], 6))
        if kind == "node":
            r = rng.uniform(2.8, 4.0)
            self.svg.append(f'<circle cx="{f1(end[0])}" cy="{f1(end[1])}" r="{r:.1f}" fill="{BG}" stroke="{INK}" '
                            f'stroke-opacity="{rng.uniform(0.7, 0.95):.2f}" stroke-width="1.4"/>')
        elif kind == "dot":
            self.svg.append(f'<circle cx="{f1(end[0])}" cy="{f1(end[1])}" r="{rng.uniform(1.4, 2.1):.1f}" '
                            f'fill="{INK}" fill-opacity="{rng.uniform(0.65, 0.9):.2f}"/>')
        else:
            self.svg.append(f'<path d="{chevron(end, back, size=rng.uniform(5.5, 7.0))}" fill="none" stroke="{INK}" '
                            f'stroke-opacity="0.85" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>')


def end_kind(p_node, p_dot, p_arrow):
    r = rng.random()
    if r < p_node:
        return "node"
    if r < p_node + p_dot:
        return "dot"
    if r < p_node + p_dot + p_arrow:
        return "arrow"
    return None


def dash_pattern():
    vals = [v for _ in range(4) for v in (rng.uniform(4.5, 8.0), rng.uniform(3.4, 5.6))]
    return " ".join(f"{v:.1f}" for v in vals), rng.uniform(0, 12)


# ----------------------------------------------------------------- assemble
def build():
    main, corner, rings, spurs = strands(), bundles(), loops(), sparks()
    flows = [(current(way), head) for way, head in CURRENTS]
    marks = Marks()

    # how deep in the bolt each strand lies (with a little noise): the outer ones become
    # dashed ghosts, the deepest ones the darkest pencil
    depth = np.array([np.median([samp(SDF, x, y) for x, y in pts[::5]]) for pts in main])
    rank = np.argsort(np.argsort(depth + rng.normal(0, 8, len(main)))) / len(main)
    ghost, solid = [], []
    for i, pts in enumerate(main):
        out = resample(pts, OUT_STEP)
        if rank[i] < DASHED:
            col, w, a = ghost_style()
            dash, off = dash_pattern()
            ghost.append(f'<path d="{path_d(out)}" stroke="{col}" stroke-opacity="{a:.2f}" stroke-width="{w:.1f}" '
                         f'stroke-dasharray="{dash}" stroke-dashoffset="{off:.1f}"/>')
        else:
            w, a = pencil_style(dark=0.25 + 0.6 * (rank[i] - DASHED) / (1 - DASHED))
            solid.append((a, ribbon(out, w)))
        for end in (out, out[::-1]):  # strands that strayed to the fuzzy edge mostly end in a mark
            kind = end_kind(0.45, 0.12, 0.05) if samp(SDF, *end[-1]) < 4 else end_kind(0.24, 0.07, 0.04)
            if kind:
                marks.add(end, kind)
        if rng.random() < 0.18:  # a bead threaded on the strand
            marks.add(out, "node", at=int(rng.integers(len(out) // 4, 3 * len(out) // 4 + 1)))
    for pts in corner:
        w, a = pencil_style()
        solid.append((a, ribbon(resample(pts, OUT_STEP), w, taper=(0.03, 0.2))))
    for pts in rings:
        dash, off = dash_pattern()
        ghost.append(f'<path d="{path_d(resample(pts, OUT_STEP))}" stroke="{GHOST}" stroke-opacity="0.85" '
                     f'stroke-width="1.3" stroke-dasharray="{dash}" stroke-dashoffset="{off:.1f}"/>')
    for pts in spurs:
        out = resample(pts, OUT_STEP)
        if rng.random() < 0.3:
            dash, off = dash_pattern()
            ghost.append(f'<path d="{path_d(out)}" stroke="{GHOST}" stroke-opacity="0.9" stroke-width="1.3" '
                         f'stroke-dasharray="{dash}" stroke-dashoffset="{off:.1f}"/>')
        else:
            solid.append((rng.uniform(0.45, 0.75), ribbon(out, rng.uniform(1.0, 1.4), taper=(0.2, 0.05))))
        marks.add(out, end_kind(0.6, 0.25, 0.15) or "node")

    washes = []
    for cx, cy, rx, ry, rot in WASHES:
        washes += [f'<path d="{blob(cx, cy, rx, ry, rot)}" fill="{WASH}" fill-opacity="0.95"/>',
                   f'<path d="{blob(cx + 0.8, cy - 0.6, rx, ry, rot, scale=0.72)}" fill="{WASH_RIM}" '
                   f'fill-opacity="0.08"/>',
                   f'<path d="{blob(cx, cy, rx, ry, rot)}" fill="url(#dab)"/>']

    lines = []
    for pts, head in flows:  # a paper halo first, so the currents lift off the tangle
        out = resample(pts, OUT_STEP)
        arrow = chevron(pts[-1], pts[-8] - pts[-1], size=14) if head else None
        for d in filter(None, (path_d(out), arrow)):
            lines.append(f'<path d="{d}" fill="none" stroke="{BG}" stroke-opacity="0.8" stroke-width="6.5" '
                         f'stroke-linecap="round" stroke-linejoin="round"/>')
        lines.append(f'<path d="{ribbon(out, 2.8, taper=(0.06, 0.02), press_amp=0.1)}" fill="{INK}" '
                     f'fill-opacity="0.95"/>')
        if arrow:
            lines.append(f'<path d="{arrow}" fill="none" stroke="{INK}" stroke-opacity="0.95" stroke-width="2.6" '
                         f'stroke-linecap="round" stroke-linejoin="round"/>')

    hubs = []
    for cx, cy, r in HUBS:
        hubs += [f'<circle cx="{cx}" cy="{cy}" r="{r + 2.6:.1f}" fill="{BG}"/>',
                 f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{WASH}"/>',
                 f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="url(#dab)"/>',
                 f'<path d="{hand_circle(cx, cy, r)}" fill="none" stroke="{INK}" stroke-width="2.5" '
                 f'stroke-linecap="round"/>']

    specks = []
    near = np.argwhere((SDF > -30) & (SDF < 14))[:, ::-1]
    for x, y in near[rng.integers(len(near), size=34)]:
        tok = WASH_RIM if rng.random() < 0.6 else INK
        specks.append(f'<circle cx="{x + rng.uniform():.1f}" cy="{y + rng.uniform():.1f}" '
                      f'r="{rng.uniform(0.6, 1.3):.1f}" fill="{tok}" fill-opacity="{rng.uniform(0.25, 0.55):.2f}"/>')

    defs = f"""<defs>
  <radialGradient id="dab" cx="0.42" cy="0.4" r="0.62">
    <stop offset="0.45" stop-color="{WASH_RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{WASH_RIM}" stop-opacity="0.32"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Lightning bolt woven from wandering pencil strands, small nodes and arrows</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="washes">', *washes, "</g>",
        '<g id="ghost" fill="none" stroke-linecap="round" stroke-linejoin="round">', *ghost, "</g>",
        f'<g id="strands" fill="{INK}">',
        *(f'<path d="{d}" fill-opacity="{a:.2f}"/>' for a, d in sorted(solid, key=lambda s: s[0])),
        "</g>",
        '<g id="current">', *lines, "</g>",
        '<g id="marks">', *marks.svg, "</g>",
        '<g id="hubs">', *hubs, "</g>",
        '<g id="specks">', *specks, "</g>",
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
