#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: a pencil tangle that splits into
two trails of scattered marks. Each trail runs through one of two identical marker nodes,
and the trails rejoin in a single warm answer circle.

Writes portrait.svg next to this file (plain SVG paths, circles and ellipses plus one
radial gradient for the accent wash; no embedded raster, no filters, no text) and exports
it with rsvg-convert to the article's image, images/encrypted_inference.jpg (800 x 800).
The geometry is designed below rather than measured from a reference, so there is no
shape_data.py.

Needs numpy and Pillow (the cross_city_media_spillovers conda env has them) plus
rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/encrypted_inference/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "encrypted_inference.jpg"  # the article's image:
W = H = 800

# Site palette: design tokens from styles.css :root (cetagostini.github.io)
TOKENS = {
    "bg": "#FDF6ED",
    "green": "#778873",
    "brown": "#DCCFC0",
    "brown-strong": "#6B5A48",
}
BG = TOKENS["bg"]
INK = TOKENS["green"]  # pencil, marks and marker nodes (opacity varies per stroke)
WARM = TOKENS["brown-strong"]  # tan dust among the marks, faint rim of the accent wash
ACCENT = TOKENS["brown"]  # the answer circle: the one accent

# Designed geometry on the 800 x 800 canvas
BALL = (212.0, 399.0, 128.0, 122.0)  # the private tangle: centre and radii
NODE_R = 23.0
NODES = ((452.0, 200.0), (452.0, 598.0))  # the two workers share one hand-drawn outline
ANSWER = (668.0, 399.0, 34.0)  # where the client adds the two returns
TRAILS = (  # waypoints from inside the tangle, through a node, into the answer
    ((250, 374), (326, 316), (384, 236), NODES[0], (552, 214), (632, 302), ANSWER[:2]),
    ((250, 424), (326, 482), (384, 562), NODES[1], (552, 584), (632, 496), ANSWER[:2]),
)
WIND = ((30.0, -24.0), (-26.0, 30.0))  # S-bend of each trail before and after its node (px)

STEP = 2.5  # pencil tracing step (px)
GATE = 20.0  # half-width of the opening where a trail leaves the tangle (px)
N_STROKES = 44
N_LOOPS = 5
N_THREADS = 12  # per trail

rng = np.random.default_rng(11)


# ----------------------------------------------------------------- geometry utils
def num(t):
    """Tenths of a pixel -> shortest SVG number."""
    s = f"{t / 10:.1f}".rstrip("0").rstrip(".")
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


def path_d(pts, close=False):
    """Absolute start, then relative steps rounded to 0.1 px (about half the bytes of absolute)."""
    q = np.rint(np.asarray(pts, float) * 10).astype(int)
    toks = [num(v) for v in np.diff(q, axis=0).ravel()]
    rel = "".join(t if i == 0 or t[0] == "-" else " " + t for i, t in enumerate(toks))
    return f"M{num(q[0, 0])} {num(q[0, 1])}l{rel}" + ("z" if close else "")


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-9, 1, n)


def normals(pts):
    t = unit(np.gradient(pts, axis=0))
    return np.c_[-t[:, 1], t[:, 0]]


def resample(pts, step):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, seg[-1], step)
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def smooth(pts, sigma):
    r = max(int(3 * sigma), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    pad = np.pad(pts, ((r, r), (0, 0)), mode="edge")
    return np.c_[np.convolve(pad[:, 0], k / k.sum(), "valid"), np.convolve(pad[:, 1], k / k.sum(), "valid")]


def spline(way, n=48):
    """Centripetal Catmull-Rom curve through the waypoints."""
    P = np.asarray(way, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for p0, p1, p2, p3 in zip(P, P[1:], P[2:], P[3:]):
        t1 = np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        a1 = (t1 - t) / t1 * p0 + t / t1 * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / t2 * a1 + t / t2 * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack([*out, P[-2]])


def ribbon(pts, w0, taper=(0.15, 0.2), press_amp=0.2, w_min=0.25):
    """Closed outline of a pencil stroke: tapered ends, slow pressure wobble."""
    pts = resample(pts, 3.0)
    s = np.linspace(0, 1, len(pts))
    ta, tb = taper
    tap = np.clip(np.minimum(s / ta, (1 - s) / tb), 0, 1) ** 0.65
    press = 1 + press_amp * np.sin(2 * np.pi * (s * rng.uniform(0.5, 1.6) + rng.uniform()))
    half = (w0 * tap * press + w_min)[:, None] / 2
    nrm = normals(pts)
    return path_d(np.vstack([pts + nrm * half, (pts - nrm * half)[::-1]]), close=True)


def pencil_style():
    """(opacity, width): dark, mid and light weights in 40/40/20 shares."""
    r = rng.random()
    if r < 0.4:
        return rng.uniform(0.58, 0.8), rng.uniform(1.5, 2.0)
    if r < 0.8:
        return rng.uniform(0.36, 0.52), rng.uniform(1.1, 1.5)
    return rng.uniform(0.2, 0.32), rng.uniform(0.8, 1.1)


# ----------------------------------------------------------------- the tangle
def rim(p):
    """Distance from p to the tangle's rim, positive inside: an ellipse with a slow wobble."""
    cx, cy, rx, ry = BALL
    u, v = (p[0] - cx) / rx, (p[1] - cy) / ry
    th = math.atan2(v, u)
    edge = 1 + 0.06 * math.sin(2 * th + 0.6) + 0.04 * math.sin(3 * th + 2.2) + 0.025 * math.sin(5 * th + 1.0)
    return (1 - math.hypot(u, v) / edge) * min(rx, ry)


def inward(p):
    g = np.array([rim(p + (1, 0)) - rim(p - (1, 0)), rim(p + (0, 1)) - rim(p - (0, 1))])
    n = np.linalg.norm(g)
    return g / n if n > 1e-9 else np.zeros(2)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def nearest(P, q, lo, hi):
    return lo + int(np.argmin(np.linalg.norm(P[lo:hi] - q, axis=1)))


def trace(p, ang, length, k_sd, k_len, k_bias, wall, trails):
    """Pencil line: smoothly wandering curvature that bends back in a hairpin once it comes
    within `wall` px of the tangle's rim, unless it reaches a gate heading out. Then the
    trail draws it out, keeping and slowly widening its lane, and it stops a random
    distance before the node."""
    pts = [np.asarray(p, float)]
    rho = math.exp(-STEP / k_len)
    kap = rng.normal(0, k_sd)
    turn, r_turn = 0, rng.uniform(0.5, 0.8) * wall  # hairpin direction and radius
    held = None  # (P, N, i_gate, lane, fray, stop, j) once a gate has caught the line
    for _ in range(int(length / STEP)):
        q = pts[-1]
        kap = rho * kap + math.sqrt(1 - rho * rho) * rng.normal(0, k_sd)
        ang += (kap + k_bias) * STEP
        d = np.array([math.cos(ang), math.sin(ang)])
        if held is None:
            for P, N, i_gate, i_node in trails:
                j = nearest(P, q, i_gate - 45, i_gate + 4)
                lane = (q - P[j]) @ N[j]
                if j > i_gate - 45 and abs(lane) < GATE and d @ (N[j, 1], -N[j, 0]) > 0.45:
                    stop = i_gate + rng.uniform(30, 0.62 * (i_node - i_gate))
                    held = (P, N, i_gate, lane, rng.normal(0, 0.08), stop, j)
            dist, n_in = rim(q), inward(q)
            if dist < -30:
                break
            if held is None and not turn and dist < wall and d @ n_in < 0.2:
                turn = 1 if d[0] * n_in[1] - d[1] * n_in[0] > 0 else -1
            if turn:
                ang += turn * STEP / r_turn
                d = np.array([math.cos(ang), math.sin(ang)])
                turn = 0 if d @ n_in > 0.5 else turn
        if held is not None:
            P, N, i_gate, lane, fray, stop, j = held
            j = nearest(P, q, j, j + 20)
            if j >= stop:
                break
            k = j + 12
            past = max(k - i_gate, 0)
            aim = P[k] + N[k] * (lane * (1 + 0.004 * past) + fray * past) - q
            ang += wrap(math.atan2(aim[1], aim[0]) - ang) * 0.22
            d = np.array([math.cos(ang), math.sin(ang)])
            held = (*held[:6], j)
        pts.append(q + d * STEP)
    return np.array(pts)


def inside_point(margin):
    cx, cy, rx, ry = BALL
    while True:
        p = np.array([cx + rng.uniform(-rx, rx), cy + rng.uniform(-ry, ry)])
        if rim(p) > margin:
            return p


def loop():
    """Hand-scribbled loop: an ellipse drawn 1-1.6 times with drifting radius."""
    while True:
        ra = rng.uniform(30, 70)
        c = inside_point(ra * 0.7)
        rb = ra * rng.uniform(0.55, 0.95)
        rot = rng.uniform(0, math.pi)
        turns = rng.uniform(0.9, 1.6)
        th = np.linspace(0, 2 * math.pi * turns, int(2 * math.pi * turns * ra / STEP)) + rng.uniform(0, 6.3)
        grow = 1 + rng.uniform(-0.25, 0.25) * np.linspace(0, 1, len(th))
        wob = 1 + 0.09 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.05 * np.sin(5 * th + rng.uniform(0, 6.3))
        ex, ey = ra * np.cos(th) * grow * wob, rb * np.sin(th) * grow * wob
        pts = c + np.c_[ex * math.cos(rot) - ey * math.sin(rot), ex * math.sin(rot) + ey * math.cos(rot)]
        if min(rim(q) for q in pts[::3]) >= 3:
            return pts


def tangle(trails):
    """Wandering lines and loops inside the tangle, plus lines aimed at each gate so that
    enough of them are drawn out along the two trails."""
    strokes = []
    for _ in range(N_STROKES):
        pts = trace(inside_point(4), rng.uniform(0, 2 * math.pi), rng.uniform(200, 480),
                    k_sd=rng.uniform(1 / 150, 1 / 50), k_len=rng.uniform(60, 200), k_bias=rng.normal(0, 1 / 300),
                    wall=rng.uniform(16, 40), trails=trails)
        strokes.append((*pencil_style(), smooth(pts, 2.5)))
    for P, _, i_gate, _ in trails:
        for _ in range(N_THREADS):
            p = inside_point(10)
            aim = P[i_gate] - p
            pts = trace(p, math.atan2(aim[1], aim[0]) + rng.normal(0, 0.45), rng.uniform(380, 520),
                        k_sd=rng.uniform(1 / 220, 1 / 90), k_len=rng.uniform(60, 160), k_bias=0.0,
                        wall=rng.uniform(16, 40), trails=trails)
            strokes.append((*pencil_style(), smooth(pts, 2.5)))
    strokes += [(*pencil_style(), loop()) for _ in range(N_LOOPS)]
    return strokes


# ----------------------------------------------------------------- trails
def trail(way, wind):
    """Trail centreline sampled every 1 px, with an S-bend on each side of its node."""
    P = resample(spline(way), 1.0)
    node = np.asarray(way[3], float)
    i_gate = next(i for i, p in enumerate(P) if rim(p) < 0)
    i_node = int(np.argmin(np.linalg.norm(P - node, axis=1)))
    off = np.zeros(len(P))
    for (a, b), amp in zip(((i_gate + 50, i_node), (i_node, len(P) - 1)), wind):
        t = np.linspace(0, 1, b - a)
        off[a:b] = amp * np.sin(2 * np.pi * t) * np.sin(np.pi * t)
    P = resample(P + normals(P) * off[:, None], 1.0)
    i_gate = next(i for i, p in enumerate(P) if rim(p) < 0)
    i_node = int(np.argmin(np.linalg.norm(P - node, axis=1)))
    return P, normals(P), i_gate, i_node


def mark_svg(c, ang, kind, length, width, col, alpha):
    """One particle; its group supplies fill="none" and round caps."""
    x, y = c
    if kind == "ring":
        rx, ry = max(length / 2.55, 2.6), max(width / 2.4, 1.6)
        return (f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" stroke="{col}" '
                f'stroke-opacity="{alpha:.2f}" stroke-width="1.4" transform="rotate({ang:.0f} {x:.1f} {y:.1f})"/>')
    if kind == "speck":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{width / 2:.1f}" fill="{col}" fill-opacity="{alpha:.2f}"/>'
    r = math.radians(ang)
    half = max(length - width, 0.6) / 2
    dx, dy = half * math.cos(r), half * math.sin(r)
    return (f'<path d="M{x - dx:.1f} {y - dy:.1f}l{2 * dx:.1f} {2 * dy:.1f}" stroke="{col}" '
            f'stroke-opacity="{alpha:.2f}" stroke-width="{width:.1f}"/>')


def marks(P, N, i_gate, i_node, placed):
    """Scattered dashes, rings and specks along a trail, clear of its node and the answer."""
    svg = []
    T = np.c_[N[:, 1], -N[:, 0]]
    fx, fy, fr = ANSWER
    i_end = int(np.argmin(np.linalg.norm(P - (fx, fy), axis=1)))
    for k, (a, b) in enumerate(((i_gate + 4, i_node - NODE_R - 10), (i_node + NODE_R + 10, i_end - fr - 9))):
        for _ in range(int((b - a) * 2.0)):
            s = rng.uniform(a, b)
            t = (s - a) / (b - a)
            if k == 0:  # dense where the threads break up, funnelling into the node
                lam = 0.62 * (1 - t) ** 1.2 + 0.26 + 0.3 * math.exp(-(((1 - t) / 0.12) ** 2))
            else:  # out of the node, gathering again at the answer
                lam = 0.34 + 0.25 * math.exp(-((t / 0.12) ** 2)) + 0.3 * math.exp(-(((1 - t) / 0.18) ** 2))
            if rng.random() > lam:
                continue
            sig = 7 + 9 * math.sin(math.pi * t ** 0.85) if k == 0 else 5 + 9 * math.sin(math.pi * t)
            off = float(np.clip(rng.normal(0, sig), -2.2 * sig, 2.2 * sig))
            i = int(s)
            c = P[i] + N[i] * off
            crowded = any(np.hypot(*(c - q)) < 6.0 for q in placed)
            in_node = any(np.hypot(*(c - n)) < NODE_R + 9 for n in NODES)  # 9 px gap, as for arrows
            if crowded or in_node or rim(c) > -2 or np.hypot(c[0] - fx, c[1] - fy) < fr + 8:
                continue
            placed.append(c)
            r = rng.random()
            if k == 0:
                kind = "ring" if r < 0.03 + 0.15 * t else "speck" if r < 0.09 + 0.35 * t else "dash"
                length = float(np.clip(8 + 12 * (1 - t) ** 2 + rng.normal(0, 2), 4, 20))
                warm = rng.random() < 0.12
            else:
                kind = "ring" if r < 0.16 else "speck" if r < 0.42 else "dash"
                length = float(np.clip(4 + 7 * (1 - t) + rng.normal(0, 1.5), 3, 12))
                warm = rng.random() < 0.12 + 0.22 * t
            r = rng.random()
            alpha = rng.uniform(0.7, 1.0) if r < 0.5 else rng.uniform(0.45, 0.65) if r < 0.85 else rng.uniform(0.22, 0.35)
            alpha *= math.exp(-0.2 * (off / sig) ** 2) * (0.6 if warm else 1.0)  # tan dust stays at 15-60%
            alpha = max(alpha, 0.15)
            width = rng.uniform(1.5, 4.0) if kind == "speck" else rng.uniform(1.8, 3.4)
            ang = math.degrees(math.atan2(T[i, 1], T[i, 0])) + rng.normal(0, 9)
            svg.append(mark_svg(c, ang, kind, length, width, WARM if warm else INK, alpha))
    return svg


# ----------------------------------------------------------------- nodes and answer
def hand_circle(r):
    """Marker circle around the origin: slightly uneven radius, start and end overlap a touch."""
    th = np.linspace(0, 2 * np.pi + 0.18, 120) + rng.uniform(0, 2 * np.pi)
    rr = r * (1 + 0.012 * np.sin(2 * th + rng.uniform(0, 6)) + 0.006 * np.sin(3 * th))
    return np.c_[rr * np.cos(th), rr * np.sin(th)]


def nodes():
    ring = hand_circle(NODE_R)  # drawn once, placed twice: identical public weights
    return [f'<path d="{path_d(ring + c)}"/>' for c in NODES]


# ----------------------------------------------------------------- assemble
def build():
    fx, fy, fr = ANSWER
    trails = [trail(way, wind) for way, wind in zip(TRAILS, WIND)]
    pencil, dots, placed = tangle(trails), [], []
    for P, N, i_gate, i_node in trails:
        dots += marks(P, N, i_gate, i_node, placed)
    pencil.sort(key=lambda s: s[0])  # light strokes first, dark ones on top
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>Pencil tangle splitting into two trails of marks that pass through matching circles and "
        "rejoin in one warm circle</title>",
        f'<defs><radialGradient id="wash" cx="{fx}" cy="{fy}" r="{fr}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0.55" stop-color="{WARM}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{WARM}" stop-opacity="0.26"/></radialGradient></defs>',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<g id="tangle" fill="{INK}">',
        *(f'<path d="{ribbon(pts, w)}" fill-opacity="{a:.2f}"/>' for a, w, pts in pencil),
        "</g>",
        '<g id="marks" opacity="0.9" fill="none" stroke-linecap="round">', *dots, "</g>",
        f'<g id="nodes" fill="none" stroke="{INK}" stroke-width="2.9" stroke-linecap="round">', *nodes(), "</g>",
        f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="{ACCENT}"/>',
        f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="url(#wash)"/>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def main():
    SVG.write_text(build())
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "portrait.png"
        subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H), "-o", str(png), str(SVG)], check=True)
        Image.open(png).convert("RGB").save(IMAGE, quality=93, subsampling=0, optimize=True, progressive=True)
    print(SVG, f"{SVG.stat().st_size / 1024:.0f} KiB ->", IMAGE)


if __name__ == "__main__":
    main()
