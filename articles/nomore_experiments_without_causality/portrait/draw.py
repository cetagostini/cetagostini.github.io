#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: Media Mix Model calibration
is useless without causal knowledge.

A boy seen from behind, head tipped back, points up at the one arrow an experiment can
show: a brown-washed node and the node it feeds. The rest of the causal graph hangs
around it as dashed ghost nodes and arrows, half hidden by loose pencil clouds.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, ellipses, clip
paths and one gradient mask; no embedded raster, no filters, no text) and exports it with
rsvg-convert to the article's image, images/nomore_experiments_without_causality.jpg
(800 x 800). The composition is authored, not traced: shape_data.py holds the
hand-placed anchors and parameters, and every wobble comes from a seeded RNG, so reruns
are byte-identical.

Needs numpy, matplotlib and Pillow (the cross_city_media_spillovers conda env has them)
plus rsvg-convert:

    conda run -n cross_city_media_spillovers python articles/nomore_experiments_without_causality/portrait/draw.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image

from shape_data import (
    BACK_L, BACK_R, CHEEK, CLOUD_BULGE, CLOUD_SAG, CLOUDS, COAT, COAT_OPACITY, COAT_SHIFT, CUFF_BOTTOM,
    CUFF_TOP, EAR, EAR_FOLD, EDGES, FADE, FIGURE_PLACE, HAIR, HAIR_WHORL, HAND, HAND_LINES, HOOD,
    HOOD_RIM, HOOD_SEAM, N_HAIR, NECK_L, NECK_R, NODES, SEEN, SHADE, SIGHT, SKIN, SLEEVE_IN,
    SLEEVE_OUT, SPECKS, TUFTS,
)

HERE = Path(__file__).resolve().parent
SVG = HERE / "portrait.svg"  # vector source
IMAGE = HERE.parents[2] / "images" / "nomore_experiments_without_causality.jpg"  # the article's image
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
INK = TOKENS["green"]  # figure, clouds, solid graph (opacity varies per stroke)
WASH = TOKENS["brown"]  # hoodie, skin, seen node
HAIR_WASH = TOKENS["green-soft"]
RIM = TOKENS["brown-strong"]  # watercolour edge on the seen node, specks
GHOST = TOKENS["ink-muted"]  # dashed nodes nobody measured
GHOST_OPACITY = 0.45
GHOST_ARROW = TOKENS["green-soft"]

rng = np.random.default_rng(31)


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


def spline(anchors, closed=False, n=16):
    """Centripetal Catmull-Rom through the anchors: smooth, no cusps or overshoot loops."""
    p = np.asarray(anchors, float)
    p = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for p0, p1, p2, p3 in zip(p, p[1:], p[2:], p[3:]):
        t1 = np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        a1 = ((t1 - t) * p0 + t * p1) / t1
        a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
        a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
        b1 = ((t2 - t) * a1 + t * a2) / t2
        b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
        out.append(((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1))
    out.append(p[1 if closed else -2][None])
    return np.vstack(out)


def bezier(p0, c, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * c + t**2 * p2


def wobble(n, amp, waves=(2, 6)):
    s = np.linspace(0, 1, n)
    return amp * np.sin(2 * np.pi * (s * rng.uniform(*waves) + rng.uniform()))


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


# ----------------------------------------------------------------- pencil strokes
def line(pts, w, a, taper=(0.1, 0.16), press=0.25, shake=0.6):
    pts = resample(pts, 2.0)
    pts = pts + normals(pts) * wobble(len(pts), shake, (1.5, 4))[:, None]
    return f'<path d="{ribbon(pts, w, taper, press)}" fill-opacity="{a:.2f}"/>'


def sketch(anchors, w=2.6, a=0.85, closed=False, echo=0.35, **kw):
    """Ink line through the anchors plus a lighter echo pass, offset and trimmed like a
    line the hand went over twice."""
    pts = spline(anchors, closed)
    if closed:  # overlap the start a little, as a hand closing a loop
        pts = np.vstack([pts, pts[1:6]])
    svg = [line(pts, w, a, **kw)]
    if echo:
        p = resample(pts, 2.0)
        n = len(p)
        i0, i1 = int(rng.uniform(0.05, 0.3) * n), n - int(rng.uniform(0.05, 0.3) * n)
        off = rng.uniform(1.4, 2.8) * (1 if rng.random() < 0.5 else -1)
        q = p[i0:i1] + normals(p[i0:i1]) * (off + wobble(i1 - i0, 0.7, (1, 3)))[:, None]
        svg.append(f'<path d="{ribbon(q, w * 0.45, (0.2, 0.25), 0.3)}" fill-opacity="{a * echo:.2f}"/>')
    return svg


# ----------------------------------------------------------------- the boy
def place(pts):
    """Figure anchors (authored in the boy's own frame) -> canvas."""
    (px, py), k, (dx, dy) = FIGURE_PLACE
    p = np.atleast_2d(np.asarray(pts, float))
    return np.c_[px + k * (p[:, 0] - px) + dx, py + k * (p[:, 1] - py) + dy]


def tufted(anchors, tufts):
    """Closed outline with pointed locks pushed out along the outward normal."""
    pts = resample(spline(anchors, closed=True), 1.5)
    x, y = pts[:, 0], pts[:, 1]
    sign = -1.0 if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) > 0 else 1.0
    out, tan = normals(pts) * sign, unit(np.gradient(pts, axis=0))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    push, lean = np.zeros(len(pts)), np.zeros(len(pts))
    for u, h, hw in tufts:
        prof = np.clip(1 - np.abs(s - u * s[-1]) / hw, 0, 1) ** 1.6
        push += h * prof
        lean += h * prof * rng.uniform(-0.9, 0.9)
    return pts + out * push[:, None] + tan * lean[:, None]


def hair_flow(p, whorl):
    """Unit direction of the hair at p: a swirl at the crown whorl, then outward and down."""
    v = p - whorl
    r = math.hypot(*v) + 1e-6
    radial = v / r
    k = math.exp(-r / 22)
    d = radial * (1 - k) + np.array([-radial[1], radial[0]]) * 1.4 * k + np.array([0.12, 1.0]) * 0.55 * min(r / 70, 1)
    return d / np.linalg.norm(d)


def hair_strokes(outline, whorl):
    """Short strokes following the hair flow, darker toward the nape and the shaded left."""
    region = MPath(outline)
    lo, hi = outline.min(0), outline.max(0)
    seeds = rng.uniform(lo, hi, size=(N_HAIR * 4, 2))
    seeds = seeds[region.contains_points(seeds)][:N_HAIR]
    strokes = []
    for p in seeds:
        pts, turn = [p], 0.0
        for _ in range(int(rng.uniform(8, 22))):
            turn = 0.8 * turn + rng.normal(0, 0.05)
            d = hair_flow(pts[-1], whorl)
            c, s = math.cos(turn), math.sin(turn)
            pts.append(pts[-1] + 2.0 * np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c]))
        pts = np.asarray(pts)
        shade = np.clip((p[1] - whorl[1] + 20) / 100 + (whorl[0] - p[0] - 4) / 150, 0, 1)
        strokes.append((rng.uniform(0.25, 0.5) + 0.35 * shade, rng.uniform(0.8, 1.7), pts))
    return [f'<path d="{ribbon(p, w, (0.15, 0.5), 0.3)}" fill-opacity="{min(a, 0.9):.2f}"/>'
            for a, w, p in sorted(strokes, key=lambda s: s[0])]


def hatch(region, angle=55, gap=5.5):
    """Loose parallel pencil hatching clipped to a closed region."""
    lo, hi = region.min(0) - 6, region.max(0) + 6
    mid, span = (lo + hi) / 2, np.linalg.norm(hi - lo)
    t = np.linspace(-span / 2, span / 2, 30)
    svg, off = [], -span / 2
    while off < span / 2:
        la = math.radians(angle + rng.normal(0, 4))
        d = np.array([math.cos(la), math.sin(la)])
        n = np.array([-d[1], d[0]])
        pts = mid + n * off + np.outer(t, d) + n * wobble(len(t), 0.8, (1, 3))[:, None]
        svg.append(f'<path d="{path_d(pts)}" stroke-opacity="{rng.uniform(0.25, 0.45):.2f}"/>')
        off += gap * rng.uniform(0.7, 1.3)
    return svg


def figure():
    hair = tufted(place(HAIR), TUFTS)
    coat = spline(place(COAT), closed=True) + np.asarray(COAT_SHIFT, float)
    ear = spline(place(EAR))
    skin = spline(place(SKIN), closed=True)
    hand = spline(place(HAND), closed=True)
    svg = [
        f'<clipPath id="hair"><path d="{path_d(hair, close=True)}"/></clipPath>',
        f'<path d="{path_d(skin, close=True)}" fill="{WASH}" fill-opacity="0.3"/>',
        f'<path d="{path_d(hand + (-2, 2), close=True)}" fill="{WASH}" fill-opacity="0.3"/>',
        f'<path d="{path_d(coat, close=True)}" fill="{WASH}" fill-opacity="{COAT_OPACITY}"/>',
    ]
    for i, shade in enumerate(SHADE):
        region = spline(place(shade), closed=True)
        svg += [f'<clipPath id="shade{i}"><path d="{path_d(region, close=True)}"/></clipPath>',
                f'<g clip-path="url(#shade{i})" fill="none" stroke="{INK}" stroke-width="0.9" stroke-linecap="round">',
                *hatch(region), "</g>"]
    svg += [
        f'<path d="{path_d(hair, close=True)}" fill="{HAIR_WASH}" fill-opacity="0.3"/>',
        f'<g clip-path="url(#hair)" fill="{INK}">', *hair_strokes(hair, place(HAIR_WHORL)[0]), "</g>",
        f'<path d="{path_d(ear, close=True)}" fill="{BG}"/>',
        f'<g fill="{INK}">',
    ]
    k = len(hair)
    for i0, i1 in ((int(0.02 * k), int(0.47 * k)), (int(0.44 * k), int(0.62 * k))):  # crown in two strokes
        svg.append(line(hair[i0:i1], 2.2, 0.78, taper=(0.08, 0.12)))
    svg.append(line(hair[int(0.6 * k):int(0.7 * k)], 1.8, 0.6))
    for part, w, a, echo in ((EAR, 2.2, 0.82, 0.3), (EAR_FOLD, 1.3, 0.55, 0), (CHEEK, 1.9, 0.7, 0),
                             (NECK_L, 2.2, 0.75, 0), (NECK_R, 2.0, 0.7, 0), (HOOD_RIM, 2.0, 0.7, 0.35),
                             (HOOD_SEAM, 1.3, 0.45, 0)):
        svg += sketch(place(part), w, a, echo=echo, shake=0.6 if len(part) > 3 else 0.3)
    svg += sketch(place(HOOD), 2.6, 0.85, closed=True)
    for part in (BACK_L, BACK_R, SLEEVE_IN, SLEEVE_OUT):
        svg += sketch(place(part), 2.8, 0.85)
    svg += sketch(place(CUFF_TOP), 2.2, 0.8, echo=0) + sketch(place(CUFF_BOTTOM), 2.4, 0.8, echo=0)
    svg += sketch(place(HAND), 2.3, 0.88, echo=0.3)
    for part in HAND_LINES:
        svg += sketch(place(part), 1.1, 0.45, echo=0, shake=0.15)
    svg.append("</g>")
    return svg


# ----------------------------------------------------------------- the sky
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


def edge_curve(a, b, bend, gap=6.0):
    (ax, ay, ar), (bx, by, br) = NODES[a], NODES[b]
    pa, pb = np.array([ax, ay]), np.array([bx, by])
    d = pb - pa
    c = (pa + pb) / 2 + np.array([-d[1], d[0]]) * bend
    return pa + unit(c - pa) * (ar + gap), c, pb + unit(c - pb) * (br + gap)


def ghost_graph():
    svg = ['<g fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.1">']
    for name, (cx, cy, r) in NODES.items():
        if name not in SEEN:
            svg.append(f'<path d="{hand_circle(cx, cy, r)}" stroke="{GHOST}" stroke-opacity="{GHOST_OPACITY}" '
                       f'stroke-dasharray="6.2 4.8"/>')
    for a, b, bend in EDGES:
        if a in SEEN and b in SEEN:
            continue
        p0, c, p2 = edge_curve(a, b, bend)
        svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" stroke="{GHOST_ARROW}" stroke-dasharray="9 7"/>')
        svg.append(f'<path d="{chevron(p2, c - p2, size=9.5)}" stroke="{GHOST_ARROW}"/>')
    svg.append("</g>")
    return svg


def seen_graph():
    svg = [f'<g fill="none" stroke="{INK}" stroke-linecap="round" stroke-linejoin="round">']
    for a, b, bend in EDGES:
        if a in SEEN and b in SEEN:
            p0, c, p2 = edge_curve(a, b, bend)
            svg.append(f'<path d="{path_d(bezier(p0, c, p2))}" stroke-width="2.3"/>')
            svg.append(f'<path d="{chevron(p2, c - p2)}" stroke-width="2.3"/>')
    yx, yy, yr = NODES["Y"]
    svg.append(f'<path d="{hand_circle(yx, yy, yr)}" stroke-width="2.9"/>')
    svg.append("</g>")
    fx, fy, fr = NODES["X"]
    svg.append(f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="{WASH}"/>')
    svg.append(f'<circle cx="{fx}" cy="{fy}" r="{fr}" fill="url(#wash)"/>')
    return svg


def clouds():
    svg = []
    for top in CLOUDS:
        top = np.asarray(top, float)
        arcs = []
        for a, b in zip(top, top[1:]):
            d = b - a
            c = (a + b) / 2 + np.array([d[1], -d[0]]) * CLOUD_BULGE * rng.uniform(0.85, 1.15)
            arcs.append(bezier(a, c, b, n=24))
        base = bezier(top[-1], (top[0] + top[-1]) / 2 + np.array([0, CLOUD_SAG]), top[0], n=40)
        outline = np.vstack(arcs + [base])
        svg.append(f'<path d="{path_d(outline, close=True)}" fill="{BG}"/>')
        svg.append(f'<g fill="{INK}">')
        cuts = [0, *sorted(rng.choice(np.arange(1, len(arcs)), size=2, replace=False)), len(arcs)]
        for i0, i1 in zip(cuts, cuts[1:]):  # a few scallops per stroke, overlapping where they meet
            run = np.vstack(arcs[i0:i1])
            head = [run[0] + (run[0] - run[4]) * 0.6] if i0 > 0 else []
            tail = [run[-1] + (run[-1] - run[-5]) * 0.5] if i1 < len(arcs) else []
            svg.append(line(np.vstack([*head, run, *tail]), 1.9, rng.uniform(0.55, 0.72), taper=(0.12, 0.16),
                            shake=0.5))
        top = np.vstack(arcs)
        i0 = int(rng.uniform(0.1, 0.35) * len(top))
        echo = top[i0:i0 + len(top) // 2]
        echo = echo + normals(echo) * (2.2 + wobble(len(echo), 0.8, (1, 3)))[:, None]
        svg.append(line(echo, 0.9, 0.28, taper=(0.25, 0.3)))
        k = len(base) // 2 + rng.integers(-6, 6)
        svg.append(line(base[: k - 4], 1.1, 0.32, shake=0.5))
        svg.append(line(base[k + 4:], 1.1, 0.26, shake=0.5))
        svg.append("</g>")
    return svg


def sight():
    """Pencil dots trailing off the fingertip toward the seen node, shrinking as they go."""
    hand = place(HAND)
    tip = hand[hand[:, 1].argmin()] + (0, -14)
    x, y, r = NODES["X"]
    end = np.array([x, y + r + 12])
    svg = []
    for i, t in enumerate(np.linspace(0, 1, SIGHT) ** 1.15):
        p = tip + (end - tip) * t + rng.normal(0, 0.8, 2)
        svg.append(f'<circle cx="{f1(p[0])}" cy="{f1(p[1])}" r="{2.0 - 0.18 * i:.1f}" fill="{RIM}" '
                   f'fill-opacity="{0.55 - 0.05 * i:.2f}"/>')
    return svg


def specks():
    """Pencil dust drifting in loose clusters around the sky."""
    svg = []
    for cx, cy, sx, sy, n in SPECKS:
        for x, y in zip(rng.normal(cx, sx, n), rng.normal(cy, sy, n)):
            svg.append(speck(x, y))
    return svg


def speck(x, y):
    tok = RIM if rng.random() < 0.45 else INK
    rx, ry = rng.uniform(0.9, 2.3), rng.uniform(0.8, 1.5)
    return (f'<ellipse cx="{f1(x)}" cy="{f1(y)}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{tok}" '
            f'fill-opacity="{rng.uniform(0.25, 0.55):.2f}" transform="rotate({rng.integers(0, 180)} {f1(x)} {f1(y)})"/>')


# ----------------------------------------------------------------- assemble
def build():
    fx, fy, fr = NODES["X"]
    defs = f"""<defs>
  <radialGradient id="wash" cx="{fx - 3}" cy="{fy - 4}" r="{fr + 2}" gradientUnits="userSpaceOnUse">
    <stop offset="0.55" stop-color="{RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{RIM}" stop-opacity="0.2"/>
  </radialGradient>
  <linearGradient id="bust-fade" x1="0" y1="{FADE[0]}" x2="0" y2="{FADE[1]}" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{TOKENS['surface']}"/>
    <stop offset="1" stop-color="{TOKENS['surface']}" stop-opacity="0"/>
  </linearGradient>
  <mask id="bust" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">
    <rect width="{W}" height="{H}" fill="url(#bust-fade)"/>
  </mask>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<title>A boy seen from behind points up at the one arrow an experiment shows, "
        "while the rest of the causal graph hides as dashed ghosts among pencil clouds</title>",
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="ghost-graph">', *ghost_graph(), "</g>",
        '<g id="clouds">', *clouds(), "</g>",
        '<g id="seen-graph">', *seen_graph(), "</g>",
        '<g id="boy" mask="url(#bust)">', *figure(), "</g>",
        '<g id="specks">', *sight(), *specks(), "</g>",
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
