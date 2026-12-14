#!/usr/bin/env python3
"""Article portrait, drawn as a vector in the site palette: from experiments to priors.

What it shows: a wide, low, dashed bell curve sits left of centre on a pencil axis. A fan of
pencil bells sweeps right from it, each narrower, taller, darker and steadier than the last
(the first ones searched for with loose double strokes), their lines crowding together like
ripples closing in and their thin brown washes building up, until they settle into one tall,
solid bell with a brown-washed node resting on its peak. A small handful of solid marks falls
into that bell from above, trails fading behind them.

Hidden meaning: the dashed bell is the vague default prior and the falling marks are the
experiment. Its few observations pull the belief over to where the evidence landed and tighten
it into an informative prior for the marketing mix model; the node is the elicited point
estimate. Confidence is drawn, not labelled: the hand steadies, the line darkens and the
curves and washes pile up as knowledge accumulates.

Writes portrait.svg next to this file (plain SVG shapes: paths, circles, ellipses, gradients;
no embedded raster, no filters, no text) and exports it with rsvg-convert to the article's
image, images/from_experiments_to_priors.jpg (800 x 800). The composition lives in
shape_data.py; it is authored, not traced.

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

from shape_data import DROPS, GROUND_X, GROUND_Y, INFORMED, NODE, SEED, SPECKS, STEPS, UNDER, VAGUE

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
PENCIL = TOKENS["green"]  # bells, axis and falling marks (opacity varies per stroke)
PENCIL_SOFT = TOKENS["green-soft"]  # the least certain of the bells in between
WASH = TOKENS["brown"]  # wash under the informed bell, the point-estimate node
RIM = TOKENS["brown-strong"]  # watercolour edge on the node, pencil dust
GHOST = TOKENS["ink-muted"]  # the dashed vague prior, pencil dust
GHOST_OPACITY = 0.45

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


def tremor(n, amp, sigma):
    """Smooth hand tremor: low-pass noise scaled to +-amp px."""
    z = gaussian_filter1d(rng.normal(0, 1, n), sigma, mode="nearest")
    return amp * z / (np.abs(z).max() + 1e-9)


def stroke(pts, w, a, fill=PENCIL, taper=(0.12, 0.12), press_amp=0.2):
    return (f'<path d="{ribbon(resample(pts, 1.2), w, taper=taper, press_amp=press_amp)}" fill="{fill}" '
            f'fill-opacity="{a:.2f}"/>')


# ----------------------------------------------------------------- the bells
def density(x, b, cut=None):
    """Canvas y of normal density b standing on the ground line. With a cut (in sigmas) it is
    truncated there and rescaled to keep its peak, so the curve lands on the ground."""
    z = (np.asarray(x, float) - b["mu"]) / b["sigma"]
    floor = 0.0 if cut is None else math.exp(-0.5 * cut * cut)
    return GROUND_Y - b["height"] * np.clip((np.exp(-0.5 * z * z) - floor) / (1 - floor), 0, None)


def family():
    """Vague prior, the bells in between, informed prior: all with the informed bell's area."""
    n, q = STEPS["n"] + 2, STEPS["q"]
    u = (1 - q ** np.arange(n)) / (1 - q ** (n - 1))  # 0 -> 1 in shrinking steps
    mu = VAGUE["mu"] + (INFORMED["mu"] - VAGUE["mu"]) * u
    sigma = VAGUE["sigma"] * (INFORMED["sigma"] / VAGUE["sigma"]) ** u
    height = INFORMED["height"] * INFORMED["sigma"] / sigma
    return [{"mu": m, "sigma": s, "height": h} for m, s, h in zip(mu, sigma, height)]


def under_wash(b, a, cut=None):
    """Soft brown wash under bell b, a little off register from its pencil line."""
    dx, dy = UNDER["shift"]
    reach = cut if cut is not None else 3.3
    x = np.linspace(max(b["mu"] - reach * b["sigma"], GROUND_X[0]), min(b["mu"] + reach * b["sigma"], GROUND_X[1]), 160)
    top = np.c_[x + dx, density(x, b, cut) + dy + tremor(len(x), 0.8, 6)]
    poly = np.vstack([top, [[top[-1, 0], GROUND_Y + 1.0], [top[0, 0], GROUND_Y + 1.0]]])
    return f'<path d="{path_d(poly, close=True)}" fill="{WASH}" fill-opacity="{a:.2f}"/>'


def ghost(b):
    x0, x1 = VAGUE["x"]
    x = np.arange(x0, x1 + 1, 2.0)
    pts = np.c_[x, density(x, b) + tremor(len(x), 0.9, 14)]
    return (f'<path d="{path_d(pts)}" fill="none" stroke="url(#ghostfade)" stroke-width="2.1" '
            f'stroke-dasharray="9 7" stroke-linecap="round"/>')


def in_between(bells):
    """Pencil bells from unsure to steady. The early ones are searched for with several loose,
    soft, partial passes; each later one takes fewer, firmer, steadier strokes."""
    svg = []
    a0, a1 = STEPS["tremor"]
    p0, p1 = STEPS["passes"]
    for i, b in enumerate(bells):
        t = i / max(len(bells) - 1, 1)  # 0 for the first bell in between, 1 for the last
        x = np.arange(max(b["mu"] - 3.3 * b["sigma"], GROUND_X[0]), min(b["mu"] + 3.3 * b["sigma"], GROUND_X[1]), 1.5)
        curve = resample(np.c_[x, density(x, b)], 1.5)
        nrm = normals(curve)
        n = len(curve)
        amp = a0 + (a1 - a0) * t
        soft = t < 0.45
        w, a = 0.8 + 1.0 * t, (0.38 + 0.45 * t) if soft else (0.3 + 0.42 * t)
        for j in range(round(p0 + (p1 - p0) * t)):  # one full stroke, then shorter, lighter passes
            pts = curve + nrm * tremor(n, amp, 9 + 8 * t)[:, None]
            L = n if j == 0 else int(rng.uniform(0.45, 0.85) * n)
            i0 = int(rng.integers(0, n - L + 1))
            svg.append(stroke(pts[i0:i0 + L], w * (1.0 if j == 0 else 0.8), a * (1.0 if j == 0 else 0.7),
                              fill=PENCIL_SOFT if soft else PENCIL, taper=(0.14, 0.14)))
    return svg


def informed(b):
    """The informed prior: one firm pencil line, gone over a few times."""
    cut = INFORMED["cut"]
    x = np.linspace(b["mu"] - cut * b["sigma"], b["mu"] + cut * b["sigma"], 400)
    pts = resample(np.c_[x, density(x, b, cut)], 1.5)
    nrm = normals(pts)
    n = len(pts)
    svg = []
    # (offset px, tremor px, width, opacity, share of the curve)
    for off, amp, w, a, span in ((0.0, 0.9, 3.1, 0.92, 1.0), (2.1, 1.4, 1.0, 0.45, 0.7), (-2.4, 1.8, 0.9, 0.3, 0.5)):
        p = pts + nrm * (off + tremor(n, amp, 16))[:, None]
        L = int(span * n)
        i0 = int(rng.integers(0, n - L + 1))
        svg.append(f'<path d="{ribbon(p[i0:i0 + L], w, taper=(0.08, 0.08), press_amp=0.25)}" fill="{PENCIL}" '
                   f'fill-opacity="{a:.2f}"/>')
    return svg


def ground():
    x = np.arange(GROUND_X[0], GROUND_X[1], 2.0)
    pts = np.c_[x, GROUND_Y + tremor(len(x), 0.8, 30)]
    n = len(pts)
    return [stroke(pts, 1.7, 0.55), stroke(pts[n // 9:-n // 7] + [0.0, 1.4], 0.8, 0.25)]


def node_centre(b):
    return b["mu"], GROUND_Y - b["height"] - NODE["lift"] - NODE["r"]


# ----------------------------------------------------------------- the experiment
def drops(mu):
    """Solid marks falling into the informed bell, each with a tapering trail fading upward."""
    svg = []
    for dx, y, r, a, trail in DROPS:
        x = mu + dx
        pts = np.c_[x + np.linspace(rng.normal(0, 0.8), 0, 30), np.linspace(y - trail, y, 30)]
        svg.append(f'<path d="{ribbon(pts, 1.6 * r, taper=(0.98, 0.001), press_amp=0.0, w_min=0.1)}" '
                   f'fill="url(#trail)" fill-opacity="{0.5 * a:.2f}"/>')
        svg.append(f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" fill="{PENCIL}" fill-opacity="{a}"/>')
    return svg


def specks():
    svg = []
    for n, (x0, y0, x1, y1) in SPECKS:
        for _ in range(n):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            col = (RIM, GHOST, PENCIL)[int(rng.integers(0, 3))]
            svg.append(f'<ellipse cx="{f1(x)}" cy="{f1(y)}" rx="{rng.uniform(0.6, 1.4):.1f}" '
                       f'ry="{rng.uniform(0.5, 1.0):.1f}" fill="{col}" fill-opacity="{rng.uniform(0.15, 0.4):.2f}" '
                       f'transform="rotate({rng.uniform(0, 180):.0f} {f1(x)} {f1(y)})"/>')
    return svg


# ----------------------------------------------------------------- assemble
def build():
    vague, *steps, inf = family()
    nx, ny = node_centre(inf)
    r = NODE["r"]
    x0, x1 = VAGUE["x"]
    defs = f"""<defs>
  <linearGradient id="ghostfade" x1="{x0}" y1="0" x2="{x1}" y2="0" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="{GHOST}" stop-opacity="0"/>
    <stop offset="0.18" stop-color="{GHOST}" stop-opacity="{GHOST_OPACITY}"/>
    <stop offset="0.82" stop-color="{GHOST}" stop-opacity="{GHOST_OPACITY}"/>
    <stop offset="1" stop-color="{GHOST}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="trail" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{PENCIL}" stop-opacity="0"/>
    <stop offset="1" stop-color="{PENCIL}" stop-opacity="1"/>
  </linearGradient>
  <radialGradient id="rim" cx="{f1(nx - 3)}" cy="{f1(ny - 4)}" r="{r + 2}" gradientUnits="userSpaceOnUse">
    <stop offset="0.55" stop-color="{RIM}" stop-opacity="0"/>
    <stop offset="1" stop-color="{RIM}" stop-opacity="0.2"/>
  </radialGradient>
</defs>"""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        ("<title>A wide dashed bell curve sweeps right through ever narrower, taller pencil bells into one "
         "tall solid bell with a small brown node on its peak; a few dots fall into it from above</title>"),
        defs,
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        '<g id="under">', *(under_wash(b, UNDER["layer"]) for b in steps),
        under_wash(inf, UNDER["opacity"], INFORMED["cut"]), "</g>",
        '<g id="axis">', *ground(), "</g>",
        '<g id="vague-prior">', ghost(vague), "</g>",
        '<g id="in-between">', *in_between(steps), "</g>",
        '<g id="informed-prior">', *informed(inf), "</g>",
        '<g id="estimate">',
        f'<circle cx="{f1(nx)}" cy="{f1(ny)}" r="{r}" fill="{WASH}"/>',
        f'<circle cx="{f1(nx)}" cy="{f1(ny)}" r="{r}" fill="url(#rim)"/>',
        "</g>",
        '<g id="experiment">', *drops(inf["mu"]), "</g>",
        '<g id="dust">', *specks(), "</g>",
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
