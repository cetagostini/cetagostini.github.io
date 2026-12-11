#!/usr/bin/env python3
"""Measure the reference illustration once and write shape_data.py.

reference.png is the article's original portrait. draw.py never reads the bitmap: every
shape it needs is recorded here as plain numbers (road centreline, ripple arcs, truck
outlines, loose marks). The redraw leaves out the scribbled hand; its silhouette is used
only to drop specks that are fragments of it.
Car geometry is traced by eye on a magnified 10 px grid.
"""

from pathlib import Path

import contourpy
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
SRC = HERE / "reference.png"
OUT = HERE / "shape_data.py"
REF_BG = (254, 245, 233)  # paper colour of the reference

# ---- traced by eye
CAR_ORIGIN = (464.3, 398.6)  # rear-bottom corner of the toy car
CAR_ANGLE = 23.0  # degrees, clockwise in image coordinates
CAR_BODY = [  # local frame: u forward, v up
    (1, -1), (0.5, 8), (1.5, 16), (4, 19.2), (10, 20.2), (28, 21.2), (33, 27), (38, 36.5), (44, 40.8),
    (58, 41.6), (70, 41.2), (75, 38), (80, 29), (83, 22.5), (90, 20.5), (100, 19.2), (103.6, 16.5),
    (104.6, 8), (103.5, 1), (100, -1.2),
]
CAR_WHEELS = [(24.2, -2.0, 9.2), (76.7, -3.0, 9.0)]  # (u, v, radius)

IMG = np.asarray(Image.open(SRC).convert("RGB")).astype(int)
DIFF = np.abs(IMG - np.array(REF_BG)).sum(2)
LAB, _ = ndi.label(DIFF > 22, structure=np.ones((3, 3)))


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, seg[-1], step)
    return np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]


def components():
    out = []
    for i, sl in enumerate(ndi.find_objects(LAB), 1):
        yy, xx = np.nonzero(LAB[sl] == i)
        yy, xx = yy + sl[0].start, xx + sl[1].start
        d = DIFF[yy, xx]
        col = IMG[yy, xx][d >= np.percentile(d, 60)].mean(0).round().astype(int)
        out.append(dict(i=i, n=len(yy), cx=xx.mean(), cy=yy.mean(), col=col))
    return out


def warm(c):
    return c["col"][0] - c["col"][1] > 6


def shape_stats(i):
    """Ink-weighted centre, 4-sigma length and width, and angle (deg, -90..90)."""
    yy, xx = np.nonzero(LAB == i)
    w = DIFF[yy, xx].astype(float)
    P = np.c_[xx, yy].astype(float)
    mu = np.average(P, axis=0, weights=w)
    ev, evec = np.linalg.eigh(np.cov((P - mu).T, aweights=w))
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180
    return mu, 4 * np.sqrt(max(ev[1], .01)), 4 * np.sqrt(max(ev[0], .01)), ang - 180 if ang > 90 else ang


def road(i):
    """Centreline of the border road with the width of its dark pencil band."""
    yy, xx = np.nonzero(LAB == i)
    w = DIFF[yy, xx].astype(float)
    p0, p1 = np.array([155.0, 660.0]), np.array([695.0, 52.0])
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-u[1], u[0]])
    P = np.c_[xx, yy].astype(float)
    s, q = (P - p0) @ u, (P - p0) @ nrm
    pts = []
    for k in np.arange(s.min(), s.max(), 6.0):
        sel = (s >= k) & (s < k + 6)
        if sel.sum() < 4:
            continue
        strong = sel & (DIFF[yy, xx] > 60)
        width = np.ptp(q[strong]) + 1 if strong.sum() > 2 else 1.5
        pts.append((*(p0 + u * (k + 3) + nrm * np.average(q[sel], weights=w[sel])), width))
    pts = np.array(pts)
    for k, sigma in ((0, 1.0), (1, 1.0), (2, 1.5)):
        pts[:, k] = gaussian_filter1d(pts[:, k], sigma)
    return pts


def arc(i):
    """Least-squares circle through a ripple, with its angular span."""
    yy, xx = np.nonzero(LAB == i)
    w = DIFF[yy, xx].astype(float)
    x, y = xx.astype(float), yy.astype(float)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (cx, cy, c), *_ = np.linalg.lstsq(A * w[:, None], (x * x + y * y) * w, rcond=None)
    th = np.arctan2(y - cy, x - cx)
    mid = np.arctan2(np.average(np.sin(th), weights=w), np.average(np.cos(th), weights=w))
    rel = np.degrees((th - mid + np.pi) % (2 * np.pi) - np.pi)
    a0, a1 = np.percentile(rel, [1, 99]) + np.degrees(mid)
    return cx, cy, np.sqrt(c + cx * cx + cy * cy), a0, a1


def outline(mask, sigma, step):
    f = ndi.gaussian_filter(np.pad(mask.astype(float), 10), sigma)
    return resample(max(contourpy.contour_generator(z=f).lines(0.5), key=len) - 10, step)


def truck(i):
    m = ndi.binary_fill_holes(LAB == i) & (DIFF > 45)
    return outline(ndi.binary_fill_holes(ndi.binary_closing(m, iterations=1)), 0.8, 2.5)


def hand_region(i):
    """Area the scribbled hand (and the toy car it touches) covers, holes filled."""
    closed = ndi.binary_closing(np.pad(LAB == i, 20), structure=disk(4))[20:-20, 20:-20]
    return ndi.binary_fill_holes(closed)


def marks(comps, drop):
    dashes, dots, specks = [], [], []
    for c in comps:
        if c["n"] < 3 or drop[int(round(c["cy"])), int(round(c["cx"]))]:
            continue
        col = "#%02X%02X%02X" % tuple(np.clip(c["col"], 0, 255))
        mu, L, Wd, ang = shape_stats(c["i"]) if c["n"] > 3 else ((c["cx"], c["cy"]), 2.0, 2.0, 0.0)
        if c["n"] >= 24 and not warm(c):
            dashes.append((*mu, round(ang), L, Wd, col))
        elif c["n"] >= 36 and warm(c):
            dots.append((*mu, round(ang), L, Wd, col))
        else:
            specks.append((*mu, round(ang), max(L, 1.5), max(Wd, 1.2), col))
    return dashes, dots, specks


# ---- writing
def lit(v):
    if isinstance(v, (bool, np.bool_)):
        return repr(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.1f}"
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, tuple):
        return "(" + ", ".join(lit(x) for x in v) + ")"
    return "[" + ", ".join(lit(x) for x in v) + "]"


def table(rows, per_line=1):
    rows = [lit(tuple(r)) for r in rows]
    lines = [", ".join(rows[k:k + per_line]) for k in range(0, len(rows), per_line)]
    return "[\n    " + ",\n    ".join(lines) + ",\n]"


def main():
    comps = sorted(components(), key=lambda c: -c["n"])
    hand_c, road_c, *truck_c = comps[:4]
    arcs_c = [c for c in comps
              if 205 <= c["cx"] <= 300 and 480 <= c["cy"] <= 640 and c["n"] >= 100 and not warm(c)]
    assert all(c["col"][1] - c["col"][0] > 8 for c in truck_c), "trucks are the two sage fills"
    assert len(arcs_c) == 4, "four ripple arcs beside the road"
    used = {c["i"] for c in (hand_c, road_c, *truck_c, *arcs_c)}
    dashes, dots, specks = marks([c for c in comps if c["i"] not in used], hand_region(hand_c["i"]))
    trucks = sorted((truck(c["i"]) for c in truck_c), key=lambda t: t[:, 1].mean())
    parts = [
        '"""Geometry measured from cross_city_media_spillovers.png (800x800 canvas).\n\n'
        'Generated by measure.py; draw.py reads only these numbers."""',
        f"REF_BG = {lit(REF_BG)}  # paper colour the sampled mark colours were measured against",
        "# border road: centreline points with the measured pencil band width",
        f"ROAD = {table(road(road_c['i']), 4)}",
        "# ripple arcs beside the road: (cx, cy, r, start_deg, end_deg), y down",
        f"ARCS = {table(sorted(arc(c['i']) for c in arcs_c))}",
        "# filled truck silhouettes (closed outlines)",
        "TRUCKS = [\n" + "".join(f"    {table(t, 6)},\n" for t in trucks) + "]",
        "# toy car: local frame (u forward, v up) anchored at the rear-bottom corner",
        f"CAR_ORIGIN = {lit(CAR_ORIGIN)}",
        f"CAR_ANGLE = {lit(CAR_ANGLE)}  # degrees, clockwise in image coordinates",
        f"CAR_BODY = {table(CAR_BODY, 6)}",
        f"CAR_WHEELS = {table(CAR_WHEELS)}  # (u, v, radius)",
        "# hand-drawn marks: (cx, cy, angle_deg, L, W, sampled colour); L, W are 4-sigma extents",
        f"DASHES = {table(dashes)}",
        f"DOTS = {table(dots)}",
        f"SPECKS = {table(specks)}",
    ]
    OUT.write_text("\n\n".join(parts) + "\n")
    print(OUT, f"dashes={len(dashes)} dots={len(dots)} specks={len(specks)}")


if __name__ == "__main__":
    main()
