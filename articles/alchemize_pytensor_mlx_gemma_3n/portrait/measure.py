#!/usr/bin/env python3
"""Measure the reference illustration once and write shape_data.py.

reference.jpg is the article's original portrait. Records the head silhouette, the speech
marks and the pencil-flow field of the head as plain numbers; draw.py never reads the
bitmap. The graph is a handful of circles and arrows, so its geometry lives in draw.py.
"""

from pathlib import Path

import contourpy
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
SRC = HERE / "reference.jpg"
OUT = HERE / "shape_data.py"
REF_BG = (250, 243, 226)  # paper colour of the reference

# landmarks on the head outline, traced by eye: crown, chest, back of the neck
CROWN, CHEST, BACK_NECK = (174.0, 110.0), (245.4, 640.2), (12.5, 551.3)
# the bust is closed below the chest with a straight bottom outside the canvas
BOTTOM = [(262, 700), (272, 770), (-30, 770), (-30, 548)]
MOUTH_X = 330  # dashes this close to the lips and longer than 18 px are two marks touching
FLOW_STEP = 20  # lattice spacing of the pencil-flow field

IMG = np.asarray(Image.open(SRC).convert("RGB")).astype(int)
DIFF = np.abs(IMG - np.array(REF_BG)).sum(2)


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def head_masks():
    """Pencil pixels of the head, and the dilated region they belong to."""
    hm = DIFF > 45
    hm[:, 350:] = False
    hd = ndi.binary_dilation(hm, iterations=2)
    lab, n = ndi.label(hd)
    big = np.isin(lab, 1 + np.nonzero(ndi.sum(hd, lab, range(1, n + 1)) > 3000)[0])
    return hm & big, big


def silhouette(head):
    """Closed bust outline: crown -> face -> chest, straight bottom, back -> crown."""
    sil = ndi.binary_fill_holes(ndi.binary_closing(np.pad(head, 30), structure=disk(9))[30:-30, 30:-30])
    lab, n = ndi.label(sil)
    sil = lab == 1 + np.argmax(ndi.sum(sil, lab, range(1, n + 1)))
    line = max(contourpy.contour_generator(z=ndi.gaussian_filter(sil.astype(float), 1.5)).lines(0.72), key=len)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    s = np.arange(0, seg[-1], 3.0)
    rs = np.c_[np.interp(s, seg, line[:, 0]), np.interp(s, seg, line[:, 1])]
    rs = np.c_[gaussian_filter1d(rs[:, 0], 1.2, mode="wrap"), gaussian_filter1d(rs[:, 1], 1.2, mode="wrap")]

    def near(p):
        return int(np.argmin(np.linalg.norm(rs - np.asarray(p), axis=1)))

    rs = np.roll(rs, -(near(CROWN) - 2), axis=0)  # start just before the crown
    chest, back = near(CHEST) + 2, near(BACK_NECK)
    assert chest < back, "outline must run crown -> face -> chest -> back"
    face = rs[0:chest:2]
    return np.vstack([face, BOTTOM, rs[back::2]]), len(face)


def speech_marks(big):
    """Dashes and rings between the lips and the graph: (cx, cy, angle, kind, L, W, colour)."""
    region = np.zeros_like(big)
    region[230:580, 300:600] = True
    lab, _ = ndi.label((DIFF > 22) & region & ~big, structure=np.ones((3, 3)))
    marks = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        n = int(comp.sum())
        if n < 10 or n > 200:
            continue
        yy, xx = np.nonzero(comp)
        yy, xx = yy + sl[0].start, xx + sl[1].start
        w = DIFF[yy, xx].astype(float)
        cx, cy = np.average(xx, weights=w), np.average(yy, weights=w)
        ev, evec = np.linalg.eigh(np.cov(np.vstack([xx, yy]), aweights=w))
        L, Wd = 4 * np.sqrt(max(ev[1], 0.01)), 4 * np.sqrt(max(ev[0], 0.01))
        if cx > 590 or (cx > 575 and L > 30):  # graph arrows, not speech
            continue
        ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180
        ang = round(ang - 180 if ang > 90 else ang)
        lum = IMG[yy, xx].mean(1)
        core = IMG[yy, xx][lum <= np.percentile(lum, 30)].mean(0).astype(int)
        col = "#%02X%02X%02X" % tuple(np.clip(np.array(REF_BG) + 1.2 * (core - REF_BG), 0, 255).astype(int))
        ring = ndi.binary_fill_holes(comp).sum() > n or (Wd >= 4.6 and L >= 10)
        if not ring and cx < MOUTH_X and L > 18:
            dx, dy = L / 4 * np.cos(np.radians(ang)), L / 4 * np.sin(np.radians(ang))
            marks += [(cx - dx, cy - dy, ang, "-", 0.42 * L, 0.77 * Wd, col),
                      (cx + dx, cy + dy, ang, "-", 0.42 * L, 0.77 * Wd, col)]
            continue
        marks.append((cx, cy, ang, "o" if ring else "-", L, Wd, col))
    return sorted(marks)


def flow(head):
    """Stroke direction, its consistency and pencil density on a FLOW_STEP lattice."""
    gray = IMG.mean(2)
    ink = np.clip(gray.max() - gray - 6, 0, None) * head
    inkb = ndi.gaussian_filter(ink, 1.0)
    ix, iy = ndi.sobel(inkb, 1), ndi.sobel(inkb, 0)
    jxx, jyy, jxy = (ndi.gaussian_filter(v, 9) for v in (ix * ix, iy * iy, ix * iy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2  # strokes run across the gradient
    dens = ndi.gaussian_filter(ink, 12)
    idx = np.clip(np.arange(0, 801, FLOW_STEP), 0, 799)
    gy, gx = np.meshgrid(idx, idx, indexing="ij")
    angle = (np.degrees(theta[gy, gx]) % 180).round().astype(int) % 180
    cohg = np.clip((coh[gy, gx] * 9).round(), 0, 9).astype(int)
    densg = np.clip((dens[gy, gx] / dens.max() * 9).round(), 0, 9).astype(int)
    return angle, cohg, densg


# ---- writing
def lit(v):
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
    head, big = head_masks()
    sil, n_face = silhouette(head)
    spray = speech_marks(big)
    angle, coh, dens = flow(head)
    parts = [
        '"""Geometry measured from alchemize_pytensor_mlx_gemma_3n.jpg (800x800 canvas).\n\n'
        'Generated by measure.py; draw.py reads only these numbers."""',
        f"REF_BG = {lit(REF_BG)}  # paper colour the sampled mark colours were measured against",
        "# closed bust outline: SIL[:SIL_FACE] runs crown -> face -> chest, then 4 bottom points,\n"
        "# then shoulder -> nape -> back of the head -> crown",
        f"SIL = {table(sil, 6)}",
        f"SIL_FACE = {n_face}",
        "# speech marks: (cx, cy, angle_deg, kind, L, W, sampled colour); kind 'o' ring, '-' dash",
        f"SPRAY = {table(spray)}",
        "# pencil flow over the head on a FLOW_STEP lattice covering 0..800:",
        "# FLOW_ANGLE stroke direction in degrees (0..179, y down), FLOW_COH its consistency (0..9),",
        "# FLOW_DENS how much pencil the area carries (0..9)",
        f"FLOW_STEP = {FLOW_STEP}",
        f"FLOW_ANGLE = {table(angle)}",
        f"FLOW_COH = {table(coh)}",
        f"FLOW_DENS = {table(dens)}",
    ]
    OUT.write_text("\n\n".join(parts) + "\n")
    print(OUT, f"silhouette={len(sil)} face={n_face} marks={len(spray)} flow={angle.shape}")


if __name__ == "__main__":
    main()
