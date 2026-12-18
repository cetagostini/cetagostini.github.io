#!/usr/bin/env python3
"""Draw the 'When Old Roads Look Fine' vector portrait and export its square PNG.

Reads site palette tokens from styles.css, writes portrait.svg next to this file,
and exports images/when_old_roads_look_fine.png (800 x 800) via rsvg-convert.

Run:
    conda run -n when_old_roads_look_fine python articles/when_old_roads_look_fine/portrait/draw.py
"""
from __future__ import annotations

import math
import random
import re
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image

from shape_data import ANCHOR_NODE, CALM_NODE, ROAD_BOT, ROAD_TOP, ROUGH_NODE, SIZE, SPECKS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SVG = HERE / "portrait.svg"
IMAGE = HERE.parent / "images" / "when_old_roads_look_fine.png"


def tapered_curve(pts: list[tuple[float, float]], width: float = 2.6, opacity: float = 0.85) -> str:
    left, right = [], []
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        x0, y0 = pts[max(i - 1, 0)]
        x1, y1 = pts[min(i + 1, n - 1)]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        u = i / max(n - 1, 1)
        w = 0.5 * width * min(u / 0.08, 1.0, (1.0 - u) / 0.08) * (1.0 + 0.14 * math.sin(9 * u))
        left.append(f"{x + nx * w:.1f} {y + ny * w:.1f}")
        right.append(f"{x - nx * w:.1f} {y - ny * w:.1f}")
    joined = " L".join(left + right[::-1])
    return f'<path d="M{joined}Z" opacity="{opacity:.2f}"/>'


def fracture_strand(cx: float, cy: float, rng: random.Random) -> str:
    """Turn an irregular looping path into a tapered pencil strand."""
    ox = cx + rng.uniform(-34, 34)
    oy = cy + rng.uniform(-26, 26)
    a = rng.uniform(28, 66)
    b = rng.uniform(22, 50)
    phase = rng.uniform(0, math.tau)
    tilt = rng.uniform(-0.85, 0.85)
    width = rng.uniform(0.85, 1.8)
    opacity = 0.18 + 0.30 * (width - 0.85)
    st, ct = math.sin(tilt), math.cos(tilt)
    left, right = [], []
    for i in range(110):
        u = i / 109
        t = phase + 1.35 * math.tau * u
        x = a * (math.cos(t) + 0.22 * math.sin(2.4 * t))
        y = b * (math.sin(t) + 0.18 * math.cos(2.2 * t + phase))
        dx = a * (-math.sin(t) + 0.528 * math.cos(2.4 * t))
        dy = b * (math.cos(t) - 0.396 * math.sin(2.2 * t + phase))
        nx, ny = dx * st + dy * ct, dx * ct - dy * st
        pressure = 0.5 * width * min(u / 0.15, 1.0, (1.0 - u) / 0.20)
        scale = pressure * (1.0 + 0.22 * math.sin(5 * t)) / (math.hypot(nx, ny) or 1.0)
        px, py = ox + x * ct - y * st, oy + x * st + y * ct
        left.append(f"{px - nx * scale:.1f} {py + ny * scale:.1f}")
        right.append(f"{px + nx * scale:.1f} {py - ny * scale:.1f}")
    joined = " L".join(left + right[::-1])
    return f'<path d="M{joined}Z" opacity="{opacity:.2f}"/>'


def main() -> None:
    css = (ROOT / "styles.css").read_text(encoding="utf-8")
    tokens = dict(re.findall(r"--([\w-]+):\s*(#[\da-fA-F]{6})\s*;", css.split("}", 1)[0]))
    paper, ink, soft, brown = tokens["bg"], tokens["green"], tokens["green-soft"], tokens["brown"]
    rng = random.Random(20261218)

    ax, ay, ar = ANCHOR_NODE
    cx, cy, cr = CALM_NODE
    rx, ry, rr = ROUGH_NODE
    road_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in ROAD_TOP + ROAD_BOT[::-1])

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">',
        "<title>A calm road meets a single measurement node and splits into a quiet branch and a tangled wear knot.</title>",
        f'<path d="M0 0H{SIZE}V{SIZE}H0Z" fill="{paper}"/>',
        f'<polygon points="{road_poly}" fill="{soft}" opacity=".34"/>',
        f'<g fill="{ink}">',
        tapered_curve(ROAD_TOP, 2.6, 0.85),
        tapered_curve(ROAD_BOT, 2.6, 0.85),
        *(fracture_strand(rx, ry, rng) for _ in range(26)),
        *(f'<circle cx="{x}" cy="{y}" r="{r}" opacity=".48"/>' for x, y, r in SPECKS),
        "</g>",
        f'<g fill="none" stroke="{ink}" stroke-linecap="round" stroke-linejoin="round">',
        '<path d="M160 412 Q255 402 352 406" stroke-width="1.9" stroke-dasharray="9 9" opacity=".58"/>',
        f'<path d="M{ax} {ay} C445 398 505 330 {cx} {cy}" stroke-width="2.4" stroke-dasharray="7 6" opacity=".68"/>',
        f'<path d="M{ax} {ay} C450 385 510 315 {cx} {cy}" stroke-width="1.3" opacity=".32"/>',
        f'<path d="M{ax} {ay} C445 415 505 468 {rx} {ry}" stroke-width="2.8" opacity=".86"/>',
        f'<path d="M{ax} {ay} C450 432 515 492 {rx} {ry}" stroke-width="1.8" opacity=".48"/>',
        f'<path d="M{ax} {ay} C442 408 518 446 {rx} {ry}" stroke-width="1.5" opacity=".38"/>',
        '<path d="M390 368 Q488 272 580 290" stroke-width="1.8" stroke-dasharray="6 6" opacity=".45"/>',
        '<path d="M573 283 L582 290 L573 295" stroke-width="1.8" opacity=".45"/>',
        "</g>",
        f'<g stroke="{ink}" stroke-width="2.9" fill="{paper}">',
        f'<circle cx="{ax}" cy="{ay}" r="{ar}"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{cr}"/>',
        f'<circle cx="{rx}" cy="{ry}" r="{rr}" fill="{brown}"/>',
        "</g>",
        "</svg>",
    ]
    SVG.write_text("\n".join(parts) + "\n", encoding="utf-8")
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    png = subprocess.check_output(["rsvg-convert", str(SVG)])
    with Image.open(BytesIO(png)) as img:
        img.convert("RGB").save(IMAGE, optimize=True)
    print(f"Wrote {SVG} ({SVG.stat().st_size / 1024:.1f} KiB) -> {IMAGE}")


if __name__ == "__main__":
    main()
