#!/usr/bin/env python3
"""Draw the PFN diary portrait and export its square JPEG."""

import math
import random
import re
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image

from shape_data import KNOT, LAYERS, OUTPUT, RESIDUAL, SPECKS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIZE = 800


def ribbon(rng):
    """Turn an irregular looping centreline into a tapered pencil mark."""
    cx = KNOT[0] + rng.uniform(-24, 24)
    cy = KNOT[1] + rng.uniform(-25, 25)
    a = rng.uniform(26, 51)
    b = rng.uniform(30, 67)
    phase = rng.uniform(0, math.tau)
    tilt = rng.uniform(-0.9, 0.9)
    width = rng.uniform(0.9, 1.9)
    opacity = 0.22 + 0.32 * (width - 0.9)
    sin_tilt, cos_tilt = math.sin(tilt), math.cos(tilt)
    left, right = [], []
    for i in range(125):
        u = i / 124
        t = phase + 1.45 * math.tau * u
        x = a * (math.cos(t) + 0.19 * math.sin(2.3 * t))
        y = b * (math.sin(t) + 0.16 * math.cos(2.1 * t + phase))
        dx = a * (-math.sin(t) + 0.437 * math.cos(2.3 * t))
        dy = b * (math.cos(t) - 0.336 * math.sin(2.1 * t + phase))
        nx, ny = dx * sin_tilt + dy * cos_tilt, dx * cos_tilt - dy * sin_tilt
        pressure = 0.5 * width * min(u / 0.15, 1, (1 - u) / 0.20)
        scale = pressure * (1 + 0.2 * math.sin(5 * t)) / math.hypot(nx, ny)
        px, py = cx + x * cos_tilt - y * sin_tilt, cy + x * sin_tilt + y * cos_tilt
        left.append(f"{px - nx * scale:.1f} {py + ny * scale:.1f}")
        right.append(f"{px + nx * scale:.1f} {py - ny * scale:.1f}")
    return f'<path d="M{" L".join(left + right[::-1])}Z" opacity="{opacity:.2f}"/>'


def attention_links():
    """Connect token columns with curved paths of varying weights."""
    first, second = LAYERS
    paths = []
    for i, (x, y) in enumerate(first):
        paths.append(f'<path d="M282 {328 + i * 27} Q304 {y} {x} {y}" opacity=".57"/>')
        for j, (xx, yy) in enumerate(second):
            opacity = ".90" if i == j else ".48" if abs(i - j) == 1 else ".32"
            width = "3" if i == j else "1.8"
            paths.append(
                f'<path d="M{x} {y} C{x + 57} {y} {xx - 57} {yy} {xx} {yy}" '
                f'opacity="{opacity}" stroke-width="{width}"/>'
            )
    for x, y in second:
        ox, oy = OUTPUT
        paths.append(f'<path d="M{x} {y} Q{x + 56} {y} {ox} {oy}" opacity=".8"/>')
    return paths


def main():
    css = (ROOT / "styles.css").read_text()
    tokens = dict(re.findall(r"--([\w-]+):\s*(#[\da-fA-F]{6})\s*;", css.split("}", 1)[0]))
    paper, ink = tokens["bg"], tokens["green"]
    rng = random.Random(20261216)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">',
        "<title>Pencil strands pass through two crossed layers of sage nodes and meet at a warm circle.</title>",
        f'<path d="M0 0H{SIZE}V{SIZE}H0Z" fill="{paper}"/>',
        f'<g fill="{ink}">',
        *(ribbon(rng) for _ in range(27)),
        *(f'<circle cx="{x}" cy="{y}" r="{r}" opacity=".55"/>' for x, y, r in SPECKS),
        "</g>",
        f'<g fill="none" stroke="{ink}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">',
        *attention_links(),
        f'<path d="{RESIDUAL}" stroke-dasharray="8 6" opacity=".64"/>',
        "</g>",
        f'<g stroke="{ink}" stroke-width="2.9" fill="{paper}">',
        *(f'<circle cx="{x}" cy="{y}" r="16"/>'
          for layer in LAYERS for x, y in layer),
        f'<circle cx="{OUTPUT[0]}" cy="{OUTPUT[1]}" r="23" fill="{tokens["brown"]}"/>',
        "</g>",
        "</svg>",
    ]
    svg = HERE / "portrait.svg"
    svg.write_text("\n".join(parts) + "\n")
    png = subprocess.check_output(["rsvg-convert", str(svg)])
    with Image.open(BytesIO(png)) as image:
        image.convert("RGB").save(ROOT / "images/pfn-structure.jpg", quality=94, subsampling=0, optimize=True)


if __name__ == "__main__":
    main()
