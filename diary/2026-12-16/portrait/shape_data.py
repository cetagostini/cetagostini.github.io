"""Composition of the PyMC-Marketing diary portrait on an 800 × 800 canvas.

Authored by hand, not traced: centres, radii and counts that draw.py turns into pencil
and marker strokes. One emblem: a pencil tangle (people, reviews, the back and forth)
feeding a single warm node (the first library), which branches out in marker arrows to
the next projects. One arrow is dashed: work that is still open.
"""

# pencil tangle on the left: centre, half-width, half-height, number of strokes
TANGLE = (300.0, 374.0, 88.0, 76.0, 38)

# pencil strands flowing from the tangle into the warm node: count, spread at the tangle (px)
STRANDS = (16, 42.0)

# the one warm accent: centre and radius
SEED = (444.0, 352.0, 24.0)

# outlined nodes the work branches out to: centre, radius, arrow bend (px, + bends clockwise)
BRANCHES = [
    (586.0, 232.0, 20.0, -22.0),
    (624.0, 352.0, 20.0, -6.0),
    (582.0, 470.0, 20.0, 20.0),
]

# the dashed, still-open branch: centre, radius, arrow bend
OPEN_BRANCH = (500.0, 540.0, 19.0, 24.0)

# particles riding each arrow: count per arrow, scatter across the arrow (px)
PARTICLES = (26, 11.0)
