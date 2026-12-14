"""Composition for the decision-making-under-contradictions portrait, 800 x 800 canvas.

Authored, not traced: every value below is a hand-chosen parameter. Three ring systems
sit round one small brown node without overlapping one another; each system is placed by
the direction it lies in from the node, so its outer ring clears the node by exactly
CLEARANCE, the same for all three. Going round the node, neighbouring directions are
always less than 180 degrees apart, so no step away from the node gets closer to one
system without getting farther from another: the node is the point of smallest
worst-case distance to the three (the minimax point), and its radius plus CLEARANCE is
that distance.
SVG coordinates: x to the right, y down; angles in degrees, 0 = right, 90 = down.
"""

SEED = 23

NODE = (409.5, 348.5, 28.0)  # the brown node: centre x, y and radius (centres the whole group)
CLEARANCE = 12.0  # paper between the node and the outer ring of every system
LEAN = 0.28  # inner rings slide toward the node by this fraction of their system's radius

# the article's three measurement views, each in its own hand: direction from the node,
# outer radius, ring radii as fractions of it (outermost last)
SYSTEMS = [
    dict(angle=174.0, radius=124.0, rings=(0.23, 0.47, 0.73, 1.0), hand="pencil"),  # regression (MMM)
    dict(angle=-58.0, radius=88.0, rings=(0.34, 0.68, 1.0), hand="dashes"),  # experiment
    dict(angle=50.0, radius=148.0, rings=(0.17, 0.33, 0.5, 0.67, 0.84, 1.0), hand="dots"),  # attribution, the loudest
]

SPECKS = (26, 40.0, 300.0)  # pencil specks: count, nearest and farthest distance from the node
