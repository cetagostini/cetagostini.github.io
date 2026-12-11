"""Composition of the hourly-billing diary portrait on an 800 × 800 canvas.

Authored by hand, not traced: centres, radii and angles that draw.py turns into wobbly
ink strokes. Clock angles run clockwise from 12 o'clock; orbit angles are SVG polar
angles (degrees, 0 = +x, 90 = straight down). Positions "along" an orbit run 0..1.
"""

# the dial: centre and radius of the inked ring
CLOCK = (398.0, 398.0, 200.0)
RING_START = 338.0  # clock angle where the brush lands
RING_OVERSHOOT = 15.0  # degrees drawn past a full turn
RING_MISS = -9.0  # px the closing stroke ends inside the one it started

# hour marks: inner radius, outer radius, brush width
TICK_MAJOR = (138.0, 172.0, 4.6)  # 12, 3, 6, 9
TICK_MINOR = (150.0, 168.0, 3.5)
LOOSE_HOUR = 2  # this mark has come off the dial ...
# ... and drifts out toward the sage dot, shedding size and ink:
# clock angle, radius, turn off the radial (deg, negative = anticlockwise), length, width, opacity
DRIFT = [
    (58.5, 183.0, -20.0, 17.0, 3.5, 0.9),  # the mark itself, slipping out of its slot
    (55.5, 225.0, -64.0, 12.0, 3.0, 0.74),  # past the rim
    (54.0, 248.0, -112.0, 7.0, 2.4, 0.55),
]

# hands: clock angle, length, tail behind the hub, width at the hub, width at the tip
HANDS = [
    (218.0, 104.0, 5.0, 5.4, 1.9),  # hour
    (45.0, 168.0, 5.0, 4.6, 1.4),  # minute
]
HUB = 10.5

# paper cut behind the lower right of the dial, corners clockwise from top left
PAPER = [(492.0, 487.0), (645.0, 406.0), (693.0, 600.0), (506.0, 668.0)]

# thin green arc over the paper: centre, radius, start and end angle
PAPER_ARC = (500.0, 500.0, 128.0, 107.0, 17.0)

# brown orbit on the left: centre, radius, extra radius at mid-sweep, start and end angle
LEFT_ORBIT = (400.0, 400.0, 244.0, 22.0, 219.0, 139.0)
GRAIN_DOT = (0.79, 17.0)  # position along the left orbit, radius

# dotted orbit over the top right: centre, radius at start and end, start and end angle
TOP_ORBIT = (400.0, 400.0, 246.0, 286.0, -94.0, -12.0)
SAGE_DOT = (0.69, 17.5)  # position along the top orbit, radius

# pencil dust below the dial: centre, radius at start and end, start and end angle,
# band width, number of specks
DUST = (400.0, 400.0, 252.0, 292.0, 112.0, 75.0, 15.0, 70)
