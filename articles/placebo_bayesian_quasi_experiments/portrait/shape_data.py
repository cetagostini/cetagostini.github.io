"""Composition for the placebo-test portrait on an 800 x 800 canvas (y grows downward).

Authored, not traced: draw.py builds every mark from these parameters. Most of them are
measured in band coordinates from the knot: u runs along the band (time since the real or
fake intervention), v runs across it (the estimated effect, up = larger). KNOT, NODE and
SPECK_RING are canvas pixels.
"""

SEED = 7

# the region of practical equivalence: a soft paper-cut strip around zero effect
KNOT = (128.0, 500.0)  # where every trajectory starts
TILT = -1.5  # band direction in degrees (negative rises to the right)
BAND_U = (-28.0, 562.0)  # band extent along its axis
BAND_HH = 58.0  # half-height: the practical-equivalence margin

# placebo swarm: slowly mean-reverting random walks, fanned out of the knot like a sheaf
N_PLACEBO = 84
PLACEBO_LEN = (410.0, 540.0)  # where each strand lifts off the paper
STEP = 4.0  # sample spacing along u
PULL = 1 / 600  # mean reversion per px: the fakes keep drifting back to zero
SPREAD = 48.0  # stationary spread across the band, before smoothing
SMOOTH = 2.4  # hand smoothing of each walk, in samples
ESCAPE = (330.0, 470.0, 38.0)  # the false alarm: lift starts at u, ends at u, height above the band

# the real estimate: hidden in the swarm at first, then climbing to the filled node
NODE = (560.0, 192.0)
NODE_R = 20.0
HERO_CTRL = ((0.78, 0.0), (0.45, 0.9))  # cubic control points, as shares of the knot-to-node run (u, v)
HERO_NOISE = 9.0  # swarm-like wander at the knot, fading as the evidence builds

GHOST_R = 13.0  # dashed node at the end of the false alarm

SPECKS = 34  # pencil dust over the paper, in a ring around the band
SPECK_RING = ((392.0, 384.0), (200.0, 310.0))  # ring centre, inner and outer radius
