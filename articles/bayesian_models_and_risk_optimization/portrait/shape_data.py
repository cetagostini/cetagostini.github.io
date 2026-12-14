"""Composition of the risk-optimization portrait on an 800 × 800 canvas.

Authored for this image, not traced: SVG pixels, y pointing down. The sheaf is not drawn by
hand: draw.py throws N_PATHS shots from the start node, each with a launch angle and speed
drawn from the posterior below (gravity = 1 px per unit time squared), and lets the
arrivals at AIM_X decide where every stroke ends and how it is styled.
"""

SEED = 20

# ----------------------------------------------------------------- the two nodes
START = (210.0, 561.0, 23.0)  # centre x, centre y, radius: every path leaves this node
TARGET_R = 18.0  # the brown-washed target node, level with the mean shot's tip and just past it
TARGET_GAP = 8.0  # paper between the longest tips and the target node

# ----------------------------------------------------------------- the posterior of the shot
AIM_X = 540.0  # outcomes are read where the paths cross this x
AIM_Y = 300.0  # the mean shot passes through (AIM_X, AIM_Y); its launch speed is solved for that
AIM_DEG = 58.0  # mean launch angle above the horizontal: the mean shot peaks before AIM_X
ANGLE_SD = 5.0  # posterior sd of the launch angle, degrees
SPEED_SD = 0.065  # posterior sd of the launch speed, fraction of the solved speed: slow shots fall short
ANGLE_SPEED_CORR = 0.0
N_PATHS = 48  # shots drawn as pencil strokes
N_DENSITY = 40000  # shots behind the arrival density (never drawn)
CORE = (0.15, 0.85)  # arrival quantiles drawn as the heavier core; the rest are thin tails
BOLD_SHARE = 0.22  # share of core strokes pressed harder

# the tips trace the arrival density: a shot arriving at the mode runs BELL_DEPTH px past
# AIM_X, the thin tails stop near it, so the front of the sheaf is a low bell on its side
BELL_DEPTH = 56.0

# ----------------------------------------------------------------- risk
THRESHOLD_Q = 0.06  # the dashed line sits at this arrival quantile: the share of shots that arrive below it
THRESHOLD_SPAN = (455.0, 680.0)  # x extent of the dashed line; below it, in that span, strokes turn dashed
RISK_RUN = 92.0  # shots that arrive below the line keep falling for this much path past AIM_X

# ----------------------------------------------------------------- paper
SPECK_BOX = (450.0, 220.0, 690.0, 520.0)  # pencil dust around the arrivals
N_SPECKS = 10
