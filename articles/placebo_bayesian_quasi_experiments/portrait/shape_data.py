"""Composition for the placebo-test portrait on an 800 x 800 canvas (y grows downward).

Authored, not traced: draw.py builds every mark from these parameters. The story runs
left to right: an observed series passes two placebo windows, reaches an Erlenmeyer
flask and becomes the surface of its serum. At the intervention a crack splits the glass
from the base up; right of the crack the serum stands higher (the claimed effect) while a
dashed counterfactual carries on at the old level inside a narrow credible band.
"""

SEED = 11

# Erlenmeyer flask, symmetric about cx: rim -> flared lip -> neck -> shoulder -> cone -> base
FLASK = {
    "cx": 400.0,
    "lip_y": 154.0,  # top of the rim
    "lip_hw": 45.0,  # rim half-width
    "neck_top": 172.0,  # where the flared lip meets the neck
    "neck_hw": 33.0,
    "shoulder_y": 306.0,
    "base_y": 568.0,
    "base_hw": 152.0,
    "r_lip": 8.0,  # fillet radii at lip, shoulder and base corners
    "r_shoulder": 40.0,
    "r_base": 22.0,
    "rim_ry": 7.0,  # half-height of the mouth ellipse
}
LEVEL_PRE = 478.0  # serum level left of the crack: the series as it was
LEVEL_POST = 414.0  # serum level right of the crack: the claimed lift
MENISCUS = 3.0  # how far the surface climbs the glass
BUBBLES = [(344.0, 522.0, 8.0), (380.0, 546.0, 4.5), (452.0, 504.0, 5.0), (318.0, 550.0, 3.6), (447.0, 453.0, 3.4)]
RISING = [(391.0, 124.0, 5.5), (409.0, 97.0, 4.0), (397.0, 76.0, 2.8)]  # bubbles above the mouth

# the crack, from the base up past the shoulder (the intervention): short kinks near the
# base where it started, longer runs above, then a fork and a few side splits
CRACK = [(422.0, 575.0), (419.0, 563.0), (424.0, 553.0), (418.0, 540.0), (421.0, 530.0), (416.0, 512.0),
         (419.0, 501.0), (413.0, 483.0), (418.0, 471.0), (415.0, 459.0), (421.0, 443.0), (416.0, 430.0),
         (418.0, 419.0), (412.0, 402.0), (418.0, 386.0), (415.0, 375.0), (421.0, 358.0), (417.0, 347.0),
         (423.0, 332.0)]
CRACK_W = (4.0, 1.2)  # stroke width at the base and at the fork
CRACK_BRANCHES = [
    [(423.0, 332.0), (416.0, 318.0), (419.0, 306.0), (412.0, 293.0)],
    [(423.0, 332.0), (434.0, 323.0), (439.0, 312.0), (437.0, 303.0)],
    [(418.0, 386.0), (429.0, 381.0)],
    [(413.0, 483.0), (403.0, 477.0), (398.0, 467.0)],
    [(416.0, 430.0), (428.0, 424.0), (433.0, 416.0)],
    [(419.0, 563.0), (409.0, 560.0)],
]
CHIPS = [(431.0, 584.0, 2.4), (412.0, 588.0, 1.8), (440.0, 576.0, 1.5)]  # glass grit under the base

# observed series before the flask: noisy pencil line drifting up to the serum level
SERIES_X0 = 70.0
SERIES_STEP = 11.0
DRIFT = 34.0  # px lower at the left edge than at the flask
SWING = 10.0  # slow swings (seasonality, shocks)
JITTER = 3.4  # point-to-point noise
# placebo windows: earlier, untreated stretches tested with a fake intervention, each a soft
# paper-cut with the dashed forecast that still drifts off the observed series inside it
# (start x, length, end offset, tilt in degrees)
PLACEBO = [(102.0, 52.0, -22.0, -3.0), (202.0, 50.0, 19.0, 2.0)]
WINDOW_HH = 36.0  # half-height of a placebo window

# after the flask
POST_X1 = 660.0  # observed series ends in the filled node
CF_X1 = 684.0  # dashed counterfactual ends in the ghost node
POST_RISE = 14.0  # the observed series keeps climbing a little
CF_TREND = -6.0  # counterfactual keeps the pre-period drift (negative = up)
BAND = (2.0, 15.0)  # credible-band half-width at the crack and at CF_X1
NODE_R = 11.0

SPECKS = 64  # pencil dust over the paper, in a ring around the flask
SPECK_RING = ((400.0, 380.0), (250.0, 360.0))  # ring centre, inner and outer radius
GRIT = 14  # glass dust around the crack
