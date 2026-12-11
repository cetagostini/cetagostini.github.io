"""Composition for the decision-making-under-contradictions portrait, 800 x 800 canvas.

Authored, not traced: every value below is a parameter or a hand-placed control point.
A traveller seen from behind stops at a fork; the signpost in front of him carries three
arrow boards that disagree; roads leave the junction left, right and back the way he came,
and an unsigned dashed trail climbs to a small colosseum on a paper-cut sun.
SVG coordinates: x to the right, y down.
"""

SEED = 23

# ground in perspective: road width shrinks linearly to nothing at the horizon
HORIZON = 226.0
ROAD_K = 0.115  # road width = ROAD_K * (y - HORIZON)
JUNCTION = (448.0, 608.0)  # road edges stop short of it, so the fork reads as one open patch

# ----------------------------------------------------------------- signpost
POST_BASE = (446.0, 586.0)
POST_TOP = (441.0, 158.0)
POST_HALF = 6.5  # half the pole width
CAP = 7.0  # height of the flat cap on the pole
# arrow boards: mount height on the pole, pointing direction in degrees (0 = right,
# 90 = down), reach past the pole, board height, tail behind the pole, and the pictogram
# painted on it instead of a place name: the article's three measurement views, each
# sending the traveller a different way (fitted line = regression, flask = experiment,
# touchpoint chain = attribution)
BOARDS = [
    (194.0, 199.0, 158.0, 42.0, 22.0, "experiment"),
    (258.0, 10.0, 160.0, 44.0, 24.0, "regression"),
    (322.0, 151.0, 126.0, 40.0, 20.0, "attribution"),
]
GLYPH_SCALE = 1.2  # pictogram units -> px

# ----------------------------------------------------------------- roads
# centreline waypoints in walking order; "gap" is a stretch (fractions of the road's
# length) where the surface has broken away
ROADS = [
    dict(pts=[(250, 820), (300, 736), (370, 670), (448, 610)], gap=None),  # the way he came
    dict(pts=[(448, 608), (380, 570), (300, 528), (220, 492), (140, 462), (60, 438), (-20, 418)],
         gap=None),  # off to the left
    dict(pts=[(450, 610), (556, 616), (660, 630), (770, 656), (840, 670)], gap=(0.5, 0.58)),  # off to the right
]
TRAIL = [(462, 598), (520, 546), (530, 474), (572, 400), (590, 320), (598, 248)]  # unsigned, dashed

# ----------------------------------------------------------------- destination
COLOSSEUM = (600.0, 228.0, 112.0)  # base centre x, y and width
# top of the ruin, (fraction of the width, height): full three tiers on the left,
# stepping down where the outer ring has fallen
RUIN = [(0.0, 48.0), (0.55, 48.0), (0.6, 43.0), (0.67, 40.0), (0.73, 32.0), (0.81, 29.0),
        (0.88, 21.0), (1.0, 18.0)]
TIERS = (16.0, 31.0)  # cornice heights between the arcade rows
N_ARCHES = 7
SUN = (606.0, 178.0, 58.0)  # paper-cut disc behind it: centre and radius
HALO = (600.0, 182.0, 80.0, 198.0, 292.0)  # dotted arc round the sun: centre, radius, from/to (deg)
HILLS = [(66, 229), (120, 219), (180, 211), (245, 218), (305, 226), (356, 230)]  # far ridge, left of the post

# ----------------------------------------------------------------- traveller
# local units: origin on the ground between the heels, about 215 units tall; limbs are
# skeleton points with widths, the other parts are outline points for a spline
TRAVELLER = (318.0, 696.0, 1.2)  # ground point, scale
LEGS = [
    ([(-16.0, -100.0), (-16.5, -70.0), (-15.0, -40.0), (-14.0, -13.0)], [26.0, 22.0, 19.0, 15.0]),
    ([(16.0, -100.0), (17.0, -70.0), (16.5, -40.0), (15.5, -13.0)], [26.0, 22.0, 19.0, 15.0]),
]
SHOES = [(-14.5, -7.0, 11.0, 6.5), (16.5, -7.0, 11.0, 6.5)]  # cx, cy, rx, ry
TORSO = [(0, -169), (-20, -167), (-34, -162), (-41, -152), (-39, -128), (-35, -104), (-33, -91),
         (0, -88), (33, -91), (35, -104), (39, -128), (41, -152), (34, -162), (20, -167)]
HEAD = (3.0, -197.0, 17.5, 20.5, 10.0)  # cx, cy, rx, ry, tilt (deg): looking up at the boards
EARS = [(-14.5, -195.0, -1), (20.5, -192.0, 1)]  # x, y, side
NECK = [[(-6.0, -182.0), (-6.5, -166.0)], [(9.0, -181.0), (9.5, -166.0)]]
# sleeves run shoulder -> elbow -> wrist; the hands are drawn on top of the sleeve ends
ARM_DOWN = ([(-38.0, -157.0), (-46.0, -123.0), (-44.5, -92.0)], [15.0, 13.0, 10.5])
HAND_DOWN = [(-49.5, -93.0), (-50.5, -86.0), (-49.0, -79.5), (-44.5, -76.5), (-40.0, -79.0), (-38.5, -86.0),
             (-39.5, -93.0)]
ARM_UP = ([(38.0, -157.0), (60.0, -183.0), (40.0, -203.0)], [15.5, 13.0, 11.0])
# the hand on his head, seen from the back: wrist, knuckles, fingertips curled into the hair
HAND = [(35.5, -198.5), (29.5, -201.0), (22.5, -203.5), (16.0, -205.5), (12.5, -209.5), (13.5, -214.5),
        (17.5, -218.5), (24.5, -220.0), (31.5, -218.0), (38.5, -213.5), (44.5, -207.0)]
FINGER_GAPS = [((27.0, -208.0), (16.5, -209.5)), ((28.5, -213.0), (18.5, -215.0))]
PACK = [(-26, -170), (0, -172), (26, -170), (32, -161), (34, -136), (33, -110), (28, -98),
        (0, -95), (-28, -98), (-33, -110), (-34, -136), (-32, -161)]
PACK_FLAP = [(-33, -148), (-16, -139), (0, -136), (16, -139), (33, -148)]
PACK_POCKET = [(-20, -129), (0, -130), (20, -129), (22, -117), (20, -107), (0, -106), (-20, -107),
               (-22, -117)]
PACK_HANDLE = [(-7, -170), (-5, -177), (5, -177), (7, -170)]
SHADOW = (2.0, -1.0, 52.0, 8.0)  # ground shadow under the feet: cx, cy, rx, ry

# ----------------------------------------------------------------- ground
VIGNETTE = (420.0, 450.0, 400.0)  # centre, radius: roads and grass fade out before the edges
TUFTS = [(500, 584), (404, 586), (232, 502), (606, 596), (700, 700), (528, 674), (210, 580),
         (676, 570)]  # grass ticks; they shrink with distance
