"""Composition of the Baby Steps portrait on an 800 × 800 canvas.

Authored as parameters, not traced from a bitmap: draw.py turns them into pencil, cut-out
and marker marks. Pixels, y pointing down; angles in degrees, clockwise.
"""

SEED = 5  # seeds one numpy generator per component: every wobble, stroke and particle

# toddler: sits in profile facing right, one arm raised toward the graph. The silhouette
# is a smooth union of shapes, merged in list order:
#   (group, kind, geometry, blend px)
#   spline  closed Catmull-Rom curve through the listed points
#   circle  (cx, cy, r)
#   ellipse (cx, cy, rx, ry, angle)
#   cone    (x0, y0, r0, x1, y1, r1): round-ended limb tapering from r0 to r1
# The group decides how the outline is drawn; outlines stay open where groups meet.

HEAD = [  # clockwise from the crown: forehead, button nose, lips, chin, jowl, nape, occiput
    (205, 240), (252, 245), (289, 266), (306, 296), (309, 322), (314, 339), (323, 349),
    (316, 360), (310, 367), (314, 377), (308, 386), (307, 397), (297, 410), (276, 422),
    (248, 430), (214, 420), (176, 406), (142, 381), (126, 341), (130, 296), (150, 262),
    (174, 246),
]

TODDLER = [
    ("head", "spline", HEAD, 0),
    ("body", "ellipse", (222, 504, 64, 80, 10), 6),  # torso, narrower than the head
    ("body", "ellipse", (205, 606, 88, 50, 0), 22),  # nappy seat
    ("leg", "cone", (255, 612, 36, 338, 606, 27), 14),
    ("leg", "cone", (338, 606, 26, 404, 630, 19), 6),  # knee a little up
    ("leg", "ellipse", (419, 614, 15, 27, -18), 8),  # foot, toes up
    ("arm", "cone", (240, 470, 22, 318, 466, 17), 8),
    ("arm", "cone", (318, 466, 17, 376, 416, 12), 4),
    ("arm", "circle", (388, 404, 17), 6),  # mitten hand, no fingers
]
FACE_WEIGHT = 0.45  # the face side of the head carries less pencil than the skull

# outline: (layered passes, depth px) per group; SPLIT x divides a group's outline into a
# firm front (face, belly) and a looser back
OUTLINE = {"head": (6, 11.0), "body": (4, 9.0), "leg": (3, 6.0), "arm": (3, 5.0)}
SPLIT = {"head": 236, "body": 222}

TUFT = [(214, 241), (210, 222), (218, 206), (233, 205), (239, 217), (230, 225), (222, 217)]  # hair curl
EAR = (198, 360, 15, 20, -12)  # ellipse the ear arc follows
EYE = (281, 330, 4.2, 3.4)  # cx, cy, rx, ry

# calculator: flat cut-out standing at the toddler's feet, local frame centred on the body

CALC_CENTER = (568, 564)
CALC_ANGLE = 4.0
CALC_SIZE = (138, 184, 18)  # width, height, corner radius
SCREEN = (-51, -74, 51, -43, 7)  # u0, v0, u1, v1, corner radius
KEYS = (-51, -30, 4, 5, 21, 16, 5)  # u0, v0, columns, rows, key width, key height, radius
KEY_GAP = (6.0, 5.8)
TALL_KEY = (3, 3)  # column, row of the key that spans two rows

# graph rising out of the calculator: (cx, cy, r)

NODES = {
    "a": (560, 226, 21),
    "b": (680, 262, 21),
    "c": (606, 344, 21),
}
FILLED = (466, 330, 20)  # the first thing found, just past the toddler's hand: the one warm accent
GHOST_NODE = (686, 160, 19)  # not found yet
# edges between node keys ("y" is the filled node, "g" the ghost): (from, to, bend px)
ARROWS = [("y", "a", -8), ("y", "c", 8), ("a", "b", -8)]
GHOST_EDGES = [("g", "b", -8)]  # unobserved link, no head
TENTATIVE = [("c", "b", 8)]  # the edge not discovered yet

# particles: lift off the calculator's top edge and drift toward the graph, specks and
# dashes first, small rings as they near the nodes. edge: span of the top edge they leave
# from (calculator frame); targets: nodes they drift to (repeats weight a node); lift: px
# below its node where a drift's upright rise turns toward it

STREAM = dict(n=54, edge=(-44, 44), targets=("y", "c", "c", "y", "a"), lift=30)

FLOOR = [(84, 660), (300, 658), (520, 661), (696, 659)]  # faint pencil floor line
