"""Composition of the calibration portrait on an 800 x 800 canvas, authored as code.

Nothing here is traced. Anchors are hand-placed points that draw.py threads with
centripetal Catmull-Rom splines and draws as wobbly pencil strokes; hair, clouds, graph
and specks are generated from the parameters below with a seeded RNG. Coordinates are
canvas pixels, y pointing down. The boy is authored in his own frame and placed on the
canvas with FIGURE_PLACE.
"""

# ----------------------------------------------------------------- the boy, seen from behind
FIGURE_PLACE = ((330, 800), 0.9, (5, -10))  # scale about this point, then shift

# hair mass, closed: left of the nape -> up the back of the head -> crown -> temple ->
# above the right ear -> back along the nape hairline
HAIR = [
    (287, 524), (276, 502), (273, 474), (278, 446), (292, 424), (312, 410), (338, 404),
    (364, 409), (386, 422), (399, 440), (403, 458), (396, 466), (384, 470), (376, 490),
    (370, 510), (354, 524), (330, 531), (305, 530),
]
# locks sticking out of the outline: position along it (0-1), height, half-width (px)
TUFTS = [(0.21, 6, 9), (0.29, 10, 10), (0.34, 7, 8), (0.44, 6, 9), (0.92, 4, 6)]
HAIR_WHORL = (346, 440)  # crown whorl the hair flows out of
N_HAIR = 150

EAR = [(380, 474), (389, 466), (397, 472), (397, 488), (391, 501), (381, 506)]
EAR_FOLD = [(388, 477), (391, 487), (387, 496)]
CHEEK = [(403, 460), (409, 476), (408, 494), (400, 508), (388, 518)]  # lost profile: cheek, jaw
NECK_L = [(292, 527), (295, 540), (293, 553)]
NECK_R = [(380, 517), (374, 534), (379, 550)]
# bare skin below the hairline (closed): nape, neck, ear, cheek; washed lightly
SKIN = [
    (292, 524), (295, 540), (294, 553), (334, 558), (378, 550), (382, 524), (398, 512), (408, 494),
    (409, 474), (402, 460), (388, 470), (378, 492), (368, 514), (350, 526), (322, 532),
]

# hood lying on the upper back (closed), the rolled rim around the neck, centre seam
HOOD = [
    (283, 547), (259, 562), (249, 590), (261, 622), (291, 646), (333, 655), (375, 644),
    (405, 618), (417, 586), (407, 558), (385, 546), (335, 552),
]
HOOD_RIM = [(287, 552), (311, 566), (337, 570), (363, 565), (385, 552)]
HOOD_SEAM = [(333, 576), (331, 610), (336, 644)]

BACK_L = [(265, 557), (228, 566), (194, 583), (170, 610), (155, 652), (146, 716), (141, 790)]
BACK_R = [(480, 628), (486, 680), (491, 740), (495, 800)]  # torso side under the raised arm

# raised right arm: shoulder -> inner elbow -> cuff, and armpit -> elbow -> cuff
SLEEVE_IN = [(411, 560), (450, 556), (490, 548), (524, 536), (536, 508), (536, 472), (538, 440)]
SLEEVE_OUT = [(480, 628), (516, 614), (556, 598), (584, 576), (596, 546), (594, 504), (588, 468), (584, 442)]
CUFF_TOP = [(536, 430), (561, 425), (586, 430)]
CUFF_BOTTOM = [(535, 444), (561, 440), (587, 445)]

# hand from the back: wrist -> thumb -> index finger -> knuckles of the curled fingers -> wrist
HAND = [
    (546, 430), (540, 418), (535, 405), (533, 394), (536, 384), (540, 375), (542, 352),
    (545, 333), (547, 323), (551, 317.5), (555.5, 320), (557, 334), (557.5, 352), (558, 366),
    (562.5, 362.5), (567.5, 365.5), (573, 365), (578, 369.5), (582, 379), (583, 396),
    (579, 414), (575, 430),
]
HAND_LINES = [
    [(567.5, 367.5), (567, 377)],  # gaps between the folded fingers
    [(578, 371.5), (577, 380)],
    [(540, 381), (542.5, 392), (540, 404)],  # edge of the thumb
]

# hoodie wash (closed), a little off the ink lines like a paper cut-out
COAT = [
    (139, 800), (144, 712), (154, 652), (169, 610), (193, 583), (228, 566), (259, 560),
    (285, 548), (335, 553), (385, 547), (413, 560), (450, 556), (490, 548), (524, 536),
    (536, 508), (536, 472), (536, 432), (586, 430), (590, 468), (596, 504), (597, 546),
    (585, 577), (556, 599), (516, 615), (481, 630), (486, 680), (491, 740), (497, 800),
]
COAT_SHIFT = (-5, 4)
COAT_OPACITY = 0.4
# pencil shading inside the hoodie (closed): under the hood, down the left back, under the arm
SHADE = [
    [(262, 628), (292, 650), (334, 660), (376, 648), (402, 622), (396, 662), (336, 684), (276, 666)],
    [(176, 606), (200, 590), (186, 640), (174, 700), (158, 716), (158, 650)],
    [(440, 612), (482, 630), (490, 700), (458, 696), (446, 652)],
]
FADE = (612, 784)  # canvas heights between which the figure fades out

# ----------------------------------------------------------------- the sky
# causal graph: x, y, radius. X is the channel an experiment moves, Y the outcome
NODES = {
    "X": (540, 262, 18),
    "Y": (425, 190, 19),
    "Z": (618, 148, 16),
    "W": (268, 118, 16),
    "V": (160, 218, 14),
    "M": (666, 302, 15),
}
SEEN = ("X", "Y")  # what the experiment shows: drawn solid, in front of the clouds
SIGHT = 6  # dots trailing from the fingertip toward X
# from, to, bend (signed, fraction of the edge length)
EDGES = [
    ("X", "Y", -0.10),
    ("Z", "X", 0.12),
    ("Z", "Y", 0.14),
    ("W", "Y", -0.12),
    ("V", "W", -0.12),
    ("X", "M", -0.12),
]

# clouds: anchors along the top, left to right; each pair is one scallop
CLOUDS = [
    [(122, 282), (128, 262), (148, 246), (176, 236), (198, 227), (234, 222), (268, 230), (290, 246), (310, 264),
     (318, 282)],
    [(588, 350), (596, 326), (620, 310), (650, 300), (682, 304), (708, 320), (720, 346)],
]
CLOUD_BULGE = 0.40
CLOUD_SAG = 6  # how far the soft base dips below the chord

# pencil dust: cluster centre, spread (x, y), count
SPECKS = [(352, 290, 30, 10, 6), (588, 236, 30, 24, 7), (700, 214, 22, 30, 5), (120, 168, 20, 26, 5)]
