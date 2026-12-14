"""Composition for the 2026-07-05 diary portrait ('new site who dis') on an 800 x 800 canvas.

Authored as parameters, not traced: a frontal retro computer (CRT monitor on a desktop case,
keyboard in front) whose screen holds five tiny pencil people linked by a causal graph, and
two dashed ghost trails leaking out of the screen. Canvas px, y down. Figure strokes are in
figure-local px with the head centre at the origin.
"""

SEED = 705

# ------------------------------------------------------------------ computer
MONITOR_C = (400.0, 300.0)
MONITOR_TILT = (-1.0, 400.0, 452.0)  # the monitor sits a hair crooked on its neck: degrees, pivot
BEZEL = (206.0, 150.0, 3.6)  # half-width, half-height, superellipse exponent
SCREEN = (181.0, 125.0, 4.6, -3.0)  # same, plus how far the glass sits above the bezel centre
# pen strokes around a closed outline: (start, end, outward offset px) as perimeter fractions,
# 0 = right middle, 0.25 = bottom middle, 0.5 = left middle, 0.75 = top middle; end may pass 1
BEZEL_STROKES = [(0.782, 1.118, 0.0), (1.096, 1.418, 1.2), (0.402, 0.772, -0.8)]
SCREEN_STROKES = [(0.66, 1.172, 0.0), (1.179, 1.672, -0.6)]
WASH_SHIFT = (5.0, 5.0, -5.0)  # the screen wash, printed a touch off register: dx, dy, shrink
LED = (552.0, 437.0, 3.0)

# open pencil strokes as waypoints: (points, ink width, opacity)
NECK = [
    ([(293.0, 446.0), (292.0, 472.0), (289.0, 499.0)], 3.0, 0.9),
    ([(507.0, 446.0), (508.0, 472.0), (511.0, 499.0)], 3.0, 0.9),
    ([(285.0, 498.0), (400.0, 500.5), (515.0, 498.5)], 2.4, 0.8),
]
NECK_FILL = [(293.0, 440.0), (507.0, 440.0), (511.0, 498.0), (289.0, 498.0)]
NECK_HATCH = ((297.0, 451.0, 330.0, 496.0), 62.0, 4.0)  # box x0, y0, x1, y1; angle; spacing
CASE_TOP = (400.0, 499.0, 186.0, 14.0)  # rounded slab: centre, half-width, half-height
CASE_TOP_STROKES = [(0.02, 0.53, 0.0), (0.49, 1.05, 0.5)]  # pen strokes round the slab, as BEZEL_STROKES
CASE_BODY = [(214.0, 487.0), (586.0, 487.0), (586.0, 600.0), (214.0, 600.0)]
CASE_SIDES = [
    ([(214.5, 497.0), (213.0, 540.0), (214.5, 588.0), (224.0, 600.0)], 3.0, 0.88),
    ([(585.5, 497.0), (587.0, 540.0), (585.5, 588.0), (576.0, 600.0)], 3.0, 0.88),
]
BUTTONS = [(260.0, 549.0, 5.4), (281.0, 549.0, 5.4)]
BUTTON_DOT = (298.0, 550.0, 2.2)
DRIVE = [([(498.0, 546.0), (546.0, 545.0)], 3.6, 0.85), ([(501.0, 552.5), (543.0, 552.0)], 1.3, 0.45)]
DRIVE_DOT = (558.0, 548.0, 1.9)

KEYBOARD = {
    "back": (567.0, 244.0, 556.0),  # y, x left, x right
    "front": (634.0, 198.0, 602.0),
    "lip": 10.0,
    # rows: depth fraction from the back edge, number of keys
    "rows": [(0.16, 13), (0.38, 13), (0.6, 12), (0.82, 11)],
    "space": (3, 0.34),  # row holding the space bar, share of that row's width it takes
    "tilt": (0.5, 400.0, 600.0),  # set down a little askew: degrees, pivot
}
SHADOW = (404.0, 655.0, 176.0, 3)  # a few pencil strokes under the keyboard: centre, half-width, rows

# ------------------------------------------------------------------ people on the screen
HEAD = (6.0, 7.4)  # rx, ry
_L = [(-2.3, 7.2), (-2.7, 11.6), (-7.0, 14.4), (-13.6, 16.2), (-17.6, 20.6)]  # neck -> left shoulder
_R = [(2.3, 7.2), (2.7, 11.6), (7.0, 14.4), (13.6, 16.2), (17.6, 20.6)]
POSES = {
    "stand": [
        _L + [(-18.8, 28.0), (-19.2, 40.0), (-18.6, 52.0)],
        _R + [(18.8, 28.0), (19.0, 40.0), (18.4, 52.0)],
        [(-12.8, 28.0), (-12.4, 40.0), (-11.6, 51.0)],
    ],
    "laptop": [
        _L + [(-19.0, 28.0), (-19.6, 35.0), (-16.0, 39.5), (-12.6, 40.0)],
        _R + [(19.0, 28.0), (19.4, 35.0), (16.0, 39.5), (12.6, 40.0)],
        [(-11.0, 27.0), (11.5, 26.6), (12.6, 43.0), (-12.2, 43.4), (-11.0, 27.0), (-6.0, 27.0)],
        [(-30.0, 44.0), (0.0, 44.6), (30.0, 44.0)],
    ],
    "reach": [
        _L + [(-18.8, 28.0), (-19.2, 40.0), (-18.6, 52.0)],
        [(2.3, 7.2), (2.7, 11.6), (8.0, 14.0), (14.0, 14.0), (19.0, 9.5), (23.0, 1.5), (26.0, -7.5), (27.4, -15.0)],
        [(16.6, 22.0), (18.6, 32.0), (18.8, 52.0)],
        [(-12.8, 28.0), (-12.4, 40.0), (-11.6, 51.0)],
    ],
}
# a few marks that make them somebody: local strokes on top of the head
HAIR = {
    "fringe": [[(-6.4, -2.0), (-4.0, -6.4), (1.0, -7.8), (5.6, -5.0), (6.6, -1.0)]],
    "tuft": [[(-1.0, -7.4), (-0.4, -10.6)], [(1.6, -7.2), (3.0, -10.0)]],
}
BUN = (0.6, -10.4, 2.9)  # "bun": a small loop on the crown, local centre and radius
# head x, head y, scale, lean (deg), pose, shoulder width, hair
FIGURES = [
    (282.0, 226.0, 1.14, 3.0, "laptop", 1.0, "fringe"),
    (402.0, 256.0, 1.26, -4.0, "stand", 1.06, None),
    (504.0, 236.0, 1.1, 4.0, "reach", 0.96, "tuft"),
    (294.0, 338.0, 1.02, -3.0, "stand", 0.92, "bun"),
    (494.0, 348.0, 1.06, 2.0, "laptop", 1.0, None),
]

# ------------------------------------------------------------------ the graph
# x, y, radius, kind: "o" hollow, "fill" brown-washed, "ghost" dashed
NODES = {
    "a": (346.0, 200.0, 5.2, "o"),
    "c": (440.0, 196.0, 5.2, "o"),
    "e": (536.0, 210.0, 5.4, "o"),
    "b": (350.0, 302.0, 6.6, "fill"),
    "f": (456.0, 306.0, 5.2, "o"),
    "g": (552.0, 292.0, 6.6, "fill"),
    "h": (368.0, 386.0, 5.2, "o"),
    "j": (430.0, 404.0, 6.4, "fill"),
    "i": (556.0, 404.0, 5.2, "o"),
    "k": (250.0, 396.0, 5.6, "ghost"),
}
# waypoints (node names or points) and style: "arrow", "dash" (soft), "ghost"
EDGES = [
    (["a", (334.0, 236.0), (346.0, 268.0), "b"], "arrow"),
    ([(318.0, 279.0), (334.0, 283.0), "b"], "arrow"),  # the desk of the person at the laptop runs on into the graph
    (["c", (462.0, 224.0), (474.0, 246.0), (464.0, 262.0), (450.0, 256.0), (452.0, 242.0), (466.0, 246.0),
      (464.0, 280.0), "f"], "arrow"),
    (["b", (372.0, 344.0), (420.0, 346.0), "f"], "arrow"),
    (["e", (560.0, 240.0), (548.0, 266.0), "g"], "arrow"),
    (["f", (498.0, 322.0), (530.0, 306.0), "g"], "arrow"),
    (["f", (470.0, 344.0), (444.0, 372.0), "j"], "arrow"),
    (["h", (388.0, 410.0), (408.0, 396.0), "j"], "arrow"),
    (["g", (576.0, 344.0), (548.0, 376.0), "i"], "dash"),
    (["k", (296.0, 410.0), (336.0, 380.0), "h"], "ghost"),
    (["a", (390.0, 184.0), "c"], "dash"),
]

# ------------------------------------------------------------------ leaving the screen
# dashed trails from a screen node out through the bezel, each ending in a node
TRAILS = [
    (["g", (596.0, 300.0), (634.0, 326.0), (668.0, 310.0), (684.0, 286.0)], (694.0, 268.0, 10.0, "ghost")),
    (["b", (316.0, 318.0), (262.0, 310.0), (212.0, 300.0), (176.0, 318.0), (144.0, 316.0)], (130.0, 311.0, 5.2, "o")),
]
# pencil dust: centre, spread, count
SPECKS = [(668.0, 300.0, 46.0, 10), (150.0, 338.0, 40.0, 7), (618.0, 176.0, 36.0, 5), (186.0, 446.0, 30.0, 4),
          (640.0, 470.0, 30.0, 3)]
