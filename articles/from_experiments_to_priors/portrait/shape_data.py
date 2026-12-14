"""Composition of the "From experiments to priors" portrait on an 800 x 800 canvas.

Authored as parameters, not traced from a bitmap. Every curve is a normal density standing on
one ground line, which the draw script evaluates. Lengths are in canvas pixels.
"""

SEED = 31

# the axis every bell stands on
GROUND_Y = 616.0
GROUND_X = (100.0, 700.0)

# the vague default prior: wide, low and left of centre, a dashed ghost fading out past the margins
VAGUE = {"mu": 322.0, "sigma": 150.0, "x": (60.0, 740.0)}
# the experiment-informed prior: narrow and tall where the evidence fell, truncated at +-cut
# sigmas so its feet land on the ground
INFORMED = {"mu": 446.0, "sigma": 44.0, "height": 318.0, "cut": 2.4}
# the bells in between keep the informed bell's area (narrower means taller). Each step is "q"
# times the last, so the lines pile up toward the informed bell; "tremor" is the hand wobble
# (px) and "passes" the pencil strokes of the first and the last of them
STEPS = {"n": 8, "q": 0.78, "tremor": (5.0, 0.6), "passes": (3, 1)}

# soft brown washes, a little off register from the pencil lines: a thin "layer" under every
# bell in between (they build up where the bells crowd) and a fuller one under the informed bell
UNDER = {"shift": (4.0, 3.0), "layer": 0.07, "opacity": 0.3}
# the point estimate resting on the peak ("lift": gap in px between the apex and the node)
NODE = {"r": 16.0, "lift": 1.5}

# the experiment: a small handful of marks falling into the informed bell, as
# (dx from its mean, y, radius, opacity, trail length)
DROPS = ((-30.0, 148.0, 4.2, 0.55, 26.0), (14.0, 128.0, 3.9, 0.5, 22.0), (26.0, 184.0, 4.6, 0.7, 32.0),
         (-15.0, 200.0, 4.9, 0.8, 38.0), (5.0, 236.0, 5.3, 0.9, 44.0))
# pencil dust around the falling marks: count, box (x0, y0, x1, y1)
SPECKS = ((12, (380.0, 106.0, 520.0, 260.0)),)
