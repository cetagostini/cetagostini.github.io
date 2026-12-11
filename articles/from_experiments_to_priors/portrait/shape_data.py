"""Composition of the "From experiments to priors" portrait on an 800 x 800 canvas.

Authored as parameters, not traced from the old bitmap. The mountain is a normal density,
so every landform below is a curve the draw script evaluates; the hikers are placed by
where they stand on it. Lengths are in canvas pixels, angles in degrees.
"""

SEED = 11

# the ridge (and x axis) both densities stand on
GROUND_Y = 556.0
GROUND_X = (62.0, 738.0)

# vague default prior: wide, low, dashed ghost bell (about the same area as the mountain)
WIDE = {"mu": 382.0, "sigma": 245.0, "height": 151.0, "x": (70.0, 730.0)}
# its soft brown wash, a little off register from the dashed line, fading toward the edges
VAGUE = {"shift": (-3.0, 3.0), "opacity": 0.55}

# the prior an experiment buys you: narrow and tall, drawn as the mountain (truncated at
# +-cut sigmas so its foot lands on the ground inside the margins)
NARROW = {"mu": 400.0, "sigma": 126.0, "height": 294.0, "cut": 2.5}
SNOW = {"depth": 0.25, "teeth": 6, "drip": (7.0, 14.0)}  # cap depth as a share of the peak height
# lee face: a ridge crease from the snow line to the ground, shaded to its right; its wash
# sits a few px off the pencil crease
CREASE = {"top": 0.16, "bottom": 1.1, "bow": -18.0, "wash_shift": 4.0}  # x in sigmas from the peak; px
HATCH = {"angle": 64.0, "gap": 4.4, "length": (12.0, 50.0)}

# summit sign: two posts either side of the peak and a blank board
SIGN = {"post_dx": 13.0, "lift": 32.0, "board_w": 58.0, "board_h": 27.0, "tilt": -3.0, "corner": 3.5}

# footpath up the lit face: waypoints as (x from the peak, height above the ground); it
# starts at the experiment (a treated node, its dashed counterfactual offset by "ghost")
# and ends under the climber's back foot
TRAIL = {"way": ((-205.0, 2.0), (-82.0, 36.0), (-172.0, 80.0), (-72.0, 128.0), (-118.0, 172.0)),
         "node_r": 9.0, "ghost": (-27.0, -1.5)}

# hiker figure in local units (u forward, v up, from the hip), scaled by HIKER_SCALE
HIKER_SCALE = 1.45
BODY = {
    "hip_h": 26.0, "thigh": 14.0, "shin": 14.0, "shoulder": (0.6, 18.5), "upper_arm": 10.0,
    "forearm": 10.0, "head": (1.8, 29.4), "head_r": 6.2, "pom_r": 2.3,
    "jacket": ((-5.8, -2.6), (5.4, -2.6), (6.6, 6.0), (6.2, 14.0), (4.0, 20.0), (0.0, 21.6),
               (-4.6, 20.6), (-6.3, 12.0), (-6.1, 3.0)),
    "pack": (-13.6, -3.6, 4.0, 25.5, 3.2),  # u0, u1, v0, v1, corner radius
    "flap": ((-13.4, 20.5), (-9.0, 19.6), (-4.6, 20.8)),
    "strap": ((-4.8, 19.4), (0.2, 20.8), (4.2, 15.0), (4.6, 6.0)),
}
# placed by the hip's horizontal offset from the summit; facing +1 walks right; lean and
# gaze (eye direction above straight ahead) in degrees. Left: the climber, leaning into
# the slope on a pole. Right: the one who made it, a hand on the sign.
HIKERS = (
    {"dx": -72.0, "facing": 1, "lean": 14.0, "stride": 6.2, "jacket": "green-soft", "pack": "brown",
     "beanie": "brown", "arm": "pole", "gaze": 18.0},
    {"dx": 50.0, "facing": -1, "lean": 3.0, "stride": 6.0, "jacket": "brown", "pack": "green-soft",
     "beanie": "green-soft", "arm": "sign", "gaze": -8.0},
)

RUG = {"n": 34, "gap": 8.0, "len": (6.0, 11.0)}  # draws from the mountain's density, ticked under the axis
