"""Composition of the risk-optimization portrait on an 800 × 800 canvas.

Authored for this image, not traced: SVG pixels, y pointing down. Outlines are anchor
points that draw.py runs through a centripetal Catmull-Rom spline, so every curve passes
through the listed points. The boy and his apple are drawn in local coordinates around the
top of his crown and placed at BOY_AT; the shot is described by its launch and its
uncertainty, and draw.py integrates the flight paths from those numbers.
"""

SEED = 11

# ----------------------------------------------------------------- the boy, in profile facing left
BOY_AT = (500.0, 266.0)  # canvas position of the local origin, the top of his crown
BOY_SCALE = 1.15  # local px -> canvas px

APPLE = (-20.0, -28.0, 34.0)  # centre x, centre y, radius
APPLE_SQUASH = 0.93  # height / width
STEM = [(-18.0, -56.0), (-16.5, -68.0), (-11.0, -79.0)]
LEAF = ((-13.0, -64.0), (22.0, -80.0), 9.5)  # base, tip, half-width

# open outline from the front of the chest, up the face, over the crown, down the back
BUST = [
    (-122.0, 540.0), (-116.0, 401.0), (-106.0, 341.0), (-84.0, 297.0), (-57.0, 269.0),
    (-38.0, 245.0),  # base of the neck, front
    (-36.0, 229.0), (-40.0, 213.0),  # throat
    (-58.0, 207.0), (-80.0, 201.0),  # under the jaw
    (-91.0, 189.0), (-87.0, 177.0),  # chin
    (-93.0, 168.0), (-89.0, 161.0), (-95.0, 155.0),  # lips
    (-92.0, 146.0), (-103.0, 141.0), (-108.0, 134.0),  # nose
    (-98.0, 120.0), (-87.0, 107.0),  # bridge
    (-91.0, 94.0), (-89.0, 76.0), (-83.0, 52.0), (-69.0, 27.0),  # brow, forehead
    (-40.0, 7.0), (0.0, 0.0), (44.0, 8.0), (77.0, 30.0),  # crown
    (96.0, 64.0), (100.0, 102.0), (92.0, 140.0), (75.0, 172.0),  # back of the head
    (62.0, 199.0), (60.0, 237.0),  # nape
    (82.0, 269.0), (120.0, 299.0), (148.0, 349.0), (166.0, 419.0), (174.0, 540.0),  # back
]
FACE_TOP = (-87.0, 62.0)  # the face line runs up to here, under the fringe
BACK_FROM = (75.0, 172.0)  # the back line starts here, under the hair at the nape
BUST_FADE = (250.0, 380.0)  # the bust fades out between these local heights

# messy hair: closed outline, clockwise from the fringe over the crown to the nape and back
HAIR = [
    (-97.0, 64.0), (-95.0, 44.0), (-84.0, 22.0), (-64.0, 4.0), (-34.0, -8.0), (0.0, -11.0),
    (38.0, -7.0), (72.0, 10.0), (98.0, 38.0), (110.0, 76.0), (112.0, 116.0), (104.0, 150.0),
    (90.0, 176.0), (74.0, 188.0),  # nape
    (62.0, 168.0), (53.0, 136.0), (42.0, 108.0), (26.0, 94.0), (6.0, 92.0),  # around the ear
    (-6.0, 102.0), (-16.0, 88.0), (-32.0, 72.0), (-50.0, 66.0), (-68.0, 70.0), (-86.0, 72.0),  # fringe
]
HAIR_WHORL = (34.0, 22.0)  # strands grow away from here...
HAIR_FALL = 0.9  # ...and fall toward the ground the further they get
HAIR_SWIRL = 0.8  # cowlick: strands near the whorl turn around it
HAIR_SPACING = 7.5  # one strand starts every this many px of hair
HAIR_LEN = (16.0, 44.0)  # strand length range

EYE = (-74.0, 106.0)
BROW = [(-86.0, 88.0), (-75.0, 79.0), (-61.0, 81.0)]  # raised: he has seen the bow
NOSTRIL = [(-100.0, 139.0), (-95.0, 143.0), (-92.0, 141.0)]
MOUTH = [(-89.0, 162.0), (-83.0, 164.0), (-78.0, 167.0)]
SWEAT = (-46.0, 93.0, 4.0, 7.0, -18.0)  # drop at the temple: centre, half-width, half-height, tilt (deg)
EAR = [(20.0, 106.0), (36.0, 112.0), (39.0, 130.0), (28.0, 146.0), (18.0, 144.0)]
COLLAR = [(-41.0, 241.0), (-12.0, 252.0), (24.0, 254.0), (60.0, 244.0)]
COLLAR_DEPTH = 13.0  # rib band below the collar line
SHOULDER = [(-8.0, 289.0), (42.0, 285.0), (82.0, 309.0), (100.0, 369.0), (104.0, 429.0)]

# ----------------------------------------------------------------- the shot (canvas coordinates)
LAUNCH = (150.0, 349.0)  # arrowhead tip: every flight path starts here
AIM_DEG = 38.0  # mean launch angle above the horizontal; the speed is solved to hit the apple
ANGLE_SD = 5.5  # posterior sd of the launch angle, degrees
SPEED_SD = 0.03  # posterior sd of the launch speed, fraction of the mean
ANGLE_SPEED_CORR = -0.3
N_PATHS = 44
BAND_Z = 1.75  # the washed band spans the aim +- this many angle sds
PATH_REACH = 720.0  # misses fly on to this x, fading out past FAN_FADE
FAN_FADE = (520.0, 660.0)
GAP = 7.0  # flight paths stop this far short of the apple or the boy

BOW_HALF = 84.0  # half the stave length
BOW_BEND = 31.0  # how far the tips sit behind the grip at full draw
BOW_GRIP = 26.0  # grip to arrowhead
BOW_DRAW = 74.0  # grip to nock: the drawn string

# ----------------------------------------------------------------- paper
SPECK_BOX = (420.0, 150.0, 610.0, 300.0)  # pencil dust around the target
N_SPECKS = 10
