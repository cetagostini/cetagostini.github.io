"""Composition of the calibration portrait on an 800 x 800 canvas, authored as parameters.

Nothing here is traced. The knot is a trefoil curve with its bottom lobe opened into two tails,
authored in knot units (the closed trefoil spans about -3..3, y pointing up) and laid on the
canvas by PLACE, SCALE and TURN. The two nodes and the unseen crossing are canvas pixels, y
pointing down; draw.py carries the nodes into the knot frame to steer the tails.
"""

SEED = 23

# ----------------------------------------------------------------- the knot frame
PLACE = (372.0, 350.0)  # canvas point of the knot-frame origin
SCALE = 66.0  # px per knot unit
TURN = -24.0  # degrees: the whole thread rises to the right

# ----------------------------------------------------------------- the knot
OPEN = 0.5  # half-width (radians of the trefoil parameter) of the cut in the bottom lobe
LOBE = (0.3, 20.0)  # lobe asymmetry: amount and the direction (degrees) of the biggest lobe
TILT = -10.0  # degrees the knot leans inside its frame
CINCH = (0.18, 1.6)  # pull toward the exit: share and radius (knot units)

# ----------------------------------------------------------------- the two ends
NODE = (712.0, 388.0)  # the brown-washed node holding the pulled end
NODE_R = 19.0
TAUT_FROM = (1.3, -3.9)  # knot units: from here the pulled end runs dead straight to NODE
GHOST = (132.0, 642.0)  # the dashed node holding the loose end
GHOST_R = 17.0
GHOST_GAP = 1.6  # knot units of dashed thread between the ghost and the frayed end
SLACK = 1.6  # knot units the loose end keeps heading away from the ghost before it sags into the knot
HOOK = 1.4  # knot units: how far each tail keeps the knot's own heading before bending away

# ----------------------------------------------------------------- the thread
STRANDS = 3  # the paths an effect travels: direct and through the two channels it feeds
SPACING = 4.8  # px between strands in the knot
MERGE = 70.0  # px over which the strands close into one line before the taut stretch
FRAY = (1.2, 120.0)  # extra spread at the loose end and the length (px) it fades over
UNDER_GAP = 18.0  # px of paper left on each side where the thread passes under itself
UNSEEN_CROSSING = (346.0, 244.0)  # canvas px: the crossing nearest this point is left open, neither pass on top
# pencil weight along the thread, from the loose end to the knot exit: opacity and width
TENSION = {"at": (0.0, 0.2, 0.75, 1.0), "opacity": (0.28, 0.72, 0.82, 0.9), "width": (1.1, 1.7, 1.9, 2.0)}

# ----------------------------------------------------------------- the measurement
TICK_GAP = 12.0  # px between tick marks on the taut stretch
TICKS = (3.5, 7.5, 5)  # minor and major tick length (px), a major tick every n

SPECKS = 22  # pencil dust round the knot
SPECK_SPREAD = 130.0  # px
