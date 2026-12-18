"""Geometry for the 'When Old Roads Look Fine' vector portrait (800 x 800 canvas)."""

import math

SIZE = 800

# Incoming smooth road band entering from the left into the central observation node
ROAD_U = [i / 40 for i in range(41)]
ROAD_TOP = [(145 + 215 * u, 396 - 8 * math.sin(u * math.pi) - 6 * u) for u in ROAD_U]
ROAD_BOT = [(145 + 215 * u, 428 - 8 * math.sin(u * math.pi) - 6 * u) for u in ROAD_U]

# Key nodes: (x, y, radius)
ANCHOR_NODE = (375, 405, 18)   # single file reading
CALM_NODE = (595, 312, 15)     # road that holds
ROUGH_NODE = (595, 472, 24)    # road fracturing beneath the surface

# Scattered pencil specks
SPECKS = [
    (210, 362, 2.2), (265, 456, 1.8), (322, 355, 1.7), (438, 342, 2.0),
    (495, 290, 1.6), (642, 275, 2.1), (668, 338, 1.8), (470, 490, 2.4),
    (525, 540, 2.0), (660, 435, 2.6), (682, 488, 2.1), (638, 545, 2.3),
    (575, 558, 1.7), (695, 456, 1.6), (510, 395, 1.9), (650, 515, 2.8),
]
