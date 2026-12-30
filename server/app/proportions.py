"""Approximate projected measurements on the 340px artist contact sheet, in body order.

Each row holds snout, skull, shoulder, hip and the successive bends of the tail.
Only ratios enter the rig. The points never specify a position on a user's photo.
"""

import itertools
from dataclasses import dataclass
from math import dist
from statistics import median


@dataclass(frozen=True)
class Family:
    name: str
    head: float
    neck: float
    tail: float
    wings: str
    build: float


def profile(name, wings, build, *examples):
    ratios = []
    for line in examples:
        parts = [dist(a, b) for a, b in itertools.pairwise(line)]
        total = sum(parts)
        ratios.append((parts[0] / total, parts[1] / total, sum(parts[3:]) / total))
    head, neck, tail = map(median, zip(*ratios))
    return Family(name, head, neck, tail, wings, build)


# Measurements are in projection, so use them as soft preferences, not bone lengths.
FEATHER = profile(
    "feather",
    "feather",
    0.84,
    # Messenger, 2023-12-14 12-57-55 and 2026-12-18 13-48-51
    [(216, 63), (236, 62), (238, 106), (209, 126), (135, 166), (73, 158), (60, 130), (82, 116)],
    [(90, 86), (101, 90), (118, 102), (141, 110), (198, 118), (245, 111)],
)
MEMBRANE = profile(
    "membrane",
    "membrane",
    1.03,
    # Green dragon on the ledge, 2023-12-14 12-57-54
    [(217, 40), (191, 36), (164, 65), (120, 72), (75, 81), (25, 109), (14, 130), (30, 142)],
)
SERPENT = profile(
    "serpent",
    "fin",
    0.65,
    # Resting by the cave, 2026-12-18 19-25-05
    [(264, 151), (242, 163), (180, 158), (105, 168), (45, 187), (14, 181), (7, 167)],
)
HATCHLING = profile(
    "hatchling",
    "folded",
    1.12,
    # Researcher, 03_62426699
    [(77, 36), (100, 31), (117, 76), (163, 98), (238, 122), (303, 136)],
)
ARMORED = profile(
    "armored",
    "membrane",
    1.36,
    # Infernal Dragon, 01_64951955 and 05_64952034
    [(269, 98), (233, 82), (207, 115), (149, 117), (90, 122), (49, 110), (28, 132)],
    [(230, 142), (210, 125), (201, 145), (160, 132), (113, 120), (81, 128), (77, 151)],
)

FAMILIES = (FEATHER, MEMBRANE, SERPENT, HATCHLING, ARMORED)
