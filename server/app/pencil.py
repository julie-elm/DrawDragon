"""Graphite pressure, second passes and anatomy-aware stroke validation."""

import re

import numpy as np


def echo(pts, normal, width):
    """Use the curve direction and span to vary grain without randomizing a second render."""
    start, end = pts[0], pts[-1]
    phase = start[0] * 0.37 + start[1] * 0.19 + end[1] * 0.29
    t = np.linspace(0.075 + 0.04 * np.cos(phase), 0.92 + 0.05 * np.sin(phase), 10)[:, None]
    points = np.broadcast_to(np.array(pts), (len(t), len(pts), 2))
    while points.shape[1] > 1:
        points = (1 - t[:, None]) * points[:, :-1] + t[:, None] * points[:, 1:]
    wobble = 0.34 * np.sin(phase + np.arange(len(t)) * 2.36) + 0.26 * np.cos(phase * 5 + t[:, 0] * 3.0)
    return points[:, 0] + normal * (width * (wobble - 0.65))[:, None]


def accepted(drawing, faces):
    """Reject off-frame marks and any stroke envelope touching a detected face."""
    h, w = faces.shape
    flipped = "transform" in drawing.ink.attrib
    blocked = np.any(faces)
    if blocked:
        mask = faces[:, ::-1] if flipped else faces
        totals = mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
        totals = np.pad(totals, ((1, 0), (1, 0)))
    outside = 0
    count = 0
    for layer in (drawing.edges, drawing.ink):
        for path in layer:
            coords = np.fromstring(re.sub("[MLQCZ,]", " ", path.get("d")), sep=" ").reshape(-1, 2)
            if not len(coords):
                continue
            x, y = coords.min(axis=0)
            a, b = coords.max(axis=0)
            count += 1
            if x < 0 or y < 0 or a >= w or b >= h:
                outside += 1
            if blocked:
                left, right = max(0, int(x) - 5), min(w, int(a) + 6)
                top, bottom = max(0, int(y) - 5), min(h, int(b) + 6)
                if left < right and top < bottom:
                    hits = (
                        totals[bottom, right]
                        - totals[top, right]
                        - totals[bottom, left]
                        + totals[top, left]
                    )
                    if hits:
                        return False
    return count > 0 and outside / count < 0.012
