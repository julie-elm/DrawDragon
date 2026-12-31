"""Neck proportions and paired attachment curves in the photographed surface frame."""

from dataclasses import dataclass

import numpy as np

from .anatomy import softened


@dataclass
class Head:
    nape: np.ndarray
    jaw: np.ndarray
    skull_depth: float


@dataclass
class Neck:
    base: np.ndarray
    width: float
    back: np.ndarray
    throat: np.ndarray
    join: float  # Longitudinal coordinate of the nape, in [0,1].


def fit_neck(p, rig, head):
    """Keep the back attached to the nape and the throat attached to the jaw.

    The photographed ridge controls the bend. Its absolute thickness is only a
    soft suggestion: a broad road or mountain cannot dictate the width at the skull.
    """
    step = p.length / 200
    start = p.shoulder - 12
    base = p.origin + p.axis * (start * step)
    width = float((head.jaw - base) @ p.axis)
    join = float((head.nape - base) @ p.axis) / width
    if not 0 < join < 1:
        raise ValueError("Head landmarks out of order")
    t = np.linspace(0, 1, 129)
    positions = start + t * width / step
    ridge = np.interp(positions, np.arange(len(rig.back)), rig.back)
    belly = np.interp(positions, np.arange(len(rig.belly)), rig.belly)
    nape = (head.nape - base) @ p.down
    jaw = (head.jaw - base) @ p.down
    # Limit the lower attachment to the shoulder. Narrow smoothly after
    # leaving the wing, reaching the thinnest point just behind the cheek.
    depth = head.skull_depth
    chest = (rig.legs[2].root - base) @ p.down + 0.40 * rig.legs[2].unit
    shoulder_depth = np.clip(chest - ridge[0], 0.91 * depth, 1.29 * depth)
    start_y = chest - shoulder_depth
    s = np.clip((t / join - 0.065) / 0.935, 0, 1)
    thickness = 0.64 * depth + (shoulder_depth - 0.64 * depth) * (1 - s) ** 1.77
    # Detrend the image curve. A smooth residual keeps real relief between
    # the fixed landmarks, even when the head points up across a steep edge.
    guide = softened(0.80 * ridge + 0.20 * belly, 5)
    neutral = guide[0] * (1 - s) + np.interp(join, t, guide) * s
    bend = np.clip(guide - neutral, -0.44 * depth, 0.56 * depth)
    back = (1 - s) * start_y + s * nape + np.sin(np.pi * s) * 0.76 * bend
    # Turn smoothly into the back of the skull. Use the same tangent for
    # both edges, preventing a triangular wedge where a steep surface ends.
    pivot = 0.60
    fraction = np.clip((s - pivot) / (1 - pivot), 0, 1)
    pivot_y = np.interp(pivot, s, back)
    tangent = np.gradient(back) * (join * 0.935 * (len(t) - 1))
    slope = np.interp(pivot, s, tangent) * (1 - pivot)
    q = fraction
    blended = pivot_y + (nape - pivot_y) * q * q * (3 - 2 * q) + slope * q * (1 - q) ** 2
    back = np.where(s > pivot, blended, back)
    throat = back + thickness
    # Continue underneath the mane. This part is independent of the back
    # so the visible scutes can reach the lower jaw with no second outline.
    # Leave the sample just beyond the nape at full taper. A linear sampler
    # must not mix an under-jaw sample into the last visible neck segment.
    blend_start = t[min(len(t) - 2, np.searchsorted(t, join))]
    under = np.clip((t - blend_start) / (1 - blend_start), 0, 1)
    throat += under**2 * (3 - 2 * under) * (jaw - nape - 0.64 * depth)
    throat[-1] = jaw
    return Neck(base, width, back, throat, join)
