"""Express a torso and all four limbs in the measured subject's local frame."""

from dataclasses import dataclass

import cv2
import numpy as np


def softened(v, sigma):
    return cv2.GaussianBlur(np.asarray(v, dtype=float)[:, None], (1, 0), sigma).ravel()


@dataclass
class Leg:
    root: np.ndarray
    foot: np.ndarray
    up: bool
    rear: bool
    far: bool
    unit: float
    slope: float
    penalty: float


@dataclass
class Skeleton:
    back: np.ndarray
    belly: np.ndarray
    legs: list
    score: float


def support(scene, p, back, belly, index, rear, far, pose, avoid):
    """Fit the claw pad to an edge without losing the joint at its other end."""
    step = p.length / 200
    up = pose == "climb" and far
    sign = -1 if up else 1
    edge = p.upper if up else p.lower
    # In a side view the far foreleg recedes behind the near shoulder.
    # A forward offset made a small detached claw appear under the throat.
    tucked = far and not rear and not up
    socket = index - 9 if tucked else index + (5 if far else -3)
    depth = belly[socket] - back[socket]
    flex = (0.67 if far else 0.395) if not up else 0.48
    if pose == "rest":
        flex = 0.73 if far else 0.52
    root_height = back[socket] + depth * flex
    # Distance and bend side are measured between the same two anchors used for rendering.
    preferred = np.clip(depth * (0.49 if far else 0.71), step * 8, step * 21)
    if pose == "rest":
        preferred *= 0.75
    if up:
        preferred = depth * 0.51
    stride = preferred * (0.22 if rear else 0.62)
    if pose == "climb":
        stride = preferred * (0.42 if up else 0.12)
    start = max(2, socket - 8)
    stop = min(p.snout - 9, socket + 21)
    if tucked:
        stop = min(stop, p.shoulder)
    ks = np.arange(start, stop)
    offsets = (ks - socket) * step
    height = (edge[ks] - root_height) * sign
    dx = (offsets - stride) / preferred
    dy = (height - preferred) / preferred
    # Include the adjacent toe pads, so a single contrast spike cannot win.
    x = ks[:, None] + np.arange(-2, 3)
    coords = p.origin + p.axis * (x * step)[:, :, None] + p.down * edge[x][:, :, None]
    u, v = np.rint(coords).astype(int).transpose(2, 0, 1)
    h, w = scene.gray.shape
    actual = scene.near[v.clip(0, h - 1), u.clip(0, w - 1)].mean(axis=1)
    gradient = np.gradient(edge) / step
    cost = 0.41 * dx**2 + 1.22 * dy**2 + 0.13 * abs(gradient[ks]) - 0.24 * actual
    cost += np.maximum(0, 0.35 * preferred - height) / preferred
    if avoid is not None:
        cost += np.clip(1 - abs(ks - avoid) / 7, 0, 1) * 1.3
    k = int(ks[cost.argmin()])
    length = np.clip(sign * (edge[k] - root_height), 0.59 * preferred, 1.22 * preferred)
    # When a recess is too deep, lift the paw instead of stretching it across the gap.
    root = p.origin + p.axis * socket * step + p.down * root_height
    contact = p.origin + p.axis * k * step + p.down * (root_height + sign * length)
    slope = float(np.clip(gradient[k], -0.38, 0.38)) * sign
    return Leg(root, contact, up, rear, far, float(length), slope, float(cost.min())), k


def connect(scene, p, pose):
    """Set joint depths and the neck axis together before comparing candidate poses."""
    # Follow the outer edge, limiting the influence of tall local spikes on the skeleton.
    top = softened(p.upper, 2.4)
    back = 0.67 * top + 0.33 * softened(top, 7)
    depth = softened(p.lower - back, 4.2)
    belly = back + np.clip(depth, 0.058 * p.length, 0.186 * p.length)
    legs = []
    for rear, index in [(True, p.hip), (False, p.shoulder)]:
        other = None
        for far in [False, True]:
            leg, other = support(scene, p, back, belly, index, rear, far, pose, other)
            legs.append(leg)
    section = slice(p.hip, p.brow + 1)
    # Large bends in the body and feet missing the ground count against a candidate.
    axis = 0.45 * back + 0.55 * belly
    curvature = np.abs(np.diff(softened(axis[section], 4.0), 2)).sum() / p.length
    joints = np.mean([min(1.7, j.penalty) for j in legs])
    visibility = p.length / max(scene.gray.shape)
    size = abs((p.shoulder - p.hip) - 40) / 40
    neck = abs((p.brow - p.shoulder) - 37) / 37
    score = 0.17 * visibility - 0.19 * size - 0.06 * neck - 0.21 * joints - 1.6 * curvature
    return Skeleton(back, belly, legs, float(score))
