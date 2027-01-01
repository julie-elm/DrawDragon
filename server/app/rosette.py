"""Find fans of pointed leaves and perch a dragon on their actual axes."""

from dataclasses import dataclass

import cv2
import numpy as np

from .anatomy import connect, softened
from .flank import Flank, Graphite
from .graphite import Pigment, folded, limb, neck, portrait, trace_nape


def hub(gray, green=False):
    # A radial edge at angle a has a gradient perpendicular to a. Correlate
    # double angles to combine both edge polarities. Discount general texture.
    h, w = gray.shape
    scale = min(1.0, 300 / max(w, h))
    if min(h, w) * scale < 64:
        return
    image = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    k = min(image.shape)
    image = cv2.GaussianBlur(image, (3, 3), 0.63)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    mag = gx * gx + gy * gy
    den = 87 if green else 110
    activity = mag / (mag + den**2)
    if activity.mean() < 0.006:
        return
    r = round(k * (0.285 if green else 0.37))
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    radius = x * x + y * y
    window = np.clip(1.0 - (np.sqrt(radius) / r - 0.58) ** 2 * 5.5, 0, 1)
    window /= window.sum()

    def corr(field, kernel):
        return cv2.filter2D(field, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    align = corr((gy * gy - gx * gx) / (mag + den**2), window * (x * x - y * y) / (radius + 1))
    align -= corr(2 * gx * gy / (mag + den**2), window * 2 * x * y / (radius + 1))
    avg = corr(activity, window)
    score = align - (0.12 if green else 0.16) * avg
    score[: int(0.05 * k), :] = score[-int(0.05 * k) :, :] = 0
    score[:, : int(0.05 * k)] = score[:, -int(0.05 * k) :] = 0
    return np.array(cv2.minMaxLoc(score)[3]) / scale, float(score.max())


@dataclass
class Leaf:
    direction: np.ndarray
    path: np.ndarray
    contrast: float

    @property
    def length(self):
        return np.linalg.norm(self.path[-1] - self.path[0])

    def at(self, t):
        i = np.linspace(0.0, 1.0, len(self.path))
        return np.stack([np.interp(t, i, col) for col in self.path.T], axis=-1)


def blades(gray, center):
    """Follow a dark core between two lighter margins at several angular widths."""
    length = min(gray.shape)
    angles = np.arange(720) * np.pi / 360
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    radii = np.linspace(0.055, 0.65, 114) * length
    coords = center + directions[:, None] * radii[None, :, None]
    sample = cv2.remap(
        gray, coords.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)
    height, width = gray.shape
    valid = ((coords >= 0.015 * length) & (coords <= [width - 0.015 * length, height - 0.015 * length])).all(
        axis=-1
    )
    flank = np.maximum.reduce(
        [np.minimum(np.roll(sample, i, 0), np.roll(sample, -i, 0)) for i in [6, 10, 15, 20, 28]]
    )
    contrast = np.clip((flank - sample - 12) / 88, 0, 1) * valid
    # Allow a leaf to bend slightly, but stop before a long break in contrast.
    support = np.maximum.reduce([np.roll(contrast, i, 0) for i in range(-4, 5)])
    strengths = 0.52 * contrast + 0.48 * support
    score = strengths.sum(axis=1) / len(radii)
    keep = (score > np.maximum.reduce([np.roll(score, i) for i in range(1, 10)])) & (score > 0.11)
    keep &= score >= np.maximum.reduce([np.roll(score, -i) for i in range(1, 10)])
    for i in np.flatnonzero(keep):
        hits = np.flatnonzero((support[i] > 0.35) & valid[i])
        if len(hits) < 9 or hits[0] > 13:
            continue
        gaps = np.flatnonzero(np.diff(hits) > 9)
        if len(gaps):
            hits = hits[: gaps[0] + 1]
        if len(hits) < 9:
            continue
        n = hits[-2] + 1
        if n < 14:
            continue
        indices = np.arange(i - 9, i + 10) % 720
        offsets = np.arange(-9, 10)[:, None]
        weights = (contrast[indices, :n] ** 2) * np.exp(-0.044 * offsets**2)
        shift = softened((weights * offsets).sum(axis=0) / (0.2 + weights.sum(axis=0)), 1.9)
        a = (i + shift) * np.pi / 360
        points = center + radii[:n, None] * np.column_stack([np.cos(a), np.sin(a)])
        yield Leaf(
            directions[i], np.vstack([np.linspace(center, points[0], 11, endpoint=False), points]), score[i]
        )


@dataclass
class Perch:
    score: float
    body: Flank
    wing: list[Leaf]
    tail: Leaf


def fans(gray, green=False):
    h, w = gray.shape
    item = hub(gray, green)
    if item is None:
        return
    center, evidence = item
    if evidence < (0.025 if green else 0.055):
        return
    leaves = list(blades(gray, center))
    if len(leaves) < (7 if green else 9):
        return
    # A large angular gap usually means crossing lines or a single striped object.
    angles = np.sort([np.arctan2(*r.direction[::-1]) for r in leaves])
    if np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() > np.pi * (0.66 if green else 0.54):
        return
    blades_above = [r for r in leaves if r.direction[1] < -0.47]
    blades_below = [r for r in leaves if r.direction[1] > 0.58]
    if len(blades_above) < (3 if green else 4) or len(blades_below) < 2:
        return
    if np.ptp([r.direction[0] for r in blades_above]) < 0.85:
        return
    for side in (-1, 1):
        heads = [r for r in leaves if side * r.direction[0] > 0.86 and r.length > min(h, w) * 0.23]
        if not heads:
            continue

        front = sorted(heads, key=lambda r: r.length * (1 - 1.08 * abs(r.direction[1])), reverse=True)
        for head in front[:3]:
            axis = head.direction
            down = side * np.array([-axis[1], axis[0]])
            tail = max(
                blades_below,
                key=lambda r: r.length * max(0, r.direction[1] - 0.39 * abs(r.direction[0] + side * 0.07)),
            )
            above = sorted(blades_above, key=lambda r: -r.direction @ axis)
            length = min(head.length / 0.51, min(h, w) * 0.79)
            rear = center[0] if side == 1 else w - center[0]
            length = min(length, rear / 0.30)
            if length < 0.40 * min(h, w) or tail.length < 0.26 * length:
                continue
            # Keep the leaf junction between hip and shoulder. The muzzle follows
            # the photographed blade. Depth is anatomical, not the width of one leaf.
            shoulder, hip, brow, nose = 110, 65, 147, 191
            origin = center - axis * (89 * length / 200)
            t = (np.arange(201) - 89) * length / 200
            q = head.path - center
            ridge = softened(np.interp(t, q @ axis, q @ down), 3.7)
            mid = (
                ridge
                + np.interp(
                    np.arange(201),
                    [0, hip, 89, shoulder, 129, brow, nose],
                    [0.16, 0.092, 0.019, 0.012, 0.002, 0.009, 0.006],
                )
                * length
            )
            depth = (
                np.interp(
                    np.arange(201),
                    [0, hip, 89, shoulder, 129, brow, nose],
                    [0.05, 0.113, 0.156, 0.122, 0.079, 0.096, 0.019],
                )
                * length
            )
            top = softened(mid - 0.48 * depth, 4)
            bottom = softened(mid + 0.52 * depth, 4)
            p = Flank(
                origin, axis, down, top, bottom, length, 22, hip, shoulder, brow, nose, evidence, "rosette"
            )
            score = (
                evidence
                + length / min(h, w)
                + 0.23 * head.contrast
                - 0.36 * abs(axis[1])
                + 0.15 * tail.length / min(h, w)
            )
            yield Perch(score, p, above, tail)


def foliage(rgb):
    # In a low-contrast crown, green excess can separate overlapping leaves.
    small = cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA).astype(np.int16)
    r, g, b = small.transpose(2, 0, 1)
    if np.mean((g - r > 9) & (g - b > 8)) < 0.035:
        return
    g = cv2.subtract(rgb[:, :, 1], cv2.max(rgb[:, :, 0], rgb[:, :, 2]))
    return cv2.LUT(g, np.clip(203.0 - 5.8 * np.arange(256), 0, 203).astype(np.uint8))


def face_visibility(scene, p):
    """Prefer a readable eye and a muzzle reaching toward a nearby edge."""
    h, w = scene.gray.shape

    def patch(image, point, fraction):
        radius = max(1, round(fraction * p.length))
        x, y = np.rint(point).astype(int)
        return image[max(0, y - radius) : min(y + radius, h), max(0, x - radius) : min(x + radius, w)]

    cheek = patch(scene.gray, p(p.snout - 13, 0.18), 0.033)
    tip = patch(scene.near, p(p.snout, 0.65) + p.axis * 0.014 * p.length, 0.018)
    if not cheek.size or not tip.size:
        return -1
    clear = (cheek.mean() - cheek.std()) / 255
    return 0.41 * clear + 0.12 * tip.mean() + 0.30 * p.axis[1]


def perches(scene, rgb):
    if min(scene.gray.shape) < 160:
        return []
    choices = list(fans(scene.gray))
    if not choices:
        plant = foliage(rgb)
        if plant is not None:
            choices = list(fans(plant, green=True))
    for pose in choices:
        pose.score += face_visibility(scene, pose.body)
    choices.sort(key=lambda pose: -pose.score)
    return [pose for pose in choices if pose.score >= 0.58 * choices[0].score]


def drape_tail(layer, p, tail):
    root = p(p.hip + 3, 0.20)
    end = tail.at(0.93)
    width = np.linalg.norm(root - end)
    if width < 0.22 * p.length:
        layer.rejected = True
        return
    axis = (root - end) / width
    down = np.array([-axis[1], axis[0]])
    if down @ p.axis < 0:
        down = -down
    t = np.linspace(0, 1, 100)
    # Follow the outer leaf at the tip and curve back into the hip near the root.
    projected = (tail.path - end) @ axis
    drape = (tail.path - end) @ down
    offset = softened(np.interp(width * t, projected[::-1], drape[::-1]), 6)
    blend = np.clip((t - 0.35) / 0.65, 0, 1)
    bend = 0.55 * offset * (1 - blend**2 * (3 - 2 * blend)) - min(width, p.length) * 0.215 * np.sin(
        np.pi * t**2
    )
    size = p.length * (0.056 + 0.105 * t**2 + 0.08 * (1 - t) ** 10)
    fraction = np.interp(t, np.linspace(0, 1, 9), [0.44, 0.45, 0.53, 0.667, 0.63, 0.54, 0.56, 0.58, 0.38])
    upper = softened(bend - size * fraction, 2)
    layer.strip("spine", 2, end, axis, down, width, upper, upper + size, 2.1)


def fan_wing(layer, p, rays):
    """Place the primaries along leaves and overlap their bases with two rows of coverts."""
    shoulder = p(p.shoulder, 0.27)
    wrist = rays[0].at(0.42)
    bones = np.array(
        [
            r.at(np.interp(i, [0, 0.24, 0.63, 0.88, 1], [0.56, 0.80, 0.99, 0.97, 0.74]))
            for i, r in zip(np.linspace(0, 1, len(rays)), rays)
        ]
    )
    # Longer gaps between leaves provide space for a second flight feather.
    first = shoulder - 0.034 * p.length * p.down
    rear = p(p.hip, 0.23)

    def line(points, w=1.0, density=222):
        h, width = layer.mask.shape
        if np.any(np.asarray(points) < 1) or np.any(np.asarray(points) >= [width - 1, h - 1]):
            layer.rejected = True
            return
        pts = np.int32(np.rint(np.array(points) * 16))
        cv2.polylines(
            layer.mask, [pts], False, int(density), max(1, round(w * p.length / 560)), cv2.LINE_AA, 4
        )

    t = np.linspace(0, 1, 25)[:, None]

    def arc(a, b, c):
        return (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c

    spine = arc(first, wrist + 0.04 * p.length * p.axis, rear)
    tips = []
    for i, tip in enumerate(bones):
        if i and np.linalg.norm(tip - bones[i - 1]) > p.length * 0.10:
            tips.append(0.5 * (tip + bones[i - 1]) + 0.025 * p.length * p.down)
        tips.append(tip)
    # Coverts overlap the roots, the longer primaries keep the leaf tips.
    count = len(tips)
    tipv = np.array(tips)
    roots = spine[np.rint(np.linspace(0, 24, count)).astype(int)]
    for i in range(count - 1, -1, -1):
        a, b = roots[i], tips[i]
        axis = b - a
        length = np.linalg.norm(axis)
        if length < 0.038 * p.length:
            continue
        cross = np.array([-axis[1], axis[0]]) / length * np.sign(p.axis[0])
        width = min(0.242 * length, 0.068 * p.length)
        c = a + 0.5 * axis + 0.88 * width * cross
        middle = arc(a, c, b)
        span = np.interp(t[:, 0], [0, 0.32, 0.72, 0.95, 1], [0.30, 0.72, 0.67, 0.22, 0])[:, None]
        hull = np.vstack((middle + cross * width * span * 0.85, (middle - cross * width * span)[::-1]))
        cv2.fillPoly(layer.mask, [np.int32(np.rint(hull * 16))], 0, cv2.LINE_AA, 4)
        line(hull, 1.10)
        line(middle[:-1], 0.9, 165)
        for j in range(5, 23, 2):
            for sign in (-1, 1):
                line([middle[j], middle[j + 2] + 0.85 * span[j + 2] * width * sign * cross], 0.65, 120)
    for progress, n in [(0.46, 12), (0.25, 15)]:
        table = np.linspace(0, 1, count)
        for f in np.linspace(0.92, 0.01, n):
            i = round(f * 24)
            a = spine[i]
            b = a * (1 - progress) + progress * np.array([np.interp(f, table, z) for z in tipv.T])
            w = 0.033 * p.length * p.axis
            curve = arc(a - 0.58 * w, b - w, b)
            outline = np.vstack((curve, arc(b, b + 0.74 * w, a + 0.37 * w)))
            cv2.fillPoly(layer.mask, [np.int32(np.rint(outline * 16))], 0, cv2.LINE_AA, 4)
            line(outline, 0.96, 204)
            line([a, 0.2 * a + 0.8 * b], 0.6, 151)
            line(curve[:17] + 0.11 * w, 0.62, 111)
    line(spine, 2.0, 239)
    line(spine + 3 * p.down, 1.2, 165)
    line(arc(shoulder, first - 0.01 * p.length * p.axis, wrist), 2.1, 212)
    line(arc(shoulder + 0.009 * p.axis * p.length, first + 0.01 * p.length * p.axis, bones[0]), 2.1, 230)


def render(scene, pose):
    p = pose.body
    ink = Graphite(scene, p, seed=p.brow)
    layer = Pigment(scene)
    rig = connect(scene, p, "folded")

    for leg in rig.legs:
        leg.foot += p.down * 0.062 * p.length + p.axis * p.length * (0.067 if leg.rear else 0.016)
        leg.unit += 0.062 * p.length
        if leg.far:
            limb(layer, p, leg, False)
    head, draw = portrait(layer, p, "folded", 1)
    collar = neck(layer, p, rig, head, False)
    draw(collar)
    # Occlusion of the far paw must precede the raised wing. Otherwise
    # the throat mask also clears the primaries in front of the shoulder.
    drape_tail(layer, p, pose.tail)
    fan_wing(layer, p, pose.wing)
    trace_nape(layer, p, collar, head)
    for leg in rig.legs:
        if not leg.far:
            limb(layer, p, leg, False)
    torso(ink, layer, p, rig)
    folded(layer, p, "folded", 1)
    drawing = layer.finish(ink)
    if drawing is None:
        return None
    drawing.root.attrib.update(
        {
            "data-subject": "rosette",
            "data-family": "feather",
            "data-pose": "perch",
            "data-profile": "1",
            "data-score": str(round(float(pose.score), 3)),
        }
    )
    return drawing


def torso(ink, layer, p, rig):
    leg = rig.legs
    d = p.down
    u = p.axis
    a, b = p.hip - 5, p.shoulder + 1
    t = np.linspace(0, 1, 69)
    col = a + t * (b - a)
    lower = np.interp(col, np.arange(201), rig.belly)
    height = p.length * 0.175
    top = lower - 0.86 * height
    start = p.origin + u * (a * p.length / 200)
    layer.strip("spine", 0, start, u, d, (b - a) * p.length / 200, top, top + height, 1.3)
    for z in (0.0, 1.0):
        for i in range(a, b - 4, 5):
            ink.line(p(i, z), p(i + 3, z), p(i + 6, z), w=1.6, a=0.81)
    for q in (leg[0], leg[2]):
        ink.line(
            q.root - u * q.unit * 0.18 + d * q.unit * 0.23,
            q.root - u * q.unit * 0.25 - d * 0.21 * q.unit,
            q.root + u * q.unit * 0.23 - d * q.unit * 0.2,
            q.root + u * q.unit * 0.26 + d * q.unit * 0.2,
            w=1.35,
        )
