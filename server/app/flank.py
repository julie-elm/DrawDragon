"""Fit a continuous flank from paired image boundaries, with the wing folded into it."""

from dataclasses import dataclass

import cv2
import numpy as np

from .articulation import Drawing, NoSilhouette, perpendicular, quadratic, xy
from .pencil import accepted
from .poses import _sources
from .silhouette import seam


def smooth(samples, sigma):
    return cv2.GaussianBlur(samples.astype(float)[:, None], (1, 0), sigma).ravel()


@dataclass
class Flank:
    origin: np.ndarray
    axis: np.ndarray
    down: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    length: float
    tail: int
    hip: int
    shoulder: int
    brow: int
    snout: int
    score: float
    kind: str

    def __call__(self, x, f=0):
        k = min(199, max(0, x))
        j = int(k)
        t = k - j
        top = (1 - t) * self.upper[j] + t * self.upper[j + 1]
        bottom = (1 - t) * self.lower[j] + t * self.lower[j + 1]
        return self.origin + self.axis * (x * self.length / 200) + self.down * (top + f * (bottom - top))


def profile(scene, subject, flip, *, extended=False):
    length = subject.length
    size = max(scene.gray.shape)
    if length < (0.32 if extended else 0.43) * size:
        return None
    t, b = subject.top, subject.bottom
    if flip:
        t, b = t[::-1], b[::-1]
    across = (b - t).mean(axis=0)
    down = across / max(1, np.linalg.norm(across))
    axis = np.array([down[1], -down[0]]) * (-1 if flip else 1)
    origin = t[0]
    positions = np.arange(201)
    top = np.interp(positions, positions[::2], (t - origin) @ down)
    bottom = np.interp(positions, positions[::2], (b - origin) @ down)
    if extended:
        if axis[1] > 0.70:
            return None
    elif abs(axis[1]) > 0.70 or abs(axis[0]) < 0.66:
        return None
    h, w = scene.gray.shape
    # Look for the belly on the next coherent, nearly parallel boundary.
    # This can be an interior boundary of a larger subject.
    if np.percentile(bottom - top, 65) > 0.19 * length:
        y = np.linspace(0.035, 0.24, 75)[:, None] * length
        grid = origin + axis * (positions * length / 200)[:, None] + (top + y)[:, :, None] * down
        image = cv2.GaussianBlur(scene.gray.astype(np.float32), (0, 0), 1.6)
        levels = cv2.remap(
            image, grid.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        grad = abs(np.gradient(levels, axis=0))
        paths, cost = seam(
            np.log1p(grad / 2) - 5 * abs(y / length - 0.128) - (top + y > bottom + 0.016 * length) * 1.8
        )
        if cost < 0.26:
            return None
        bottom = top + smooth(y[paths, 0], 2.7)
    top, bottom = smooth(top, 1.35), smooth(bottom, 1.6)
    thickness = bottom - top
    if np.median(thickness) < 0.066 * length:
        return None
    # The head ends where the photographed surface tapers. The ridge behind it
    # supports the eye socket. Keep an unbroken neck leading back to the shoulder.
    slope = np.gradient(top)

    def pick(lo, hi, preferred, weight, evidence):
        idx = positions[lo:hi]
        metric = evidence[idx] - abs(idx - preferred) * length * weight - 2 * abs(slope[idx])
        return int(idx[metric.argmax()])

    nose = pick(154, 198, 181, 0.00067, -abs(thickness - 0.039 * length))
    brow = pick(nose - 46, nose - 29, nose - 37, 0.0013, -top + 0.39 * thickness)
    shoulder = pick(max(69, brow - 54), brow - 21, brow - 36, 0.00096, -top + 0.44 * thickness)
    hip = pick(max(41, shoulder - 53), shoulder - 23, shoulder - 39, 0.00088, -top + 0.31 * thickness)
    tail = pick(6, min(26, hip - 16), 10, 0.00091, -0.7 * top - 0.34 * thickness)
    occupied = slice(tail, nose + 1)
    if np.min(thickness[occupied]) < 0.021 * length or np.ptp(top[occupied]) > 0.335 * length:
        return None
    if abs(top[nose] - top[brow]) > 0.136 * length or top[nose] < top[brow] - 0.03 * length:
        return None
    if np.percentile(abs(slope[occupied]), 96) > 0.0085 * length:
        return None
    x, y = (
        (origin + axis * (positions * length / 200)[:, None] + top[:, None] * down)[occupied]
        .round()
        .astype(int)
        .T
    )
    if x.min() < 3 or y.min() < 3 or x.max() >= w - 3 or y.max() >= h - 3:
        return None
    trace = scene.near[y, x].mean()
    # Ignore orientations where the snout ends on a jump in the boundary.
    facial = top[brow : nose + 1]
    if np.ptp(facial) > 0.14 * length or max(abs(np.diff(facial))) > 0.016 * length:
        return None
    if np.max(thickness[brow : nose + 1]) > 2.65 * thickness[brow]:
        return None
    if np.min(thickness[shoulder : brow + 1]) < 0.033 * length:
        return None
    score = subject.quality + 0.26 * trace + 0.23 * length / size
    score += 1.1 * (thickness[brow] - thickness[nose]) / length
    score -= 1.1 * abs(np.median(thickness[occupied]) / length - 0.126)
    score -= (0.17 if extended else 0.62) * abs(axis[1])
    score -= 0.7 * np.sum(abs(np.diff(slope[occupied]))) / length
    if extended:
        contour = bottom[occupied]
        bx, by = (
            (origin + axis * (positions[occupied] * length / 200)[:, None] + contour[:, None] * down)
            .round()
            .astype(int)
            .T
        )
        lower_support = scene.near[by.clip(0, h - 1), bx.clip(0, w - 1)].mean()
        if lower_support < 0.24 or np.ptp(contour) > 0.41 * length:
            return None
        score += 0.16 * (lower_support - 0.45)
    if trace < 0.5 or score < (0.925 if extended else 1.04):
        return None
    return Flank(
        origin, axis, down, top, bottom, length, tail, hip, shoulder, brow, nose, float(score), subject.kind
    )


class Graphite:
    """Pressure, soft graphite and tiny light-catching strokes share a surface frame."""

    def __init__(self, scene, p, seed=None):
        self.body = p
        self.adaptive = seed is not None
        self.draw = Drawing(scene.gray)
        self.draw.scale = np.clip(p.length / 670, 0.66, 1.8)
        self.dark = "#16141a"
        self.light = "#fcf9f2"
        self.random = np.random.default_rng(seed if seed is not None else p.hip + p.brow + p.shoulder)
        self.scale = self.draw.scale

    def line(self, *points, w=1.5, a=0.8, light=False):
        tone = self.light if light else self.dark
        start, end = points[0], points[-1]
        norm = perpendicular(end - start)
        length = np.linalg.norm(norm)
        if length < 0.45:
            return
        if self.adaptive and w >= 1.15 and not light:
            x, y = np.rint((start + end) * 0.5).astype(int)
            gray = self.draw.gray
            if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0] and gray[y, x] < 93:
                # A faint chalk edge makes graphite legible on dark material.
                if gray[y, x] < 52:
                    tone = "#c0bdb3"
                    a *= 0.65
                else:
                    direction = norm / length
                    glow = "M" + xy(start - direction * self.scale) + "L" + xy(end - direction * self.scale)
                    if len(points) == 2:
                        self.draw.path(glow, 0.89, 0.31, "#ece4d7")
        norm /= length
        if len(points) == 2:
            points = (start, (start + end) * 0.5, end)
        cmd = "Q" if len(points) == 3 else "C"
        unit = self.scale * w
        perturb = self.random.normal(0, 0.29, 2) * min(2, unit)
        controls = [q + perturb for q in points[1:-1]]
        second = [q + norm * unit * (1.9 if cmd == "Q" else 1.29) for q in reversed(controls)]
        d = (
            "M"
            + xy(start)
            + cmd
            + " ".join(xy(q) for q in [*controls, end])
            + cmd
            + " ".join(xy(q) for q in [*second, start])
            + "Z"
        )
        self.draw.path(d, min(w * 0.17, 0.42), a, tone, True)
        if length > 19 and w > 1.0:
            d = (
                "M"
                + xy(start + perturb)
                + cmd
                + " ".join(xy(q - 0.64 * norm * unit) for q in controls)
                + " "
                + xy(end)
            )
            self.draw.path(d, 0.68, a * 0.49, tone)
            if length > 36:
                # A few broken graphite grains in the margin left by the side of the lead.
                samples = np.linspace(0.067, 0.941, min(72, int(length / 1.82)))
                c = samples[:, None]
                line = (1 - c) ** 2 * start + 2 * (1 - c) * c * controls[0] + c**2 * end
                if cmd == "C":
                    line = (
                        (1 - c) ** 3 * start
                        + 3 * c * (1 - c) ** 2 * controls[0]
                        + 3 * (1 - c) * c * c * controls[1]
                        + c**3 * end
                    )
                other = line + norm * ((0.37 + 0.65 * self.random.normal(size=len(line)))[:, None]) * unit
                self.draw.path("M" + " ".join(xy(q) for q in other), 0.53, a * 0.47, tone)

    def shadow(self, start, mid, end, spread, a=0.28):
        for factor, alpha in ((1.0, 0.38), (0.6, 0.52), (0.23, 0.72)):
            d = f"M{xy(start)}Q{xy(mid)} {xy(end)}Q{xy(mid + factor * spread)} {xy(start)}Z"
            self.draw.path(d, 0.18, a * alpha, self.dark, True)

    def facet(self, *points, a=0.8, light=False):
        self.draw.path(
            "M" + " ".join(xy(q) for q in points) + "Z", 0.25, a, self.light if light else self.dark, True
        )

    def ridge(self, stop=None):
        p = self.body
        # A separate throat study supplies the contour beyond the shoulder.
        end = p.snout if stop is None else stop
        for f, span in ((0, range(p.tail, end + 1)), (1, range(p.hip, end + 1))):
            self.draw.trace([p(j, f) for j in span], 1.22, 0.56)
        for i in range(p.tail, end - 5, 4):
            q = p(i)
            r = p(i + 4)
            self.line(q, p(i + 2), r, w=0.97, a=0.6)
            self.line(p(i, 0.018), p(i + 3, 0.03), w=0.96, a=0.53, light=True)


def head(ink, pose="folded"):
    p = ink.body
    draw = ink.line
    brow, nose = p.brow, p.snout
    span = nose - brow
    u = p.axis * (p.length * span / 200)
    v = p.down * np.clip(p.lower[brow] - p.upper[brow], 0.33 * np.linalg.norm(u), 0.65 * np.linalg.norm(u))
    # Keep the nasal ridge and chin on the two actual edges, even when the head tilts.
    crown = p(brow)
    tip = p(nose)
    depth = min(p.lower[nose] - p.upper[nose], np.linalg.norm(v) * 0.59)
    depth = max(depth, 0.22 * np.linalg.norm(v))

    def h(s, t):
        x = brow + s * span
        mid = crown + (tip - crown) * s
        return mid + (p(x) - mid) * (0.67 if 0 <= s <= 1 else 0.27) + t * v * (1 - 0.5 * max(0, s))

    # Reuse a small contrasting spot for the iris when there is one.
    patches = np.array(
        [[h(a, b) for a in np.linspace(0.139, 0.362, 18)] for b in np.linspace(0.155, 0.39, 11)], np.float32
    )
    original = cv2.remap(
        ink.draw.image, patches, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(float)
    contrast = abs(original - cv2.GaussianBlur(original, (0, 0), 2))
    yy, xx = np.mgrid[-5:6, -9:9]
    cy, cx = np.unravel_index((contrast - 0.24 * xx**2 - 0.48 * yy**2).argmax(), contrast.shape)

    def eye(s, t):
        return h(s + (cx - 9) * 0.012, t + (cy - 5) * 0.021)

    sleepy = pose == "rest"
    armored = pose in ("climb", "mantle")
    # Low brow, raised horn sheaths and a smaller second horn.
    for i in (1, 0):
        foot = h(0.15 - 0.12 * i, 0.095 + 0.13 * i)
        end = h(-0.41 - 0.14 * i, -0.158 + 0.13 * i)
        bend = foot - 0.265 * u + (0.065 + 0.074 * i) * v
        if sleepy:
            end = h(-0.34 + 0.017 * i, 0.051 + 0.17 * i)
            bend = h(-0.113, 0.117 + 0.093 * i)
        elif armored:
            end = h(-0.31 - 0.16 * i, -0.37 + 0.24 * i)
            bend = h(-0.188, -0.027 + 0.15 * i)
        floor = foot + 0.19 * v
        ink.shadow(foot, bend, end, 0.34 * v, 0.62)
        draw(foot, bend, end, w=1.84)
        draw(end, bend + 0.235 * v, floor, w=1.4)
        draw(foot - 0.05 * u, bend + 0.076 * v, end, w=1.18, a=0.83, light=True)
        for t in np.linspace(0.08, 0.72, 8):
            q = quadratic(foot, bend, end, t)
            draw(q, q - 0.032 * u, q - 0.017 * u + v * (0.18 * (1 - t)), w=0.95, a=0.74)
    # Dark socket under a broken shelf, eyelids, iris slit and a pinpoint glint.
    if sleepy:
        draw(eye(0.084, 0.243), eye(0.229, 0.436), eye(0.377, 0.21), w=2.91)
        draw(eye(0.161, 0.302), eye(0.236, 0.374), eye(0.352, 0.26), w=1.36, a=0.92, light=True)
        draw(eye(0.051, 0.133), eye(0.169, 0.071), eye(0.314, 0.162), w=1.25)
        ink.shadow(eye(0.083, 0.247), eye(0.238, 0.397), eye(0.393, 0.201), -0.078 * v, 0.52)
        for t in (0.15, 0.19, 0.228):
            draw(eye(t, 0.303), eye(t - 0.039, 0.38), w=1.05)
    else:
        a, b = eye(0.13, 0.239), eye(0.385, 0.247)
        ink.shadow(eye(0.033, 0.15), eye(0.32, 0.23), eye(0.51, 0.29), 0.39 * v, 0.88)
        draw(eye(-0.04, 0.093), a, eye(0.247, 0.138), eye(0.41, 0.241), w=2.29)
        draw(eye(0.07, 0.12), eye(0.25, 0.105), eye(0.41, 0.208), w=1.37, light=True)
        draw(a, eye(0.222, 0.501), b, w=2.36)
        draw(a, eye(0.249, 0.149), b, w=2.32)
        ink.facet(
            eye(0.154, 0.252),
            eye(0.235, 0.22),
            eye(0.339, 0.243),
            eye(0.292, 0.307),
            eye(0.247, 0.346),
            eye(0.207, 0.314),
            light=True,
            a=0.93,
        )
        draw(eye(0.25, 0.226), eye(0.3, 0.275), eye(0.267, 0.331), w=2.69, a=0.94)
        ink.facet(eye(0.223, 0.212), eye(0.277, 0.221), eye(0.256, 0.35), eye(0.232, 0.309), a=0.97)
        draw(eye(0.21, 0.247), eye(0.236, 0.259), light=True, w=1.31, a=1)
        draw(eye(0.16, 0.38), eye(0.205, 0.466), eye(0.304, 0.418), w=1.12, light=True, a=0.74)
    for i in range(4):
        x = 0.39 + i * 0.069
        draw(h(x, 0.15), h(x - 0.027, 0.21), h(x + 0.021, 0.246), w=1.25)
    # Upper and lower jaw follow the jaw line; permit a slight overhang at the snout.
    jaw = tip + p.down * depth * 0.61
    draw(h(0.45, 0.064), h(0.67, 0.043), h(0.771, 0.03), w=1.74, a=0.8)
    draw(h(0.73, 0.03), h(0.776, -0.026), h(0.981, -0.045), tip, w=1.74)
    draw(tip, tip + 0.031 * u + 0.038 * v, jaw + 0.02 * u - 0.059 * v, jaw, w=1.93)
    draw(h(0.804, 0.174), h(0.841, 0.052), h(0.928, 0.157), w=3.63)
    draw(h(0.802, 0.161), h(0.819, 0.032), h(0.914, 0.093), w=1.09, light=True)
    start = h(0.178, 0.55)
    mid = h(0.48, 0.75)
    draw(start, mid, jaw, w=2.62)
    ink.shadow(start, mid, jaw, -0.084 * v, 0.72)
    draw(h(0.242, 0.589), mid - 0.039 * v, jaw - 0.026 * v, w=1.17, light=True)
    draw(h(0.155, 0.623), h(0.311, 0.924), jaw - 0.13 * u + 0.143 * v, jaw, w=2.13, a=0.84)
    draw(h(0.235, 0.716), h(0.446, 0.871), jaw - 0.068 * u + 0.081 * v, jaw, w=1.02, light=True, a=0.71)
    draw(jaw - 0.192 * u + 0.12 * v, jaw - 0.093 * u + 0.091 * v, jaw, w=1.12)
    ink.shadow(h(0.145, 0.63), mid + 0.115 * v, jaw, -0.12 * v, 0.65)
    for i in range(0 if sleepy else 3):
        t = 0.55 + i * 0.153
        q = quadratic(start, mid, jaw, t)
        ink.facet(q, q + 0.031 * u, q + 0.013 * u + (0.046 + 0.032 * (i % 2)) * v, a=0.69, light=True)
    for i in range(3):
        start = h(0.159 - 0.014 * i, 0.346 + 0.113 * i)
        end = h(-0.16 - 0.046 * i, 0.433 + 0.171 * i)
        bend = h(-0.026, 0.509 + 0.108 * i)
        draw(start, bend, end, w=1.77)
        draw(end, bend + 0.099 * v, start + 0.078 * v, w=1.1, a=0.75)
        ink.shadow(start, bend, end, 0.156 * v, 0.58)
        draw(end, bend + 0.049 * v, start + 0.07 * v, w=1.05, light=True, a=0.56)
    draw(h(0.05, 0.46), h(0.019, 0.68), h(0.29, 0.782), w=1.76)
    # Neck vanishes into a throat made by the lower edge of the subject.
    neck = p.shoulder + 4
    gap = brow - neck
    draw(p(neck, 0.38), p(neck + 0.36 * gap, 0.38), h(-0.18, 0.62), h(0.038, 0.54), w=1.34, a=0.65)
    draw(p(neck, 0.89), p(neck + 0.43 * gap, 0.98), h(-0.11, 0.96), h(0.29, 0.759), w=1.63)
    for j in range(13):
        t = j / 13
        pos = neck + gap * t
        q = p(pos, 0.81)
        draw(q - 0.022 * u, p(pos - 0.85, 0.925), p(pos + 1.68, 0.96), w=1.28, a=0.73)
        draw(q, p(pos - 0.5, 0.901), p(pos + 1.61, 0.94), w=0.92, a=0.56, light=True)
    for i in range(6):
        x = neck + (i + 0.36) * 0.116 * gap
        end = p(x - 2) - v * (0.069 + 0.1 * np.sin(i * 0.71) ** 2)
        draw(p(x - 2), p(x - 1) - 0.047 * v, end, w=1.35)
        draw(end, p(x + 1.7, -0.018), p(x + 3), w=1.77)


def plumage(ink):
    p = ink.body
    draw = ink.line
    # Wing follows the shoulder's incline, folding back to the hip.
    joint = p.shoulder
    end = max(p.tail + 0.36 * (p.hip - p.tail), p.hip - 0.53 * (joint - p.hip))
    span = joint - end

    def w(s, f):
        return p(joint - s * span, f)

    # Contour contrast inside the flank determines the fold of the longest feathers.
    xgrid = np.linspace(0, 1, 86)
    ygrid = np.linspace(0.09, 0.89, 42)
    grid = np.array([[w(s, t) for s in xgrid] for t in ygrid], np.float32)
    luma = cv2.remap(ink.draw.gray, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    target = 0.71 - 0.52 * xgrid**2
    variation = abs(np.gradient(luma.astype(float), axis=0))
    seam_idx, _ = seam(np.log1p(variation) - 6.5 * abs(ygrid[:, None] - target))
    foldline = 0.67 * smooth(ygrid[seam_idx], 2.7) + 0.33 * target
    draw(w(-0.019, 0.31), w(0.086, 0.004), w(0.219, 0.023), w(0.34, 0.057), w=2.2, a=0.92)
    for layer, count in [(0, 13), (1, 12), (2, 9)]:
        previous = None
        for i in range(count):
            t = (i + 1) / count
            spread = (0.994, 0.794, 0.65)[layer]
            away = spread * (0.08 + 0.91 * t)
            depth = foldline[round(85 * away)] * [1, 0.61, 0.345][layer] + 0.007 + 0.024 * np.sin(8 * t)
            start = w(0.68 * away - 0.078 * (1 - t), depth * 0.22 + 0.042 * (1 - t))
            tip = w(away, depth + 0.025 * np.sin(21 * t + layer))
            bend = w(0.86 * away, depth * (0.84 - 0.3 * t))
            chord = tip - start
            if previous is None:
                previous = (joint, start, w(0.026, depth * 0.81))
            notch = quadratic(previous[1], (previous[1] + previous[2]) * 0.5, previous[2], 0.79 + 0.1 * t)
            side = notch - tip
            ink.shadow(start, bend, tip, side * 1.04, 0.59)
            draw(start, bend, tip, w=1.22 if layer == 0 else 0.87, a=0.79)
            draw(
                tip,
                tip + 0.22 * side + 0.127 * chord,
                notch + 0.17 * chord,
                notch,
                w=1.83 if layer == 0 else 1.15,
            )
            draw(
                start + 0.05 * chord + 0.12 * side,
                bend + 0.19 * side,
                tip + 0.13 * side,
                w=1.08,
                a=0.6,
                light=True,
            )
            if layer < 2:
                for j in range(5):
                    a = 0.37 + 0.085 * j
                    seed = quadratic(start, bend, tip, a)
                    draw(seed, seed + 0.141 * chord + 0.31 * side, w=0.86, a=0.67)
            previous = (away, start, tip)
    draw(w(0.0, 0.32), w(-0.064, 0.44), w(0.07, 0.6), w=2.13)
    draw(w(0.005, 0.296), w(-0.041, 0.409), w(0.071, 0.562), w=1.21, light=True)
    # Reveal the darker edge of a second wing only where there is another crest.
    at = p.upper
    left, right = int(end), int(joint)
    tip = left + int(np.argmin(at[left:right]))
    if tip < right - 6 and at[right] - at[tip] > 0.038 * p.length:
        draw(w(0.03, 0.25), p(tip + 3, -0.08), p(tip, 0), w=1.45, a=0.76)


def tail(ink):
    p = ink.body
    draw = ink.line
    base = p.hip + 3
    tip = p.tail
    n = base - tip
    u = p.axis * (n * p.length / 200)
    v = p.down * np.median(p.lower[tip:base] - p.upper[tip:base])

    def at(t, offset=0):
        return p(tip + n * t, 0.16 + 0.28 * t + t * t * 0.22 + offset)

    for start in range(0, 10, 2):
        t = start / 10
        a, b, c = at(t), at(t + 0.1), at(t + 0.2)
        mid = 2 * b - 0.5 * (a + c)
        ink.shadow(a, mid, c, -0.23 * v, 0.54)
        draw(a, mid, c, w=2.0)
        draw(a - 0.018 * v, mid - 0.036 * v, c - 0.034 * v, w=1.22, a=0.73, light=True)
    for i in range(12):
        t = 0.19 + i * 0.063
        a = at(t)
        draw(a, a - 0.038 * v + 0.02 * u, a - (0.08 + 0.075 * t) * v + 0.032 * u, w=1.11, a=0.8)
    # Plume bends around the outermost small crest.
    root = at(0.229)
    for i in range(6):
        t = i / 5
        end = p(tip + 2.7 * t, 0.035 + 0.28 * t) - u * (0.038 - 0.047 * t)
        mid = p(tip + 0.065 * n, 0.018 + 0.237 * t)
        ink.shadow(root, mid, end, 0.091 * v, 0.53)
        draw(root, mid, end, w=1.86, a=0.83)
        draw(end, mid + 0.08 * v, root, w=1.04, light=True, a=0.62)


def fold(ink, k, hind, far, pose="folded"):
    p = ink.body
    draw = ink.line
    scale = min(p.length * 0.108, 1.13 * (p.lower[k] - p.upper[k]))
    u = p.axis * scale
    d = p.down * scale
    stride = scale * 200 / p.length
    q = p(k, 0.49 if not far else 0.72)
    elbow = p(k + (0.12 if hind else -0.4) * stride, 0.817)
    foot = p(k + (-0.46 if hind else 0.18) * stride, 0.961)
    if far:
        foot = p(k + (0.152 if hind else 0.33) * stride, 0.92)
        elbow = p(k + (0.31 if hind else -0.026) * stride, 0.844)
    if pose == "rest":
        elbow = p(k - 0.31 * stride, 0.883)
        foot = p(k + (-0.08 if hind else 0.55) * stride, 0.955)
    if pose == "climb":
        # Reach to opposite sides of a vertical edge and hook the claws over it.
        q = p(k, 0.34 if far else 0.57)
        elbow = p(k - (0.36 if hind else 0.18) * stride, 0.18 if far else 0.84)
        foot = p(k + (0.07 if hind else 0.32) * stride, 0.026 if far else 0.961)
        if far:
            d = -d
    power = 0.52 if far else 0.95
    # Folding wrist reaches the measured lower edge, claws curl beneath it.
    outside = elbow - 0.093 * u + 0.019 * d
    inside = elbow + 0.111 * u - 0.005 * d
    draw(q - 0.154 * u, q - 0.123 * u - 0.134 * d, q + 0.068 * u, w=1.42, a=0.82 * power)
    draw(q - 0.154 * u, q - 0.336 * u - 0.08 * d, elbow - 0.198 * u, outside, w=2.32, a=0.93 * power)
    draw(
        q + 0.055 * u,
        q + 0.276 * u - 0.041 * d,
        elbow + 0.29 * u - 0.018 * d,
        inside,
        w=1.94,
        a=0.9 * power,
    )
    draw(
        q - 0.133 * u,
        q - 0.275 * u - 0.057 * d,
        elbow - 0.15 * u,
        outside,
        w=1.37,
        a=0.73 * power,
        light=True,
    )
    ink.shadow(q - 0.164 * u, q - 0.21 * u + 0.02 * d, outside, 0.29 * u, 0.47 * power)
    draw(outside, elbow - 0.176 * u + 0.125 * d, foot - 0.11 * u - 0.024 * d, foot, w=2.35, a=0.93 * power)
    draw(
        inside,
        elbow + 0.11 * u + 0.124 * d,
        foot + 0.054 * u - 0.106 * d,
        foot + 0.109 * u,
        w=1.65,
        a=0.93 * power,
    )
    draw(
        outside,
        elbow - 0.125 * u + 0.103 * d,
        foot - 0.061 * u - 0.021 * d,
        foot,
        w=1.04,
        a=0.78 * power,
        light=True,
    )
    for j in range(4):
        t = 0.33 + 0.11 * j
        center = (1 - t) * q + t * elbow
        draw(center - 0.162 * u, center + 0.027 * u - 0.055 * d, w=1.09, a=0.62 * power)
    draw(foot - 0.05 * u, foot + 0.166 * u - 0.18 * d, foot + 0.35 * u - 0.019 * d, w=2.06, a=0.94 * power)
    for j in range(3):
        q = foot + u * (0.09 + 0.124 * j) - 0.035 * d
        end = q + (0.08 + 0.041 * j) * u + (0.091 + 0.047 * (j % 2)) * d
        draw(q - 0.107 * u, q + 0.083 * u - 0.135 * d, end, w=2.17, a=0.98 * power)
        draw(q - 0.095 * u, q + 0.072 * u - 0.103 * d, end, w=1.25, a=0.85 * power, light=True)
        draw(end, end - 0.025 * u - 0.061 * d, q - 0.04 * u + 0.069 * d, w=1.57, a=0.9 * power)


def membrane(ink):
    """Fold fingers against the real dorsal edge and webbing against an inner seam."""
    p = ink.body
    draw = ink.line
    shoulder = p.shoulder
    length = shoulder - p.hip + 0.47 * (p.hip - p.tail)
    start = p(shoulder, 0.41)
    indices = shoulder - length * np.linspace(0.12, 0.48, 30)
    rise = np.interp(indices, np.arange(201), p.upper)
    wrist_x = indices[np.argmin(rise + 0.06 * p.length * (np.linspace(-1, 1, 30) ** 2))]
    wrist = p(wrist_x, 0.046)
    elbow = p(shoulder - 0.19 * length, 0.36)
    draw(start, elbow, p(wrist_x + 1, 0.16), wrist, w=2.58)
    draw(p(shoulder - 3, 0.46), p(shoulder + 2, 0.16), p(shoulder + 9, 0.31), w=1.5)
    draw(p(shoulder - 2, 0.66), p(shoulder + 4, 0.4), p(shoulder + 11, 0.47), w=1.28, a=0.73)
    draw(start, elbow, p(wrist_x + 2, 0.095), wrist, w=1.27, light=True)
    claw = p(wrist_x + 3, -0.086)
    draw(wrist, p(wrist_x, -0.075), claw, w=1.95)
    draw(claw, p(wrist_x + 1, -0.027), wrist, w=1.05)
    # Choose the tips from strong gradients inside the subject.
    last = p(shoulder - 2, 0.49)
    for i, t in enumerate((0.27, 0.45, 0.63, 0.818, 1.0)):
        x = shoulder - length * t
        preferred = 0.78 - 0.43 * t * t
        fractions = np.linspace(preferred - 0.115, preferred + 0.12, 15)
        samples = np.array([[p(x + k, f) for k in (-1, 0, 1)] for f in fractions], np.float32)
        values = cv2.remap(ink.draw.gray, samples, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        edge = abs(np.gradient(values.mean(axis=1))) - 50 * abs(fractions - preferred)
        tip = p(x, fractions[edge.argmax()])
        bend = 0.5 * (wrist + tip) - p.down * (0.014 + 0.018 * t) * p.length
        arc = 0.5 * (last + tip) - 0.29 * (last - wrist)
        if i == 4:
            bend = p(0.5 * (x + wrist_x), 0.036)
        ink.shadow(wrist, bend, tip, (last - tip) * 0.15, 0.42)
        draw(wrist, bend, tip, w=2.17 if i == 4 else 1.53)
        draw(wrist, bend + (last - tip) * 0.07, tip, w=0.95, a=0.74, light=True)
        draw(last, arc, tip, w=1.86)
        for t2 in np.linspace(0.08, 0.75, 9):
            seed = quadratic(last, arc, tip, t2)
            draw(seed, seed + (wrist - seed) * (0.072 + 0.135 * t2), w=0.86, a=0.68)
        last = tip
    # Short rows of overlapping plates follow the shoulder.
    for j in range(3):
        for i in range(6 - j):
            k = shoulder + 3.1 * i + 1.53 * j
            z = 0.18 + 0.111 * j
            draw(p(k, z), p(k + 0.82, z + 0.167), p(k + 3.04, z + 0.076), p(k + 3.24, z), w=1.12, a=0.68)


def sketch(scene, p, pose="folded", adaptive=False):
    ink = Graphite(scene, p, seed=p.hip + p.brow + p.shoulder if adaptive else None)
    ink.ridge()
    tail(ink)
    draw = ink.line
    a, b = p.hip, p.shoulder
    draw(p(a, 0.83), p((a + b) * 0.5, 0.9), p(b, 0.835), w=1.53)
    for t in np.linspace(0.19, 0.7, 9):
        x = a + (b - a) * t
        draw(p(x, 0.72), p(x + 1.35, 0.8), p(x + 0.81, 0.856), w=1.12)
    if adaptive:
        draw(p(b - 3, 0.76), p(b + 2, 0.945), p(b + 7, 0.895), w=1.74, a=0.79)
    head(ink, pose)
    for x, hind in [(a, True), (b, False)]:
        if pose != "rest" or not hind:
            fold(ink, x + 7, hind, True, pose)
        fold(ink, x - 1, hind, False, pose)
    if pose in ("climb", "mantle"):
        membrane(ink)
    else:
        plumage(ink)
    drawing = ink.draw
    drawing.root.set("data-subject", p.kind)
    drawing.root.set("data-score", str(round(p.score, 3)))
    return drawing


def same_surface(p, lab):
    # Reject a jump in material between cheek and neck. Ignore overall brightness.
    samples = np.linspace(p.shoulder, p.snout, 60)
    points = np.array([[p(k, t) for t in (0.15, 0.35, 0.55, 0.72)] for k in samples], np.float32)
    color = cv2.remap(lab, points, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    chroma = color[:, :, 1:].mean(axis=1)
    jump = np.linalg.norm(np.median(chroma[-15:], axis=0) - np.median(chroma[:19], axis=0))
    # A busy patch with no dominant surface tends to hide the entire drawing.
    if jump >= 18 or np.std(color[:, :, 0].mean(axis=1)) >= 46:
        return False
    body = np.linspace(p.tail, p.brow, 72)
    belt = np.array([[p(k, t) for t in (0.19, 0.39, 0.61, 0.8)] for k in body], np.float32)
    pixels = cv2.remap(lab, belt, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.std(pixels[:, :, 0]) < 61 and np.std(pixels[:, :, 1:], axis=(0, 1)).max() < 22


def discover(scene, rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    proposals = []
    for subject, _ in _sources(scene):
        if subject.kind in ("ring", "rim"):
            continue
        for flip in (False, True):
            shape = profile(scene, subject, flip)
            if shape is not None and same_surface(shape, lab):
                proposals.append(shape)
    for p in sorted(proposals, key=lambda x: x.score, reverse=True):
        drawing = sketch(scene, p)
        if accepted(drawing, scene.faces):
            return drawing
    raise NoSilhouette("No continuous flank")
