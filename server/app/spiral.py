"""Fit a sleeping dragon between nested, measured contours of a rounded object."""

from dataclasses import dataclass

import cv2
import numpy as np

from .articulation import quadratic
from .flank import Graphite
from .silhouette import seam


@dataclass
class Coil:
    centre: np.ndarray
    radius: float
    outer: np.ndarray
    inner: np.ndarray
    turn: float
    reflected: bool
    score: float
    kind: str

    @property
    def length(self):
        return 2.45 * self.radius

    def edge(self, angle, depth=0.0):
        """Interpolate along observed cross sections. Angles are in the dragon's local frame."""
        a = (self.turn + (180 - angle if self.reflected else angle)) % 360
        i = int(a)
        j = (i + 1) % 360
        u = a - i
        r = (1 - u) * ((1 - depth) * self.outer[i] + depth * self.inner[i]) + u * (
            (1 - depth) * self.outer[j] + depth * self.inner[j]
        )
        theta = np.radians(a)
        return self.centre + r * np.array([np.cos(theta), np.sin(theta)])

    def local(self, x, y):
        angle = np.degrees(np.arctan2(y, x))
        delta = self.edge(angle) - self.centre
        # The skull is more rigid than the flank. Limit foreshortening near the centre.
        r = np.linalg.norm(delta)
        weight = min(1.0, np.hypot(x, y))
        size = weight * ((0.66 + 0.34 * weight) * r + (0.34 - 0.34 * weight) * self.radius)
        return self.centre + delta * (size / max(1.0, r))


def radial_edge(field, radii, target, spread):
    gradient = abs(np.gradient(field, axis=0))
    reward = np.log1p(gradient) - 2.4 * np.square((radii - target) / spread)
    rows, _ = seam(np.tile(reward, 3))
    # Smooth through the polar wrap, rather than leaving a join at three o'clock.
    middle = cv2.GaussianBlur(rows.astype(float)[:, None], (1, 0), 3.7).ravel()[360:720]
    return np.interp(middle, np.arange(len(radii)), radii[:, 0])


def fit_coil(scene, subject, aux):
    circle, shape, _ = aux
    _, x, y, radius = circle
    size = max(scene.gray.shape)
    if radius < 0.074 * size or radius < 41:
        return None
    centre = np.array([x, y])
    direction = np.arange(360) * np.pi / 180
    rays = np.column_stack((np.cos(direction), np.sin(direction)))
    # An ellipse and a convex object provide the measured outer radius.
    # A Hough circle provides both a rim and a separate inner crease.
    if subject.kind == "rim":
        bounds = shape / 0.76
    elif subject.kind == "enclosure":
        bounds = shape
    else:
        bounds = np.ones(360)
    # Foreshortened convex objects can have long diagonal corners.
    # Reject thin slivers but preserve the measured perimeter for the tail.
    aspect = np.percentile(bounds, 90) / np.percentile(bounds, 10)
    if aspect > 2.4 or np.percentile(bounds, 10) * radius < 0.045 * size:
        return None
    radii = np.linspace(0.16, 1.065, 95)[:, None]
    points = centre + (radii * bounds * radius)[:, :, None] * rays
    field = cv2.remap(
        scene.gray, points.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    field = cv2.GaussianBlur(field.astype(np.float32), (0, 0), 1.2)
    outer = radial_edge(field, radii, 0.976, 0.11) * bounds * radius
    inner = radial_edge(field, radii, 0.59, 0.22) * bounds * radius
    inner = np.clip(inner, 0.37 * outer, 0.75 * outer)
    h, w = scene.gray.shape
    px, py = np.rint(centre + outer[:, None] * rays).astype(int).T
    if px.min() < 2 or py.min() < 2 or px.max() >= w - 2 or py.max() >= h - 2:
        return None
    support = scene.near[py, px].mean()
    if support < 0.58 or np.any(scene.faces[py, px]):
        return None
    # Prefer a long diagonal crease for the bridge of the nose and an
    # unbroken area for the eye. Both directions face the centre of the curl.
    tilts = np.arange(-32, 33, 4)
    rotations = np.r_[tilts, tilts]
    reflected = np.arange(len(rotations)) >= len(tilts)
    theta = np.radians(rotations)
    axis = np.column_stack((np.cos(theta), np.sin(theta)))
    down = np.column_stack((-axis[:, 1], axis[:, 0]))
    axis[reflected] *= -1
    t = np.linspace(0, 1, 42)
    coords = centre + radius * (
        (0.35 - 0.89 * t)[:, None] * axis[:, None, :] + (-0.14 + 0.39 * t)[:, None] * down[:, None, :]
    )
    samples = (
        coords[:, :, None, :]
        + np.linspace(-0.11, 0.11, 11)[None, None, :, None] * radius * down[:, None, None, :]
    )
    levels = cv2.remap(scene.gray, samples.astype(np.float32).reshape(-1, 11, 2), None, cv2.INTER_LINEAR)
    levels = levels.reshape(len(rotations), len(t), 11).astype(float)
    slope = abs(levels[:, :, 7:10].mean(axis=-1) - levels[:, :, 1:4].mean(axis=-1))
    mark = np.minimum(slope, 75).mean(axis=1) - 0.15 * abs(rotations)
    if aspect > 1.7:
        # Turn the muzzle along the widest chord. This leaves a narrow
        # object enough room for both the brow and the chin.
        tips = np.rint(rotations + np.where(reflected, 24, 156)).astype(int)
        mark += 30 * (bounds[tips % 360] + bounds[(tips + 180) % 360])
    turn = mark.argmax()
    quality = 0.47 * subject.quality + 0.37 * support + 0.33 + 0.46 * min(0.32, radius / size)
    if subject.kind == "enclosure":
        quality -= 0.12
    return Coil(
        centre,
        float(np.median(outer)),
        outer,
        inner,
        int(rotations[turn]),
        bool(reflected[turn]),
        float(quality),
        subject.kind,
    )


def asleep(scene, p, waking=False):
    """The rim carries the body, while a second seam separates the folded wing and tail."""
    g = Graphite(scene, p, seed=round(p.radius))
    g.scale = g.draw.scale = float(np.clip(p.radius / 90, 0.82, 1.66))
    r = p.edge
    q = p.local
    line = g.line
    for start, end, depth in [(68, 278, 0), (190, 284, 1), (24, 144, 0.90)]:
        g.draw.trace([r(i, depth) for i in range(start, end, 3)], 1.35, 0.76)
    # The long tapering tail lies across the underside, ending in a little fan.
    for a in range(24, 170, 18):
        t = (a - 24) / 162
        first = r(a, 0.25 + 0.61 * t)
        last = r(a + 18, 0.25 + 0.61 * (t + 0.111))
        middle = r(a + 9, 0.25 + 0.61 * (t + 0.055))
        bend = 2 * middle - (first + last) / 2
        g.shadow(first, bend, last, 0.21 * (r(a + 9) - middle), 0.49)
        line(first, bend, last, w=1.77)
        line(r(a, 0.21 + 0.61 * t), bend, r(a + 17, 0.21 + 0.61 * (t + 0.1)), w=0.96, light=True, a=0.61)
    for a in range(47, 163, 10):
        line(r(a, 0.21), r(a + 3, 0.31), r(a + 3, 0.46), w=0.84, a=0.56)
    for j in range(4):
        tip = r(1 + j * 5, 0.74 - 0.18 * j)
        bend = r(21, 0.86 - 0.18 * j)
        line(r(42, 0.42), bend, tip, w=1.45)
        line(tip, bend + 0.14 * (p.centre - bend), r(38, 0.43), w=0.96, a=0.8)
    # Rump and the soft underside of a wing. Each feather meets the measured inner seam.
    root = r(281, 0.44)
    line(root, r(287, 0.1), r(299, 0.21), r(306, 0.36), w=1.9)
    line(root, r(253, 0.05), r(220, 0.11), r(171, 0.18), w=1.95)
    prev = r(276, 1.3)
    for j in range(10):
        angle = 263 - 9.4 * j
        start = r(278 - j * 5, 0.12)
        end = r(angle, 1.49 - 0.74 * (j / 10) ** 1.43)
        bend = r(angle + 8, 0.40 + 0.038 * j)
        notch = prev + 0.13 * (start - prev)
        g.shadow(start, bend, end, 0.81 * (notch - end), 0.59)
        line(start, bend, end, w=1.42)
        line(end, end + 0.54 * (notch - end) + 0.084 * (p.centre - end), notch, w=1.61)
        line(start, 0.72 * bend + 0.28 * notch, end, w=0.82, a=0.55, light=True)
        for t in (0.43, 0.56, 0.67):
            point = quadratic(start, bend, end, t)
            line(point, point + 0.27 * (prev - end) + 0.06 * (end - start), w=0.65, a=0.7)
        prev = end
    # The contour between the forewing and shoulder defines a second row of coverts.
    start = r(281, 0.54)
    for j in range(8):
        tip = r(268 - j * 9, 0.74 + 0.04 * np.sin(j))
        line(start, r(273 - j * 9, 0.35), tip, w=1.06)
        line(tip, r(270 - j * 9, 0.83), r(277 - j * 9, 0.56), w=1.05)
        start = tip
    line(r(277, 1.12), q(0.014, -0.27), q(0.192, -0.22), q(0.3, -0.17), w=1.63)
    # A folded hind leg disappears beneath the cheek.
    line(r(175, 0.32), r(160, 0.22), r(131, 0.91), q(-0.34, 0.4), w=1.85)
    line(r(174, 0.61), q(-0.73, 0.19), q(-0.52, 0.38), w=1.32)
    # The crown is tucked against the shoulder; the horns follow the curl.
    skull = q(0.28, -0.182)
    nose = q(-0.56, 0.225)
    axis = nose - skull
    down = np.array([axis[1], -axis[0]]) * (-1 if p.reflected else 1) * 0.73

    def h(s, t):
        return skull + s * axis + t * down

    line(r(295, 0.24), r(321, 0.16), r(0, 0.58), h(-0.16, 0.41), w=1.8)
    for i in range(6):
        a = 325 + i * 6
        line(r(a, 0.32), r(a + 7, 0.56), r(a + 6, 0.76), w=1.27)
        line(r(a + 1, 0.32), r(a + 8, 0.56), r(a + 8, 0.77), w=0.84, a=0.74, light=True)
    line(r(293, 0.45), r(317, 0.36), h(0.14, 0.46), w=1.13, a=0.74)
    for j in (0, 1):
        a = h(0.18 - 0.16 * j, 0.05 + 0.08 * j)
        end = r(269 + 19 * j, 0.097)
        m = r(313 + 13 * j, 0.91)
        g.shadow(a, m, end, 0.32 * axis, 0.63)
        line(a, m, end, w=2.14)
        line(end, m + 0.13 * axis, a + 0.11 * axis, w=1.44)
        for t in (0.23, 0.39, 0.53, 0.64):
            v = quadratic(a, m, end, t)
            line(v, v + 0.054 * axis - 0.048 * down, v + 0.089 * axis - 0.013 * down, w=0.88)
        line(a + 0.03 * axis, m + 0.08 * axis, end, w=1.02, light=True, a=0.78)
    line(h(0.01, 0.08), h(0.26, -0.182), h(0.59, 0.067), h(0.79, 0.027), w=2.35)
    line(h(0.76, 0.025), h(0.864, -0.074), h(0.93, -0.016), nose, w=1.76)
    line(h(0.53, 0.01), h(0.8, 0.082), h(0.97, -0.051), w=1.18, light=True, a=0.75)
    line(nose, h(1.09, 0.024), h(1.025, 0.22), h(0.904, 0.266), w=1.85)
    line(h(0.97, 0.187), h(0.71, 0.369), h(0.43, 0.534), h(0.19, 0.453), w=1.99)
    line(h(0.976, 0.212), h(0.57, 0.584), h(0.256, 0.553), w=1.41)
    line(h(0.798, 0.128), h(0.856, 0.039), h(0.91, 0.095), w=2.29)
    line(h(0.76, 0.116), h(0.814, 0.052), h(0.88, 0.082), w=1.01, light=True)
    for i in range(3):
        a = h(0.58 + 0.119 * i, 0.308 - 0.044 * i)
        g.facet(a, a - 0.046 * axis, a - 0.027 * axis + 0.067 * down, light=True, a=0.86)
    if waking:
        line(h(0.13, 0.236), h(0.29, 0.086), h(0.407, 0.208), w=1.92)
        line(h(0.13, 0.236), h(0.25, 0.429), h(0.407, 0.208), w=2.18)
        g.facet(h(0.165, 0.228), h(0.253, 0.174), h(0.348, 0.217), h(0.277, 0.292), light=True, a=0.96)
        line(h(0.249, 0.165), h(0.27, 0.227), h(0.259, 0.29), w=3.12)
    else:
        line(h(0.094, 0.19), h(0.19, 0.352), h(0.371, 0.21), w=2.74)
        line(h(0.139, 0.21), h(0.256, 0.32), h(0.385, 0.22), w=1.13, light=True, a=0.84)
        line(h(0.105, 0.146), h(0.207, 0.048), h(0.357, 0.141), w=1.39)
    for j in range(4):
        tip = h(-0.163 + 0.039 * j, 0.316 + 0.123 * j)
        begin = h(0.127, 0.263 + 0.077 * j)
        bend = h(-0.041, 0.398 + 0.098 * j)
        g.shadow(begin, bend, tip, down * 0.15, 0.42)
        line(begin, bend, tip, w=1.52)
        line(tip, bend + 0.08 * down, begin + 0.099 * down, w=1.05)
    line(h(0.09, 0.27), h(0.12, 0.49), h(0.33, 0.51), w=1.63)
    line(h(0.12, 0.27), h(0.13, 0.41), h(0.24, 0.422), w=1.11, light=True)
    # Paw tucks under the muzzle. Claw tips stop at the tail.
    wrist = r(101, 0.82)
    elbow = q(0.52, 0.347)
    line(h(0.06, 0.552), elbow, q(0.31, 0.53), wrist, w=1.97)
    line(h(0.06, 0.61), elbow + 0.33 * down, q(0.242, 0.61), wrist + 0.113 * down, w=1.51)
    for j in range(3):
        a = wrist + (0.011 + 0.093 * j) * axis
        end = a + 0.105 * axis + 0.129 * down
        line(a - 0.063 * axis, a + 0.126 * axis - 0.117 * down, end, w=1.84)
        line(end, a + 0.082 * axis, a + 0.08 * down, w=1.06)
    return g.draw
