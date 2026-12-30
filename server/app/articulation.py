"""Anatomical strokes in local joint coordinates, articulated against measured contours."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from PIL import Image

from .contours import SVG, follow, gradients
from .pencil import accepted, echo
from .poses import propose
from .proportions import ARMORED, FEATHER, HATCHLING, MEMBRANE, SERPENT
from .silhouette import Pose
from .subjects import analyze


def point(x, y):
    return np.array([x, y], dtype=float)


def perpendicular(vector):
    return point(-vector[1], vector[0])


def quadratic(a, b, c, t):
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c


def xy(p):
    return f"{p[0]:.1f},{p[1]:.1f}"


class Drawing:
    def __init__(self, pixels, flipped=False):
        height, width = pixels.shape
        self.image = np.ascontiguousarray(pixels[:, ::-1]) if flipped else pixels
        self.gray = cv2.GaussianBlur(self.image, (0, 0), 4)
        self.fields = gradients(self.image)
        self.scale = float(np.clip(max(pixels.shape) / 1024, 0.64, 1.4))
        self.root = ET.Element(
            f"{{{SVG}}}svg",
            width=str(width),
            height=str(height),
            fill="none",
            attrib={"stroke-linejoin": "round", "stroke-linecap": "round"},
        )
        self.edges = ET.SubElement(self.root, "g", id="edges")
        self.ink = ET.SubElement(self.root, "g", id="pencil")
        if flipped:
            for layer in self.root:
                layer.set("transform", f"translate({width - 1} 0) scale(-1 1)")

    def tone(self, pts):
        x, y = np.rint(pts).astype(int).T
        h, w = self.gray.shape
        lightness = np.median(self.gray[y.clip(0, h - 1), x.clip(0, w - 1)])
        return "#c8c8c8" if lightness < 105 else "#171717"

    def path(self, d, width, opacity, color, solid=False):
        ET.SubElement(
            self.ink,
            "path",
            d=d,
            stroke=color,
            opacity=f"{opacity:.2f}",
            fill=color if solid else "none",
            attrib={"stroke-width": f"{width * self.scale:.2f}"},
        )

    def curve(self, *pts, width=1.6, opacity=0.84, color=None):
        command = {2: "L", 3: "Q", 4: "C"}[len(pts)]
        d = "M" + xy(pts[0]) + command + " ".join(xy(p) for p in pts[1:])
        tone = color or self.tone(pts)
        pressure = 0.97 + 0.15 * np.sin(0.29 * pts[0][0] + 0.37 * pts[-1][1])
        if width < 1:
            self.path(d, width * pressure, opacity * pressure, tone)
            return
        # A narrow return curve gives the stroke a pressure peak and tapered ends.
        length = np.linalg.norm(pts[-1] - pts[0])
        if length < 2:
            return
        normal = perpendicular(pts[-1] - pts[0]) / length
        shade = normal * self.scale * width * pressure
        if tone == "#c8c8c8":
            self.path(d, width + 1.42, opacity * 0.78, "#080808")
        elif width > 1.5:
            self.path(d, width + 1.36, opacity * 0.19, "#e8e8e8")
        controls = list(pts[1:-1]) or [(pts[0] + pts[-1]) * 0.5]
        reverse = "Q" if len(controls) == 1 else "C"
        back = " ".join(xy(q + shade * (1.9 if len(controls) == 1 else 1.23)) for q in reversed(controls))
        self.path(d + reverse + back + " " + xy(pts[0]) + "Z", 0.46, opacity, tone, True)
        if length > self.scale * 47:
            grain = echo(pts, normal, width * self.scale)
            self.path("M" + " ".join(xy(q) for q in grain), 0.84, opacity * 0.52, tone)
            if width > 1.5:
                # A drier, discontinuous pass on the opposite edge.
                for run in (grain[1:4], grain[5:9]):
                    flecks = run + normal * width * 1.35 * self.scale
                    self.path("M" + " ".join(xy(q) for q in flecks), 0.75, opacity * 0.43, tone)

    def trace(self, pts, width=1.5, opacity=0.64):
        for run in follow(np.array(pts), self.fields, max(3, round(8 * self.scale))):
            ET.SubElement(
                self.edges,
                "path",
                d="M" + " ".join(xy(p) for p in run),
                stroke=self.tone(run),
                opacity=str(opacity),
                attrib={"stroke-width": f"{width * self.scale:.2f}"},
            )


@dataclass
class Frame:
    """A pair of axes from the fitted pose. A part can bend, turn and foreshorten."""

    origin: np.ndarray
    along: np.ndarray
    across: np.ndarray

    def __call__(self, s, t):
        return self.origin + self.along * s + self.across * t


def muzzle(draw, frame, asleep=False, young=False):
    """Eyes, brows and jaw are relative to the measured skull-to-snout axis."""
    p = frame
    ink = draw.tone([p(0.22, 0.2), p(0.38, 0.31), p(0.81, 0.18)])
    dark = ink if asleep else "#101010"
    pale = "#e8e8e8"
    weight = float(np.clip(np.linalg.norm(frame.along) / (95 * draw.scale), 1.45, 2.25))
    c = draw.curve
    # A hatchling's shorter, deeper skull carries a rounder, softer eye.
    if young and not asleep:
        center = p(0.323, 0.265)
        radius = np.linalg.norm(frame.along) * 0.087
        left = center - point(radius, 0)
        right = center + point(radius, 0)
        draw.path(
            f"M{xy(left)} Q{xy(center - point(0, 1.67 * radius))} {xy(right)} Q{xy(center + point(0, 1.7 * radius))} {xy(left)}Z",
            0.8,
            0.93,
            dark,
            True,
        )
        glint = center - 0.32 * point(radius, radius)
        draw.path(
            f"M{xy(glint)} L{xy(glint + 0.16 * point(radius, 0))}",
            max(1.0, 0.48 * radius / draw.scale),
            1,
            pale,
        )
    # Brow, almond eye and pupil.
    c(p(0.09, 0.08), p(0.18, 0.24), p(0.31, 0.18), p(0.46, 0.22), width=weight * 1.35, color=dark)
    c(p(0.11, 0.06), p(0.24, 0.17), p(0.36, 0.15), width=weight * 0.65, opacity=0.76, color=ink)
    if asleep:
        c(p(0.2, 0.25), p(0.28, 0.4), p(0.43, 0.23), width=weight * 1.25, color=dark)
    elif not young:
        d = (
            f"M{xy(p(0.215, 0.192))} Q{xy(p(0.29, 0.215))} {xy(p(0.406, 0.217))}"
            f" Q{xy(p(0.265, 0.405))} {xy(p(0.215, 0.192))} Z"
        )
        draw.path(d, weight * 0.8, 0.96, dark, True)
        draw.path(
            f"M{xy(p(0.235, 0.206))} L{xy(p(0.38, 0.225))} Q{xy(p(0.276, 0.366))} {xy(p(0.235, 0.206))}Z",
            0.4,
            0.95,
            pale,
            True,
        )
        draw.path(
            f"M{xy(p(0.271, 0.19))} Q{xy(p(0.27, 0.26))} {xy(p(0.304, 0.285))} L{xy(p(0.32, 0.196))}Z",
            0.6,
            1,
            dark,
            True,
        )
    c(p(0.16, 0.3), p(0.24, 0.4), p(0.4, 0.287), width=weight * 0.55, color=ink)
    # Nostril and lip split. The unpainted area above these belongs to the photograph.
    c(p(0.76, 0.11), p(0.806, 0.032), p(0.882, 0.095), width=weight, color=ink)
    c(p(0.79, 0.12), p(0.825, 0.07), p(0.858, 0.098), width=weight * 1.5, color=dark)
    c(p(0.98, 0.006), p(1.072, 0.012), p(1.02, 0.16), p(0.962, 0.185), width=weight)
    c(p(0.995, 0.161), p(0.866, 0.235), p(0.534, 0.53), p(0.255, 0.476), width=weight * 1.3, color=dark)
    c(p(0.986, 0.154), p(0.842, 0.209), p(0.563, 0.479), p(0.265, 0.453), width=weight * 0.56, color=ink)
    c(p(0.75, 0.318), p(0.6, 0.569), p(0.39, 0.618), p(0.22, 0.565), width=weight * 0.72, opacity=0.7)
    for x, y, size in [(0.78, 0.294, 0.098), (0.674, 0.362, 0.063), (0.52, 0.441, 0.047)]:
        c(p(x, y), p(x + 0.012, y + size), p(x + 0.048, y - 0.024), width=weight * 0.71, color=ink)
    if young:
        # Tufts sweep away from the face and shorten towards the jaw.
        for i in range(6):
            t = i / 6
            root = p(0.08 + 0.17 * t * t, 0.18 + 0.38 * t)
            tip = p(-0.29 + 0.39 * t * t - 0.046 * np.cos(i * 5), 0.18 + 0.63 * t)
            bend = p(-0.06 + 0.23 * t * t, 0.28 + 0.44 * t)
            c(root, bend, tip, width=1.27, opacity=0.82)
            c(tip, bend + 0.08 * frame.across, root + 0.1 * frame.across, width=0.86, opacity=0.62)
        return
    # The cheek fin sweeps back from the temple.
    for i in range(2):
        start = p(0.14 - i * 0.015, 0.255 + i * 0.115)
        tip = p(-0.17 + i * 0.02, 0.295 + i * 0.165)
        c(start, p(-0.025, 0.36 + i * 0.126), tip, width=weight * 0.81)
        c(tip, p(0.04, 0.46 + i * 0.115), p(0.112, 0.385 + i * 0.115), width=weight * 0.58, opacity=0.72)
    for i in range(4):
        c(
            p(0.15 - i * 0.029, 0.56 + i * 0.025),
            p(0.11 - i * 0.027, 0.61 + i * 0.029),
            width=0.9,
            opacity=0.55,
        )


def plume(draw, root, bend, tip, breadth, color=None, weight=1.5):
    """Tapered paired arcs with a broken, finer rachis."""
    c = draw.curve
    c(root, bend - breadth, tip, width=weight, color=color)
    c(tip, bend + breadth, root + 0.17 * (tip - root), width=weight * 0.72, opacity=0.76, color=color)
    c(
        quadratic(root, bend, tip, 0.11),
        bend,
        quadratic(root, bend, tip, 0.81),
        width=weight * 0.52,
        opacity=0.53,
        color=color,
    )


def folded_leg(draw, root, joint, wrist, reach, far=False):
    """Two tapered limb segments and a gripping foot share a wrist."""
    c = draw.curve
    scale = reach / draw.scale
    weight = float(np.clip(scale / 20, 1.45, 2.8))
    tone = draw.tone([root, joint, wrist])
    contrast = 0.61 if far else 0.85
    u, v = point(reach, 0), point(0, reach)
    upper = joint - 0.12 * u + 0.1 * v
    lower = joint + 0.19 * u + 0.016 * v
    # Open curves disappear into the flank instead of enclosing the shoulder in an oval.
    fade = 0.53 if far else 0.77
    c(
        root + 0.03 * u,
        root - 0.48 * u - 0.14 * v,
        joint - 0.22 * u - 0.18 * v,
        upper,
        width=weight * 0.83,
        color=tone,
        opacity=fade,
    )
    c(
        root + 0.16 * u + 0.09 * v,
        root + 0.25 * u + 0.36 * v,
        joint + 0.52 * u - 0.02 * v,
        lower,
        width=weight * 0.8,
        color=tone,
        opacity=contrast,
    )
    c(
        upper,
        joint + 0.06 * u + 0.17 * v,
        wrist - 0.27 * u + 0.07 * v,
        wrist + 0.06 * v,
        width=weight,
        color=tone,
        opacity=contrast,
    )
    c(
        joint + 0.018 * u - 0.09 * v,
        lower + 0.18 * u,
        wrist - 0.19 * u - 0.15 * v,
        wrist - 0.1 * v,
        width=weight * 0.85,
        color=tone,
        opacity=contrast,
    )
    shade_plume(draw, upper, root - 0.1 * v, root + 0.13 * u + 0.13 * v, 0.36 * v, 0.21)
    shade_plume(draw, lower, joint + 0.37 * u + 0.12 * v, wrist, 0.18 * v, 0.16)
    for i in range(6):
        s = 0.25 + i * 0.082
        pos = root * (1 - s) + joint * s
        c(
            pos - 0.1 * u - 0.003 * v,
            pos + 0.065 * u - 0.08 * v,
            width=0.83,
            opacity=contrast * 0.8,
            color=tone,
        )
    for i in range(5):
        t = 0.26 + i * 0.11
        pos = (1 - t) * joint + t * wrist
        c(
            pos - 0.04 * u + 0.071 * v,
            pos + 0.056 * u - 0.055 * v,
            width=weight * 0.48,
            opacity=contrast * 0.63,
            color=tone,
        )
    c(
        wrist - 0.11 * u,
        wrist + 0.1 * u - 0.14 * v,
        wrist + 0.38 * u - 0.08 * v,
        width=0.9,
        opacity=contrast,
    )
    c(
        wrist - 0.1 * v,
        wrist + 0.38 * u - 0.22 * v,
        wrist + 0.7 * u - 0.07 * v,
        width=weight,
        opacity=contrast,
        color=tone,
    )
    c(
        wrist + 0.06 * v,
        wrist + 0.17 * u + 0.09 * v,
        wrist + 0.35 * u + 0.075 * v,
        width=weight,
        opacity=contrast,
        color=tone,
    )
    for i in range(3):
        toe = wrist + (0.28 + 0.172 * i) * u + (0.06 - 0.069 * i) * v
        tip = toe + 0.17 * u + (0.145 + 0.035 * (i % 2)) * v
        c(
            toe - 0.15 * u,
            toe + 0.08 * u - 0.14 * v,
            tip + 0.018 * u - 0.125 * v,
            tip,
            width=weight * 0.93,
            opacity=contrast,
            color=tone,
        )
        c(
            tip,
            toe + 0.074 * u + 0.04 * v,
            toe - 0.02 * u + 0.06 * v,
            width=weight * 0.55,
            opacity=contrast,
            color=tone,
        )


def shade_plume(draw, base, mid, tip, lower, opacity):
    """Soft narrow graphite shadows between overlapping feathers."""
    shade = f"M{xy(base)} Q{xy(mid)} {xy(tip)} Q{xy(mid + lower)} {xy(base)}Z"
    draw.path(shade, 0.27, opacity, "#1b191e", True)


def fit_wing(draw, root, along, lift, profile):
    """Fit span and lift together, favouring long edges parallel to the wing."""
    s = np.linspace(0.05, 1, 55)
    scales = np.array([(a, b) for a in (0.82, 0.91, 1, 1.075) for b in (0.68, 0.82, 1, 1.12)])
    shape = (
        root
        + scales[:, 0, None, None] * s[None, :, None] * along
        + scales[:, 1, None, None] * profile(s)[None, :, None] * lift
    )
    tangent = np.gradient(shape, axis=1)
    normal = np.stack([-tangent[:, :, 1], tangent[:, :, 0]], axis=2)
    normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=2, keepdims=True))
    probes = shape[:, :, None, :] + normal[:, :, None, :] * np.arange(-3, 4)[None, None, :, None]
    x, y = np.rint(probes).astype(int).transpose(3, 0, 1, 2)
    h, w = draw.gray.shape
    valid = (x > 0) & (y > 0) & (x < w) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    dx, dy, edges = [field[y, x] for field in draw.fields]
    projected = abs(dx * normal[:, :, 0, None] + dy * normal[:, :, 1, None])
    matches = (valid & (edges > 32) & (projected > 20) & (projected > 0.83 * np.hypot(dx, dy))).any(axis=2)
    score = matches.mean(axis=1) + (matches[:, :-1] & matches[:, 1:]).mean(axis=1)
    score -= 0.65 * abs(scales - 1).sum(axis=1)
    score -= 2 * (~valid.all(axis=(1, 2)))
    best = score.argmax()
    return scales[best, 0] * along, scales[best, 1] * lift


def wing_fan(draw, root, along, lift, count):
    """Build the arched wing as two overlapping rows on one continuous leading edge."""
    c = draw.curve
    dark, silver = "#201e23", "#dedbda"

    def leading(s):
        return 0.86 * np.sin(s * 2.31) + 0.07 * s

    along, lift = fit_wing(draw, root, along, lift, leading)
    p = Frame(root, along, lift)

    def chord(s, depth):
        f = np.clip((s - 0.13) / 0.72, 0.0, 1.0)
        trailing = 0.49 * f * f * (3 - 2 * f) + 0.157 * s
        return p(s, leading(s) * (1 - depth) + trailing * depth)

    leading_edge = [chord(t, 0) for t in np.linspace(0.03, 1, 34)]
    draw.trace(leading_edge, 1.45, 0.64)
    c(root, p(0.22, 0.62), p(0.51, 1.23), p(1, leading(1)), width=2.68, color=dark)
    c(
        p(0.008, 0.025),
        p(0.27, 0.58),
        p(0.48, 1.23),
        p(0.987, leading(1)),
        width=1.16,
        color=silver,
        opacity=0.71,
    )
    prev = (root, root, root)
    c(p(0.01, 0.02), p(0.095, 0.28), p(0.24, 0.42), width=1.3, opacity=0.72, color=dark)
    c(p(0.02, 0.015), p(0.108, 0.24), p(0.21, 0.36), width=1.15, opacity=0.69, color=silver)
    for i in range(1, count + 1):
        t = i / count
        # Primaries fan out beyond the wrist. Shorter secondaries overlap at the elbow.
        s = 0.08 + 0.90 * t
        length = 0.79 + 0.1 * t + 0.05 * np.sin(23 * t) + 0.026 * np.cos(45 * t)
        base = chord(0.69 * s, 0.21)
        tip = chord(s, length)
        bend = (base + tip) * 0.5 + lift * (0.012 + 0.071 * t) + along * (0.024 + 0.032 * t)
        notch = quadratic(*prev, 0.88 if t < 0.76 else 0.76)
        side = notch - tip
        shade_plume(draw, base, bend, tip, side * 0.73 - 0.039 * lift, 0.22)
        shade_plume(draw, base, bend, tip, -0.028 * lift, 0.14)
        c(base, bend, tip, width=1.28 + 0.28 * np.cos(t * 18), color=dark)
        c(tip, tip + 0.09 * side - 0.032 * lift, notch - 0.035 * lift, notch, width=1.51, color=dark)
        c(
            base + 0.01 * lift,
            bend + 0.01 * lift,
            tip * 0.93 + 0.07 * bend,
            width=1.02,
            color=silver,
            opacity=0.42,
        )
        c(quadratic(base, bend, tip, 0.23), bend - 0.03 * lift, tip, width=0.9, color=dark, opacity=0.59)
        for u in np.linspace(0.32, 0.83, 8):
            seed = quadratic(base, bend, tip, u)
            end = seed + 0.052 * (tip - base) - 0.043 * lift
            c(seed, end, width=1.02, color=dark, opacity=0.52)
            c(seed + 0.006 * along, end + 0.012 * along, width=0.8, color=silver, opacity=0.58)
        # Scalloped coverts bridge the inner shafts to the arm.
        joint = chord(0.65 * s, 0.045)
        covert = chord(0.79 * s, 0.39)
        shade_plume(draw, joint, chord(0.72 * s, 0.18), covert, -0.025 * along, 0.19)
        c(joint, chord(0.73 * s, 0.18), covert, width=1.16, color=dark)
        c(covert, covert - 0.024 * lift - 0.035 * along, prev[0], width=1.3, color=dark)
        c(chord(0.67 * s, 0.10), chord(0.71 * s, 0.09), base, width=1.32, color=dark, opacity=0.59)
        c(joint + 0.005 * lift, chord(0.72 * s, 0.18), base, width=1.04, color=silver, opacity=0.45)
        c(
            chord(0.70 * s, 0.29),
            chord(0.73 * s, 0.38),
            chord(0.79 * s, 0.54),
            width=1.02,
            color=dark,
            opacity=0.62,
        )
        prev = (base, bend, tip)
    c(p(0.52, 0.77), p(0.76, 0.985), p(0.93, 0.795), p(1, leading(1)), width=1.95, color=dark)
    c(p(1, leading(1)), p(0.94, 0.74), p(0.86, 0.814), p(0.71, 0.804), width=1.53, color=dark)
    c(p(0.37, 0.63), p(0.62, 0.95), p(0.85, 0.88), width=1.44, color=silver)


def raised_wing(draw, root, top, length):
    """Use a diagonal above the supporting contour to orient the far wing."""
    gray = draw.image
    w = gray.shape[1]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.65), 37, 83)
    edges[np.arange(gray.shape[0])[:, None] > top[None, :] - w * 0.015] = 0
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 360,
        max(12, round(w * 0.05)),
        minLineLength=0.08 * w,
        maxLineGap=max(2, w * 0.005),
    )
    tip = root + point(0.27, -0.55) * length
    bend = root + point(0.02, -0.40) * length
    best = 0
    for line in () if lines is None else lines[:, 0]:
        a, b = line.reshape(2, 2).astype(float)
        dx, dy = b - a
        tx, ty = b - root
        if not (0.22 * length < tx < 0.94 * length and -0.92 * length < ty < -0.28 * length):
            continue
        if not (0.27 * dx < -dy < 1.65 * dx) or a[0] < root[0] - 0.12 * length:
            continue
        score = np.hypot(dx, dy) - 0.24 * abs(a[0] - root[0])
        if score > best:
            best, tip, bend = score, b, a
    tip = tip + 0.24 * (tip - bend) + point(0, -0.123 * length)
    tip[1] = max(tip[1], 0.045 * gray.shape[0])
    z = tip - root
    bend[0] = max(root[0] + z[0] * 0.05, bend[0])
    bend[1] = min(root[1] + z[1] * 0.52, bend[1])
    c = draw.curve
    dark = "#1b1921"
    if best:
        draw.trace([quadratic(root, bend, tip, t) for t in np.linspace(0.35, 1, 25)], 1.25, 0.48)
    c(root, bend, tip, width=2.1, color=dark, opacity=0.78)
    v = perpendicular(z)
    c(root, bend + 0.06 * v, tip, width=1.12, color="#c7c7c7", opacity=0.76)
    previous = (root, root, root)
    for i in range(15):
        t = i / 15
        start = quadratic(root, bend, tip, 0.05 + t * 0.66)
        end = (
            root
            + z * (0.15 + t * 0.9)
            + v * (0.125 + 0.167 * np.sin(t * np.pi) - 0.074 * t**4 + 0.011 * np.sin(t * 21))
        )
        elbow = 0.52 * start + 0.48 * end - 0.073 * v + 0.062 * z
        shade_plume(draw, start, elbow, end, v * 0.072 - z * 0.042, 0.19)
        c(start, elbow, end, width=1.45, opacity=0.82, color=dark)
        notch = quadratic(*previous, 0.84 - 0.18 * t**4)
        c(end, 0.5 * (end + notch) + 0.061 * v - 0.017 * z, notch, width=1.46, color=dark, opacity=0.86)
        previous = (start, elbow, end)
        c(
            start + 0.012 * v,
            start + 0.025 * z + 0.06 * v,
            start + 0.117 * z,
            width=1.1,
            color=dark,
            opacity=0.72,
        )
        for f in (0.35, 0.48, 0.61, 0.74):
            shade = quadratic(start, elbow, end, f)
            c(shade, shade + 0.025 * v + 0.036 * z, width=0.96, color=dark, opacity=0.48)
        c(start + 0.012 * v, elbow + 0.023 * v, end - 0.025 * z, width=0.96, color="#c8c6cc", opacity=0.74)


def resting_wings(draw, root, along, lift):
    """Fold the primaries back along the flank, keeping both wrists visible."""
    p = Frame(root, along, lift)
    c = draw.curve
    dark, silver = "#201c20", "#e3dedd"
    # A single broad plane, seen edge-on. The vanes close on the
    # silhouette rather than ending as disjoint parallel strokes.
    c(p(0.01, 0.08), p(-0.04, 0.59), p(0.26, 1.18), p(0.82, 1.12), width=2.16, color=dark)
    c(p(0.82, 1.12), p(0.76, 0.99), p(0.51, 0.83), width=1.75, color=dark)
    c(p(0.79, 1.11), p(0.39, 1.07), p(0.26, 0.86), width=1.08, color=dark)
    c(root, p(-0.047, 0.54), p(0.31, 0.9), p(1, 1.03), width=2.6, color=dark)
    c(p(0.01, 0.04), p(-0.01, 0.57), p(0.34, 0.86), p(0.98, 1.02), width=1.42, color=silver)
    feathers = [
        (0.99, 1.03, 0.82, 0.657),
        (0.84, 0.708, 0.644, 0.409),
        (0.675, 0.47, 0.488, 0.207),
        (0.532, 0.27, 0.325, 0.104),
    ]
    for i, (x, y, next_x, next_y) in enumerate(feathers):
        tip = p(x, y)
        base = p(0.09, 0.4 - 0.087 * i)
        notch = p(next_x, next_y)
        c(base, p(x * 0.56, y * 0.72), tip, width=1.1, color=dark, opacity=0.71)
        c(tip, p(x - 0.026, y - 0.15), notch - 0.028 * lift, notch, width=2.1, color=dark)
        shade_plume(draw, base, p(x * 0.52, y * 0.56), tip, 0.184 * lift - 0.056 * along, 0.19)
        c(base, p(x * 0.63, y * 0.67), tip - 0.026 * along, width=1.13, color=silver, opacity=0.6)
    c(p(0.325, 0.104), p(0.23, -0.047), p(0.05, 0.13), root, width=1.91, color=dark)
    for t in np.linspace(0.1, 0.82, 8):
        a = p(0.14 * t, 0.04 + 0.54 * t)
        b = p(0.16 + 0.24 * t, 0.07 + 0.61 * t)
        c(a, p(0.15 + 0.04 * t, 0.12 + 0.59 * t), b, width=1.3, color=dark)
        c(b, b - 0.05 * lift - 0.09 * along, a, width=1.09, color=dark, opacity=0.63)


def stretched(gray: np.ndarray, pose: Pose, variant: int):
    draw = Drawing(gray, pose.flipped)
    top, bottom = pose.top, pose.bottom
    hip, shoulder, brow, nose = pose.hip, pose.shoulder, pose.brow, pose.nose
    w = len(top)
    span = nose - brow

    def at(x, height=0.0):
        x = int(np.clip(round(x), 0, w - 1))
        return point(x, top[x] + (bottom[x] - top[x]) * height)

    tail = round(hip * 0.23)
    draw.trace([at(x) for x in range(tail, nose, 6)], 2.3, 0.76)
    draw.trace([at(x, 1) for x in range(hip, nose, 5)], 1.8, 0.74)
    # Keep a long neck between the shoulder and the small, tapered skull.
    skull = at(nose - np.clip(FEATHER.head * (nose - tail), 0.54 * span, 0.72 * span))
    folded = variant % 3 == 1
    snout = at(nose, 0.23 if folded else 0)
    axis = snout - skull
    height = min(bottom[brow] - top[brow], span * 0.47)
    face = Frame(skull, axis, perpendicular(axis) * height / np.linalg.norm(axis))
    muzzle(draw, face)
    c = draw.curve
    # Horns and the lower neck sweep back toward the actual saddle.
    for i in range(2):
        root = face(0.045 + i * 0.08, 0.14 - i * 0.07)
        tip = at(brow + (0.04 + 0.18 * i) * span) - point(0, (0.07 + i * 0.27) * height)
        bend = root * 0.53 + tip * 0.47 + point(0, height * 0.12)
        plume(
            draw,
            root,
            bend,
            tip,
            point(0, height * (0.14 - 0.03 * i)),
            color="#1a1920",
            weight=2.15 - i * 0.45,
        )
    throat = (at(shoulder, 0.70), at(shoulder + 0.32 * span, 0.84), at(brow, 0.89), face(0.18, 0.56))
    c(*throat, width=1.8)
    c(
        at(shoulder, 0.08),
        at(shoulder + 0.56 * span, 0.53),
        at(brow, 0.16),
        face(0.04, 0.18),
        width=1.68,
        opacity=0.8,
    )
    c(at(brow - 0.52 * span, 0.43), at(brow, 0.34), face(0.01, 0.38), width=1.12, opacity=0.56)
    neck = 0.125 * throat[0] + 0.375 * throat[1] + 0.375 * throat[2] + 0.125 * throat[3]
    c(face(0.08, 0.51), at(brow, 0.79), at(shoulder + 0.28 * span, 0.71), width=1, opacity=0.7)
    for t in np.linspace(0.16, 0.76, 9):
        a, b, d, e = throat
        edge = (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * d + t**3 * e
        c(
            edge,
            edge + point(-0.027, -0.058) * span,
            edge + point(0.023, -0.117) * span,
            width=1.1,
            opacity=0.63,
        )
    for t in np.linspace(0.12, 0.94, 9):
        x = brow + (skull[0] - brow) * t
        c(at(x, 0.015), at(x + 0.024 * span, 0.09), at(x + 0.02 * span, 0.14), width=1.08, opacity=0.62)

    # The upper boundary curls around the first strong bend in the tail.
    turn = tail + int(top[tail : round(0.77 * hip)].argmin())
    reach = min(0.16 * w, hip * 0.55, top[turn] * 0.45)
    curl = point(0.046 * w, top[turn] - 0.26 * reach)
    plume_base = curl + point(0.055, -0.08) * reach
    # Carry the tail over the same crest, then back towards its plume.
    arch = at(turn)
    valley = at(hip * 0.67)
    c(at(hip, 0.47), valley + point(0, 0.29 * reach), arch + point(0.32, 0.08) * reach, arch, width=1.9)
    c(
        at(hip - 0.15 * span, 0.33),
        valley + point(0, 0.13 * reach),
        arch + point(0.39, 0.12) * reach,
        arch,
        width=1.03,
        opacity=0.56,
    )
    c(
        arch,
        arch - point(0.19, 0.035) * reach,
        curl + point(-0.04, 0.63) * reach,
        curl,
        width=1.9,
        color="#18171d",
    )
    c(
        valley,
        arch + point(0.18, -0.09) * reach,
        arch + point(0.1, -0.18) * reach,
        arch - point(0.17, 0.047) * reach,
        color="#17171b",
        width=1.75,
    )
    c(
        arch - point(0.17, 0.047) * reach,
        curl + point(0.01, 0.44) * reach,
        curl,
        width=1.65,
        color="#17171b",
    )
    c(curl, curl + point(0.015, -0.15) * reach, plume_base, width=1.8, color="#17171b")
    c(
        arch - point(0.03, 0.07) * reach,
        curl + point(-0.04, 0.46) * reach,
        curl,
        width=0.82,
        color="#17171b",
    )
    axis_end = plume_base + reach * point(0.61, -0.22)
    spine = plume_base + reach * point(0.17, -0.24)
    c(curl, spine, axis_end, width=2.3, color="#1f1923")
    for side in (-1, 1):
        for i in range(6):
            t = i / 6
            base = quadratic(curl, spine, axis_end, 0.10 + t * 0.62)
            tip = base + reach * point(0.068 + 0.22 * t, -0.16 + 0.12 * t + side * 0.14 * (1 - 0.5 * t))
            bend = 0.5 * (base + tip) + reach * point(0.01, -0.072 + 0.035 * t)
            offset = reach * point(0.045 * (1 - t), 0.05)
            shade_plume(draw, base, bend - offset, tip, offset * 2, 0.24)
            plume(draw, base, bend, tip, offset, color="#17171b", weight=1.42)
    c(
        curl,
        spine + point(0.05, 0.022) * reach,
        axis_end - 0.055 * reach * point(1, 0),
        width=0.87,
        color="#151515",
    )

    for t in np.linspace(0.05, 0.28 if folded else 0.44, 4):
        x = hip + (shoulder - hip) * t
        tip = at(x - 0.105 * (shoulder - hip)) - point(0, span * (0.016 + t * 0.062))
        c(at(x - 0.043 * span), tip + 0.037 * axis, tip, width=1.3, color="#1c1b22")
        c(tip, tip + 0.09 * axis, at(x + 0.061 * span), width=1.72, color="#1c1b22")
    c(at(hip, 0.15), at(shoulder - 0.37 * span, 0.35), at(shoulder, 0.05), width=1.2, opacity=0.56)
    c(
        at(hip, 0.80),
        at(hip + 0.22 * span, 0.76),
        at(shoulder - 0.21 * span, 0.62),
        width=1.35,
        opacity=0.55,
    )
    c(
        at(shoulder - 0.21 * span, 0.17),
        at(shoulder, 0.04),
        at(shoulder + 0.13 * span, 0.39),
        width=1.28,
        opacity=0.72,
    )
    # Intersect the legs with the actual treeline. The far foreleg starts at the throat.
    stride = min(0.073 * w, 0.38 * (shoulder - hip))
    for joint_x, hind, far in [
        (hip + 0.47 * stride, True, True),
        (neck[0], False, True),
        (hip, True, False),
        (shoulder, False, False),
    ]:
        root = at(joint_x, 0.21 if hind else 0.27)
        if far:
            step = stride * 0.73
            root = at(joint_x, 0.63) if hind else neck
            elbow = at(joint_x - 0.24 * step, 0.87)
            wrist = at(joint_x + 0.47 * step, 0.97)
        else:
            step = stride
            elbow = at(joint_x + (-0.67 if hind else -0.57) * step, 0.67 if hind else 0.55)
            wrist = at(joint_x + (-0.78 if hind else 0.12) * step, 0.975)
        folded_leg(draw, root, elbow, wrist, step * 0.86, far)
    # Back wing is seen edge on; the nearer one folds back over the spine.
    wing_root = at(shoulder, 0.23)
    length = min(0.45 * w, shoulder * 0.921)
    lift = min((0.565, 0.415, 0.75)[variant % 3] * length, top[shoulder] * 0.82)
    if folded:
        resting_wings(draw, wing_root, point(-0.685 * length, 0.1 * length), point(0, -lift * 0.74))
    else:
        raised_wing(draw, at(shoulder, 0.05), top, min(length, 1.33 * lift))
        wing_fan(draw, wing_root, point(-length, 0), point(0, -lift), count=18 if variant % 3 == 0 else 20)
    return draw


def curled(gray, circle, shape, angle):
    """Fold the muzzle, forepaws and wing inside one measured boundary."""
    _, x, y, radius = circle
    flipped = angle > 90
    if flipped:
        x = gray.shape[1] - 1 - x
        shape = shape[(180 - np.arange(360)) % 360]
        angle = 180 - angle
    draw = Drawing(gray, flipped)
    draw.scale = float(np.clip(radius / 81, 1.21, 1.9))
    center = point(x, y)
    # The longest inner fold sets the tilt of the resting pose.
    tilt = np.radians(np.clip(angle - 48, -35, 35))
    axis = radius * point(np.cos(tilt), np.sin(tilt))
    # Fit the paw and folded head into the available vertical diameter.
    cross = shape[(round(np.degrees(tilt)) + np.array([90, 270])) % 360].mean()
    p = Frame(center, axis, perpendicular(axis) * np.clip(cross / 0.72, 0.64, 1.08))

    def ring(degrees, offset=0):
        a = np.radians(degrees) + tilt
        r = shape[round(np.degrees(a)) % 360] + offset
        return center + radius * r * point(np.cos(a), np.sin(a))

    c = draw.curve
    dark = draw.tone([center, p(-0.1, 0.2), p(0.2, -0.2)])
    draw.trace([ring(t) for t in range(10, 360, 3)], 1.65, 0.83)
    draw.trace([ring(t, 0.085) for t in range(65, 186, 5)], 1.25, 0.65)
    # The inner spiral is the tail; the remaining segment folds under the jaw.
    tip = ring(18, -0.07)
    head = p(-0.042, -0.125)
    nose = ring(34, -0.115)
    direction = nose - head
    face = Frame(head, direction, 0.59 * HATCHLING.build * perpendicular(direction))
    muzzle(draw, face, asleep=True, young=True)
    c(face(0.05, 0.5), p(-0.36, -0.09), p(-0.34, -0.44), ring(262, -0.008), width=1.75, color=dark)
    c(
        face(0.02, 0.58),
        p(-0.37, 0.1),
        p(-0.49, -0.40),
        ring(248, -0.05),
        width=1.08,
        color=dark,
        opacity=0.75,
    )
    c(face(-0.1, 0.07), face(0.27, -0.12), face(0.6, 0.11), nose, width=1.77, color=dark)
    c(face(0.2, 0.52), face(0.35, 0.68), face(0.61, 0.55), face(0.82, 0.31), width=1.6, color=dark)
    for t in (229, 248):
        plume(draw, head, ring(t + 20, -0.34), ring(t, -0.16), p(0.05, -0.095) - center, dark, 1.66)
    # Swept shoulder and overlapping rows of primaries curl along the vessel.
    wrist = ring(284, -0.22)
    c(head, wrist, ring(331, -0.12), tip, width=1.65, color=dark)
    c(ring(264, -0.115), ring(311, -0.038), ring(343, -0.12), tip, width=1.28, color=dark, opacity=0.75)
    for i in range(6):
        a = 263 + 14 * i
        shade_plume(
            draw, ring(a, -0.08), ring(a + 17, -0.18), ring(a + 32, -0.01), 0.11 * (center - ring(a)), 0.18
        )
        c(ring(a, -0.064), ring(a + 17, -0.18), ring(a + 32, -0.01), width=1.24, color=dark)
        c(ring(a + 32, -0.01), ring(a + 27, 0.03), ring(a + 19, -0.044), width=1.12, color=dark)
        c(
            ring(a + 5, -0.05),
            ring(a + 20, -0.11),
            ring(a + 31, -0.015),
            width=0.87,
            color=dark,
            opacity=0.59,
        )
    c(ring(216), ring(245, -0.02), ring(256, -0.03), width=1.48, color=dark)
    c(ring(30), ring(75, 0.28), ring(116, 0.22), ring(152), width=1.7, color=dark)
    c(ring(144), ring(167, -0.19), ring(201, -0.16), ring(224), width=1.54, color=dark)
    for angle in (174, 193, 212, 231):
        c(ring(angle), ring(angle + 4, 0.055), ring(angle + 3, 0.115), width=1.44, color=dark)
        c(ring(angle + 3, 0.115), ring(angle + 7, 0.056), ring(angle + 11), width=1.25, color=dark)
    folded_leg(draw, p(-0.31, 0.12), p(-0.36, 0.29), p(-0.12, 0.402), radius * 0.36)
    return draw


class NoSilhouette(ValueError):
    """The photo does not contain a reliable support for a complete pose."""


def locate(photo: Image.Image, variant: int = 0) -> Drawing:
    return locate_rgb(np.asarray(photo.convert("RGB")), variant)


def locate_rgb(rgb: np.ndarray, variant: int = 0) -> Drawing:
    return from_scene(analyze(rgb), variant)


def locate_gray(gray: np.ndarray, variant: int = 0) -> Drawing:
    return locate_rgb(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), variant)


def membrane(draw, pose, root):
    """Folds hang between four digits. The thumb and all digits share the wrist."""
    c = draw.curve
    scale = pose.length
    a, d = pose.axis * scale, pose.down * scale
    rise = np.dot(pose.wing[1] - root, pose.down)
    span, lift = fit_wing(
        draw,
        root,
        -0.5 * a,
        rise * pose.down,
        lambda s: np.interp(s, [0, 0.23, 0.55, 1], [0, 1, 0.97, 0.44]),
    )
    tip = root + span + lift * 0.44
    wrist = root + span * 0.224 + lift
    if pose.action in ("reach", "climb"):
        wrist -= 0.035 * d
    hinge = root - 0.083 * a - 0.023 * d
    thumb = wrist + 0.045 * a - 0.025 * d
    c(root, hinge, wrist + 0.06 * a, wrist, width=2.3)
    c(root - 0.012 * a, hinge - 0.007 * d, wrist + 0.037 * a, wrist, width=1.38)
    c(wrist, wrist + 0.012 * a - 0.042 * d, thumb, width=1.76)
    c(thumb, thumb - 0.042 * a + 0.023 * d, wrist, width=1.12)
    # The far wing disappears behind the leading edge.
    far = wrist + 0.117 * a + 0.034 * d
    c(root, root + 0.034 * a - 0.089 * d, far, width=1.7)
    c(far, far - 0.061 * a - 0.045 * d, wrist, width=1.5)
    c(root + 0.023 * a - 0.036 * d, far - 0.037 * a + 0.005 * d, far, width=1.1)
    # A thickened leading edge and a long outer finger place the wrist
    # off centre. Folds shorten and crowd together towards the flank.
    shade_plume(draw, hinge, wrist + 0.055 * a, wrist, -0.023 * a, 0.27)
    last = hinge
    for i in range(1, 5):
        t = (i / 4) ** 1.39
        end = hinge * (1 - t) + tip * t + d * (0.069 * np.sin(t * np.pi))
        bend = (wrist + end) * 0.5 - d * (0.012 + 0.058 * t * t) - 0.082 * a * t
        c(wrist, bend, end, width=2.25 if i == 4 else 1.28)
        arc = 0.47 * end + 0.53 * last - d * (0.018 + 0.05 * t)
        shade_plume(draw, wrist, bend, end, 0.012 * d + 0.012 * a, 0.29)
        for k in range(8):
            seed = quadratic(wrist, bend, end, 0.055 + 0.067 * k)
            c(seed, seed + (last - seed) * (0.12 - 0.01 * k), width=0.91, opacity=0.56)
        if i == 4:
            draw.trace([quadratic(wrist, bend, end, r) for r in np.linspace(0, 1, 22)], 1.37, 0.64)
            c(wrist - 0.003 * d, bend - 0.018 * d, end, width=1.36, opacity=0.8)
        c(last, arc, end, width=1.52)
        for j in range(1, 5):
            seed = quadratic(last, arc, end, 0.07 * j)
            c(seed, seed + (wrist - seed) * (0.16 - 0.02 * j), width=0.83, opacity=0.55)
        last = end


def gripping_limb(draw, root, elbow, wrist, foot, down, far):
    """The paw follows the edge tangent, while both bones share the same elbow."""
    c = draw.curve
    scale = np.linalg.norm(foot)
    shade = draw.tone([root, elbow, wrist])
    alpha = 0.60 if far else 0.92
    thigh = elbow - root
    shin = wrist - elbow
    normal = perpendicular(thigh) * scale / max(1, np.linalg.norm(thigh))
    calf = perpendicular(shin) * scale / max(1, np.linalg.norm(shin))
    if np.dot(calf, normal) < 0:
        calf = -calf
    # Round off the shoulder, then taper through the elbow and wrist.
    normal *= 1.53 if far else 1.78
    calf *= 1.37
    for side in (-1, 1):
        outside = elbow + side * 0.108 * (normal + calf)
        c(
            root + 0.15 * side * normal,
            root + 0.27 * thigh + (0.46 * side + 0.095) * normal,
            elbow - 0.14 * thigh + 0.105 * side * normal,
            outside,
            width=1.96,
            opacity=alpha,
            color=shade,
        )
        c(
            outside,
            elbow + 0.26 * shin + (0.21 * side - 0.09) * calf,
            wrist - 0.23 * shin + (0.106 * side - 0.04) * calf,
            wrist + 0.075 * side * calf,
            width=1.68,
            opacity=alpha,
            color=shade,
        )
    shade_plume(draw, root, root + 0.47 * thigh, elbow, normal * 0.35, 0.27)
    c(
        root - 0.15 * normal,
        root - 0.26 * thigh,
        root + 0.15 * normal,
        width=1.27,
        opacity=alpha * 0.78,
        color=shade,
    )
    shade_plume(draw, elbow, elbow + 0.34 * shin - 0.09 * calf, wrist, -0.14 * calf, 0.25)
    for i in range(4):
        base = root + (0.24 + 0.09 * i) * thigh
        c(base - 0.13 * normal, base + 0.14 * thigh + 0.07 * normal, width=0.9, opacity=0.61, color=shade)
    pad = down * scale
    c(wrist - 0.1 * pad, wrist + 0.35 * foot - 0.16 * pad, wrist + 0.61 * foot, width=1.83, color=shade)
    for t in (0.19, 0.4, 0.6):
        toe = wrist + t * foot
        c(
            toe - 0.17 * foot,
            toe + 0.12 * foot - 0.22 * pad,
            toe + 0.17 * foot + 0.16 * pad,
            width=1.67,
            color=shade,
        )
        c(toe + 0.17 * foot + 0.16 * pad, toe + 0.05 * foot, toe, width=0.95, color=shade)


def articulated(scene, pose):
    draw = Drawing(scene.gray)
    c = draw.curve
    L = pose.length
    draw.scale = float(np.clip(L / 390, 1.02, 1.54))
    a = pose.axis
    v = pose.down
    u = a * L
    d = v * L
    tail, curve, hip, back, shoulder, skull, nose = pose.spine
    family = pose.family
    top = pose.subject.top
    bottom = pose.subject.bottom
    if pose.flipped:
        top, bottom = top[::-1], bottom[::-1]

    # Back, belly and tail are supported by the same measured object.
    draw.trace(top[5:93:2], 2.15, 0.66)
    if pose.action != "peek":
        # A distant second edge belongs to the rest of the object.
        close = np.linalg.norm(bottom - top, axis=1) < 0.38 * L
        for indices in np.split(np.arange(101), np.flatnonzero(np.diff(close)) + 1):
            if len(indices) > 10 and close[indices[0]]:
                draw.trace(bottom[indices[::2]], 1.52, 0.62)
    c(tail, curve - 0.014 * d, hip - 0.095 * u, hip + 0.035 * d, width=1.95, opacity=0.71)
    c(tail, curve + 0.065 * d, hip + 0.071 * d, width=1.65, opacity=0.77)
    if pose.action == "peek":
        c(hip, back - 0.08 * d, shoulder - 0.1 * u, shoulder, width=1.84)
        c(curve, tail - 0.03 * u, tail - 0.043 * d, tail + 0.078 * u - 0.08 * d, width=1.79)
        c(tail + 0.078 * u - 0.08 * d, tail - 0.01 * d, tail + 0.014 * u, width=1.24)
    elif family is SERPENT or pose.action == "climb":
        start = tail
        for i in (8, 15, 22, 29, 36):
            reach = np.linalg.norm(bottom[i] - top[i])
            end = top[i] + v * min(reach, 0.19 * L)
            c(start, (start + end) * 0.5 + 0.026 * d, end, width=2.1)
            c(start - 0.012 * d, (start + end) * 0.5 - 0.01 * d, end - 0.011 * d, width=1.0, opacity=0.72)
            start = end
        plume(
            draw, start, start + 0.11 * u + 0.035 * d, start + 0.145 * u - 0.018 * d, 0.025 * d, weight=1.7
        )
    else:
        for i in (-1, 0, 1):
            plume(
                draw,
                tail + 0.075 * u,
                tail + 0.014 * u + i * 0.024 * d,
                tail - 0.014 * u + i * 0.026 * d,
                0.011 * d,
                weight=1.22,
            )
    # Continuous curves carry the eye from the tail through the limb roots,
    # including areas where the photographed surface loses contrast.
    belly = back + d * (0.088 + 0.021 * family.build)
    c(hip + 0.071 * d, belly, shoulder + 0.067 * d, width=1.81, opacity=0.85)
    c(hip + 0.035 * d, back - 0.036 * d, shoulder, width=1.5, opacity=0.68)
    shade_plume(draw, hip + 0.071 * d, belly, shoulder + 0.067 * d, -0.026 * d, 0.19)
    for i in range(10):
        t = 0.09 + 0.085 * i
        pt = quadratic(hip + 0.071 * d, belly, shoulder + 0.067 * d, t)
        c(pt, pt - 0.021 * d - 0.008 * u, pt - 0.026 * d + 0.006 * u, width=0.92, opacity=0.63)

    # The upper and lower neck meet the jaw and the shoulder blade.
    head_axis = nose - skull
    length = max(np.linalg.norm(head_axis), 1.0)
    normal = perpendicular(head_axis) / length
    if np.dot(normal, v) < 0:
        normal = -normal
    height = np.clip(length * (0.87 if family is HATCHLING else 0.66 * family.build), 0.063 * L, 0.14 * L)
    head = Frame(skull, head_axis, normal * height)
    if pose.action == "peek":
        c(shoulder - 0.034 * u, shoulder - 0.068 * u - 0.036 * d, skull - 0.044 * u, skull, width=2.05)
        c(
            shoulder + 0.067 * d,
            shoulder + 0.117 * u + 0.061 * d,
            shoulder + 0.06 * u - 0.056 * d,
            head(0.18, 0.5),
            width=1.91,
        )
        c(shoulder + 0.041 * d, shoulder + 0.077 * u, head(0.06, 0.61), width=1.04, opacity=0.62)
    else:
        bend = (skull + shoulder) * 0.5 - d * 0.04 * family.neck
        c(shoulder, bend - 0.057 * d, skull - 0.057 * u, head(0.10, 0.033), width=1.65)
        c(shoulder + 0.067 * d, bend + 0.13 * d, head(0.09, 0.76), head(0.38, 0.57), width=1.85)
        for i in range(5):
            p = quadratic(shoulder + 0.07 * d, bend + 0.10 * d, head(0.15, 0.55), 0.19 + 0.114 * i)
            c(p - 0.026 * d, p - 0.013 * u - 0.016 * d, p, width=0.91, opacity=0.57)
    c(skull, head(0.27, -0.11), head(0.58, 0.078), nose, width=1.89, opacity=0.89)
    c(head(0.33, 0.56), head(0.67, 0.52), head(0.97, 0.24), width=1.63)
    muzzle(draw, head, young=family is HATCHLING)
    for j in range(2):
        extent = (0.47 + 0.16 * j) * (0.65 if family is HATCHLING else 1.12)
        plume(
            draw,
            head(0.09 * j, 0.09),
            head(-0.2, -0.08 - 0.12 * j),
            head(-extent, -0.06 - 0.27 * j),
            normal * height * 0.091,
            weight=1.65,
        )
    if family in (ARMORED, MEMBRANE, SERPENT):
        for i in range(7):
            j = 27 + 4 * i
            peak = top[j] - d * (0.023 + 0.017 * np.sin(i * 0.7) ** 2) - 0.026 * u
            c(top[j - 2], peak + 0.012 * d, peak, width=1.4)
            c(peak, peak + 0.036 * u, top[j + 2], width=1.8)
            if family is ARMORED:
                for k in range(2):
                    p = top[j] + (0.06 + 0.027 * k) * d
                    c(p - 0.03 * u, p + 0.042 * d, p + 0.026 * u, width=1, opacity=0.67)

    for i, (base, joint, wrist) in enumerate(pose.legs):
        if pose.action == "peek":
            if i < 2:
                continue
            anchor = wrist
            palm = anchor + 0.007 * d
            elbow = shoulder + (0.096 if i == 2 else -0.041) * u + 0.085 * d
            c(shoulder + 0.02 * u, elbow, palm, width=2.24)
            shade_plume(draw, shoulder, elbow, palm, 0.033 * d, 0.32)
            c(shoulder - 0.012 * u, elbow - 0.02 * d, palm - 0.015 * u, width=1.42)
            c(palm - 0.031 * u, palm - 0.014 * d, palm + 0.031 * u, width=1.9)
            for j in range(3):
                knuckle = palm + u * 0.021 * (j - 1)
                claw = knuckle + 0.017 * u + (0.038 + 0.011 * (j % 2)) * d
                c(knuckle - 0.009 * u, knuckle + 0.024 * u - 0.017 * d, claw, width=2)
                c(claw, knuckle + 0.007 * u + 0.014 * d, knuckle, width=1.16)
        else:
            direction = a if pose.action != "glide" else -a
            foot = direction * L * (0.052 if i % 2 == 0 else 0.066)
            gripping_limb(draw, base, joint, wrist, foot, v, i % 2 == 0)

    if pose.action == "peek":
        resting_wings(draw, shoulder - 0.042 * u, -u * 0.26, -d * 0.136)
    elif family.wings == "membrane":
        membrane(draw, pose, shoulder)
    elif family.wings == "fin":
        for i in range(4):
            tip = back - u * (0.14 + 0.03 * i) - d * (0.06 - 0.03 * i)
            plume(draw, shoulder, back - 0.08 * d, tip, 0.019 * d, weight=1.55)
    elif pose.action == "glide":
        wing_fan(draw, shoulder, -u * 0.49, -d * 0.29, count=14)
        wing_fan(draw, shoulder - 0.01 * u, u * 0.174, -d * 0.223, count=9)
    else:
        resting_wings(draw, shoulder, -u * 0.36, -d * 0.146)
    return draw


def from_scene(scene, variant=0):
    if min(scene.gray.shape) < 80 or scene.gray.std() < 5:
        raise NoSilhouette("No clear edges")
    candidates, tried = propose(scene)
    seen = set()
    coils = []
    choices = []
    alternate_coil = None
    for pose in candidates:
        key = (id(pose.subject), pose.action, pose.family.name, pose.flipped)
        if key in seen:
            continue
        if pose.action == "sleep":
            ring, shape, angle = pose.auxiliary
            center = np.array(ring[1:3])
            if any(np.linalg.norm(center - c) < 0.64 * max(r, ring[3]) for c, r in coils):
                continue
            if pose.flipped:
                angle = 180 - angle
            draw = curled(scene.gray, ring, shape, angle)
        elif pose.action == "ridge":
            draw = stretched(scene.gray, pose.auxiliary, variant % 3)
        else:
            draw = articulated(scene, pose)
        if not accepted(draw, scene.faces):
            continue
        seen.add(key)
        if pose.action == "sleep":
            coils.append((center, ring[3]))
            if not choices:
                # Prefer a different support. If there is only one enclosure,
                # refit the head, feet and folded wing along the opposite arc.
                alternate_coil = (ring, shape, 180 - angle if angle != 90 else 134)
        for name, value in (
            ("subject", pose.subject.kind),
            ("family", pose.family.name),
            ("pose", pose.action),
            ("candidates", tried),
        ):
            draw.root.set("data-" + name, str(value))
        if variant == 0 or (not choices and pose.action == "ridge" and variant == 1):
            return draw
        choices.append(draw)
        if len(choices) > variant or len(choices) >= 4:
            break
    if len(choices) == 1 and alternate_coil and variant % 2:
        opposite = curled(scene.gray, *alternate_coil)
        if accepted(opposite, scene.faces):
            opposite.root.attrib.update(choices[0].root.attrib)
            return opposite
    if choices:
        return choices[variant % len(choices)]
    raise NoSilhouette("No connected pose within frame")
