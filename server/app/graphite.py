"""Sample local graphite density from anatomical studies, along a photographed surface."""

import base64
from functools import lru_cache
from pkgutil import get_data
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from .flank import Graphite, tail
from .pencil import accepted

# Rectangles in the two original study sheets only. No photo landmarks are stored.
HEADS = (
    (12, 67, 603, 379),
    (690, 65, 1153, 381),
    (5, 471, 596, 794),
    (649, 475, 1221, 772),
    (15, 868, 602, 1192),
    (673, 895, 1213, 1182),
)
PARTS = (
    (16, 31, 611, 287),
    (648, 38, 1244, 289),
    (15, 355, 610, 576),
    (643, 340, 1229, 583),
    (83, 583, 517, 905),
    (695, 596, 1111, 903),
    (85, 919, 465, 1241),
    (700, 918, 1070, 1243),
)
# UV coordinates on the original plates. Pin the iris and muzzle independently.
# Last two fields are the eyelid width and relative height. A closed eyelid has zero height.
EYES = (
    (0.735, 0.498, 0.063, 0.045),
    (0.736, 0.49, 0.088, 0.085),
    (0.722, 0.457, 0.067, 0.05),
    (0.71, 0.526, 0.082, 0),
    (0.735, 0.50, 0.058, 0.032),
    (0.71, 0.558, 0.081, 0),
)
NOSE = (0.677, 0.651, 0.663, 0.71, 0.677, 0.708)


@lru_cache(maxsize=2)
def _page(file):
    raw = get_data(__package__, "studies/" + file + ".png")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


@lru_cache(maxsize=16)
def plate(file, index):
    x, y, a, b = (HEADS if file == "heads" else PARTS)[index]
    value = _page(file)[y:b, x:a].astype(np.float32)
    # Paper contributes no colour. Keep both fine striations and broad shadows.
    weight = np.clip((246 - value) / 229.0, 0, 1)
    return np.uint8(255 * weight**0.85)


def texture(file, index, width, height):
    tile = plate(file, index)
    h, w = tile.shape
    scale = min(1.0, max(1.7 * width / w, 1.7 * height / h))
    if scale < 0.96:
        grain = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        dark = cv2.resize(
            cv2.dilate(tile, np.ones((3, 3), np.uint8)),
            (grain.shape[1], grain.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.addWeighted(grain, 0.64, dark, 0.36, 0)
    return tile


class Pigment:
    def __init__(self, scene):
        self.scene = scene
        self.mask = np.zeros_like(scene.gray)
        self.rejected = False
        self.iris = None

    def lay(self, tile, x0, y0, u, v, gain):
        h, w = self.mask.shape
        # Work only in a local bounding box. Detect clipping before trimming the raster.
        rows, cols = u.shape
        stroke = cv2.remap(
            tile,
            (u * (tile.shape[1] - 1)).astype(np.float32),
            (v * (tile.shape[0] - 1)).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        clipped = stroke[max(0, -y0) : min(rows, h - y0), max(0, -x0) : min(cols, w - x0)]
        if clipped.size == 0 or clipped.sum() < 0.987 * stroke.sum():
            self.rejected = True
            return
        y, x = max(y0, 0), max(x0, 0)
        region = self.mask[y : y + clipped.shape[0], x : x + clipped.shape[1]]
        if region.shape != clipped.shape:
            self.rejected = True
            return
        # Preserve tonal detail across scales. Never tint the paper between pencil marks.
        tone = np.clip((clipped.astype(np.float32) - 4) * gain, 0, 254).astype(np.uint8)
        np.maximum(region, tone, out=region)

    def strip(self, file, index, origin, along, down, width, top, bottom, gain=1.6):
        """Inverse map a stroke field between two curves, in axes of the selected object."""
        samples = np.linspace(0, 1, len(top))
        guides = origin + along * (width * samples[:, None])
        border = np.vstack([guides + down * top[:, None], guides + down * bottom[:, None]])
        left, above = np.floor(border.min(axis=0)).astype(int) - 2
        right, below = np.ceil(border.max(axis=0)).astype(int) + 2
        y, x = np.ogrid[above:below, left:right]
        u = ((x - origin[0]) * along[0] + (y - origin[1]) * along[1]) / width
        z = (x - origin[0]) * down[0] + (y - origin[1]) * down[1]
        height = np.maximum(3.0, bottom - top)
        v = (z - np.interp(u, samples, top)) / np.interp(u, samples, height)
        self.lay(texture(file, index, width, np.median(height)), left, above, u, v, gain)

    def stamp(self, file, index, left, along, down, width, height, gain):
        self.strip(file, index, left, along, down, width, np.zeros(2), np.full(2, height), gain)

    def finish(self, ink):
        if self.rejected or not accepted(ink.draw, self.scene.faces):
            return None
        box = cv2.boundingRect(self.mask)
        if box[2] < 1 or box[3] < 1:
            return None
        h, w = self.mask.shape
        x, y = max(0, box[0] - 4), max(0, box[1] - 4)
        section = np.s_[y : min(h, box[1] + box[3] + 4), x : min(w, box[0] + box[2] + 4)]
        pigment = self.mask[section].astype(np.float32) / 255
        if np.any(
            (cv2.dilate(self.scene.faces[section], np.ones((7, 7), np.uint8)) > 0) & (pigment > 0.01)
        ):
            return None
        lightness = ink.draw.gray[section].astype(np.float32)
        # A pale stroke lies underneath each darker one on dark material.
        # Avoid inverting pictorial shadows when crossing lights in the photograph.
        shade = np.clip((169.0 - lightness) / 140.0, 0, 1)
        strength = cv2.GaussianBlur(pigment, (0, 0), 1.25)
        wide = cv2.dilate(pigment, np.ones((3, 3), np.uint8))
        rim = cv2.GaussianBlur(wide, (0, 0), 0.64)
        lit = np.clip(0.64 * shade * rim + 0.22 * strength, 0, 0.70)
        alpha = np.clip((pigment - 0.57 * strength) * 1.31 + 0.33 * pigment, 0, 0.995)
        intensity = alpha * 12 + lit * (1 - alpha) * 232
        opacity = alpha + lit * (1 - alpha)
        tone = intensity / np.maximum(0.001, opacity)
        result = np.empty((*tone.shape, 4), np.uint8)
        result[:, :, :3] = np.clip(tone, 0, 255).astype(np.uint8)[:, :, None]
        result[:, :, 3] = np.clip(opacity * 255, 0, 255).astype(np.uint8)
        if self.iris is not None:
            center, axis, down, span, rise = self.iris
            center = center - np.array([x, y])

            def lens(coords, color):
                pts = [center + axis * span * i + down * rise * j for i, j in coords]
                cv2.fillConvexPoly(
                    result,
                    np.int32(np.rint(np.array(pts) * 16)),
                    (color, color, color, 250),
                    cv2.LINE_AA,
                    4,
                )

            lens([(-0.68, -0.46), (0.36, -0.38), (0.65, -0.11), (0.34, 0.45), (-0.19, 0.47)], 9)
            lens([(-0.49, -0.245), (0.28, -0.189), (0.45, -0.04), (0.21, 0.289), (-0.16, 0.268)], 238)
            lens([(-0.112, -0.32), (0.109, -0.223), (0.104, 0.05), (0.048, 0.339), (-0.073, 0.115)], 6)
            lens([(-0.17, -0.17), (-0.05, -0.21), (0.015, -0.09), (-0.09, 0.018)], 255)
        if np.any((result[:, :, 3] > 0) & (self.scene.faces[section] > 0)):
            return None
        ok, png = cv2.imencode(".png", result, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError("Could not encode graphite marks")
        href = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        ET.SubElement(
            ink.draw.ink,
            "image",
            x=str(x),
            y=str(y),
            width=str(result.shape[1]),
            height=str(result.shape[0]),
            attrib={"{http://www.w3.org/1999/xlink}href": href},
        )
        return ink.draw


def unroll(p, a, b):
    positions = np.linspace(a, b, 85)
    axis = np.arange(len(p.upper))
    top = np.interp(positions, axis, p.upper)
    bottom = np.interp(positions, axis, p.lower)
    base = p.origin + p.axis * (p.length * a / 200)
    return base, (b - a) * p.length / 200, top, bottom


def portrait(layer, p, pose, index):
    # Fit the muzzle to the observed taper. Keep the nose on the ridge, but allow
    # the long horns to sweep behind the skull instead of bending with every pebble.
    span = p.snout - p.brow
    width_units = np.clip(span * 1.29, 44, 59)
    if index == 1:
        width_units *= 0.85
    first = p.snout - width_units
    base, width, top, bottom = unroll(p, first, p.snout)
    t = np.linspace(0, 1, len(top))
    raw = plate("heads", index)
    aspect = raw.shape[0] / raw.shape[1]
    height = width * aspect
    head_depth = np.median(bottom[55:74] - top[55:74])
    h = np.clip(1.43 * head_depth, 0.73 * height, 0.982 * height)
    s, v, ew, eh = EYES[index]
    # The slit at the taper must not stretch the entire skull with it.
    chin = np.clip((bottom[-1] - top[-1]) * 0.38, 0.065 * h, 0.24 * h)
    nose_top = top[-1] + chin - NOSE[index] * h
    temple = np.interp(s, t, top)
    eye_top = temple - v * h + np.clip(head_depth * 0.32, 0.185 * h, 0.316 * h)
    slope = np.clip((nose_top - eye_top) / (1.0 - s), -0.37 * width, 0.54 * width)
    left = eye_top + (np.maximum(t, s - 0.4) - s) * slope * 0.27 + 0.20 * (top - temple)
    trend = eye_top + slope * (t - s)
    upper = np.where(t < s, left, trend)
    upper += np.clip((t - s) / (1 - s), 0, 1) ** 1.5 * (nose_top - trend[-1])
    ridge = top - 0.31 * h
    blend = 0.15 * np.sin(np.clip((t - 0.38) * 2, 0, 1) * np.pi) ** 2
    upper = upper * (1 - blend) + ridge * blend
    upper = cv2.GaussianBlur(upper[:, None], (1, 0), 2.75).ravel()
    layer.strip("heads", index, base, p.axis, p.down, width, upper, upper + h, 1.86)
    if eh:
        centre = base + p.axis * width * s + p.down * (np.interp(s, t, upper) + h * v)
        layer.iris = (centre, p.axis, p.down, max(5.0, width * ew * 1.16), max(3.2, h * eh * 1.34))
    j = round(0.55 * (len(t) - 1))
    return base + p.axis * (width * t[j]) + p.down * (upper[j] + 0.86 * h)


def folded(layer, p, pose, index):
    end = p.shoulder + 3
    start = max(p.tail + 13, p.hip - 0.61 * (p.shoulder - p.hip))
    base, width, top, bottom = unroll(p, start, end)
    t = np.linspace(0, 1, len(top))
    span = bottom - top
    # Place the leading edge against the real crest, then recover the strongest
    # continuous interior fold to determine the length of the primaries.
    rows = np.linspace(0.28, 0.99, 39)
    coords = base + p.axis * (width * t[:, None]) + p.down * (top + span * rows[:, None])[:, :, None]
    gray = cv2.remap(layer.scene.gray, coords.astype(np.float32), None, cv2.INTER_LINEAR)
    from .silhouette import seam

    reward = np.log1p(abs(np.gradient(gray.astype(float), axis=0))) - 5 * abs(rows[:, None] - 0.68)
    locations, _ = seam(reward)
    level = rows[locations]
    height = np.clip(span * (0.55 + 0.44 * level), 0.188 * width, 0.50 * width)
    outline = np.interp(t, [0, 0.15, 0.34, 0.6, 0.81, 1], [0.86, 0.55, 0.31, 0.16, 0.066, 0.115])
    if index >= 2:
        outline = np.interp(t, [0, 0.1, 0.35, 0.72, 1], [0.81, 0.68, 0.39, 0.2, 0.11])
    # Vary curvature gently, keeping long feathers straight enough to read.
    chord = top[-1] * t + top[0] * (1 - t)
    upper = 0.8 * top + 0.2 * chord + (0.075 - 0.69 * outline) * height
    upper = cv2.GaussianBlur(upper[:, None], (1, 0), 3.7).ravel()
    lower = upper + cv2.GaussianBlur(height[:, None], (1, 0), 4.3).ravel()
    layer.strip("limbs", index, base, p.axis, p.down, width, upper, lower, 1.72)


def foot(layer, p, joint, hind, far, pose, scaled):
    reach = p.lower[joint] - p.upper[joint]
    climbing = pose == "climb" and far
    normal = -p.down if climbing else p.down
    direction = p.axis
    size = np.clip(reach * 0.91, p.length * 0.075, p.length * 0.145)
    if far:
        size *= 0.74
    if pose == "rest":
        size *= 0.78
    height = size * 0.94
    width = size * (1.04 if hind else 0.97)
    pivot = joint + (10 if far else -2)
    if hind:
        pivot -= 4
    toe = pivot + (3 if hind else 6)
    contact = p(toe, 0.018 if climbing else (0.884 if far else 1.035))
    # The claws land on a measured edge while the proximal end joins the flank.
    index = (6 if hind else 4) + int(scaled)
    anchor = contact - direction * width * 0.77 - normal * height * 0.94
    layer.stamp("limbs", index, anchor, direction, normal, width, height, 1.45 if far else 2.22)


def on_flank(scene, p, pose, variation=0):
    layer = Pigment(scene)
    ink = Graphite(scene, p, seed=p.brow + p.shoulder)
    ink.ridge()
    tail(ink)
    plated = pose in ("mantle", "climb")
    length = p.length
    size = (p.lower[p.brow] - p.upper[p.brow]) / length
    if pose == "rest":
        index = 3 if p.axis[1] > 0.08 else 5
    elif plated:
        index = 2 if size > 0.12 else 4
    elif size > 0.172 and length < 0.71 * max(scene.gray.shape):
        index = 1
    else:
        index = 0 if size > 0.076 else 4
    if variation:
        index = (1, 0, 4, 5, 2, 3)[index]
    jaw = portrait(layer, p, pose, index)
    ink.draw.root.set("data-profile", str(index))
    a, b = p.hip, p.shoulder
    for far in [True, False]:
        for j, hind in [(a, True), (b, False)]:
            foot(layer, p, j, hind, far, pose, plated)
    folded(layer, p, pose, 2 * int(plated) + int(p.upper[a] < p.upper[b]))
    # Lead the musculature from the real shoulder slope into the cheek.
    unit = p.length / 200
    gap = p.brow - b
    a1 = p(b, 0.20)
    a2 = p(b + 0.33 * gap, 0.405)
    a3 = p(b + 0.91 * gap, 0.265)
    a4 = jaw - p.down * min(0.055 * length, 0.51 * (p.lower[p.brow] - p.upper[p.brow]))
    ink.line(a1, a2, a3, a4, w=1.54, a=0.73)
    ink.line(a1 + 0.008 * p.down * length, a2, a3 + 0.009 * p.down * length, a4, w=1.02, light=True, a=0.52)
    # Shoulder creases and overlapping, irregular rows of scales run tangentially to the face.
    for j in range(3):
        advance = 0.015 * j
        for t in np.linspace(0.075 + advance, 0.62, 8 - j):
            k = b + gap * t
            girth = p.lower[round(k)] - p.upper[round(k)]
            ds = min(0.11 * girth, unit * 2.15)
            z = 0.18 + 0.104 * j + 0.074 * np.sin(t * 5)
            root = p(k, z)
            ink.line(
                root,
                root + 0.67 * p.down * ds,
                root + 1.23 * p.axis * ds + 0.67 * p.down * ds,
                root + 1.38 * p.axis * ds - 0.1 * p.down * ds,
                w=1.08,
                a=0.58,
            )
            ink.line(
                root + 0.69 * p.down * ds,
                root + p.down * ds + 0.86 * p.axis * ds,
                w=0.81,
                light=True,
                a=0.44,
            )
    for i in range(8):
        k = b + gap * (0.052 + 0.078 * i)
        spur = p(k) - unit * ((2.14 + 0.91 * np.sin(i * 1.3)) * p.down + 2.18 * p.axis)
        ink.line(p(k - 1.6), spur + unit * p.axis, spur, w=1.22, a=0.86)
        ink.line(spur, p(k + 0.68, 0.019), p(k + 1.36), w=1.62)
        ink.shadow(p(k - 1.6), spur, p(k + 1.36), unit * p.down * 2, 0.63)
    # Only add the portions missing from the photograph, especially under the jaw.
    start = p(b - 0.02 * gap, 0.738)
    mid = p(b + 0.61 * gap, 0.937)
    ink.line(start, mid, jaw, w=2.16, a=0.92)
    ink.line(start, mid - 0.013 * length * p.down, jaw, w=1.15, light=True, a=0.72)
    ink.shadow(start, mid, jaw, -0.035 * p.down * length, 0.39)
    for t in np.linspace(0.08, 0.84, 10):
        pt = (1 - t) ** 2 * start + 2 * (1 - t) * t * mid + t**2 * jaw
        ink.line(
            pt,
            pt - 0.013 * length * p.axis - 0.014 * length * p.down,
            pt - 0.026 * length * p.down,
            w=1.34,
            a=0.85,
        )
        ink.line(
            pt + 0.002 * p.axis * length,
            pt - 0.011 * length * p.axis - 0.014 * length * p.down,
            pt - 0.023 * length * p.down,
            w=0.9,
            a=0.61,
            light=True,
        )
    ink.line(p(a, 0.83), p((a + b) * 0.5, 0.9), p(b, 0.835), w=1.24, a=0.57)
    return layer.finish(ink)


def coil_wing(layer, p):
    # Polar coordinates follow the outer edge, even if it is an eccentric rim.
    # Feather lengths stop along an interior crease of the actual subject.
    reach = int(max(p.outer)) + 4
    x0, y0 = np.floor(p.centre).astype(int) - reach
    y, x = np.ogrid[y0 : y0 + 2 * reach, x0 : x0 + 2 * reach]
    dx, dy = x - p.centre[0], y - p.centre[1]
    theta = np.degrees(np.arctan2(dy, dx)) % 360
    radius = np.hypot(dx, dy)
    i = theta.astype(int)
    outer = p.outer[i]
    inner = p.inner[i]
    angle = (theta - p.turn) % 360
    if p.reflected:
        angle = (180 - angle) % 360
    u = (angle - 146) / 148.0
    leading = np.interp(u, [0, 0.15, 0.4, 0.7, 1], [0.80, 0.59, 0.22, 0.11, 0.08])
    scale = 0.68 * (outer - inner) + 0.35 * p.radius
    v = (0.975 * outer - radius) / scale + 0.76 * leading
    layer.lay(texture("limbs", 0, 2 * p.radius, 0.61 * p.radius), x0, y0, u, v, 1.67)


def on_coil(scene, p, waking):
    layer = Pigment(scene)
    ink = Graphite(scene, p, seed=round(p.radius))
    ink.draw.scale = ink.scale = float(np.clip(p.radius / 115, 0.48, 1.36))
    r = p.edge
    q = p.local
    line = ink.line
    for start, end, depth in [(22, 315, 0), (159, 269, 0.93), (36, 142, 0.84)]:
        ink.draw.trace([r(i, depth) for i in range(start, end, 3)], 1.26, 0.71)
    # The curled tail forms an irregular spiral along the lower edge.
    for a in range(26, 184, 19):
        t = (a - 26) / 171
        v = 0.15 + 0.82 * t
        first = r(a, v)
        last = r(a + 19, v + 0.091)
        bend = 2 * r(a + 9, v + 0.047) - 0.5 * (first + last)
        ink.shadow(first, bend, last, 0.21 * (r(a + 9) - bend), 0.55)
        line(first, bend, last, w=2.28)
        line(r(a, v + 0.039), bend, r(a + 17, v + 0.125), w=1.08, light=True, a=0.68)
    for a in range(53, 164, 9):
        line(r(a, 0.16), r(a + 3, 0.31), r(a + 3, 0.51), w=1.03, a=0.71)
    for j in range(5):
        tip = r(-11 + j * 7, 0.68 - 0.132 * j)
        bend = r(21, 0.76 - 0.13 * j)
        line(r(42, 0.42), bend, tip, w=1.64)
        line(tip, bend + 0.143 * (p.centre - bend), r(38, 0.43), w=1.12, a=0.74)
    # Tuck the cheek against the warm side of the folded wing. The measured
    # chord determines the size and tilt of the skull and determines the wrist.
    skull = q(0.237, -0.113)
    nose = q(-0.588, 0.283)
    axis = nose - skull
    length = np.linalg.norm(axis)
    axis /= length
    down = np.array([axis[1], -axis[0]]) * (-1 if p.reflected else 1)
    index = 1 if waking else (5 if p.kind == "ring" else 3)
    width = min(length * 1.63, p.radius * 1.47)
    height = min(width * (0.64 if waking else 0.54), p.radius * 0.847)
    left = nose - width * 0.986 * axis - height * NOSE[index] * down
    layer.stamp("heads", index, left, axis, down, width, height, 1.97)
    if waking:
        s, v, ew, eh = EYES[index]
        layer.iris = (left + s * width * axis + v * height * down, axis, down, width * ew, height * eh)
    line(r(283, 0.16), r(318, 0.07), r(358, 0.49), skull + 0.20 * p.radius * down, w=2.1)
    for a in range(308, 353, 7):
        line(r(a, 0.2), r(a + 7, 0.56), r(a + 6, 0.73), w=1.18)
    line(r(170, 0.42), q(-0.78, 0.23), q(-0.527, 0.42), w=1.86)
    coil_wing(layer, p)
    # Foreleg bends over the tail. Fit the wrist and claw pads to the inner edge.
    axis = q(-0.57, 0.65) - q(0.50, 0.63)
    axis /= max(1.0, np.linalg.norm(axis))
    down = np.array([axis[1], -axis[0]]) * (-1 if p.reflected else 1)
    shoulder = q(0.41, -0.016)
    contact = r(110, 0.967)
    width = np.clip((contact - shoulder) @ axis / 0.65, 0.61 * p.radius, 1.14 * p.radius)
    height = np.clip((contact - shoulder) @ down / 0.85, 0.47 * p.radius, 0.74 * p.radius)
    anchor = shoulder - 0.19 * width * axis - 0.098 * height * down
    layer.stamp("limbs", 5, anchor, axis, down, width, height, 1.99)
    line(shoulder, q(0.56, -0.1), r(347, 0.65), r(14, 0.64), w=1.97)
    line(r(15, 0.66), q(0.672, 0.45), contact - 0.29 * p.radius * axis, w=1.63)
    line(r(265, 0.38), r(281, 0.62), q(0.165, -0.35), q(0.09, -0.22), w=1.56)
    for i in range(6):
        a = 298 + 8 * i
        start = r(a, 0.35)
        end = shoulder + 0.15 * (start - shoulder) + p.radius * (i - 2.5) * 0.057 * down
        bend = q(0.49 + 0.026 * i, -0.37 + 0.074 * i)
        ink.shadow(start, bend, end, 0.11 * axis * p.radius, 0.37)
        line(start, bend, end, w=1.26)
        line(start, bend - 0.034 * p.radius * axis, end, w=0.82, light=True, a=0.61)
    ink.draw.root.set("data-profile", str(index))
    return layer.finish(ink)
