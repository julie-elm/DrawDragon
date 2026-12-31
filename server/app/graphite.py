"""Sample local graphite density from anatomical studies, along a photographed surface."""

import base64
from functools import lru_cache
from pkgutil import get_data
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from .anatomy import connect, softened
from .collar import Head, fit_neck
from .flank import Graphite
from .pencil import accepted

# Rectangles in the original study sheets only. No photo landmarks are stored.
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
SPINE = ((4, 5, 1532, 301), (5, 319, 1532, 611), (5, 645, 1532, 840), (6, 856, 1532, 1004))
SHEETS = {"heads": HEADS, "limbs": PARTS, "spine": SPINE}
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
# Nape search centre and crown height on the study sheet, excluding horns.
NAPE = (
    (0.44, 0.427, 0.294),
    (0.398, 0.373, 0.25),
    (0.468, 0.42, 0.328),
    (0.50, 0.43, 0.327),
    (0.498, 0.405, 0.297),
    (0.495, 0.413, 0.296),
)
NOSE = (0.677, 0.651, 0.663, 0.71, 0.677, 0.708)


@lru_cache(maxsize=3)
def _page(file):
    raw = get_data(__package__, "studies/" + file + ".png")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


@lru_cache(maxsize=18)
def plate(file, index):
    x, y, a, b = SHEETS[file][index]
    value = _page(file)[y:b, x:a].astype(np.float32)
    # Paper contributes no colour. Keep both fine striations and broad shadows.
    weight = np.clip((246 - value) / 229.0, 0, 1)
    if file == "heads" and index == 4:
        # The river study includes two long barbels below its chin. They cross the
        # throat when bent onto a ridge. Retain the cheek tufts and the mouth.
        u = np.linspace(0, 1, value.shape[1])
        v = np.linspace(0, 1, value.shape[0])[:, None]
        jaw = np.interp(
            u,
            [0, 0.15, 0.25, 0.38, 0.46, 0.54, 0.608, 0.675, 0.72, 0.76, 0.83, 0.92, 1],
            [0.67, 0.718, 0.745, 0.83, 0.879, 0.902, 0.841, 0.789, 0.766, 0.764, 0.775, 0.82, 0.84],
        )
        weight *= np.clip((jaw - v) / 0.015, 0, 1)
    return np.uint8(255 * weight**0.85)


def texture(file, index, width, height):
    tile = plate(file, index)
    h, w = tile.shape
    scale = min(1.0, max(1.7 * width / w, 1.7 * height / h))
    if file == "spine":
        scale = min(scale, max(0.07, 1.88 * width / w))
    if scale < 0.96:
        sy = min(1.0, max(scale, 1.52 * height / h)) if file == "spine" and index < 2 else scale
        grain = cv2.resize(tile, None, fx=scale, fy=sy, interpolation=cv2.INTER_AREA)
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

    def lay(self, tile, x0, y0, u, v, gain, cover=0):
        h, w = self.mask.shape
        # Work only in a local bounding box. Detect clipping before trimming the raster.
        rows, cols = u.shape
        maps = ((u * (tile.shape[1] - 1)).astype(np.float32), (v * (tile.shape[0] - 1)).astype(np.float32))
        stroke = cv2.remap(tile, *maps, cv2.INTER_LINEAR)
        visible = np.s_[max(0, -y0) : min(rows, h - y0), max(0, -x0) : min(cols, w - x0)]
        clipped = stroke[visible]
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
        if cover:
            # Only attenuate graphite underneath the leading feathers.
            above = np.maximum.accumulate(tile, axis=0)
            below = np.maximum.accumulate(tile[::-1], axis=0)[::-1]
            interior = np.clip(np.minimum(above, below).astype(np.float32) / 48, 0, 1)
            veil = cv2.remap(interior, *maps, cv2.INTER_LINEAR)[visible]
            region[:] = np.uint8(region * (1.0 - cover * cv2.GaussianBlur(veil, (0, 0), 0.9)))
        np.maximum(region, tone, out=region)

    def strip(self, file, index, origin, along, down, width, top, bottom, gain=1.6, *, source=None):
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
        self.lay(
            texture(file, index, width, np.median(height)) if source is None else source,
            left,
            above,
            u,
            v,
            gain,
            0.58 if file == "heads" else 0.80 if file == "limbs" and index < 4 else 0,
        )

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
        # A soft reveal begins at the actual iris or at the crown of the sleeping head.
        p = ink.body
        if self.iris is not None:
            focus = self.iris[0]
        elif hasattr(p, "brow"):
            focus = p(0.41 * p.brow + 0.59 * p.snout, 0.33)
        else:
            focus = p.local(-0.18, 0.02)
        corners = np.array([[a, b] for a in (x, x + result.shape[1]) for b in (y, y + result.shape[0])])
        extent = np.max(np.linalg.norm(corners - focus, axis=1)) + max(w, h) * 0.044
        ink.draw.root.set("data-reveal", " ".join(str(round(float(v), 2)) for v in [*focus, extent, w, h]))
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


@lru_cache(maxsize=8)
def underside(file, index):
    """Measure the last dark pencil mark in each column of a study."""
    tile = plate(file, index)
    h, w = tile.shape
    last = np.max(np.where(tile >= 84, np.arange(h)[:, None], -1), axis=0)
    keep = np.flatnonzero(last >= 0)
    return softened(np.interp(np.arange(w), keep, last[keep]) / (h - 1), max(2, w * 0.008))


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

    # The nape is a real pencil stroke in the mane, below the horns. Mark
    # a search area on each study (in UV units) and find its strongest tuft.
    nape_u, nape_v, roof = NAPE[index]
    u0, v0 = np.meshgrid(
        np.linspace(nape_u - 0.048, nape_u + 0.048, 23), np.linspace(nape_v - 0.061, nape_v + 0.061, 25)
    )
    sample = cv2.remap(
        raw,
        (u0 * (raw.shape[1] - 1)).astype(np.float32),
        (v0 * (raw.shape[0] - 1)).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    score = sample.astype(float) - 64 * (((u0 - nape_u) / 0.048) ** 2 + ((v0 - nape_v) / 0.061) ** 2)
    pick = score.argmax()
    nape_u, nape_v = float(u0.flat[pick]), float(v0.flat[pick])

    jaw_u = 0.68
    border = underside("heads", index)
    jaw_v = border[round(jaw_u * (raw.shape[1] - 1))]

    def position(u, f):
        return base + p.axis * width * u + p.down * (np.interp(u, t, upper) + f * h)

    head = Head(position(nape_u, nape_v), position(jaw_u, jaw_v), h * (jaw_v - roof))
    if eh:
        layer.iris = (position(s, v), p.axis, p.down, max(5.0, width * ew * 1.16), max(3.2, h * eh * 1.34))

    def draw_head(collar):
        tile = texture("heads", index, width, h)
        # Compress only the tufts below the nape, so the upper attachment
        # and brow stay registered as the lower edge bends to the throat.
        if collar is not None:
            cols = np.linspace(0, 1, tile.shape[1])
            rows = np.linspace(0, 1, tile.shape[0])[:, None]
            at = jaw_u + np.linspace(-collar.width / width, 0, len(collar.throat))
            limit = (np.interp(cols, at, collar.throat) - np.interp(cols, t, upper)) / h
            ends = np.interp(cols, np.linspace(0, 1, len(border)), border)
            lift = softened(np.maximum(0.0, ends - limit), max(1.0, 0.017 * len(cols)))
            lift *= np.clip((jaw_u - cols) / 0.09, 0, 1)
            start = nape_v + 0.03
            squeeze = np.minimum(0.64, lift / np.maximum(0.05, ends - start))
            z = rows + np.maximum(0.0, rows - start) * squeeze / (1.0 - squeeze)
            tile = cv2.remap(
                tile,
                np.broadcast_to(np.arange(tile.shape[1], dtype=np.float32), tile.shape),
                (z * (tile.shape[0] - 1)).astype(np.float32),
                cv2.INTER_LINEAR,
            )
            keep = np.clip(((limit - rows) * h + 1.4) / 2.5, 0, 1)
            tile = np.uint8(tile * np.where(cols < jaw_u, keep, 1.0))
        layer.strip("heads", index, base, p.axis, p.down, width, upper, upper + h, 1.81, source=tile)

    return head, draw_head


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


def limb(layer, p, leg, scaled):
    """Bend the etude at the elbow and register both the root and the claw pad."""
    axis = p.axis
    down = -p.down if leg.up else p.down
    root, contact = leg.root, leg.foot
    # Carry the far foreleg up behind the chest before masking it at the
    # throat. A fixed UV cutoff left the upper arm poking out of the paw.
    tucked = leg.far and not leg.rear and not leg.up
    if tucked:
        root = root - down * 0.38 * leg.unit
    height = (contact - root) @ down / 0.807
    width = leg.unit / 0.807 * (1.06 if leg.rear else 1.15)
    index = (6 if leg.rear else 4) + int(scaled)
    # Anchor landmarks on the source plate. Change the reach gradually along the bones.
    root_u = (0.263, 0.243, 0.267, 0.246)[index - 4]
    pad_u = (0.79, 0.746, 0.748, 0.746)[index - 4]
    root_v, pad_v = 0.115, 0.922
    advance = (contact - root) @ axis
    stretch = advance - width * (pad_u - root_u)
    low = -root_u * width + min(0, stretch) - 2
    high = (1 - root_u) * width + max(0, stretch) + 2
    origin = root - 0.25 * down * height
    # Inverse shear keeps the extremities undistorted, even for an oblique limb.
    corners = np.stack([origin + axis * a + down * b for a in (low, high) for b in (0, 1.32 * height)])
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    y, x = np.ogrid[y0:y1, x0:x1]
    across = (x - root[0]) * axis[0] + (y - root[1]) * axis[1]
    below = (x - root[0]) * down[0] + (y - root[1]) * down[1]
    v = below / height + root_v
    t = np.clip((v - 0.64) / 0.22, 0, 1)
    v -= t * leg.slope * np.clip(across - advance, -0.25 * width, 0.25 * width) / height
    t = np.clip((v - root_v) / (pad_v - root_v), 0, 1)
    u = root_u + (across - stretch * t * t * (3 - 2 * t)) / width
    pressure = 1.43 if leg.far else 2.22
    if leg.far and leg.rear and not leg.up:
        u = np.where(v < 0.28, -2, u)
    layer.lay(texture("limbs", index, width, height), x0, y0, u, v, pressure, 0.8 if not leg.far else 0)


def hide_far_arm(layer, p, base, width, throat):
    """Use the same throat for the skin and the occlusion edge of the far paw."""
    # The only pigment placed here so far is the far side of the rig.
    x, y, w, h = cv2.boundingRect(layer.mask)
    if w == 0 or h == 0:
        return
    region = layer.mask[y : y + h, x : x + w]
    j, i = np.nonzero(region)
    ax = i + x - base[0]
    ay = j + y - base[1]
    u = (ax * p.axis[0] + ay * p.axis[1]) / width
    z = ax * p.down[0] + ay * p.down[1]
    off = z - np.interp(u, np.linspace(0, 1, len(throat)), throat)
    hidden = (u >= 0) & (u <= 1) & (off < -0.75)
    region[j[hidden], i[hidden]] = 0


def trace_nape(layer, p, collar, head):
    """Continue the strongest stroke at the base of the mane up to the skull."""
    length = collar.width * collar.join
    u = np.linspace(0.075, 1, max(12, round(length)))
    z = np.interp(u * collar.join, np.linspace(0, 1, len(collar.back)), collar.back)
    mid = collar.base + (u * length)[:, None] * p.axis + z[:, None] * p.down
    # Snap to overlapping feathers/scales instead of running a parallel outline.
    band = max(2, min(6, round(0.09 * head.skull_depth)))
    samples = np.arange(-band, band + 1)
    probe = mid[:, None, :] + samples[None, :, None] * p.down
    levels = cv2.remap(layer.mask, probe.astype(np.float32), None, cv2.INTER_LINEAR)
    weights = levels * np.exp(-2.0 * np.square(samples / band))
    shift = softened((weights @ samples) / (weights.sum(axis=1) + 18), 2.5)
    path = mid + (shift * np.clip((1.0 - u) / 0.14, 0, 1))[:, None] * p.down
    path[-1] = head.nape
    # Once the stroke runs into the tuft connected to the nape, tuck it
    # behind that tuft. Crossing the horn from the front would split it.
    tip = np.flatnonzero(u > 0.72)[0]
    head_path = path[tip:]
    ax, ay, aw, ah = cv2.boundingRect(head_path.astype(np.float32))
    left = max(0, ax - band)
    top = max(0, ay - band)
    area = layer.mask[top : ay + ah + band, left : ax + aw + band]
    if area.size:
        local = np.rint(head_path - [left, top]).astype(int)
        h, w = area.shape
        xi, yi = local[:, 0].clip(0, w - 1), local[:, 1].clip(0, h - 1)
        _, regions = cv2.connectedComponents(np.uint8(area > 167))
        component = regions[yi[-1], xi[-1]]
        if component:
            hits = np.flatnonzero(regions[yi, xi] == component)
            path = path[: tip + hits[0] + 3]
    # Max blend only ink; a pale backing or an extra vector line would recreate the seam.
    x, y, w, h = cv2.boundingRect(path.astype(np.float32))
    left = max(0, x - 3)
    top = max(0, y - 3)
    roi = layer.mask[top : y + h + 3, left : x + w + 3]
    if not roi.size:
        return
    guide = np.zeros_like(roi)
    points = np.int32(np.rint((path - [left, top]) * 16))
    cv2.polylines(guide, [points], False, 242, 1, cv2.LINE_AA, 4)
    np.maximum(roi, guide, out=roi)


def neck(layer, p, rig, head, scaled):
    """Warp the two edges onto the back and throat and lock the crest to the mane."""
    collar = fit_neck(p, rig, head)
    t = np.linspace(0, 1, len(collar.back))
    if not rig.legs[3].up:
        hide_far_arm(layer, p, collar.base, collar.width, collar.throat)
    index = int(scaled)
    edge = underside("spine", index)
    bottom = np.interp(t, np.linspace(0, 1, len(edge)), edge)
    ridge = np.interp(
        t,
        np.linspace(0, 1, 7),
        [0.252, 0.218, 0.268, 0.369, 0.446, 0.483, 0.512]
        if scaled
        else [0.30, 0.262, 0.315, 0.40, 0.48, 0.52, 0.52],
    )
    # Stop scaling the upper strip at the nape. Only the throat continues
    # under the cheek. The previous fixed fade ended ahead of short manes.
    depth = np.maximum(collar.throat - collar.back, 0.12 * head.skull_depth)
    height = depth / np.maximum(0.14, bottom - ridge)
    y = collar.throat - bottom * height
    tile = texture("spine", index, collar.width, float(np.median(height)))
    u = np.linspace(0, 1, tile.shape[1])
    v = np.linspace(0, 1, tile.shape[0])[:, None]
    line = np.interp(u, t, bottom)
    dorsal = np.interp(u, t, ridge)
    scutes = np.clip(((v - dorsal) / (line - dorsal) - 0.43) / 0.16, 0, 1)
    # Keep a continuous dark base underneath separated spines. Fade only
    # the tips as they disappear between the tufts behind the ear.
    under = np.clip((collar.join + 0.037 - u) / 0.041, 0, 1)
    tips = np.clip((collar.join - u) / 0.146, 0, 1)
    feather = np.clip((dorsal - v) / 0.11, 0, 1)
    crest = under * (1.0 - feather + feather * tips)
    fade = (1.0 - scutes) * crest + scutes * np.clip((1.028 - u) / 0.115, 0, 1)
    fade *= np.clip(u / 0.054, 0, 1)
    fade *= np.clip((line + 0.045 - v) / 0.031, 0, 1)
    tile = np.uint8(tile * fade)
    layer.strip("spine", index, collar.base, p.axis, p.down, collar.width, y, y + height, 1.35, source=tile)
    return collar


def long_tail(layer, p, rig, scaled):
    """Use the rear crest for the tip and carry its line into the haunch."""
    end = p.hip + 7
    start = max(2, p.tail - 6)
    base, width, _, _ = unroll(p, start, end)
    t = np.linspace(0, 1, 85)
    x = start + (end - start) * t
    top = np.interp(x, np.arange(201), rig.back)
    depth = np.interp(x, np.arange(201), rig.belly) - top
    fraction = 0.162 + 0.444 * t**2 + 0.083 * np.sin(2.7 * np.pi * t)
    centre = softened(top + fraction * depth, 3.8)
    # Leave room for a fanned plume and reinforce the root without parallel outlines.
    size = np.clip(0.51 * depth, 0.14 * width, 0.251 * width)
    if scaled:
        curve = [0.54, 0.567, 0.65, 0.78, 0.79, 0.64, 0.58, 0.55, 0.44]
    else:
        curve = [0.44, 0.45, 0.53, 0.667, 0.63, 0.54, 0.56, 0.58, 0.38]
    upper = centre - np.interp(t, np.linspace(0, 1, len(curve)), curve) * size
    layer.strip("spine", 2 + int(scaled), base, p.axis, p.down, width, upper, upper + size, 2.04)


def on_flank(scene, p, pose, variation=0, rig=None):
    layer = Pigment(scene)
    ink = Graphite(scene, p, seed=p.brow + p.shoulder)
    ink.ridge(stop=p.shoulder)
    plated = pose in ("mantle", "climb")
    size = (p.lower[p.brow] - p.upper[p.brow]) / p.length
    if pose == "rest":
        index = 3 if p.axis[1] > 0.08 else 5
    elif plated:
        index = 2 if size > 0.12 else 4
    elif size > 0.172 and p.length < 0.71 * max(scene.gray.shape):
        index = 1
    else:
        index = 0 if size > 0.076 else 4
    if variation:
        index = (1, 0, 4, 5, 2, 3)[index]
    ink.draw.root.set("data-profile", str(index))
    if rig is None:
        rig = connect(scene, p, pose)
    for leg in rig.legs:
        if leg.far:
            limb(layer, p, leg, plated)
    # Compute the cheek first so the throat actually terminates there.
    head, draw_head = portrait(layer, p, pose, index)
    collar = neck(layer, p, rig, head, plated)
    # Report the exact region sampled by the rig for enlarged A/B inspection.
    positions = np.arange(p.shoulder - 5, p.snout + 1)
    column = p.origin + p.axis * (positions * p.length / 200)[:, None]
    upper = column + rig.back[positions, None] * p.down
    lower = column + rig.belly[positions, None] * p.down
    region = np.vstack((upper, lower, head.jaw, head.nape))
    h, w = scene.gray.shape
    pad = 0.043 * p.length
    left, top = np.maximum(0, np.floor(region.min(axis=0) - pad)).astype(int)
    right, bottom = np.minimum((w, h), np.ceil(region.max(axis=0) + pad)).astype(int)
    ink.draw.root.set("data-neck", f"{left} {top} {right} {bottom}")
    long_tail(layer, p, rig, plated)
    draw_head(collar)
    if collar is not None:
        trace_nape(layer, p, collar, head)
    a, b = p.hip, p.shoulder
    for leg in rig.legs:
        if not leg.far:
            limb(layer, p, leg, plated)
    folded(layer, p, pose, 2 * int(plated) + int(p.upper[a] < p.upper[b]))
    # Close the visible gap between the haunch and wing root along the
    # lower surface. Hide the far wrist if it would poke out of the chest.
    for leg in (rig.legs[0], rig.legs[2]):
        u = leg.unit * p.axis
        v = leg.unit * p.down
        ink.line(
            leg.root - 0.175 * u + 0.19 * v,
            leg.root - 0.32 * u - 0.056 * v,
            leg.root + 0.19 * u - 0.15 * v,
            leg.root + 0.23 * u + 0.207 * v,
            w=1.32,
            a=0.67,
        )
        ink.shadow(
            leg.root - 0.21 * u + 0.14 * v,
            leg.root - 0.32 * u + 0.34 * v,
            leg.root - 0.05 * u + 0.51 * v,
            0.18 * u,
            0.53,
        )
    # Subtle belly shading disappears into the real lower edge.
    thigh, arm = rig.legs[0].root, rig.legs[2].root
    mid = p(0.53 * a + 0.47 * b, 0.925)
    start = thigh + 0.39 * rig.legs[0].unit * p.down
    end = arm + 0.35 * rig.legs[2].unit * p.down
    ink.line(start, mid, end, w=1.67, a=0.74)
    ink.line(
        start + 0.005 * p.down * p.length, mid, end + 0.005 * p.down * p.length, w=1.13, a=0.58, light=True
    )
    ink.shadow(start, mid, end, -0.042 * p.length * p.down, 0.52)
    for t in np.linspace(0.18, 0.86, 12):
        edge = (1 - t) ** 2 * start + 2 * (1 - t) * t * mid + t * t * end
        ink.line(edge, edge - 0.024 * p.length * p.down - 0.011 * p.length * p.axis, w=0.84, a=0.61)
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
    i = theta.astype(int) % 360
    outer = p.outer[i]
    inner = p.inner[i]
    angle = (theta - p.turn) % 360
    if p.reflected:
        angle = (180 - angle) % 360
    u = (angle - 146) / 148.0
    leading = np.interp(u, [0, 0.15, 0.4, 0.7, 1], [0.80, 0.59, 0.22, 0.11, 0.08])
    scale = 0.68 * (outer - inner) + 0.35 * p.radius
    v = (0.975 * outer - radius) / scale + 0.76 * leading
    # Another sampled strip shares the same radius map. The tail follows the
    # lower arc until it tucks under the wing, even when the rim is tilted.
    s = (angle - 6) / 188.0
    shift = np.interp(s, [0, 0.15, 0.4, 0.6, 0.82, 1], [0.41, 0.46, 0.66, 0.54, 0.56, 0.45])
    breadth = (0.21 + 0.46 * s.clip(0, 1)) * p.radius
    centre = outer - (outer - inner) * (0.273 + 0.36 * s.clip(0, 1))
    depth = shift + (radius - centre) / breadth
    layer.lay(texture("spine", 2, 3 * p.radius, 0.4 * p.radius), x0, y0, s, depth, 1.94)
    layer.lay(texture("limbs", 0, 2 * p.radius, 0.61 * p.radius), x0, y0, u, v, 1.75, 0.87)


def on_coil(scene, p, waking):
    layer = Pigment(scene)
    ink = Graphite(scene, p, seed=round(p.radius))
    ink.draw.scale = ink.scale = float(np.clip(p.radius / 115, 0.48, 1.36))
    r = p.edge
    q = p.local
    line = ink.line
    for start, end, depth in [(22, 315, 0), (159, 269, 0.93), (36, 142, 0.84)]:
        ink.draw.trace([r(i, depth) for i in range(start, end, 3)], 1.26, 0.71)
    coil_wing(layer, p)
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
    head_args = ("heads", index, left, axis, down, width, height, 1.97)
    if waking:
        s, v, ew, eh = EYES[index]
        layer.iris = (left + s * width * axis + v * height * down, axis, down, width * ew, height * eh)
    line(r(283, 0.16), r(318, 0.07), r(358, 0.49), skull + 0.20 * p.radius * down, w=1.76)
    for a in range(308, 353, 7):
        line(r(a, 0.2), r(a + 7, 0.56), r(a + 6, 0.73), w=1.18)
    # Fold the back leg beneath the muzzle, bounded by the same interior arc.
    heel = r(131, 0.77)
    line(r(170, 0.42), q(-0.78, 0.23), heel, w=1.86)
    line(r(168, 0.75), q(-0.57, 0.22), heel, w=1.67)
    line(heel, q(-0.29, 0.47), r(78, 0.68), r(52, 0.67), w=1.92)
    ink.shadow(heel, q(-0.01, 0.57), r(68, 0.66), q(0.0, 0.13) - p.centre, 0.56)
    for i in range(7):
        a = 74 + i * 9
        line(r(a, 0.39), r(a + 2, 0.57), r(a + 6, 0.69), w=1.09, a=0.74)
    # Foreleg bends over the tail. Fit the wrist and claw pads to the inner edge.
    axis = q(-0.57, 0.65) - q(0.50, 0.63)
    axis /= max(1.0, np.linalg.norm(axis))
    down = np.array([axis[1], -axis[0]]) * (-1 if p.reflected else 1)
    shoulder = q(0.50, -0.057)
    contact = r(115, 1.03)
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
    layer.stamp(*head_args)
    ink.draw.root.set("data-profile", str(index))
    return layer.finish(ink)
