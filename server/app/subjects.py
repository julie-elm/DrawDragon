"""On-device foreground proposals and exclusion zones for faces."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pkgutil import get_data
from threading import Lock

import cv2
import numpy as np

# DNN setInput and forward mutate the network. The desktop server can have concurrent requests.
_inference = Lock()


@lru_cache(maxsize=2)
def _net(file):
    weights = get_data(__package__, "models/" + file)
    return cv2.dnn.readNetFromONNX(np.frombuffer(weights, np.uint8))


def _foreground(rgb):
    sample = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA).astype(np.float32)
    sample /= max(1.0, float(sample.max()))
    sample -= (0.485, 0.456, 0.406)
    sample /= (0.229, 0.224, 0.225)
    net = _net("salient.onnx")
    net.setInput(cv2.dnn.blobFromImage(sample))
    result = net.forward("1959")[0, 0]
    return cv2.resize(result, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def _anchors():
    with np.load(BytesIO(get_data(__package__, "models/anchors.npz"))) as data:
        return data["center"], data["size"]


def _faces(rgb):
    net = _net("face.onnx")
    net.setInput(cv2.dnn.blobFromImage(rgb, 1 / 128, (320, 240), (127, 127, 127)))
    offsets, scores = net.forward(["460", "scores"])
    selected = scores[0, :, 1] >= 0.96
    # Mobile OpenCV lacks ONNX Exp. Decode only confident predictions on the CPU.
    center, size = _anchors()
    delta = offsets[0, selected]
    middle = center[selected] + 0.1 * delta[:, :2] * size[selected]
    radius = 0.5 * size[selected] * np.exp(0.2 * delta[:, 2:])
    faces = np.zeros(rgb.shape[:2], np.uint8)
    height, width = faces.shape
    for box in np.hstack((middle - radius, middle + radius)):
        x1, y1, x2, y2 = box * [width, height, width, height]
        dx, dy = 0.14 * (x2 - x1), 0.16 * (y2 - y1)
        cv2.rectangle(faces, (int(x1 - dx), int(y1 - dy)), (int(x2 + dx), int(y2 + dy)), 255, -1)
    return faces


@dataclass
class Scene:
    gray: np.ndarray
    foreground: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        edges = cv2.Canny(cv2.GaussianBlur(self.gray, (0, 0), 1.25), 27, 68)
        self.near = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3) < max(3, max(self.gray.shape) / 130)


def analyze(rgb):
    with _inference:
        foreground = _foreground(rgb)
        faces = _faces(rgb)
    return Scene(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), foreground, faces)


@dataclass
class Subject:
    # Paired edges, sampled at equal intervals along the subject's principal axis.
    top: np.ndarray
    bottom: np.ndarray
    quality: float
    kind: str

    @property
    def length(self):
        direction = (self.bottom - self.top).mean(axis=0)
        across = direction / max(1, np.linalg.norm(direction))
        return float(np.dot(self.top[-1] - self.top[0], [across[1], -across[0]]))


def _profile(contour, quality, kind, size):
    """Measure cross sections without assuming a horizontal bounding box."""
    points = contour.reshape(-1, 2).astype(float)
    center = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(points.T))
    axis = vectors[:, -1]
    if axis[0] < 0:
        axis *= -1
    frame = np.array([axis, [-axis[1], axis[0]]])
    x, y = ((points - center) @ frame.T).T
    span = np.ptp(x)
    if span < (0.19 if kind == "rim" else 0.28) * size or np.ptp(y) < 0.07 * size:
        return None
    samples = np.linspace(x.min(), x.max(), 101)
    bins = np.rint(100 * (x - x.min()) / span).astype(int).clip(0, 100)
    low, high = np.full(101, np.inf), np.full(101, -np.inf)
    np.minimum.at(low, bins, y)
    np.maximum.at(high, bins, y)

    def smooth(values):
        valid = np.isfinite(values)
        filled = np.interp(samples, samples[valid], values[valid])
        edge = cv2.GaussianBlur(filled[:, None], (1, 0), 1.65).ravel()
        return np.column_stack((samples, edge)) @ frame + center

    upper, lower = smooth(low), smooth(high)
    # A branch, handle or table edge should not dictate the limb lengths of the whole subject.
    thick = np.linalg.norm(lower - upper, axis=1)
    viable = np.flatnonzero(thick > min(0.11 * span, 0.42 * thick.max()))
    if len(viable) < 45:
        return None
    left, right = int(viable[0]), int(viable[-1])
    if right - left < 97:
        steps = np.linspace(left, right, 101)

        def resample(arr):
            return np.column_stack([np.interp(steps, np.arange(101), values) for values in arr.T])

        upper, lower = resample(upper), resample(lower)
    return Subject(upper, lower, quality, kind)


def objects(scene):
    """Separate salient islands, then look for closed parts inside merged foregrounds."""
    gray = scene.gray
    size = max(gray.shape)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.6), 22, 64)
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, footprint)
    masks = []
    for threshold in (0.46, 0.84):
        fg = np.uint8(scene.foreground > threshold) * 255
        size_open = max(5, round(0.04 * size) | 1) if threshold > 0.7 else 5
        opening = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size_open, size_open))
        masks.append(("object", cv2.morphologyEx(fg, cv2.MORPH_OPEN, opening)))
    masks.append(("part", closed))
    # A bright or dark object may be missed by saliency in a crowd.
    _, contrast = cv2.threshold(cv2.GaussianBlur(gray, (0, 0), 3), 0, 255, cv2.THRESH_OTSU)
    masks.extend([("contrast", contrast), ("contrast", 255 - contrast)])
    near = scene.near
    choices = []
    for kind, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < gray.size * 0.019:
                break
            if area > gray.size * 0.73:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < 0.10 * size or max(w, h) < 0.26 * size:
                continue
            boundary = contour[:, 0, :]
            on_border = ((boundary < 3) | (boundary >= np.array(gray.shape[::-1]) - 3)).any(axis=1)
            if np.mean(on_border) > 0.21:
                continue
            solidity = area / max(1, cv2.contourArea(cv2.convexHull(contour)))
            if solidity < 0.37:
                continue
            local = np.zeros((h, w), np.uint8)
            cv2.drawContours(local, [contour], -1, 255, -1, offset=(-x, -y))
            region = local != 0
            interest = scene.foreground[y : y + h, x : x + w][region].mean()
            blocked = np.mean(scene.faces[y : y + h, x : x + w][region] > 0)
            if blocked > 0.16:
                continue
            alignment = near[boundary[:, 1], boundary[:, 0]].mean()
            score = (
                0.33 * interest
                + 0.20 * solidity
                + 0.19 * alignment
                + 0.30 * np.sqrt(area / gray.size)
                - 0.36 * on_border.mean()
                - blocked * 1.35
            )
            if kind == "object":
                score += 0.095
            if score < 0.41:
                continue
            choices.append((float(score), contour, kind, (x, y, w, h)))
    kept = []
    for score, contour, kind, rect in sorted(choices, key=lambda c: c[0], reverse=True):
        x, y, w, h = rect
        duplicate = False
        for a, b, sw, sh in kept:
            overlap = max(0, min(x + w, a + sw) - max(x, a)) * max(0, min(y + h, b + sh) - max(y, b))
            if overlap > 0.76 * max(w * h, sw * sh):
                duplicate = True
                break
        if duplicate:
            continue
        subject = _profile(contour, score, kind, size)
        if subject is not None:
            yield subject
            kept.append(rect)
        if len(kept) == 5:
            break


def tilted_rims(scene):
    """Recover complete elliptical rims even when part of an edge is obscured."""
    gray = scene.gray
    height, width = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.3), 34, 88)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    angles = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    candidates = []
    sharp = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 0.78), 34, 88)
    gy, gx = np.gradient(cv2.GaussianBlur(gray, (0, 0), 1.25).astype(np.float32))
    strength = np.hypot(gy, gx)
    extra = cv2.findContours(sharp, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    for cnt in (*extra, *cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]):
        if len(cnt) < min(gray.shape) * 0.35:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(cnt)
        if not (a > 0.18 * min(gray.shape) and 0.43 * b < a <= b and a * b < 0.72 * gray.size):
            continue
        u, v = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        rotation = np.array([[u, v], [-v, u]])
        radii = np.array([a, b]) * 0.5
        norm = (cnt[:, 0, :] - [x, y]) @ rotation.T / radii
        if np.mean(abs(np.linalg.norm(norm, axis=1) - 1)) > 0.05:
            continue
        points = (rays * radii) @ rotation + [x, y]
        px, py = points.round().astype(int).T
        if min(px) < 1 or min(py) < 1 or max(px) >= width or max(py) >= height:
            continue
        support = np.mean(distance[py, px] < 2.45)
        if support < 0.57:
            continue
        normal = (rays / radii) @ rotation
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        # Coincidental edge pixels do not form a rim unless they share its normal.
        ix, iy = (
            np.rint(points[:, None, :] + normal[:, None, :] * np.arange(-3, 4)[None, :, None]).astype(int).T
        )
        ix, iy = ix.clip(0, width - 1), iy.clip(0, height - 1)
        slope = np.abs(gx[iy, ix] * normal[:, 0] + gy[iy, ix] * normal[:, 1])
        consistent = ((slope > 0.78 * strength[iy, ix]) & (slope > 6)).any(axis=0).mean()
        if consistent < 0.64:
            continue
        support = (support + consistent) / 2
        center = np.array([x, y])
        sense = scene.foreground[int(y), int(x)]
        quality = 0.64 * support + 0.22 * sense + 0.32 * np.sqrt(a * b / gray.size)
        if quality < 0.52:
            continue
        profile = _profile(np.rint(points).astype(int), quality, "rim", max(gray.shape))
        if profile is not None:
            candidates.append((profile, center, radii, rotation))
    kept = []
    for item in sorted(candidates, key=lambda row: row[0].quality, reverse=True):
        profile, center, radii, rotation = item
        if any(np.linalg.norm(center - c) < 0.7 * radii[0] for c in kept):
            continue
        kept.append(center)
        r = np.sqrt(np.prod(radii))
        theta = np.arange(360) * np.pi / 180
        v = np.column_stack((np.cos(theta), np.sin(theta)))
        shape = 1 / np.linalg.norm((v @ rotation.T) / radii, axis=1)
        yield (
            profile,
            (
                (profile.quality, *center, r),
                np.clip(0.76 * shape / r, 0.52, 1.08),
                int(np.argmax(shape[:180])),
            ),
        )
        if len(kept) == 3:
            break
