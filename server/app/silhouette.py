"""Locate large coherent photo boundaries for a single articulated pose."""

from dataclasses import dataclass

import cv2
import numpy as np


def circles(gray):
    """Large circular enclosures with a predominantly radial gradient."""
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.65)
    # Limit Hough voting on dense textures. Validate every proposal at the source resolution.
    scale = min(1.0, 336 / max(gray.shape))
    coarse = cv2.resize(smooth, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    coarse = cv2.GaussianBlur(coarse, (5, 5), 1.25)
    if np.count_nonzero(cv2.Canny(coarse, 47, 95)) > 0.13 * coarse.size:
        coarse = cv2.GaussianBlur(coarse, (0, 0), 1.75)
    size = min(coarse.shape)
    rings = cv2.HoughCircles(
        coarse,
        cv2.HOUGH_GRADIENT,
        1.25,
        size * 0.20,
        param1=95,
        param2=35,
        minRadius=int(size * 0.12),
        maxRadius=int(size * 0.47),
    )
    if rings is None:
        return []
    dy, dx = np.gradient(smooth.astype(float))
    angle = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    u, v = np.cos(angle), np.sin(angle)
    results = []
    for x, y, radius in rings[0] / scale:
        if not (radius < x < gray.shape[1] - radius and radius < y < gray.shape[0] - radius):
            continue
        # A true rim has a consistent radius; unrelated edges in grass don't.
        for span in (round(4 / scale), 3):
            offsets = np.arange(-span, span + 1)[:, None]
            ix = np.clip(np.rint(x + u * (radius + offsets)).astype(int), 0, gray.shape[1] - 1)
            iy = np.clip(np.rint(y + v * (radius + offsets)).astype(int), 0, gray.shape[0] - 1)
            radial = abs(dx[iy, ix] * u + dy[iy, ix] * v)
            tangent = abs(dy[iy, ix] * u - dx[iy, ix] * v)
            response = radial - tangent
            valid = np.max(response, axis=0) > 5
            support = np.mean(valid)
            if support < 0.65 or span == 3:
                break
            shift = offsets[response.argmax(axis=0), 0]
            basis = np.column_stack((u, v, np.ones_like(u)))
            adjust = np.linalg.lstsq(basis[valid], shift[valid], rcond=None)[0]
            x, y, radius = np.array([x, y, radius]) + adjust
        if support > 0.75 and radius < min(x, y, gray.shape[1] - x, gray.shape[0] - y):
            results.append((round(float(support), 3), float(x), float(y), float(radius)))
    return sorted(results, reverse=True)


def seam(evidence):
    """Highest-scoring smooth row over the full image width."""
    width, height = evidence.shape[1], evidence.shape[0]
    prev = evidence[:, 0]
    jumps = np.arange(-3, 4)
    indices = np.arange(height)[:, None] + jumps
    gather = indices.clip(0, height - 1)
    penalty = 0.12 * jumps**2 + (indices != gather) * 1e4
    offsets = np.zeros((width, height), dtype=np.int16)
    for i in range(1, width):
        options = prev[gather] - penalty
        offsets[i] = jumps[options.argmax(axis=1)]
        prev = options.max(axis=1) + evidence[:, i]
    rows = np.zeros(width, dtype=int)
    rows[-1] = prev.argmax()
    for i in range(width - 1, 0, -1):
        rows[i - 1] = rows[i] + offsets[i, rows[i]]
    return rows, float(prev.max() / width)


def band(gray):
    height, width = gray.shape
    scale = 440 / max(height, width)
    work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = work.shape
    low = cv2.GaussianBlur(work.astype(np.float32), (0, 0), 1.5)
    dy, dx = np.gradient(low)
    strength = np.hypot(dx, dy)
    score = np.abs(dy) / (strength + 1) * np.log1p(strength / 2.5)
    row = np.arange(h)[:, None]
    score -= 0.25 * ((row - h / 2) / h) ** 2
    first, quality = seam(score)
    proposals = []
    for direction in (-1, 1):
        gap = (row - first) * direction
        target = min(w * 0.12, h * 0.22)
        penalty = 0.42 * abs(gap / target - 1)
        other, value = seam(score - penalty - 10 * (gap < target * 0.23))
        proposals.append((value, other))
    value, second = max(proposals, key=lambda pair: pair[0])

    def restore(rows):
        curve = cv2.GaussianBlur(rows.astype(float)[:, None], (1, 0), 2.3).ravel()
        return np.interp(np.arange(width) * scale, np.arange(w), curve) / scale

    return restore(np.minimum(first, second)), restore(np.maximum(first, second)), quality, value


@dataclass
class Pose:
    top: np.ndarray
    bottom: np.ndarray
    hip: int
    shoulder: int
    brow: int
    nose: int
    flipped: bool


def select_pose(top, bottom):
    """Fit the same ordered joints in both directions. Keep the muzzle at a taper."""
    width = len(top)
    unit = width / 100
    best = None
    best_score = -np.inf
    for flipped in (False, True):
        upper, lower = (top[::-1], bottom[::-1]) if flipped else (top, bottom)
        depth = lower - upper
        for nose in range(int(width * 0.78), int(width * 0.94), max(1, round(unit / 2))):
            if depth[nose] < 2 * unit:
                continue
            b = np.arange(nose - int(23 * unit), nose - int(12 * unit))
            brow = b[np.argmax(depth[b] - upper[b] - 0.35 * abs(nose - b - 18 * unit))]
            s = np.arange(brow - int(26 * unit), brow - int(13 * unit))
            shoulder = s[np.argmax(depth[s] * 0.4 - upper[s] - 0.45 * abs(brow - s - 18 * unit))]
            hips = np.arange(
                max(round(19 * unit), shoulder - round(26 * unit)), shoulder - round(12 * unit)
            )
            if not len(hips):
                continue
            hip = hips[np.argmax(depth[hips] * 0.6 - upper[hips] - 0.6 * abs(shoulder - hips - 18 * unit))]
            skull = depth[brow:nose]
            score = (
                depth[brow]
                - depth[nose]
                + 0.45 * (upper[nose] - upper[brow])
                + 0.3 * depth[shoulder]
                + 0.35 * depth[hip]
                - 0.6 * abs(depth[nose] - 4 * unit)
                - abs(depth[brow] - (nose - brow) * 0.67)
                - max(0, 0.45 * depth[shoulder] - min(depth[hip:brow]))
                - np.abs(np.diff(skull)).sum() * 0.28
            )
            if score > best_score:
                best = Pose(upper, lower, int(hip), int(shoulder), int(brow), nose, flipped)
                best_score = score
    return best


def ring_contour(gray, circle):
    """Follow the internal boundary in polar coordinates and find a radial crease for the face."""
    _, x, y, radius = circle
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    radii = np.linspace(0.08, 0.9, 85)[:, None]
    u, v = np.cos(angles), np.sin(angles)
    polar = cv2.remap(
        gray,
        (x + u * radii * radius).astype(np.float32),
        (y + v * radii * radius).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    smooth = cv2.GaussianBlur(polar.astype(np.float32), (0, 0), 2)
    dr, da = np.gradient(smooth)
    reward = np.log1p(abs(dr)) - 2.4 * np.abs(radii - 0.635)
    # Repeat the seam across the wraparound and use only the middle turn.
    rows, quality = seam(np.tile(reward, 3))
    smooth_rows = cv2.GaussianBlur(rows.astype(float)[:, None], (1, 0), 8).ravel()
    shape = (0.08 + 0.82 * smooth_rows[360:720] / 84).clip(0.38, 0.82)
    radial = np.mean(np.abs(da[8:52]), axis=0)
    # Prefer a downward oriented muzzle along an existing interior streak.
    score = cv2.GaussianBlur(radial[:, None], (1, 0), 5).ravel()
    nose = int(np.argmax(score * np.clip(v, 0.1, 1)))
    return quality, shape, nose


def coherence(gray, pose):
    """Check that the two boundaries consistently enclose one surface."""
    view = gray[:, ::-1] if pose.flipped else gray
    height, width = gray.shape
    xs = np.arange(round(0.09 * width), pose.nose)
    top, bottom = pose.top[xs], pose.bottom[xs]
    if min(top) < 0.045 * width or max(bottom) > height - 0.035 * width:
        return 0

    def sample(rows):
        return view[rows.astype(int).clip(0, height - 1), xs].astype(float)

    inside = np.stack([sample(top * (1 - i) + bottom * i) for i in np.linspace(0.08, 0.92, 12)])
    if inside.mean(axis=0).std() > 38:
        return 0
    polarities = []
    for side in (top, bottom):
        contrast = sample(side + 0.009 * width) - sample(side - 0.009 * width)
        polarities.append(abs(contrast.sum()) / (abs(contrast).sum() + 1))
    return min(polarities)


def enclosure(gray):
    """A closed, convex island can survive even when no long band is coherent."""
    area = gray.size
    strength = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.6), 18, 55)
    kernel = max(3, round(max(gray.shape) / 145)) | 1
    joined = cv2.morphologyEx(strength, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    regions, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in sorted(regions, key=cv2.contourArea, reverse=True):
        size = cv2.contourArea(contour)
        if size < area * 0.014:
            break
        if size > area * 0.4 or size < 0.78 * cv2.contourArea(cv2.convexHull(contour)):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 0.14 * min(gray.shape) or max(w, h) < 0.2 * max(gray.shape):
            continue
        if x <= 1 or y <= 1 or x + w >= gray.shape[1] - 1 or y + h >= gray.shape[0] - 1:
            continue
        center = np.array([x + w * 0.5, y + h * 0.5])
        if cv2.pointPolygonTest(contour, (float(center[0]), float(center[1])), False) <= 0:
            continue
        # Intersect rays with the actual hull, including slanted edges.
        hull = cv2.convexHull(contour).reshape(-1, 2) - center
        axis = np.arange(360) * np.pi / 180
        normals = np.column_stack((np.cos(axis), np.sin(axis)))
        segment = np.roll(hull, -1, axis=0) - hull
        inward = np.column_stack((-segment[:, 1], segment[:, 0]))
        offset = (hull * inward).sum(axis=1)
        projection = inward @ normals.T
        hits = np.divide(
            offset[:, None], projection, out=np.full_like(projection, np.inf), where=abs(projection) > 1e-8
        )
        hits[hits <= 0] = np.inf
        radius = hits.min(axis=0)
        if np.isfinite(radius).all():
            return center, radius, min(w, h)
    return None
