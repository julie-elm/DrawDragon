"""On-device contour search. Pick one physical support before drawing any detail."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import rosette
from .anatomy import Skeleton, connect
from .articulation import NoSilhouette
from .flank import Flank, profile, same_surface
from .graphite import on_coil, on_flank
from .poses import _sources
from .silhouette import seam
from .spiral import Coil, fit_coil
from .subjects import Scene, Subject, analyze


@dataclass
class Candidate:
    form: Flank | Coil
    pose: str
    score: float
    support: int
    alternate: bool = False
    rig: Skeleton | None = None

    def render(self, scene):
        p = self.form
        if isinstance(p, Coil):
            drawing = on_coil(scene, p, self.pose == "awake")
        else:
            drawing = on_flank(scene, p, self.pose, self.alternate, self.rig)
        if drawing is None:
            return None
        family = "membrane" if self.pose in ("mantle", "climb") else "feather"
        for key, value in (
            ("subject", p.kind),
            ("family", family),
            ("pose", self.pose),
            ("score", round(self.score, 3)),
        ):
            drawing.root.set("data-" + key, str(value))
        return drawing


def behavior(p):
    if p.axis[1] < -0.69:
        return "climb"
    # Where the neck follows the ground, tuck the wrists and rest the head.
    rise = (p.upper[p.brow] - p.upper[p.snout]) / p.length
    bend = p.upper[p.hip : p.shoulder]
    relief = np.ptp(bend) / p.length
    if rise < -0.056 and relief < 0.042:
        return "rest"
    if relief < 0.027 or (p.kind == "part" and rise > -0.025):
        return "mantle"
    return "folded"


def continuous_parts(subject, size):
    """Refit along a continuous part of a larger object, stopping at sharp bends."""
    if subject.length < 0.47 * size:
        return
    top, bottom = subject.top, subject.bottom
    velocity = np.linalg.norm(np.diff(top, axis=0), axis=1)
    abrupt = velocity > 0.018 * subject.length
    blocked = np.flatnonzero(np.convolve(abrupt.astype(int), np.ones(4), mode="same") >= 2)
    if not len(blocked):
        return
    groups = np.split(np.arange(101), blocked + 1)
    for indices in sorted(groups, key=len, reverse=True)[:2]:
        if not 42 <= len(indices) <= 94 or len(indices) * subject.length < 35 * size:
            continue
        coords = np.linspace(indices[0], indices[-1], 101)

        def take(bound, coords=coords):
            return np.column_stack([np.interp(coords, np.arange(101), v) for v in bound.T])

        yield Subject(take(top), take(bottom), subject.quality - 0.045, subject.kind)


def open_contours(scene, lab):
    """Find a continuous section of an interrupted ridge, riverbank or long edge."""
    h, w = scene.gray.shape
    scale = min(1.0, 300 / max(w, h))
    image = cv2.resize(lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    image = cv2.GaussianBlur(image, (0, 0), 1.25)
    height, width = image.shape[:2]
    dy, dx = np.gradient(image, axis=(0, 1))
    # Use colour changes in addition to brightness. Parallel edges that are
    # interrupted by a person must not join across them.
    vertical = np.linalg.norm(dy, axis=2)
    strength = np.hypot(vertical, np.linalg.norm(dx, axis=2))
    evidence = vertical / (strength + 1) * np.log1p(strength / 2)
    first, quality = seam(evidence)
    if quality < 0.31:
        return
    row = np.arange(height)[:, None]
    target = min(0.119 * width, 0.2 * height)
    candidates = []
    for direction in (1, -1):
        gap = (row - first) * direction
        penalty = 0.49 * abs(gap / target - 1) + 12 * (gap < 0.27 * target)
        second, cost = seam(evidence - penalty)
        if cost < 0.19:
            continue
        top = np.minimum(first, second)
        bottom = np.maximum(first, second)
        x = np.arange(width)
        dy1 = dy[top, x, 0]
        dy2 = dy[bottom, x, 0]
        # Score subintervals before fitting; exclude areas containing a face or a discontinuity.
        avg = (image[top, x] + image[bottom, x]) * 0.5
        inside = image[((top + bottom) // 2), x]
        occluded = cv2.resize(scene.faces, (width, height), interpolation=cv2.INTER_NEAREST)
        region = (row >= top - 3) & (row <= bottom + 3)
        blocked = (region & (occluded > 0)).any(axis=0)
        foreground = cv2.resize(scene.foreground, (width, height), interpolation=cv2.INTER_AREA)
        depth_signal = (foreground * region).sum(axis=0) / region.sum(axis=0)
        for frac in (0.96, 0.735, 0.51):
            span = int(frac * width)
            if span < 0.37 * max(width, height):
                continue
            for lo in np.linspace(0, width - span, round(10 * (1 - frac)) + 2, dtype=int):
                cut = slice(lo, lo + span)
                if blocked[cut].any() or top[cut].min() < 4 or bottom[cut].max() >= height - 3:
                    continue
                # Reject a foreground figure that separates two pieces of the same background.
                local = depth_signal[cut]
                if local.max() - np.median(local) > 0.40:
                    continue
                depth = (bottom - top)[cut]
                if not 0.074 < np.median(depth) / span < 0.255:
                    continue
                palette = inside[cut].std(axis=0)
                if palette[0] > 40 or np.max(palette[1:]) > 21:
                    continue
                strong = min(
                    np.mean(evidence[top[cut], x[cut]] > 0.40),
                    np.mean(evidence[bottom[cut], x[cut]] > 0.30),
                )

                def polarity(line, cut=cut):
                    section = line[cut]
                    return abs(section.sum()) / (abs(section).sum() + 1.0)

                alignment = (polarity(dy1) + polarity(dy2)) / 2
                if strong < 0.44 or alignment < 0.34:
                    continue
                separation = np.mean(abs(inside[cut, 0] - avg[cut, 0]))
                rank = (
                    0.34
                    + 0.29 * strong
                    + 0.26 * alignment
                    + 0.14 * frac
                    - 0.002 * palette[0]
                    + min(separation * 0.002, 0.07)
                )
                if rank < 0.77:
                    continue
                coords = np.linspace(lo, lo + span - 1, 101)

                def project(rows, coords=coords, x=x):
                    line = cv2.GaussianBlur(rows.astype(float)[:, None], (1, 0), 1.65).ravel()
                    return np.column_stack((coords, np.interp(coords, x, line))) / scale

                candidates.append(Subject(project(top), project(bottom), float(rank), "bank"))
    yield from sorted(candidates, key=lambda s: s.quality, reverse=True)[:6]


def rank_pose(scene, candidate):
    """Reward an uninterrupted body with stable contacts and readable facial features."""
    p = candidate.form
    if isinstance(p, Coil):
        ratio = np.percentile(p.outer, 90) / np.percentile(p.outer, 10)
        penalty = 0.28 * max(0, ratio - 1.42)
        candidate.score += 0.09 - penalty
        return
    rig = connect(scene, p, candidate.pose)
    candidate.rig = rig
    # Compare local detail in the head and wing with contrast across their real edges.
    col = np.linspace(p.hip, p.snout, 74)
    heights = np.interp(col, np.arange(len(rig.back)), rig.back)
    depths = np.interp(col, np.arange(len(rig.belly)), rig.belly) - heights
    offsets = np.linspace(-0.15, 1.15, 17)[:, None]
    at = (
        p.origin
        + p.axis * (col * p.length / 200)[:, None]
        + p.down * (heights + depths * offsets)[:, :, None]
    )
    levels = cv2.remap(
        scene.gray, at.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(float)
    drops = np.stack((abs(levels[0] - levels[4]), abs(levels[-1] - levels[-5])))
    contrast = np.minimum(drops, 62).mean() / 62
    texture = abs(np.diff(levels[4:-4], axis=0))
    clutter = np.minimum(1, texture[:, -20:].mean() / 43)
    balance = abs((p.shoulder - p.tail) / (p.snout - p.tail) - 0.51)
    balance += 0.09 * max(0.0, 29 - (p.brow - p.shoulder))
    candidate.score += rig.score + 0.12 * contrast - 0.23 * clutter - 0.24 * balance


def _banks(scene, lab, offset=(0, 0), support=0):
    results = []
    for i, subject in enumerate(open_contours(scene, lab)):
        for flip in (False, True):
            form = profile(scene, subject, flip, extended=True)
            if form is None or not same_surface(form, lab):
                continue
            # Only the origin is in image coordinates. The spine and joints
            # are measured relative to it and must not be scaled or clipped.
            if offset != (0, 0):
                form = replace(form, origin=form.origin + offset)
            results.append(Candidate(form, behavior(form), form.score, support + i))
        if len(results) >= 5:
            break
    return results


def _local_banks(scene, lab):
    """Try interrupted edges on overlapping windows, without repeating either neural network."""
    h, w = scene.gray.shape
    height, width = int(h * 0.8), int(w * 0.8)
    if min(height, width) < 80:
        return []
    results = []
    support = 0
    for y in (h - height, 0):
        for x in (0, w - width):
            area = np.s_[y : y + height, x : x + width]
            if scene.gray[area].std() < 5:
                continue
            part = Scene(scene.gray[area], scene.foreground[area], scene.faces[area])
            matches = _banks(part, lab[area], (x, y), support)
            if matches:
                support = matches[-1].support + 1
                results.extend(matches)
    return results


def options(scene, rgb):
    if min(scene.gray.shape) < 80 or scene.gray.std() < 5:
        return []
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    results = []
    coils = []
    for i, (subject, aux) in enumerate(_sources(scene, distinguish_enclosures=True)):
        if subject.kind in ("ring", "rim", "enclosure"):
            form = fit_coil(scene, subject, aux)
            if form is None or any(
                np.linalg.norm(other.centre - form.centre) < 0.65 * max(other.radius, form.radius)
                for other in coils
            ):
                continue
            coils.append(form)
            results.append(Candidate(form, "sleep", form.score, i))
            continue
        for piece in (subject, *continuous_parts(subject, max(scene.gray.shape))):
            start = len(results)
            for flip in (False, True):
                form = profile(scene, piece, flip, extended=True)
                if form is None or not same_surface(form, lab):
                    continue
                results.append(Candidate(form, behavior(form), form.score, i))
            if len(results) > start:
                break

    if not results:
        results = _banks(scene, lab) or _local_banks(scene, lab)
    for candidate in results:
        rank_pose(scene, candidate)
    results.sort(key=lambda c: c.score, reverse=True)
    # First try another object, then the opposite direction on the same one.
    seen = set()
    ordered = []
    later = []
    for c in results:
        if c.form.kind == "bank":
            # Overlapping windows often recover the same nose and shoulder.
            # Keep the strongest instance so another tap changes the composition.
            p = c.form
            if any(
                np.linalg.norm(p(p.snout) - other.form(other.form.snout)) < p.length * 0.11
                and np.linalg.norm(p(p.shoulder) - other.form(other.form.shoulder)) < p.length * 0.16
                for other in ordered + later
            ):
                continue
        if c.support in seen:
            later.append(c)
        else:
            ordered.append(c)
            seen.add(c.support)
    ordered.extend(later)
    if ordered:
        best = ordered[0]
        if isinstance(best.form, Coil):
            p = replace(best.form, reflected=not best.form.reflected, turn=-best.form.turn)
            ordered.append(Candidate(p, "awake", best.score, best.support))
        else:
            new = "mantle" if best.pose == "folded" else "folded"
            ordered.append(replace(best, pose=new, rig=None))
            ordered.append(replace(best, alternate=True))
    return ordered


def discover(scene, rgb, variant=0):
    # Keep alternate searches on the same crown while there are valid poses.
    # The full image (including its face mask) is used for every placement.
    perches = rosette.perches(scene, rgb)
    if perches:
        drawn = []
        for perch in perches:
            drawing = rosette.render(scene, perch)
            if drawing is not None:
                drawing.root.set("data-candidates", str(len(perches)))
                if len(drawn) == variant:
                    return drawing
                drawn.append(drawing)
        if drawn:
            return drawn[variant % len(drawn)]
    proposals = options(scene, rgb)
    fits = []
    for proposal in proposals:
        drawing = proposal.render(scene)
        if drawing is None:
            continue
        drawing.root.set("data-candidates", str(len(proposals)))
        if len(fits) == variant:
            return drawing
        fits.append(drawing)
    if not fits:
        raise NoSilhouette("No continuous contour")
    return fits[variant % len(fits)]


def locate_rgb(rgb, variant=0):
    return discover(analyze(rgb), rgb, variant)
