"""Fit and rank articulated poses in image space before committing pencil strokes."""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from .proportions import ARMORED, FEATHER, HATCHLING, MEMBRANE, SERPENT, Family
from .silhouette import band, circles, coherence, enclosure, ring_contour, select_pose
from .subjects import Subject, objects, tilted_rims


@dataclass
class Skeleton:
    subject: Subject
    family: Family
    action: str
    spine: np.ndarray
    legs: list
    wing: np.ndarray
    score: float
    axis: np.ndarray
    down: np.ndarray
    depth: float
    flipped: bool
    auxiliary: object = None

    @property
    def length(self):
        return self.subject.length


def _joint(root, end, pole, reach):
    """Two-bone IK with a preferred bend side and a limited joint angle."""
    bone = end - root
    distance = np.linalg.norm(bone)
    if distance < 1:
        return None
    normal = np.array([-bone[1], bone[0]]) / distance
    if np.dot(pole, normal) < 0:
        normal *= -1
    half = np.clip(reach * 0.5, distance * 0.545, distance * 0.87)
    return (root + end) * 0.5 + normal * np.sqrt(half**2 - distance**2 * 0.25)


def _cross(a, b, c):
    direction, other = b - a, c - a
    return direction[0] * other[1] - direction[1] * other[0]


def _intersects(a, b, c, d):
    return _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0


def _score(scene, pose):
    spine = pose.spine
    points = np.vstack([spine, pose.wing, *pose.legs])
    h, w = scene.gray.shape
    x, y = np.rint(points).astype(int).T
    if x.min() < 2 or y.min() < 2 or x.max() >= w - 2 or y.max() >= h - 2:
        return -1
    if np.any(scene.faces[y, x]):
        return -1
    # Reject crossed leg pairs and any limb cutting through the face.
    for i, leg in enumerate(pose.legs if pose.action != "peek" else []):
        for other in pose.legs[:i]:
            if any(
                _intersects(a, b, c, d)
                for a, b in itertools.pairwise(leg)
                for c, d in itertools.pairwise(other)
            ):
                return -1
        if _intersects(leg[1], leg[2], spine[-2], spine[-1]):
            return -1
    vectors = np.diff(spine, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if min(lengths) < 0.032 * pose.length:
        return -1
    directions = vectors / lengths[:, None]
    turns = np.sum(directions[1:] * directions[:-1], axis=1)
    if min(turns) < -0.36:
        return -1
    head = lengths[-1] / lengths.sum()
    # Minimize unsupported jumps in silhouette height and overly long limbs.
    spread = np.ptp(spine @ pose.down)
    if spread > 0.53 * pose.length:
        return -1
    confidence = pose.subject.quality - 0.58 * spread / pose.length
    # Prefer subjects on which the muzzle will still be legible when zoomed out.
    confidence -= 1.45 * max(0, 0.38 - pose.length / max(w, h))
    if pose.action == "glide" and abs(pose.axis[1]) > 0.64:
        confidence -= 0.23
    confidence -= 0.23 * max(0, 0.47 - pose.length / max(w, h))
    if pose.subject.kind in ("part", "contrast") and pose.subject.quality < 0.51:
        confidence -= 0.11
    # Short, steep jumps across the same flank indicate two merged objects.
    profile = pose.subject.top @ pose.down
    confidence -= min(0.23, np.abs(np.diff(profile, 2)).sum() / pose.length * 0.18)
    if pose.action == "climb" and abs(pose.axis[1]) < 0.48:
        return -1
    if pose.action == "peek" and abs(pose.axis[1]) > 0.64:
        return -1
    if pose.action != "peek" and lengths[-1] / pose.length > 0.22:
        return -1
    contrast = np.std(scene.gray[y, x])
    area = np.ptp(x) * np.ptp(y) / (w * h)
    anchors = np.vstack((pose.subject.top[::3], spine, points[-12::3])).round().astype(int)
    support = np.mean(scene.near[anchors[:, 1].clip(0, h - 1), anchors[:, 0].clip(0, w - 1)])
    thickness = pose.depth / pose.length
    expected = 0.21 * pose.family.build
    room = min(1.0, np.sqrt(area / 0.16))
    gesture = np.linalg.norm(pose.wing[1] - pose.wing[0]) / pose.length
    return float(
        confidence
        + 0.19 * support
        + 0.14 * room
        + 0.08 * np.mean(turns)
        + 0.055 * min(1, contrast / 50)
        + 0.07 * gesture
        - 0.56 * abs(thickness - expected)
        - 0.6 * abs(head - pose.family.head)
        - 0.14 * max(0, 0.35 - pose.length / max(w, h))
    )


def _fit(subject, family, action, flip, phase):
    top, bottom = subject.top, subject.bottom
    if flip:
        top, bottom = top[::-1], bottom[::-1]
    across = (bottom - top).mean(axis=0)
    down = across / max(np.linalg.norm(across), 1)
    axis = np.array([down[1], -down[0]]) * (-1 if flip else 1)
    length = subject.length
    widths = np.linalg.norm(bottom - top, axis=1)
    depth = min(np.median(widths[15:80]), length * 0.32)
    if depth < 0.067 * length:
        return None

    def at(k, fraction):
        i = int(np.clip(round(k), 0, 100))
        # Avoid stretching a joint to the opposite side of a broad object.
        section = bottom[i] - top[i]
        return top[i] + fraction * section * min(1.0, 0.35 * length / max(widths[i], 1))

    # Pick a stable patch of the edge. Short contour fragments and protrusions
    # are poor locations for the eyes, feet or wing roots.
    heights = top @ down
    slope = np.gradient(heights)

    def anchor(start, end, preferred, taper=False):
        section = np.arange(start, end)
        evidence = (-0.5 if taper else 0.35) * np.minimum(widths[section], 0.26 * length)
        evidence -= 0.014 * length * np.abs(section - preferred) + 2.8 * np.abs(slope[section])
        return int(section[evidence.argmax()])

    # The widest portions of the subject support the shoulder and hip.
    hip = anchor(25, 46, 26 + family.tail * 19 + phase * 3)
    shoulder = anchor(52, 68, 64 - 24 * family.neck + phase * 2)
    tail = anchor(3, 14, 7, taper=True)
    snout = anchor(84, 98, 93, taper=True)
    skull = snout - int(np.clip(round(110 * family.head), 13, 18))
    shoulder = min(shoulder, skull - 13)
    chin = 0.45 if action == "reach" else 0.23
    head = at(skull, 0.18)
    nose = at(snout, chin)
    if action == "peek":
        head = at(shoulder + 5, 0) - down * max(depth * 0.48, length * 0.107)
        nose = head + axis * length * 0.185 + down * 0.050 * depth
    elif action == "perch":
        head = at(skull, 0) - down * 0.20 * depth
        nose = head + axis * length * 0.13 - down * depth * 0.065
    elif action == "glide":
        nose = at(snout, 0.33)
    elif action == "climb":
        nose = at(snout, 0.12) - down * 0.15 * depth
    shoulder_pt = at(shoulder, 0.19)
    if action == "peek":
        shoulder_pt = at(shoulder, 0) - down * length * 0.026
    spine = np.stack(
        [
            at(tail, 0.44),
            at((hip + tail) * 0.5, 0.22),
            at(hip, 0.25),
            at((hip + shoulder) * 0.5, 0.19),
            shoulder_pt,
            head,
            nose,
        ]
    )
    # A snout never projects through the jaw or points straight into the torso.
    if abs(np.dot(nose - head, down)) > length * 0.11:
        nose = (
            head + axis * length * family.head + np.sign(np.dot(nose - head, down)) * 0.073 * length * down
        )
    spine[-1] = nose
    legs = []
    for origin, i, hind in [(spine[2], hip, True), (shoulder_pt, shoulder, False)]:
        for far in [True, False]:
            side = 1 if far else -1
            base = origin + axis * side * 0.043 * length + down * (0.23 * depth if far else 0)
            end = at(i + side * 6 + (1 if hind else 3), 0.82 if far else 0.96)
            if action == "glide":
                end = base - axis * 0.116 * length + down * depth * (0.22 if far else 0.38)
            elif action == "climb":
                end = at(i + side * 8 + 5, 0.85 if far else 0.025)
            elif action == "peek":
                end = at(i + side * 8 + 5, 0.02)
            if action == "reach" and not hind and not far:
                end = at(i + 12, 0.92)
            if np.linalg.norm(base - end) > 0.225 * length:
                end = base + (end - base) * (0.225 * length / np.linalg.norm(base - end))
            pole = -axis if not hind else axis
            elbow = _joint(
                base, end, pole, min(0.26 * length, depth * (1.17 if hind else 1.05) * family.build)
            )
            if elbow is None:
                return None
            legs.append(np.stack([base, elbow, end]))
    spread = action in ("glide", "perch")
    lift = (0.265 if spread else 0.113) * length
    if family is SERPENT:
        lift *= 0.44
    wing = np.stack(
        [
            shoulder_pt,
            shoulder_pt - axis * length * 0.13 - down * lift,
            shoulder_pt - axis * length * 0.50 - down * lift * (0.44 if spread else 0.42),
        ]
    )
    return Skeleton(subject, family, action, spine, legs, wing, 0.0, axis, down, depth, flip)


def _sources(scene, distinguish_enclosures=False):
    gray = scene.gray
    choices = [(s, None) for s in objects(scene)]
    choices.extend(tilted_rims(scene))
    for circle in circles(gray)[:4]:
        quality, radial, angle = ring_contour(gray, circle)
        if quality < 1.1 or np.percentile(radial, 90) > 1.68 * np.percentile(radial, 10):
            continue
        support, x, y, radius = circle
        centre = np.array([x, y])
        a = np.linspace(np.pi, 0, 101)
        top = centre + radius * np.column_stack((np.cos(a), -np.sin(a)))
        bottom = centre + radius * np.column_stack((np.cos(a), np.sin(a)))
        subject = Subject(top, bottom, support + 0.16, "ring")
        choices.append((subject, (circle, radial, angle)))
    upper, lower, a, b = band(gray)
    pose = select_pose(upper, lower)
    if pose and min(a, b) > 0.3:
        confidence = coherence(gray, pose)
        if confidence > 0.38:
            xs = np.linspace(0, len(upper) - 1, 101).astype(int)
            top = np.column_stack((xs, upper[xs]))
            bottom = np.column_stack((xs, lower[xs]))
            subject = Subject(top, bottom, 0.48 + 0.65 * confidence, "ridge")
            choices.append((subject, pose))
    if not any(s.kind in ("ring", "ridge", "rim") for s, _ in choices):
        region = enclosure(gray)
        if region is None:
            # Dense textures can split a closed boundary after JPEG decoding.
            # Try one coarser scale, keeping the stroke fit at full resolution.
            region = enclosure(cv2.GaussianBlur(gray, (0, 0), 1.0))
        # A single corner can extend far beyond a compact silhouette.
        if region is not None and np.ptp(np.percentile(region[1], [10, 90])) < 0.5 * region[2]:
            center, radii, size = region
            radius = 0.72 * size
            a = np.linspace(np.pi, 0, 101)
            top = center + radius * np.column_stack((np.cos(a), -np.sin(a)))
            bottom = center + radius * np.column_stack((np.cos(a), np.sin(a)))
            subject = Subject(top, bottom, 0.68, "enclosure" if distinguish_enclosures else "ring")
            choices.append(
                (
                    subject,
                    (
                        (1.0, *center, radius),
                        np.clip(radii / radius, 0.45, 1.33),
                        int(np.argmax(radii[:180])),
                    ),
                )
            )
    return sorted(choices, key=lambda item: item[0].quality, reverse=True)[:5]


def propose(scene):
    """Evaluate up to 40 poses, interleaving subjects before refining the shortlist."""
    sources = _sources(scene)
    if not sources:
        return [], 0
    programs = [
        (FEATHER, "glide"),
        (MEMBRANE, "perch"),
        (SERPENT, "climb"),
        (HATCHLING, "peek"),
        (ARMORED, "reach"),
        (FEATHER, "reach"),
        (MEMBRANE, "climb"),
        (ARMORED, "perch"),
        (SERPENT, "reach"),
        (HATCHLING, "perch"),
    ]
    proposals = []
    tried = 0
    for i in range(40):
        subject, aux = sources[i % len(sources)]
        step = i // len(sources)
        # Each subject gets all five builds before trying the reverse direction.
        offset = step % 5 + (5 if (step // 10) % 2 else 0)
        family, action = programs[offset]
        flip = bool((step // 5 + step % 5) % 2)
        phase = step // 20
        tried += 1
        pose = _fit(subject, family, action, flip, phase)
        if pose is None:
            continue
        pose.auxiliary = aux
        if subject.kind in ("ring", "rim") and step in (0, 5):
            pose.action = "sleep"
            pose.score = subject.quality + 0.555 - 0.026 * step
            pose.family = HATCHLING
        elif subject.kind == "ridge" and step == 0:
            pose.action = "ridge"
            pose.score = subject.quality + 0.60
            pose.flipped = aux.flipped
        else:
            pose.score = _score(scene, pose)
            if pose.score < 0.695:
                continue
            if action == "climb" and abs(pose.axis[1]) > 0.58:
                pose.score += 0.08
            if pose.axis[1] > 0.6 and action != "reach":
                pose.score -= 0.3
            if action == "peek" and pose.depth / pose.length > 0.27 and abs(pose.axis[1]) < 0.48:
                pose.score += 0.045
            if pose.depth > 0.29 * pose.length and action not in ("peek", "climb"):
                pose.score -= 0.16
            if family is ARMORED and pose.subject.kind in ("part", "contrast"):
                pose.score += 0.06
            if family is FEATHER and pose.subject.kind == "object":
                pose.score += 0.052
            if family is SERPENT and pose.depth < 0.18 * pose.length:
                pose.score += 0.17
            if action == "reach" and pose.axis[1] > 0.22:
                pose.score += 0.12
        proposals.append(pose)
    return sorted(proposals, key=lambda item: item.score, reverse=True), tried
