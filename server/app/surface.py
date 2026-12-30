"""On-device contour search. Pick one physical support before drawing any detail."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .articulation import NoSilhouette
from .flank import Flank, profile, same_surface, sketch
from .pencil import accepted
from .poses import _sources
from .spiral import Coil, asleep, fit_coil
from .subjects import Subject, analyze


@dataclass
class Candidate:
    form: Flank | Coil
    pose: str
    score: float
    support: int

    def render(self, scene):
        p = self.form
        if isinstance(p, Coil):
            drawing = asleep(scene, p, self.pose == "awake")
        else:
            drawing = sketch(scene, p, self.pose, adaptive=True)
        if not accepted(drawing, scene.faces):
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

    results.sort(key=lambda c: c.score, reverse=True)
    # First try another object, then the opposite direction on the same one.
    seen = set()
    ordered = []
    later = []
    for c in results:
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
            ordered.append(replace(best, pose=new))
    return ordered


def discover(scene, rgb, variant=0):
    proposals = options(scene, rgb)
    fits = []
    variant = variant % max(1, len(proposals))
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
