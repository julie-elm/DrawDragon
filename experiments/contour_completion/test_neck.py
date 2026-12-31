"""Neck regressions. Use synthetic geometry, both orientations and every head study."""

import unittest

import cv2
import numpy as np

from server.app.anatomy import connect
from server.app.contours import raster
from server.app.flank import Flank
from server.app.graphite import (
    Pigment,
    hide_far_arm,
    neck,
    on_flank,
    plate,
    portrait,
    trace_nape,
)
from server.app.subjects import Scene


def fixture(mirror):
    scene = Scene(
        np.full((260, 680), 148, np.uint8), np.zeros((260, 680), np.float32), np.zeros((260, 680), np.uint8)
    )
    x = np.arange(201)
    ridge = np.sin(x / 12) * 17.0
    p = Flank(
        np.array([640.0 if mirror else 40.0, 84.0]),
        np.array([-1.0 if mirror else 1.0, 0.0]),
        np.array([0.0, 1.0]),
        ridge,
        ridge + 80 - 0.32 * x,
        600.0,
        12,
        64,
        102,
        142,
        181,
        1.0,
        "test",
    )
    return scene, p, connect(scene, p, "folded")


class NeckTests(unittest.TestCase):
    def test_far_paw_stays_behind_shoulder(self):
        for mirror in (False, True):
            scene, p, _ = fixture(mirror)
            for pose in ("folded", "mantle", "rest"):
                far = connect(scene, p, pose).legs[3]
                shoulder = p.shoulder * p.length / 200
                self.assertLess((far.root - p.origin) @ p.axis, shoulder)
                self.assertLess((far.foot - p.origin) @ p.axis, shoulder)

    def test_barbels_stop_above_throat(self):
        head = plate("heads", 4)
        h, w = head.shape
        self.assertFalse(head[round(0.927 * h) :, : round(0.765 * w)].any())
        self.assertFalse(head[round(0.833 * h) :, : round(0.29 * w)].any())
        self.assertGreater(head[round(0.62 * h) : round(0.78 * h), round(0.77 * w) :].max(), 90)

    def test_neck_ends_at_chin_without_a_second_ventral_edge(self):
        for mirror in (False, True):
            scene, p, rig = fixture(mirror)
            for index in range(6):
                with self.subTest(mirror=mirror, index=index):
                    ink = Pigment(scene)
                    head, draw_head = portrait(ink, p, "folded", index)
                    boundary = neck(ink, p, rig, head, index in (2, 4))
                    base, width, throat = boundary.base, boundary.width, boundary.throat
                    np.testing.assert_allclose(
                        base + width * p.axis + throat[-1] * p.down, head.jaw, atol=0.5
                    )
                    draw_head(boundary)
                    trace_nape(ink, p, boundary, head)
                    x, y = head.jaw.round().astype(int)
                    self.assertGreater(ink.mask[y - 4 : y + 4, x - 4 : x + 4].max(), 55)
                    # Inspect the clear strip immediately below the scutes, leaving
                    # the last few cheek feathers and the shoulder out of the sample.
                    t = np.linspace(0.18, 0.68, 70)
                    surface = np.interp(t, np.linspace(0, 1, len(throat)), throat)
                    region = (
                        base
                        + (width * t)[:, None] * p.axis
                        + (surface[None, :] + np.arange(5, 17)[:, None])[:, :, None] * p.down
                    )
                    sample = cv2.remap(ink.mask, region.astype(np.float32), None, cv2.INTER_LINEAR)
                    self.assertLess(float(sample.max()), 28.0)

    def test_no_extra_vector_stroke_beyond_shoulder(self):
        for mirror in (False, True):
            scene, p, rig = fixture(mirror)
            drawing = on_flank(scene, p, "folded", rig=rig)
            self.assertIsNotNone(drawing)
            drawing.ink.remove(drawing.ink.find("image"))
            alpha = np.asarray(raster(drawing.root))[:, :, 3]
            y, x = np.nonzero(alpha > 12)
            self.assertGreater(len(y), 50)
            projection = (np.column_stack((x, y)) - p.origin) @ p.axis
            self.assertLess(projection.max(), (p.shoulder + 5) * p.length / 200)

    def test_far_leg_occluded_at_throat(self):
        for mirror in (False, True):
            scene, p, _ = fixture(mirror)
            layer = Pigment(scene)
            layer.mask[68:135, 310:370] = 160
            base = np.array([370.0 if mirror else 310.0, 92.0])
            hide_far_arm(layer, p, base, 60.0, np.full(30, 14.0))
            self.assertFalse(layer.mask[:105].any())
            self.assertTrue((layer.mask[106:135, 310:370] == 160).all())

    def test_dorsal_join_and_thickness_on_broad_surfaces(self):
        for mirror in (False, True):
            for depth in (45, 108, 149):
                scene, p, _ = fixture(mirror)
                p.upper[:] = np.linspace(-22, 42, 201)
                p.lower[:] = p.upper + depth
                rig = connect(scene, p, "folded")
                for index in range(6):
                    with self.subTest(mirror=mirror, depth=depth, index=index):
                        ink = Pigment(scene)
                        head, draw_head = portrait(ink, p, "folded", index)
                        collar = neck(ink, p, rig, head, index in (2, 4))
                        draw_head(collar)
                        trace_nape(ink, p, collar, head)
                        t = np.linspace(0, 1, len(collar.back))
                        u = np.linspace(0.18, 1, 128) * collar.join
                        top = np.interp(u, t, collar.back)
                        throat = np.interp(u, t, collar.throat)
                        thickness = (throat - top) / head.skull_depth
                        self.assertTrue(np.all(np.diff(thickness) <= 1e-4))
                        self.assertTrue(0.52 < thickness[-1] < 0.72)
                        self.assertLess(thickness[len(u) // 2], 0.91)
                        section = collar.base + (u * collar.width)[:, None] * p.axis + top[:, None] * p.down
                        np.testing.assert_allclose(section[-1], head.nape, atol=0.4)
                        # Test actual pencil pixels, not just the centreline.
                        radius = max(2, round(head.skull_depth * 0.075))
                        px, py = np.rint(section).astype(int).T
                        zone = cv2.dilate(ink.mask, np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8))
                        self.assertGreater(int(zone[py, px].min()), 80)
