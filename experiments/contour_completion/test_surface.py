"""Regression checks for the offline contour mode."""

import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from server.app.anatomy import connect
from server.app.articulation import NoSilhouette
from server.app.automatic import compose
from server.app.contours import raster
from server.app.graphite import Pigment, plate
from server.app.rosette import hub, perches
from server.app.subjects import Scene, analyze
from server.app.surface import discover, open_contours, options


def scene_from_file(name):
    with Image.open(Path(__file__).resolve().parents[2] / "test_photos" / name) as image:
        rgb = np.asarray(image.convert("RGB"))
    return analyze(rgb), rgb


class SurfaceChecks(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)

    def test_blank(self):
        rgb = np.full((320, 480, 3), 130, dtype=np.uint8)
        with self.assertRaises(NoSilhouette):
            discover(analyze(rgb), rgb)

    def test_radiating_leaves_anchor_anatomy_to_their_junction(self):
        y, x = np.indices((512, 512))
        for cx, cy in [(183, 225), (293, 195)]:
            with self.subTest(center=(cx, cy)):
                radius = np.hypot(x - cx, y - cy)
                angle = np.arctan2(y - cy, x - cx)
                blades = (np.cos(18 * angle) > 0.53) & (radius < 184)
                gray = np.where(blades | (radius < 24), 30, 224).astype(np.uint8)
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                scene = Scene(gray, np.zeros_like(gray, dtype=np.float32), np.zeros_like(gray))
                center, _ = hub(gray)
                np.testing.assert_allclose(center, (cx, cy), atol=3)
                poses = perches(scene, rgb)
                self.assertGreaterEqual(len(poses), 2)
                for pose in poses:
                    p = pose.body
                    along = (center - p.origin) @ p.axis * 200 / p.length
                    self.assertLess(p.hip, along)
                    self.assertLess(along, p.shoulder)
                    self.assertTrue(all(leaf.path[-1, 1] < cy for leaf in pose.wing))
                    self.assertGreater(pose.tail.path[-1, 1], cy)
                drawing = discover(scene, rgb)
                self.assertEqual(drawing.root.get("data-subject"), "rosette")
                self.assertEqual(discover(scene, rgb, 1).root.get("data-subject"), "rosette")
                scene.faces.fill(255)
                with self.assertRaises(NoSilhouette):
                    discover(scene, rgb)

    def test_parallel_edges_do_not_form_a_crown(self):
        gray = np.full((480, 640), 210, np.uint8)
        gray[:, ::12] = 15
        gray[360:390, :] = 26
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        scene = Scene(gray, np.zeros_like(gray, dtype=np.float32), np.zeros_like(gray))
        self.assertFalse(perches(scene, rgb))

    def test_short_edge_near_corner_keeps_full_frame_and_face_mask(self):
        rgb = np.full((480, 640, 3), 32, np.uint8)
        rgb[345:382, 380:] = 169
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        scene = Scene(gray, np.zeros_like(gray, dtype=np.float32), np.zeros_like(gray))
        self.assertFalse(list(open_contours(scene, cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))))
        drawing = discover(scene, rgb)
        x, y, _, w, h = map(float, drawing.root.get("data-reveal").split())
        self.assertEqual((w, h), (640, 480))
        self.assertTrue(380 < x < 640 and 320 < y < 400)
        mask = np.asarray(raster(drawing.root).getchannel("A"))
        self.assertEqual(mask.shape, (480, 640))
        self.assertGreater(np.count_nonzero(mask[325:405, 380:]), 100)
        scene.faces[290:440, 350:] = 255
        with self.assertRaises(NoSilhouette):
            discover(scene, rgb)

    def test_coils_pick_separate_supports(self):
        scene, rgb = scene_from_file("02_coffee.jpg")
        first = discover(scene, rgb)
        second = discover(scene, rgb, 1)
        self.assertEqual(first.root.get("data-pose"), "sleep")
        self.assertEqual(second.root.get("data-pose"), "sleep")
        a, b = [np.asarray(raster(d.root).getchannel("A")) > 40 for d in (first, second)]
        self.assertLess((a & b).sum(), 0.08 * min(a.sum(), b.sum()))
        self.assertGreater(min(a.sum(), b.sum()), 100)

    def test_repeat_and_exclusion(self):
        scene, rgb = scene_from_file("03_mountain.jpg")
        first = discover(scene, rgb)
        second = discover(scene, rgb, 1)
        self.assertEqual(first.root.get("data-pose"), "folded")
        self.assertNotEqual(ET.tostring(first.ink), ET.tostring(second.ink))
        scene.faces.fill(255)
        with self.assertRaises(NoSilhouette):
            discover(scene, rgb)

    def test_graphite_only_changes_strokes(self):
        scene, rgb = scene_from_file("03_mountain.jpg")
        layer = discover(scene, rgb)
        again = discover(scene, rgb)
        self.assertEqual(ET.tostring(layer.root), ET.tostring(again.root))
        pigment = layer.ink.find("image")
        self.assertTrue(
            pigment.get("{http://www.w3.org/1999/xlink}href").startswith("data:image/png;base64,")
        )
        alpha = np.asarray(raster(layer.root))[:, :, 3]
        changed = np.any(np.asarray(compose(Image.fromarray(rgb), layer.root)) != rgb, axis=2)
        self.assertFalse(changed[alpha == 0].any())
        self.assertGreater(changed.sum(), 1000)
        self.assertLess(changed.mean(), 0.22)

    def test_studies_have_independent_transparent_margins(self):
        for sheet, count in (("heads", 6), ("limbs", 8), ("spine", 4)):
            for idx in range(count):
                density = plate(sheet, idx)
                self.assertGreater(np.mean(density == 0), 0.35)
                self.assertGreater(density.max(), 100)

    def test_off_frame_foot_rejected(self):
        scene, _ = scene_from_file("02_coffee.jpg")
        ink = Pigment(scene)
        ink.stamp(
            "limbs", 5, np.array([-55.0, 20.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 90.0, 64.0, 1.9
        )
        self.assertTrue(ink.rejected)

    def test_bank_does_not_span_foreground_figure(self):
        rgb = np.full((220, 460, 3), 195, np.uint8)
        rgb[92:142] = 50
        scene = analyze(rgb)
        scene.foreground[:] = 0
        scene.foreground[:, 210:251] = 1
        for s in open_contours(scene, cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)):
            self.assertFalse(s.top[0, 0] < 210 and s.top[-1, 0] > 250)

    def test_motion_anchors(self):
        for source in ("03_mountain.jpg", "02_coffee.jpg"):
            scene, rgb = scene_from_file(source)
            layer = discover(scene, rgb)
            x, y, r, w, h = map(float, layer.root.get("data-reveal").split())
            self.assertEqual((w, h), (rgb.shape[1], rgb.shape[0]))
            self.assertTrue(0 <= x < w and 0 <= y < h)
            v, u = np.nonzero(np.asarray(raster(layer.root))[:, :, 3] > 50)
            self.assertLess(float(np.hypot(u - x, v - y).max()), r)

    def test_joint_positions_and_taper(self):
        scene, rgb = scene_from_file("03_mountain.jpg")
        first = options(scene, rgb)[0]
        p = first.form
        for pose in ("climb", "rest", "folded"):
            rig = connect(scene, p, pose)
            self.assertEqual(len(rig.legs), 4)
            self.assertTrue(np.all(rig.belly > rig.back))
            for leg in rig.legs:
                at = round((leg.root - p.origin) @ p.axis * 200 / p.length)
                height = (leg.root - p.origin) @ p.down
                self.assertTrue(rig.back[at] < height < rig.belly[at])
                self.assertGreater(leg.unit, 0.0)
                self.assertAlmostEqual((leg.foot - leg.root) @ p.down, (-1 if leg.up else 1) * leg.unit)
                self.assertEqual(leg.up, pose == "climb" and leg.far)
            for near, far in (rig.legs[:2], rig.legs[2:]):
                self.assertGreater(np.linalg.norm(near.foot - far.foot), 0.01 * p.length)
