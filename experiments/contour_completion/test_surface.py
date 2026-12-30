"""Regression checks for the offline contour mode."""

import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from server.app.articulation import NoSilhouette
from server.app.contours import raster
from server.app.subjects import analyze
from server.app.surface import discover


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
