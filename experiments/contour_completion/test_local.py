"""Run with python -m unittest experiments.contour_completion.test_local."""

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from server.app.articulation import NoSilhouette, from_scene, locate
from server.app.automatic import compose
from server.app.contours import raster
from server.app.pencil import accepted
from server.app.poses import _joint, propose
from server.app.proportions import FAMILIES
from server.app.subjects import analyze


class LocalDrawingTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)

    def test_featureless_input(self):
        with self.assertRaises(NoSilhouette):
            locate(Image.new("RGB", (320, 240), "#aaaaaa"))

    def test_bend_side(self):
        root, end = np.array([3, 5]), np.array([3, 15])
        for sign in (-1, 1):
            joint = _joint(root, end, np.array([sign, 0]), 14)
            self.assertGreater(sign * (joint[0] - root[0]), 0)
            self.assertAlmostEqual(np.linalg.norm(joint - root), 7)
            self.assertAlmostEqual(np.linalg.norm(joint - end), 7)
        self.assertIsNone(_joint(root, root, root, 5))

    def test_photos(self):
        files = sorted((Path(__file__).resolve().parents[2] / "test_photos").glob("*.jpg"))
        self.assertGreaterEqual(len(files), 3)
        for path in files:
            with self.subTest(path=path.name), Image.open(path) as source:
                photo = source.convert("RGB")
                scene = analyze(np.asarray(photo))
                poses, tried = propose(scene)
                self.assertEqual(tried, 40)
                self.assertTrue(all(pose.family in FAMILIES for pose in poses))
                self.assertEqual([p.score for p in poses], sorted([p.score for p in poses], reverse=True))
                first = from_scene(scene)
                second = from_scene(scene, 1)
                self.assertNotEqual(ET.tostring(first.ink), ET.tostring(second.ink))
                self.assertEqual(ET.tostring(first.root), ET.tostring(from_scene(scene).root))
                self.assertTrue(accepted(first, scene.faces))
                self.assertFalse(accepted(first, np.full_like(scene.faces, 255)))
                self.assertGreater(len(first.edges), 0)
                before = np.asarray(photo)
                after = np.asarray(compose(photo, first.root))
                ink = np.asarray(raster(first.root).getchannel("A"))
                delta = np.any(before != after, axis=2)
                self.assertTrue(delta.any())
                self.assertFalse(delta[ink == 0].any())
