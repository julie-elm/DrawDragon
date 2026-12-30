"""Regression checks for the single-surface prototype."""

import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from server.app.articulation import NoSilhouette
from server.app.contours import raster
from server.app.flank import discover
from server.app.subjects import analyze


def marks(rgb):
    scene = analyze(rgb)
    drawing = discover(scene, rgb)
    return np.asarray(raster(drawing.root).getchannel("A")) > 40


class FlankChecks(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)

    def test_featureless_input(self):
        with self.assertRaises(NoSilhouette):
            marks(np.zeros((256, 384, 3), np.uint8))

    def test_follows_subject(self):
        path = Path(__file__).resolve().parents[2] / "test_photos" / "03_mountain.jpg"
        with Image.open(path) as src:
            photo = np.asarray(src.convert("RGB"))
        mask = marks(photo)
        for offset in ((-18, 0), (23, 0), (0, 17)):
            with self.subTest(offset=offset):
                moved = marks(np.roll(photo, offset, axis=(0, 1)))
                expected = np.roll(mask, offset, axis=(0, 1))

                def agreement(moved, reference):
                    near = cv2.dilate(reference.astype(np.uint8), np.ones((7, 7), np.uint8))
                    return float((moved & near).sum() / moved.sum())

                self.assertGreater(agreement(moved, expected), agreement(moved, mask))
