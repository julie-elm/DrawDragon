"""Android passes a single luminance plane and draws the returned paths on the photo."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np
from app.articulation import NoSilhouette, locate_gray

cv2.setNumThreads(2)


def find_dragon(luminance, width, height, variant):
    pixels = np.frombuffer(bytes(luminance), dtype=np.uint8).reshape(height, width)
    try:
        drawing = locate_gray(pixels, variant)
    except NoSilhouette:
        return ""
    return ET.tostring(drawing.root, encoding="unicode")
