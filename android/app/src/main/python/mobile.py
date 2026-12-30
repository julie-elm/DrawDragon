"""Android supplies packed ARGB pixels and draws the returned paths on the photo."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np
from app.articulation import NoSilhouette, locate_rgb

cv2.setNumThreads(2)


def find_dragon(argb, width, height, variant):
    # Android ABIs store each ARGB Int in BGRA byte order.
    pixels = np.frombuffer(bytes(argb), dtype=np.uint8).reshape(height, width, 4)
    try:
        drawing = locate_rgb(cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB), variant)
    except NoSilhouette:
        return ""
    return ET.tostring(drawing.root, encoding="unicode")
