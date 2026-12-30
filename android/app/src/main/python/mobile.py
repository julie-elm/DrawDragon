"""Android supplies packed ARGB pixels and draws the returned paths on the photo."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np
from app.articulation import NoSilhouette
from app.articulation import locate_rgb as classic_search
from app.surface import locate_rgb

cv2.setNumThreads(2)


def find_dragon(argb, width, height, variant, classic=False):
    # Android ABIs store each ARGB Int in BGRA byte order.
    pixels = np.frombuffer(bytes(argb), dtype=np.uint8).reshape(height, width, 4)
    try:
        search = classic_search if classic else locate_rgb
        drawing = search(cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB), variant)
    except NoSilhouette:
        return ""
    return ET.tostring(drawing.root, encoding="unicode")
