"""Contour fitting and rasterization shared by the API and the manual benchmark."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from io import BytesIO
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from PIL import Image


SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)


def gradients(photo: Image.Image | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = photo if isinstance(photo, np.ndarray) else cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.25)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = cv2.Canny(gray, 16, 40, L2gradient=True)
    return dx, dy, cv2.GaussianBlur(edges, (5, 5), 0.8)


def follow(points: np.ndarray, fields: tuple[np.ndarray, ...], radius: int) -> list[np.ndarray]:
    """Find a smooth path through a band of cross sections normal to the guide."""
    if radius <= 0 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("A guide needs two or more finite points and a positive search radius")
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    steps = np.arange(0, distance[-1], 1.0)
    if len(steps) < 6:
        return []
    center = np.column_stack([np.interp(steps, distance, axis) for axis in points.T])
    tangent = np.gradient(cv2.GaussianBlur(center, (1, 13), 2.5), axis=0)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=1, keepdims=True))
    offsets = np.arange(-radius, radius + 1)
    samples = center[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    coords = samples.astype(np.float32)
    dx, dy, edge = (cv2.remap(field, coords, None, cv2.INTER_LINEAR) for field in fields)
    strength = np.abs(dx * normal[:, 0:1] + dy * normal[:, 1:2])
    aligned = strength >= 0.65 * np.hypot(dx, dy)
    supported = (edge >= 30) & (strength >= 14) & aligned

    # A continuous contour wins over jumping between nearby stars or tree branches.
    reward = 0.8 + edge / 130 + strength / (60 + strength)
    cost = 0.4 * (offsets / radius) ** 2 - supported * reward
    bend = 0.24 * (offsets[:, None] - offsets[None, :]) ** 2
    parent = np.zeros_like(cost, dtype=np.int32)
    for row in range(1, len(center)):
        choices = cost[row - 1, :, None] + bend
        parent[row] = choices.argmin(axis=0)
        cost[row] += choices.min(axis=0)
    indices = np.empty(len(center), dtype=np.int32)
    indices[-1] = cost[-1].argmin()
    for row in range(len(center) - 1, 0, -1):
        indices[row - 1] = parent[row, indices[row]]

    # Only output runs with actual edge evidence. Never print the guide across a gap.
    matched = supported[np.arange(len(center)), indices]
    starts, stops = np.flatnonzero(np.diff(np.r_[False, matched, False])).reshape(-1, 2).T
    path = coords[np.arange(len(center)), indices]
    return [
        cv2.approxPolyDP(path[a:b], 0.72, False).reshape(-1, 2) for a, b in zip(starts, stops) if b - a >= 6
    ]


def raster(root: ET.Element) -> Image.Image:
    import resvg_py
    from PIL import Image

    data = resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"), zoom=2)
    with Image.open(BytesIO(data)) as canvas:
        return canvas.convert("RGBA").resize(
            (canvas.width // 2, canvas.height // 2), Image.Resampling.LANCZOS
        )
