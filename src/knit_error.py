"""How far a rendered knit model is from a close-up photo of the fabric: yarn colours and edges, not pixels.

A photo and a clean render never agree in shading, highlights or the white fuzz over the yarn, so they are compared on what the
model decides: which yarn colour lies where, and where the outlines of the yarn run. Colours are the four of the fabric,
found in CIELAB (red, yellow, blue, black); everything else - the white fuzz, grey, washed-out pixels - is unknown and ignored.
"""

from __future__ import annotations

import cv2
import numpy as np

COLOURS = ("red", "yellow", "blue", "black")
MIN_CHROMA = 25.0
MIN_LIGHTNESS = 25.0
BLACK_LIGHTNESS = 28.0
RED_HUES, BLUE_HUES, YELLOW_HUES = (340.0, 70.0), (250.0, 320.0), (80.0, 130.0)
BLUR_PX = 2.0
WEIGHTS = {"colour": 1.0, "edge": 1.0}


def lab_of(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (L 0-100) of float RGB in 0-1, shape (..., 3)."""
    return cv2.cvtColor(np.asarray(rgb, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(np.shape(rgb))


def yarn_classes(rgb: np.ndarray) -> np.ndarray:
    """Colour index (0 red, 1 yellow, 2 blue, 3 black) of float RGB in 0-1, shape (..., 3); -1 where it is none of them."""
    lab = lab_of(rgb)
    chroma, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    classes = np.full(lab.shape[:-1], -1)
    coloured = (chroma > MIN_CHROMA) & (lab[..., 0] > MIN_LIGHTNESS)
    classes[coloured & ((hue < RED_HUES[1]) | (hue > RED_HUES[0]))] = 0
    classes[coloured & (hue > YELLOW_HUES[0]) & (hue < YELLOW_HUES[1])] = 1
    classes[coloured & (hue > BLUE_HUES[0]) & (hue < BLUE_HUES[1])] = 2
    classes[(lab[..., 0] < BLACK_LIGHTNESS) & (chroma < MIN_CHROMA)] = 3
    return classes


def edge_map(picture: np.ndarray, blur: float = BLUR_PX) -> np.ndarray:
    """Blurred gradient magnitude of a float picture, scaled to unit maximum."""
    blurred = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), blur)
    magnitude = np.hypot(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(magnitude, (0, 0), blur) / max(float(magnitude.max()), 1e-6)


def photo_targets(photo_bgr: np.ndarray, blur: float = BLUR_PX) -> dict:
    """{"colour": class index per pixel (-1 unknown), "edges": edge map, "blur": px} of a close-up photo (uint8 BGR); the error is judged at this blur."""
    rgb = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return {"colour": yarn_classes(rgb), "edges": edge_map(cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, blur), "blur": blur}


def one_hot(classes: np.ndarray, blur: float, known: np.ndarray) -> np.ndarray:
    """Blurred one-hot maps (h, w, 4) of a class picture, averaged over the `known` pixels only."""
    maps = np.stack([((classes == k) & known).astype(np.float32) for k in range(len(COLOURS))], axis=-1)
    weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), blur)[..., None]
    return cv2.GaussianBlur(maps, (0, 0), blur) / np.maximum(weight, 1e-3)


def render_edges(render: dict, blur: float = BLUR_PX) -> np.ndarray:
    """Edge map of a knit_render picture: its shading and the outline of the yarn."""
    return edge_map(render["shade"] + 0.5 * (render["colour"] >= 0), blur)


def error(render: dict, targets: dict, weights: dict = WEIGHTS) -> dict:
    """{"total", "colour", "edge"}, lower is closer: colour is the squared difference of blurred colour maps over the pixels where
    the photo's colour is known; edge is one minus the normalised correlation of the edge maps."""
    known = targets["colour"] >= 0
    blur = targets["blur"]
    colour = float(((one_hot(targets["colour"], blur, known) - one_hot(render["colour"], blur, known)) ** 2).sum(axis=-1)[known].mean()) if known.any() else 0.0
    edges = render_edges(render, blur)
    a, b = targets["edges"] - targets["edges"].mean(), edges - edges.mean()
    edge = 1.0 - float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-9))
    return {"total": weights["colour"] * colour + weights["edge"] * edge, "colour": colour, "edge": edge}
