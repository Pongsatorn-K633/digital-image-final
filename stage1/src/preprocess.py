"""Shared preprocessing for all three stages.

Pipeline:  raw BMP -> find carton (HSV mask) -> rotate + crop to the carton
           -> illumination (flat-field) correction -> optional resize / tiling.
"""
from __future__ import annotations

import cv2
import numpy as np

# Carton is yellow-brown (OpenCV hue ~10-45); conveyor/background is blue (~105) or dark.
HUE_MAX, SAT_MIN, VAL_MIN = 60, 40, 50
DETECT_SCALE = 0.25  # find the box on a 4x downscaled copy (fast, plenty accurate)


def carton_mask(img: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of carton pixels, same size as `img`."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] < HUE_MAX) & (hsv[..., 1] > SAT_MIN) & (hsv[..., 2] > VAL_MIN)).astype(np.uint8) * 255
    k = max(3, int(round(15 * img.shape[1] / 612)))  # kernel scales with image width
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, k // 2),) * 2, np.uint8))
    return m


def find_carton(img: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Return the carton's rotated rectangle ((cx, cy), (w, h), tilt_deg) in full-res pixels.

    w is always the long side; tilt is in [-45, 45) degrees.
    """
    small = cv2.resize(img, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
    contours, _ = cv2.findContours(carton_mask(small), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("no carton found")
    c = max(contours, key=cv2.contourArea)
    pts = cv2.boxPoints(cv2.minAreaRect(c)) / DETECT_SCALE
    edges = [(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    p, q = max(edges, key=lambda e: np.linalg.norm(e[1] - e[0]))
    tilt = (np.degrees(np.arctan2(q[1] - p[1], q[0] - p[0])) + 90) % 180 - 90
    if tilt >= 45:
        tilt -= 90
    w = max(np.linalg.norm(e[1] - e[0]) for e in edges)
    h = min(np.linalg.norm(e[1] - e[0]) for e in edges)
    cx, cy = pts.mean(axis=0)
    return (float(cx), float(cy)), (float(w), float(h)), float(tilt)


def align_carton(img: np.ndarray, out_size: tuple[int, int] = (2176, 1488), margin: int = 8) -> np.ndarray:
    """Rotate the carton upright and crop it to a fixed `out_size` (w, h).

    `margin` px are trimmed from each edge so no conveyor pixels leak into the crop.
    """
    (cx, cy), (w, h), tilt = find_carton(img)
    M = cv2.getRotationMatrix2D((cx, cy), tilt, 1.0)
    rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x0, y0 = int(round(cx - w / 2 + margin)), int(round(cy - h / 2 + margin))
    x1, y1 = int(round(cx + w / 2 - margin)), int(round(cy + h / 2 - margin))
    crop = rot[max(0, y0):y1, max(0, x0):x1]
    return cv2.resize(crop, out_size, interpolation=cv2.INTER_AREA)


def flat_field(img: np.ndarray, sigma_frac: float = 0.15, target_L: float = 170.0) -> np.ndarray:
    """Remove the bright-centre / dark-corner lighting falloff.

    Estimates the illumination as a heavily blurred L channel (LAB) and divides it out,
    keeping colour (a, b) unchanged.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    small = cv2.resize(L, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    sigma = sigma_frac * small.shape[1]
    illum = cv2.GaussianBlur(small, (0, 0), sigma)
    illum = cv2.resize(illum, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
    lab[..., 0] = np.clip(L / np.maximum(illum, 1.0) * target_L, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """Local contrast enhancement on the L channel (alternative to flat_field)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def tiles(img: np.ndarray, size: int = 512, overlap: int = 64):
    """Yield (x, y, tile) covering the image with overlapping square tiles."""
    H, W = img.shape[:2]
    step = size - overlap
    ys = list(range(0, max(H - size, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - size, 0) + 1, step)) or [0]
    if ys[-1] + size < H:
        ys.append(H - size)
    if xs[-1] + size < W:
        xs.append(W - size)
    for y in ys:
        for x in xs:
            yield x, y, img[y:y + size, x:x + size]


def preprocess(img: np.ndarray, out_size: tuple[int, int] = (2176, 1488)) -> np.ndarray:
    """Default chain used by every stage: align -> flat-field."""
    return flat_field(align_carton(img, out_size))
