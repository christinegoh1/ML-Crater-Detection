"""Standard crater-center estimators (the baselines our method is compared against).

All functions take a binary mask (H, W) and return coordinates in *pixel-index*
image coordinates, matching evaluate.py (x = column, y = row).

Estimators
    bbox_center      midpoint of the mask bounding box
    mask_centroid    mean of the mask pixel coordinates
    circle_fit_all   algebraic (Kasa) circle fit to ALL contour points, including
                     the artificial straight edges where the image frame cuts the crater
    ellipse_fit_all  OpenCV least-squares ellipse fit to all contour points
"""
from __future__ import annotations

import cv2
import numpy as np


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    """Return the (N, 2) x,y boundary points of the largest connected component."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    return c.reshape(-1, 2).astype(float)


def bbox_center(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0


def mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def kasa_circle(points: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic circle fit: minimise sum (x^2+y^2 + Dx + Ey + F)^2. Returns (a, b, r)."""
    if len(points) < 3:
        return None
    x, y = points[:, 0], points[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    rhs = -(x ** 2 + y ** 2)
    try:
        (D, E, F), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    a, b = -D / 2.0, -E / 2.0
    r2 = a * a + b * b - F
    if not np.isfinite(r2) or r2 <= 0:
        return None
    return float(a), float(b), float(np.sqrt(r2))


def circle_fit_all(mask: np.ndarray) -> tuple[float, float, float] | None:
    """Ordinary circle fit on every contour point (no border handling)."""
    pts = largest_contour(mask)
    return None if pts is None else kasa_circle(pts)


def ellipse_fit_all(mask: np.ndarray) -> tuple[float, float, float] | None:
    """OpenCV ellipse fit on every contour point. Returns (cx, cy, mean semi-axis)."""
    pts = largest_contour(mask)
    if pts is None or len(pts) < 5:
        return None
    (cx, cy), (w, h), _ = cv2.fitEllipse(pts.astype(np.float32))
    if not np.isfinite([cx, cy, w, h]).all():
        return None
    return float(cx), float(cy), float((w + h) / 4.0)


BASELINES = {
    "A1 bbox midpoint": lambda m: bbox_center(m),
    "A2 mask centroid": lambda m: mask_centroid(m),
    "B circle (all pts)": lambda m: (lambda f: None if f is None else f[:2])(circle_fit_all(m)),
    "C ellipse (all pts)": lambda m: (lambda f: None if f is None else f[:2])(ellipse_fit_all(m)),
}
