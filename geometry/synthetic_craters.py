"""Synthetic crater masks with exact ground-truth centers, cropped to a target visible fraction.

Used by experiments E1-E3. A full crater (circle or mildly elliptical, optionally with a
jittery rim and missing rim wedges) is drawn on an oversized canvas; a square frame is then
slid across it (from one side or a corner) until the requested fraction of the crater area
remains visible. The true center is stored in FRAME coordinates and can lie outside the frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIDES = ("left", "right", "top", "bottom", "corner")


@dataclass
class SyntheticCrater:
    mask: np.ndarray            # (S, S) uint8, 0/255, the visible part only
    true_center: tuple          # (x, y) in frame coordinates (may be outside the frame)
    true_radius: float          # mean semi-axis of the full crater (px)
    target_fraction: float
    visible_fraction: float     # measured area ratio, visible / full
    side: str


def _rim_radius(theta, r, rng, noise):
    """Rim radius profile. noise=0 -> perfect circle."""
    rho = np.full_like(theta, r)
    if noise <= 0:
        return rho
    for k in (2, 3, 4):
        rho = rho + r * rng.normal(0, 0.02 * noise) * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
    rho = rho + r * rng.normal(0, 0.01 * noise, size=theta.shape)       # high-freq jitter
    for _ in range(int(rng.integers(0, 3))):                            # missing rim segments
        c, w = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(20, 45))
        d = np.abs((theta - c + np.pi) % (2 * np.pi) - np.pi)
        rho = np.where(d < w / 2, rho * (1 - 0.25 * min(noise, 2.0)), rho)
    return rho


def draw_full_crater(canvas: int, center, r: float, axis_ratio: float = 1.0,
                     angle: float = 0.0, noise: float = 0.0, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    rho = _rim_radius(theta, r, rng, noise)
    x, y = rho * np.cos(theta), rho * axis_ratio * np.sin(theta)
    ca, sa = np.cos(angle), np.sin(angle)
    X, Y = center[0] + ca * x - sa * y, center[1] + sa * x + ca * y
    pts = np.round(np.column_stack([X, Y]) * 16).astype(np.int32)       # 4-bit subpixel
    m = np.zeros((canvas, canvas), np.uint8)
    cv2.fillPoly(m, [pts], 255, lineType=cv2.LINE_8, shift=4)
    return m


def make_clipped_crater(rng, fraction: float, frame: int = 256, side: str | None = None,
                        radius: float | None = None, axis_ratio_range=(1.0, 1.0),
                        noise: float = 0.0) -> SyntheticCrater:
    """One crater cropped so that ~`fraction` of its area stays visible."""
    r = float(radius if radius is not None else rng.uniform(12, 60))
    q = float(rng.uniform(*axis_ratio_range))
    ang = float(rng.uniform(0, np.pi))
    side = side or str(rng.choice(SIDES))
    canvas = 3 * frame
    c0 = (frame * 1.5 + rng.uniform(-0.5, 0.5), frame * 1.5 + rng.uniform(-0.5, 0.5))
    full = draw_full_crater(canvas, c0, r, q, ang, noise, rng)
    full_area = float((full > 0).sum())
    # `side` = frame edge that cuts the crater. Sliding the window toward +x pushes the crater
    # against the window's LEFT edge, hence the sign flip.
    ux, uy = {"left": (1, 0), "right": (-1, 0), "top": (0, 1), "bottom": (0, -1),
              "corner": tuple(rng.choice([-1, 1], size=2))}[side]
    # In-frame margin so a "100% visible" crater is fully inside (a few pixels clear of the border).
    lim = int(frame / 2 - r * 1.3) if fraction >= 0.999 else 0
    origin0 = np.array([frame, frame])                                  # window top-left at t=0

    def window(t):
        o = origin0 + np.array([int(round(ux * t)), int(round(uy * t))])
        return o, full[o[1]:o[1] + frame, o[0]:o[0] + frame]

    if fraction >= 0.999:
        shift = rng.integers(-max(lim, 0), max(lim, 0) + 1, size=2)
        o = origin0 + shift
        crop = full[o[1]:o[1] + frame, o[0]:o[0] + frame]
    else:
        lo, hi = 0.0, frame / 2 + 2 * r            # visible fraction decreases monotonically with t
        for _ in range(30):
            mid = (lo + hi) / 2
            vis = (window(mid)[1] > 0).sum() / full_area
            lo, hi = (mid, hi) if vis > fraction else (lo, mid)
        o, crop = window((lo + hi) / 2)
    vis_frac = float((crop > 0).sum() / full_area)
    return SyntheticCrater(crop, (c0[0] - o[0], c0[1] - o[1]), r, fraction, vis_frac, side)
