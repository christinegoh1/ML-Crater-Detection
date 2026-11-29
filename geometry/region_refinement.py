"""Clip-aware REGION fit (variant F): fit a disk, clipped by the image frame, to the visible mask pixels.

Rim-only fits (border_refinement.py) use ~100 contour points and are ill-conditioned for short
arcs when the mask boundary is noisy (a few px of boundary error on a 100-130 degree arc moves the
center by tens of px). Region fitting uses every visible pixel and handles the frame by
construction: the model is the disk intersected with the frame, so no artificial edge needs filtering.

    minimise over (a, b, r):   sum_pixels ( disk_aa(a, b, r)[p] - mask[p] )^2        (p inside frame)

disk_aa is an anti-aliased disk occupancy (clip(r + 0.5 - dist, 0, 1)), which makes the cost
smooth enough for SciPy least_squares. There are no tuned hyperparameters.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .centroid_baselines import mask_centroid


def _window(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    ext = max(np.ptp(xs), np.ptp(ys)) + 1
    pad = int(max(10, 0.35 * ext))
    H, W = mask.shape
    return (max(0, ys.min() - pad), min(H, ys.max() + pad + 1),
            max(0, xs.min() - pad), min(W, xs.max() + pad + 1))


def region_fit(mask: np.ndarray):
    """Returns dict(cx, cy, r, iou, sigma_c, cost) or None for an empty mask.

    sigma_c is a Gauss-Newton estimate of the center standard error (px) from the Jacobian;
    iou is the overlap between the fitted (frame-clipped) disk and the mask.
    """
    m = np.asarray(mask) > 0
    if m.sum() < 5:
        return None
    y0, y1, x0, x1 = _window(m)
    sub = m[y0:y1, x0:x1].astype(float)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xx, yy = xx.ravel().astype(float), yy.ravel().astype(float)
    t = sub.ravel()

    def model(p):
        return np.clip(p[2] + 0.5 - np.hypot(xx - p[0], yy - p[1]), 0.0, 1.0)

    def resid(p):
        return model(p) - t

    cx0, cy0 = mask_centroid(m)
    r0 = float(np.sqrt(m.sum() / np.pi))
    best = None
    for (a0, b0, rr) in ((cx0, cy0, r0), (cx0, cy0, 1.5 * r0)):
        try:
            sol = least_squares(resid, [a0, b0, rr], bounds=([-np.inf, -np.inf, 1.0],
                                                              [np.inf, np.inf, 20.0 * r0 + 50]),
                                x_scale=[r0, r0, r0], max_nfev=60)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None
    p = best.x
    mod = model(p) > 0.5
    obs = sub.ravel() > 0.5
    iou = float((mod & obs).sum() / max((mod | obs).sum(), 1))
    # Gauss-Newton parameter covariance: s^2 (J^T J)^-1
    J = best.jac
    dof = max(len(t) - 3, 1)
    s2 = 2 * best.cost / dof
    try:
        cov = s2 * np.linalg.pinv(J.T @ J)
        sigma_c = float(np.sqrt(max(cov[0, 0] + cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        sigma_c = float("inf")
    return dict(cx=float(p[0]), cy=float(p[1]), r=float(p[2]), iou=iou, sigma_c=sigma_c, cost=float(best.cost))
